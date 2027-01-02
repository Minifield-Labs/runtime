//! Accumulate one prefix or suffix. Recorder slots reuse exact shapes across
//! layers; backend temporaries can remain bound until the submission retires.

use std::collections::HashSet;

use minifield_engine_api::{BackendCapabilities, DeltaSpec, ExecutorError, Result, RouterSpec};

use super::{StageExtras, add, product};

use crate::{
    FeedForward, Mixer, ModelWeightPlan, SequenceModelConfig, WeightLayout, WeightRequirement,
    sequence::executor::{
        execution::LAYERS_PER_STEP,
        stage::{PAGE_ROWS, SLAB_ROWS},
    },
};

pub(crate) mod nested;

#[derive(Clone, Copy, Default)]
pub(super) struct Demand {
    pub weights: u64,
    pub resident: u64,
    pub upload: u64,
    pub history: u64,
    pub kv: u64,
    pub kv_overlap: u64,
    pub kv_step: u64,
    pub scratch: u64,
    pub transfer: u64,
    pub largest: u64,
    pub elements: u64,
    pub rank: u8,
}

impl Demand {
    pub(super) fn auxiliary(extras: &StageExtras<'_>, window: u64) -> Result<Self> {
        let generated = extras.generated_weight_bytes;
        let mut cost = Self {
            weights: generated,
            resident: generated,
            // Unit values, encoded upload and pending host staging.
            upload: product(generated, 3)?,
            ..Self::default()
        };
        if generated != 0 {
            cost.buffer(1, generated / 4, generated)?;
        }
        for plan in &extras.plans {
            for item in &plan.requirements {
                if item.tied_to_role.is_some() {
                    return Err(ExecutorError::InvalidTie);
                }
                cost.weight(item, window)?;
            }
        }
        // The endpoint validates its kernel ranks and element counts before
        // placement. Its largest allocation can include scratch bucket padding.
        cost.buffer(0, 0, extras.largest_allocation_bytes)?;
        Ok(cost)
    }

    pub(super) fn include_weights(&mut self, group: Self) -> Result<()> {
        self.weights = add(self.weights, group.weights)?;
        self.resident = add(self.resident, group.resident)?;
        self.upload = self.upload.max(group.upload);
        self.buffer(group.rank, group.elements, group.largest)
    }

    fn buffer(&mut self, rank: u8, count: u64, bytes: u64) -> Result<()> {
        isize::try_from(bytes).map_err(|_| ExecutorError::Overflow("stage address extent"))?;
        self.rank = self.rank.max(rank);
        self.elements = self.elements.max(count);
        self.largest = self.largest.max(bytes);
        Ok(())
    }

    fn weight(&mut self, item: &WeightRequirement, window: u64) -> Result<()> {
        let shape = item.layout.output_shape(item.source_shape)?;
        for dim in shape.dims() {
            u32::try_from(dim).map_err(|_| ExecutorError::Overflow("stage weight dimension"))?;
        }
        let count = shape.element_count()?;
        let dtype = item.storage_dtype;
        let chunk = count.min(window / dtype.byte_width());
        if chunk == 0 {
            return Err(ExecutorError::ResourceLimit(
                "weight window smaller than scalar",
            ));
        }
        let bytes = product(count, dtype.uploaded_byte_width())?;
        self.buffer(shape.rank(), count, bytes.max(4))?;
        self.weights = add(self.weights, bytes)?;
        self.resident = add(self.resident, bytes.max(4))?;
        self.upload = self
            .upload
            .max(product(chunk, dtype.uploaded_byte_width())?.max(4));
        Ok(())
    }
}

#[derive(Default)]
struct Group {
    cost: Demand,
    signed_widths: Vec<u64>,
}

pub(super) struct Inventory<'a> {
    config: &'a SequenceModelConfig,
    groups: Vec<Group>,
    context: u64,
    rows: u64,
    replay: u64,
}

impl<'a> Inventory<'a> {
    pub(super) fn new(
        model: &'a ModelWeightPlan,
        window: u64,
        context: u64,
        rows: u64,
        replay: u64,
    ) -> Result<Self> {
        let config = model.config();
        if config.vocab_size > 1 << 24
            || context > u64::from(u32::MAX)
            || rows > u64::from(u16::MAX)
        {
            return Err(ExecutorError::ResourceLimit(
                "stage index or dispatch extent",
            ));
        }
        let mut groups: Vec<Group> = config.layers.iter().map(|_| Group::default()).collect();
        // Charge by stage role, not source: a tied vocabulary matrix is
        // gathered on entry and projected from an independent terminal copy.
        for (index, item) in model.stage_requirements()? {
            let group = &mut groups[index];
            group.cost.weight(item, window)?;
            if item.layout == WeightLayout::SignedInt8Codes {
                group.signed_widths.push(item.source_shape.dim(1)?);
            }
        }
        Ok(Self {
            config,
            groups,
            context,
            rows,
            replay,
        })
    }

    pub(super) fn stage(&self, terminal: bool, device: bool) -> Result<Stage<'_>> {
        let mut stage = Stage {
            inventory: self,
            device,
            cost: Demand::default(),
            routes: HashSet::new(),
            signed_widths: HashSet::new(),
            deltas: HashSet::new(),
            convolution: false,
            attention: false,
            gather: 0,
            slices: SlicePeak::default(),
        };
        let hidden = u64::from(self.config.hidden_size);
        let intermediate = u64::from(self.config.effective_intermediate_size);
        let span = product(self.rows, hidden)?;
        // Upload, residual pair, normalization, branch and fused add outputs.
        stage.scratch(span, 7)?;
        stage.scratch(product(self.rows, intermediate)?, 3)?;
        stage.scratch(self.rows, 1)?;
        let mut read = span;
        if terminal {
            let vocab = u64::from(self.config.vocab_size);
            // The suffix can require a shared zero operand for its first norm.
            stage.scratch(span, 1)?;
            stage.history(vocab)?;
            stage.history(1)?;
            read = read.max(vocab);
            if self.rows > 1 {
                // Pruning and final-row extraction use separate one-row slots.
                stage.scratch(hidden, 5)?;
                stage.scratch(intermediate, 3)?;
            }
            if device {
                stage.scratch(product(vocab.div_ceil(1024), 2)?, 1)?;
            }
        }
        // A pinned destination plus its result; also allow one retained input.
        stage.cost.transfer = product(add(product(read, 2)?, span)?, 4)?;
        Ok(stage)
    }
}

// A single-lane prefill already owns its weights and committed history.
// Bound one private quantum with the same recorder buckets as a placed stage.
// No head, selected rows, activation quantization or auxiliary networks run here.
pub(in crate::sequence) fn merged_prefill_bytes(
    config: &SequenceModelConfig,
    context: u64,
    rows: u64,
    caps: BackendCapabilities,
) -> Result<Option<u64>> {
    let inventory = Inventory {
        config,
        groups: Vec::new(),
        context,
        rows,
        replay: 0,
    };
    let mut stage = inventory.stage(false, true)?;
    let mut sealing = 0;
    for block in config.blocks() {
        stage.include_block(block)?;
        if block.mixer.is_full() && context >= SLAB_ROWS {
            // Unlike a paired append, this step can seal a slab begun in an
            // earlier private quantum. Its old pages stay live until the fence.
            let width = u64::from(config.key_value_heads) * u64::from(config.head_dim);
            sealing = add(sealing, product(SLAB_ROWS * 8, width)?)?;
        }
    }
    let cost = stage.working_set()?;
    if cost.largest > caps.max_allocation_bytes
        || cost.elements > caps.max_elements
        || cost.rank > caps.max_rank
    {
        return Ok(None);
    }
    [
        cost.scratch,
        cost.transfer,
        cost.history,
        cost.kv_step,
        sealing,
    ]
    .into_iter()
    .try_fold(0, add)
    .map(Some)
}

// Each recording slice fences before the next. Use a sliding window so
// suffixes can grow in reverse without assuming any particular cut alignment.
// Keep distinct maxima for full and sliding allocations: one bucket need not
// be reusable for the other, even after retirement.
#[derive(Default)]
struct SlicePeak {
    recent: [Option<bool>; LAYERS_PER_STEP],
    peak: [usize; 2],
}

impl SlicePeak {
    fn push(&mut self, mixer: Mixer) -> bool {
        self.recent.rotate_left(1);
        let kind = mixer.is_attention().then_some(mixer.is_sliding());
        self.recent[LAYERS_PER_STEP - 1] = kind;
        let Some(sliding) = kind else {
            return false;
        };
        let count = self.recent.iter().filter(|&&slot| slot == kind).count();
        let peak = &mut self.peak[usize::from(sliding)];
        let grows = count > *peak;
        *peak = (*peak).max(count);
        grows
    }
}

pub(super) struct Stage<'a> {
    inventory: &'a Inventory<'a>,
    device: bool,
    cost: Demand,
    routes: HashSet<(u32, u32, u32)>,
    signed_widths: HashSet<u64>,
    deltas: HashSet<[u64; 5]>,
    convolution: bool,
    attention: bool,
    gather: u64,
    slices: SlicePeak,
}

impl Stage<'_> {
    fn allocation(&mut self, count: u64, scratch: bool) -> Result<u64> {
        u32::try_from(count).map_err(|_| ExecutorError::Overflow("stage kernel element index"))?;
        let mut bytes = product(count, 4)?;
        if self.device {
            bytes = if scratch {
                bytes
                    .max(256)
                    .checked_next_power_of_two()
                    .ok_or(ExecutorError::Overflow("stage scratch bucket"))?
            } else {
                bytes.max(4)
            };
        }
        self.cost.buffer(2, count, bytes)?;
        Ok(bytes)
    }

    fn history(&mut self, count: u64) -> Result<()> {
        let bytes = self.allocation(count, false)?;
        self.cost.history = add(self.cost.history, bytes)?;
        Ok(())
    }

    fn scratch(&mut self, count: u64, slots: u64) -> Result<()> {
        let bytes = self.allocation(count, true)?;
        self.cost.scratch = add(self.cost.scratch, product(bytes, slots)?)?;
        Ok(())
    }

    fn delta(&mut self, spec: DeltaSpec) -> Result<()> {
        let channels = spec.channels();
        let heads = u64::from(spec.value().heads());
        let values = spec.value().packed_width()?;
        let history = product(u64::from(spec.taps() - 1), channels)?;
        let matrix = product(values, u64::from(spec.key().head_dim()))?;
        self.history(history)?;
        self.history(matrix)?;
        let tiles = u64::from(spec.value().head_dim().div_ceil(32));
        if product(heads, tiles)? > i32::MAX as u64 {
            return Err(ExecutorError::ResourceLimit("stage delta grid"));
        }
        if self.deltas.insert([
            channels,
            heads,
            values,
            history,
            u64::from(spec.key().head_dim()),
        ]) {
            let rows = self.inventory.rows;
            self.scratch(history, 1)?;
            self.scratch(matrix, 1)?;
            self.scratch(product(rows, channels)?, 2)?;
            self.scratch(product(rows, heads)?, 2)?;
            self.scratch(product(rows, values)?, 3)?;
        }
        Ok(())
    }

    fn routed(&mut self, spec: RouterSpec) -> Result<()> {
        if self.routes.is_empty() {
            self.scratch(1, 1)?;
        }
        if self
            .routes
            .insert((spec.experts(), spec.selected(), spec.width()))
        {
            let rows = self.inventory.rows;
            let hidden = self.inventory.config.hidden_size;
            let count = product(rows, u64::from(spec.selected()))?;
            let tiles = u64::from(hidden.max(spec.width()).div_ceil(4));
            if product(count, tiles)? > i32::MAX as u64 {
                return Err(ExecutorError::ResourceLimit("stage route grid"));
            }
            self.scratch(product(rows, u64::from(spec.experts()))?, 1)?;
            self.scratch(count, 2)?;
            self.scratch(product(count, u64::from(spec.width()))?, 3)?;
            self.scratch(product(count, u64::from(hidden))?, 1)?;
        }
        Ok(())
    }

    fn cache(&mut self, sliding: bool) -> Result<u64> {
        let config = self.inventory.config;
        let context = self.inventory.context;
        let rows = self.inventory.rows;
        let width = product(
            u64::from(config.key_value_heads),
            u64::from(config.head_dim),
        )?;
        let capacity = if sliding {
            context.min(u64::from(
                config
                    .sliding_window
                    .ok_or(ExecutorError::InvalidShape("missing window"))?,
            ))
        } else {
            context
        };
        let working = context.min(add(capacity - 1, rows)?);
        // Paired forwards only seal complete slabs inside this quantum;
        // they never replace a slab containing previously committed pages.
        let slab = !sliding && rows >= SLAB_ROWS;
        let page = if slab {
            SLAB_ROWS
        } else {
            capacity.min(PAGE_ROWS)
        };
        self.allocation(product(page, width)?, false)?;
        // An unaligned append can touch a page at each end. A circular
        // window can also cross a short last page before wrapping.
        let row_bytes = product(width, 8)?;
        let cache = product(capacity, row_bytes)?;
        let touched = |count| {
            let extent = if sliding && count > 1 && !capacity.is_multiple_of(PAGE_ROWS) {
                add(count, 2 * (PAGE_ROWS - 1))?
            } else {
                add(count, PAGE_ROWS - 1)?.div_ceil(PAGE_ROWS) * PAGE_ROWS
            };
            product(capacity.min(extent), row_bytes)
        };
        let growth = touched(rows)?;
        // Full prefixes share all completed pages. Only one old tail per
        // version can diverge. Sliding writes can replace a whole ring across
        // a long private prefill, plus the pages touched by the last quantum.
        let overlap = if sliding {
            add(cache, growth)?
        } else {
            product(2 * capacity.min(PAGE_ROWS), row_bytes)?
        };
        self.cost.kv = add(self.cost.kv, cache)?;
        self.cost.kv_step = add(self.cost.kv_step, growth)?;
        self.cost.kv_overlap = add(self.cost.kv_overlap, overlap)?;
        // Replaying from a retained checkpoint can diverge from the committed
        // root across a whole segment, not only the tail of the latest append.
        if self.inventory.replay != 0 {
            let pinned = touched(self.inventory.replay)?;
            self.cost.kv_overlap = add(self.cost.kv_overlap, pinned)?;
        }
        let gather = self.allocation(product(working, width)?, true)?;
        self.gather = self.gather.max(product(gather, 2)?);
        Ok(working)
    }

    fn attention_slots(&mut self) -> Result<u64> {
        let config = self.inventory.config;
        let rows = self.inventory.rows;
        let dim = u64::from(config.head_dim);
        let width = product(u64::from(config.key_value_heads), dim)?;
        let queries = product(rows, u64::from(config.attention_heads))?;
        if !self.attention {
            self.attention = true;
            self.scratch(product(queries, dim)?, 3)?;
            self.scratch(product(rows, width)?, 3)?;
            self.scratch(queries, 1)?;
        }
        Ok(queries)
    }

    fn attention(&mut self, sliding: bool, grows: bool) -> Result<()> {
        let working = self.cache(sliding)?;
        let queries = self.attention_slots()?;
        if grows {
            let rows = self.inventory.rows;
            let dim = u64::from(self.inventory.config.head_dim);
            // Both rotation tables and either the score matrix or eight
            // split reductions per head may be retained by a queued layer.
            self.scratch(product(rows, dim)?, 2)?;
            let partials = product(8, add(dim, 2)?)?;
            self.scratch(product(queries, working.max(partials))?, 1)?;
            self.cost.rank = self.cost.rank.max(4);
        }
        Ok(())
    }

    pub(super) fn include(&mut self, index: usize) -> Result<Demand> {
        let group = self.inventory.groups[index].cost;
        if self.device {
            // A signed projection may retain each growth of its byte operands
            // and group scales. Same-width projections reuse that workspace.
            for &width in &self.inventory.groups[index].signed_widths {
                self.signed_projection(width)?;
            }
        }
        self.cost.include_weights(group)?;
        self.include_block(self.inventory.config.block(index)?)?;
        self.working_set()
    }

    fn signed_projection(&mut self, width: u64) -> Result<()> {
        if self.signed_widths.insert(width) {
            let count = product(self.inventory.rows, width)?;
            self.scratch(count.div_ceil(4), 1)?;
            self.scratch(count.div_ceil(128), 1)?;
        }
        Ok(())
    }

    fn include_block(&mut self, block: crate::sequence::BlockSpec) -> Result<()> {
        let config = self.inventory.config;
        let grows = self.device && self.slices.push(block.mixer);
        match block.mixer {
            Mixer::GatedDelta(spec) => self.delta(spec)?,
            Mixer::ShortConv => {
                let width = config
                    .conv_width
                    .ok_or(ExecutorError::InvalidShape("missing convolution width"))?;
                let hidden = u64::from(config.hidden_size);
                let count = product(u64::from(width - 1), hidden)?;
                self.history(count)?;
                if self.device {
                    self.scratch(count, 1)?;
                }
                if !self.convolution {
                    self.convolution = true;
                    self.scratch(product(self.inventory.rows, hidden * 3)?, 1)?;
                }
            }
            mixer => self.attention(mixer.is_sliding(), grows)?,
        }
        if let FeedForward::RoutedShared(spec) = block.ffn {
            self.routed(spec)?;
        }
        Ok(())
    }

    fn working_set(&self) -> Result<Demand> {
        Ok(Demand {
            scratch: add(self.cost.scratch, self.gather)?,
            ..self.cost
        })
    }
}
