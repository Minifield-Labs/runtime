//! One continuous hidden-row forward, without a vocabulary head or root cut.

use minifield_engine_api::{
    BackendKind, DType, ExecutorError, GqaSpec, InferenceOps, OperationKind, Result,
};

use super::{Inventory, LAYERS_PER_STEP, PAGE_ROWS, Stage, add, product};
use crate::{FeedForward, Mixer, ModelWeightPlan, WeightLayout, sequence::weights::Branches};

pub(crate) struct Forward {
    pub history: u64,
    pub append: u64,
    /// Extra history pinned by an earlier checkpoint. Full attention shares
    /// completed pages; a sliding ring may diverge across several appends.
    pub pinned: u64,
    pub scratch: u64,
    pub host: u64,
    pub largest: u64,
}

pub(crate) fn forward(
    plan: &ModelWeightPlan,
    backend: &impl InferenceOps,
    context: u64,
    rows: u64,
    causal: bool,
    pinned_rows: u64,
) -> Result<Forward> {
    if rows == 0 || rows > context || rows > u64::from(u32::MAX) {
        return Err(ExecutorError::ResourceLimit("nested sequence extent"));
    }
    let config = plan.config();
    if !causal && config.is_composed() {
        return Err(ExecutorError::Unsupported(
            "composed blocks require causal execution",
        ));
    }
    // Construction checks cached kernels even for an executor subsequently
    // used only with encode_embeddings. Only causal forwards allocate history.
    plan.validate_stage_kernels(backend, context)?;
    let inventory = Inventory {
        config,
        groups: Vec::new(),
        context,
        rows,
        replay: 0,
    };
    let device = backend.identity().kind != BackendKind::Cpu;
    let mut stage = inventory.stage(false, device)?;
    if device {
        for item in &plan.generic_plan().requirements {
            if item.layout == WeightLayout::SignedInt8Codes {
                stage.signed_projection(item.source_shape.dim(1)?)?;
            }
        }
    }
    let expanded = matches!(plan.branches, Branches::Expanded { .. });
    if expanded {
        // Leading FFN and centered GLU projection, including pre-bias slots.
        stage.scratch(product(rows, 2 * u64::from(config.hidden_size))?, 2)?;
        stage.scratch(product(rows, config.effective_intermediate_size.into())?, 1)?;
    }
    if !causal && device {
        // Each centered convolution and attention call stages the segment IDs.
        let queued = config.layers.len().min(LAYERS_PER_STEP) as u64;
        stage.scratch(rows, queued * (1 + u64::from(expanded)))?;
        stage.cost.elements = stage.cost.elements.max(4 * rows);
    }
    let pinned = stage.nested_blocks(backend, causal, pinned_rows)?;
    let cost = stage.working_set()?;
    backend.capabilities().validate(
        DType::F32,
        OperationKind::RowRmsNorm,
        cost.rank,
        cost.elements,
        cost.largest,
    )?;
    // Complete segments keep both u32 labels and u64 rotary positions.
    let metadata = if causal {
        8 * u64::from(config.has_attention())
    } else {
        12
    };
    let host = add(cost.transfer, product(rows, metadata)?)?;
    Ok(Forward {
        history: add(cost.history, cost.kv)?,
        append: add(cost.history, cost.kv_step)?,
        pinned: if pinned_rows == 0 {
            0
        } else {
            add(cost.history, pinned)?
        },
        scratch: cost.scratch,
        host: if device {
            host
        } else {
            add(host, cost.largest)?
        },
        largest: cost.largest,
    })
}

impl Stage<'_> {
    fn nested_blocks(
        &mut self,
        backend: &impl InferenceOps,
        causal: bool,
        pinned_rows: u64,
    ) -> Result<u64> {
        let config = self.inventory.config;
        let rows = self.inventory.rows;
        let mut edge = 0;
        for block in config.blocks() {
            if block.mixer.is_attention() {
                let keys = if causal {
                    let before = self.cost.kv;
                    let keys = self.cache(block.mixer.is_sliding())?;
                    if pinned_rows > 0 {
                        let width = u64::from(config.key_value_heads) * u64::from(config.head_dim);
                        let cache = self.cost.kv - before;
                        let pinned = if block.mixer.is_sliding() && pinned_rows > 1 {
                            cache
                        } else {
                            cache.min(product(PAGE_ROWS * 8, width)?)
                        };
                        edge = add(edge, pinned)?;
                    }
                    keys
                } else {
                    rows
                };
                self.attention_slots()?;
                if !self.device || self.slices.push(block.mixer) {
                    self.workspace(backend, keys, causal)?;
                }
                if let FeedForward::RoutedShared(spec) = block.ffn {
                    self.routed(spec)?;
                }
            } else if !causal && block.mixer == Mixer::ShortConv {
                self.slices.push(block.mixer);
                if !self.convolution {
                    self.convolution = true;
                    self.scratch(product(rows, 3 * u64::from(config.hidden_size))?, 1)?;
                }
            } else {
                self.include_block(block)?;
            }
        }
        Ok(edge)
    }

    fn workspace(&mut self, backend: &impl InferenceOps, keys: u64, causal: bool) -> Result<()> {
        let config = self.inventory.config;
        let rows = self.inventory.rows;
        let spec = GqaSpec::new(
            config.attention_heads,
            config.key_value_heads,
            config.head_dim,
        )?;
        // The backend shares its score/online attention implementation across
        // visibility modes. Don't reserve a quadratic matrix for online GQA.
        if !self.device {
            if !causal {
                self.allocation(backend.cross_gqa_workspace(rows, keys, spec)?, false)?;
            }
            return Ok(());
        }
        let dim = u64::from(config.head_dim);
        let table = product(rows, dim)?;
        self.scratch(table, 2)?;
        self.cost.transfer = add(self.cost.transfer, product(table, 8)?)?;
        let scores = backend.cross_gqa_workspace(rows, keys, spec)?;
        if scores != 0 {
            self.scratch(scores, 1)?;
        } else if causal {
            // A one-row append can use eight split reductions instead.
            self.scratch(
                product(8 * (dim + 2), u64::from(config.attention_heads))?,
                1,
            )?;
            self.cost.rank = self.cost.rank.max(4);
        }
        Ok(())
    }
}
