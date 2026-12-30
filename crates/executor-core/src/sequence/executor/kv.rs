//! Packed causal storage. All layers with the same retention rule share a slot
//! and one range reservation. A pin starts out covering both the inputs and the
//! entire proposed append. Only publication after the fence narrows it to the
//! new visible history. Prefix clones share that pin, not a mutable cursor.

use super::{
    ExecutorError, InferenceOps, LayerKind, ModelContext, Result, SequenceModelConfig, SharedModel,
};
use minifield_engine_api::{
    GqaSpec, KV_GROUP_SIZE, KV_PAGE_ROWS, KvLayout, KvOps, KvRead, KvSlot, KvWrite,
};
use std::{
    cell::{Cell, RefCell},
    rc::{Rc, Weak},
};

fn index(n: u64) -> Result<u32> {
    u32::try_from(n).map_err(|_| ExecutorError::Overflow("packed KV position exceeds u32"))
}

fn ops<B: InferenceOps>(backend: &B) -> Result<&dyn KvOps<B::Buffer>> {
    backend
        .kv_ops()
        .ok_or(ExecutorError::Unsupported("backend lacks packed causal KV"))
}

fn layout(config: &SequenceModelConfig, limit: u64, kind: LayerKind) -> Result<KvLayout> {
    let sliding = kind.is_sliding();
    let count = config
        .layers
        .iter()
        .filter(|layer| layer.is_attention() && layer.is_sliding() == sliding)
        .count();
    let capacity = if sliding {
        let window = config
            .sliding_window
            .ok_or(ExecutorError::InvalidShape("missing sliding window"))?;
        let page = u64::from(KV_PAGE_ROWS);
        limit.min((u64::from(window - 1) + page).div_ceil(page) * page)
    } else {
        limit
    };
    let layout = KvLayout::new(
        index(capacity)?,
        index(count as u64)?,
        config.key_value_heads,
        config.head_dim,
    )?;
    Ok(if sliding {
        layout.with_circular()
    } else {
        layout
    })
}

pub(super) fn validate<B: InferenceOps>(
    backend: &B,
    config: &SequenceModelConfig,
    limit: u64,
) -> Result<()> {
    for sliding in [false, true] {
        if let Some(&kind) = config
            .layers
            .iter()
            .find(|layer| layer.is_attention() && layer.is_sliding() == sliding)
        {
            if !config.head_dim.is_multiple_of(KV_GROUP_SIZE) {
                return Err(ExecutorError::Unsupported(
                    "INT8 KV requires a multiple of 64 per attention head",
                ));
            }
            ops(backend)?;
            index(limit)?;
            layout(config, limit, kind)?;
        }
    }
    Ok(())
}

pub(super) type Trims<B> = RefCell<Vec<Weak<Pool<B>>>>;

pub(super) struct Pool<B: InferenceOps> {
    slot: KvSlot,
    model: Weak<SharedModel<B>>,
    pins: RefCell<Vec<Weak<Pin<B>>>>,
}

impl<B: InferenceOps> Pool<B> {
    // All surviving rows must fit in a single contiguous absolute interval.
    // This also excludes overwriting a snapshot across a physical ring wrap.
    fn available(&self, base: u32, end: u32) -> bool {
        if base < self.slot.protected_rows() {
            return false;
        }
        let floor = end.saturating_sub(self.slot.layout().capacity());
        self.pins
            .borrow()
            .iter()
            .filter_map(Weak::upgrade)
            .all(|pin| pin.end <= base && (pin.start.get() == pin.end || pin.start.get() >= floor))
    }

    fn trim(&self, backend: &B) -> Result<()> {
        let high = self
            .pins
            .borrow()
            .iter()
            .filter_map(Weak::upgrade)
            .filter(|pin| pin.start.get() != pin.end)
            .map(|pin| pin.end)
            .max()
            .unwrap_or(0)
            .min(self.slot.layout().capacity());
        if high < self.slot.backed_rows() {
            ops(backend)?.resize(&self.slot, high)?;
        }
        Ok(())
    }
}

// Allocation may unwind under an exclusive backend borrow. Defer only the
// shrink, never reuse a reservation before its submission has retired.
pub(super) fn flush<B: InferenceOps>(context: &ModelContext<B>) -> Result<()> {
    let mut pending = context.trims.borrow_mut();
    if !pending.is_empty() {
        let backend = context.borrow_backend()?;
        while let Some(weak) = pending.last() {
            if let Some(pool) = weak.upgrade() {
                pool.trim(&*backend)?;
            }
            pending.pop();
        }
    }
    Ok(())
}

pub(super) struct Pin<B: InferenceOps> {
    pool: Rc<Pool<B>>,
    start: Cell<u32>,
    end: u32,
    window: Option<u32>,
}

impl<B: InferenceOps> Drop for Pin<B> {
    fn drop(&mut self) {
        let pool = &self.pool;
        pool.pins.borrow_mut().retain(|pin| pin.strong_count() != 0);
        if pool.pins.borrow().is_empty() || self.end < pool.slot.backed_rows() {
            return;
        }
        if let Some(model) = pool.model.upgrade() {
            if let Ok(backend) = model.backend.try_borrow()
                && pool.trim(&*backend).is_ok()
            {
                return;
            }
            model.trims.borrow_mut().push(Rc::downgrade(pool));
        }
    }
}

pub(super) struct Layer<B: InferenceOps> {
    pin: Rc<Pin<B>>,
    ordinal: u32,
    length: u32,
}

struct Group<B: InferenceOps> {
    pin: Rc<Pin<B>>,
    next: u32,
}

pub(super) struct Groups<B: InferenceOps>([Option<Group<B>>; 2]);

impl<B: InferenceOps> Groups<B> {
    pub(super) fn new() -> Self {
        Self([None, None])
    }

    pub(super) fn stage(
        &mut self,
        context: &ModelContext<B>,
        backend: &B,
        kind: LayerKind,
        prior: Option<&Layer<B>>,
        rows: u64,
    ) -> Result<Layer<B>> {
        self.stage_inner(context, backend, kind, prior, rows, false)
    }

    // Only after all groups passed exclusive_append. No branch allocation
    // is possible here: the old visible rows must stay in the same pool.
    pub(super) fn stage_exclusive(
        &mut self,
        context: &ModelContext<B>,
        backend: &B,
        kind: LayerKind,
        prior: &Layer<B>,
    ) -> Result<Layer<B>> {
        self.stage_inner(context, backend, kind, Some(prior), 1, true)
    }

    fn stage_inner(
        &mut self,
        context: &ModelContext<B>,
        backend: &B,
        kind: LayerKind,
        prior: Option<&Layer<B>>,
        rows: u64,
        exclusive: bool,
    ) -> Result<Layer<B>> {
        let sliding = kind.is_sliding();
        let entry = &mut self.0[usize::from(sliding)];
        let base = prior.map_or(0, |layer| layer.length);
        let group = if let Some(group) = entry {
            group
        } else {
            let end = index(context.checked_length(u64::from(base), rows)?)?;
            let ops = ops(backend)?;
            let pool = match prior {
                Some(layer) if rows == 0 || layer.pin.pool.available(base, end) => {
                    Rc::clone(&layer.pin.pool)
                }
                _ if exclusive => {
                    return Err(ExecutorError::InvalidArgument(
                        "packed KV append is not exclusive",
                    ));
                }
                _ => {
                    let slot = if let Some(layer) = prior
                        && !sliding
                        && base >= KV_PAGE_ROWS
                    {
                        ops.reserve_branch(layer.slot(), base, context.kv)?
                    } else {
                        let layout =
                            layout(context.config(), context.limits.max_logical_tokens, kind)?;
                        ops.reserve(layout, context.kv)?
                    };
                    Rc::new(Pool {
                        slot,
                        model: Rc::downgrade(&context.model),
                        pins: RefCell::new(Vec::new()),
                    })
                }
            };
            let window = if sliding {
                context.config().sliding_window
            } else {
                None
            };
            let start = visible(base, window);
            let pin = Rc::new(Pin {
                pool,
                start: Cell::new(start),
                end,
                window,
            });
            pin.pool.pins.borrow_mut().push(Rc::downgrade(&pin));
            let slot = &pin.pool.slot;
            let needed = end.min(slot.layout().capacity());
            if needed > slot.backed_rows() {
                ops.resize(slot, needed)?;
            }
            entry.insert(Group { pin, next: 0 })
        };
        let ordinal = group.next;
        group.next += 1;
        Ok(Layer {
            pin: Rc::clone(&group.pin),
            ordinal,
            length: base,
        })
    }
}

fn visible(length: u32, window: Option<u32>) -> u32 {
    window.map_or(0, |w| length.saturating_sub(w - 1))
}

impl<B: InferenceOps> Layer<B> {
    pub(super) fn slot(&self) -> &KvSlot {
        &self.pin.pool.slot
    }

    pub(super) fn exclusive_append(&self) -> bool {
        // Each layer has a reference to its group's pin. A distinct sibling
        // pin can allow this range but still shares the pool.
        self.ordinal != 0
            || (Rc::strong_count(&self.pin.pool) == 1
                && Rc::strong_count(&self.pin) == self.slot().layout().layers() as usize
                && self
                    .length
                    .checked_add(1)
                    .is_some_and(|end| self.pin.pool.available(self.length, end)))
    }

    pub(super) fn staged(&self, base: u64, end: u64) -> bool {
        u64::from(self.length) == base && u64::from(self.pin.end) == end
    }

    pub(super) fn replay(&mut self) {
        self.length = self.pin.end;
    }

    pub(super) fn valid(&self, kind: LayerKind, length: u64) -> bool {
        let slot = &self.pin.pool.slot;
        self.length == self.pin.end
            && u64::from(self.length) == length
            && self.ordinal < slot.layout().layers()
            && slot.layout().circular() == kind.is_sliding()
            && (visible(self.length, self.pin.window) == self.length
                || slot.backed_rows() >= self.length.min(slot.layout().capacity()))
    }

    pub(super) fn publish(&self) {
        if self.ordinal == 0 {
            self.pin.start.set(visible(self.length, self.pin.window));
        }
    }

    pub(super) fn retain(self, context: &ModelContext<B>) {
        if self.ordinal == 0 {
            context.retired_kv.borrow_mut().push(self.pin);
        }
    }

    pub(super) fn copy_from(&self, backend: &B, old: &Self) -> Result<()> {
        let start = self.pin.start.get();
        if self.ordinal == 0 && start < self.length && !Rc::ptr_eq(&old.pin.pool, &self.pin.pool) {
            ops(backend)?.copy_range(
                &old.pin.pool.slot,
                &self.pin.pool.slot,
                start,
                self.length - start,
            )?;
        }
        Ok(())
    }

    pub(super) fn attend(
        &mut self,
        backend: &B,
        out: &mut B::Buffer,
        [query, key, value]: [&B::Buffer; 3],
        rows: u64,
        spec: GqaSpec,
        mut status: Option<&mut minifield_engine_api::VerificationStatus>,
    ) -> Result<()> {
        let ops = ops(backend)?;
        let slot = &self.pin.pool.slot;
        let count = index(rows)?;
        let end = self
            .length
            .checked_add(count)
            .filter(|&end| end <= self.pin.end)
            .ok_or(ExecutorError::OutOfBounds(
                "packed KV append exceeds reservation",
            ))?;
        let mut offset = 0;
        while self.length < end {
            let start = self.length;
            let rows = if self.pin.window.is_some() {
                (end - start).min(KV_PAGE_ROWS)
            } else {
                end - start
            };
            let write = KvWrite {
                slot,
                layer: self.ordinal,
                start,
                rows,
                input_offset: offset,
            };
            let read = KvRead {
                slot,
                layer: self.ordinal,
                first_visible: visible(start, self.pin.window),
                query_start: start,
                rows,
                query_offset: offset,
                output_offset: offset,
            };
            if let Some(local) = status.as_deref_mut() {
                ops.decode_int8_row(out, [query, key, value], write, read, spec, local)?;
            } else {
                if count == 1 && start > 0 {
                    ops.kv_append_int8_indirect(&[write], key, value)?;
                } else {
                    ops.kv_append_int8(write, key, value)?;
                }
                ops.causal_gqa_int8(out, query, read, spec)?;
            }
            self.length += rows;
            offset += rows;
        }
        Ok(())
    }
}
