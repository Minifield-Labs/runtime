//! Submission-owned activation slots. Reuse follows device command order, never
//! host upload order. A slot stays owned even when a later recording step fails.

use super::{AllocationClass, ExecutorError, InferenceOps, Result, Shape};

#[derive(Clone, Copy, PartialEq, Eq)]
enum SlotKind {
    Output,
    Upload,
    Zero,
}

struct Slot<Buffer> {
    shape: Shape,
    live: bool,
    kind: SlotKind,
    buffer: Option<Buffer>,
}

pub(crate) struct Scratch<Buffer> {
    slots: Vec<Slot<Buffer>>,
    pub(super) memory: Option<(usize, u64)>,
    pub(super) attention_rows: u64,
    pub(super) prefill_start: Option<u64>,
    pub(super) discard_cache: bool,
}

impl<Buffer> Default for Scratch<Buffer> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            memory: None,
            attention_rows: 0,
            prefill_start: None,
            discard_cache: false,
        }
    }
}

impl<Buffer> Scratch<Buffer> {
    pub(crate) fn buffer(&self, index: usize) -> Result<&Buffer> {
        self.slots
            .get(index)
            .filter(|s| s.live)
            .and_then(|s| s.buffer.as_ref())
            .ok_or(ExecutorError::BackendFailure(
                "scratch value is unavailable",
            ))
    }

    fn reserve(&mut self) -> Result<()> {
        self.slots
            .try_reserve(1)
            .map_err(|_| ExecutorError::ResourceLimit("scratch slot allocation failed"))
    }

    // Host writes can precede queued GPU consumers: never upload into a reused slot.
    pub(crate) fn upload<B: InferenceOps<Buffer = Buffer>>(
        &mut self,
        backend: &mut B,
        shape: Shape,
        values: &[f32],
    ) -> Result<usize> {
        self.reserve()?;
        let buffer = backend.upload_f32_classified(shape, values, AllocationClass::Scratch)?;
        let index = self.slots.len();
        self.slots.push(Slot {
            shape,
            live: true,
            kind: SlotKind::Upload,
            buffer: Some(buffer),
        });
        Ok(index)
    }

    // Initial recurrent inputs are read-only and can be shared by every
    // matching layer in this submission. Never reuse them as outputs.
    pub(super) fn zeroed<B: InferenceOps<Buffer = Buffer>>(
        &mut self,
        backend: &mut B,
        shape: Shape,
    ) -> Result<usize> {
        if let Some(index) = self
            .slots
            .iter()
            .position(|s| s.kind == SlotKind::Zero && s.shape == shape)
        {
            return Ok(index);
        }
        self.reserve()?;
        let buffer = backend.allocate_f32_classified(shape, AllocationClass::Scratch)?;
        let index = self.slots.len();
        self.slots.push(Slot {
            shape,
            live: true,
            kind: SlotKind::Zero,
            buffer: Some(buffer),
        });
        Ok(index)
    }

    pub(crate) fn release(&mut self, index: usize) -> Result<()> {
        let slot = self
            .slots
            .get_mut(index)
            .filter(|s| s.live && s.buffer.is_some())
            .ok_or(ExecutorError::BackendFailure(
                "scratch value was already released",
            ))?;
        slot.live = false;
        Ok(())
    }

    // After a confirmed fence, only queued readout sources must survive.
    // Remap their indices as we compact in place, without allocating new slots.
    pub(super) fn retain_confirmed(&mut self, mut keep: impl FnMut(usize, usize) -> bool) {
        let mut old = 0;
        let mut new = 0;
        self.slots.retain(|_| {
            let retained = keep(old, new);
            old += 1;
            new += usize::from(retained);
            retained
        });
    }

    pub(crate) fn clear(&mut self) {
        self.slots.clear();
        self.memory = None;
    }

    pub(crate) fn into_buffers(self) -> Vec<Buffer> {
        self.slots.into_iter().filter_map(|s| s.buffer).collect()
    }

    // Unlike ordinary outputs, the unused suffix of a bounded GQA working
    // pair is not overwritten. Existing free slots were fully initialized by
    // their last producer; initialize any missing slots before recording.
    pub(super) fn reserve_initialized_pair<B: InferenceOps<Buffer = Buffer>>(
        &mut self,
        backend: &mut B,
        shape: Shape,
    ) -> Result<()> {
        let available = self
            .slots
            .iter()
            .filter(|slot| !slot.live && slot.kind == SlotKind::Output && slot.shape == shape)
            .take(2)
            .count();
        for _ in available..2 {
            self.reserve()?;
            let buffer = backend.allocate_f32_classified(shape, AllocationClass::Scratch)?;
            self.slots.push(Slot {
                shape,
                live: false,
                kind: SlotKind::Output,
                buffer: Some(buffer),
            });
        }
        Ok(())
    }

    // A reserved output stays live across intervening recordings. Its producer
    // must overwrite every row before any consumer reads it.
    pub(super) fn reserve_output<B: InferenceOps<Buffer = Buffer>>(
        &mut self,
        backend: &mut B,
        shape: Shape,
    ) -> Result<usize> {
        if let Some(index) = self
            .slots
            .iter()
            .position(|s| !s.live && s.kind == SlotKind::Output && s.shape == shape)
        {
            self.slots[index].live = true;
            return Ok(index);
        }
        self.reserve()?;
        let buffer = backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
        let index = self.slots.len();
        self.slots.push(Slot {
            shape,
            live: true,
            kind: SlotKind::Output,
            buffer: Some(buffer),
        });
        Ok(index)
    }

    pub(super) fn output_mut(&mut self, index: usize) -> Result<&mut Buffer> {
        self.slots
            .get_mut(index)
            .filter(|s| s.live && s.kind == SlotKind::Output)
            .and_then(|s| s.buffer.as_mut())
            .ok_or(ExecutorError::BackendFailure(
                "scratch output is unavailable",
            ))
    }

    // Hide the destination from inputs and put it back before propagating errors.
    pub(super) fn record<B: InferenceOps<Buffer = Buffer>, T>(
        &mut self,
        backend: &mut B,
        shape: Shape,
        apply: impl FnOnce(&mut B, &mut Buffer, &mut Self) -> Result<T>,
    ) -> Result<(usize, T)> {
        let index = self.reserve_output(backend, shape)?;
        let mut buffer = self.slots[index]
            .buffer
            .take()
            .ok_or(ExecutorError::BackendFailure(
                "scratch output is unavailable",
            ))?;
        let result = apply(backend, &mut buffer, self);
        self.slots[index].buffer = Some(buffer);
        Ok((index, result?))
    }
}

pub(crate) fn compute<B: InferenceOps>(
    backend: &mut B,
    scratch: &mut Scratch<B::Buffer>,
    shape: Shape,
    apply: impl FnOnce(&B, &mut B::Buffer, &Scratch<B::Buffer>) -> Result<()>,
) -> Result<usize> {
    let (index, ()) = scratch.record(backend, shape, |b, out, s| apply(b, out, s))?;
    Ok(index)
}

pub(super) fn compute_pair<B: InferenceOps>(
    backend: &mut B,
    scratch: &mut Scratch<B::Buffer>,
    shapes: [Shape; 2],
    apply: impl FnOnce(&B, &mut B::Buffer, &mut B::Buffer, &Scratch<B::Buffer>) -> Result<()>,
) -> Result<(usize, usize)> {
    scratch.record(backend, shapes[0], |b, first, slots| {
        compute(b, slots, shapes[1], |b, second, slots| {
            apply(b, first, second, slots)
        })
    })
}
