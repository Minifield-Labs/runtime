//! Submission-owned activation slots. Reuse follows device command order, never
//! host upload order. A slot stays owned even when a later recording step fails.

use super::{AllocationClass, ExecutorError, InferenceOps, Result, Shape};

struct Slot<Buffer> {
    shape: Shape,
    live: bool,
    uploaded: bool,
    buffer: Option<Buffer>,
}

pub(crate) struct Scratch<Buffer> {
    slots: Vec<Slot<Buffer>>,
}

impl<Buffer> Default for Scratch<Buffer> {
    fn default() -> Self {
        Self { slots: Vec::new() }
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
            uploaded: true,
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

    pub(crate) fn clear(&mut self) {
        self.slots.clear();
    }

    pub(crate) fn into_buffers(self) -> Vec<Buffer> {
        self.slots.into_iter().filter_map(|s| s.buffer).collect()
    }

    // Reserve each destination before the next one, hide it from inputs, and put
    // it back before propagating errors. The callback must overwrite every row.
    pub(super) fn record<B: InferenceOps<Buffer = Buffer>, T>(
        &mut self,
        backend: &mut B,
        shape: Shape,
        apply: impl FnOnce(&mut B, &mut Buffer, &mut Self) -> Result<T>,
    ) -> Result<(usize, T)> {
        let (index, mut buffer) = if let Some(index) = self
            .slots
            .iter()
            .position(|s| !s.live && !s.uploaded && s.shape == shape)
        {
            let slot = &mut self.slots[index];
            slot.live = true;
            (
                index,
                slot.buffer.take().ok_or(ExecutorError::BackendFailure(
                    "scratch output is unavailable",
                ))?,
            )
        } else {
            self.reserve()?;
            let buffer = backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
            let index = self.slots.len();
            self.slots.push(Slot {
                shape,
                live: true,
                uploaded: false,
                buffer: None,
            });
            (index, buffer)
        };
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
