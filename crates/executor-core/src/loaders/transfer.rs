//! One private ranged output, with a writer and retirement queue per destination.

use std::rc::Rc;

use minifield_engine_api::{
    CompletionPoll, FenceRetirement, InferenceCompletion, RangedWeightOps, Result, Shape,
    WeightChunk,
};

use super::{LoadedTensor, StorageDType, publication::Publication};

struct Lane<B: RangedWeightOps> {
    slot: usize,
    writer: B::WeightWriter,
    fence: Option<B::Fence>,
    retirement: Rc<B::FenceRetirement>,
}

pub(super) struct Writers<B: RangedWeightOps, const N: usize> {
    lanes: [Option<Lane<B>>; N],
}

impl<B: RangedWeightOps, const N: usize> Writers<B, N> {
    pub(super) fn new() -> Self {
        Self {
            lanes: [const { None }; N],
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.lanes.iter().all(Option::is_none)
    }

    pub(super) fn begin(
        &mut self,
        backends: [&B; N],
        slots: [Option<usize>; N],
        shape: Shape,
        storage: StorageDType,
    ) -> Result<()> {
        for (lane, slot) in slots.into_iter().enumerate() {
            if let Some(slot) = slot {
                let backend = backends[lane];
                self.lanes[lane] = Some(Lane {
                    slot,
                    writer: backend.begin_weight(shape, storage.promoted_upload().as_dtype())?,
                    fence: None,
                    retirement: backend.fence_retirement(),
                });
            }
        }
        Ok(())
    }

    pub(super) fn append(
        &mut self,
        backends: [&B; N],
        offset: u64,
        chunk: WeightChunk<'_>,
    ) -> Result<()> {
        for (backend, lane) in backends.into_iter().zip(&mut self.lanes) {
            if let Some(output) = lane {
                output.fence = Some(backend.append_weight(&mut output.writer, offset, chunk)?);
            }
        }
        Ok(())
    }

    pub(super) fn pending(&self) -> bool {
        self.lanes
            .iter()
            .flatten()
            .any(|output| output.fence.is_some())
    }

    // A completed lane must not be polled twice while a sibling is pending.
    pub(super) fn poll(&mut self) -> Result<bool> {
        let mut pending = false;
        for output in self.lanes.iter_mut().flatten() {
            if let Some(fence) = &mut output.fence {
                match fence.poll_step() {
                    CompletionPoll::Pending => pending = true,
                    CompletionPoll::Ready(result) => {
                        output.fence = None;
                        result?;
                    }
                }
            }
        }
        Ok(!pending)
    }

    pub(super) fn finish(
        &mut self,
        backends: [&B; N],
        publications: &mut [Publication<B::Fence, B::Buffer>; N],
        name: &mut String,
        storage: StorageDType,
        source: Shape,
    ) -> Result<()> {
        let mut targets = self
            .lanes
            .iter_mut()
            .enumerate()
            .filter_map(|(lane, output)| output.take().map(|output| (lane, output)))
            .peekable();
        while let Some((lane, output)) = targets.next() {
            let buffer = backends[lane].finish_weight(output.writer)?;
            let name = if targets.peek().is_some() {
                name.clone()
            } else {
                core::mem::take(name)
            };
            let shape = publications[lane]
                .layout(output.slot)
                .output_shape(source)?;
            let loaded = LoadedTensor::new(
                name,
                storage,
                source,
                shape,
                storage.promoted_upload(),
                buffer,
            );
            publications[lane].stage(output.slot, loaded)?;
        }
        Ok(())
    }
}

impl<B: RangedWeightOps, const N: usize> Drop for Writers<B, N> {
    fn drop(&mut self) {
        // Each submission owns its destination and transfer storage even when
        // a later append to a different lane failed before returning a fence.
        for output in self.lanes.iter_mut().flatten() {
            if let Some(fence) = output.fence.take()
                && let Err(rejected) = output.retirement.retire(fence, Vec::new())
            {
                output.retirement.quarantine_rejected(rejected);
            }
        }
    }
}
