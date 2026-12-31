//! Nonblocking CUDA submission observation and abandoned-task ownership.

use crate::{CudaBuffer, Device, ReadbackStaging, SubmissionResult};
use minifield_engine_api::{
    CompletionPoll, ExecutorError, FenceRetirement, InferenceCompletion, Result,
    RetirementRejection,
};
use std::{cell::RefCell, rc::Rc};

/// One submitted native CUDA completion boundary backed by a CUDA event.
pub struct CudaFence {
    device: Rc<Device>,
    submission: SubmissionResult,
    consumed: bool,
}

impl CudaFence {
    pub(crate) fn new(device: Rc<Device>, submission: SubmissionResult) -> Self {
        Self {
            device,
            submission,
            consumed: false,
        }
    }
}

impl InferenceCompletion for CudaFence {
    type Output = ();

    fn poll_step(&mut self) -> CompletionPoll<()> {
        if self.consumed {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        }
        self.device.reap();
        match self.submission.get().cloned() {
            Some(result) => {
                self.consumed = true;
                CompletionPoll::Ready(result)
            }
            None => CompletionPoll::Pending,
        }
    }

    fn cancel(&mut self) -> Result<()> {
        if self.consumed {
            return Err(ExecutorError::CompletionConsumed);
        }
        Err(ExecutorError::Unsupported(
            "submitted CUDA work cannot be cancelled",
        ))
    }
}

/// Snapshot readback backed by pinned host staging and a CUDA event.
pub struct CudaReadback {
    device: Rc<Device>,
    submission: SubmissionResult,
    staging: Option<Rc<ReadbackStaging>>,
}

impl CudaReadback {
    pub(crate) fn new(
        device: Rc<Device>,
        submission: SubmissionResult,
        staging: Rc<ReadbackStaging>,
    ) -> Self {
        Self {
            device,
            submission,
            staging: Some(staging),
        }
    }
}

impl InferenceCompletion for CudaReadback {
    type Output = Vec<f32>;

    fn poll_step(&mut self) -> CompletionPoll<Vec<f32>> {
        let Some(staging) = self.staging.as_ref() else {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        };
        self.device.reap();
        let Some(result) = self.submission.get().cloned() else {
            return CompletionPoll::Pending;
        };
        let output = result.and_then(|()| staging.pinned.read_f32_completed(staging.bytes));
        // Reuse only after a successful copy-out and release by the submission.
        // Failed or abandoned work follows the ordinary retirement path.
        let retired = self.staging.take().and_then(Rc::into_inner);
        if output.is_ok()
            && let Some(staging) = retired
        {
            let capacity = staging.charge.reserved - staging.bytes as u64;
            self.device.pool.borrow_mut().put_readback(
                staging.pool_epoch,
                capacity,
                staging.pinned,
            );
        }
        CompletionPoll::Ready(output)
    }

    fn cancel(&mut self) -> Result<()> {
        if self.staging.is_none() {
            return Err(ExecutorError::CompletionConsumed);
        }
        Err(ExecutorError::Unsupported(
            "submitted CUDA readback cannot be cancelled",
        ))
    }
}

struct Retired {
    fence: CudaFence,
    _retained: Vec<CudaBuffer>,
}

/// Backend-owned unresolved fences, including rejected ownership payloads.
pub struct CudaFenceRetirement {
    device: Rc<Device>,
    retired: RefCell<Vec<Retired>>,
    rejected: RefCell<Vec<Retired>>,
}

impl CudaFenceRetirement {
    pub(crate) fn new(device: Rc<Device>) -> Self {
        Self {
            device,
            retired: RefCell::new(Vec::new()),
            rejected: RefCell::new(Vec::new()),
        }
    }

    fn poll(entries: &RefCell<Vec<Retired>>) {
        entries
            .borrow_mut()
            .retain_mut(|entry| matches!(entry.fence.poll_step(), CompletionPoll::Pending));
    }
}

impl FenceRetirement<CudaFence, CudaBuffer> for CudaFenceRetirement {
    fn retire(
        &self,
        fence: CudaFence,
        retained: Vec<CudaBuffer>,
    ) -> core::result::Result<(), RetirementRejection<CudaFence, CudaBuffer>> {
        let foreign = !fence.device.lease.same_actual_instance(&self.device.lease)
            || retained
                .iter()
                .any(|b| !b.lease.same_actual_instance(&self.device.lease));
        if foreign {
            return Err(RetirementRejection::new(
                ExecutorError::WrongBackend,
                fence,
                retained,
            ));
        }
        self.retired.borrow_mut().push(Retired {
            fence,
            _retained: retained,
        });
        Ok(())
    }

    fn quarantine_rejected(&self, rejected: RetirementRejection<CudaFence, CudaBuffer>) {
        let (_, fence, retained) = rejected.into_parts();
        self.rejected.borrow_mut().push(Retired {
            fence,
            _retained: retained,
        });
    }

    fn poll_retired(&self) {
        Self::poll(&self.retired);
        Self::poll(&self.rejected);
    }

    fn has_unresolved(&self) -> bool {
        !self.retired.borrow().is_empty() || !self.rejected.borrow().is_empty()
    }
}
