//! Nonblocking CUDA submission observation and abandoned-task ownership.

use crate::{Bucket, CudaBuffer, Device, Submission, bridge};
use minifield_engine_api::{
    CompletionPoll, ExecutorError, FenceRetirement, InferenceCompletion, Result,
    RetirementRejection,
};
use std::{cell::RefCell, rc::Rc};

/// One submitted native CUDA completion boundary backed by a CUDA event.
pub struct CudaFence {
    device: Rc<Device>,
    submission: Rc<Submission>,
    consumed: bool,
}

impl CudaFence {
    pub(crate) fn new(device: Rc<Device>, submission: Rc<Submission>) -> Self {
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
        match self.submission.poll() {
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
    submission: Rc<Submission>,
    staging: Option<bridge::PinnedHost>,
    bytes: u64,
    reserved: u64,
    consumed: bool,
}

impl CudaReadback {
    pub(crate) fn new(
        device: Rc<Device>,
        submission: Rc<Submission>,
        staging: bridge::PinnedHost,
        bytes: u64,
        reserved: u64,
    ) -> Self {
        Self {
            device,
            submission,
            staging: Some(staging),
            bytes,
            reserved,
            consumed: false,
        }
    }

    fn release(&mut self) {
        if self.reserved > 0 {
            self.device
                .accounting
                .borrow_mut()
                .subtract(Bucket::Pending, self.reserved);
            self.reserved = 0;
        }
        self.staging = None;
    }
}

impl Drop for CudaReadback {
    fn drop(&mut self) {
        self.release();
    }
}

impl InferenceCompletion for CudaReadback {
    type Output = Vec<f32>;

    fn poll_step(&mut self) -> CompletionPoll<Vec<f32>> {
        if self.consumed {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        }
        self.device.reap();
        let Some(result) = self.submission.poll() else {
            return CompletionPoll::Pending;
        };
        self.consumed = true;
        let output = result.and_then(|()| {
            let staging = self.staging.as_ref().ok_or(ExecutorError::BackendFailure(
                "CUDA readback staging missing",
            ))?;
            let length = usize::try_from(self.bytes)
                .map_err(|_| ExecutorError::ResourceLimit("CUDA readback exceeds address space"))?;
            staging.read_f32_completed(length)
        });
        self.release();
        CompletionPoll::Ready(output)
    }

    fn cancel(&mut self) -> Result<()> {
        if self.consumed {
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
