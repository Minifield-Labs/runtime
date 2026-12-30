//! Typed asynchronous weight uploads through two pinned staging slots.

use crate::bridge::PinnedHost;
use crate::{
    Bucket, CudaBackend, CudaBuffer, Device, PendingCharge, ScratchPool, SubmissionResult,
};
use minifield_engine_api::{
    AllocationClass, CompletionPoll, DType, ExecutorError, InferenceOps, Result, Shape,
    TensorLayout, WEIGHT_CHUNK_BYTES, WeightPiece, WeightUpload,
};
use std::{cell::RefCell, rc::Rc};

pub(crate) const STAGING_SLOT_CAPACITY: u64 = WEIGHT_CHUNK_BYTES as u64;

pub(crate) struct UploadPin {
    pinned: Option<PinnedHost>,
    charge: Option<PendingCharge>,
    pool: Rc<RefCell<ScratchPool>>,
}

impl UploadPin {
    fn new(pinned: PinnedHost, charge: PendingCharge, pool: Rc<RefCell<ScratchPool>>) -> Self {
        Self {
            pinned: Some(pinned),
            charge: Some(charge),
            pool,
        }
    }

    fn discard(mut self) {
        let Some(pinned) = self.pinned.take() else {
            return;
        };
        drop(self.charge.take());
        drop(pinned);
        self.pool.borrow_mut().note_upload_pin_dropped();
    }

    fn pinned(&self) -> Result<&PinnedHost> {
        self.pinned
            .as_ref()
            .ok_or(ExecutorError::BackendFailure("CUDA upload pin missing"))
    }

    fn write(&mut self, piece: &WeightPiece<'_>) -> Result<()> {
        let pinned = self
            .pinned
            .as_mut()
            .ok_or(ExecutorError::BackendFailure("CUDA upload pin missing"))?;
        match piece {
            WeightPiece::F32(values) => pinned.write_f32(values),
            WeightPiece::U8(bytes) | WeightPiece::Dense16(bytes, _) => pinned.write_bytes(bytes),
        }
    }
}

impl Drop for UploadPin {
    fn drop(&mut self) {
        let Some(pinned) = self.pinned.take() else {
            return;
        };
        let keep = self
            .charge
            .as_ref()
            .is_some_and(|charge| charge.accounting.borrow().report.resident_weight_bytes > 0);
        drop(self.charge.take());
        if keep {
            self.pool.borrow_mut().put_upload(pinned);
        } else {
            drop(pinned);
            self.pool.borrow_mut().note_upload_pin_dropped();
        }
    }
}

impl Device {
    fn acquire_upload_pin(&self) -> Result<UploadPin> {
        let idle = self.pool.borrow_mut().take_upload();
        let reserved = {
            let mut accounting = self.accounting.borrow_mut();
            let mut pool = self.pool.borrow_mut();
            accounting.reserve_buffers(
                Bucket::Pending,
                &[STAGING_SLOT_CAPACITY],
                &mut pool,
                self.limits,
            )
        };
        let reserved = match reserved {
            Ok(reserved) => reserved,
            Err(error) => {
                if let Some(pinned) = idle {
                    self.pool.borrow_mut().put_upload(pinned);
                }
                return Err(error);
            }
        };
        let charge = PendingCharge {
            reserved,
            accounting: Rc::clone(&self.accounting),
        };
        let pinned = if let Some(pinned) = idle {
            pinned
        } else {
            if self.pool.borrow().upload_pins >= 2 {
                return Err(ExecutorError::ResourceLimit(
                    "CUDA staging slot count exhausted",
                ));
            }
            let pinned = self.raw.alloc_pinned(WEIGHT_CHUNK_BYTES)?;
            self.pool.borrow_mut().upload_pins += 1;
            pinned
        };
        Ok(UploadPin::new(pinned, charge, Rc::clone(&self.pool)))
    }
}

impl CudaBackend {
    pub(crate) fn begin_weight_upload_transaction(
        &mut self,
        shape: Shape,
        dtype: DType,
    ) -> Result<Option<Box<dyn WeightUpload<CudaBuffer>>>> {
        if !matches!(dtype, DType::F32 | DType::U8 | DType::F16 | DType::BF16) {
            return Err(ExecutorError::InvalidDType(
                "CUDA staged upload supports F32, U8, F16 or BF16",
            ));
        }
        if matches!(dtype, DType::F16 | DType::BF16) {
            if shape.rank() != 2 {
                return Err(ExecutorError::InvalidShape(
                    "dense weight requires rank two",
                ));
            }
            if !self.supports_dense_weight(dtype, shape) {
                return Err(ExecutorError::ResourceLimit(
                    "CUDA dense weight dimensions exceed u32",
                ));
            }
        }
        let layout = TensorLayout::contiguous(dtype, shape)?;
        let total_bytes = layout.byte_extent();
        let allocation_bytes =
            Bucket::Classified(AllocationClass::Weight).allocation_bytes(total_bytes)?;
        self.device.reject_trace()?;
        self.device.reap();
        let limits = self.device.limits;
        let (idle, pin_count) = {
            let pool = self.device.pool.borrow();
            (
                pool.uploads.iter().filter(|slot| slot.is_some()).count(),
                usize::from(pool.upload_pins),
            )
        };
        let new_pins = 2_usize.saturating_sub(idle);
        if pin_count + new_pins > 2
            || limits.max_allocation_bytes < STAGING_SLOT_CAPACITY
            || limits.max_allocation_bytes < allocation_bytes
            || limits.max_pending_operations < 2
        {
            return Ok(None);
        }
        let report = self.device.accounting.borrow().report;
        if report
            .pending_operations
            .checked_add(2)
            .is_none_or(|pending| pending > limits.max_pending_operations)
        {
            return Ok(None);
        }
        let live = report.total_owned_bytes()?;
        let pins_bytes = STAGING_SLOT_CAPACITY
            .checked_mul(2)
            .ok_or(ExecutorError::Overflow("CUDA staging capacity overflows"))?;
        let needed = live
            .checked_add(allocation_bytes)
            .and_then(|total| total.checked_add(pins_bytes))
            .ok_or(ExecutorError::Overflow("CUDA staging capacity overflows"))?;
        if needed > limits.max_total_bytes {
            return Ok(None);
        }
        let first_pin = self.device.acquire_upload_pin()?;
        let second_pin = match self.device.acquire_upload_pin() {
            Ok(pin) => pin,
            Err(error) => {
                first_pin.discard();
                return Err(error);
            }
        };
        let buffer = match self.allocate_uninit(shape, dtype, AllocationClass::Weight) {
            Ok(buffer) => buffer,
            Err(error) => {
                first_pin.discard();
                second_pin.discard();
                return Err(error);
            }
        };
        Ok(Some(Box::new(CudaWeightUpload {
            device: Rc::clone(&self.device),
            active: Some(ActiveUpload {
                buffer,
                pins: [Rc::new(first_pin), Rc::new(second_pin)],
                results: [None, None],
                offset: 0,
            }),
        })))
    }
}

struct CudaWeightUpload {
    device: Rc<Device>,
    active: Option<ActiveUpload>,
}

struct ActiveUpload {
    buffer: CudaBuffer,
    pins: [Rc<UploadPin>; 2],
    results: [Option<SubmissionResult>; 2],
    offset: u64,
}

impl ActiveUpload {
    fn validate(&self, device: &Device) -> Result<()> {
        device.reject_trace()?;
        if !self.buffer.lease.same_actual_instance(&device.lease) {
            return Err(ExecutorError::WrongBackend);
        }
        if self.buffer.descriptor.backend.generation != device.identity.get().generation {
            return Err(ExecutorError::StaleBuffer);
        }
        Ok(())
    }

    fn validate_piece(&self, piece: &WeightPiece<'_>) -> Result<(usize, u64, usize)> {
        let dtype = self.buffer.descriptor.layout.dtype();
        let len = match piece {
            WeightPiece::F32(values) if dtype == DType::F32 => values.len().checked_mul(4).ok_or(
                ExecutorError::Overflow("CUDA upload piece byte length overflows"),
            )?,
            WeightPiece::U8(bytes) if dtype == DType::U8 => bytes.len(),
            WeightPiece::Dense16(bytes, piece_dtype)
                if dtype == *piece_dtype && matches!(*piece_dtype, DType::F16 | DType::BF16) =>
            {
                bytes.len()
            }
            _ => {
                return Err(ExecutorError::InvalidDType(
                    "CUDA upload piece dtype differs from destination",
                ));
            }
        };
        if len == 0 || len > WEIGHT_CHUNK_BYTES {
            return Err(ExecutorError::InvalidArgument(
                "CUDA upload piece size differs from chunk",
            ));
        }
        let len_u64 = u64::try_from(len)
            .map_err(|_| ExecutorError::Overflow("CUDA upload piece byte length overflows"))?;
        let offset = self.offset;
        let end = offset
            .checked_add(len_u64)
            .ok_or(ExecutorError::Overflow("CUDA upload range overflows"))?;
        let total = self.buffer.descriptor.layout.byte_extent();
        if end > total || (len < WEIGHT_CHUNK_BYTES && end != total) {
            return Err(ExecutorError::InvalidArgument(
                "CUDA upload piece size differs from destination",
            ));
        }
        let offset_usize = usize::try_from(offset)
            .map_err(|_| ExecutorError::Overflow("CUDA upload offset exceeds address space"))?;
        Ok((len, end, offset_usize))
    }

    fn ready(&mut self, slot: usize) -> Result<bool> {
        for result in &self.results {
            if let Some(result) = result.as_ref()
                && let Some(Err(error)) = result.get()
            {
                return Err(error.clone());
            }
        }
        if let Some(result) = self.results[slot].as_ref() {
            match result.get().cloned() {
                Some(Ok(())) => self.results[slot] = None,
                Some(Err(error)) => return Err(error),
                None => return Ok(false),
            }
        }
        Ok(true)
    }

    fn ready_all(&mut self) -> Result<bool> {
        let first = self.ready(0)?;
        let second = self.ready(1)?;
        Ok(first && second)
    }

    fn stage_piece(
        &mut self,
        device: &Device,
        slot: usize,
        len: usize,
        offset_usize: usize,
        end: u64,
        piece: &WeightPiece<'_>,
    ) -> Result<()> {
        let Some(pin) = Rc::get_mut(&mut self.pins[slot]) else {
            return Err(ExecutorError::BackendFailure(
                "CUDA upload pin still referenced",
            ));
        };
        pin.write(piece)?;
        let raw = self.buffer.allocation.raw()?;
        let pinned = self.pins[slot].pinned()?;
        let mut submission = device.prepare_submission_reaped()?;
        submission.upload = Some((
            Rc::clone(&self.buffer.allocation),
            Rc::clone(&self.pins[slot]),
        ));
        let copied = device.raw.upload_pinned(raw, offset_usize, pinned, len);
        #[cfg(all(test, target_os = "linux"))]
        let copied = copied.and_then(|()| tests::fail_after_copy(device));
        // A copy error does not prove the stream is done with these buffers.
        // Keep it separate from the retirement result so the event is still polled.
        let retirement = device.record_submission(submission);
        copied?;
        self.results[slot] = Some(retirement?);
        self.offset = end;
        Ok(())
    }

    fn stage(&mut self, device: &Device, piece: &WeightPiece<'_>) -> Result<bool> {
        self.validate(device)?;
        let (len, end, offset_usize) = self.validate_piece(piece)?;
        let slot = usize::from((self.offset / STAGING_SLOT_CAPACITY) % 2 != 0);
        device.reap();
        if !self.ready(slot)? {
            return Ok(false);
        }
        if device.accounting.borrow().report.pending_operations
            >= device.limits.max_pending_operations
        {
            return Ok(false);
        }
        if matches!(piece, WeightPiece::Dense16(..)) {
            piece.validate_dense16()?;
        }
        self.stage_piece(device, slot, len, offset_usize, end, piece)?;
        Ok(true)
    }

    fn finish(&mut self, device: &Device) -> Result<bool> {
        self.validate(device)?;
        device.reap();
        if !self.ready_all()? {
            return Ok(false);
        }
        if self.offset != self.buffer.descriptor.layout.byte_extent() {
            return Err(ExecutorError::InvalidArgument(
                "staged upload byte count differs from destination",
            ));
        }
        Ok(true)
    }
}

impl WeightUpload<CudaBuffer> for CudaWeightUpload {
    fn stage(&mut self, piece: WeightPiece<'_>) -> CompletionPoll<()> {
        let Some(mut active) = self.active.take() else {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        };
        match active.stage(&self.device, &piece) {
            Ok(true) => {
                self.active = Some(active);
                CompletionPoll::Ready(Ok(()))
            }
            Ok(false) => {
                self.active = Some(active);
                CompletionPoll::Pending
            }
            Err(error) => CompletionPoll::Ready(Err(error)),
        }
    }

    fn finish(&mut self) -> CompletionPoll<CudaBuffer> {
        let Some(mut active) = self.active.take() else {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        };
        match active.finish(&self.device) {
            Ok(true) => CompletionPoll::Ready(Ok(active.buffer)),
            Ok(false) => {
                self.active = Some(active);
                CompletionPoll::Pending
            }
            Err(error) => CompletionPoll::Ready(Err(error)),
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::graph::Fault;
    use minifield_engine_api::{ResourceLimits, ResourceReport};
    use std::time::{Duration, Instant};

    const COPY_FAILURE: ExecutorError =
        ExecutorError::BackendFailure("injected CUDA pinned HtoD copy failure");

    pub(super) fn fail_after_copy(device: &Device) -> Result<()> {
        if let Fault::WeightUpload { fail_record } = device.graphs.fault.get() {
            device.graphs.fault.set(if fail_record {
                Fault::Record
            } else {
                Fault::None
            });
            return Err(COPY_FAILURE);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires real native CUDA device"]
    fn staged_upload_copy_error_retires_or_quarantines() -> Result<()> {
        let limits = ResourceLimits {
            max_allocation_bytes: STAGING_SLOT_CAPACITY,
            max_total_bytes: 4 * STAGING_SLOT_CAPACITY,
            max_pending_operations: 2,
        };
        let mut gpu = CudaBackend::new(80, limits)?;
        let baseline = gpu.resource_report();
        let shape = Shape::new(&[4])?;
        let bytes = [17, 29, 41, 53];
        for (fail_record, fail_query) in [(false, false), (true, false), (false, true)] {
            let mut upload = gpu
                .begin_weight_upload(shape, DType::U8)?
                .ok_or(ExecutorError::ResourceLimit("expected staged upload"))?;
            gpu.device
                .graphs
                .fault
                .set(Fault::WeightUpload { fail_record });
            assert_eq!(
                upload.stage(WeightPiece::U8(&bytes)),
                CompletionPoll::Ready(Err(COPY_FAILURE))
            );
            assert_eq!(
                upload.stage(WeightPiece::U8(&bytes)),
                CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
            );
            assert!(matches!(
                upload.finish(),
                CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
            ));
            drop(upload);

            let held = ResourceReport {
                resident_weight_bytes: 4,
                pending_operation_bytes: STAGING_SLOT_CAPACITY,
                scratch_bytes: STAGING_SLOT_CAPACITY,
                pending_operations: u32::from(!fail_record),
                ..baseline
            };
            if !fail_record {
                gpu.device.graphs.fault.set(Fault::HoldEvent);
            }
            assert_eq!(gpu.resource_report(), held);
            assert!(gpu.begin_weight_upload(shape, DType::U8)?.is_none());

            if fail_query {
                gpu.device.graphs.fault.set(Fault::Query);
                let quarantined = ResourceReport {
                    pending_operations: 0,
                    ..held
                };
                assert_eq!(gpu.resource_report(), quarantined);
                assert_eq!(gpu.resource_report(), quarantined);
            }
            if fail_record || fail_query {
                // Only a later, successfully observed boundary can release quarantine.
                gpu.device.graphs.fault.set(Fault::HoldEvent);
                drop(gpu.fence()?);
                assert_eq!(
                    gpu.resource_report(),
                    ResourceReport {
                        pending_operations: 1,
                        ..held
                    }
                );
            }
            gpu.device.graphs.fault.set(Fault::None);
            let start = Instant::now();
            while gpu.resource_report().pending_operations != 0 {
                assert!(
                    start.elapsed() < Duration::from_secs(5),
                    "retirement stalled"
                );
                std::thread::yield_now();
            }
            assert_eq!(gpu.resource_report(), baseline);
        }
        Ok(())
    }
}
