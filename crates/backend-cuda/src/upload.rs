//! Typed asynchronous weight uploads through two pinned staging slots.

use crate::bridge::PinnedHost;
use crate::{
    Bucket, CudaBackend, CudaBuffer, Device, PendingCharge, ScratchPool, Submission,
    SubmissionResult,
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
            .is_some_and(|charge| charge.accounting.borrow().has_live_weights());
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
        self.device.raw.require_allocation_context()?;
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
        // Evict before acquiring either pin. Both cached pins, if present,
        // will transfer their existing charges to this transaction. With
        // no intervening reap, its later allocations cannot require eviction.
        self.device.pool.borrow_mut().evict_to_fit(
            limits.max_total_bytes - needed + idle as u64 * STAGING_SLOT_CAPACITY,
            true,
        )?;
        let first_pin = self.device.acquire_upload_pin()?;
        let second_pin = match self.device.acquire_upload_pin() {
            Ok(pin) => pin,
            Err(error) => {
                first_pin.discard();
                return Err(error);
            }
        };
        let buffer =
            match self.allocate_after_reap(shape, dtype, AllocationClass::Weight, None, false) {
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
                offset: 0,
            }),
            submissions: UploadSubmissions::default(),
        })))
    }
}

struct CudaWeightUpload {
    device: Rc<Device>,
    active: Option<ActiveUpload>,
    submissions: UploadSubmissions,
}

struct ActiveUpload {
    buffer: CudaBuffer,
    pins: [Rc<UploadPin>; 2],
    offset: u64,
}

struct UploadSubmission {
    serial: u64,
    retirement: Result<SubmissionResult>,
}

impl UploadSubmission {
    fn result(&self) -> Option<Result<()>> {
        match &self.retirement {
            Ok(result) => result.get().cloned(),
            Err(error) => Some(Err(error.clone())),
        }
    }
}

#[derive(Default)]
struct UploadSubmissions {
    slots: [Option<UploadSubmission>; 2],
    first_abort_failure: Option<ExecutorError>,
    abort_reported: bool,
}

impl UploadSubmissions {
    fn record(&mut self, device: &Device, slot: usize, submission: Submission) -> Result<()> {
        let serial = submission.serial;
        let retirement = device.record_submission(submission);
        let result = retirement.as_ref().map(|_| ()).map_err(Clone::clone);
        self.slots[slot] = Some(UploadSubmission { serial, retirement });
        result
    }

    fn ready(&mut self, slots: std::ops::RangeInclusive<usize>) -> Result<bool> {
        let mut ready = true;
        for (index, entry) in self.slots.iter_mut().enumerate() {
            if let Some(submission) = entry {
                match submission.result() {
                    Some(Err(error)) => return Err(error),
                    Some(Ok(())) if slots.contains(&index) => *entry = None,
                    None if slots.contains(&index) => ready = false,
                    _ => {}
                }
            }
        }
        Ok(ready)
    }

    fn poll_abort(&mut self, device: &Device) -> CompletionPoll<()> {
        if self.slots.iter().all(Option::is_none) {
            return CompletionPoll::Ready(Ok(()));
        }
        device.reap();
        let mut pending = false;
        let mut quarantined = None;
        for entry in &mut self.slots {
            let Some(submission) = entry else {
                continue;
            };
            match submission.result() {
                None => pending = true,
                Some(Ok(())) => *entry = None,
                Some(Err(error)) => {
                    // A later boundary can release storage without erasing the
                    // earlier error. Keep the first error across Pending polls.
                    let retained = device
                        .pending
                        .borrow()
                        .iter()
                        .any(|queued| queued.serial == submission.serial);
                    if self.abort_reported {
                        if retained {
                            quarantined.get_or_insert(error);
                        }
                    } else {
                        self.first_abort_failure.get_or_insert(error);
                    }
                    if !retained {
                        *entry = None;
                    }
                }
            }
        }
        if pending {
            CompletionPoll::Pending
        } else {
            self.abort_reported = true;
            let failure = self.first_abort_failure.take().or(quarantined);
            CompletionPoll::Ready(failure.map_or(Ok(()), Err))
        }
    }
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

    fn stage(
        &mut self,
        device: &Device,
        submissions: &mut UploadSubmissions,
        piece: &WeightPiece<'_>,
    ) -> Result<bool> {
        self.validate(device)?;
        let (len, end, offset_usize) = self.validate_piece(piece)?;
        let slot = usize::from((self.offset / STAGING_SLOT_CAPACITY) % 2 != 0);
        device.reap();
        if !submissions.ready(slot..=slot)? {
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
        let retirement = submissions.record(device, slot, submission);
        copied.and(retirement)?;
        self.offset = end;
        Ok(true)
    }

    fn finish(&self, device: &Device, submissions: &mut UploadSubmissions) -> Result<bool> {
        self.validate(device)?;
        device.reap();
        if !submissions.ready(0..=1)? {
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
        match active.stage(&self.device, &mut self.submissions, &piece) {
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
        let Some(active) = self.active.take() else {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        };
        match active.finish(&self.device, &mut self.submissions) {
            Ok(true) => CompletionPoll::Ready(Ok(active.buffer)),
            Ok(false) => {
                self.active = Some(active);
                CompletionPoll::Pending
            }
            Err(error) => CompletionPoll::Ready(Err(error)),
        }
    }

    fn poll_abort(&mut self) -> CompletionPoll<()> {
        // Discard the publishable destination and idle pins immediately.
        // The original device owns any queued copies, even across generations.
        self.active = None;
        self.submissions.poll_abort(&self.device)
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::graph::Fault;
    use minifield_engine_api::{InferenceCompletion, ResourceLimits, ResourceReport};
    use std::time::{Duration, Instant};

    const COPY_FAILURE: ExecutorError =
        ExecutorError::BackendFailure("injected CUDA pinned HtoD copy failure");
    const QUERY_FAILURE: ExecutorError =
        ExecutorError::BackendFailure("injected CUDA query failure");
    const RECORD_FAILURE: ExecutorError =
        ExecutorError::BackendFailure("injected CUDA event record failure");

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

    fn wait<T>(mut poll: impl FnMut() -> CompletionPoll<T>) -> Result<T> {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            match poll() {
                CompletionPoll::Ready(result) => return result,
                CompletionPoll::Pending => {
                    assert!(Instant::now() < deadline, "retirement stalled");
                    std::thread::yield_now();
                }
            }
        }
    }

    fn prove_quarantine_retirement(gpu: &CudaBackend, held: ResourceReport) -> Result<()> {
        gpu.device.graphs.fault.set(Fault::HoldEvent);
        let mut fence = gpu.fence()?;
        assert_eq!(fence.poll_step(), CompletionPoll::Pending);
        assert_eq!(gpu.resource_report(), held);
        gpu.device.graphs.fault.set(Fault::None);
        wait(|| fence.poll_step())
    }

    #[test]
    #[ignore = "requires real native CUDA device"]
    fn staged_upload_abort_corrupt_bf16_tail() -> Result<()> {
        let weight_bytes = STAGING_SLOT_CAPACITY + 4;
        let limits = ResourceLimits {
            max_allocation_bytes: weight_bytes,
            max_total_bytes: weight_bytes + 2 * STAGING_SLOT_CAPACITY,
            max_pending_operations: 2,
        };
        let mut gpu = CudaBackend::new(80, limits)?;
        let baseline = gpu.resource_report();
        let shape = Shape::new(&[1, weight_bytes / 2])?;
        let first = vec![0; WEIGHT_CHUNK_BYTES];
        let invalid_tail = [0, 0, 0x80, 0x7f];
        let valid_tail = [0; 4];
        let held = ResourceReport {
            resident_weight_bytes: weight_bytes,
            pending_operation_bytes: STAGING_SLOT_CAPACITY,
            // An idle 8 MiB pin does not fit in the quarter-budget scratch pool.
            scratch_bytes: 0,
            pending_operations: 1,
            ..baseline
        };

        for fail_query in [false, true] {
            let mut upload = gpu
                .begin_weight_upload(shape, DType::BF16)?
                .ok_or(ExecutorError::ResourceLimit("expected staged upload"))?;
            gpu.device.graphs.fault.set(Fault::HoldEvent);
            assert_eq!(
                upload.stage(WeightPiece::Dense16(&first, DType::BF16)),
                CompletionPoll::Ready(Ok(()))
            );
            assert!(matches!(
                upload.stage(WeightPiece::Dense16(&invalid_tail, DType::BF16)),
                CompletionPoll::Ready(Err(ExecutorError::InvalidLayout(_)))
            ));
            assert_eq!(
                upload.stage(WeightPiece::Dense16(&valid_tail, DType::BF16)),
                CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
            );
            assert!(matches!(
                upload.finish(),
                CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
            ));
            assert_eq!(upload.poll_abort(), CompletionPoll::Pending);
            assert_eq!(gpu.resource_report(), held);
            assert!(gpu.begin_weight_upload(shape, DType::BF16)?.is_none());

            if fail_query {
                gpu.device.graphs.fault.set(Fault::Query);
                assert_eq!(
                    upload.poll_abort(),
                    CompletionPoll::Ready(Err(QUERY_FAILURE))
                );
                assert_eq!(
                    gpu.resource_report(),
                    ResourceReport {
                        pending_operations: 0,
                        ..held
                    }
                );
                assert_eq!(
                    upload.poll_abort(),
                    CompletionPoll::Ready(Err(QUERY_FAILURE))
                );
                prove_quarantine_retirement(&gpu, held)?;
            } else {
                gpu.device.graphs.fault.set(Fault::None);
            }
            wait(|| upload.poll_abort())?;

            // Admission must succeed while the failed handle still exists,
            // without relying on the retry's reap to release its charges.
            gpu.device.graphs.fault.set(Fault::HoldEvent);
            assert_eq!(gpu.resource_report(), baseline);
            let mut retry = gpu
                .begin_weight_upload(shape, DType::BF16)?
                .ok_or(ExecutorError::ResourceLimit("expected staged retry"))?;
            gpu.device.graphs.fault.set(Fault::None);
            wait(|| retry.stage(WeightPiece::Dense16(&first, DType::BF16)))?;
            wait(|| retry.stage(WeightPiece::Dense16(&valid_tail, DType::BF16)))?;
            let weights = wait(|| retry.finish())?;
            assert_eq!(retry.poll_abort(), CompletionPoll::Ready(Ok(())));
            assert_eq!(gpu.resource_report().resident_weight_bytes, weight_bytes);
            drop(weights);
            assert_eq!(gpu.resource_report(), baseline);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires real native CUDA device"]
    fn staged_upload_abort_reports_query_error_after_later_copy_retires() -> Result<()> {
        let weight_bytes = 2 * STAGING_SLOT_CAPACITY + 4;
        let limits = ResourceLimits {
            max_allocation_bytes: weight_bytes,
            max_total_bytes: weight_bytes + 2 * STAGING_SLOT_CAPACITY,
            max_pending_operations: 2,
        };
        let mut gpu = CudaBackend::new(80, limits)?;
        let baseline = gpu.resource_report();
        let shape = Shape::new(&[weight_bytes])?;
        let bytes = vec![0; WEIGHT_CHUNK_BYTES];

        for hold_second in [false, true] {
            let mut upload = gpu
                .begin_weight_upload(shape, DType::U8)?
                .ok_or(ExecutorError::ResourceLimit("expected staged upload"))?;
            gpu.device.graphs.fault.set(Fault::HoldEvent);
            for _ in 0..2 {
                assert_eq!(
                    upload.stage(WeightPiece::U8(&bytes)),
                    CompletionPoll::Ready(Ok(()))
                );
            }
            assert_eq!(gpu.resource_report().pending_operations, 2);

            // Prove the newer event is physically ready without letting the device
            // reap either slot. Abort here models a failed read before the final tail.
            wait(|| {
                gpu.device.pending.borrow()[1]
                    .event
                    .poll()
                    .map_or(CompletionPoll::Pending, CompletionPoll::Ready)
            })?;
            assert_eq!(upload.poll_abort(), CompletionPoll::Pending);
            if hold_second {
                gpu.device.graphs.fault.set(Fault::QueryThenHoldEvent);
                assert_eq!(upload.poll_abort(), CompletionPoll::Pending);
                assert_eq!(upload.poll_abort(), CompletionPoll::Pending);
                assert_eq!(
                    gpu.resource_report(),
                    ResourceReport {
                        resident_weight_bytes: weight_bytes,
                        pending_operation_bytes: 2 * STAGING_SLOT_CAPACITY,
                        pending_operations: 1,
                        ..baseline
                    }
                );
                gpu.device.graphs.fault.set(Fault::None);
            } else {
                gpu.device.graphs.fault.set(Fault::Query);
            }

            assert_eq!(
                upload.poll_abort(),
                CompletionPoll::Ready(Err(QUERY_FAILURE))
            );
            assert_eq!(gpu.resource_report(), baseline);
            assert_eq!(upload.poll_abort(), CompletionPoll::Ready(Ok(())));
        }
        Ok(())
    }

    fn assert_upload_consumed(upload: &mut dyn WeightUpload<CudaBuffer>, piece: WeightPiece<'_>) {
        assert_eq!(
            upload.stage(piece),
            CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
        );
        assert!(matches!(
            upload.finish(),
            CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
        ));
    }

    #[test]
    #[ignore = "requires real native CUDA device"]
    fn staged_upload_abort_after_copy_or_record_error() -> Result<()> {
        let limits = ResourceLimits {
            max_allocation_bytes: STAGING_SLOT_CAPACITY,
            max_total_bytes: 2 * STAGING_SLOT_CAPACITY + 4,
            max_pending_operations: 2,
        };
        let mut gpu = CudaBackend::new(80, limits)?;
        let baseline = gpu.resource_report();
        let shape = Shape::new(&[4])?;
        let piece = || WeightPiece::U8(&[17, 29, 41, 53]);
        let held = ResourceReport {
            resident_weight_bytes: 4,
            pending_operation_bytes: STAGING_SLOT_CAPACITY,
            // This quarter-budget scratch pool cannot retain an idle pin either.
            scratch_bytes: 0,
            pending_operations: 1,
            ..baseline
        };

        for (fault, stage_error, record_failed) in [
            (
                Fault::WeightUpload { fail_record: false },
                COPY_FAILURE,
                false,
            ),
            (
                Fault::WeightUpload { fail_record: true },
                COPY_FAILURE,
                true,
            ),
            (Fault::Record, RECORD_FAILURE, true),
        ] {
            let mut upload = gpu
                .begin_weight_upload(shape, DType::U8)?
                .ok_or(ExecutorError::ResourceLimit("expected staged upload"))?;
            gpu.device.graphs.fault.set(fault);
            assert_eq!(
                upload.stage(piece()),
                CompletionPoll::Ready(Err(stage_error))
            );
            gpu.device.graphs.fault.set(Fault::HoldEvent);

            if record_failed {
                assert_eq!(
                    upload.poll_abort(),
                    CompletionPoll::Ready(Err(RECORD_FAILURE))
                );
                assert_eq!(
                    gpu.resource_report(),
                    ResourceReport {
                        pending_operations: 0,
                        ..held
                    }
                );
                prove_quarantine_retirement(&gpu, held)?;
            } else {
                assert_eq!(upload.poll_abort(), CompletionPoll::Pending);
                assert_eq!(gpu.resource_report(), held);
                gpu.device.graphs.fault.set(Fault::None);
            }
            wait(|| upload.poll_abort())?;
            assert_eq!(gpu.resource_report(), baseline);
        }

        let mut upload = gpu
            .begin_weight_upload(shape, DType::U8)?
            .ok_or(ExecutorError::ResourceLimit("expected staged upload"))?;
        gpu.device.graphs.fault.set(Fault::HoldEvent);
        assert_eq!(upload.stage(piece()), CompletionPoll::Ready(Ok(())));
        gpu.advance_generation()?;
        assert_eq!(upload.poll_abort(), CompletionPoll::Pending);
        assert_eq!(gpu.resource_report(), held);
        assert_upload_consumed(upload.as_mut(), piece());
        gpu.device.graphs.fault.set(Fault::None);
        wait(|| upload.poll_abort())?;
        assert_eq!(gpu.resource_report(), baseline);

        let mut upload = gpu
            .begin_weight_upload(shape, DType::U8)?
            .ok_or(ExecutorError::ResourceLimit("expected staged upload"))?;
        assert_eq!(upload.stage(piece()), CompletionPoll::Ready(Ok(())));
        gpu.device.graphs.fault.set(Fault::Query);
        assert!(matches!(
            upload.finish(),
            CompletionPoll::Ready(Err(error)) if error == QUERY_FAILURE
        ));
        assert_upload_consumed(upload.as_mut(), piece());
        assert_eq!(
            upload.poll_abort(),
            CompletionPoll::Ready(Err(QUERY_FAILURE))
        );
        prove_quarantine_retirement(&gpu, held)?;
        assert_eq!(upload.poll_abort(), CompletionPoll::Ready(Ok(())));
        assert_eq!(gpu.resource_report(), baseline);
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
