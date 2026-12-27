//! Native CUDA execution, independent from WebGPU and Metal.
//!
//! Finite operations enqueue onto a non-blocking CUDA stream via dynamically
//! loaded `libcuda.so.1` and `libnvrtc.so.12` with zero external crate
//! dependencies. Fence and readback calls record CUDA events, and polling
//! observes completion via `cuEventQuery` without blocking.
#![deny(unsafe_code)]
#![allow(clippy::missing_errors_doc)]

#[allow(unsafe_code)]
mod bridge;
mod completion;
mod encoder;
mod kernels;
mod operations;

pub use completion::{CudaFence, CudaFenceRetirement, CudaReadback};
use kernels::Kernel;
use minifield_engine_api::{
    AllocationClass, BackendCapabilities, BackendIdentity, BackendKind, BackendLease, BufferAccess,
    BufferDescriptor, DType, DTypeSet, ExecutorError, OperationKind, OperationSet, PrecisionPolicy,
    ResourceLimits, ResourceReport, Result, Shape, TensorLayout,
};
use std::{
    cell::{Cell, OnceCell, RefCell},
    collections::BTreeMap,
    rc::Rc,
};

/// Actual native CUDA device identity.
#[derive(Clone, Debug)]
pub struct CudaDeviceInfo {
    pub name: String,
    pub ordinal: u32,
    pub compute_major: u32,
    pub compute_minor: u32,
    pub driver_version: u32,
    pub api: &'static str,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Bucket {
    Classified(AllocationClass),
    Pending,
}

#[derive(Default)]
struct Accounting {
    report: ResourceReport,
    peak: u64,
}

impl Accounting {
    fn slot(&mut self, bucket: Bucket) -> &mut u64 {
        match bucket {
            Bucket::Classified(AllocationClass::Weight) => &mut self.report.resident_weight_bytes,
            Bucket::Classified(AllocationClass::Cache) => &mut self.report.cache_bytes,
            Bucket::Classified(AllocationClass::Scratch) => &mut self.report.scratch_bytes,
            Bucket::Classified(AllocationClass::Branch) => &mut self.report.staged_branch_bytes,
            Bucket::Pending => &mut self.report.pending_operation_bytes,
        }
    }

    fn add(
        &mut self,
        bucket: Bucket,
        bytes: u64,
        pool_bytes: u64,
        limits: ResourceLimits,
    ) -> Result<()> {
        self.reserve_buffers(bucket, &[bytes], pool_bytes, limits)
            .map(|_| ())
    }

    fn reserve_buffers(
        &mut self,
        bucket: Bucket,
        sizes: &[u64],
        pool_bytes: u64,
        limits: ResourceLimits,
    ) -> Result<u64> {
        let mut total = self.report.total_owned_bytes()?;
        let mut reserved = 0_u64;
        for &bytes in sizes {
            limits.validate_allocation(bytes, total)?;
            total = total
                .checked_add(bytes)
                .ok_or(ExecutorError::Overflow("CUDA resource total overflows"))?;
            reserved = reserved
                .checked_add(bytes)
                .ok_or(ExecutorError::Overflow("CUDA reservation total overflows"))?;
        }
        let slot = self.slot(bucket);
        *slot = slot
            .checked_add(reserved)
            .ok_or(ExecutorError::Overflow("CUDA accounting overflows"))?;
        self.peak = self.peak.max(total.saturating_add(pool_bytes));
        Ok(reserved)
    }

    fn subtract(&mut self, bucket: Bucket, bytes: u64) {
        let slot = self.slot(bucket);
        *slot = slot.saturating_sub(bytes);
    }
}

struct ScratchPool {
    buckets: BTreeMap<usize, Vec<bridge::Buffer>>,
    total_bytes: u64,
    max_bytes: u64,
}

impl ScratchPool {
    fn new(max_total_bytes: u64) -> Self {
        Self {
            buckets: BTreeMap::new(),
            total_bytes: 0,
            max_bytes: (max_total_bytes / 4).min(64 << 20),
        }
    }

    fn bucket_size(bytes: usize) -> usize {
        bytes.max(256).checked_next_power_of_two().unwrap_or(bytes)
    }

    fn take(&mut self, physical: usize) -> Option<bridge::Buffer> {
        let bucket = Self::bucket_size(physical);
        let list = self.buckets.get_mut(&bucket)?;
        let buf = list.pop()?;
        let len = u64::try_from(buf.byte_len()).unwrap_or(0);
        self.total_bytes = self.total_bytes.saturating_sub(len);
        if list.is_empty() {
            self.buckets.remove(&bucket);
        }
        Some(buf)
    }

    fn put(&mut self, buf: bridge::Buffer) {
        let len = u64::try_from(buf.byte_len()).unwrap_or(u64::MAX);
        if self.total_bytes.saturating_add(len) <= self.max_bytes {
            self.total_bytes = self.total_bytes.saturating_add(len);
            self.buckets.entry(buf.byte_len()).or_default().push(buf);
        }
    }

    fn evict_to_fit(&mut self, needed: u64, current_owned: u64, max_total: u64) {
        while current_owned
            .saturating_add(self.total_bytes)
            .saturating_add(needed)
            > max_total
        {
            let Some((&size, _)) = self.buckets.iter().next_back() else {
                break;
            };
            if let Some(list) = self.buckets.get_mut(&size) {
                if let Some(buf) = list.pop() {
                    let len = u64::try_from(buf.byte_len()).unwrap_or(0);
                    self.total_bytes = self.total_bytes.saturating_sub(len);
                }
                if list.is_empty() {
                    self.buckets.remove(&size);
                }
            }
        }
    }
}

struct Allocation {
    raw: Option<bridge::Buffer>,
    bytes: u64,
    bucket: Bucket,
    accounting: Rc<RefCell<Accounting>>,
    pool: Rc<RefCell<ScratchPool>>,
}

impl Allocation {
    fn raw(&self) -> Result<&bridge::Buffer> {
        self.raw
            .as_ref()
            .ok_or(ExecutorError::BackendFailure("CUDA buffer storage missing"))
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        self.accounting
            .borrow_mut()
            .subtract(self.bucket, self.bytes);
        if self.bucket == Bucket::Classified(AllocationClass::Scratch)
            && let Some(buf) = self.raw.take()
        {
            self.pool.borrow_mut().put(buf);
        }
    }
}

// The submission owns the destination until the stream completes. A live
// reader independently owns it until it copies out the result or is dropped.
struct ReadbackStaging {
    pinned: bridge::PinnedHost,
    bytes: usize,
    reserved: u64,
    accounting: Rc<RefCell<Accounting>>,
}

impl Drop for ReadbackStaging {
    fn drop(&mut self) {
        self.accounting
            .borrow_mut()
            .subtract(Bucket::Pending, self.reserved);
    }
}

type SubmissionResult = Rc<OnceCell<Result<()>>>;

struct Submission {
    serial: u64,
    event: bridge::Event,
    result: SubmissionResult,
    retained: Vec<Rc<Allocation>>,
    readback: Option<(Rc<Allocation>, Rc<ReadbackStaging>)>,
}

struct Device {
    // Drop first: the bridge drains the stream before unconfirmed batches go away.
    raw: bridge::Device,
    info: CudaDeviceInfo,
    identity: Cell<BackendIdentity>,
    lease: BackendLease,
    limits: ResourceLimits,
    accounting: Rc<RefCell<Accounting>>,
    pool: Rc<RefCell<ScratchPool>>,
    allocation_id: Cell<u64>,
    serial: Cell<u64>,
    batch_retained: RefCell<Vec<Rc<Allocation>>>,
    pending: RefCell<Vec<Submission>>,
    counts: RefCell<BTreeMap<&'static str, u64>>,
}

impl Device {
    fn reap(&self) {
        let mut pending = self.pending.borrow_mut();
        if pending.is_empty() {
            return;
        }
        let mut completed = 0;
        for submission in pending.iter() {
            // A record/query error is terminal for the caller, but does not
            // establish that the stream has stopped using this batch.
            if submission.result.get().is_none()
                && let Some(result) = submission.event.poll()
            {
                if result.is_ok() {
                    completed = submission.serial;
                }
                let _ = submission.result.set(result);
            }
        }
        let mut active = 0;
        pending.retain(|submission| {
            if submission.serial <= completed {
                // One stream per device: a later successful event covers every
                // earlier batch, including an event that was pending above.
                let _ = submission.result.get_or_init(|| Ok(()));
                return false;
            }
            if submission.result.get().is_some() {
                // Quarantine failed batches without consuming a polling slot,
                // so a subsequent fence can still prove completion.
                return !submission.retained.is_empty() || submission.readback.is_some();
            }
            active += 1;
            true
        });
        self.accounting.borrow_mut().report.pending_operations = active;
    }

    fn alloc(
        &self,
        bytes: u64,
        bucket: Bucket,
        initial: Option<&[u8]>,
        zero_init: bool,
    ) -> Result<Rc<Allocation>> {
        self.reap();
        let physical = bytes.max(4);
        let length = usize::try_from(physical)
            .map_err(|_| ExecutorError::ResourceLimit("CUDA allocation exceeds address space"))?;
        let is_scratch = bucket == Bucket::Classified(AllocationClass::Scratch);
        let alloc_len = if is_scratch {
            ScratchPool::bucket_size(length)
        } else {
            length
        };

        let pooled = if is_scratch {
            self.pool.borrow_mut().take(length)
        } else {
            None
        };

        if pooled.is_none() {
            let owned = self.accounting.borrow().report.total_owned_bytes()?;
            self.pool
                .borrow_mut()
                .evict_to_fit(physical, owned, self.limits.max_total_bytes);
        }

        let pool_bytes = self.pool.borrow().total_bytes;
        self.accounting
            .borrow_mut()
            .add(bucket, physical, pool_bytes, self.limits)?;

        let raw = if let Some(buf) = pooled {
            let init_res = if let Some(data) = initial {
                self.raw.upload(&buf, data)
            } else if zero_init {
                self.raw.zero_fill(&buf, length)
            } else {
                Ok(())
            };
            match init_res {
                Ok(()) => buf,
                Err(err) => {
                    self.accounting.borrow_mut().subtract(bucket, physical);
                    self.pool.borrow_mut().put(buf);
                    return Err(err);
                }
            }
        } else {
            match self.raw.allocate(alloc_len, initial, zero_init) {
                Ok(buf) => buf,
                Err(err) => {
                    self.accounting.borrow_mut().subtract(bucket, physical);
                    return Err(err);
                }
            }
        };

        Ok(Rc::new(Allocation {
            raw: Some(raw),
            bytes: physical,
            bucket,
            accounting: Rc::clone(&self.accounting),
            pool: Rc::clone(&self.pool),
        }))
    }

    fn retain(&self, allocations: &[Rc<Allocation>]) {
        self.batch_retained
            .borrow_mut()
            .extend(allocations.iter().cloned());
    }

    fn prepare_submission(&self) -> Result<Submission> {
        self.reap();
        if self.accounting.borrow().report.pending_operations >= self.limits.max_pending_operations
        {
            return Err(ExecutorError::ResourceLimit(
                "CUDA pending submission limit exceeded",
            ));
        }
        let serial = self
            .serial
            .get()
            .checked_add(1)
            .ok_or(ExecutorError::Overflow("CUDA submission serial exhausted"))?;
        self.pending
            .borrow_mut()
            .try_reserve(1)
            .map_err(|_| ExecutorError::ResourceLimit("CUDA submission queue allocation failed"))?;
        Ok(Submission {
            serial,
            event: self.raw.create_event()?,
            result: Rc::new(OnceCell::new()),
            retained: Vec::new(),
            readback: None,
        })
    }

    fn submit(&self, mut submission: Submission) -> Result<SubmissionResult> {
        submission.retained = std::mem::take(&mut *self.batch_retained.borrow_mut());
        self.serial.set(submission.serial);
        if let Err(err) = submission.event.record() {
            let _ = submission.result.set(Err(err.clone()));
            self.pending.borrow_mut().push(submission);
            return Err(err);
        }
        let result = Rc::clone(&submission.result);
        self.pending.borrow_mut().push(submission);
        self.accounting.borrow_mut().report.pending_operations += 1;
        Ok(result)
    }

    fn dispatch(
        &self,
        kernel: Kernel,
        buffers: &[&CudaBuffer],
        words: &[u32],
        threads: u64,
    ) -> Result<()> {
        if threads == 0 {
            return Ok(());
        }
        let block_x = 256_u32;
        let grid_x = u32::try_from(threads.div_ceil(u64::from(block_x)))
            .map_err(|_| ExecutorError::ResourceLimit("CUDA grid exceeds u32"))?;
        self.launch(kernel, buffers, words, [grid_x, 1, 1], [block_x, 1, 1], 0)
    }

    fn launch(
        &self,
        kernel: Kernel,
        buffers: &[&CudaBuffer],
        words: &[u32],
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem: u32,
    ) -> Result<()> {
        if words.len() > 16 || buffers.len() > 8 {
            return Err(ExecutorError::InvalidArgument(
                "CUDA kernel binding count exceeds limit",
            ));
        }
        self.reap();
        let mut params = bridge::Params { v: [0; 16] };
        params.v[..words.len()].copy_from_slice(words);
        let mut raw_bufs = Vec::with_capacity(buffers.len());
        let mut retained = Vec::with_capacity(buffers.len());
        for buf in buffers {
            raw_bufs.push(buf.allocation.raw()?);
            retained.push(Rc::clone(&buf.allocation));
        }
        self.raw
            .launch(kernel, &raw_bufs, params, grid, block, shared_mem)?;
        self.retain(&retained);
        let mut counts = self.counts.borrow_mut();
        *counts.entry(kernel.name()).or_insert(0) += 1;
        Ok(())
    }

    fn cublas_sgemm(
        &self,
        out: &CudaBuffer,
        input: &CudaBuffer,
        weight: &CudaBuffer,
        tokens: u32,
        rows: u32,
        width: u32,
    ) -> Result<bool> {
        self.reap();
        let ran = self.raw.cublas_sgemm(
            out.allocation.raw()?,
            input.allocation.raw()?,
            weight.allocation.raw()?,
            tokens,
            rows,
            width,
        )?;
        if ran {
            self.retain(&[
                Rc::clone(&out.allocation),
                Rc::clone(&input.allocation),
                Rc::clone(&weight.allocation),
            ]);
            let mut counts = self.counts.borrow_mut();
            *counts.entry("cublas_sgemm").or_insert(0) += 1;
        }
        Ok(ran)
    }
}

/// Owned native CUDA buffer bound to one backend instance and generation.
pub struct CudaBuffer {
    descriptor: BufferDescriptor,
    lease: BackendLease,
    allocation: Rc<Allocation>,
}

impl CudaBuffer {
    #[must_use]
    pub const fn descriptor(&self) -> BufferDescriptor {
        self.descriptor
    }
}

/// Independent native CUDA backend.
pub struct CudaBackend {
    device: Rc<Device>,
    retirement: Rc<CudaFenceRetirement>,
    capabilities: BackendCapabilities,
}

impl CudaBackend {
    /// Open native CUDA device 0 with the requested resource limits.
    pub fn new(owner: u64, limits: ResourceLimits) -> Result<Self> {
        Self::new_on_device(owner, 0, limits)
    }

    /// Open a specific native CUDA device ordinal with the requested resource limits.
    pub fn new_on_device(owner: u64, ordinal: u32, limits: ResourceLimits) -> Result<Self> {
        let (raw, info) = bridge::Device::new(ordinal)?;
        let identity = BackendIdentity {
            kind: BackendKind::Cuda,
            ordinal,
            owner,
            generation: 1,
        };
        let lease = BackendLease::new(identity);
        let device = Rc::new(Device {
            raw,
            info,
            identity: Cell::new(identity),
            lease,
            limits,
            accounting: Rc::new(RefCell::new(Accounting::default())),
            pool: Rc::new(RefCell::new(ScratchPool::new(limits.max_total_bytes))),
            allocation_id: Cell::new(0),
            serial: Cell::new(0),
            batch_retained: RefCell::new(Vec::new()),
            pending: RefCell::new(Vec::new()),
            counts: RefCell::new(BTreeMap::new()),
        });
        let operations = OperationSet::empty()
            .with(OperationKind::Copy)
            .with(OperationKind::RectCopy2d)
            .with(OperationKind::GatherRows)
            .with(OperationKind::GatherColumns)
            .with(OperationKind::Add)
            .with(OperationKind::Multiply)
            .with(OperationKind::Linear)
            .with(OperationKind::RowRmsNorm)
            .with(OperationKind::Rotary)
            .with(OperationKind::GroupedQueryAttention)
            .with(OperationKind::GatedShortConvolution)
            .with(OperationKind::SwiGlu)
            .with(OperationKind::PackedGatherRows)
            .with(OperationKind::PackedLinear)
            .with(OperationKind::PackedLinearPair)
            .with(OperationKind::PackedSwigluLinear)
            .with(OperationKind::PackedSwigluPair)
            .with(OperationKind::AddRowRmsNorm)
            .with(OperationKind::QkNormRope)
            .with(OperationKind::Argmax)
            .with(OperationKind::RmsNormAdd)
            .with(OperationKind::SigmoidGateHeads)
            .with(OperationKind::LayerNorm)
            .with(OperationKind::AddBias)
            .with(OperationKind::Gelu)
            .with(OperationKind::Silu)
            .with(OperationKind::Conv2dStride2);
        let capabilities = BackendCapabilities {
            dtypes: DTypeSet::only(DType::F32).with(DType::U8),
            operations,
            precision: PrecisionPolicy {
                weights: DType::F32,
                activations: DType::F32,
                cache: DType::F32,
                accumulation: DType::F32,
            },
            max_rank: 4,
            max_elements: limits.max_total_bytes / DType::F32.byte_width(),
            max_allocation_bytes: limits.max_allocation_bytes,
            supports_nonblocking_completion: true,
        };
        let retirement = Rc::new(CudaFenceRetirement::new(Rc::clone(&device)));
        Ok(Self {
            device,
            retirement,
            capabilities,
        })
    }

    #[must_use]
    pub fn device_info(&self) -> &CudaDeviceInfo {
        &self.device.info
    }

    #[must_use]
    pub fn dispatch_counts(&self) -> BTreeMap<&'static str, u64> {
        self.device.counts.borrow().clone()
    }

    pub fn reset_dispatch_counts(&self) {
        self.device.counts.borrow_mut().clear();
    }

    fn preflight_allocation(&self, shape: Shape, dtype: DType) -> Result<u64> {
        let layout = TensorLayout::contiguous(dtype, shape)?;
        let bytes = layout.byte_extent();
        let physical = bytes.max(4);
        self.device.reap();
        let owned = self.device.accounting.borrow().report.total_owned_bytes()?;
        self.device.limits.validate_allocation(physical, owned)?;
        Ok(bytes)
    }

    fn allocate(
        &self,
        shape: Shape,
        dtype: DType,
        class: AllocationClass,
        initial: Option<&[u8]>,
    ) -> Result<CudaBuffer> {
        self.allocate_with_init(shape, dtype, class, initial, true)
    }

    fn allocate_uninit(
        &self,
        shape: Shape,
        dtype: DType,
        class: AllocationClass,
    ) -> Result<CudaBuffer> {
        self.allocate_with_init(shape, dtype, class, None, false)
    }

    fn allocate_with_init(
        &self,
        shape: Shape,
        dtype: DType,
        class: AllocationClass,
        initial: Option<&[u8]>,
        zero_init: bool,
    ) -> Result<CudaBuffer> {
        let layout = TensorLayout::contiguous(dtype, shape)?;
        let bytes = layout.byte_extent();
        let allocation = self
            .device
            .alloc(bytes, Bucket::Classified(class), initial, zero_init)?;
        let id = self
            .device
            .allocation_id
            .get()
            .checked_add(1)
            .ok_or(ExecutorError::Overflow("CUDA allocation id exhausted"))?;
        self.device.allocation_id.set(id);
        let identity = self.device.identity.get();
        Ok(CudaBuffer {
            descriptor: BufferDescriptor {
                backend: identity,
                allocation: id,
                layout,
                access: BufferAccess::ReadWrite,
            },
            lease: self.device.lease.with_identity(identity),
            allocation,
        })
    }

    fn check(&self, buffer: &CudaBuffer, dtype: DType) -> Result<()> {
        if !buffer.lease.same_actual_instance(&self.device.lease) {
            return Err(ExecutorError::WrongBackend);
        }
        let current = self.device.identity.get();
        if buffer.descriptor.backend.generation != current.generation {
            return Err(ExecutorError::StaleBuffer);
        }
        if buffer.descriptor.layout.dtype() != dtype {
            return Err(ExecutorError::InvalidDType("CUDA buffer dtype mismatch"));
        }
        Ok(())
    }

    fn output(&self, buffer: &CudaBuffer, expected: Shape) -> Result<()> {
        self.check(buffer, DType::F32)?;
        if buffer.descriptor.access != BufferAccess::ReadWrite {
            return Err(ExecutorError::InvalidArgument(
                "CUDA destination buffer is read-only",
            ));
        }
        if buffer.descriptor.layout.shape() != expected {
            return Err(ExecutorError::InvalidShape(
                "CUDA destination shape differs",
            ));
        }
        Ok(())
    }

    fn distinct(output: &CudaBuffer, others: &[&CudaBuffer]) -> Result<()> {
        if others
            .iter()
            .any(|other| other.descriptor.allocation == output.descriptor.allocation)
        {
            return Err(ExecutorError::Unsupported(
                "CUDA operation does not allow aliasing output with input",
            ));
        }
        Ok(())
    }

    fn stage_f32(&self, values: &[f32]) -> Result<CudaBuffer> {
        let count = u64::try_from(values.len())
            .map_err(|_| ExecutorError::Overflow("CUDA staged f32 count overflows"))?;
        let shape = Shape::new(&[count])?;
        self.preflight_allocation(shape, DType::F32)?;
        let bytes = encode_words(values.iter().map(|v| v.to_bits()))?;
        self.allocate(shape, DType::F32, AllocationClass::Scratch, Some(&bytes))
    }

    fn stage_u32(&self, values: &[u32]) -> Result<CudaBuffer> {
        let count = u64::try_from(values.len())
            .map_err(|_| ExecutorError::Overflow("CUDA staged u32 count overflows"))?;
        let bytes_len = product(count, 4)?;
        let shape = Shape::new(&[bytes_len])?;
        self.preflight_allocation(shape, DType::U8)?;
        let bytes = encode_words(values.iter().copied())?;
        self.allocate(shape, DType::U8, AllocationClass::Scratch, Some(&bytes))
    }
}

pub(crate) fn encode_words(words: impl ExactSizeIterator<Item = u32>) -> Result<Vec<u8>> {
    let byte_len = words
        .len()
        .checked_mul(4)
        .ok_or(ExecutorError::Overflow("CUDA staged byte length overflows"))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(byte_len)
        .map_err(|_| ExecutorError::ResourceLimit("CUDA staging host allocation failed"))?;
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    Ok(bytes)
}

pub(crate) fn p(value: u64) -> Result<u32> {
    u32::try_from(value).map_err(|_| ExecutorError::ResourceLimit("CUDA parameter exceeds u32"))
}

pub(crate) fn product(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b)
        .ok_or(ExecutorError::Overflow("CUDA extent product overflows u64"))
}

#[cfg(all(test, target_os = "linux"))]
mod readback_tests {
    use super::CudaBackend;
    use minifield_engine_api::{
        AllocationClass, CompletionPoll, ExecutorError, InferenceCompletion, InferenceOps,
        ResourceLimits, ResourceReport, Result, Shape,
    };

    fn reap_all(backend: &CudaBackend) -> ResourceReport {
        for _ in 0..1_000_000 {
            backend.device.reap();
            let report = backend.device.accounting.borrow().report;
            if report.pending_operations == 0 {
                return report;
            }
            std::thread::yield_now();
        }
        panic!("CUDA submissions did not retire");
    }

    #[test]
    #[ignore = "requires real native CUDA device"]
    fn readback_retains_source_and_reservation_until_both_owners_finish() -> Result<()> {
        let limits = ResourceLimits {
            max_allocation_bytes: 4096,
            max_total_bytes: 4096,
            max_pending_operations: 2,
        };
        let mut backend = CudaBackend::new(1, limits)?;
        let baseline = backend.resource_report();
        let shape = Shape::new(&[4])?;
        let source = backend.upload_f32_classified(shape, &[3.0; 4], AllocationClass::Weight)?;
        let reader = backend.read_f32_async(&source)?;
        let charged = backend.device.accounting.borrow().report;
        assert_eq!(charged.pending_operations, 1);
        assert_eq!(charged.resident_weight_bytes, 16);
        assert_eq!(charged.pending_operation_bytes, 32);
        drop(reader);
        drop(source);
        // Do not use resource_report here: it polls and could retire a fast copy.
        assert_eq!(backend.device.accounting.borrow().report, charged);
        assert_eq!(reap_all(&backend), baseline);
        assert_eq!(backend.resource_report(), baseline);

        let values = [5.0, -7.0, 3.25, 9.0];
        let source = backend.upload_f32_classified(shape, &values, AllocationClass::Weight)?;
        let mut reader = backend.read_f32_async(&source)?;
        drop(source);
        let completed = reap_all(&backend);
        assert_eq!(
            completed.resident_weight_bytes,
            baseline.resident_weight_bytes
        );
        assert_eq!(
            completed.pending_operation_bytes,
            charged.pending_operation_bytes
        );
        assert_eq!(
            reader.poll_step(),
            CompletionPoll::Ready(Ok(values.to_vec()))
        );
        assert_eq!(backend.resource_report(), baseline);
        assert_eq!(
            reader.poll_step(),
            CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
        );
        drop(reader);
        assert_eq!(backend.resource_report(), baseline);

        // The source alone fits, but staging plus the result exceeds the budget.
        let large = backend.upload_f32_classified(
            Shape::new(&[512])?,
            &[1.0; 512],
            AllocationClass::Weight,
        )?;
        let before_rejection = backend.resource_report();
        assert!(matches!(
            backend.read_f32_async(&large),
            Err(ExecutorError::ResourceLimit(_))
        ));
        assert_eq!(backend.device.accounting.borrow().report, before_rejection);
        drop(large);
        assert_eq!(backend.resource_report(), baseline);
        Ok(())
    }
}

#[cfg(all(test, not(target_os = "linux")))]
mod tests {
    use super::CudaBackend;
    use minifield_engine_api::{ExecutorError, ResourceLimits};

    #[test]
    fn non_linux_returns_unsupported() {
        let limits = ResourceLimits {
            max_allocation_bytes: 1 << 20,
            max_total_bytes: 4 << 20,
            max_pending_operations: 8,
        };
        let err = CudaBackend::new(1, limits)
            .err()
            .map_or(ExecutorError::BackendFailure("unexpected ok"), |e| e);
        assert!(matches!(err, ExecutorError::Unsupported(_)));
    }
}
