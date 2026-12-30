//! Native CUDA execution, independent from WebGPU and Metal.
//!
//! Finite operations enqueue onto a non-blocking CUDA stream via dynamically
//! loaded `libcuda.so.1`, opening `libnvrtc.so.12` only for compilation.
//! Fence and readback calls record CUDA events, and polling
//! observes completion via `cuEventQuery` without blocking.
//!
//! [`CudaOptions::int8_decode`] opts into lossy group-128 activation staging for signed
//! packed projections (including fused projections) on `sm_86` or newer with one to four
//! rows. Independently, [`CudaOptions::int8_prefill`] enables signed Tensor Core
//! projections at 16 or more rows on `sm_80` or newer. Selection uses the actual
//! rows of each operation, including one-row outputs within a long prompt.
//! Both weights in a pair must qualify. Other formats, sizes and devices retain
//! the ordinary kernels. Verification uses decode arithmetic for every row, even
//! when it spans multiple four-row tiles. Cache precision is selected independently;
//! tensor interfaces and final accumulation stay F32;
//! integer group dots are rescaled separately. Near ties can change greedy decisions.
//! Canonical and split vocabulary heads use native packed arithmetic without
//! activation quantization, including verification and canonical graph replay.
//! Split heads run eagerly outside graph capture.
//!
//! [`CudaOptions::decode_graph`] captures an owned, unmasked single-token greedy
//! append on its first use when storage bindings are stable. Exclusive packed
//! INT8 caches on CUDA virtual memory can replay across logical growth and ring
//! wrap; a changed page table or mapping extent requires a new capture. Shared
//! caches, static packed pools and paged F32 attention run eagerly.
//! A consecutive step with the same storage and attention
//! topology updates one device control block and launches the executable once.
//! Changing lanes evicts the previous graph; pending work retains its bindings
//! until completion. [`CudaBackend::graph_stats`] distinguishes actual replays
//! from first launches. Dispatch counts include the nodes of each successful launch.
#![deny(unsafe_code)]
#![allow(clippy::missing_errors_doc)]

mod bitplane;
#[allow(unsafe_code)]
mod bridge;
#[cfg(test)]
mod cache_tests;
mod completion;
mod encoder;
mod graph;
#[cfg(all(test, target_os = "linux"))]
#[path = "../examples/ampere/assets.rs"]
mod graph_assets;
mod kernels;
mod kv;
mod operations;
mod upload;
#[cfg(all(test, target_os = "linux"))]
mod upload_tests;
mod vmm;

pub use completion::{CudaFence, CudaFenceRetirement, CudaReadback};
pub use graph::CudaGraphStats;
use kernels::Kernel;
use minifield_engine_api::{
    AllocationClass, BackendCapabilities, BackendIdentity, BackendKind, BackendLease, BufferAccess,
    BufferDescriptor, DType, DTypeSet, ExecutorError, OperationKind, OperationSet, PrecisionPolicy,
    ResourceLimits, ResourceReport, Result, Shape, TensorLayout,
};
use minifield_kernel_cache::{KernelCacheConfig, KernelCacheReport};
use std::{
    cell::{Cell, OnceCell, RefCell},
    collections::BTreeMap,
    rc::Rc,
};

/// Immutable kernel selection. Existing constructors leave every optimization off.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CudaOptions {
    /// Quantize eligible F32 inputs and evaluate signed INT8 group dots using DP4A.
    pub int8_decode: bool,
    /// Quantize eligible F32 inputs for signed `m16n8k32` Tensor Core products.
    pub int8_prefill: bool,
    /// Capture and replay eligible owned greedy steps. Requires CUDA graph support.
    pub decode_graph: bool,
}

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

impl Bucket {
    fn allocation_bytes(self, logical: u64) -> Result<u64> {
        if self == Self::Classified(AllocationClass::Scratch) {
            logical
                .max(256)
                .checked_next_power_of_two()
                .ok_or(ExecutorError::Overflow(
                    "CUDA scratch bucket size overflows",
                ))
        } else {
            Ok(logical.max(4))
        }
    }
}

#[derive(Default)]
struct Accounting {
    report: ResourceReport,
    quarantined_weight_bytes: u64,
    peak: u64,
}

impl Accounting {
    fn quarantine_upload(&mut self, bucket: Bucket, bytes: u64) {
        // Keep the original charge for admission and reporting, but the
        // failed allocation was never published as a live weight.
        if bucket == Bucket::Classified(AllocationClass::Weight) {
            self.quarantined_weight_bytes += bytes;
        }
    }

    fn has_live_weights(&self) -> bool {
        self.report.resident_weight_bytes > self.quarantined_weight_bytes
    }

    fn admit_submission(&self, limits: ResourceLimits) -> Result<()> {
        if self.report.pending_operations >= limits.max_pending_operations {
            return Err(ExecutorError::ResourceLimit(
                "CUDA pending submission limit exceeded",
            ));
        }
        Ok(())
    }

    fn slot(&mut self, bucket: Bucket) -> &mut u64 {
        match bucket {
            Bucket::Classified(AllocationClass::Weight) => &mut self.report.resident_weight_bytes,
            Bucket::Classified(AllocationClass::Cache) => &mut self.report.cache_bytes,
            Bucket::Classified(AllocationClass::Scratch) => &mut self.report.scratch_bytes,
            Bucket::Classified(AllocationClass::Branch) => &mut self.report.staged_branch_bytes,
            Bucket::Pending => &mut self.report.pending_operation_bytes,
        }
    }

    fn report_with_pool(&self, pool_bytes: u64) -> ResourceReport {
        // Admission bounds the combined total; returning scratch to the pool
        // transfers an existing charge rather than creating another one.
        let mut report = self.report;
        report.scratch_bytes += pool_bytes;
        report
    }

    fn reserve_buffers(
        &mut self,
        bucket: Bucket,
        sizes: &[u64],
        pool: &mut ScratchPool,
        limits: ResourceLimits,
    ) -> Result<u64> {
        // Check the entire request against non-evictable storage before
        // evicting idle scratch. A failed eviction does not reserve new bytes.
        let live = self.report.total_owned_bytes()?;
        let mut total = live;
        for &bytes in sizes {
            limits.validate_allocation(bytes, total)?;
            total = total
                .checked_add(bytes)
                .ok_or(ExecutorError::Overflow("CUDA resource total overflows"))?;
        }
        let reserved = total - live;
        pool.evict_to_fit(limits.max_total_bytes - total, false)?;
        let physical = total
            .checked_add(pool.total_bytes)
            .ok_or(ExecutorError::Overflow("CUDA resource total overflows"))?;
        *self.slot(bucket) += reserved;
        self.peak = self.peak.max(physical);
        Ok(reserved)
    }

    fn subtract(&mut self, bucket: Bucket, bytes: u64) {
        *self.slot(bucket) -= bytes;
    }
}

struct ScratchPool {
    buckets: BTreeMap<u64, Vec<bridge::Buffer>>,
    readback: Option<(u64, bridge::PinnedHost)>,
    readback_epoch: u64,
    uploads: [Option<bridge::PinnedHost>; 2],
    upload_pins: u8,
    total_bytes: u64,
    max_bytes: u64,
}

impl ScratchPool {
    fn new(max_total_bytes: u64) -> Self {
        Self {
            buckets: BTreeMap::new(),
            readback: None,
            readback_epoch: 0,
            uploads: [None, None],
            upload_pins: 0,
            total_bytes: 0,
            max_bytes: (max_total_bytes / 4).min(64 << 20),
        }
    }

    fn take(&mut self, bucket: u64) -> Option<bridge::Buffer> {
        let list = self.buckets.get_mut(&bucket)?;
        let buf = list.pop()?;
        self.total_bytes -= bucket;
        if list.is_empty() {
            self.buckets.remove(&bucket);
        }
        Some(buf)
    }

    fn put(&mut self, buf: bridge::Buffer, bytes: u64) {
        if bytes <= self.max_bytes - self.total_bytes {
            self.total_bytes += bytes;
            self.buckets.entry(bytes).or_default().push(buf);
        }
    }

    fn take_readback(&mut self) -> Option<(u64, bridge::PinnedHost)> {
        let entry = self.readback.take()?;
        self.total_bytes -= entry.0;
        Some(entry)
    }

    fn clear_readback_on_last_weight(&mut self) {
        // Readers already holding a pin can finish copying, but can't return
        // that pin to the pool after the last live weight is released.
        self.readback_epoch = self.readback_epoch.wrapping_add(1);
        self.take_readback();
    }

    fn put_readback(&mut self, epoch: u64, capacity: u64, pinned: bridge::PinnedHost) {
        // Keep at most one pinned destination. Leave at least half the pool
        // for device scratch, allowing for a host page even on tiny reads.
        if epoch != self.readback_epoch
            || capacity.max(4096) > self.max_bytes / 2
            || self.readback.as_ref().is_some_and(|(n, _)| *n >= capacity)
        {
            return;
        }
        self.take_readback();
        if capacity <= self.max_bytes - self.total_bytes {
            self.total_bytes += capacity;
            self.readback = Some((capacity, pinned));
        }
    }

    fn take_upload(&mut self) -> Option<bridge::PinnedHost> {
        for slot in &mut self.uploads {
            if let Some(pinned) = slot.take() {
                self.total_bytes -= upload::STAGING_SLOT_CAPACITY;
                return Some(pinned);
            }
        }
        None
    }

    fn put_upload(&mut self, pinned: bridge::PinnedHost) {
        if upload::STAGING_SLOT_CAPACITY <= self.max_bytes.saturating_sub(self.total_bytes)
            && let Some(slot) = self.uploads.iter_mut().find(|slot| slot.is_none())
        {
            *slot = Some(pinned);
            self.total_bytes += upload::STAGING_SLOT_CAPACITY;
            return;
        }
        drop(pinned);
        self.note_upload_pin_dropped();
    }

    fn note_upload_pin_dropped(&mut self) {
        debug_assert!(self.upload_pins > 0);
        self.upload_pins -= 1;
    }

    fn release_uploads(&mut self) {
        let mut count = 0_u8;
        for slot in &mut self.uploads {
            if slot.take().is_some() {
                count += 1;
            }
        }
        debug_assert!(self.upload_pins >= count);
        self.total_bytes -= u64::from(count) * upload::STAGING_SLOT_CAPACITY;
        self.upload_pins -= count;
    }

    fn release_device_block(&mut self) -> Result<bool> {
        let Some(mut entry) = self.buckets.last_entry() else {
            return Ok(false);
        };
        let bytes = *entry.key();
        let blocks = entry.get_mut();
        let last = blocks.len() - 1;
        // Leave the failed block charged and owned by the now-quarantined
        // context. Once a free succeeds, Buffer::drop won't free it again.
        blocks[last].free_idle_scratch()?;
        blocks.pop();
        self.total_bytes -= bytes;
        if blocks.is_empty() {
            entry.remove();
        }
        Ok(true)
    }

    fn release_idle_device_blocks(&mut self) -> Result<bool> {
        let mut released = false;
        while self.release_device_block()? {
            released = true;
        }
        Ok(released)
    }

    fn evict_to_fit(&mut self, available: u64, keep_upload_pins: bool) -> Result<()> {
        if self.total_bytes > available {
            self.take_readback();
        }
        while self.total_bytes > available {
            if !keep_upload_pins && let Some(pinned) = self.take_upload() {
                drop(pinned);
                self.note_upload_pin_dropped();
                continue;
            }
            if !self.release_device_block()? {
                break;
            }
        }
        Ok(())
    }
}

struct Allocation {
    raw: Option<bridge::Buffer>,
    kv_table_bytes: Option<Rc<Cell<u64>>>,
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
        if let Some(total) = &self.kv_table_bytes {
            if let Some(raw) = &mut self.raw
                && raw.free_table().is_err()
            {
                // Unconfirmed releases stay charged to the quarantined context.
                return;
            }
            total.set(total.get() - self.bytes);
        }
        self.accounting
            .borrow_mut()
            .subtract(self.bucket, self.bytes);
        if self.bucket == Bucket::Classified(AllocationClass::Scratch)
            && let Some(buf) = self.raw.take()
        {
            self.pool.borrow_mut().put(buf, self.bytes);
        } else if self.bucket == Bucket::Classified(AllocationClass::Weight)
            && !self.accounting.borrow().has_live_weights()
        {
            let mut pool = self.pool.borrow_mut();
            pool.clear_readback_on_last_weight();
            pool.release_uploads();
        }
    }
}

// The submission owns the pin until the stream completes. A live reader
// independently owns it until it copies out the result or is dropped.
struct TransferStaging {
    pinned: bridge::PinnedHost,
    bytes: usize,
    charge: PendingCharge,
    pool_epoch: u64,
}

struct PendingCharge {
    reserved: u64,
    accounting: Rc<RefCell<Accounting>>,
}

impl Drop for PendingCharge {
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
    kv_pins: Vec<vmm::Pin>,
    graphs: Vec<Rc<graph::Executable>>,
    transfer: Option<(Rc<Allocation>, Rc<TransferStaging>)>,
    upload: Option<(Rc<Allocation>, Rc<upload::UploadPin>)>,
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
    batch_kv: RefCell<Vec<vmm::Pin>>,
    graphs: graph::State,
    // Only the current stream batch may reuse private quantizer workspace.
    int8_scratch: RefCell<Option<(CudaBuffer, CudaBuffer)>>,
    pending: RefCell<Vec<Submission>>,
    counts: RefCell<BTreeMap<&'static str, u64>>,
}

impl Device {
    fn reap(&self) {
        let poll_event = |event: &bridge::Event| {
            #[cfg(all(test, target_os = "linux"))]
            match self.graphs.fault.get() {
                graph::Fault::HoldEvent => return None,
                fault @ (graph::Fault::Query | graph::Fault::QueryThenHoldEvent) => {
                    self.graphs.fault.set(if fault == graph::Fault::Query {
                        graph::Fault::None
                    } else {
                        graph::Fault::HoldEvent
                    });
                    return Some(Err(ExecutorError::BackendFailure(
                        "injected CUDA query failure",
                    )));
                }
                _ => {}
            }
            event.poll()
        };
        let mut pending = self.pending.borrow_mut();
        if pending.is_empty() {
            return;
        }
        let mut completed = 0;
        for submission in pending.iter() {
            // A record/query error is terminal for the caller, but does not
            // establish that the stream has stopped using this batch.
            if submission.result.get().is_none()
                && let Some(result) = poll_event(&submission.event)
            {
                if result.is_ok() {
                    completed = submission.serial;
                } else if !submission.graphs.is_empty() {
                    self.invalidate_graph();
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
                return !submission.retained.is_empty()
                    || !submission.kv_pins.is_empty()
                    || !submission.graphs.is_empty()
                    || submission.transfer.is_some()
                    || submission.upload.is_some();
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
        self.raw.require_allocation_context()?;
        if initial.is_some() && !self.graphs.building_table.get() {
            self.reject_trace()?;
        }
        let requested = bucket.allocation_bytes(bytes)?;
        let alloc_len = usize::try_from(requested)
            .map_err(|_| ExecutorError::ResourceLimit("CUDA allocation exceeds address space"))?;
        let length = usize::try_from(bytes.max(4))
            .map_err(|_| ExecutorError::ResourceLimit("CUDA allocation exceeds address space"))?;
        let mut pool = self.pool.borrow_mut();
        let pooled = if bucket == Bucket::Classified(AllocationClass::Scratch) {
            pool.take(requested)
        } else {
            None
        };
        let physical = if let Some(buf) = &pooled {
            u64::try_from(buf.byte_len())
                .map_err(|_| ExecutorError::Overflow("CUDA buffer length overflows"))?
        } else {
            requested
        };
        let reservation = self.accounting.borrow_mut().reserve_buffers(
            bucket,
            &[physical],
            &mut pool,
            self.limits,
        );
        if let Err(error) = reservation {
            if let Some(buf) = pooled {
                pool.put(buf, physical);
            }
            return Err(error);
        }
        drop(pool);

        let reused = pooled.is_some();
        let raw = if let Some(buf) = pooled {
            buf
        } else {
            match self.raw.allocate(alloc_len) {
                Ok(buf) => buf,
                Err(err) => {
                    self.accounting.borrow_mut().subtract(bucket, physical);
                    return Err(err);
                }
            }
        };
        let initialized = if let Some(data) = initial {
            self.raw.upload(&raw, data)
        } else if zero_init {
            self.raw
                .zero_fill(&raw, if reused { length } else { alloc_len })
        } else {
            Ok(())
        };
        if let Err(err) = initialized {
            // An upload without a confirmed drain belongs to the context
            // until teardown. Do not recycle it or refund its reservation.
            if raw.upload_unconfirmed() {
                self.accounting
                    .borrow_mut()
                    .quarantine_upload(bucket, physical);
            } else {
                self.accounting.borrow_mut().subtract(bucket, physical);
                if reused {
                    self.pool.borrow_mut().put(raw, physical);
                }
            }
            return Err(err);
        }

        Ok(Rc::new(Allocation {
            raw: Some(raw),
            kv_table_bytes: None,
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

    // A readback reserves both the pinned destination and the returned Vec.
    // Uploads have no result and always own a private pin.
    fn pinned_staging(&self, bytes: usize, result_bytes: u64) -> Result<TransferStaging> {
        self.raw.require_allocation_context()?;
        let mut pool = self.pool.borrow_mut();
        let mut accounting = self.accounting.borrow_mut();
        let live = accounting.report.total_owned_bytes()?;
        let available = (self.limits.max_total_bytes - live).saturating_sub(result_bytes);
        let required = bytes.max(4) as u64;
        let cached = if result_bytes != 0
            && pool
                .readback
                .as_ref()
                .is_some_and(|(n, _)| (required..=available).contains(n))
        {
            pool.take_readback()
        } else {
            None
        };
        let capacity = cached.as_ref().map_or(required, |(n, _)| *n);
        let reservation = accounting.reserve_buffers(
            Bucket::Pending,
            &[capacity, result_bytes],
            &mut pool,
            self.limits,
        );
        let reserved = match reservation {
            Ok(reserved) => reserved,
            Err(error) => {
                if let Some((capacity, pinned)) = cached {
                    let epoch = pool.readback_epoch;
                    pool.put_readback(epoch, capacity, pinned);
                }
                return Err(error);
            }
        };
        drop(accounting);
        let charge = PendingCharge {
            reserved,
            accounting: Rc::clone(&self.accounting),
        };
        let pinned = match cached {
            Some((_, pinned)) => pinned,
            None => self.raw.alloc_pinned(bytes.max(4))?,
        };
        Ok(TransferStaging {
            pinned,
            bytes,
            charge,
            pool_epoch: pool.readback_epoch,
        })
    }

    fn prepare_submission(&self) -> Result<Submission> {
        self.reject_trace()?;
        self.reap();
        self.prepare_submission_reaped()
    }

    fn prepare_submission_reaped(&self) -> Result<Submission> {
        self.accounting.borrow().admit_submission(self.limits)?;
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
            kv_pins: Vec::new(),
            graphs: Vec::new(),
            transfer: None,
            upload: None,
        })
    }

    fn submit(&self, mut submission: Submission) -> Result<SubmissionResult> {
        submission.retained = std::mem::take(&mut *self.batch_retained.borrow_mut());
        submission.kv_pins = std::mem::take(&mut *self.batch_kv.borrow_mut());
        submission.graphs = self.graphs.batch.take();
        self.int8_scratch.take();
        self.record_submission(submission)
    }

    fn record_submission(&self, submission: Submission) -> Result<SubmissionResult> {
        self.serial.set(submission.serial);
        #[cfg(all(test, target_os = "linux"))]
        let result = if self.graphs.fault.get() == graph::Fault::Record {
            self.graphs.fault.set(graph::Fault::None);
            Err(ExecutorError::BackendFailure(
                "injected CUDA event record failure",
            ))
        } else {
            submission.event.record()
        };
        #[cfg(not(all(test, target_os = "linux")))]
        let result = submission.event.record();
        if let Err(err) = result {
            if !submission.graphs.is_empty() {
                self.invalidate_graph();
            }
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
        if let Some(trace) = self.graphs.trace.borrow_mut().as_mut() {
            return trace.record(kernel, buffers, params, grid, block, shared_mem);
        }
        if buffers.iter().any(|buffer| buffer.graph.is_some()) {
            self.invalidate_graph();
        }
        let mut raw_bufs = Vec::with_capacity(buffers.len());
        let mut retained = Vec::with_capacity(buffers.len());
        for buf in buffers {
            raw_bufs.push(buf.allocation.raw()?);
            retained.push(Rc::clone(&buf.allocation));
        }
        self.raw
            .launch(kernel, &raw_bufs, params, grid, block, shared_mem)?;
        self.retain(&retained);
        self.graphs.direct_launch();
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
        self.reject_trace()?;
        let ran = self.raw.cublas_sgemm(
            out.allocation.raw()?,
            input.allocation.raw()?,
            weight.allocation.raw()?,
            tokens,
            rows,
            width,
        )?;
        if ran {
            self.graphs.direct_launch();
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
    graph: Option<graph::Slot>,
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

/// Private destination for ordered weight uploads on one CUDA generation.
pub struct CudaWeightWriter {
    buffer: CudaBuffer,
    written: Option<u64>,
    last: Option<SubmissionResult>,
}

impl CudaWeightWriter {
    fn require_completed(&self) -> Result<()> {
        if let Some(last) = &self.last {
            last.get()
                .ok_or(ExecutorError::InvalidArgument("CUDA weight upload pending"))?
                .clone()?;
        }
        Ok(())
    }
}

/// Independent native CUDA backend.
pub struct CudaBackend {
    options: CudaOptions,
    device: Rc<Device>,
    retirement: Rc<CudaFenceRetirement>,
    capabilities: BackendCapabilities,
    cache_report: KernelCacheReport,
}

impl CudaBackend {
    /// Open native CUDA device 0 with the requested resource limits.
    pub fn new(owner: u64, limits: ResourceLimits) -> Result<Self> {
        Self::new_with_options(owner, limits, CudaOptions::default())
    }

    /// Open CUDA device zero with explicit kernel selection.
    pub fn new_with_options(
        owner: u64,
        limits: ResourceLimits,
        options: CudaOptions,
    ) -> Result<Self> {
        Self::new_on_device_with_options(owner, 0, limits, options)
    }

    /// Open a specific native CUDA device ordinal with the requested resource limits.
    pub fn new_on_device(owner: u64, ordinal: u32, limits: ResourceLimits) -> Result<Self> {
        Self::new_on_device_with_options(owner, ordinal, limits, CudaOptions::default())
    }

    /// Open exactly the requested device with explicit kernel selection.
    pub fn new_on_device_with_options(
        owner: u64,
        ordinal: u32,
        limits: ResourceLimits,
        options: CudaOptions,
    ) -> Result<Self> {
        Self::new_on_device_with_options_and_kernel_cache(
            owner,
            ordinal,
            limits,
            options,
            &KernelCacheConfig::default(),
        )
    }

    /// Observed native work and cache outcome for this construction.
    #[must_use]
    pub const fn kernel_cache_report(&self) -> &KernelCacheReport {
        &self.cache_report
    }

    /// Open a CUDA device, optionally reusing PTX from a private disk cache.
    ///
    /// # Errors
    /// Returns an error for invalid settings or if native initialization fails.
    /// Cache I/O and rejected PTX fall back to live compilation.
    pub fn new_on_device_with_kernel_cache(
        owner: u64,
        ordinal: u32,
        limits: ResourceLimits,
        cache: &KernelCacheConfig,
    ) -> Result<Self> {
        Self::new_on_device_with_options_and_kernel_cache(
            owner,
            ordinal,
            limits,
            CudaOptions::default(),
            cache,
        )
    }

    /// Select kernels independently of PTX reuse. All dispatch modes share the
    /// same compiled source, but each backend owns its module and graph state.
    pub fn new_on_device_with_options_and_kernel_cache(
        owner: u64,
        ordinal: u32,
        limits: ResourceLimits,
        options: CudaOptions,
        cache: &KernelCacheConfig,
    ) -> Result<Self> {
        minifield_kernel_cache::validate(cache)
            .map_err(|_| ExecutorError::InvalidArgument("invalid CUDA kernel cache settings"))?;
        let (raw, info, cache_report) = bridge::Device::new(ordinal, cache)?;
        if options.decode_graph {
            raw.require_graphs()?;
        }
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
            batch_kv: RefCell::new(Vec::new()),
            graphs: graph::State::default(),
            int8_scratch: RefCell::new(None),
            pending: RefCell::new(Vec::new()),
            counts: RefCell::new(BTreeMap::new()),
        });
        let retirement = Rc::new(CudaFenceRetirement::new(Rc::clone(&device)));
        Ok(Self {
            options,
            device,
            retirement,
            capabilities: Self::capabilities_for(limits),
            cache_report,
        })
    }

    fn capabilities_for(limits: ResourceLimits) -> BackendCapabilities {
        let operations = OperationSet::empty()
            .with(OperationKind::Copy)
            .with(OperationKind::RectCopy2d)
            .with(OperationKind::CopyF32Span)
            .with(OperationKind::PrefixMinRows)
            .with(OperationKind::GatherRows)
            .with(OperationKind::GatherColumns)
            .with(OperationKind::Add)
            .with(OperationKind::Multiply)
            .with(OperationKind::Linear)
            .with(OperationKind::RowRmsNorm)
            .with(OperationKind::Rotary)
            .with(OperationKind::PrefixRotary)
            .with(OperationKind::GroupedQueryAttention)
            .with(OperationKind::RelativeAttention)
            .with(OperationKind::ScaledAdd)
            .with(OperationKind::CrossAttention)
            .with(OperationKind::CenteredGluConvolution)
            .with(OperationKind::GatedShortConvolution)
            .with(OperationKind::CausalDepthwiseSilu)
            .with(OperationKind::GatedDelta)
            .with(OperationKind::SoftmaxTopk)
            .with(OperationKind::IndexedLinear)
            .with(OperationKind::WeightedRows)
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
            .with(OperationKind::Conv2dStride2)
            .with(OperationKind::TemporalWindows)
            .with(OperationKind::PreciseTemporal)
            .with(OperationKind::HarmonicSource)
            .with(OperationKind::CenteredSpectrum)
            .with(OperationKind::CenteredWaveform)
            .with(OperationKind::Relu)
            .with(OperationKind::MeanPoolRows)
            .with(OperationKind::SignalRows)
            .with(OperationKind::NormalizeRows)
            .with(OperationKind::ModulateRows);
        BackendCapabilities {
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
        }
    }

    #[must_use]
    pub fn device_info(&self) -> &CudaDeviceInfo {
        &self.device.info
    }

    #[must_use]
    pub fn dispatch_counts(&self) -> BTreeMap<&'static str, u64> {
        self.device.counts.borrow().clone()
    }

    /// Total recorded dispatches on this device since the last reset, saturating
    /// at `u64::MAX`. Counts direct kernel launches, kernels in launched graphs,
    /// checked F32 span copies and successful library calls, not individual
    /// kernels inside library calls.
    #[must_use]
    pub fn dispatch_total(&self) -> u64 {
        self.device
            .counts
            .borrow()
            .values()
            .copied()
            .fold(0, u64::saturating_add)
    }

    pub fn reset_dispatch_counts(&self) {
        self.device.counts.borrow_mut().clear();
    }

    fn preflight_allocation(
        &self,
        shape: Shape,
        dtype: DType,
        class: AllocationClass,
    ) -> Result<()> {
        let layout = TensorLayout::contiguous(dtype, shape)?;
        let physical = Bucket::Classified(class).allocation_bytes(layout.byte_extent())?;
        self.device.reap();
        self.device.raw.require_allocation_context()?;
        // Idle storage can be reused or evicted at admission, after encoding.
        let live = self.device.accounting.borrow().report.total_owned_bytes()?;
        self.device.limits.validate_allocation(physical, live)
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
        self.device.reap();
        self.allocate_after_reap(shape, dtype, class, initial, zero_init)
    }

    // Slot resize has already reaped before borrowing its state. Reaping
    // here could retire a pin and recursively borrow that same slot.
    fn allocate_after_reap(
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
            graph: None,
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

    fn writable(&self, buffer: &CudaBuffer, dtype: DType) -> Result<()> {
        self.check(buffer, dtype)?;
        if buffer.descriptor.access != BufferAccess::ReadWrite {
            return Err(ExecutorError::InvalidArgument(
                "CUDA destination buffer is read-only",
            ));
        }
        Ok(())
    }

    fn output(&self, buffer: &CudaBuffer, expected: Shape) -> Result<()> {
        self.writable(buffer, DType::F32)?;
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
        self.preflight_allocation(shape, DType::F32, AllocationClass::Scratch)?;
        let bytes = encode_words(values.iter().map(|v| v.to_bits()))?;
        self.allocate(shape, DType::F32, AllocationClass::Scratch, Some(&bytes))
    }

    fn stage_u32(&self, values: &[u32]) -> Result<CudaBuffer> {
        let count = u64::try_from(values.len())
            .map_err(|_| ExecutorError::Overflow("CUDA staged u32 count overflows"))?;
        let bytes_len = product(count, 4)?;
        let shape = Shape::new(&[bytes_len])?;
        self.preflight_allocation(shape, DType::U8, AllocationClass::Scratch)?;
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

#[cfg(test)]
mod accounting_tests {
    use super::{Accounting, Bucket, ScratchPool};
    use minifield_engine_api::{
        AllocationClass, ExecutorError, ResourceLimits, ResourceReport, Result,
    };

    const LIMITS: ResourceLimits = ResourceLimits {
        max_allocation_bytes: 512,
        max_total_bytes: 1024,
        max_pending_operations: 2,
    };

    #[test]
    fn scratch_admission_checks_the_full_bucket_before_charging() -> Result<()> {
        let scratch = Bucket::Classified(AllocationClass::Scratch);
        let bytes = scratch.allocation_bytes(260)?;
        assert_eq!(bytes, 512);
        assert_eq!(scratch.allocation_bytes(1)?, 256);
        assert!(matches!(
            scratch.allocation_bytes(u64::MAX),
            Err(ExecutorError::Overflow(_))
        ));

        let mut accounting = Accounting::default();
        let mut pool = ScratchPool::new(LIMITS.max_total_bytes);
        for tight in [
            ResourceLimits {
                max_allocation_bytes: 300,
                ..LIMITS
            },
            ResourceLimits {
                max_total_bytes: 300,
                ..LIMITS
            },
        ] {
            assert!(matches!(
                accounting.reserve_buffers(scratch, &[bytes], &mut pool, tight),
                Err(ExecutorError::ResourceLimit(_))
            ));
            assert_eq!(accounting.report, ResourceReport::default());
            assert_eq!(accounting.peak, 0);
        }
        let charged = accounting.reserve_buffers(scratch, &[bytes], &mut pool, LIMITS)?;
        assert_eq!(accounting.report.scratch_bytes, 512);
        accounting.subtract(scratch, charged);
        assert_eq!(accounting.report, ResourceReport::default());
        assert_eq!(accounting.peak, 512);
        Ok(())
    }

    #[test]
    fn weight_charge_does_not_round_to_a_scratch_bucket() -> Result<()> {
        let weight = Bucket::Classified(AllocationClass::Weight);
        let mut accounting = Accounting::default();
        let mut pool = ScratchPool::new(LIMITS.max_total_bytes);
        let tight = ResourceLimits {
            max_allocation_bytes: 260,
            max_total_bytes: 260,
            ..LIMITS
        };
        accounting.reserve_buffers(weight, &[weight.allocation_bytes(260)?], &mut pool, tight)?;
        assert_eq!(accounting.report.resident_weight_bytes, 260);
        assert_eq!(accounting.peak, 260);
        Ok(())
    }

    #[test]
    fn pending_reservation_counts_idle_storage_and_rolls_back_atomically() -> Result<()> {
        let mut accounting = Accounting::default();
        // This test only needs the idle byte count: rejected reservations must
        // not touch the cache, and the accepted ones fit without eviction.
        let mut pool = ScratchPool {
            total_bytes: 256,
            ..ScratchPool::new(LIMITS.max_total_bytes)
        };
        accounting.reserve_buffers(
            Bucket::Classified(AllocationClass::Scratch),
            &[256],
            &mut pool,
            LIMITS,
        )?;
        let reserved =
            accounting.reserve_buffers(Bucket::Pending, &[256, 256], &mut pool, LIMITS)?;
        assert_eq!(reserved, 512);
        let full = accounting.report_with_pool(pool.total_bytes);
        assert_eq!(full.scratch_bytes, 512);
        assert_eq!(full.pending_operation_bytes, 512);
        assert_eq!(full.total_owned_bytes()?, LIMITS.max_total_bytes);
        assert_eq!(accounting.peak, LIMITS.max_total_bytes);

        let unbounded = ResourceLimits {
            max_allocation_bytes: u64::MAX,
            max_total_bytes: u64::MAX,
            ..LIMITS
        };
        assert!(matches!(
            accounting.reserve_buffers(Bucket::Pending, &[u64::MAX - 768, 4], &mut pool, unbounded),
            Err(ExecutorError::Overflow(_))
        ));
        assert!(matches!(
            accounting.reserve_buffers(Bucket::Pending, &[128, 132], &mut pool, LIMITS),
            Err(ExecutorError::ResourceLimit(_))
        ));
        assert_eq!(accounting.report_with_pool(pool.total_bytes), full);
        assert_eq!(accounting.peak, LIMITS.max_total_bytes);
        accounting.subtract(Bucket::Pending, reserved);
        let released = accounting.report_with_pool(pool.total_bytes);
        assert_eq!(released.total_owned_bytes()?, 512);
        assert_eq!(released.pending_operation_bytes, 0);
        assert_eq!(accounting.peak, LIMITS.max_total_bytes);
        Ok(())
    }
}

#[cfg(all(test, target_os = "linux"))]
mod readback_tests {
    use super::{CudaBackend, bridge::BufferReleaseFault};
    use minifield_engine_api::{
        AllocationClass, CompletionPoll, DType, ExecutorError, InferenceCompletion, InferenceOps,
        KvLayout, KvOptions, KvPrecision, RangedWeightOps, ResourceLimits, ResourceReport, Result,
        Shape, WeightChunk,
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
    fn stage_placement_reclaims_only_idle_device_scratch() -> Result<()> {
        use super::graph::Fault;

        let limits = ResourceLimits {
            max_allocation_bytes: 4096,
            max_total_bytes: 16384,
            max_pending_operations: 1,
        };
        let mut backend = CudaBackend::new(1, limits)?;
        let shape = Shape::new(&[4])?;
        let source = backend.upload_f32(shape, &[2.0; 4])?;
        drop(backend.allocate_f32(shape)?);
        backend.device.graphs.fault.set(Fault::HoldEvent);
        let mut reader = backend.read_f32_async(&source)?;
        drop(source);
        let held = backend.admission_report()?;
        assert!(backend.resource_report().scratch_bytes > held.scratch_bytes);
        assert!(backend.release_idle_device_scratch()?);
        assert_eq!(backend.resource_report(), held);
        assert!(!backend.release_idle_device_scratch()?);
        backend.device.graphs.fault.set(Fault::None);
        reap_all(&backend);
        assert_eq!(reader.poll_step(), CompletionPoll::Ready(Ok(vec![2.0; 4])));
        Ok(())
    }

    const RECLAIM_LIMITS: ResourceLimits = ResourceLimits {
        max_allocation_bytes: 32 << 10,
        max_total_bytes: 64 << 10,
        max_pending_operations: 2,
    };

    fn assert_reclaim_quarantine(backend: &mut CudaBackend, shape: Shape, held: ResourceReport) {
        let failure = ExecutorError::BackendFailure("CUDA context has unconfirmed frees");
        assert_eq!(backend.release_idle_device_scratch(), Err(failure.clone()));
        assert_eq!(backend.admission_report(), Err(failure.clone()));
        // Neither the reusable scratch block nor a new allocation can be admitted.
        assert_eq!(
            backend
                .allocate_f32_uninit(shape, AllocationClass::Scratch)
                .err(),
            Some(failure.clone())
        );
        assert_eq!(
            backend.begin_weight(shape, DType::F32).err(),
            Some(failure.clone())
        );
        // A small staging budget would normally decline rather than fail.
        assert_eq!(
            backend.begin_weight_upload(shape, DType::F32).err(),
            Some(failure)
        );
        assert_eq!(backend.resource_report(), held);
    }

    #[test]
    #[ignore = "requires real native CUDA device"]
    fn stage_placement_partial_reclaim_refunds_only_confirmed_frees() -> Result<()> {
        let shape = Shape::new(&[1])?;
        for (fault, message) in [
            (
                BufferReleaseFault::Activate,
                "CUDA context activation failed",
            ),
            (BufferReleaseFault::Free, "CUDA idle scratch free failed"),
        ] {
            let mut backend = CudaBackend::new(1, RECLAIM_LIMITS)?;
            let first = backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
            let second = backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
            let _live = backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
            let bucket_bytes = backend.resource_report().scratch_bytes / 3;
            drop(first);
            drop(second);
            let mut held = backend.resource_report();
            let peak = backend.peak_accounted_bytes()?;
            backend.device.raw.fail_buffer_release_after(1, fault);
            assert_eq!(
                backend.release_idle_device_scratch(),
                Err(ExecutorError::BackendFailure(message))
            );
            held.scratch_bytes -= bucket_bytes;
            assert_eq!(backend.resource_report(), held);
            assert_reclaim_quarantine(&mut backend, shape, held);
            assert_eq!(backend.peak_accounted_bytes()?, peak);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires real native CUDA device"]
    fn stage_placement_cannot_reclaim_after_unconfirmed_kv_table_free() -> Result<()> {
        let mut backend = CudaBackend::new(1, RECLAIM_LIMITS)?;
        let shape = Shape::new(&[1])?;
        drop(backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?);
        let mut held = backend.resource_report();
        let slot = backend.reserve_static_kv(
            KvLayout::new(64, 1, 1, 64)?,
            KvOptions {
                precision: KvPrecision::Int8G64,
                free_vram_reserve_bytes: 0,
            },
        )?;
        backend.resize_kv(&slot, 1)?;
        held.cache_bytes = backend.kv_stats(&slot)?.table_bytes;
        assert!(held.cache_bytes > 0);
        backend
            .device
            .raw
            .fail_buffer_release_after(0, BufferReleaseFault::Free);
        drop(slot);
        assert_eq!(backend.resource_report(), held);
        assert_reclaim_quarantine(&mut backend, shape, held);
        Ok(())
    }

    #[test]
    #[ignore = "requires real native CUDA device"]
    fn implicit_eviction_refunds_only_confirmed_device_blocks() -> Result<()> {
        let limits = ResourceLimits {
            max_allocation_bytes: 4096,
            max_total_bytes: 4096,
            max_pending_operations: 1,
        };
        let shape = Shape::new(&[1])?;
        for fault in [None, Some(BufferReleaseFault::Free)] {
            let mut backend = CudaBackend::new(1, limits)?;
            let _kept = backend.upload_f32_classified(shape, &[2.0], AllocationClass::Weight)?;
            let first = backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
            let second = backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
            let third = backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
            drop((first, second, third));
            let mut held = backend.resource_report();
            let bucket_bytes = held.scratch_bytes / 3;
            let bytes = limits.max_total_bytes - held.resident_weight_bytes - bucket_bytes;
            let sized = Shape::new(&[bytes])?;
            if let Some(fault) = fault {
                let peak = backend.peak_accounted_bytes()?;
                backend.device.raw.fail_buffer_release_after(1, fault);
                assert_eq!(
                    backend.begin_weight(sized, DType::U8).err(),
                    Some(ExecutorError::BackendFailure(
                        "CUDA idle scratch free failed"
                    ))
                );
                held.scratch_bytes -= bucket_bytes;
                assert_reclaim_quarantine(&mut backend, shape, held);
                assert_eq!(backend.peak_accounted_bytes()?, peak);
            } else {
                let writer = backend.begin_weight(sized, DType::U8)?;
                held.scratch_bytes = bucket_bytes;
                held.resident_weight_bytes += bytes;
                assert_eq!(backend.resource_report(), held);
                let reused = backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
                assert_eq!(backend.resource_report(), held);
                drop((writer, reused));
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires real native CUDA device"]
    fn implicit_eviction_failure_preserves_cached_readback_pin() -> Result<()> {
        let mut backend = CudaBackend::new(1, RECLAIM_LIMITS)?;
        let shape = Shape::new(&[4])?;
        let source = backend.upload_f32_classified(shape, &[2.0; 4], AllocationClass::Weight)?;
        let mut read = backend.read_f32_async(&source)?;
        reap_all(&backend);
        assert_eq!(read.poll_step(), CompletionPoll::Ready(Ok(vec![2.0; 4])));
        assert_eq!(backend.resource_report().scratch_bytes, 16);
        drop(backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?);
        let budget =
            RECLAIM_LIMITS.max_total_bytes - backend.resource_report().total_owned_bytes()?;
        let first = backend.begin_weight(Shape::new(&[budget / 2])?, DType::U8)?;
        let second = backend.begin_weight(Shape::new(&[budget - budget / 2])?, DType::U8)?;
        let held = backend.resource_report();
        assert_eq!(held.total_owned_bytes()?, RECLAIM_LIMITS.max_total_bytes);
        backend
            .device
            .raw
            .fail_buffer_release_after(0, BufferReleaseFault::Free);
        assert_eq!(
            backend.read_f32_async(&source).err(),
            Some(ExecutorError::BackendFailure(
                "CUDA idle scratch free failed"
            ))
        );
        assert_reclaim_quarantine(&mut backend, shape, held);
        drop((first, second));
        Ok(())
    }

    #[test]
    #[ignore = "requires real native CUDA device"]
    fn implicit_eviction_failure_precedes_kv_growth() -> Result<()> {
        let layout = KvLayout::new(64, 1, 1, 64)?;
        let mut backend = CudaBackend::new(
            1,
            ResourceLimits {
                max_total_bytes: layout.capacity_bytes() + 8,
                ..RECLAIM_LIMITS
            },
        )?;
        let shape = Shape::new(&[1])?;
        drop(backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?);
        let slot = backend.reserve_static_kv(
            layout,
            KvOptions {
                precision: KvPrecision::Int8G64,
                free_vram_reserve_bytes: 0,
            },
        )?;
        let held = backend.resource_report();
        backend
            .device
            .raw
            .fail_buffer_release_after(0, BufferReleaseFault::Free);
        assert_eq!(
            backend.resize_kv(&slot, 1),
            Err(ExecutorError::BackendFailure(
                "CUDA idle scratch free failed"
            ))
        );
        assert_eq!(slot.backed_rows(), 0);
        assert_reclaim_quarantine(&mut backend, shape, held);
        Ok(())
    }

    #[test]
    #[ignore = "requires real native CUDA device"]
    fn ranged_weight_requires_ordered_complete_immutable_storage() -> Result<()> {
        let limits = ResourceLimits {
            max_allocation_bytes: 4096,
            max_total_bytes: 4096,
            max_pending_operations: 1,
        };
        let mut backend = CudaBackend::new(1, limits)?;
        let foreign = CudaBackend::new(1, limits)?;
        let shape = Shape::new(&[3])?;
        let mut writer = backend.begin_weight(shape, DType::F32)?;
        let mut first = backend.append_weight(&mut writer, 0, WeightChunk::F32(&[1.0, -2.5]))?;
        reap_all(&backend);
        assert_eq!(first.poll_step(), CompletionPoll::Ready(Ok(())));
        let mut last = backend.append_weight(&mut writer, 8, WeightChunk::F32(&[3.5]))?;
        reap_all(&backend);
        assert_eq!(last.poll_step(), CompletionPoll::Ready(Ok(())));
        let mut weight = backend.finish_weight(writer)?;
        let blank = backend.allocate_f32_classified(shape, AllocationClass::Cache)?;
        assert!(backend.copy(&mut weight, &blank).is_err());
        drop(blank);
        let mut read = backend.read_f32_async(&weight)?;
        reap_all(&backend);
        assert_eq!(
            read.poll_step(),
            CompletionPoll::Ready(Ok(vec![1.0, -2.5, 3.5]))
        );
        drop(weight);

        let bytes = WeightChunk::U8(&[7, 8]);
        let mut writer = backend.begin_weight(shape, DType::U8)?;
        assert!(matches!(
            foreign.append_weight(&mut writer, 0, bytes),
            Err(ExecutorError::WrongBackend)
        ));
        assert!(backend.append_weight(&mut writer, 0, bytes).is_err());
        drop(writer);
        let mut writer = backend.begin_weight(shape, DType::U8)?;
        drop(backend.append_weight(&mut writer, 0, bytes)?);
        reap_all(&backend);
        assert!(backend.append_weight(&mut writer, 1, bytes).is_err());
        assert!(backend.finish_weight(writer).is_err());
        let mut writer = backend.begin_weight(shape, DType::U8)?;
        backend.advance_generation()?;
        assert!(matches!(
            backend.append_weight(&mut writer, 0, bytes),
            Err(ExecutorError::StaleBuffer)
        ));
        drop(writer);
        assert_eq!(backend.resource_report(), ResourceReport::default());
        Ok(())
    }

    #[test]
    #[ignore = "requires real native CUDA device"]
    fn ranged_weight_retains_both_sides_until_confirmed_retirement() -> Result<()> {
        use super::graph::Fault;

        let backend = CudaBackend::new(
            1,
            ResourceLimits {
                max_allocation_bytes: 32,
                max_total_bytes: 32,
                max_pending_operations: 1,
            },
        )?;
        let shape = Shape::new(&[16])?;
        for fault in [Fault::HoldEvent, Fault::Upload, Fault::Query] {
            let mut writer = backend.begin_weight(shape, DType::U8)?;
            backend.device.graphs.fault.set(fault);
            let upload = backend.append_weight(&mut writer, 0, WeightChunk::U8(&[7; 16]));
            if fault == Fault::Upload {
                assert!(upload.is_err());
                backend.device.graphs.fault.set(Fault::HoldEvent);
                drop(writer);
            } else {
                let mut fence = upload?;
                if fault == Fault::Query {
                    assert!(matches!(fence.poll_step(), CompletionPoll::Ready(Err(_))));
                } else {
                    assert_eq!(fence.poll_step(), CompletionPoll::Pending);
                }
                assert!(backend.finish_weight(writer).is_err());
            }
            let held = backend.resource_report();
            assert_eq!(held.resident_weight_bytes, 16);
            assert_eq!(held.pending_operation_bytes, 16);
            assert!(backend.begin_weight(shape, DType::U8).is_err());
            backend.device.graphs.fault.set(Fault::None);
            if fault == Fault::Query {
                drop(backend.fence()?);
            }
            assert_eq!(reap_all(&backend), ResourceReport::default());
        }
        Ok(())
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
