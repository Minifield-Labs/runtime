//! CUDA packed-cache backing. VA is reserved at slot creation; only physical
//! mappings and the immutable device page table enter the resource ledger.
use crate::{Accounting, Bucket, CudaBackend, CudaBuffer, Device, bridge};
use minifield_engine_api::{
    AllocationClass, DType, ExecutorError, KV_PAGE_ROWS, KvBacking, KvLayout, KvOptions,
    KvSharePin, KvSlot, KvStats, Result, Shape,
};
use std::{cell::RefCell, rc::Rc, sync::Mutex};

#[cfg(test)]
mod tests;

pub(crate) const CHUNK: u64 = 2 << 20;
const CACHE: Bucket = Bucket::Classified(AllocationClass::Cache);
// Contexts are not Send, but distinct backend instances on different threads
// can target the same physical device. Serialize only physical growth.
static ADMISSION: Mutex<()> = Mutex::new(());

#[cfg(any(target_os = "linux", test))]
pub(crate) fn compatible(granularity: u64) -> bool {
    granularity != 0 && CHUNK.is_multiple_of(granularity)
}

pub(crate) fn rounded(bytes: u64) -> Result<u64> {
    bytes
        .checked_next_multiple_of(CHUNK)
        .ok_or(ExecutorError::Overflow("CUDA KV chunk rounding overflow"))
}

fn admit(free: u64, growth: u64, table: u64, floor: u64) -> Result<()> {
    if free
        .checked_sub(growth)
        .and_then(|n| n.checked_sub(table))
        .is_some_and(|n| n >= floor)
    {
        Ok(())
    } else {
        Err(ExecutorError::ResourceLimit(
            "insufficient CUDA KV headroom",
        ))
    }
}

pub(crate) struct Storage {
    state: RefCell<State>,
}

type Owner = Rc<RefCell<Mapping>>;

// Owners know neither their exporting slot nor the device's submission queue.
// The logical extent and all borrowed high waters are independent.
struct Mapping {
    memory: bridge::Memory,
    accounting: Rc<RefCell<Accounting>>,
    capacity: u64,
    physical: u64,
    requested: u64,
    pins: std::collections::BTreeMap<u64, usize>,
}

impl Mapping {
    fn reserve(gpu: &CudaBackend, capacity: u64, enable: bool) -> Result<Owner> {
        gpu.device.raw.require_allocation_context()?;
        let memory = gpu.device.raw.reserve_memory(capacity, enable)?;
        Ok(Rc::new(RefCell::new(Self {
            memory,
            accounting: Rc::clone(&gpu.device.accounting),
            capacity,
            physical: 0,
            requested: 0,
            pins: std::collections::BTreeMap::new(),
        })))
    }

    fn suffix(gpu: &CudaBackend, capacity: u64) -> Result<Owner> {
        let owner = Self::reserve(gpu, capacity, true)?;
        if !owner.borrow().memory.is_virtual() {
            return Err(ExecutorError::BackendFailure(
                "CUDA KV VMM capability changed",
            ));
        }
        Ok(owner)
    }

    fn target(&self, payload: u64) -> Result<u64> {
        if self.memory.is_virtual() {
            rounded(payload)
        } else if payload == 0 {
            Ok(0)
        } else {
            Ok(self.capacity)
        }
    }

    fn grow(&mut self, device: &Device, target: u64) -> Result<()> {
        if target <= self.physical {
            return Ok(());
        }
        device.raw.require_allocation_context()?;
        let growth = target - self.physical;
        self.accounting.borrow_mut().reserve_buffers(
            CACHE,
            &[growth],
            &mut device.pool.borrow_mut(),
            device.limits,
        )?;
        if let Err(error) = self.memory.resize(target) {
            // Keep the provisional charge if cleanup cannot be proved.
            self.memory.resize(self.physical)?;
            self.accounting.borrow_mut().subtract(CACHE, growth);
            return Err(error);
        }
        self.physical = target;
        Ok(())
    }

    fn trim(&mut self, requested: u64) -> Result<()> {
        let target = requested.max(self.pins.last_key_value().map_or(0, |(&bytes, _)| bytes));
        if target < self.physical {
            self.memory.resize(target)?;
            self.accounting
                .borrow_mut()
                .subtract(CACHE, self.physical - target);
            self.physical = target;
        }
        self.requested = requested;
        Ok(())
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // A provisional owner can be abandoned before a State or Guard
        // takes responsibility. Only credit backing after a confirmed free.
        let _ = self.trim(0);
    }
}

struct Guard {
    owner: Owner,
    bytes: u64,
}

impl Guard {
    fn new(owner: &Owner, bytes: u64) -> Self {
        *owner.borrow_mut().pins.entry(bytes).or_default() += 1;
        Self {
            owner: Rc::clone(owner),
            bytes,
        }
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        let mut mapping = self.owner.borrow_mut();
        if let Some(count) = mapping.pins.get_mut(&self.bytes) {
            *count -= 1;
            if *count == 0 {
                mapping.pins.remove(&self.bytes);
                let requested = mapping.requested;
                let _ = mapping.trim(requested);
            }
        }
    }
}

// Each contiguous run starts at byte zero of its original reservation. A
// prefix cut can shorten the last run but never shifts its logical start.
struct Run {
    first: u64,
    end: u64,
    guard: Guard,
}

impl Run {
    fn new(owner: &Owner, first: u64, end: u64, stride: u64) -> Result<Self> {
        let bytes = owner.borrow().target((end - first) * stride)?;
        Ok(Self {
            first,
            end,
            guard: Guard::new(owner, bytes),
        })
    }
}

struct State {
    layout: KvLayout,
    floor: u64,
    virtual_memory: bool,
    branched: bool,
    // Imported runs, followed on static branches by private one-page runs.
    // A launch retains the immutable run list without walking its pages.
    runs: Rc<Vec<Run>>,
    local: Option<Owner>,
    table: Option<CudaBuffer>,
    table_bytes: Rc<std::cell::Cell<u64>>,
    valid_pages: u64,
    rows: u32,
}

const RUN_LIMIT: ExecutorError = ExecutorError::ResourceLimit("CUDA KV runs exceed host capacity");

impl State {
    fn prefix(&self) -> u64 {
        self.runs.last().map_or(0, |run| run.end)
    }

    fn local_bytes(&self) -> u64 {
        self.local.as_ref().map_or(0, |m| m.borrow().physical)
    }

    fn physical_bytes(&self) -> u64 {
        self.runs
            .iter()
            .fold(self.local_bytes(), |n, run| n + run.guard.bytes)
    }

    fn target(&self, rows: u32) -> Result<u64> {
        let payload = self.layout.bytes_for_rows(rows)?;
        let bytes = payload.saturating_sub(self.prefix() * self.layout.page_bytes());
        self.local
            .as_ref()
            .map_or(Ok(0), |m| m.borrow().target(bytes))
    }

    fn export(&self, pages: u64) -> Result<Vec<Run>> {
        let mut runs = Vec::new();
        let n = self.runs.partition_point(|run| run.first < pages);
        runs.try_reserve_exact(n + usize::from(pages > self.prefix()))
            .map_err(|_| RUN_LIMIT)?;
        let stride = self.layout.page_bytes();
        for run in &self.runs[..n] {
            runs.push(Run::new(
                &run.guard.owner,
                run.first,
                run.end.min(pages),
                stride,
            )?);
        }
        if pages > self.prefix() {
            let owner = self
                .local
                .as_ref()
                .ok_or(ExecutorError::BackendFailure("missing CUDA KV suffix"))?;
            runs.push(Run::new(owner, self.prefix(), pages, stride)?);
        }
        Ok(runs)
    }

    fn page(&self, page: u64) -> Result<(&Owner, u64)> {
        let index = self.runs.partition_point(|run| run.end <= page);
        let (owner, first) = if let Some(run) = self.runs.get(index) {
            (&run.guard.owner, run.first)
        } else {
            (
                self.local
                    .as_ref()
                    .ok_or(ExecutorError::OutOfBounds("missing CUDA KV page"))?,
                self.prefix(),
            )
        };
        Ok((owner, (page - first) * self.layout.page_bytes()))
    }

    fn trim(&self, target: u64) -> Result<()> {
        if let Some(owner) = &self.local {
            owner.borrow_mut().trim(target)?;
        }
        Ok(())
    }

    fn resize(&mut self, gpu: &CudaBackend, rows: u32) -> Result<()> {
        let stride = self.layout.page_bytes();
        let needed = self.layout.bytes_for_rows(rows)? / stride;
        let prefix = self.prefix();
        if needed < prefix {
            // Never reuse the now inaccessible tail of a directory: a new
            // private suffix can start earlier, at a different VA.
            let runs = self.export(needed)?;
            self.trim(0)?;
            self.local = None;
            self.runs = Rc::new(runs);
            self.valid_pages = needed;
        }
        if needed == 0 {
            self.trim(0)?;
            self.table = None;
            self.valid_pages = 0;
            return Ok(());
        }
        if needed < prefix {
            return Ok(());
        }
        if self.virtual_memory && self.local.is_none() && needed > prefix {
            let bytes = self.layout.capacity_bytes() - prefix * stride;
            self.local = Some(Mapping::suffix(gpu, bytes)?);
            // The rebased VA is provisional until both the physical growth
            // and replacement table commit. Existing owners never enter here.
            return self.resize_backing(gpu, rows, needed).inspect_err(|_| {
                self.local = None;
            });
        }
        self.resize_backing(gpu, rows, needed)
    }

    fn resize_backing(&mut self, gpu: &CudaBackend, rows: u32, needed: u64) -> Result<()> {
        let prefix = self.prefix();
        let stride = self.layout.page_bytes();
        let target = self.target(rows)?;
        let pages = (prefix + target / stride)
            .max(needed)
            .min(u64::from(self.layout.pages()));
        let covered = self.valid_pages >= pages;
        if covered && target <= self.local_bytes() {
            if target < self.local_bytes() && self.valid_pages > pages {
                // Compaction is optional even at a saturated budget.
                match self.resize_mapping(gpu, target, pages) {
                    Err(ExecutorError::ResourceLimit(_)) => {}
                    result => return result,
                }
            }
            return self.trim(target);
        }
        self.resize_mapping(gpu, target, if covered { 0 } else { pages })
    }

    fn table_for(&self, gpu: &CudaBackend, runs: &[Run], pages: u64) -> Result<CudaBuffer> {
        let table = pages * 8;
        let mut data = Vec::new();
        data.try_reserve_exact(usize::try_from(table).map_err(|_| RUN_LIMIT)?)
            .map_err(|_| ExecutorError::ResourceLimit("CUDA KV table allocation failed"))?;
        let stride = self.layout.page_bytes();
        for run in runs {
            run.guard
                .owner
                .borrow()
                .memory
                .append_pages(&mut data, run.end - run.first, stride)?;
        }
        let prefix = runs.last().map_or(0, |run| run.end);
        if pages > prefix {
            self.local
                .as_ref()
                .ok_or(ExecutorError::BackendFailure("missing CUDA KV suffix"))?
                .borrow()
                .memory
                .append_pages(&mut data, pages - prefix, stride)?;
        }
        let mut buffer = gpu.allocate_after_reap(
            Shape::new(&[table])?,
            DType::U8,
            AllocationClass::Cache,
            Some(&data),
            false,
        )?;
        let allocation = Rc::get_mut(&mut buffer.allocation).ok_or(
            ExecutorError::BackendFailure("shared new CUDA KV page table"),
        )?;
        allocation.kv_table_bytes = Some(Rc::clone(&self.table_bytes));
        self.table_bytes.set(self.table_bytes.get() + table);
        Ok(buffer)
    }

    fn resize_mapping(&mut self, gpu: &CudaBackend, target: u64, pages: u64) -> Result<()> {
        let table = pages * 8;
        let device = &gpu.device;
        device.raw.require_allocation_context()?;
        let stride = self.layout.page_bytes();
        let physical = self.local_bytes();
        let extra = if self.branched && !self.virtual_memory {
            pages.saturating_sub(self.prefix())
        } else {
            0
        };
        let growth = target.saturating_sub(physical) + extra * stride;
        let live = device.accounting.borrow().report.total_owned_bytes()?;
        if extra > 0 {
            device.limits.validate_allocation(stride, live)?;
        } else if growth > 0 {
            device.limits.validate_allocation(target, live - physical)?;
        }
        if table > 0 {
            device.limits.validate_allocation(
                table,
                live.checked_add(growth)
                    .ok_or(ExecutorError::Overflow("CUDA KV growth overflows"))?,
            )?;
        }
        let _guard = ADMISSION
            .lock()
            .map_err(|_| ExecutorError::BackendFailure("CUDA admission lock poisoned"))?;
        admit(device.raw.memory_info()?.0, growth, table, self.floor)?;
        // Eviction can quarantine the context. Complete it before growing
        // backing or a replacement table that could no longer be rolled back.
        let available = device.limits.max_total_bytes - live - growth - table;
        device.pool.borrow_mut().evict_to_fit(available, false)?;
        if let Some(owner) = &self.local {
            owner.borrow_mut().grow(device, target)?;
        }
        if pages == 0 {
            return self.trim(target);
        }
        // Keep both versions charged until swap and eventual retirement.
        let mut replacement = None;
        if extra != 0 {
            let mut runs = self.export(self.prefix())?;
            runs.try_reserve_exact(usize::try_from(extra).map_err(|_| RUN_LIMIT)?)
                .map_err(|_| RUN_LIMIT)?;
            for first in self.prefix()..pages {
                let owner = Mapping::reserve(gpu, stride, false)?;
                owner.borrow_mut().grow(device, stride)?;
                runs.push(Run::new(&owner, first, first + 1, stride)?);
            }
            replacement = Some(Rc::new(runs));
        }
        let buffer = match self.table_for(gpu, replacement.as_ref().unwrap_or(&self.runs), pages) {
            Ok(buffer) => buffer,
            Err(error) => {
                if let Some(owner) = &self.local {
                    let requested = owner.borrow().requested;
                    owner.borrow_mut().trim(requested)?;
                }
                return Err(error);
            }
        };
        self.trim(target)?;
        if let Some(runs) = replacement {
            self.runs = runs;
        }
        self.table = Some(buffer);
        self.valid_pages = pages;
        Ok(())
    }
}

impl Drop for State {
    fn drop(&mut self) {
        let _ = self.trim(0);
    }
}

impl CudaBackend {
    /// Current driver-reported (free, total) device memory, in bytes.
    pub fn memory_info(&self) -> Result<(u64, u64)> {
        self.device.reap();
        self.device.raw.memory_info()
    }

    /// Reserve virtual capacity, without committing idle cache storage.
    pub fn reserve_kv(&self, layout: KvLayout, options: KvOptions) -> Result<KvSlot> {
        self.reserve_with_capability(layout, options, true)
    }

    #[cfg(all(test, target_os = "linux"))]
    pub(crate) fn reserve_static_kv(&self, layout: KvLayout, options: KvOptions) -> Result<KvSlot> {
        self.reserve_with_capability(layout, options, false)
    }

    fn reserve_with_capability(
        &self,
        layout: KvLayout,
        options: KvOptions,
        enable: bool,
    ) -> Result<KvSlot> {
        self.device.reject_trace()?;
        options.validate_packed()?;
        let owner = Mapping::reserve(self, layout.capacity_bytes(), enable)?;
        let virtual_memory = owner.borrow().memory.is_virtual();
        self.new_slot(
            layout,
            options.free_vram_reserve_bytes,
            virtual_memory,
            Vec::new(),
            Some(owner),
        )
    }

    pub(crate) fn reserve_kv_branch(
        &self,
        src: &KvSlot,
        base: u32,
        options: KvOptions,
    ) -> Result<KvSlot> {
        options.validate_packed()?;
        self.device.reap();
        self.device.raw.require_allocation_context()?;
        let source = self.kv_storage(src)?.state.borrow();
        let shared = src.validate_branch(base)?;
        let runs = source.export(u64::from(shared / KV_PAGE_ROWS))?;
        let local = if source.virtual_memory {
            let bytes = source.layout.capacity_bytes() - source.layout.bytes_for_rows(shared)?;
            Some(Mapping::suffix(self, bytes)?)
        } else {
            None
        };
        let slot = self.new_slot(
            source.layout,
            source.floor.max(options.free_vram_reserve_bytes),
            source.virtual_memory,
            runs,
            local,
        )?;
        self.resize_kv(&slot, shared)?;
        slot.share_prefix(src, shared, self.kv_storage(&slot)?)?;
        Ok(slot)
    }

    fn new_slot(
        &self,
        layout: KvLayout,
        floor: u64,
        virtual_memory: bool,
        runs: Vec<Run>,
        local: Option<Owner>,
    ) -> Result<KvSlot> {
        let state = State {
            layout,
            floor,
            virtual_memory,
            branched: !runs.is_empty(),
            runs: Rc::new(runs),
            local,
            table: None,
            table_bytes: Rc::default(),
            valid_pages: 0,
            rows: 0,
        };
        KvSlot::new(
            self.device.lease.with_identity(self.device.identity.get()),
            layout,
            Rc::new(Storage {
                state: RefCell::new(state),
            }),
        )
    }

    pub(crate) fn kv_storage<'a>(&self, slot: &'a KvSlot) -> Result<&'a Rc<Storage>> {
        // Recording may use only the tables pinned before entering the trace.
        self.device.reject_trace()?;
        let lease = self.device.lease.with_identity(self.device.identity.get());
        let storage = slot.storage::<Rc<Storage>>(&lease)?;
        let state = storage.state.borrow();
        // Static pages cannot be unmapped individually while referenced;
        // one context check covers the entire static branch. VMM owners may
        // independently quarantine a failed trim of an unshared suffix.
        let quarantined = |run: &Run| run.guard.owner.borrow().memory.quarantined();
        let invalid_runs = if state.virtual_memory {
            state.runs.iter().any(quarantined)
        } else {
            state.runs.first().is_some_and(quarantined)
        };
        if state
            .local
            .as_ref()
            .is_some_and(|m| m.borrow().memory.quarantined())
            || invalid_runs
            || state.layout != slot.layout()
            || state.rows != slot.backed_rows()
        {
            return Err(ExecutorError::BackendFailure("invalid CUDA KV storage"));
        }
        Ok(storage)
    }

    /// Change backed capacity, preserving the existing prefix on growth.
    pub fn resize_kv(&self, slot: &KvSlot, rows: u32) -> Result<()> {
        self.device.reap();
        let storage = self.kv_storage(slot)?;
        let mut state = storage.state.borrow_mut();
        state.resize(self, rows)?;
        state.rows = rows;
        slot.commit_resize(rows, storage);
        Ok(())
    }

    /// Distinguish active physical mappings, VA and descriptor bytes.
    pub fn kv_stats(&self, slot: &KvSlot) -> Result<KvStats> {
        self.device.reap();
        let state = self.kv_storage(slot)?.state.borrow();
        let payload_bytes = state.layout.bytes_for_rows(state.rows)?;
        let capacity_bytes = state.layout.capacity_bytes();
        let physical_bytes = state.physical_bytes();
        let (backing, virtual_bytes) = if state.virtual_memory {
            let capacity = state.local.as_ref().map_or(0, |m| m.borrow().capacity);
            (KvBacking::CudaVmm, rounded(capacity)?)
        } else {
            (KvBacking::CudaStatic, 0)
        };
        Ok(KvStats {
            backing,
            capacity_bytes,
            virtual_bytes,
            payload_bytes,
            physical_bytes,
            table_bytes: state.table_bytes.get(),
            padding_bytes: physical_bytes - payload_bytes,
            backed_rows: state.rows,
        })
    }
}

/// A VA owner can eventually reuse a host address, but not the allocation ID
/// of the immutable device table retained by a live executable.
#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) struct GraphKey {
    pub storage: usize,
    pub layout: KvLayout,
    pub table: u64,
    pub physical: u64,
}

/// The authority must be the exact reference stored inside the borrowed slot.
/// Neither the slot nor its storage is kept in the executable.
pub(super) struct GraphBinding<'a> {
    pub slot: &'a KvSlot,
    pub storage: &'a Rc<Storage>,
    pub key: GraphKey,
}

impl GraphBinding<'_> {
    /// Retain the entire observed mapping through this submission's retirement.
    pub fn pin(&self, gpu: &CudaBackend) -> Result<()> {
        let state = self.storage.state.borrow();
        if state.physical_bytes() != self.key.physical
            || state.table.as_ref().map(|t| t.descriptor.allocation) != Some(self.key.table)
        {
            return Err(ExecutorError::BackendFailure(
                "CUDA KV graph binding changed",
            ));
        }
        // Imported runs already carry their own high-water guards. Pin only
        // the actual local extent on the private reservation.
        gpu.pin_mapping(self.slot, &state, state.local_bytes())
    }

    /// Borrow the pinned allocation for node recording without uploading descriptors.
    pub fn table(&self) -> Result<CudaBuffer> {
        self.storage.state.borrow().table_handle()
    }
}

impl State {
    fn table_handle(&self) -> Result<CudaBuffer> {
        let table = self
            .table
            .as_ref()
            .ok_or(ExecutorError::BackendFailure("missing CUDA KV page table"))?;
        Ok(CudaBuffer {
            graph: None,
            descriptor: table.descriptor,
            lease: table.lease.clone(),
            allocation: Rc::clone(&table.allocation),
        })
    }
}

impl CudaBackend {
    /// Snapshot only after growth and reap. A valid static pool stays eager.
    pub(super) fn graph_binding<'a>(
        &self,
        slot: &'a KvSlot,
        first: u32,
        position: u32,
    ) -> Result<Option<GraphBinding<'a>>> {
        let storage = self.kv_storage(slot)?;
        let state = storage.state.borrow();
        let required = position
            .checked_add(1)
            .ok_or(ExecutorError::Overflow("CUDA graph KV position overflows"))?
            .min(state.layout.capacity());
        if state.rows < required
            || (!state.layout.circular() && position >= state.layout.capacity())
        {
            return Err(ExecutorError::OutOfBounds("CUDA KV graph row unbacked"));
        }
        slot.validate_history(first, position)?;
        if position < slot.protected_rows() {
            return Err(ExecutorError::InvalidArgument(
                "protected CUDA KV graph write",
            ));
        }
        // The first write beyond an imported-only prefix stays eager. Once
        // the private suffix has history, its immutable absolute-address
        // table is just as stable for replay as a root table.
        if !state.virtual_memory
            || (state.branched && u64::from(position) <= state.prefix() * u64::from(KV_PAGE_ROWS))
        {
            return Ok(None);
        }
        let table = state
            .table
            .as_ref()
            .ok_or(ExecutorError::BackendFailure("missing CUDA KV page table"))?;
        self.check(table, DType::U8)?;
        let pages = u64::from(required.div_ceil(KV_PAGE_ROWS));
        if state.local_bytes() < state.target(required)?
            || state.valid_pages < pages
            || table.allocation.bytes < pages * 8
        {
            return Err(ExecutorError::BackendFailure(
                "incomplete CUDA KV graph mapping",
            ));
        }
        Ok(Some(GraphBinding {
            slot,
            storage,
            key: GraphKey {
                storage: Rc::as_ptr(storage) as usize,
                layout: state.layout,
                table: table.descriptor.allocation,
                physical: state.physical_bytes(),
            },
        }))
    }
}

// A pending operation owns its original physical high water independently
// of the caller's current logical extent. Never hold a Device (cycle) here.
pub(crate) struct Pin {
    _table: Rc<crate::Allocation>,
    _runs: Rc<Vec<Run>>,
    _local: Option<Guard>,
    _shares: Option<KvSharePin>,
}

impl Device {
    /// Roll back preparation errors without releasing pins for earlier stream work.
    pub(super) fn prepare_kv<T>(&self, record: impl FnOnce() -> Result<T>) -> Result<T> {
        let checkpoint = self.batch_kv.borrow().len();
        record().inspect_err(|_| {
            self.batch_kv.borrow_mut().truncate(checkpoint);
        })
    }
}

impl CudaBackend {
    // Only wrap preparation and the first eager enqueue.
    pub(crate) fn with_kv_pins<T>(&self, record: impl FnOnce() -> Result<T>) -> Result<T> {
        self.device.prepare_kv(record)
    }

    fn pin_kv<'a>(&self, slot: &'a KvSlot, required: u32) -> Result<&'a Rc<Storage>> {
        let storage = self.kv_storage(slot)?;
        let state = storage.state.borrow();
        if required == 0 || required > state.rows {
            return Err(ExecutorError::OutOfBounds("CUDA KV unbacked range"));
        }
        let bytes = state.target(required)?;
        self.pin_mapping(slot, &state, bytes)?;
        Ok(storage)
    }

    fn pin_mapping(&self, slot: &KvSlot, state: &State, bytes: u64) -> Result<()> {
        let mut batch = self.device.batch_kv.borrow_mut();
        batch
            .try_reserve(1)
            .map_err(|_| ExecutorError::ResourceLimit("CUDA KV pending allocation failed"))?;
        let table = state
            .table
            .as_ref()
            .ok_or(ExecutorError::BackendFailure("missing CUDA KV page table"))?;
        batch.push(Pin {
            _table: Rc::clone(&table.allocation),
            _runs: Rc::clone(&state.runs),
            _local: state
                .local
                .as_ref()
                .filter(|_| bytes != 0)
                .map(|m| Guard::new(m, bytes)),
            _shares: slot.share_pin(),
        });
        Ok(())
    }

    pub(crate) fn kv_table(&self, slot: &KvSlot, required: u32) -> Result<CudaBuffer> {
        self.pin_kv(slot, required)?.state.borrow().table_handle()
    }

    pub(crate) fn kv_table_words(&self, table: &CudaBuffer) -> Result<[u32; 2]> {
        self.check(table, DType::U8)?;
        table.allocation.raw()?.table_words()
    }

    pub(crate) fn copy_kv_range(
        &self,
        src: &KvSlot,
        dst: &KvSlot,
        start: u32,
        rows: u32,
    ) -> Result<()> {
        self.kv_storage(src)?;
        let destination = self.kv_storage(dst)?;
        let first = src.copy_start(dst, start, rows)?;
        let mut remaining = rows - (first - start);
        if remaining == 0 {
            dst.commit_copy(start, rows, destination);
            return Ok(());
        }
        let (source, storage) = self.with_kv_pins(|| {
            Ok((
                self.pin_kv(src, src.backed_rows())?,
                self.pin_kv(dst, dst.backed_rows())?,
            ))
        })?;
        let source = source.state.borrow();
        let destination = storage.state.borrow();
        let layout = source.layout;
        let mut position = first % layout.capacity();
        while remaining > 0 {
            let count = remaining
                .min(layout.capacity() - position)
                .min(64 - position % 64);
            let page = u64::from(position / KV_PAGE_ROWS);
            let (src_owner, src_base) = source.page(page)?;
            let (dst_owner, dst_base) = destination.page(page)?;
            let from = src_owner.borrow();
            let to = dst_owner.borrow();
            if count == KV_PAGE_ROWS {
                to.memory
                    .copy_from(&from.memory, src_base, dst_base, layout.page_bytes())?;
            } else {
                let codes = u64::from(count) * u64::from(layout.head_dim());
                let scales = u64::from(count) * u64::from(layout.groups()) * 2;
                for layer in 0..layout.layers() {
                    for head in 0..layout.kv_heads() {
                        let offsets = layout.offsets(layer, position, head)?;
                        for (offset, bytes) in [
                            (offsets.k_codes, codes),
                            (offsets.v_codes, codes),
                            (offsets.k_scales, scales),
                            (offsets.v_scales, scales),
                        ] {
                            let relative = offset - page * layout.page_bytes();
                            to.memory.copy_from(
                                &from.memory,
                                src_base + relative,
                                dst_base + relative,
                                bytes,
                            )?;
                        }
                    }
                }
            }
            position = (position + count) % layout.capacity();
            remaining -= count;
        }
        dst.commit_copy(start, rows, storage);
        Ok(())
    }
}
