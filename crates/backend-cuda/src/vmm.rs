//! CUDA packed-cache backing. VA is reserved at slot creation; only physical
//! mappings and the immutable device page table enter the resource ledger.
use crate::{Accounting, Bucket, CudaBackend, CudaBuffer, Device, bridge};
use minifield_engine_api::{
    AllocationClass, DType, ExecutorError, KvBacking, KvLayout, KvOptions, KvSlot, KvStats, Result,
    Shape,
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

struct State {
    layout: KvLayout,
    floor: u64,
    memory: bridge::Memory,
    accounting: Rc<RefCell<Accounting>>,
    table: Option<CudaBuffer>,
    table_bytes: Rc<std::cell::Cell<u64>>,
    physical: u64,
    rows: u32,
    pins: std::collections::BTreeMap<u64, usize>,
}

impl State {
    fn target(&self, rows: u32) -> Result<u64> {
        let payload = self.layout.bytes_for_rows(rows)?;
        if self.memory.is_virtual() {
            rounded(payload)
        } else if rows == 0 {
            Ok(0)
        } else {
            Ok(self.layout.capacity_bytes())
        }
    }

    fn shrink(&mut self, target: u64) -> Result<()> {
        let target = target.max(self.pins.last_key_value().map_or(0, |(&bytes, _)| bytes));
        if target < self.physical {
            self.memory.resize(target)?;
            self.accounting
                .borrow_mut()
                .subtract(CACHE, self.physical - target);
            self.physical = target;
        }
        Ok(())
    }

    fn resize(&mut self, backend: &CudaBackend, target: u64) -> Result<()> {
        if target == 0 {
            self.shrink(0)?;
            self.table = None;
            return Ok(());
        }
        // Describe only complete pages in the requested mapping, not the
        // reserved address space or extra chunks pinned by prior launches.
        let pages = (target / self.layout.page_bytes()).min(u64::from(self.layout.pages()));
        let current = self.table.as_ref().map_or(0, |old| old.allocation.bytes);
        let covered = current >= pages * 8;
        if covered && target <= self.physical {
            if target < self.physical && current > pages * 8 {
                // Compaction is optional: a full budget or VRAM floor must
                // not prevent rollback. The immutable VA prefix remains valid.
                match self.resize_mapping(backend, target, pages) {
                    Err(ExecutorError::ResourceLimit(_)) => {}
                    result => return result,
                }
            }
            return self.shrink(target);
        }
        // A previously retained table covers regrowth, but the physical
        // chunks still need admission and mapping.
        self.resize_mapping(backend, target, if covered { 0 } else { pages })
    }

    fn resize_mapping(&mut self, backend: &CudaBackend, target: u64, pages: u64) -> Result<()> {
        let table = pages * 8;
        let device = &backend.device;
        let growth = target.saturating_sub(self.physical);
        let live = self.accounting.borrow().report.total_owned_bytes()?;
        if growth > 0 {
            device
                .limits
                .validate_allocation(target, live - self.physical)?;
        }
        if table > 0 {
            device.limits.validate_allocation(table, live + growth)?;
        }
        let _guard = ADMISSION
            .lock()
            .map_err(|_| ExecutorError::BackendFailure("CUDA admission lock poisoned"))?;
        admit(device.raw.memory_info()?.0, growth, table, self.floor)?;
        if growth > 0 {
            self.accounting.borrow_mut().reserve_buffers(
                CACHE,
                &[growth],
                &mut device.pool.borrow_mut(),
                device.limits,
            )?;
        }
        // Both immutable versions count against admission until the swap.
        // A queued indirect launch may retain the old one even longer.
        let result = self
            .memory
            .resize(target.max(self.physical))
            .and_then(|()| {
                if pages == 0 {
                    return Ok(None);
                }
                let pages = u32::try_from(pages)
                    .map_err(|_| ExecutorError::Overflow("CUDA KV page count overflows"))?;
                let data = self.memory.table(pages, self.layout.page_bytes())?;
                let mut buffer = backend.allocate_after_reap(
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
                Ok(Some(buffer))
            });
        let replacement = match result {
            Ok(buffer) => buffer,
            Err(error) => {
                // Keep the provisional charge if cleanup cannot be proved.
                self.memory.resize(self.physical)?;
                self.accounting.borrow_mut().subtract(CACHE, growth);
                return Err(error);
            }
        };
        self.physical += growth;
        self.shrink(target)?;
        if let Some(buffer) = replacement {
            self.table = Some(buffer);
        }
        Ok(())
    }
}

impl Drop for State {
    fn drop(&mut self) {
        let _ = self.shrink(0);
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
        let memory = self
            .device
            .raw
            .reserve_memory(layout.capacity_bytes(), enable)?;
        let state = State {
            layout,
            floor: options.free_vram_reserve_bytes,
            memory,
            accounting: Rc::clone(&self.device.accounting),
            table: None,
            table_bytes: Rc::default(),
            physical: 0,
            rows: 0,
            pins: std::collections::BTreeMap::new(),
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
        if state.memory.quarantined()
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
        let target = state.target(rows)?;
        state.resize(self, target)?;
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
        let (backing, virtual_bytes) = if state.memory.is_virtual() {
            (KvBacking::CudaVmm, rounded(capacity_bytes)?)
        } else {
            (KvBacking::CudaStatic, 0)
        };
        Ok(KvStats {
            backing,
            capacity_bytes,
            virtual_bytes,
            payload_bytes,
            physical_bytes: state.physical,
            table_bytes: state.table_bytes.get(),
            padding_bytes: state.physical - payload_bytes,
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
        let mut state = self.storage.state.borrow_mut();
        if state.physical != self.key.physical
            || state.table.as_ref().map(|t| t.descriptor.allocation) != Some(self.key.table)
        {
            return Err(ExecutorError::BackendFailure(
                "CUDA KV graph binding changed",
            ));
        }
        gpu.pin_mapping(self.storage, &mut state, self.key.physical)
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
        let required = (position + 1).min(state.layout.capacity());
        if state.rows < required {
            return Err(ExecutorError::OutOfBounds("CUDA KV graph row unbacked"));
        }
        slot.validate_history(first, position)?;
        let table = state
            .table
            .as_ref()
            .ok_or(ExecutorError::BackendFailure("missing CUDA KV page table"))?;
        self.check(table, DType::U8)?;
        if state.physical < state.layout.bytes_for_rows(required)?
            || table.allocation.bytes < u64::from(required.div_ceil(64)) * 8
        {
            return Err(ExecutorError::BackendFailure(
                "incomplete CUDA KV graph mapping",
            ));
        }
        Ok(state.memory.is_virtual().then_some(GraphBinding {
            slot,
            storage,
            key: GraphKey {
                storage: Rc::as_ptr(storage) as usize,
                layout: state.layout,
                table: table.descriptor.allocation,
                physical: state.physical,
            },
        }))
    }
}

// A pending operation owns its original physical high water independently
// of the caller's current logical extent. Never hold a Device (cycle) here.
pub(crate) struct Pin {
    storage: Rc<Storage>,
    _table: Rc<crate::Allocation>,
    bytes: u64,
}

impl Drop for Pin {
    fn drop(&mut self) {
        let mut state = self.storage.state.borrow_mut();
        if let Some(count) = state.pins.get_mut(&self.bytes) {
            *count -= 1;
            if *count == 0 {
                state.pins.remove(&self.bytes);
                if let Ok(target) = state.target(state.rows) {
                    let _ = state.shrink(target);
                }
            }
        }
    }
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
        let mut state = storage.state.borrow_mut();
        if required == 0 || required > state.rows {
            return Err(ExecutorError::OutOfBounds("CUDA KV unbacked range"));
        }
        let bytes = state.target(required)?;
        self.pin_mapping(storage, &mut state, bytes)?;
        Ok(storage)
    }

    fn pin_mapping(&self, storage: &Rc<Storage>, state: &mut State, bytes: u64) -> Result<()> {
        let mut batch = self.device.batch_kv.borrow_mut();
        batch
            .try_reserve(1)
            .map_err(|_| ExecutorError::ResourceLimit("CUDA KV pending allocation failed"))?;
        let table = state
            .table
            .as_ref()
            .ok_or(ExecutorError::BackendFailure("missing CUDA KV page table"))?;
        let allocation = Rc::clone(&table.allocation);
        *state.pins.entry(bytes).or_default() += 1;
        batch.push(Pin {
            storage: Rc::clone(storage),
            _table: allocation,
            bytes,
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
        self.kv_storage(dst)?;
        src.validate_copy(dst, start, rows)?;
        let (source, storage) = self.with_kv_pins(|| {
            Ok((
                self.pin_kv(src, src.backed_rows())?,
                self.pin_kv(dst, dst.backed_rows())?,
            ))
        })?;
        let source = source.state.borrow();
        let destination = storage.state.borrow();
        let layout = source.layout;
        let mut position = start % layout.capacity();
        let mut remaining = rows;
        while remaining > 0 {
            let count = remaining
                .min(layout.capacity() - position)
                .min(64 - position % 64);
            if count == 64 {
                let offset = u64::from(position / 64) * layout.page_bytes();
                destination
                    .memory
                    .copy_from(&source.memory, offset, layout.page_bytes())?;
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
                            destination
                                .memory
                                .copy_from(&source.memory, offset, bytes)?;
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
