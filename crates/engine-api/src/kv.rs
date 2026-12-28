//! Optional packed causal cache contract. Dimensions and positions are in rows,
//! storage sizes and addresses within a slot are in bytes.

use std::{
    any::Any,
    cell::{Cell, OnceCell, RefCell},
    collections::BTreeMap,
    fmt,
    ops::Range,
    rc::{Rc, Weak},
};

use crate::{
    BackendLease, ExecutorError, GqaSpec, PackedHeadSpec, Result, Shape, VerificationStatus,
};

pub const KV_PAGE_ROWS: u32 = 64;
pub const KV_GROUP_SIZE: u32 = 64;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum KvPrecision {
    #[default]
    F32,
    Int8G64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvOptions {
    pub precision: KvPrecision,
    pub free_vram_reserve_bytes: u64,
}

impl Default for KvOptions {
    fn default() -> Self {
        Self {
            precision: KvPrecision::F32,
            free_vram_reserve_bytes: 384 * 1024 * 1024,
        }
    }
}

impl KvOptions {
    pub fn validate_packed(self) -> Result<()> {
        if self.precision != KvPrecision::Int8G64 {
            return Err(ExecutorError::InvalidArgument("packed KV requires Int8G64"));
        }
        Ok(())
    }
}

/// Page-major, then layer-major. Each layer contains key codes, key scales,
/// value codes and value scales. Streams are head-major, then row, then
/// signed i8 lanes or little-endian binary16 scales.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvLayout {
    capacity: u32,
    layers: u32,
    heads: PackedHeadSpec,
    layer_bytes: u64,
    circular: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvOffsets {
    pub k_codes: u64,
    pub k_scales: u64,
    pub v_codes: u64,
    pub v_scales: u64,
}

impl KvLayout {
    pub fn new(capacity: u32, layers: u32, kv_heads: u32, head_dim: u32) -> Result<Self> {
        let heads = PackedHeadSpec::new(kv_heads, head_dim)?;
        if capacity == 0 || layers == 0 || !head_dim.is_multiple_of(KV_GROUP_SIZE) {
            return Err(ExecutorError::InvalidShape("invalid packed KV dimensions"));
        }
        let width = u32::try_from(heads.packed_width()?)
            .map_err(|_| ExecutorError::Overflow("KV width exceeds native index range"))?;
        let layer_bytes =
            2 * u64::from(KV_PAGE_ROWS) * (u64::from(width) + 2 * u64::from(width / KV_GROUP_SIZE));
        let bytes = layer_bytes
            .checked_mul(u64::from(layers))
            .and_then(|page| page.checked_mul(u64::from(capacity.div_ceil(KV_PAGE_ROWS))))
            .ok_or(ExecutorError::Overflow("KV capacity overflows u64"))?;
        usize::try_from(bytes)
            .map_err(|_| ExecutorError::Overflow("KV capacity exceeds address space"))?;
        Ok(Self {
            capacity,
            layers,
            heads,
            layer_bytes,
            circular: false,
        })
    }

    /// Allow absolute positions beyond capacity for sliding-window layers.
    #[must_use]
    pub const fn with_circular(mut self) -> Self {
        self.circular = true;
        self
    }

    #[must_use]
    pub const fn circular(self) -> bool {
        self.circular
    }

    #[must_use]
    pub const fn capacity(self) -> u32 {
        self.capacity
    }

    #[must_use]
    pub const fn layers(self) -> u32 {
        self.layers
    }

    #[must_use]
    pub const fn kv_heads(self) -> u32 {
        self.heads.heads()
    }

    #[must_use]
    pub const fn head_dim(self) -> u32 {
        self.heads.head_dim()
    }

    #[must_use]
    pub const fn groups(self) -> u32 {
        self.head_dim() / KV_GROUP_SIZE
    }

    #[must_use]
    pub const fn pages(self) -> u32 {
        self.capacity.div_ceil(KV_PAGE_ROWS)
    }

    #[must_use]
    pub const fn layer_bytes(self) -> u64 {
        self.layer_bytes
    }

    #[must_use]
    pub fn page_bytes(self) -> u64 {
        self.layer_bytes * u64::from(self.layers)
    }

    #[must_use]
    pub fn capacity_bytes(self) -> u64 {
        self.page_bytes() * u64::from(self.pages())
    }

    pub fn bytes_for_rows(self, rows: u32) -> Result<u64> {
        if rows > self.capacity {
            return Err(ExecutorError::OutOfBounds("KV rows exceed capacity"));
        }
        Ok(self.page_bytes() * u64::from(rows.div_ceil(KV_PAGE_ROWS)))
    }

    /// Byte starts within the allocation, not within the containing page.
    pub fn offsets(self, layer: u32, physical_row: u32, head: u32) -> Result<KvOffsets> {
        if layer >= self.layers || physical_row >= self.capacity || head >= self.kv_heads() {
            return Err(ExecutorError::OutOfBounds("KV coordinate exceeds layout"));
        }
        // Construction checked the complete allocation, including the final partial page.
        let base = u64::from(physical_row / KV_PAGE_ROWS) * self.page_bytes()
            + u64::from(layer) * self.layer_bytes;
        let index =
            u64::from(head) * u64::from(KV_PAGE_ROWS) + u64::from(physical_row % KV_PAGE_ROWS);
        let codes =
            u64::from(self.kv_heads()) * u64::from(KV_PAGE_ROWS) * u64::from(self.head_dim());
        let k_codes = base + index * u64::from(self.head_dim());
        let k_scales = base + codes + index * u64::from(self.groups()) * 2;
        Ok(KvOffsets {
            k_codes,
            k_scales,
            v_codes: k_codes + self.layer_bytes / 2,
            v_scales: k_scales + self.layer_bytes / 2,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KvBacking {
    Cpu,
    Metal,
    CudaStatic,
    CudaVmm,
}

/// `physical_bytes` excludes tables and includes padding beyond the live page payload.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvStats {
    pub backing: KvBacking,
    pub capacity_bytes: u64,
    pub virtual_bytes: u64,
    pub payload_bytes: u64,
    pub physical_bytes: u64,
    pub table_bytes: u64,
    pub padding_bytes: u64,
    pub backed_rows: u32,
}

/// Cloning shares one allocation and its validated, initialized layer ranges.
#[derive(Clone)]
pub struct KvSlot(Rc<Slot>);

// Only slots that actually export local pages need a registry. A run holds
// its origin's registry, never its slot, allocation or intermediate branches.
type Exports = Rc<RefCell<BTreeMap<u32, usize>>>;

struct Run {
    origin: Exports,
    end: u32,
}

impl Run {
    fn pin(origin: &Exports, end: u32) -> Self {
        *origin.borrow_mut().entry(end).or_default() += 1;
        Self {
            origin: Rc::clone(origin),
            end,
        }
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        let mut exports = self.origin.borrow_mut();
        if let Some(count) = exports.get_mut(&self.end) {
            *count -= 1;
            if *count == 0 {
                exports.remove(&self.end);
            }
        }
    }
}

/// Immutable snapshot of imported page protections. Backends retain this
/// alongside physical storage until all queued accesses have retired.
#[derive(Clone)]
pub struct KvSharePin(Rc<Vec<Run>>);

impl KvSharePin {
    fn end(&self) -> u32 {
        self.0.last().map_or(0, |run| run.end)
    }

    // Contiguous runs start at zero; each begins at its predecessor's end.
    fn prefix(&self, end: u32) -> impl Iterator<Item = Run> + '_ {
        self.0.iter().scan(0, move |start, run| {
            if *start >= end {
                return None;
            }
            *start = run.end;
            Some(Run::pin(&run.origin, run.end.min(end)))
        })
    }
}

// Copy elision depends on the immediate source, not the physical owners
// pinned by a submission. A trim invalidates only the removed suffix.
struct Provenance {
    index: Cell<usize>,
    surviving: Cell<u32>,
}

struct Import {
    source: Weak<Slot>,
    provenance: Rc<Provenance>,
    pin: KvSharePin,
}

impl Drop for Import {
    fn drop(&mut self) {
        if let Some(source) = self.source.upgrade() {
            let mut borrowers = source.borrowers.borrow_mut();
            let index = self.provenance.index.get();
            borrowers.swap_remove(index);
            if let Some(moved) = borrowers.get(index) {
                moved.index.set(index);
            }
        }
    }
}

struct Slot {
    lease: BackendLease,
    layout: KvLayout,
    backed: Cell<u32>,
    initialized: Vec<Cell<(u32, u32)>>,
    exports: OnceCell<Exports>,
    import: RefCell<Option<Import>>,
    borrowers: RefCell<Vec<Rc<Provenance>>>,
    storage: Box<dyn Any>,
}

impl fmt::Debug for KvSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KvSlot")
            .field("layout", &self.layout())
            .field("backed_rows", &self.backed_rows())
            .finish_non_exhaustive()
    }
}

impl KvSlot {
    /// Backends must supply a private concrete storage type, never a public raw buffer.
    pub fn new<T: 'static>(lease: BackendLease, layout: KvLayout, storage: T) -> Result<Self> {
        let mut initialized = Vec::new();
        initialized
            .try_reserve_exact(layout.layers as usize)
            .map_err(|_| ExecutorError::ResourceLimit("cannot allocate KV layer ranges"))?;
        initialized.resize_with(layout.layers as usize, Cell::default);
        Ok(Self(Rc::new(Slot {
            lease,
            layout,
            backed: Cell::new(0),
            initialized,
            exports: OnceCell::new(),
            import: RefCell::new(None),
            borrowers: RefCell::new(Vec::new()),
            storage: Box::new(storage),
        })))
    }

    pub fn storage<T: 'static>(&self, lease: &BackendLease) -> Result<&T> {
        if !self.0.lease.same_actual_instance(lease) {
            return Err(ExecutorError::WrongBackend);
        }
        if self.0.lease.identity() != lease.identity() {
            return Err(ExecutorError::StaleBuffer);
        }
        self.0
            .storage
            .downcast_ref()
            .ok_or(ExecutorError::WrongBackend)
    }

    // Public validation helpers do not grant mutation rights. Only a backend
    // holding this slot's exact private storage reference can commit changes.
    fn owns<T: 'static>(&self, storage: &T) -> bool {
        self.0
            .storage
            .downcast_ref::<T>()
            .is_some_and(|actual| std::ptr::eq(actual, storage))
    }

    #[must_use]
    pub fn layout(&self) -> KvLayout {
        self.0.layout
    }

    #[must_use]
    pub fn same_slot(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }

    #[must_use]
    pub fn backed_rows(&self) -> u32 {
        self.0.backed.get()
    }

    /// First writable absolute row, accounting for both imported pages and
    /// local pages borrowed by live branches or in-flight submissions.
    #[must_use]
    pub fn protected_rows(&self) -> u32 {
        let exported = self.0.exports.get().map_or(0, |exports| {
            exports.borrow().last_key_value().map_or(0, |(&end, _)| end)
        });
        self.0
            .import
            .borrow()
            .as_ref()
            .map_or(exported, |import| exported.max(import.pin.end()))
    }

    /// Retain current origin protections independently of later trims or drop.
    #[must_use]
    pub fn share_pin(&self) -> Option<KvSharePin> {
        self.0
            .import
            .borrow()
            .as_ref()
            .map(|import| import.pin.clone())
    }

    /// Validate a full-attention branch point on every layer and return the
    /// number of rows in complete pages eligible for physical sharing.
    pub fn validate_branch(&self, base: u32) -> Result<u32> {
        if self.layout().circular || base < KV_PAGE_ROWS || base >= self.layout().capacity {
            return Err(ExecutorError::InvalidArgument(
                "invalid packed KV branch point",
            ));
        }
        self.validate_history(0, base)?;
        Ok(base / KV_PAGE_ROWS * KV_PAGE_ROWS)
    }

    fn compatible(&self, dst: &Self) -> Result<()> {
        if self.same_slot(dst) || self.layout() != dst.layout() {
            return Err(ExecutorError::InvalidArgument(
                "KV copy needs distinct compatible slots",
            ));
        }
        if !self.0.lease.same_actual_instance(&dst.0.lease)
            || self.0.storage.as_ref().type_id() != dst.0.storage.as_ref().type_id()
        {
            return Err(ExecutorError::WrongBackend);
        }
        if self.0.lease.identity() != dst.0.lease.identity() {
            return Err(ExecutorError::StaleBuffer);
        }
        Ok(())
    }

    /// Register a physically shared, page-aligned prefix on a newly backed
    /// destination. Only its private storage may do this. No row becomes
    /// readable until the backend publishes the full logical copy.
    pub fn share_prefix<T: 'static>(&self, src: &Self, shared: u32, storage: &T) -> Result<()> {
        if !self.owns(storage) {
            return Err(ExecutorError::WrongBackend);
        }
        src.compatible(self)?;
        if shared != self.backed_rows()
            || !shared.is_multiple_of(KV_PAGE_ROWS)
            || self.protected_rows() != 0
            || self
                .0
                .initialized
                .iter()
                .any(|interval| interval.get() != (0, 0))
        {
            return Err(ExecutorError::InvalidArgument("invalid packed KV import"));
        }
        src.validate_branch(shared)?;
        let inherited = src.0.import.borrow();
        let mut runs = Vec::new();
        let preceding = inherited.as_ref().map_or(0, |import| {
            import.pin.0.partition_point(|run| run.end < shared)
        });
        runs.try_reserve_exact(preceding + 1)
            .map_err(|_| ExecutorError::ResourceLimit("cannot allocate KV share guards"))?;
        if let Some(import) = inherited.as_ref() {
            runs.extend(import.pin.prefix(shared));
        }
        if runs.last().is_none_or(|run| run.end < shared) {
            runs.push(Run::pin(
                src.0.exports.get_or_init(Exports::default),
                shared,
            ));
        }
        let mut borrowers = src.0.borrowers.borrow_mut();
        borrowers
            .try_reserve(1)
            .map_err(|_| ExecutorError::ResourceLimit("cannot allocate KV provenance"))?;
        let provenance = Rc::new(Provenance {
            index: Cell::new(borrowers.len()),
            surviving: Cell::new(shared),
        });
        borrowers.push(Rc::clone(&provenance));
        self.0.import.replace(Some(Import {
            source: Rc::downgrade(&src.0),
            provenance,
            pin: KvSharePin(Rc::new(runs)),
        }));
        Ok(())
    }

    /// Record successful physical resize. Growing never publishes new readable rows.
    pub fn commit_resize<T: 'static>(&self, rows: u32, storage: &T) {
        if !self.owns(storage) || rows > self.layout().capacity {
            return;
        }
        if rows < self.0.backed.replace(rows) {
            if rows < self.protected_rows() {
                for borrower in self.0.borrowers.borrow().iter() {
                    borrower.surviving.set(borrower.surviving.get().min(rows));
                }
                let mut import = self.0.import.borrow_mut();
                if rows == 0 {
                    *import = None;
                } else if let Some(import) = import.as_mut() {
                    // Round up only within the already page-aligned extent.
                    let pages = rows.div_ceil(KV_PAGE_ROWS);
                    if pages < import.pin.end() / KV_PAGE_ROWS {
                        let kept = import.pin.prefix(pages * KV_PAGE_ROWS).collect();
                        import.pin = KvSharePin(Rc::new(kept));
                    }
                }
            }
            for interval in &self.0.initialized {
                let (start, end) = interval.get();
                interval.set((start.min(rows), end.min(rows)));
            }
        }
    }

    fn check_range(&self, start: u32, rows: u32) -> Result<Range<u32>> {
        let end = start
            .checked_add(rows)
            .ok_or(ExecutorError::Overflow("KV range overflows"))?;
        let layout = self.layout();
        if rows == 0
            || rows > layout.capacity
            || (end > self.backed_rows()
                && (!layout.circular || self.backed_rows() != layout.capacity))
        {
            return Err(ExecutorError::OutOfBounds("KV range is empty or unbacked"));
        }
        Ok(start..end)
    }

    fn check_initialized(&self, layer: u32, range: &Range<u32>) -> Result<()> {
        let (first, end) = self
            .0
            .initialized
            .get(layer as usize)
            .ok_or(ExecutorError::OutOfBounds("invalid KV layer"))?
            .get();
        if range.start < first || range.end > end {
            return Err(ExecutorError::OutOfBounds("KV range is not initialized"));
        }
        Ok(())
    }

    /// Check the absolute visible interval `[first, end)` on every layer.
    /// An empty history (for example, a window of one) needs no readable rows.
    pub fn validate_history(&self, first: u32, end: u32) -> Result<()> {
        let rows = end
            .checked_sub(first)
            .ok_or(ExecutorError::OutOfBounds("reversed KV history"))?;
        if rows == 0 {
            return Ok(());
        }
        let range = self.check_range(first, rows)?;
        for layer in 0..self.layout().layers {
            self.check_initialized(layer, &range)?;
        }
        Ok(())
    }

    /// Revoke every alias's readable history after an uncertain write without
    /// changing backing. Only this slot's private storage can authorize it.
    pub fn invalidate_history<T: 'static>(&self, storage: &T) {
        if self.owns(storage) {
            for interval in &self.0.initialized {
                interval.set((0, 0));
            }
        }
    }

    /// Check a logical copy, including the destination's write protections.
    pub fn validate_copy(&self, dst: &Self, start: u32, rows: u32) -> Result<()> {
        self.copy_start(dst, start, rows).map(|_| ())
    }

    /// Validate every layer and return the first row requiring physical copy.
    /// Only the recorded source can skip an unchanged imported prefix; the
    /// backend must still publish the original range, even for an empty tail.
    pub fn copy_start(&self, dst: &Self, start: u32, rows: u32) -> Result<u32> {
        self.compatible(dst)?;
        let range = self.check_range(start, rows)?;
        dst.check_range(start, rows)?;
        for layer in 0..self.layout().layers {
            self.check_initialized(layer, &range)?;
        }
        let first = if start == 0
            && let Some(import) = dst.0.import.borrow().as_ref()
            && rows >= import.pin.end()
            && std::ptr::eq(import.source.as_ptr(), Rc::as_ptr(&self.0))
            && import.pin.end() <= import.provenance.surviving.get()
        {
            import.pin.end()
        } else {
            start
        };
        if first < dst.protected_rows() {
            return Err(ExecutorError::InvalidArgument(
                "KV copy overlaps shared pages",
            ));
        }
        Ok(first)
    }

    /// Publish a validated branch copy, replacing the destination's logical history.
    pub fn commit_copy<T: 'static>(&self, start: u32, rows: u32, storage: &T) {
        if self.owns(storage)
            && let Ok(range) = self.check_range(start, rows)
        {
            for interval in &self.0.initialized {
                interval.set((start, range.end));
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct KvWrite<'a> {
    pub slot: &'a KvSlot,
    pub layer: u32,
    pub start: u32,
    pub rows: u32,
    pub input_offset: u32,
}

fn check_slice(shape: Shape, heads: PackedHeadSpec, offset: u32, rows: u32) -> Result<()> {
    let available = heads.validate_packed(shape)?;
    let end = offset
        .checked_add(rows)
        .ok_or(ExecutorError::Overflow("KV tensor row overflow"))?;
    if u64::from(end) > available {
        return Err(ExecutorError::OutOfBounds("KV tensor slice exceeds rows"));
    }
    if u64::from(end) > u64::from(u32::MAX) / heads.packed_width()? {
        return Err(ExecutorError::Overflow(
            "KV tensor exceeds native index range",
        ));
    }
    Ok(())
}

impl KvWrite<'_> {
    /// Validate the whole batch before encoding any writes. Backend-specific
    /// buffer identities, slot leases and device launch limits must also be checked.
    ///
    /// Slots and layers may interleave freely. Within a slot and layer, writes
    /// must form one ascending, gapless absolute interval no longer than the
    /// capacity: sequential commits replace the suffix and retain one interval.
    pub fn validate_batch(writes: &[Self], keys: Shape, values: Shape) -> Result<()> {
        let Some(first) = writes.first() else {
            return Err(ExecutorError::InvalidShape("empty KV batch"));
        };
        let heads = first.slot.layout().heads;
        for (i, write) in writes.iter().enumerate() {
            let layout = write.slot.layout();
            if keys != values || layout.heads != heads {
                return Err(ExecutorError::InvalidShape(
                    "inconsistent KV batch geometry",
                ));
            }
            if write.layer >= layout.layers {
                return Err(ExecutorError::OutOfBounds("invalid KV layer"));
            }
            if write.start < write.slot.protected_rows() {
                return Err(ExecutorError::InvalidArgument(
                    "KV write overlaps shared pages",
                ));
            }
            let range = write.slot.check_range(write.start, write.rows)?;
            check_slice(keys, layout.heads, write.input_offset, write.rows)?;
            let mut prior = writes[..i]
                .iter()
                .filter(|other| write.layer == other.layer && write.slot.same_slot(other.slot));
            if let Some(first_write) = prior.next() {
                let previous = prior.next_back().unwrap_or(first_write);
                // Each earlier range was already checked for overflow.
                if previous.start + previous.rows != write.start {
                    return Err(ExecutorError::InvalidArgument(
                        "KV writes for one layer must be contiguous and ordered",
                    ));
                }
                if range.end - first_write.start > layout.capacity {
                    return Err(ExecutorError::InvalidArgument("overlapping KV writes"));
                }
            }
        }
        Ok(())
    }

    /// Record a successful append or replacement suffix. A gap starts a fresh
    /// interval, and ring reuse evicts the overwritten prefix.
    pub fn commit<T: 'static>(self, storage: &T) {
        if !self.slot.owns(storage) {
            return;
        }
        let Some(interval) = self.slot.0.initialized.get(self.layer as usize) else {
            return;
        };
        let Ok(range) = self.slot.check_range(self.start, self.rows) else {
            return;
        };
        let (first, end) = interval.get();
        let begin = if (first..=end).contains(&self.start) {
            first
        } else {
            self.start
        };
        interval.set((
            begin.max(range.end.saturating_sub(self.slot.layout().capacity)),
            range.end,
        ));
    }
}

#[derive(Clone, Copy, Debug)]
pub struct KvRead<'a> {
    pub slot: &'a KvSlot,
    pub layer: u32,
    pub first_visible: u32,
    pub query_start: u32,
    pub rows: u32,
    pub query_offset: u32,
    pub output_offset: u32,
}

impl KvRead<'_> {
    /// Ensure a decode read and its pending write name the same single row
    /// before either operation can mutate a cache or enqueue device work.
    pub fn validate_decode_row(self, write: KvWrite<'_>) -> Result<()> {
        if write.rows != 1
            || self.rows != 1
            || write.start != self.query_start
            || write.layer != self.layer
            || !write.slot.same_slot(self.slot)
        {
            return Err(ExecutorError::InvalidArgument(
                "mismatched packed decode row",
            ));
        }
        Ok(())
    }

    /// After checking native buffer ownership, access and aliasing, validate
    /// the pending read against the actual query and output shapes before
    /// recording any write. Later positions use the indirect append path.
    pub fn append_for_decode<B>(
        self,
        backend: &impl KvOps<B>,
        write: KvWrite<'_>,
        [key, value]: [&B; 2],
        [query, output]: [Shape; 2],
        spec: GqaSpec,
    ) -> Result<()> {
        self.validate_decode_row(write)?;
        self.validate_pending_append(query, output, spec)?;
        if write.start > 0 {
            backend.kv_append_int8_indirect(&[write], key, value)
        } else {
            backend.kv_append_int8(write, key, value)
        }
    }

    pub fn validate(self, query: Shape, output: Shape, spec: GqaSpec) -> Result<()> {
        self.validate_read(query, output, spec, false)
    }

    /// Validate a one-row read following an uncommitted append. The backend
    /// must enforce a preceding write to this slot, layer and absolute row.
    /// This checks prior history without publishing the pending row.
    pub fn validate_pending_append(self, query: Shape, output: Shape, spec: GqaSpec) -> Result<()> {
        if self.rows != 1 {
            return Err(ExecutorError::InvalidShape("expected one pending KV row"));
        }
        self.validate_read(query, output, spec, true)
    }

    fn validate_read(
        self,
        query: Shape,
        output: Shape,
        spec: GqaSpec,
        pending: bool,
    ) -> Result<()> {
        let layout = self.slot.layout();
        if layout.heads != spec.key_value_heads()
            || (layout.circular && spec.window_size().is_none())
        {
            return Err(ExecutorError::InvalidShape(
                "attention does not match KV layout",
            ));
        }
        let first = spec
            .window_size()
            .map_or(0, |window| self.query_start.saturating_sub(window - 1));
        if self.first_visible != first {
            return Err(ExecutorError::InvalidArgument(
                "incorrect visible KV prefix",
            ));
        }
        let range = self.slot.check_range(self.query_start, self.rows)?;
        if range.end - first > layout.capacity {
            return Err(ExecutorError::OutOfBounds(
                "visible KV rows exceed capacity",
            ));
        }
        let end = if pending { self.query_start } else { range.end };
        if first < end {
            self.slot.check_initialized(self.layer, &(first..end))?;
        } else if self.layer >= layout.layers {
            return Err(ExecutorError::OutOfBounds("invalid KV layer"));
        }
        check_slice(query, spec.query_heads(), self.query_offset, self.rows)?;
        check_slice(output, spec.query_heads(), self.output_offset, self.rows)
    }
}

/// Packed operations follow the same command ordering and retirement rules as
/// [`crate::InferenceOps`]. Implementations validate private storage and actual
/// buffer leases, reject aliased operands, and retain queued allocations.
pub trait KvOps<B> {
    fn reserve(&self, layout: KvLayout, options: KvOptions) -> Result<KvSlot>;
    /// Reserve a distinct full-attention slot referencing only complete pages
    /// before `base`. Validate the source lease, options and history, leave
    /// room for a suffix, and publish no history or commands. The caller
    /// resizes for the tail and records `copy_range(src, dst, 0, base)` later.
    fn reserve_branch(&self, src: &KvSlot, base: u32, options: KvOptions) -> Result<KvSlot>;
    fn resize(&self, slot: &KvSlot, rows: u32) -> Result<()>;
    fn copy_range(&self, src: &KvSlot, dst: &KvSlot, start: u32, rows: u32) -> Result<()>;
    fn kv_append_int8(&self, write: KvWrite<'_>, keys: &B, values: &B) -> Result<()>;
    fn kv_append_int8_indirect(&self, writes: &[KvWrite<'_>], keys: &B, values: &B) -> Result<()>;
    fn causal_gqa_int8(
        &self,
        out: &mut B,
        query: &B,
        read: KvRead<'_>,
        spec: GqaSpec,
    ) -> Result<()>;
    /// Append and attend one private decode row. Validate both descriptors
    /// and all read operands before appending. Eager arithmetic errors
    /// belong to row zero of the caller's slot-local status, not the group.
    fn decode_int8_row(
        &self,
        out: &mut B,
        qkv: [&B; 3],
        write: KvWrite<'_>,
        read: KvRead<'_>,
        spec: GqaSpec,
        status: &mut VerificationStatus,
    ) -> Result<()>;

    fn stats(&self, slot: &KvSlot) -> Result<KvStats>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BackendIdentity, BackendKind, GreedyStep};

    fn packed_lease() -> BackendLease {
        BackendLease::new(BackendIdentity {
            kind: BackendKind::Cpu,
            ordinal: 0,
            owner: 1,
            generation: 1,
        })
    }

    #[test]
    fn greedy_graph_packed_requires_ordered_backed_slots() -> Result<()> {
        let lease = packed_lease();
        let slot = |layout, backed| -> Result<KvSlot> {
            let slot = KvSlot::new(lease.clone(), layout, 7_u8)?;
            slot.commit_resize(backed, slot.storage::<u8>(&lease)?);
            Ok(slot)
        };
        let full = slot(KvLayout::new(8, 2, 3, 64)?, 6)?;
        let ring = slot(KvLayout::new(4, 1, 3, 64)?.with_circular(), 4)?;
        let owner = Rc::new(());
        let step = |has_full, window| {
            GreedyStep::new(
                &owner, [0; 32], [1; 32], 8, 5, 1, 8, window, has_full, 64, 2,
            )
        };
        let both = step(true, Some(4))?;
        assert!(both.packed_full().is_none() && both.packed_sliding().is_none());
        let packed = both.with_packed_kv(Some(&full), Some(&ring))?;
        assert!(packed.packed_full().is_some_and(|s| s.same_slot(&full)));
        assert!(packed.packed_sliding().is_some_and(|s| s.same_slot(&ring)));
        assert!(both.with_packed_kv(Some(&ring), Some(&full)).is_err());
        assert!(both.with_packed_kv(None, Some(&ring)).is_err());
        assert!(both.with_packed_kv(Some(&full), None).is_err());
        assert!(both.with_packed_kv(None, None).is_err());
        let only_full = step(true, None)?;
        only_full.with_packed_kv(Some(&full), None)?;
        assert!(only_full.with_packed_kv(Some(&full), Some(&ring)).is_err());
        let only_ring = step(false, Some(4))?;
        only_ring.with_packed_kv(None, Some(&ring))?;
        assert!(only_ring.with_packed_kv(Some(&full), Some(&ring)).is_err());
        assert!(
            step(false, Some(5))?
                .with_packed_kv(None, Some(&ring))
                .is_err()
        );
        let bounded = slot(full.layout().with_circular(), 6)?;
        step(false, Some(10))?.with_packed_kv(None, Some(&bounded))?;
        for bad in [
            slot(KvLayout::new(7, 2, 3, 64)?, 6)?,
            slot(KvLayout::new(8, 2, 3, 128)?, 6)?,
            slot(KvLayout::new(8, 2, 2, 64)?, 6)?,
            slot(full.layout().with_circular(), 6)?,
            slot(full.layout(), 5)?,
        ] {
            assert!(both.with_packed_kv(Some(&bad), Some(&ring)).is_err());
        }
        let limit = u64::from(u32::MAX);
        let overflow = GreedyStep::new(
            &owner,
            [0; 32],
            [1; 32],
            limit + 1,
            limit,
            1,
            8,
            Some(1),
            false,
            64,
            2,
        )?;
        assert!(overflow.with_packed_kv(None, Some(&ring)).is_err());
        Ok(())
    }

    #[test]
    fn greedy_graph_packed_history_requires_every_layer_and_exact_authority() -> Result<()> {
        let lease = packed_lease();
        let slot = KvSlot::new(lease.clone(), KvLayout::new(4, 2, 1, 64)?, 7_u8)?;
        let storage = slot.storage::<u8>(&lease)?;
        let alias = slot.clone();
        slot.commit_resize(4, storage);
        let write = KvWrite {
            slot: &slot,
            layer: 0,
            start: 0,
            rows: 4,
            input_offset: 0,
        };
        write.commit(storage);
        assert!(slot.validate_history(0, 4).is_err());
        KvWrite { layer: 1, ..write }.commit(storage);
        slot.invalidate_history(&7_u8);
        alias.validate_history(0, 4)?;
        slot.commit_resize(3, storage);
        slot.commit_resize(4, storage);
        alias.validate_history(0, 3)?;
        assert!(alias.validate_history(0, 4).is_err());
        slot.invalidate_history(storage);
        assert_eq!(alias.backed_rows(), 4);
        let shape = Shape::new(&[1, 64])?;
        let spec = GqaSpec::new(1, 1, 64)?;
        for layer in 0..2 {
            let read = KvRead {
                slot: &alias,
                layer,
                first_visible: 0,
                query_start: 0,
                rows: 1,
                query_offset: 0,
                output_offset: 0,
            };
            assert!(read.validate(shape, shape, spec).is_err());
        }
        Ok(())
    }

    #[test]
    fn greedy_graph_packed_pending_read_requires_only_prior_visible_rows() -> Result<()> {
        let lease = packed_lease();
        let slot = KvSlot::new(
            lease.clone(),
            KvLayout::new(4, 1, 1, 64)?.with_circular(),
            7_u8,
        )?;
        let storage = slot.storage::<u8>(&lease)?;
        slot.commit_resize(4, storage);
        slot.validate_history(8, 8)?;
        assert!(slot.validate_history(8, 7).is_err());
        let shape = Shape::new(&[2, 64])?;
        let spec = GqaSpec::new(1, 1, 64)?.with_window(4)?;
        let read = KvRead {
            slot: &slot,
            layer: 0,
            first_visible: 5,
            query_start: 8,
            rows: 1,
            query_offset: 0,
            output_offset: 0,
        };
        let empty = KvRead {
            first_visible: 8,
            ..read
        };
        let one = spec.with_window(1)?;
        empty.validate_pending_append(shape, shape, one)?;
        assert!(
            KvRead { layer: 1, ..empty }
                .validate_pending_append(shape, shape, one)
                .is_err()
        );
        assert!(
            KvRead { rows: 2, ..empty }
                .validate_pending_append(shape, shape, one)
                .is_err()
        );
        assert!(read.validate_pending_append(shape, shape, spec).is_err());
        slot.commit_copy(4, 4, storage);
        slot.validate_history(4, 8)?;
        let overwritten = KvRead {
            first_visible: 4,
            ..read
        };
        assert!(
            overwritten
                .validate_pending_append(shape, shape, spec.with_window(5)?)
                .is_err()
        );
        read.validate_pending_append(shape, shape, spec)?;
        assert!(read.validate(shape, shape, spec).is_err());
        KvWrite {
            slot: &slot,
            layer: 0,
            start: 8,
            rows: 1,
            input_offset: 0,
        }
        .commit(storage);
        read.validate(shape, shape, spec)?;
        slot.validate_history(5, 9)?;
        assert!(slot.validate_history(4, 8).is_err());
        Ok(())
    }

    #[test]
    fn kv_branch_trim_preserves_shorter_import_but_not_regrown_tail() -> Result<()> {
        let lease = packed_lease();
        let layout = KvLayout::new(192, 2, 1, 64)?;
        let src = KvSlot::new(lease.clone(), layout, 1_u8)?;
        let storage = src.storage::<u8>(&lease)?;
        src.commit_resize(130, storage);
        src.commit_copy(0, 130, storage);
        let reserve = |rows| -> Result<KvSlot> {
            let dst = KvSlot::new(lease.clone(), layout, 2_u8)?;
            let target = dst.storage::<u8>(&lease)?;
            dst.commit_resize(rows, target);
            dst.share_prefix(&src, rows, target)?;
            Ok(dst)
        };
        let short = reserve(64)?;
        let long = reserve(128)?;
        src.commit_resize(64, storage);
        assert_eq!(src.copy_start(&short, 0, 64)?, 64);
        short.commit_copy(0, 64, short.storage::<u8>(&lease)?);
        short.validate_history(0, 64)?;
        src.commit_resize(130, storage);
        // Even with readable replacement rows, only the surviving page
        // retains the physical provenance recorded by the original imports.
        src.commit_copy(0, 130, storage);
        assert_eq!(src.copy_start(&short, 0, 64)?, 64);
        assert!(src.copy_start(&long, 0, 128).is_err());
        drop(short);
        let target = long.storage::<u8>(&lease)?;
        long.commit_resize(64, target);
        assert_eq!(src.copy_start(&long, 0, 64)?, 64);
        src.commit_resize(0, storage);
        src.commit_resize(130, storage);
        src.commit_copy(0, 130, storage);
        assert!(src.copy_start(&long, 0, 64).is_err());
        Ok(())
    }

    #[test]
    fn kv_branch_validates_authority_history_and_copy_provenance() -> Result<()> {
        let lease = packed_lease();
        let layout = KvLayout::new(192, 2, 1, 64)?;
        let src = KvSlot::new(lease.clone(), layout, 1_u8)?;
        let dst = KvSlot::new(lease.clone(), layout, 2_u8)?;
        let a = src.storage::<u8>(&lease)?;
        let b = dst.storage::<u8>(&lease)?;
        src.commit_resize(130, a);
        dst.commit_resize(128, b);
        KvWrite {
            slot: &src,
            layer: 0,
            start: 0,
            rows: 130,
            input_offset: 0,
        }
        .commit(a);
        assert!(src.validate_branch(130).is_err());
        assert!(dst.share_prefix(&src, 128, b).is_err());
        src.commit_copy(0, 130, a);
        assert_eq!(src.validate_branch(130)?, 128);
        assert!(src.validate_branch(63).is_err());
        assert!(src.validate_branch(192).is_err());
        assert!(dst.share_prefix(&src, 128, a).is_err());
        assert!(dst.share_prefix(&src, 127, b).is_err());
        let foreign = packed_lease();
        let other = KvSlot::new(foreign.clone(), layout, 3_u8)?;
        other.commit_resize(128, other.storage::<u8>(&foreign)?);
        assert!(
            other
                .share_prefix(&src, 128, other.storage::<u8>(&foreign)?)
                .is_err()
        );
        assert!(src.validate_copy(&other, 0, 128).is_err());
        assert_eq!(src.protected_rows(), 0);
        dst.share_prefix(&src, 128, b)?;
        dst.commit_resize(130, b);
        assert!(dst.validate_history(0, 128).is_err());
        assert_eq!(src.copy_start(&dst, 0, 130)?, 128);
        assert!(src.copy_start(&dst, 0, 127).is_err());
        assert!(src.copy_start(&dst, 1, 128).is_err());
        let wrong = KvSlot::new(lease.clone(), layout, 4_u8)?;
        let c = wrong.storage::<u8>(&lease)?;
        wrong.commit_resize(130, c);
        wrong.commit_copy(0, 130, c);
        assert!(wrong.copy_start(&dst, 0, 130).is_err());
        dst.commit_copy(0, 130, b);
        dst.commit_resize(65, b);
        dst.commit_resize(130, b);
        dst.validate_history(0, 65)?;
        assert!(dst.validate_history(0, 66).is_err());
        assert_eq!(dst.protected_rows(), 128);
        assert!(wrong.validate_copy(&dst, 65, 1).is_err());
        src.commit_resize(31, a);
        src.commit_resize(130, a);
        src.commit_copy(0, 130, a);
        assert!(src.copy_start(&dst, 0, 130).is_err());
        dst.commit_resize(64, b);
        assert_eq!(src.protected_rows(), 64);
        dst.commit_resize(0, b);
        assert_eq!(src.protected_rows(), 0);
        Ok(())
    }

    #[test]
    fn kv_branch_nested_origin_guards_survive_slot_drop_and_retirement() -> Result<()> {
        let lease = packed_lease();
        let layout = KvLayout::new(256, 2, 1, 64)?;
        let root = KvSlot::new(lease.clone(), layout, 1_u8)?;
        let a = root.storage::<u8>(&lease)?;
        root.commit_resize(130, a);
        root.commit_copy(0, 130, a);
        let branch = |src: &KvSlot, base| -> Result<KvSlot> {
            let dst = KvSlot::new(lease.clone(), layout, 2_u8)?;
            let b = dst.storage::<u8>(&lease)?;
            let shared = src.validate_branch(base)?;
            dst.commit_resize(shared, b);
            dst.share_prefix(src, shared, b)?;
            dst.commit_resize(194, b);
            assert_eq!(src.copy_start(&dst, 0, base)?, shared);
            dst.commit_copy(0, base, b);
            Ok(dst)
        };
        let child = branch(&root, 130)?;
        let b = child.storage::<u8>(&lease)?;
        child.commit_copy(0, 194, b);
        let grandchild = branch(&child, 194)?;
        let check = |slot: &KvSlot, start| {
            let shape = Shape::new(&[1, 64])?;
            KvWrite::validate_batch(
                &[KvWrite {
                    slot,
                    layer: 0,
                    start,
                    rows: 1,
                    input_offset: 0,
                }],
                shape,
                shape,
            )
        };
        assert!(check(&root, 127).is_err());
        assert!(check(&child, 65).is_err());
        assert!(check(&child, 191).is_err());
        assert!(check(&grandchild, 191).is_err());
        check(&grandchild, 192)?;
        drop(child);
        assert!(check(&root, 127).is_err());
        let pending = grandchild.share_pin();
        grandchild.commit_resize(0, grandchild.storage::<u8>(&lease)?);
        drop(grandchild);
        assert!(check(&root, 127).is_err());
        drop(pending);
        check(&root, 127)?;
        Ok(())
    }

    #[test]
    fn kv_policy_and_bounds() -> Result<()> {
        let options = KvOptions::default();
        assert_eq!(options.precision, KvPrecision::F32);
        assert_eq!(options.free_vram_reserve_bytes, 402_653_184);
        assert!(options.validate_packed().is_err());
        for d in [0, 32, 96] {
            assert!(KvLayout::new(1, 1, 1, d).is_err());
        }
        assert!(KvLayout::new(0, 1, 1, 64).is_err());
        assert!(KvLayout::new(1, 0, 1, 64).is_err());
        assert!(KvLayout::new(1, 1, 0, 64).is_err());
        assert!(KvLayout::new(1, 1, u32::MAX, 128).is_err());
        assert!(KvLayout::new(u32::MAX, u32::MAX, 1, 64).is_err());
        let wide = Shape::new(&[u64::from(u32::MAX), 64])?;
        assert!(check_slice(wide, PackedHeadSpec::new(1, 64)?, u32::MAX / 64, 1).is_err());
        let layout = KvLayout::new(130, 2, 2, 64)?;
        assert_eq!(layout.layer_bytes(), 16_896);
        assert_eq!(layout.page_bytes(), 33_792);
        assert_eq!(layout.capacity_bytes(), 101_376);
        for (rows, bytes) in [
            (0, 0),
            (63, 33_792),
            (64, 33_792),
            (65, 67_584),
            (130, 101_376),
        ] {
            assert_eq!(layout.bytes_for_rows(rows)?, bytes);
        }
        assert!(layout.bytes_for_rows(131).is_err());
        assert!(layout.offsets(2, 0, 0).is_err());
        assert!(layout.offsets(0, 130, 0).is_err());
        assert!(layout.offsets(0, 0, 2).is_err());
        Ok(())
    }

    #[test]
    fn kv_batch_preserves_each_layers_contiguous_history() -> Result<()> {
        let lease = packed_lease();
        let slot = KvSlot::new(
            lease.clone(),
            KvLayout::new(4, 2, 1, 64)?.with_circular(),
            7_u8,
        )?;
        let storage = slot.storage::<u8>(&lease)?;
        slot.commit_resize(4, storage);
        let shape = Shape::new(&[4, 64])?;
        let row = |start| KvWrite {
            slot: &slot,
            layer: 0,
            start,
            rows: 1,
            input_offset: start % 4,
        };
        let other = KvWrite { layer: 1, ..row(1) };
        assert!(KvWrite::validate_batch(&[row(1), row(0)], shape, shape).is_err());
        assert!(KvWrite::validate_batch(&[row(0), other, row(2)], shape, shape).is_err());
        let batch = [row(3), other, row(4), row(5), row(6)];
        KvWrite::validate_batch(&batch, shape, shape)?;
        for write in batch {
            write.commit(storage);
        }
        KvRead {
            slot: &slot,
            layer: 0,
            first_visible: 3,
            query_start: 6,
            rows: 1,
            query_offset: 0,
            output_offset: 0,
        }
        .validate(shape, shape, GqaSpec::new(1, 1, 64)?.with_window(4)?)?;
        assert!(
            KvWrite::validate_batch(&[row(3), row(4), row(5), row(6), row(7)], shape, shape,)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn kv_page_major_offsets() -> Result<()> {
        for (dim, factor) in [(64, 1), (128, 2)] {
            let layout = KvLayout::new(130, 2, 2, dim)?;
            for (row, base, lane) in [
                (0, 16_896, 0),
                (63, 16_896, 63),
                (64, 50_688, 0),
                (129, 84_480, 1),
            ] {
                let offsets = layout.offsets(1, row, 1)?;
                assert_eq!(offsets.k_codes, factor * (base + 4096 + lane * 64));
                assert_eq!(offsets.k_scales, factor * (base + 8320 + lane * 2));
                assert_eq!(offsets.v_codes, factor * (base + 12_544 + lane * 64));
                assert_eq!(offsets.v_scales, factor * (base + 16_768 + lane * 2));
            }
        }
        Ok(())
    }

    #[test]
    fn kv_lease_ring_and_readability() -> Result<()> {
        let identity = BackendIdentity {
            kind: BackendKind::Cpu,
            ordinal: 0,
            owner: 1,
            generation: 1,
        };
        let lease = BackendLease::new(identity);
        let slot = KvSlot::new(
            lease.clone(),
            KvLayout::new(64, 2, 1, 64)?.with_circular(),
            7_u8,
        )?;
        assert_eq!(
            slot.storage::<u8>(&BackendLease::new(identity)),
            Err(ExecutorError::WrongBackend)
        );
        let stale = lease.with_identity(BackendIdentity {
            generation: 2,
            ..identity
        });
        assert_eq!(slot.storage::<u8>(&stale), Err(ExecutorError::StaleBuffer));
        assert!(slot.storage::<u16>(&lease).is_err());
        let storage = slot.storage::<u8>(&lease)?;
        let shape = Shape::new(&[64, 64])?;
        let write = KvWrite {
            slot: &slot,
            layer: 0,
            start: 0,
            rows: 64,
            input_offset: 0,
        };
        assert!(KvWrite::validate_batch(&[write], shape, shape).is_err());
        slot.commit_resize(64, storage);
        KvWrite::validate_batch(&[write], shape, shape)?;
        write.commit(storage);
        let wrap = KvWrite {
            start: 64,
            rows: 1,
            ..write
        };
        assert!(KvWrite::validate_batch(&[write, wrap], shape, shape).is_err());
        assert!(
            KvWrite::validate_batch(
                &[KvWrite {
                    input_offset: u32::MAX,
                    ..wrap
                }],
                shape,
                shape
            )
            .is_err()
        );
        KvWrite::validate_batch(&[wrap], shape, shape)?;
        wrap.commit(storage);
        let read = KvRead {
            slot: &slot,
            layer: 0,
            first_visible: 1,
            query_start: 64,
            rows: 1,
            query_offset: 0,
            output_offset: 0,
        };
        let spec = GqaSpec::new(1, 1, 64)?.with_window(64)?;
        read.validate(shape, shape, spec)?;
        assert!(
            KvRead { layer: 1, ..read }
                .validate(shape, shape, spec)
                .is_err()
        );
        assert!(
            KvRead {
                output_offset: 64,
                ..read
            }
            .validate(shape, shape, spec)
            .is_err()
        );
        assert!(
            KvRead {
                first_visible: 0,
                ..read
            }
            .validate(shape, shape, spec)
            .is_err()
        );
        slot.commit_resize(63, storage);
        assert!(read.validate(shape, shape, spec).is_err());
        KvRead {
            query_start: 62,
            ..read
        }
        .validate(shape, shape, spec.with_window(62)?)?;
        Ok(())
    }
}
