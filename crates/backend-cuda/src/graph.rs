//! One executable per active sampled-buffer anchor. Trace ordinary checked
//! operations first so no allocation, polling or staging occurs in capture.

use crate::{
    Allocation, Bucket, CudaBackend, CudaBuffer, DType, Device, Kernel, ReadbackStaging, bridge, p,
    vmm::{GraphBinding, GraphKey},
};
use minifield_engine_api::{
    AllocationClass, ExecutorError, GqaSpec, GreedyDecision, GreedyStep, KvRead, KvSlot, KvWrite,
    Result, Shape,
};
use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    rc::{Rc, Weak},
};

/// Cumulative successful driver operations and the most recent captured node counts.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CudaGraphStats {
    pub captures: u64,
    pub launches: u64,
    /// Successful launches that bypassed recording and instantiation.
    pub hits: u64,
    pub control_updates: u64,
    /// Includes evicted executables still retained by unconfirmed batches.
    pub live_executables: u64,
    /// Successful driver executable destructions.
    pub destroyed: u64,
    /// Ordinary kernel or cuBLAS executions, never graph nodes.
    pub direct_launches: u64,
    /// Mapped bytes `[full, sliding]` on the last successful graph launch;
    /// absent packed groups contribute zero.
    pub packed_physical_bytes: [u64; 2],
    pub inventory: BTreeMap<&'static str, u64>,
}

type Cache = RefCell<Option<Rc<Executable>>>;
pub(super) type Slot = Rc<Cache>;
type TableKey = (u64, u32, u32, u32);

// Device-local failure injection only in the native hardware test binary.
// Upload and launch faults are reported *after* the real asynchronous call.
#[cfg(all(test, target_os = "linux"))]
#[derive(Clone, Copy, Default, Eq, PartialEq)]
pub(super) enum Fault {
    #[default]
    None,
    HoldEvent,
    Query,
    Upload,
    Launch,
}

#[derive(Default)]
pub(super) struct State {
    #[cfg(all(test, target_os = "linux"))]
    pub(super) fault: Cell<Fault>,
    stats: Rc<RefCell<CudaGraphStats>>,
    active: RefCell<Weak<Cache>>,
    pub(super) trace: RefCell<Option<Trace>>,
    pub(super) building_table: Cell<bool>,
    pub(super) batch: RefCell<Vec<Rc<Executable>>>,
}

impl State {
    #[cfg(all(test, target_os = "linux"))]
    fn fail_after(&self, operation: Fault) -> Result<()> {
        if self.fault.get() == operation {
            self.fault.set(Fault::None);
            return Err(ExecutorError::BackendFailure("injected CUDA graph failure"));
        }
        Ok(())
    }

    pub(super) fn direct_launch(&self) {
        self.stats.borrow_mut().direct_launches += 1;
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Topology {
    compact: bool,
    split: bool,
}

fn topology(position: u32, window: Option<u32>, full: bool, flash: bool) -> Topology {
    Topology {
        compact: window.is_some_and(|w| position >= w - 1),
        split: flash && position >= 255 && (full || window.is_some_and(|w| w >= 256)),
    }
}

// Backend instance, ordinal and options are immutable on the owning device.
// Its lease and generation are validated before any slot is accessed.
#[derive(Clone, Eq, PartialEq)]
struct Key {
    owner: Rc<()>,
    config: [u8; 32],
    asset: [u8; 32],
    capacity: u32,
    topology: Topology,
    attention: (Option<u32>, bool, u32, u32),
    packed: [Option<GraphKey>; 2],
    sample: u64,
    generation: u64,
    vocab: u32,
}

impl Key {
    fn new(
        step: GreedyStep<'_>,
        sample: u64,
        generation: u64,
        packed: [Option<GraphKey>; 2],
    ) -> Result<Self> {
        // Packed kernels have fixed geometry. Neither compaction nor dense
        // split-K transitions change their nodes or indirect table bindings.
        let topology = if packed == [None; 2] {
            topology(
                p(step.position())?,
                step.window_size(),
                step.has_full_attention(),
                matches!(step.head_dim(), 32 | 64 | 96 | 128) && step.group_size() <= 8,
            )
        } else {
            Topology {
                compact: false,
                split: false,
            }
        };
        Ok(Self {
            owner: Rc::clone(step.owner()),
            config: step.config_sha256(),
            asset: step.asset_sha256(),
            capacity: p(step.capacity())?,
            topology,
            attention: (
                step.window_size(),
                step.has_full_attention(),
                step.head_dim(),
                step.group_size(),
            ),
            packed,
            sample,
            generation,
            vocab: step.vocab_size(),
        })
    }

    fn matches(&self, next: &Self, expected: u32, position: u32) -> bool {
        expected == position && Rc::ptr_eq(&self.owner, &next.owner) && self == next
    }
}

fn control_bytes(position: u64, kv_len: u64, capacity: u64, token: u32) -> Result<[u8; 12]> {
    if position >= capacity {
        return Err(ExecutorError::OutOfBounds(
            "CUDA greedy position exceeds capacity",
        ));
    }
    p(capacity)?;
    let mut bytes = [0; 12];
    bytes[..4].copy_from_slice(&p(position)?.to_le_bytes());
    bytes[4..8].copy_from_slice(&p(kv_len)?.to_le_bytes());
    bytes[8..].copy_from_slice(&token.to_le_bytes());
    Ok(bytes)
}

struct Node {
    kernel: Kernel,
    allocations: Vec<Rc<Allocation>>,
    params: bridge::Params,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
}

type Bindings<'a> = [Option<GraphBinding<'a>>; 2];

struct Group {
    slot: KvSlot,
    table: Rc<CudaBuffer>,
    window: Option<u32>,
}

impl Group {
    fn new(binding: &GraphBinding<'_>, window: Option<u32>) -> Result<Self> {
        Ok(Self {
            slot: binding.slot.clone(),
            table: Rc::new(binding.table()?),
            window,
        })
    }
}

/// Each group has its own layer ordinal; only the just-appended layer may read.
#[derive(Clone, Copy, Default)]
struct Pairs {
    next: [u32; 2],
    pending: Option<usize>,
}

impl Pairs {
    fn advance(mut self, group: usize, layer: u32, count: u32, read: bool) -> Result<Self> {
        if layer >= count || self.next[group] != layer || self.pending != read.then_some(group) {
            return Err(ExecutorError::InvalidArgument(
                "unordered CUDA graph KV pair",
            ));
        }
        if read {
            self.next[group] += 1;
            self.pending = None;
        } else {
            self.pending = Some(group);
        }
        Ok(self)
    }

    fn complete(self, counts: [u32; 2]) -> bool {
        self.pending.is_none() && self.next == counts
    }
}

pub(super) struct Trace {
    control: Rc<CudaBuffer>,
    capacity: u32,
    position: u32,
    sample: u64,
    tables: BTreeMap<TableKey, Rc<CudaBuffer>>,
    groups: [Option<Group>; 2],
    group_size: u32,
    pairs: Pairs,
    nodes: Vec<Node>,
}

impl Trace {
    pub(super) fn record(
        &mut self,
        kernel: Kernel,
        buffers: &[&CudaBuffer],
        params: bridge::Params,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
    ) -> Result<()> {
        self.nodes
            .try_reserve(1)
            .map_err(|_| ExecutorError::ResourceLimit("CUDA graph trace allocation failed"))?;
        self.nodes.push(Node {
            kernel,
            allocations: buffers.iter().map(|b| Rc::clone(&b.allocation)).collect(),
            params,
            grid,
            block,
            shared,
        });
        Ok(())
    }
}

struct Recording<'a>(&'a Device);

impl Drop for Recording<'_> {
    fn drop(&mut self) {
        self.0.graphs.trace.take();
        self.0.graphs.building_table.set(false);
        self.0.int8_scratch.take();
    }
}

pub(super) struct Executable {
    raw: bridge::GraphExec,
    key: Key,
    successor: Cell<u32>,
    control: Rc<Allocation>,
    staging: RefCell<ReadbackStaging>,
    _bindings: Vec<Rc<Allocation>>,
    inventory: BTreeMap<&'static str, u64>,
    stats: Rc<RefCell<CudaGraphStats>>,
}

impl Drop for Executable {
    fn drop(&mut self) {
        let mut stats = self.stats.borrow_mut();
        stats.live_executables -= 1;
        if self.raw.destroy() {
            stats.destroyed += 1;
        }
    }
}

const OUTSIDE: ExecutorError = ExecutorError::InvalidArgument("no active CUDA greedy trace");

// Taking the cache slot leaves exactly one owner unless an earlier batch
// still uses this pin. Retain before even the first asynchronous operation.
fn retain_idle(batch: &RefCell<Vec<Rc<Executable>>>, exec: &Rc<Executable>) -> Result<()> {
    if Rc::strong_count(exec) != 1 {
        return Err(ExecutorError::InvalidArgument(
            "CUDA graph control still in flight",
        ));
    }
    let mut batch = batch.borrow_mut();
    batch
        .try_reserve(1)
        .map_err(|_| ExecutorError::ResourceLimit("CUDA graph batch allocation failed"))?;
    batch.push(Rc::clone(exec));
    Ok(())
}

impl Drop for Device {
    fn drop(&mut self) {
        // An external sample may outlive the backend. Outstanding batches
        // remain in the device until after the bridge drains its stream.
        self.invalidate_graph();
    }
}

impl Device {
    pub(crate) fn reject_trace(&self) -> Result<()> {
        if self.graphs.trace.borrow().is_some() {
            return Err(ExecutorError::Unsupported(
                "operation unavailable in CUDA greedy trace",
            ));
        }
        Ok(())
    }

    pub(crate) fn invalidate_graph(&self) {
        if let Some(slot) = self.graphs.active.take().upgrade() {
            slot.take();
        }
    }

    fn control_staging(&self) -> Result<ReadbackStaging> {
        let reserved = self.accounting.borrow_mut().reserve_buffers(
            Bucket::Pending,
            &[12],
            &mut self.pool.borrow_mut(),
            self.limits,
        )?;
        match self.raw.alloc_pinned(12) {
            Ok(pinned) => Ok(ReadbackStaging {
                pinned,
                reserved,
                bytes: 12,
                accounting: Rc::clone(&self.accounting),
            }),
            Err(err) => {
                self.accounting
                    .borrow_mut()
                    .subtract(Bucket::Pending, reserved);
                Err(err)
            }
        }
    }

    fn instantiate(&self, trace: &Trace, key: Key) -> Result<Rc<Executable>> {
        let control = &trace.control.allocation;
        let layers = trace
            .groups
            .each_ref()
            .map(|g| g.as_ref().map_or(0, |group| group.slot.layout().layers()));
        if !trace.pairs.complete(layers)
            || !trace.nodes.iter().any(|node| {
                matches!(
                    node.kernel,
                    Kernel::GreedyGather | Kernel::GreedyPackedGather
                ) && node.allocations.iter().any(|a| Rc::ptr_eq(a, control))
            })
            || !trace.nodes.last().is_some_and(|n| {
                matches!(
                    n.kernel,
                    Kernel::ArgmaxRows | Kernel::ArgmaxRowsWarp | Kernel::ArgmaxFinalWarp
                )
            })
        {
            return Err(ExecutorError::InvalidArgument(
                "incomplete CUDA greedy trace",
            ));
        }
        let staging = self.control_staging()?;
        let mut bindings = BTreeMap::new();
        let mut inventory = BTreeMap::new();
        let mut prepared = Vec::with_capacity(trace.nodes.len());
        for node in &trace.nodes {
            let mut buffers = Vec::with_capacity(node.allocations.len());
            for a in &node.allocations {
                buffers.push(a.raw()?);
                if !Rc::ptr_eq(a, control) {
                    bindings
                        .entry(Rc::as_ptr(a))
                        .or_insert_with(|| Rc::clone(a));
                }
            }
            *inventory.entry(node.kernel.name()).or_insert(0) += 1;
            prepared.push((node, buffers));
        }
        let raw = self.raw.capture(|| {
            for (node, buffers) in &prepared {
                self.raw.launch(
                    node.kernel,
                    buffers,
                    node.params,
                    node.grid,
                    node.block,
                    node.shared,
                )?;
            }
            Ok(())
        })?;
        let mut stats = self.graphs.stats.borrow_mut();
        stats.captures += 1;
        stats.live_executables += 1;
        stats.inventory.clone_from(&inventory);
        Ok(Rc::new(Executable {
            raw,
            key,
            successor: Cell::new(0),
            control: Rc::clone(control),
            staging: RefCell::new(staging),
            _bindings: bindings.into_values().collect(),
            inventory,
            stats: Rc::clone(&self.graphs.stats),
        }))
    }

    fn enqueue_graph(
        &self,
        exec: &Executable,
        bytes: &[u8],
        hit: bool,
        bindings: &Bindings<'_>,
    ) -> Result<()> {
        self.raw.upload_control(
            exec.control.raw()?,
            &mut exec.staging.borrow_mut().pinned,
            bytes,
        )?;
        #[cfg(all(test, target_os = "linux"))]
        self.graphs.fail_after(Fault::Upload)?;
        let mut stats = self.graphs.stats.borrow_mut();
        stats.control_updates += 1;
        // A failed upload has not touched KV. Once launch is attempted, even
        // an error may mean an older ring row was overwritten on some layers.
        let launched = exec.raw.launch();
        #[cfg(all(test, target_os = "linux"))]
        let launched = launched.and_then(|()| self.graphs.fail_after(Fault::Launch));
        launched.inspect_err(|_| {
            for binding in bindings.iter().flatten() {
                binding.slot.invalidate_history(binding.storage);
            }
        })?;
        stats.launches += 1;
        stats.packed_physical_bytes = exec.key.packed.map(|k| k.map_or(0, |v| v.physical));
        stats.hits += u64::from(hit);
        let mut counts = self.counts.borrow_mut();
        for (&name, &count) in &exec.inventory {
            *counts.entry(name).or_default() += count;
        }
        Ok(())
    }
}

impl CudaBackend {
    #[must_use]
    pub fn graph_stats(&self) -> CudaGraphStats {
        self.device.graphs.stats.borrow().clone()
    }

    pub(crate) fn graph_control(&self) -> Option<Rc<CudaBuffer>> {
        self.device
            .graphs
            .trace
            .borrow()
            .as_ref()
            .map(|t| Rc::clone(&t.control))
    }

    pub(crate) fn graph_capacity(&self) -> Result<u32> {
        Ok(self
            .device
            .graphs
            .trace
            .borrow()
            .as_ref()
            .ok_or(OUTSIDE)?
            .capacity)
    }

    pub(crate) fn graph_step_position(&self) -> Result<u32> {
        Ok(self
            .device
            .graphs
            .trace
            .borrow()
            .as_ref()
            .ok_or(OUTSIDE)?
            .position)
    }

    pub(crate) fn graph_sample(&self, selector: &CudaBuffer) -> Result<()> {
        self.check(selector, DType::F32)?;
        if self
            .device
            .graphs
            .trace
            .borrow()
            .as_ref()
            .ok_or(OUTSIDE)?
            .sample
            != selector.descriptor.allocation
        {
            return Err(ExecutorError::InvalidArgument(
                "CUDA greedy selector differs from anchor",
            ));
        }
        Ok(())
    }

    pub(crate) fn graph_table(
        &self,
        key: TableKey,
        build: impl FnOnce() -> Result<CudaBuffer>,
    ) -> Result<Rc<CudaBuffer>> {
        let state = &self.device.graphs;
        if let Some(table) = state
            .trace
            .borrow()
            .as_ref()
            .ok_or(OUTSIDE)?
            .tables
            .get(&key)
        {
            return Ok(Rc::clone(table));
        }
        state.building_table.set(true);
        let result = build();
        state.building_table.set(false);
        let table = Rc::new(result?);
        state
            .trace
            .borrow_mut()
            .as_mut()
            .ok_or(OUTSIDE)?
            .tables
            .insert(key, Rc::clone(&table));
        Ok(table)
    }

    /// Prevent dense attention from bypassing the declared packed pairs.
    pub(crate) fn graph_require_dense(&self) -> Result<()> {
        let trace = self.device.graphs.trace.borrow();
        if trace
            .as_ref()
            .ok_or(OUTSIDE)?
            .groups
            .iter()
            .any(Option::is_some)
        {
            return Err(ExecutorError::InvalidArgument(
                "dense attention in packed CUDA graph",
            ));
        }
        Ok(())
    }

    /// Record a single pending append without publishing initialized rows.
    pub(crate) fn graph_kv_append(
        &self,
        write: KvWrite<'_>,
        launch: impl FnOnce(&CudaBuffer, &CudaBuffer) -> Result<()>,
    ) -> Result<()> {
        if write.rows != 1 || write.input_offset != 0 {
            return Err(ExecutorError::InvalidArgument(
                "invalid CUDA graph KV write",
            ));
        }
        self.graph_kv_node(write.slot, write.layer, write.start, None, launch)
    }

    /// Record the attention node consuming the immediately preceding append.
    pub(crate) fn graph_kv_attention(
        &self,
        read: KvRead<'_>,
        spec: GqaSpec,
        launch: impl FnOnce(&CudaBuffer, &CudaBuffer) -> Result<()>,
    ) -> Result<()> {
        if read.rows != 1 || read.query_offset != 0 || read.output_offset != 0 {
            return Err(ExecutorError::InvalidArgument("invalid CUDA graph KV read"));
        }
        self.graph_kv_node(read.slot, read.layer, read.query_start, Some(spec), launch)
    }

    fn graph_kv_node(
        &self,
        slot: &KvSlot,
        layer: u32,
        position: u32,
        attention: Option<GqaSpec>,
        launch: impl FnOnce(&CudaBuffer, &CudaBuffer) -> Result<()>,
    ) -> Result<()> {
        let state = &self.device.graphs.trace;
        // Device::launch needs a mutable trace borrow. Only update progress
        // after it has successfully recorded the validated node.
        let (table, control, pairs) = {
            let trace = state.borrow();
            let trace = trace.as_ref().ok_or(OUTSIDE)?;
            let layout = slot.layout();
            let index = usize::from(layout.circular());
            let group = trace.groups[index]
                .as_ref()
                .ok_or(ExecutorError::InvalidArgument(
                    "undeclared CUDA graph KV group",
                ))?;
            if !group.slot.same_slot(slot)
                || trace.position != position
                || attention.is_some_and(|spec| {
                    spec.window_size() != group.window
                        || spec.query_heads().heads() / layout.kv_heads() != trace.group_size
                })
            {
                return Err(ExecutorError::InvalidArgument(
                    "CUDA graph KV binding differs",
                ));
            }
            let pairs = trace
                .pairs
                .advance(index, layer, layout.layers(), attention.is_some())?;
            (Rc::clone(&group.table), Rc::clone(&trace.control), pairs)
        };
        launch(&table, &control)?;
        state.borrow_mut().as_mut().ok_or(OUTSIDE)?.pairs = pairs;
        Ok(())
    }

    fn record_graph(
        &mut self,
        key: Key,
        position: u32,
        bindings: &Bindings<'_>,
        sampled: &mut CudaBuffer,
        record: impl FnOnce(&mut Self, &mut CudaBuffer) -> Result<()>,
    ) -> Result<Rc<Executable>> {
        let control =
            self.allocate_uninit(Shape::new(&[12])?, DType::U8, AllocationClass::Scratch)?;
        let device = Rc::clone(&self.device);
        let groups = [
            bindings[0]
                .as_ref()
                .map(|b| Group::new(b, None))
                .transpose()?,
            bindings[1]
                .as_ref()
                .map(|b| Group::new(b, key.attention.0))
                .transpose()?,
        ];
        device.int8_scratch.take();
        device.graphs.trace.replace(Some(Trace {
            control: Rc::new(control),
            capacity: key.capacity,
            position,
            sample: key.sample,
            tables: BTreeMap::new(),
            groups,
            group_size: key.attention.3,
            pairs: Pairs::default(),
            nodes: Vec::new(),
        }));
        let guard = Recording(&device);
        record(self, sampled)?;
        self.graph_sample(sampled)?;
        let trace = device.graphs.trace.take().ok_or(OUTSIDE)?;
        drop(guard);
        device.instantiate(&trace, key)
    }

    pub(crate) fn graph_step(
        &mut self,
        step: GreedyStep<'_>,
        sampled: &mut CudaBuffer,
        record: impl FnOnce(&mut Self, &mut CudaBuffer) -> Result<()>,
    ) -> Result<GreedyDecision> {
        if !self.options.decode_graph {
            return Ok(GreedyDecision::Declined);
        }
        let device = Rc::clone(&self.device);
        device.reject_trace()?;
        self.output(sampled, Shape::new(&[1])?)?;
        let bytes = control_bytes(
            step.position(),
            step.kv_len(),
            step.capacity(),
            step.token(),
        )?;
        let position = p(step.position())?;
        device.reap();
        let slots = [step.packed_full(), step.packed_sliding()];
        let mut bindings = [None, None];
        for (i, slot) in slots.into_iter().enumerate() {
            if let Some(slot) = slot {
                let first = if i == 0 {
                    0
                } else {
                    position.saturating_sub(step.window_size().ok_or(OUTSIDE)? - 1)
                };
                bindings[i] = self.graph_binding(slot, first, position)?;
            }
        }
        // Validate both loans before declining a mixed static/VMM submission.
        if bindings.each_ref().map(Option::is_some) != slots.map(|s| s.is_some()) {
            return Ok(GreedyDecision::Declined);
        }
        let key = Key::new(
            step,
            sampled.descriptor.allocation,
            sampled.descriptor.backend.generation,
            bindings.each_ref().map(|b| b.as_ref().map(|v| v.key)),
        )?;
        // The owned prefix has not recorded or queued any work yet. A
        // retirement fence here would itself fail the same pending limit.
        if let Err(error) = device.accounting.borrow().admit_submission(device.limits) {
            return Ok(GreedyDecision::Rejected(error));
        }
        let (exec, decision) = device.prepare_kv(|| {
            for binding in bindings.iter().flatten() {
                binding.pin(self)?;
            }
            let cached = sampled.graph.as_ref().and_then(|slot| slot.take());
            device.invalidate_graph();
            let (exec, decision) = if let Some(exec) =
                cached.filter(|e| e.key.matches(&key, e.successor.get(), position))
            {
                (exec, GreedyDecision::Replayed)
            } else {
                let exec = self.record_graph(key, position, &bindings, sampled, record)?;
                (exec, GreedyDecision::Recorded)
            };
            retain_idle(&device.graphs.batch, &exec)?;
            Ok((exec, decision))
        })?;
        // Never roll back submission pins after starting asynchronous upload.
        device.enqueue_graph(
            &exec,
            &bytes,
            matches!(decision, GreedyDecision::Replayed),
            &bindings,
        )?;
        for binding in bindings.iter().flatten() {
            for layer in 0..binding.key.layout.layers() {
                KvWrite {
                    slot: binding.slot,
                    layer,
                    start: position,
                    rows: 1,
                    input_offset: 0,
                }
                .commit(binding.storage);
            }
        }
        exec.successor.set(position + 1);
        let slot = sampled.graph.get_or_insert_with(Slot::default);
        device.graphs.active.replace(Rc::downgrade(slot));
        slot.replace(Some(exec));
        Ok(decision)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_graph_control_bounds() -> Result<()> {
        let last = u32::MAX - 1;
        let bytes = control_bytes(
            u64::from(last),
            u64::from(last),
            u64::from(u32::MAX),
            0x1234,
        )?;
        assert_eq!(&bytes[..4], &last.to_le_bytes());
        assert_eq!(&bytes[4..8], &last.to_le_bytes());
        assert_eq!(&bytes[8..], &[0x34, 0x12, 0, 0]);
        assert!(control_bytes(32, 32, 32, 1).is_err());
        assert!(control_bytes(1, 1, u64::from(u32::MAX) + 1, 1).is_err());
        Ok(())
    }

    #[test]
    fn greedy_graph_topology_boundaries() {
        let full = |n| topology(n, None, true, true);
        assert_eq!(full(1), full(254));
        assert_ne!(full(254), full(255));
        assert_eq!(full(255), full(256));
        let sliding = |n| topology(n, Some(16), false, true);
        assert_ne!(sliding(14), sliding(15));
        assert_eq!(sliding(15), sliding(256));
        assert_eq!(
            topology(254, None, true, false),
            topology(255, None, true, false)
        );
        assert_ne!(
            topology(254, Some(1), true, true),
            topology(255, Some(1), true, true)
        );
    }

    #[test]
    fn greedy_graph_failed_capture_releases_source_once() {
        for failure in 0..4 {
            let ends = Cell::new(0);
            let source = Rc::new(());
            let stage = |n| {
                if failure == n {
                    Err(ExecutorError::BackendFailure("capture interrupted"))
                } else {
                    Ok(())
                }
            };
            let result = bridge::capture_scope(
                || stage(0),
                || stage(1),
                || {
                    ends.set(ends.get() + 1);
                    let graph = Rc::clone(&source);
                    stage(2)?;
                    Ok(graph)
                },
            )
            .and_then(|_graph| stage(3));
            assert!(result.is_err());
            assert_eq!(ends.get(), i32::from(failure != 0));
            assert_eq!(Rc::strong_count(&source), 1);
        }
    }

    #[test]
    fn greedy_graph_owner_and_successor() {
        let owner = Rc::new(());
        let key = Key {
            owner: owner.clone(),
            config: [0; 32],
            asset: [1; 32],
            capacity: 512,
            topology: topology(1, None, true, true),
            attention: (None, true, 32, 1),
            packed: [None; 2],
            sample: 5,
            generation: 1,
            vocab: 128,
        };
        let mut other = key.clone();
        assert!(key.matches(&other, 2, 2));
        assert!(!key.matches(&other, 2, 3));
        other.generation += 1;
        assert!(!key.matches(&other, 2, 2));
        other = key.clone();
        other.owner = Rc::new(());
        assert!(!key.matches(&other, 2, 2));
        other = key.clone();
        other.asset[0] ^= 1;
        assert!(!key.matches(&other, 2, 2));
    }
}

#[cfg(test)]
mod packed_tests;

#[cfg(all(test, target_os = "linux"))]
mod hardware {
    use super::{CudaBackend, Fault, Rc, RefCell};
    use crate::{
        CudaOptions,
        graph_assets::{Assets, finish},
    };
    use minifield_engine_api::{
        CompletionPoll, ExecutorError, InferenceCompletion, InferenceOps, ResourceLimits, Result,
        TokenChunk, TokenExecutor,
    };
    use minifield_executor_core::session::SessionLimits;

    pub(super) fn backend() -> Result<Rc<RefCell<CudaBackend>>> {
        let limits = ResourceLimits {
            max_total_bytes: 256 << 20,
            max_allocation_bytes: 64 << 20,
            max_pending_operations: 1,
        };
        Ok(Rc::new(RefCell::new(CudaBackend::new_with_options(
            89,
            limits,
            CudaOptions {
                decode_graph: true,
                ..CudaOptions::default()
            },
        )?)))
    }

    #[test]
    #[ignore = "requires native CUDA graphs"]
    fn greedy_graph_pending_limit_recovers_after_retirement() -> Result<()> {
        let gpu = backend()?;
        let device = Rc::clone(&gpu.borrow().device);
        let model = Assets::new(128, 256, &["conv", "conv"]).load(Rc::clone(&gpu), 32);
        let mut session = model.open(SessionLimits { max_tokens: 32 })?;
        let executor = session.executor_mut()?;
        let prompt = TokenChunk::all(&[1, 3, 5]);
        for replay in [false, true] {
            let mut prefix = finish(executor.prefill(prompt)?);
            if replay {
                prefix = finish(executor.append_argmax(prefix)?);
            }
            let before = gpu.borrow().graph_stats();
            // A real event occupies the only slot. Defer observation so this
            // admission test doesn't depend on how quickly the GPU finishes.
            let busy = gpu.borrow().fence()?;
            device.graphs.fault.set(Fault::HoldEvent);
            let mut task = executor.append_argmax(prefix)?;
            assert!(matches!(task.poll_step(), CompletionPoll::Pending));
            assert!(matches!(
                task.poll_step(),
                CompletionPoll::Ready(Err(ExecutorError::ResourceLimit(_)))
            ));
            drop(task);
            let after = gpu.borrow().graph_stats();
            assert_eq!(after.launches, before.launches);
            assert_eq!(after.control_updates, before.control_updates);
            assert_eq!(after.captures, before.captures);
            assert_eq!(gpu.borrow().resource_report().pending_operations, 1);
            device.graphs.fault.set(Fault::None);
            finish(busy);
            let retry = finish(executor.prefill(prompt)?);
            let recovered = finish(executor.append_argmax(retry)?);
            assert_eq!(recovered.logical_length(), 4);
            assert_eq!(gpu.borrow().graph_stats().launches, before.launches + 1);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires native CUDA graphs"]
    fn greedy_graph_failed_launch_quarantines_control() -> Result<()> {
        let gpu = backend()?;
        let device = Rc::clone(&gpu.borrow().device);
        let model = Assets::new(128, 256, &["conv", "conv"]).load(Rc::clone(&gpu), 32);
        let mut session = model.open(SessionLimits { max_tokens: 32 })?;
        let executor = session.executor_mut()?;
        let prompt = TokenChunk::all(&[1, 3, 5]);
        for fault in [Fault::Upload, Fault::Launch] {
            let idle = gpu.borrow().resource_report();
            let prefix = finish(executor.prefill(prompt)?);
            let prefix = finish(executor.append_argmax(prefix)?);
            let before = gpu.borrow().graph_stats();
            let control = {
                let slot = device
                    .graphs
                    .active
                    .borrow()
                    .upgrade()
                    .ok_or(ExecutorError::CompletionConsumed)?;
                let cache = slot.borrow();
                Rc::downgrade(
                    &cache
                        .as_ref()
                        .ok_or(ExecutorError::CompletionConsumed)?
                        .control,
                )
            };
            device.graphs.fault.set(fault);
            let mut task = executor.append_argmax(prefix)?;
            assert!(matches!(task.poll_step(), CompletionPoll::Pending));
            assert!(matches!(
                task.poll_step(),
                CompletionPoll::Ready(Err(ExecutorError::BackendFailure(
                    "injected CUDA graph failure"
                )))
            ));
            drop(task);
            // The failed enqueue is now fenced by PrefixTask::discard. Force
            // an unconfirmed query, then drop the executor's retired buffers.
            device.graphs.fault.set(Fault::Query);
            executor.poll_retired()?;
            let held = gpu.borrow().resource_report();
            assert_eq!(held.pending_operations, 0);
            assert!(held.cache_bytes > idle.cache_bytes);
            assert_eq!(
                held.pending_operation_bytes,
                idle.pending_operation_bytes + 12
            );
            assert!(control.upgrade().is_some());
            let failed = gpu.borrow().graph_stats();
            assert_eq!(failed.live_executables, 1);
            assert_eq!(failed.hits, before.hits);
            assert_eq!(
                failed.control_updates - before.control_updates,
                u64::from(fault == Fault::Launch)
            );
            // Only a later successful event proves that the stream is done.
            finish(gpu.borrow().fence()?);
            assert!(control.upgrade().is_none());
            let retired = gpu.borrow().resource_report();
            assert_eq!(
                retired.pending_operation_bytes,
                idle.pending_operation_bytes
            );
            assert_eq!(retired.cache_bytes, idle.cache_bytes);
            assert_eq!(gpu.borrow().graph_stats().destroyed, before.destroyed + 1);
            let retry = finish(executor.prefill(prompt)?);
            let recovered = finish(executor.append_argmax(retry)?);
            assert_eq!(recovered.logical_length(), 4);
        }
        Ok(())
    }
}
