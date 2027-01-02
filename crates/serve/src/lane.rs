//! A lane owns one backend or an exclusive pair, including every loaded graph,
//! cursor and outstanding completion. Only owned commands and replies cross threads.

mod assets;
#[cfg(all(feature = "cuda", target_os = "linux"))]
mod paired;
#[cfg(test)]
mod tests;

use crate::{
    api::{
        Action, DecodeReply, DecodeTurn, Event, Key, Outcome, PairRoute, PairStats, Reply, Stats,
        Work,
    },
    wire::{self, Device, Fault, LoadSource},
};
use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{
    CompletionPoll, DecodeBatchOps, EncoderOps, ExecutorError, InferenceCompletion, InferenceOps,
    KernelCacheConfig, ResourceLimits,
};
use minifield_executor_core::session::{
    BundleLoadTask, GenerateParams, MAX_DECODE_BATCH, OutputKind, ResidentModel, Session,
    SessionLimits, SessionStep,
};
use std::{
    cell::RefCell,
    collections::{HashMap, hash_map::Entry},
    io,
    rc::Rc,
    sync::{
        Arc,
        mpsc::{Receiver, SyncSender, sync_channel},
    },
    thread,
};

impl From<ExecutorError> for Fault {
    fn from(error: ExecutorError) -> Self {
        match error {
            ExecutorError::ResourceLimit(_) | ExecutorError::Overflow(_) => Self::ResourceLimit,
            ExecutorError::Unsupported(_) => Self::Unsupported,
            ExecutorError::Cancelled => Self::Cancelled,
            ExecutorError::CompletionConsumed => Self::NotFound,
            ExecutorError::BackendFailure(_)
            | ExecutorError::WrongBackend
            | ExecutorError::StaleBuffer => Self::BackendFailure,
            ExecutorError::InvalidArgument(_)
            | ExecutorError::InvalidShape(_)
            | ExecutorError::InvalidLayout(_)
            | ExecutorError::InvalidDType(_)
            | ExecutorError::OutOfBounds(_)
            | ExecutorError::DuplicateName
            | ExecutorError::MissingRequiredTensor
            | ExecutorError::UnexpectedTensor
            | ExecutorError::InvalidTie => Self::InvalidRequest,
        }
    }
}

fn snapshot_fault(error: ExecutorError) -> Fault {
    // The coordinator dispatches saved-state operations only on idle cursors.
    match error {
        ExecutorError::InvalidArgument(_) => Fault::NotFound,
        other => other.into(),
    }
}

pub(crate) fn validate_budget(bytes: u64) -> Result<(), Fault> {
    assets::options(bytes, false).map(|_| ())
}

#[cfg(feature = "wgpu")]
fn hardware_adapter(info: &wgpu_types::AdapterInfo) -> Result<wire::Adapter, ExecutorError> {
    use wgpu_types::DeviceType;

    let device_type = match info.device_type {
        DeviceType::DiscreteGpu => wire::AdapterType::DiscreteGpu,
        DeviceType::IntegratedGpu => wire::AdapterType::IntegratedGpu,
        DeviceType::Cpu | DeviceType::VirtualGpu | DeviceType::Other => {
            return Err(ExecutorError::Unsupported("wgpu requires a physical GPU"));
        }
    };
    Ok(wire::Adapter {
        device_type,
        vendor: info.vendor,
        device: info.device,
    })
}

pub(crate) fn spawn(
    device: Device,
    owner: u64,
    bytes: u64,
    continuation: Option<(Device, u64, u64)>,
    kernel_cache: Arc<KernelCacheConfig>,
    events: SyncSender<Event>,
) -> io::Result<(SyncSender<Work>, thread::JoinHandle<()>)> {
    let (tx, commands) = sync_channel(1);
    let worker = Worker {
        device,
        commands,
        events,
    };
    let handle = thread::Builder::new()
        .spawn(move || worker.run(owner, bytes, continuation, &kernel_cache))?;
    Ok((tx, handle))
}

struct Worker {
    device: Device,
    commands: Receiver<Work>,
    events: SyncSender<Event>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        // The coordinator may already be waiting on a dispatched work item.
        if thread::panicking() {
            let _ = self.events.send(Event::LaneFailed(self.device));
        }
    }
}

fn limits(bytes: u64) -> ResourceLimits {
    ResourceLimits {
        max_total_bytes: bytes,
        max_allocation_bytes: bytes,
        max_pending_operations: 4096,
    }
}

impl Worker {
    fn run(
        &self,
        owner: u64,
        bytes: u64,
        continuation: Option<(Device, u64, u64)>,
        kernel_cache: &KernelCacheConfig,
    ) {
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        let _ = kernel_cache;
        if let Some(member) = continuation {
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            return self
                .serve(|| paired::initialize(self.device, owner, bytes, member, kernel_cache));
            #[cfg(not(all(feature = "cuda", target_os = "linux")))]
            {
                let _ = member;
                return self.unsupported();
            }
        }
        let limits = limits(bytes);
        if self.device == Device::Cpu {
            return self.serve(|| Ok(Lane::new(CpuBackend::new(owner, limits), bytes, None)));
        }
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        if let Device::Cuda(ordinal) = self.device {
            return self.serve(|| {
                let backend = minifield_backend_cuda::CudaBackend::new_on_device_with_kernel_cache(
                    owner,
                    ordinal,
                    limits,
                    kernel_cache,
                )?;
                Ok(Lane::new(backend, bytes, None))
            });
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if self.device == Device::Metal {
            return self.serve(|| {
                let backend = minifield_backend_metal::MetalBackend::new(owner, limits)?;
                Ok(Lane::new(backend, bytes, None))
            });
        }
        #[cfg(feature = "wgpu")]
        if self.device == Device::Wgpu {
            return self.serve(|| {
                let backend = minifield_backend_wgpu::WgpuBackend::new(owner, limits)?;
                let adapter = hardware_adapter(&backend.adapter_info())?;
                Ok(Lane::new(backend, bytes, Some(adapter)))
            });
        }
        self.unsupported();
    }

    fn unsupported(&self) {
        for work in &self.commands {
            if !self.reply(work.key, Err(Fault::Unsupported), Stats::default()) {
                break;
            }
        }
    }

    fn reply(&self, key: Key, result: Result<Outcome, Fault>, stats: Stats) -> bool {
        self.events
            .send(Event::Completed(Reply {
                device: self.device,
                key,
                result,
                stats,
                pair: None,
            }))
            .is_ok()
    }

    fn serve<B: EncoderOps + DecodeBatchOps + 'static, D: Devices<B>>(
        &self,
        initialize: impl Fn() -> Result<Lane<B, D>, ExecutorError>,
    ) {
        let mut lane = None;
        for work in &self.commands {
            let lane = if let Some(lane) = &mut lane {
                lane
            } else {
                match initialize() {
                    Ok(initialized) => lane.insert(initialized),
                    Err(error) => {
                        if !self.reply(work.key, Err(error.into()), Stats::default()) {
                            break;
                        }
                        continue;
                    }
                }
            };
            let Ok(reply) = lane.execute_reply(self.device, work) else {
                let _ = self.events.send(Event::LaneFailed(self.device));
                break;
            };
            if self.events.send(Event::Completed(reply)).is_err() {
                break;
            }
        }
        if D::PAIRED
            && let Some(mut lane) = lane
        {
            lane.loading.clear();
            lane.sessions.clear();
            for resident in lane.models.into_values() {
                let _ = lane.devices.remove(resident);
            }
        }
    }
}

struct Cursor<B: EncoderOps> {
    model: Rc<ResidentModel<B>>,
    state: Session<B>,
}

struct Loading<T> {
    id: String,
    task: T,
    route: Option<PairRoute>,
}

struct Resident<B: EncoderOps> {
    model: Rc<ResidentModel<B>>,
    routed: bool,
}

// Keep the concrete loader and backend set together. A paired lane never
// constructs a single-device loader, or vice versa.
trait Devices<B: EncoderOps> {
    type Load: InferenceCompletion<Output = ResidentModel<B>>;
    const PAIRED: bool;

    fn load(&self, source: &LoadSource, route: Option<PairRoute>) -> Result<Self::Load, Fault>;
    fn pending_load(task: &Self::Load) -> Outcome;
    fn poll_retired(&self) -> Result<(), ExecutorError>;
    fn stats(&self) -> Result<(Stats, Option<Box<PairStats>>), ExecutorError>;
    fn placement(
        &self,
        model: &ResidentModel<B>,
        route: Option<PairRoute>,
    ) -> Result<Option<Box<wire::ModelPlacement>>, Fault>;
    fn remove(&self, resident: Resident<B>) -> Result<(), ExecutorError> {
        debug_assert!(!resident.routed);
        drop(resident);
        Ok(())
    }
}

fn backend_stats(
    backend: &impl InferenceOps,
    adapter: Option<wire::Adapter>,
    dispatches: Option<u64>,
) -> Result<Stats, ExecutorError> {
    let report = backend.resource_report();
    Ok(Stats {
        resident_bytes: report.total_owned_bytes()?,
        peak_bytes: backend.peak_accounted_bytes()?,
        adapter,
        report,
        dispatches,
    })
}

struct Single<B> {
    backend: Rc<RefCell<B>>,
    bytes: u64,
    adapter: Option<wire::Adapter>,
}

impl<B: EncoderOps> Devices<B> for Single<B> {
    type Load = BundleLoadTask<B>;
    const PAIRED: bool = false;

    fn load(&self, source: &LoadSource, route: Option<PairRoute>) -> Result<Self::Load, Fault> {
        if route.is_some() || source.placement.is_some() {
            return Err(Fault::InvalidRequest);
        }
        let (source, options, kv) = assets::read(source, self.bytes)?;
        Ok(BundleLoadTask::new_with_kv_options(
            Rc::clone(&self.backend),
            source,
            options,
            kv,
        )?)
    }

    fn pending_load(_: &Self::Load) -> Outcome {
        Outcome::Pending
    }

    fn poll_retired(&self) -> Result<(), ExecutorError> {
        self.backend.borrow().poll_retired_fences()
    }

    fn stats(&self) -> Result<(Stats, Option<Box<PairStats>>), ExecutorError> {
        let stats = backend_stats(&*self.backend.borrow(), self.adapter, None)?;
        Ok((stats, None))
    }

    fn placement(
        &self,
        _: &ResidentModel<B>,
        _: Option<PairRoute>,
    ) -> Result<Option<Box<wire::ModelPlacement>>, Fault> {
        Ok(None)
    }
}

struct Lane<B: EncoderOps, D: Devices<B> = Single<B>> {
    loading: HashMap<Key, Loading<D::Load>>,
    sessions: HashMap<u64, Cursor<B>>,
    models: HashMap<String, Resident<B>>,
    devices: D,
}

impl<B: EncoderOps + 'static> Lane<B> {
    fn new(backend: B, bytes: u64, adapter: Option<wire::Adapter>) -> Self {
        Self::with_devices(Single {
            backend: Rc::new(RefCell::new(backend)),
            bytes,
            adapter,
        })
    }
}

impl<B: EncoderOps, D: Devices<B>> Lane<B, D> {
    fn with_devices(devices: D) -> Self {
        Self {
            loading: HashMap::new(),
            sessions: HashMap::new(),
            models: HashMap::new(),
            devices,
        }
    }

    fn poll_retired(&self) -> Result<(), ExecutorError> {
        self.devices.poll_retired()?;
        // Fences are lane-wide, but abandoned prefixes belong to the
        // originating graph, which may no longer have an open cursor.
        for resident in self.models.values() {
            resident.model.release_retired()?;
        }
        Ok(())
    }
}

impl<B: EncoderOps + DecodeBatchOps + 'static, D: Devices<B>> Lane<B, D> {
    fn execute_reply(&mut self, device: Device, work: Work) -> Result<Reply, ExecutorError> {
        // Retirement and accounting errors invalidate the lane, not just one row.
        self.poll_retired()?;
        let key = work.key;
        let mut removed = None;
        let mut result = self.execute(work, &mut removed);
        if let Some(resident) = removed {
            // A failure after detaching the graph cannot be rolled back as a
            // normal Unload rejection. Treat it as an accounting error.
            self.devices.remove(resident)?;
        }
        self.poll_retired()?;
        let (stats, pair) = self.devices.stats()?;
        let pending = stats.report.pending_operations != 0
            || pair
                .as_ref()
                .is_some_and(|p| p.continuation.report.pending_operations != 0);
        // Host-only quanta and CPU completions need no device retry deadline.
        if !pending || device == Device::Cpu {
            match &mut result {
                Ok(Outcome::Decode(rows)) => {
                    for row in rows {
                        if matches!(row.result, Ok(Outcome::Pending)) {
                            row.result = Ok(Outcome::Yielded);
                        }
                    }
                }
                Ok(Outcome::Pending) => result = Ok(Outcome::Yielded),
                _ => {}
            }
        }
        Ok(Reply {
            device,
            key,
            result,
            stats,
            pair,
        })
    }

    fn execute(&mut self, work: Work, removed: &mut Option<Resident<B>>) -> Result<Outcome, Fault> {
        let Work {
            key,
            session,
            action,
        } = work;
        match action {
            Action::Load {
                model_id,
                source,
                route,
            } => return self.load(key, model_id, &source, route),
            Action::Poll if session == 0 => return self.poll_load(key),
            // execute_reply polls both retirement queues and every resident
            // before reporting the next idle ticket, without polling a cursor.
            Action::Retire => return Ok(Outcome::Ack),
            Action::Unload(id) => {
                let Entry::Occupied(entry) = self.models.entry(id) else {
                    return Err(Fault::NotFound);
                };
                // Only this entry and its open cursors own this resident handle.
                if Rc::strong_count(&entry.get().model) != 1 {
                    return Err(Fault::Busy);
                }
                *removed = Some(entry.remove());
            }
            Action::Open {
                model_id,
                max_tokens,
                sharing,
            } => {
                let model = &self.models.get(&model_id).ok_or(Fault::NotFound)?.model;
                self.sessions
                    .try_reserve(1)
                    .map_err(|_| Fault::ResourceLimit)?;
                let Entry::Vacant(entry) = self.sessions.entry(session) else {
                    return Err(Fault::AlreadyExists);
                };
                let state =
                    model.open_with_prefix_sharing(SessionLimits { max_tokens }, sharing)?;
                entry.insert(Cursor {
                    model: Rc::clone(model),
                    state,
                });
            }
            Action::Fork { source, snapshot } => self.fork(session, source, snapshot)?,
            Action::Close => {
                let cursor = self.sessions.remove(&session).ok_or(Fault::NotFound)?;
                cursor.state.close()?;
            }
            Action::Cancel => self.cursor(session)?.state.cancel()?,
            Action::Snapshot => {
                return Ok(Outcome::Snapshot(self.cursor(session)?.state.snapshot()?));
            }
            Action::Restore(id) => {
                self.cursor(session)?
                    .state
                    .restore(id)
                    .map_err(snapshot_fault)?;
            }
            Action::Prefill(input) => {
                let cursor = self.cursor(session)?;
                cursor.state.prefill(input)?;
                return cursor.poll(D::PAIRED);
            }
            Action::Generate(params) => {
                let cursor = self.cursor(session)?;
                cursor.begin_generate(params)?;
                return cursor.poll(D::PAIRED);
            }
            Action::Decode(turns) => {
                if D::PAIRED
                    || !(2..=MAX_DECODE_BATCH).contains(&turns.len())
                    || (turns[0].key, turns[0].session) != (key, session)
                {
                    return Err(Fault::InvalidRequest);
                }
                return match turns.as_slice() {
                    [a, b] => self.decode([a, b]),
                    [a, b, c] => self.decode([a, b, c]),
                    [a, b, c, d] => self.decode([a, b, c, d]),
                    _ => Err(Fault::InvalidRequest),
                };
            }
            Action::Poll => return self.cursor(session)?.poll(D::PAIRED),
        }
        Ok(Outcome::Ack)
    }

    fn decode<const N: usize>(&mut self, turns: [&DecodeTurn; N]) -> Result<Outcome, Fault> {
        // get_disjoint_mut panics on repeated keys. Reject malformed flights
        // before borrowing any cursor or beginning any generation.
        for (i, turn) in turns.iter().enumerate() {
            if turns[..i]
                .iter()
                .any(|t| t.session == turn.session || t.key == turn.key)
            {
                return Err(Fault::InvalidRequest);
            }
        }
        let mut cursors = self.sessions.get_disjoint_mut(turns.map(|t| &t.session));
        let primary = cursors[0].as_ref().ok_or(Fault::NotFound)?;
        let joined = primary.state.in_backbone_batch();
        for (cursor, turn) in cursors.iter().zip(turns) {
            let cursor = cursor.as_ref().ok_or(Fault::NotFound)?;
            if !Rc::ptr_eq(&cursor.model, &primary.model)
                || cursor.state.in_backbone_batch() != joined
                || (joined && turn.start.is_some())
            {
                return Err(Fault::InvalidRequest);
            }
        }

        // A fresh hint is speculative: admission can fail or uncover private
        // work (e.g. projecting scores after feedback). Don't poll such peers.
        let mut replies = Vec::with_capacity(N);
        for (cursor, turn) in cursors.iter_mut().flatten().zip(turns) {
            let admission = turn
                .start
                .map_or(Ok(()), |params| cursor.begin_generate(params));
            replies.push(DecodeReply {
                key: turn.key,
                session: turn.session,
                result: admission.map(|()| {
                    if cursor.state.ready_for_backbone_batch() {
                        Outcome::Backbone
                    } else {
                        Outcome::Yielded
                    }
                }),
                joined,
            });
        }
        let ready = |r: &DecodeReply| r.joined || matches!(r.result, Ok(Outcome::Backbone));
        if !ready(&replies[0]) || !replies[1..].iter().any(ready) {
            if replies[0].result.is_ok() {
                replies[0].result = cursors[0].as_mut().ok_or(Fault::NotFound)?.poll(false);
            }
            return Ok(Outcome::Decode(replies));
        }

        let mut active: Vec<_> = cursors
            .iter_mut()
            .flatten()
            .zip(&replies)
            .filter(|(_, row)| ready(row))
            .map(|(cursor, _)| &mut cursor.state)
            .collect();
        let polls = match Session::poll_decode_batch(&mut active) {
            Ok(polls) => polls,
            Err(error) => {
                // The session API only rejects a malformed group as a whole.
                // Undo admission, including private rows not passed to the batch.
                for (cursor, row) in cursors.iter_mut().flatten().zip(&replies) {
                    if row.result.is_ok() {
                        cursor.state.cancel()?;
                    }
                }
                return Err(error.into());
            }
        };
        for ((state, row), poll) in active
            .into_iter()
            .zip(replies.iter_mut().filter(|r| ready(r)))
            .zip(polls)
        {
            row.result = step_outcome(state, poll);
            row.joined = state.in_backbone_batch();
        }
        Ok(Outcome::Decode(replies))
    }

    fn fork(&mut self, session: u64, source: u64, snapshot: Option<u64>) -> Result<(), Fault> {
        self.sessions
            .try_reserve(1)
            .map_err(|_| Fault::ResourceLimit)?;
        let parent = self.sessions.get(&source).ok_or(Fault::NotFound)?;
        let state = match snapshot {
            Some(id) => parent
                .state
                .fork_from_snapshot(id)
                .map_err(snapshot_fault)?,
            None => parent.state.fork()?,
        };
        let child = Cursor {
            model: Rc::clone(&parent.model),
            state,
        };
        let Entry::Vacant(entry) = self.sessions.entry(session) else {
            return Err(Fault::AlreadyExists);
        };
        entry.insert(child);
        Ok(())
    }

    fn cursor(&mut self, id: u64) -> Result<&mut Cursor<B>, Fault> {
        self.sessions.get_mut(&id).ok_or(Fault::NotFound)
    }

    fn load(
        &mut self,
        key: Key,
        id: String,
        source: &LoadSource,
        route: Option<PairRoute>,
    ) -> Result<Outcome, Fault> {
        if self.models.contains_key(&id) || self.loading.values().any(|load| load.id == id) {
            return Err(Fault::AlreadyExists);
        }
        self.loading
            .try_reserve(1)
            .map_err(|_| Fault::ResourceLimit)?;
        let task = self.devices.load(source, route)?;
        self.loading.insert(key, Loading { id, task, route });
        self.poll_load(key)
    }

    fn poll_load(&mut self, key: Key) -> Result<Outcome, Fault> {
        let Entry::Occupied(mut entry) = self.loading.entry(key) else {
            return Err(Fault::NotFound);
        };
        let task = &mut entry.get_mut().task;
        let CompletionPoll::Ready(result) = task.poll_step() else {
            return Ok(D::pending_load(task));
        };
        let Loading { id, route, .. } = entry.remove();
        let model = result?;
        self.models
            .try_reserve(1)
            .map_err(|_| Fault::ResourceLimit)?;
        let caps = model.capabilities();
        let loaded = Outcome::Loaded {
            inputs: caps.inputs.clone(),
            outputs: caps.outputs.clone(),
            max_tokens: caps.max_tokens,
            sample_rate: caps.sample_rate,
            resident_bytes: model.resident_bytes(),
            placement: self.devices.placement(&model, route)?,
        };
        // Private until the coordinator has admitted the complete Inspect entry.
        // A rejected candidate is removed with an ordinary idle Unload.
        self.models.insert(
            id,
            Resident {
                model: Rc::new(model),
                routed: route.is_some(),
            },
        );
        Ok(loaded)
    }
}

// One unit commits atomically, so its entire worst-case chunk must fit before
// generation starts. Allow a comma and "-32768" for every signed sample.
fn check_conditioned_pcm(samples: usize) -> Result<(), Fault> {
    const ENVELOPE: usize = br#"{"pcm":[],"sample_rate":4294967295}"#.len();
    samples
        .checked_mul(7)
        .and_then(|bytes| bytes.checked_add(ENVELOPE))
        .filter(|&bytes| bytes <= wire::MAX_PAYLOAD)
        .map(|_| ())
        .ok_or(Fault::ResourceLimit)
}

impl<B: EncoderOps> Cursor<B> {
    fn begin_generate(&mut self, params: GenerateParams) -> Result<(), Fault> {
        if matches!(params.output, OutputKind::ConditionedPcm { .. }) {
            let steps = u32::try_from(params.max_steps.ok_or(Fault::InvalidRequest)?)
                .map_err(|_| Fault::InvalidRequest)?;
            check_conditioned_pcm(self.state.conditioned_pcm_limit(steps)?)?;
        } else {
            wire::check_scores(params.output, self.model.config())?;
        }
        self.state.generate(params)?;
        Ok(())
    }

    fn poll(&mut self, paired: bool) -> Result<Outcome, Fault> {
        let poll = self.state.poll();
        // An owner may hold the pair across a host-only handoff. Keep an
        // actual waiter out of the zero-device-work immediate retry path.
        if paired && matches!(poll, CompletionPoll::Pending) && self.state.waiting_for_stage() {
            return Ok(Outcome::WaitingForStage);
        }
        step_outcome(&self.state, poll)
    }
}

fn step_outcome<B: EncoderOps>(
    state: &Session<B>,
    poll: CompletionPoll<SessionStep>,
) -> Result<Outcome, Fault> {
    match poll {
        CompletionPoll::Pending if state.ready_for_backbone_batch() => Ok(Outcome::Backbone),
        CompletionPoll::Pending => Ok(Outcome::Pending),
        CompletionPoll::Ready(result) => Ok(Outcome::Step(result?)),
    }
}
