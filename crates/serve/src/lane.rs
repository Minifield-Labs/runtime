//! A lane owns one backend, including every loaded graph, cursor and outstanding
//! completion on that device. Only owned commands and replies cross the thread.

mod assets;
#[cfg(test)]
mod tests;

use crate::{
    api::{Action, Event, Key, Outcome, Reply, Stats, Work},
    wire::{self, Device, Fault},
};
use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{
    CompletionPoll, EncoderOps, ExecutorError, InferenceCompletion, InferenceOps,
    KernelCacheConfig, ResourceLimits,
};
use minifield_executor_core::session::{BundleLoadTask, ResidentModel, Session, SessionLimits};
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
    kernel_cache: Arc<KernelCacheConfig>,
    events: SyncSender<Event>,
) -> io::Result<(SyncSender<Work>, thread::JoinHandle<()>)> {
    let (tx, commands) = sync_channel(1);
    let worker = Worker {
        device,
        commands,
        events,
    };
    let handle = thread::Builder::new().spawn(move || worker.run(owner, bytes, &kernel_cache))?;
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

impl Worker {
    fn run(&self, owner: u64, bytes: u64, kernel_cache: &KernelCacheConfig) {
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        let _ = kernel_cache;
        let limits = ResourceLimits {
            max_total_bytes: bytes,
            max_allocation_bytes: bytes,
            max_pending_operations: 4096,
        };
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
            }))
            .is_ok()
    }

    fn serve<B: EncoderOps + 'static>(
        &self,
        initialize: impl Fn() -> Result<Lane<B>, ExecutorError>,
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
            let key = work.key;
            // CPU fences and readbacks are immediately ready. An unfinished
            // quantum there yields to the scheduler without a device wait.
            let result = match lane.execute(work) {
                Ok(Outcome::Pending) if self.device == Device::Cpu => Ok(Outcome::Yielded),
                other => other,
            };
            // Never acknowledge an operation with fabricated device counters. A
            // lost accounting arena invalidates the lane, not just one request.
            let Ok(stats) = lane.stats() else {
                let _ = self.events.send(Event::LaneFailed(self.device));
                break;
            };
            if !self.reply(key, result, stats) {
                break;
            }
        }
    }
}

struct Cursor<B: EncoderOps> {
    model: Rc<ResidentModel<B>>,
    state: Session<B>,
}

struct Loading<B: EncoderOps> {
    id: String,
    task: BundleLoadTask<B>,
}

struct Lane<B: EncoderOps> {
    loading: HashMap<Key, Loading<B>>,
    sessions: HashMap<u64, Cursor<B>>,
    models: HashMap<String, Rc<ResidentModel<B>>>,
    backend: Rc<RefCell<B>>,
    bytes: u64,
    adapter: Option<wire::Adapter>,
}

impl<B: EncoderOps + 'static> Lane<B> {
    fn new(backend: B, bytes: u64, adapter: Option<wire::Adapter>) -> Self {
        Self {
            loading: HashMap::new(),
            sessions: HashMap::new(),
            models: HashMap::new(),
            backend: Rc::new(RefCell::new(backend)),
            bytes,
            adapter,
        }
    }

    fn poll_retired(&self) -> Result<(), ExecutorError> {
        self.backend.borrow().poll_retired_fences()?;
        // Fences are lane-wide, but abandoned prefixes belong to the
        // originating graph, which may no longer have an open cursor.
        for model in self.models.values() {
            model.release_retired()?;
        }
        Ok(())
    }

    fn stats(&self) -> Result<Stats, ExecutorError> {
        self.poll_retired()?;
        let backend = self.backend.borrow();
        Ok(Stats {
            resident_bytes: InferenceOps::resource_report(&*backend).total_owned_bytes()?,
            peak_bytes: InferenceOps::peak_accounted_bytes(&*backend)?,
            adapter: self.adapter,
        })
    }

    fn execute(&mut self, work: Work) -> Result<Outcome, Fault> {
        // Recover capacity before another graph can request it.
        self.poll_retired()?;
        let Work {
            key,
            session,
            action,
        } = work;
        match action {
            Action::Load { model_id, source } => {
                if self.models.contains_key(&model_id)
                    || self.loading.values().any(|load| load.id == model_id)
                {
                    return Err(Fault::AlreadyExists);
                }
                self.loading
                    .try_reserve(1)
                    .map_err(|_| Fault::ResourceLimit)?;
                let (source, options, kv) = assets::read(&source, self.bytes)?;
                let task = BundleLoadTask::new_with_kv_options(
                    Rc::clone(&self.backend),
                    source,
                    options,
                    kv,
                )?;
                self.loading.insert(key, Loading { id: model_id, task });
                return self.poll_load(key);
            }
            Action::Poll if session == 0 => return self.poll_load(key),
            Action::Unload(id) => {
                let Entry::Occupied(entry) = self.models.entry(id) else {
                    return Err(Fault::NotFound);
                };
                // Only this entry and its open cursors own this resident handle.
                if Rc::strong_count(entry.get()) != 1 {
                    return Err(Fault::Busy);
                }
                entry.remove();
            }
            Action::Open {
                model_id,
                max_tokens,
                sharing,
            } => {
                let model = self.models.get(&model_id).ok_or(Fault::NotFound)?;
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
                return cursor.poll();
            }
            Action::Generate(params) => {
                let cursor = self.cursor(session)?;
                wire::check_scores(params.output, cursor.model.config())?;
                cursor.state.generate(params)?;
                return cursor.poll();
            }
            Action::Poll => return self.cursor(session)?.poll(),
        }
        Ok(Outcome::Ack)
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

    fn poll_load(&mut self, key: Key) -> Result<Outcome, Fault> {
        let Entry::Occupied(mut entry) = self.loading.entry(key) else {
            return Err(Fault::NotFound);
        };
        let CompletionPoll::Ready(result) = entry.get_mut().task.poll_step() else {
            return Ok(Outcome::Pending);
        };
        let id = entry.remove().id;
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
        };
        // Private until the coordinator has admitted the complete Inspect entry.
        // A rejected candidate is removed with an ordinary idle Unload.
        self.models.insert(id, Rc::new(model));
        Ok(loaded)
    }
}

impl<B: EncoderOps> Cursor<B> {
    fn poll(&mut self) -> Result<Outcome, Fault> {
        match self.state.poll() {
            CompletionPoll::Pending => Ok(Outcome::Pending),
            CompletionPoll::Ready(result) => Ok(Outcome::Step(result?)),
        }
    }
}
