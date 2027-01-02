//! Single owner of routing, admission and publication. Only owned commands cross
//! a device boundary. In particular, a Pending reply never blocks this loop.

mod scheduler;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use tests::drive_mixed;

use crate::{
    api::{Action, Config, Event, Key, Outcome, PairRoute, Reply, Stats, WRITER_CAPACITY, Work},
    lane,
    wire::{
        self, Device, DeviceSummary, Fault, Frame, Header, Inspection, LoadSource, ModelPlacement,
        ModelSummary, Op, Priority, Request, Version,
    },
};
use minifield_engine_api::KernelCacheConfig;
use minifield_executor_core::{
    KvPrecision,
    session::{InputChunk, PrefixSharing, SessionStep},
};
use scheduler::{Control, LastTurn, Ready, Stream};
use serde::Serialize;
use std::{
    collections::{BTreeMap, VecDeque},
    io,
    net::Shutdown,
    os::unix::net::UnixStream,
    rc::Rc,
    sync::{
        Arc,
        mpsc::{Receiver, RecvTimeoutError, SyncSender},
    },
    thread::JoinHandle,
    time::Instant,
};

const MAX_ACTIVE: usize = 256;
const MAX_SNAPSHOTS: usize = 64;
const BATCH: usize = 64;

struct Client {
    writer: SyncSender<Frame>,
    stream: UnixStream,
    // Includes all frames not yet Written, and slots held by unpublished turns.
    slots: usize,
    blocked: VecDeque<Key>,
    requests: BTreeMap<u64, (Header, Option<Device>)>,
}

struct Continuation {
    device: Device,
    route: Option<PairRoute>,
    owner: u64,
    bytes: u64,
    stats: Stats,
    retire: Option<Instant>,
}

struct Lane {
    owner: u64,
    bytes: u64,
    kernel_cache: Arc<KernelCacheConfig>,
    sender: Option<SyncSender<Work>>,
    worker: Option<JoinHandle<()>>,
    failed: bool,
    flight: Option<Ticket>,
    urgent: VecDeque<Control>,
    controls: VecDeque<Control>,
    ready: Ready,
    last: LastTurn,
    loading: bool,
    stats: Stats,
    continuation: Option<Continuation>,
}

impl Lane {
    fn new(owner: u64, bytes: u64, kernel_cache: Arc<KernelCacheConfig>) -> Self {
        Self {
            owner,
            bytes,
            kernel_cache,
            sender: None,
            worker: None,
            failed: false,
            flight: None,
            urgent: VecDeque::new(),
            controls: VecDeque::new(),
            ready: Ready::default(),
            last: LastTurn::Stream,
            loading: false,
            stats: Stats::default(),
            continuation: None,
        }
    }

    // Replies update both physical counters together, even on failure. A
    // rejected constructor has no device counters to replace the last report.
    fn record(&mut self, ticket: &Ticket, reply: &Reply) -> bool {
        if ticket.key != reply.key
            || matches!(reply.result, Ok(Outcome::Decode(_)))
                != matches!(ticket.kind, Kind::Decode(_))
        {
            return false;
        }
        match (&mut self.continuation, &reply.pair) {
            (None, None) => {
                self.stats = reply.stats;
                return true;
            }
            (Some(member), Some(pair)) => {
                self.stats = reply.stats;
                member.stats = pair.continuation;
                self.ready.stage_reserved = pair.reserved;
                member.retire = pair.retire.then(scheduler::retry_at);
            }
            (Some(_), None) if matches!(ticket.kind, Kind::Load(..)) && reply.result.is_err() => {}
            _ => return false,
        }
        !matches!(reply.result, Err(Fault::BackendFailure))
    }

    fn send(&mut self, device: Device, work: Work, events: &SyncSender<Event>) -> io::Result<()> {
        let sender = match &mut self.sender {
            Some(sender) => sender,
            slot @ None => {
                let (sender, worker) = lane::spawn(
                    device,
                    self.owner,
                    self.bytes,
                    self.continuation
                        .as_ref()
                        .map(|c| (c.device, c.owner, c.bytes)),
                    Arc::clone(&self.kernel_cache),
                    events.clone(),
                )?;
                self.worker = Some(worker);
                slot.insert(sender)
            }
        };
        // One flight, one channel slot: a full channel is a broken lane too.
        sender
            .try_send(work)
            .map_err(|_| io::Error::other("device lane unavailable"))
    }
}

struct Ticket {
    key: Key,
    session: u64,
    kind: Kind,
}

enum Kind {
    Retire,
    // Started loads survive disconnection, including their protocol restrictions.
    Load(Rc<str>, Version),
    Reject(Rc<str>, Key, Fault),
    Unload(Rc<str>),
    Open,
    Fork { source: u64 },
    Prefill,
    StopPrefill,
    Snapshot(u64),
    Restore,
    Generate,
    Decode(Vec<(Key, u64)>),
    Cancel,
    Close,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Access {
    Public,
    V2Only,
    PrivateV1,
}

impl Access {
    fn allows(self, version: Version) -> bool {
        match self {
            Self::Public => true,
            Self::V2Only => version == Version::V2,
            Self::PrivateV1 => version == Version::V1,
        }
    }
}

struct Model {
    device: Device,
    // Known for a pair at admission, otherwise determined by loaded capabilities.
    access: Access,
    // Absent until the real loaded capabilities fit an entire inspection.
    info: Option<Info>,
    // Includes pending paired candidates, not just visible models.
    charge: usize,
    // Open and Fork reserve immediately. Inspect counts only acknowledged
    // sessions, until the lane acknowledges their close.
    reserved: usize,
    active: usize,
    opening: VecDeque<Open>,
    unloading: bool,
}

struct Info {
    inputs: Vec<&'static str>,
    outputs: Vec<&'static str>,
    max_tokens: u64,
    sample_rate: Option<u32>,
    resident_bytes: u64,
    placement: Option<Box<ModelPlacement>>,
}

impl Info {
    fn paired_access(&self, access: Access, member: &Continuation) -> Result<(), Fault> {
        let private = access == Access::PrivateV1;
        let (inputs, outputs) = pair_endpoints(private);
        if self.inputs.iter().any(|input| !inputs.contains(input))
            || self.outputs.iter().any(|output| !outputs.contains(output))
        {
            return Err(Fault::Unsupported);
        }
        if private {
            let route = member.route.ok_or(Fault::BackendFailure)?;
            if self.max_tokens != route.max_tokens {
                return Err(Fault::ResourceLimit);
            }
            if let Some(cut) = route.cut
                && self
                    .placement
                    .as_ref()
                    .is_none_or(|p| p.stages[0].end != cut)
            {
                return Err(Fault::Unsupported);
            }
        } else {
            let conditioned = self.inputs.contains(&"conditioned_tokens");
            if !self.inputs.contains(&"tokens")
                || !self.inputs.contains(&"embeddings")
                || !self.outputs.contains(&"tokens")
                || !self.outputs.contains(&"logits")
                || conditioned != self.outputs.contains(&"conditioned_pcm")
                || conditioned != self.sample_rate.is_some()
            {
                return Err(Fault::Unsupported);
            }
        }
        Ok(())
    }

    fn summary<'a>(
        &'a self,
        model_id: &'a str,
        device: Device,
        active_sessions: usize,
        access: Access,
    ) -> ModelSummary<'a> {
        ModelSummary {
            model_id,
            device,
            inputs: &self.inputs,
            outputs: &self.outputs,
            resident_bytes: self.resident_bytes,
            active_sessions,
            max_tokens: self.max_tokens,
            sample_rate: self.sample_rate,
            placement: self
                .placement
                .as_deref()
                .filter(|_| access == Access::V2Only)
                .copied(),
        }
    }
}

struct Open {
    key: Key,
    session: u64,
    model_id: String,
    limit: Option<u64>,
}

struct Session {
    client: u64,
    model: Rc<str>,
    device: Device,
    opened: bool,
    closing: bool,
    current: Option<Key>,
    // A queued generation already has an identity, so Credit and Cancel can
    // target it even before an earlier prefill completes.
    generation: Option<Key>,
    queue: VecDeque<(Key, Mutation)>,
    snapshots: BTreeMap<u64, u64>,
}

enum Mutation {
    Prefill(InputChunk),
    Snapshot,
    Restore(u64),
    Generate,
    Close,
}

struct Coordinator {
    clients: BTreeMap<u64, Client>,
    disconnected: Vec<u64>,
    lanes: BTreeMap<Device, Lane>,
    retiring: Vec<JoinHandle<()>>,
    models: BTreeMap<Rc<str>, Model>,
    inspections: Inspections,
    sessions: BTreeMap<u64, Session>,
    max_sessions: usize,
    per_model: usize,
    prefix_sharing: PrefixSharing,
    last_session: u64,
    last_snapshot: u64,
    streams: BTreeMap<Key, Stream>,
}

impl Drop for Coordinator {
    fn drop(&mut self) {
        // Service has already closed the event receiver. Close every command
        // source before waiting for any native backend to finish teardown.
        for lane in self.lanes.values_mut() {
            drop(lane.sender.take());
        }
        let current = self
            .lanes
            .values_mut()
            .filter_map(|lane| lane.worker.take());
        for worker in current.chain(self.retiring.drain(..)) {
            // Worker::drop reports a panic as a lane failure. Joining must not
            // propagate that panic to unrelated devices or interrupt cleanup.
            let _ = worker.join();
        }
    }
}

// The two versions have different device reports and mutually hidden models.
// Share the registry, but account for commas and the payload ceiling per view.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Budget {
    bytes: usize,
    charged: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Inspections {
    v1: Budget,
    v2: Budget,
}

impl Inspections {
    fn visible(&mut self, access: Access) -> impl Iterator<Item = &mut Budget> {
        [(Version::V1, &mut self.v1), (Version::V2, &mut self.v2)]
            .into_iter()
            .filter_map(move |(version, budget)| access.allows(version).then_some(budget))
    }

    fn reserve(&mut self, access: Access, charge: usize, previous: usize) -> Result<(), Fault> {
        let mut next = *self;
        for budget in next.visible(access) {
            let separator = usize::from(previous == 0 && budget.charged != 0);
            budget.bytes = budget
                .bytes
                .checked_sub(previous)
                .and_then(|size| size.checked_add(charge))
                .and_then(|size| size.checked_add(separator))
                .filter(|&size| size <= wire::MAX_PAYLOAD)
                .ok_or(Fault::ResourceLimit)?;
            budget.charged += usize::from(previous == 0);
        }
        *self = next;
        Ok(())
    }

    fn refund(&mut self, model: &Model) {
        if model.charge != 0 {
            for budget in self.visible(model.access) {
                budget.charged -= 1;
                budget.bytes -= model.charge + usize::from(budget.charged != 0);
            }
        }
    }
}

fn baseline(config: &Config) -> io::Result<Inspections> {
    if let Some(route) = config.pair_route {
        let valid_pair = config.cuda_pair.is_some_and(|devices| {
            devices[0] != devices[1]
                && devices.iter().all(|d| {
                    matches!(d, Device::Cuda(_)) && config.limits.get(d).is_some_and(|n| *n > 0)
                })
        });
        if !valid_pair
            || !(1..=wire::MAX_TOKENS).contains(&route.max_tokens)
            || route.cut == Some(0)
            || config.prefix_sharing != PrefixSharing::Isolated
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid pair route",
            ));
        }
    }
    let mut devices: Vec<_> = config
        .limits
        .keys()
        .copied()
        .map(DeviceSummary::maximum)
        .collect();
    let budget = |devices: &[DeviceSummary]| {
        wire::encoded_len(&Inspection {
            models: &[],
            devices,
        })
        .map(|bytes| Budget { bytes, charged: 0 })
        .map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "configured devices exceed inspection capacity",
            )
        })
    };
    let v2 = budget(&devices)?;
    for device in &mut devices {
        device.telemetry = None;
    }
    Ok(Inspections {
        v1: budget(&devices)?,
        v2,
    })
}

fn pair_endpoints(private: bool) -> (&'static [&'static str], &'static [&'static str]) {
    if private {
        (
            &["tokens", "embeddings", "mel", "codes"],
            &["tokens", "logits", "codes", "pcm"],
        )
    } else {
        (
            &["tokens", "embeddings", "mel_block", "conditioned_tokens"],
            &["tokens", "logits", "conditioned_pcm"],
        )
    }
}

// Before opening assets, charge the largest paired sequence capability set
// and full-width counters. Use the wire encoder for escaping and hash widths.
fn pair_charge(
    model_id: &str,
    device: Device,
    continuation_device: Device,
    route: Option<PairRoute>,
) -> Result<usize, Fault> {
    let (inputs, outputs) = pair_endpoints(route.is_some());
    wire::encoded_len(&ModelSummary {
        model_id,
        device,
        inputs,
        outputs,
        resident_bytes: u64::MAX,
        active_sessions: usize::MAX,
        max_tokens: route.map_or(wire::MAX_TOKENS, |r| r.max_tokens),
        sample_rate: Some(u32::MAX),
        placement: route.is_none().then(|| ModelPlacement {
            continuation_device,
            stages: [device, continuation_device].map(|device| wire::StageSummary {
                device,
                start: usize::MAX,
                end: usize::MAX,
                weight_bytes: u64::MAX,
            }),
            config_sha256: [0; 32],
            asset_sha256: [0; 32],
        }),
    })
}

pub(crate) fn check_config(config: &Config) -> io::Result<()> {
    baseline(config).map(|_| ())
}

fn allocate(last: &mut u64) -> Result<u64, Fault> {
    *last = last.checked_add(1).ok_or(Fault::ResourceLimit)?;
    Ok(*last)
}

#[derive(Serialize)]
struct Empty {}

#[derive(Serialize)]
struct Snapshot {
    snapshot_id: u64,
}

fn ack(result: Result<Outcome, Fault>) -> Result<(), Fault> {
    match result? {
        Outcome::Ack => Ok(()),
        _ => Err(Fault::BackendFailure),
    }
}

impl Coordinator {
    fn new(config: &Config) -> io::Result<Self> {
        let inspections = baseline(config)?;
        let mut lanes = BTreeMap::new();
        let mut owner = 0;
        for (&device, &bytes) in &config.limits {
            let id =
                allocate(&mut owner).map_err(|_| io::Error::other("device owner IDs exhausted"))?;
            lanes.insert(
                device,
                Lane::new(id, bytes, Arc::clone(&config.kernel_cache)),
            );
        }
        if let Some([primary, secondary]) = config.cuda_pair {
            let invalid = || io::Error::other("invalid device pair");
            let member = lanes.remove(&secondary).ok_or_else(invalid)?;
            let lane = lanes.get_mut(&primary).ok_or_else(invalid)?;
            lane.continuation = Some(Continuation {
                device: secondary,
                route: config.pair_route,
                owner: member.owner,
                bytes: member.bytes,
                stats: member.stats,
                retire: None,
            });
        }
        Ok(Self {
            clients: BTreeMap::new(),
            disconnected: Vec::new(),
            lanes,
            retiring: Vec::new(),
            models: BTreeMap::new(),
            inspections,
            sessions: BTreeMap::new(),
            max_sessions: config.max_sessions,
            per_model: config.max_sessions_per_model,
            prefix_sharing: config.prefix_sharing,
            last_session: 0,
            last_snapshot: 0,
            streams: BTreeMap::new(),
        })
    }

    // False stops the event batch before any more work can be dispatched.
    fn handle(&mut self, event: Event) -> io::Result<bool> {
        match event {
            Event::Connected {
                client,
                writer,
                stream,
            } => {
                self.clients.insert(
                    client,
                    Client {
                        writer,
                        stream,
                        slots: 0,
                        blocked: VecDeque::new(),
                        requests: BTreeMap::new(),
                    },
                );
            }
            Event::Request { client, request } => self.accept(client, request),
            Event::Rejected { client, rejection } => {
                self.send(client, wire::error(rejection.header, rejection.code), false);
                if rejection.fatal {
                    self.disconnect(client, true);
                }
            }
            Event::Written { client } => self.return_slot(client),
            Event::Disconnected { client } => self.disconnect(client, false),
            Event::Completed(reply) => self.complete(reply),
            Event::LaneFailed(device) => self.lane_failed(device),
            Event::ListenerFailed(error) => return Err(error),
            Event::Shutdown => {
                for peer in self.clients.values() {
                    let _ = peer.stream.shutdown(Shutdown::Both);
                }
                return Ok(false);
            }
        }
        self.cleanup();
        Ok(true)
    }

    fn send(&mut self, client: u64, frame: Frame, reserved: bool) {
        let Some(peer) = self.clients.get_mut(&client) else {
            return;
        };
        if (!reserved && peer.slots >= WRITER_CAPACITY) || peer.writer.try_send(frame).is_err() {
            self.disconnect(client, false);
        } else if !reserved {
            peer.slots += 1;
        }
    }

    fn disconnect(&mut self, client: u64, flush: bool) {
        if let Some(peer) = self.clients.remove(&client) {
            // On a fatal protocol rejection the reader has stopped. Dropping
            // the sender lets the writer flush the final error before EOF.
            let _ = peer.stream.shutdown(if flush {
                Shutdown::Read
            } else {
                Shutdown::Both
            });
            self.disconnected.push(client);
        }
    }

    fn cleanup(&mut self) {
        // A failed worker can still be posting into the bounded event queue.
        // Never wait for it while this thread is responsible for draining it.
        for worker in self.retiring.extract_if(.., |worker| worker.is_finished()) {
            let _ = worker.join();
        }
        // Writer failure may occur in the middle of settling a reply. Finish
        // that transition before scheduling any re-entrant session teardown.
        while let Some(client) = self.disconnected.pop() {
            let owned: Vec<_> = self
                .sessions
                .iter()
                .filter_map(|(&id, session)| {
                    (session.client == client && !session.closing).then_some(id)
                })
                .collect();
            for session in owned {
                if !self.sessions[&session].opened {
                    self.withdraw_open(session);
                    continue;
                }
                let key = Key {
                    client: 0,
                    request: session,
                };
                self.close(session, key);
            }
            // A queued source hasn't reached the device. Don't accumulate its
            // path and ID across connection churn. A started load (Poll), a
            // load with dependent opens, and every published model survive.
            for lane in self.lanes.values_mut() {
                lane.controls.retain(|job| {
                    if let Kind::Load(name, _) = &job.ticket.kind
                        && matches!(job.action, Action::Load { .. })
                        && !self.clients.contains_key(&job.ticket.key.client)
                        && self.models[name].reserved == 0
                    {
                        if let Some(model) = self.models.remove(name) {
                            self.inspections.refund(&model);
                        }
                        return false;
                    }
                    true
                });
            }
        }
    }

    fn withdraw_open(&mut self, id: u64) {
        let session = &self.sessions[&id];
        let mut source = None;
        if let Some(lane) = self.lanes.get_mut(&session.device) {
            if lane
                .flight
                .as_ref()
                .is_some_and(|ticket| ticket.session == id)
            {
                // A late success needs a real lane close, not just a refund.
                return;
            }
            lane.controls.retain(|job| {
                if job.ticket.session != id {
                    return true;
                }
                if let Kind::Fork { source: parent } = job.ticket.kind {
                    source = Some(parent);
                }
                false
            });
        }
        if let Some(model) = self.models.get_mut(&session.model) {
            model.opening.retain(|open| open.session != id);
        }
        self.remove_session(id);
        if let Some(source) = source {
            // No reply will arrive to release the source's queued close.
            self.session_done(source);
        }
    }

    fn header(&self, key: Key) -> Option<Header> {
        Some(self.clients.get(&key.client)?.requests.get(&key.request)?.0)
    }

    fn bind(&mut self, key: Key, device: Device) {
        if let Some((_, lane)) = self
            .clients
            .get_mut(&key.client)
            .and_then(|c| c.requests.get_mut(&key.request))
        {
            *lane = Some(device);
        }
    }

    fn terminal(&mut self, key: Key, result: Result<&impl Serialize, Fault>, opened: Option<u64>) {
        let Some((mut header, _)) = self
            .clients
            .get_mut(&key.client)
            .and_then(|peer| peer.requests.remove(&key.request))
        else {
            return;
        };
        if let Some(id) = opened {
            header.session_id = id;
        }
        let frame = result
            .and_then(|body| wire::success(header, body))
            .unwrap_or_else(|fault| wire::error(header, fault));
        self.send(key.client, frame, false);
    }

    fn finish(&mut self, key: Key, result: Result<(), Fault>) {
        self.terminal(key, result.map(|()| &Empty {}), None);
    }

    fn accept(&mut self, client: u64, request: Request) {
        let Some(peer) = self.clients.get_mut(&client) else {
            return;
        };
        let Request { header, body } = request;
        // Even if every active generation is out of credit, the client must
        // be able to restart or retire one without exceeding MAX_ACTIVE.
        let limit = match body {
            Op::Credit { .. } | Op::Cancel { .. } | Op::Close => MAX_ACTIVE,
            _ => MAX_ACTIVE - 1,
        };
        if peer.requests.len() >= limit {
            self.send(client, wire::error(header, Fault::ResourceLimit), false);
            return;
        }
        // The transport owns in-flight uniqueness through the terminal write.
        // Inspect never leaves the coordinator, so needs no pending route.
        if matches!(body, Op::Inspect) {
            let frame = self
                .inspect(header)
                .unwrap_or_else(|fault| wire::error(header, fault));
            self.send(client, frame, false);
            return;
        }
        let key = Key {
            client,
            request: header.request_id,
        };
        peer.requests.insert(key.request, (header, None));
        let result = match body {
            Op::Load {
                model_id,
                source,
                device,
            } => self.load(key, header.version, device, model_id, source),
            Op::Unload { model_id } => self.unload(key, model_id),
            Op::Open {
                model_id,
                max_tokens,
            } => self.open(key, model_id, max_tokens),
            Op::Credit { grants } => {
                let result = self.credit(key.client, &grants);
                self.finish(key, result);
                Ok(())
            }
            Op::Cancel { request_id } => self.cancel(key, request_id),
            Op::Fork { snapshot_id } => self.fork(key, header.session_id, snapshot_id),
            op => self.mutate(key, header.session_id, op),
        };
        if let Err(error) = result {
            self.finish(key, Err(error));
        }
    }

    fn enqueue(&mut self, device: Device, key: Key, session: u64, kind: Kind, action: Action) {
        if let Some(lane) = self.lanes.get_mut(&device) {
            lane.queue(Control::new(Ticket { key, session, kind }, action));
        }
    }

    fn load(
        &mut self,
        key: Key,
        version: Version,
        device: Device,
        model_id: String,
        source: LoadSource,
    ) -> Result<(), Fault> {
        let lane = self.lanes.get(&device).ok_or(Fault::Unsupported)?;
        let (access, route) = match (&lane.continuation, source.placement, version) {
            (None, None, _) => (Access::Public, None),
            (Some(member), None, Version::V1) => {
                let route = member.route.ok_or(Fault::Unsupported)?;
                if source.companion_config.is_some() && source.companion.is_none() {
                    return Err(Fault::InvalidRequest);
                }
                if source.kv_precision.unwrap_or_default() != KvPrecision::F32
                    || source.free_vram_reserve_bytes.is_some()
                {
                    return Err(Fault::Unsupported);
                }
                (Access::PrivateV1, Some(route))
            }
            (Some(member), Some(placement), Version::V2)
                if placement.continuation_device == member.device =>
            {
                if !(1..=wire::MAX_TOKENS).contains(&placement.max_tokens)
                    || source.companion.is_some()
                    || source.companion_config.is_some()
                    || source.repack_int8.is_some()
                    || source.kv_precision.unwrap_or_default() != KvPrecision::F32
                {
                    return Err(Fault::InvalidRequest);
                }
                (Access::V2Only, None)
            }
            (_, Some(_), Version::V1) => return Err(Fault::UnsupportedVersion),
            _ => return Err(Fault::Unsupported),
        };
        if lane.failed {
            return Err(Fault::BackendFailure);
        }
        if self.models.contains_key(model_id.as_str()) {
            return Err(Fault::AlreadyExists);
        }
        let charge = if let Some(member) = &lane.continuation {
            let charge = pair_charge(&model_id, device, member.device, route)?;
            self.inspections.reserve(access, charge, 0)?;
            charge
        } else {
            0
        };
        let name: Rc<str> = Rc::from(model_id.as_str());
        self.bind(key, device);
        self.models.insert(
            Rc::clone(&name),
            Model {
                device,
                access,
                info: None,
                charge,
                reserved: 0,
                active: 0,
                opening: VecDeque::new(),
                unloading: false,
            },
        );
        self.enqueue(
            device,
            key,
            0,
            Kind::Load(name, version),
            Action::Load {
                model_id,
                source,
                route,
            },
        );
        Ok(())
    }

    fn lookup(&self, key: Key, id: &str) -> Result<(&Rc<str>, &Model), Fault> {
        self.models
            .get_key_value(id)
            .filter(|(_, model)| {
                self.header(key)
                    .is_some_and(|header| model.access.allows(header.version))
            })
            .ok_or(Fault::NotFound)
    }

    fn unload(&mut self, key: Key, model_id: String) -> Result<(), Fault> {
        let (name, model) = self.lookup(key, &model_id)?;
        if model.info.is_none() || model.unloading || model.reserved != 0 {
            return Err(Fault::Busy);
        }
        let device = model.device;
        let name = Rc::clone(name);
        if let Some(model) = self.models.get_mut(&name) {
            model.unloading = true;
        }
        self.bind(key, device);
        self.enqueue(device, key, 0, Kind::Unload(name), Action::Unload(model_id));
        Ok(())
    }

    fn publish(&mut self, version: Version, name: &Rc<str>, info: Info) -> Result<(), Fault> {
        let model = self.models.get_mut(name).ok_or(Fault::NotFound)?;
        let mut access = model.access;
        if let Some(member) = &self.lanes[&model.device].continuation {
            info.paired_access(access, member)?;
        } else if info.inputs.contains(&"mel_block")
            || info.inputs.contains(&"conditioned_tokens")
            || info.outputs.contains(&"conditioned_pcm")
        {
            access = Access::V2Only;
        }
        if !access.allows(version) {
            return Err(Fault::Unsupported);
        }
        let charge = wire::encoded_len(&info.summary(name, model.device, usize::MAX, access))?;
        self.inspections.reserve(access, charge, model.charge)?;
        model.info = Some(info);
        model.access = access;
        model.charge = charge;
        Ok(())
    }

    fn remove_model(&mut self, name: &Rc<str>) {
        let Some(model) = self.unpublish(name) else {
            return;
        };
        for open in model.opening {
            self.sessions.remove(&open.session);
            self.finish(open.key, Err(Fault::NotFound));
        }
    }

    fn loaded(
        &mut self,
        device: Device,
        key: Key,
        name: &Rc<str>,
        version: Version,
        result: Result<Outcome, Fault>,
    ) {
        let info = match result {
            Ok(Outcome::Loaded {
                inputs,
                outputs,
                max_tokens,
                sample_rate,
                resident_bytes,
                placement,
            }) => Info {
                inputs,
                outputs,
                max_tokens,
                sample_rate,
                resident_bytes,
                placement,
            },
            other => {
                self.finish(key, Err(other.err().unwrap_or(Fault::BackendFailure)));
                self.remove_model(name);
                return;
            }
        };
        let matches_lane = match (&self.lanes[&device].continuation, &info.placement) {
            (None, None) => true,
            (Some(member), Some(placement)) => {
                let [first, second] = placement.stages;
                placement.continuation_device == member.device
                    && first.device == device
                    && second.device == member.device
                    && first.start == 0
                    && first.end > 0
                    && first.end == second.start
                    && second.start < second.end
                    && first.weight_bytes > 0
                    && second.weight_bytes > 0
                    && first
                        .weight_bytes
                        .checked_add(second.weight_bytes)
                        .is_some_and(|weights| weights <= info.resident_bytes)
            }
            _ => false,
        };
        if !matches_lane {
            self.lane_failed(device);
            return;
        }
        if let Err(error) = self.publish(version, name, info) {
            let cleanup = Key {
                client: 0,
                request: self.lanes[&device].owner,
            };
            self.enqueue(
                device,
                cleanup,
                0,
                Kind::Reject(Rc::clone(name), key, error),
                Action::Unload(name.to_string()),
            );
            return;
        }
        self.finish(key, Ok(()));
        if let Some(model) = self.models.get_mut(name) {
            for open in std::mem::take(&mut model.opening) {
                self.start_open(open);
            }
        }
    }

    fn reserve_session(&mut self, key: Key, model_id: &str) -> Result<u64, Fault> {
        let (name, model) = self.lookup(key, model_id)?;
        if model.unloading {
            return Err(Fault::Busy);
        }
        if self.sessions.len() >= self.max_sessions || model.reserved >= self.per_model {
            return Err(Fault::ResourceLimit);
        }
        let name = Rc::clone(name);
        let device = model.device;
        let id = allocate(&mut self.last_session)?;
        let model = self.models.get_mut(&name).ok_or(Fault::NotFound)?;
        // The routing record *is* the global reservation, from admission until
        // failed open or close acknowledgement (including disconnected opens).
        model.reserved += 1;
        self.sessions.insert(
            id,
            Session {
                client: key.client,
                model: name,
                device,
                opened: false,
                closing: false,
                current: Some(key),
                generation: None,
                queue: VecDeque::new(),
                snapshots: BTreeMap::new(),
            },
        );
        self.bind(key, device);
        Ok(id)
    }

    fn open(&mut self, key: Key, model_id: String, limit: Option<u64>) -> Result<(), Fault> {
        let session = self.reserve_session(key, &model_id)?;
        let open = Open {
            key,
            session,
            model_id,
            limit,
        };
        if let Some(model) = self.models.get_mut(open.model_id.as_str())
            && model.info.is_none()
        {
            model.opening.push_back(open);
        } else {
            self.start_open(open);
        }
        Ok(())
    }

    fn fork(&mut self, key: Key, source: u64, snapshot_id: Option<u64>) -> Result<(), Fault> {
        let parent = self
            .sessions
            .get(&source)
            .filter(|session| session.opened && session.client == key.client)
            .ok_or(Fault::NotFound)?;
        if parent.closing
            || parent.current.is_some()
            || parent.generation.is_some()
            || !parent.queue.is_empty()
        {
            return Err(Fault::Busy);
        }
        let snapshot = snapshot_id
            .map(|id| parent.snapshots.get(&id).copied().ok_or(Fault::NotFound))
            .transpose()?;
        let model = Rc::clone(&parent.model);
        let device = parent.device;
        let child = self.reserve_session(key, &model)?;
        // The ticket addresses the destination, but later source mutations
        // must wait for the same reply, including a priority close.
        if let Some(parent) = self.sessions.get_mut(&source) {
            parent.current = Some(key);
        }
        self.enqueue(
            device,
            key,
            child,
            Kind::Fork { source },
            Action::Fork { source, snapshot },
        );
        Ok(())
    }

    fn start_open(&mut self, open: Open) {
        let Open {
            key,
            session,
            model_id,
            limit,
        } = open;
        let route = &self.sessions[&session];
        let model = &self.models[&route.model];
        let Some(info) = &model.info else {
            return;
        };
        // An Open queued behind Load reserved its slot before capabilities were known.
        if self
            .header(key)
            .is_none_or(|header| !model.access.allows(header.version))
        {
            self.remove_session(session);
            self.finish(key, Err(Fault::NotFound));
            return;
        }
        let max_tokens = limit.unwrap_or(info.max_tokens);
        if max_tokens == 0 || max_tokens > info.max_tokens {
            self.remove_session(session);
            self.finish(
                key,
                Err(if max_tokens == 0 {
                    Fault::InvalidRequest
                } else {
                    Fault::ResourceLimit
                }),
            );
            return;
        }
        let action = Action::Open {
            model_id,
            max_tokens,
            sharing: if info.placement.is_some() {
                PrefixSharing::Isolated
            } else {
                self.prefix_sharing
            },
        };
        self.enqueue(route.device, key, session, Kind::Open, action);
    }

    fn opened(&mut self, key: Key, session: u64, result: Result<(), Fault>) {
        if let Err(error) = result {
            self.remove_session(session);
            self.finish(key, Err(error));
            return;
        }
        if let Some(route) = self.sessions.get_mut(&session)
            && let Some(model) = self.models.get_mut(&route.model)
        {
            route.opened = true;
            route.current = None;
            model.active += 1;
        }
        if self.clients.contains_key(&key.client) {
            self.terminal(key, Ok(&Empty {}), Some(session));
        } else {
            self.close(
                session,
                Key {
                    client: 0,
                    request: session,
                },
            );
        }
    }

    fn remove_session(&mut self, session: u64) {
        if let Some(route) = self.sessions.remove(&session)
            && let Some(model) = self.models.get_mut(&route.model)
        {
            model.reserved -= 1;
            model.active -= usize::from(route.opened);
        }
    }

    fn mutate(&mut self, key: Key, id: u64, op: Op) -> Result<(), Fault> {
        let session = self
            .sessions
            .get_mut(&id)
            .filter(|session| session.opened && session.client == key.client && !session.closing)
            .ok_or(Fault::NotFound)?;
        let device = session.device;
        if matches!(op, Op::Close) {
            self.bind(key, device);
            self.close(id, key);
            return Ok(());
        }
        if session.generation.is_some() {
            return Err(Fault::Busy);
        }
        let mutation = match op {
            Op::Generate {
                params,
                priority,
                credits,
            } => {
                session.generation = Some(key);
                self.streams
                    .insert(key, Stream::new(device, id, priority, credits, params));
                Mutation::Generate
            }
            Op::Prefill(input) => Mutation::Prefill(input),
            Op::Snapshot => Mutation::Snapshot,
            Op::Restore { snapshot_id } => Mutation::Restore(snapshot_id),
            _ => return Err(Fault::InvalidRequest),
        };
        session.queue.push_back((key, mutation));
        self.bind(key, device);
        self.start_next(id);
        Ok(())
    }

    fn close(&mut self, id: u64, key: Key) {
        let Some(session) = self.sessions.get_mut(&id) else {
            return;
        };
        session.closing = true;
        if key.client == 0 {
            session.queue.clear();
        }
        session.queue.push_back((key, Mutation::Close));
        let device = session.device;
        let current = session.current;
        if let Some(target) = session.generation {
            self.stop_for_close(target);
        }
        // Pending prefill has no visible partial result. Do not let a queued
        // poll commit it after close; retire it on the lane first.
        if let Some(target) = current
            && let Some(lane) = self.lanes.get_mut(&device)
            && let Some(index) = lane.controls.iter().position(|job| {
                job.ticket.key == target && matches!(job.ticket.kind, Kind::Prefill)
            })
            && let Some(job) = lane.controls.remove(index)
        {
            if matches!(job.action, Action::Poll) {
                self.enqueue(device, target, id, Kind::StopPrefill, Action::Cancel);
            } else {
                self.finish(target, Err(Fault::Cancelled));
                self.session_done(id);
            }
        }
        self.start_next(id);
    }

    fn session_done(&mut self, id: u64) {
        if let Some(session) = self.sessions.get_mut(&id) {
            session.current = None;
        }
        self.start_next(id);
    }

    fn start_next(&mut self, id: u64) {
        while let Some(session) = self.sessions.get_mut(&id) {
            if session.current.is_some() {
                return;
            }
            let Some((key, mutation)) = session.queue.pop_front() else {
                return;
            };
            let device = session.device;
            let job = match mutation {
                Mutation::Generate => {
                    session.current = Some(key);
                    self.activate(key);
                    return;
                }
                Mutation::Prefill(_) if session.closing => Err(Fault::Cancelled),
                Mutation::Prefill(input) => Ok((Kind::Prefill, Action::Prefill(input))),
                Mutation::Snapshot if session.snapshots.len() >= MAX_SNAPSHOTS => {
                    Err(Fault::ResourceLimit)
                }
                Mutation::Snapshot => allocate(&mut self.last_snapshot)
                    .map(|wire| (Kind::Snapshot(wire), Action::Snapshot)),
                Mutation::Restore(wire) => session
                    .snapshots
                    .get(&wire)
                    .map(|&core| (Kind::Restore, Action::Restore(core)))
                    .ok_or(Fault::NotFound),
                Mutation::Close => Ok((Kind::Close, Action::Close)),
            };
            match job {
                Ok((kind, action)) => {
                    session.current = Some(key);
                    self.enqueue(device, key, id, kind, action);
                    return;
                }
                Err(error) => self.finish(key, Err(error)),
            }
        }
    }

    fn complete(&mut self, reply: Reply) {
        let device = reply.device;
        let Some(lane) = self.lanes.get_mut(&device) else {
            return;
        };
        let Some(ticket) = lane.flight.take() else {
            return;
        };
        if !lane.record(&ticket, &reply) {
            self.lane_failed(device);
            return;
        }
        let Reply { key, result, .. } = reply;
        let unfinished = matches!(
            result,
            Ok(Outcome::Yielded | Outcome::Pending | Outcome::WaitingForStage)
        );
        if matches!(ticket.kind, Kind::Load(..)) {
            lane.loading = unfinished;
        }
        let session = ticket.session;
        if unfinished && matches!(ticket.kind, Kind::Load(..) | Kind::Prefill) {
            if matches!(ticket.kind, Kind::Prefill) && self.sessions[&session].closing {
                self.enqueue(device, key, session, Kind::StopPrefill, Action::Cancel);
            } else {
                lane.queue(Control::resume(ticket, &result));
            }
            return;
        }
        match ticket.kind {
            Kind::Retire => {
                if ack(result).is_err() {
                    self.lane_failed(device);
                }
            }
            Kind::Load(name, version) => self.loaded(device, key, &name, version, result),
            Kind::Reject(name, original, error) => {
                if ack(result).is_err() {
                    self.lane_failed(device);
                    return;
                }
                self.finish(original, Err(error));
                self.remove_model(&name);
            }
            Kind::Unload(name) => {
                let result = ack(result);
                if result.is_ok() {
                    self.remove_model(&name);
                } else if let Some(model) = self.models.get_mut(&name) {
                    model.unloading = false;
                }
                self.finish(key, result);
            }
            Kind::Open => self.opened(key, session, ack(result)),
            Kind::Fork { source } => {
                self.opened(key, session, ack(result));
                self.session_done(source);
            }
            Kind::Generate => self.generated(key, result),
            Kind::Decode(members) => {
                if let Ok(Outcome::Decode(rows)) = result
                    && self.valid_decode(device, &members, &rows)
                {
                    self.decoded(members, rows);
                } else {
                    self.lane_failed(device);
                }
            }
            Kind::Cancel => self.end_stream(key, ack(result), true),
            Kind::Close => {
                self.remove_session(session);
                self.finish(key, ack(result));
            }
            Kind::Snapshot(snapshot_id) => self.snapshot(key, session, snapshot_id, result),
            Kind::Prefill | Kind::StopPrefill | Kind::Restore => {
                let status = match ticket.kind {
                    Kind::Prefill => result.and_then(|outcome| match outcome {
                        Outcome::Step(SessionStep::Prefilled) => Ok(()),
                        _ => Err(Fault::BackendFailure),
                    }),
                    Kind::StopPrefill => ack(result).and(Err(Fault::Cancelled)),
                    _ => ack(result),
                };
                self.finish(key, status);
                self.session_done(session);
            }
        }
    }

    fn snapshot(
        &mut self,
        key: Key,
        session: u64,
        snapshot_id: u64,
        result: Result<Outcome, Fault>,
    ) {
        match result {
            Ok(Outcome::Snapshot(core)) => {
                if let Some(route) = self.sessions.get_mut(&session) {
                    route.snapshots.insert(snapshot_id, core);
                }
                self.terminal(key, Ok(&Snapshot { snapshot_id }), None);
            }
            other => self.finish(key, Err(other.err().unwrap_or(Fault::BackendFailure))),
        }
        self.session_done(session);
    }

    fn unpublish(&mut self, name: &Rc<str>) -> Option<Model> {
        let model = self.models.remove(name)?;
        self.inspections.refund(&model);
        Some(model)
    }

    fn lane_failed(&mut self, device: Device) {
        let Some(lane) = self.lanes.get_mut(&device) else {
            return;
        };
        if let Some(worker) = lane.worker.take() {
            self.retiring.push(worker);
        }
        let mut failed = Lane::new(lane.owner, lane.bytes, Arc::clone(&lane.kernel_cache));
        failed.failed = true;
        // Preserve the last joint report, but reset lost single-device
        // counters with the rest of the lane as in the legacy protocol.
        if lane.continuation.is_some() {
            failed.continuation = lane.continuation.take();
            failed.stats = lane.stats;
        }
        *lane = failed;
        self.streams.retain(|key, stream| {
            if stream.device != device {
                return true;
            }
            if stream.reserved()
                && let Some(client) = self.clients.get_mut(&key.client)
            {
                client.slots -= 1;
            }
            false
        });
        for peer in self.clients.values_mut() {
            peer.blocked.retain(|key| self.streams.contains_key(key));
            peer.resume(&mut self.streams, &mut self.lanes);
        }
        self.sessions.retain(|_, session| session.device != device);
        let lost: Vec<_> = self
            .models
            .iter()
            .filter(|(_, model)| model.device == device)
            .map(|(name, _)| Rc::clone(name))
            .collect();
        for name in lost {
            drop(self.unpublish(&name));
        }
        let failed: Vec<_> = self
            .clients
            .iter()
            .flat_map(|(&client, peer)| {
                peer.requests
                    .iter()
                    .filter_map(move |(&request, &(_, route))| {
                        (route == Some(device)).then_some(Key { client, request })
                    })
            })
            .collect();
        for key in failed {
            self.finish(key, Err(Fault::BackendFailure));
        }
    }

    fn inspect(&self, header: Header) -> Result<Frame, Fault> {
        // Registry publication and lane replies are serialized here. Snapshot
        // this point in receive order without polling or pausing any device.
        let v2 = header.version == Version::V2;
        let budget = if v2 {
            self.inspections.v2
        } else {
            self.inspections.v1
        };
        let mut models = Vec::with_capacity(budget.charged);
        models.extend(self.models.iter().filter_map(|(name, model)| {
            model
                .info
                .as_ref()
                .filter(|_| model.access.allows(header.version))
                .map(|info| info.summary(name, model.device, model.active, model.access))
        }));
        let mut devices = Vec::with_capacity(self.lanes.len());
        for (&device, lane) in &self.lanes {
            let summary = |device, limit_bytes, stats: Stats| DeviceSummary {
                device,
                resident_bytes: stats.resident_bytes,
                peak_bytes: stats.peak_bytes,
                adapter: stats.adapter,
                telemetry: v2.then(|| {
                    wire::Telemetry::new(limit_bytes, !lane.failed, stats.report, stats.dispatches)
                }),
            };
            devices.push(summary(device, lane.bytes, lane.stats));
            if let Some(member) = &lane.continuation {
                devices.push(summary(member.device, member.bytes, member.stats));
            }
        }
        if devices.len() != self.lanes.len() {
            devices.sort_unstable_by_key(|summary| summary.device);
        }
        wire::success(
            header,
            &Inspection {
                models: &models,
                devices: &devices,
            },
        )
    }
}

struct Channels {
    rx: Receiver<Event>,
    events: SyncSender<Event>,
}

impl Channels {
    fn receive(&self, wake: Option<Instant>) -> Result<Event, RecvTimeoutError> {
        if let Some(at) = wake {
            self.rx
                .recv_timeout(at.saturating_duration_since(Instant::now()))
        } else {
            self.rx.recv().map_err(|_| RecvTimeoutError::Disconnected)
        }
    }
}

struct Service {
    // Fields drop in declaration order, including on early errors and unwinds.
    // Release blocked event producers before the host joins its device workers.
    channels: Channels,
    host: Coordinator,
}

pub(crate) fn run(
    config: Config,
    rx: Receiver<Event>,
    events: SyncSender<Event>,
) -> io::Result<()> {
    let host = Coordinator::new(&config)?;
    drop(config);
    serve(Service {
        channels: Channels { rx, events },
        host,
    })
}

fn serve(mut service: Service) -> io::Result<()> {
    let Service { channels, host } = &mut service;
    let devices: Vec<_> = host.lanes.keys().copied().collect();
    let mut wake = None;
    loop {
        let first = match channels.receive(wake) {
            Ok(event) => Some(event),
            Err(RecvTimeoutError::Disconnected) => return Ok(()),
            Err(RecvTimeoutError::Timeout) => None,
        };
        // Drain controls already waiting at this yield without allowing a
        // producer to starve eligible lane work with an unbounded batch.
        for event in first.into_iter().chain(channels.rx.try_iter()).take(BATCH) {
            if !host.handle(event)? {
                return Ok(());
            }
        }
        let now = Instant::now();
        wake = None;
        for &device in &devices {
            if let Some(work) = host.next_work(device, now, &mut wake)
                && let Some(lane) = host.lanes.get_mut(&device)
                && lane.send(device, work, &channels.events).is_err()
            {
                host.lane_failed(device);
                host.cleanup();
                wake = Some(now);
            }
        }
    }
}
