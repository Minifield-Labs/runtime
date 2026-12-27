//! Single owner of routing, admission and publication. Only owned commands cross
//! a device boundary. In particular, a Pending reply never blocks this loop.

mod scheduler;
#[cfg(test)]
mod tests;

use crate::{
    api::{Action, Config, Event, Key, Outcome, Reply, Stats, WRITER_CAPACITY, Work},
    lane,
    wire::{
        self, Device, DeviceSummary, Fault, Frame, Header, Inspection, ModelSummary, Op, Priority,
        Request,
    },
};
use minifield_executor_core::session::{InputChunk, SessionStep};
use scheduler::{Control, LastTurn, Ready, Stream};
use serde::Serialize;
use std::{
    collections::{BTreeMap, VecDeque},
    io,
    net::Shutdown,
    os::unix::net::UnixStream,
    path::PathBuf,
    rc::Rc,
    sync::mpsc::{Receiver, RecvTimeoutError, SyncSender},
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

struct Lane {
    owner: u64,
    bytes: u64,
    sender: Option<SyncSender<Work>>,
    failed: bool,
    flight: Option<Ticket>,
    urgent: VecDeque<Control>,
    controls: VecDeque<Control>,
    ready: Ready,
    last: LastTurn,
    loading: bool,
    stats: Option<Stats>,
}

impl Lane {
    fn new(owner: u64, bytes: u64) -> Self {
        Self {
            owner,
            bytes,
            sender: None,
            failed: false,
            flight: None,
            urgent: VecDeque::new(),
            controls: VecDeque::new(),
            ready: Ready::default(),
            last: LastTurn::Stream,
            loading: false,
            stats: None,
        }
    }

    fn send(&mut self, device: Device, work: Work, events: &SyncSender<Event>) -> io::Result<()> {
        let sender = match &mut self.sender {
            Some(sender) => sender,
            slot @ None => {
                slot.insert(lane::spawn(device, self.owner, self.bytes, events.clone())?)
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
    Load(Rc<str>),
    Reject(Rc<str>, Key),
    Unload(Rc<str>),
    Open,
    Prefill,
    StopPrefill,
    Snapshot(u64),
    Restore,
    Generate,
    Cancel,
    Close,
    Report,
}

struct Model {
    device: Device,
    // Absent until the real loaded capabilities fit an entire inspection.
    info: Option<Info>,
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
    charge: usize,
}

impl Info {
    fn summary<'a>(
        &'a self,
        model_id: &'a str,
        device: Device,
        active_sessions: usize,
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

struct Barrier {
    key: Key,
    reports: Option<usize>,
    error: Option<Fault>,
}

struct Coordinator {
    clients: BTreeMap<u64, Client>,
    disconnected: Vec<u64>,
    lanes: BTreeMap<Device, Lane>,
    models: BTreeMap<Rc<str>, Model>,
    published: usize,
    inspect_bytes: usize,
    sessions: BTreeMap<u64, Session>,
    max_sessions: usize,
    per_model: usize,
    last_session: u64,
    last_snapshot: u64,
    streams: BTreeMap<Key, Stream>,
    barrier: Option<Barrier>,
    deferred: VecDeque<(Key, Op)>,
}

fn baseline(config: &Config) -> io::Result<usize> {
    let devices: Vec<_> = config
        .limits
        .keys()
        .copied()
        .map(DeviceSummary::maximum)
        .collect();
    wire::encoded_len(&Inspection {
        models: &[],
        devices: &devices,
    })
    .map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "configured devices exceed inspection capacity",
        )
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
        let inspect_bytes = baseline(config)?;
        let mut lanes = BTreeMap::new();
        let mut owner = 0;
        for (&device, &bytes) in &config.limits {
            let id =
                allocate(&mut owner).map_err(|_| io::Error::other("device owner IDs exhausted"))?;
            lanes.insert(device, Lane::new(id, bytes));
        }
        Ok(Self {
            clients: BTreeMap::new(),
            disconnected: Vec::new(),
            lanes,
            models: BTreeMap::new(),
            published: 0,
            inspect_bytes,
            sessions: BTreeMap::new(),
            max_sessions: config.max_sessions,
            per_model: config.max_sessions_per_model,
            last_session: 0,
            last_snapshot: 0,
            streams: BTreeMap::new(),
            barrier: None,
            deferred: VecDeque::new(),
        })
    }

    fn handle(&mut self, event: Event) -> io::Result<()> {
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
        }
        self.cleanup();
        Ok(())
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
        // Writer failure may occur in the middle of settling a reply. Finish
        // that transition before scheduling any re-entrant session teardown.
        while let Some(client) = self.disconnected.pop() {
            self.deferred.retain(|(key, _)| key.client != client);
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
                if self
                    .barrier
                    .as_ref()
                    .is_some_and(|cut| cut.reports.is_some())
                {
                    self.deferred.push_back((key, Op::Close));
                } else {
                    self.close(session, key);
                }
            }
            // A queued source hasn't reached the device. Don't accumulate its
            // path and ID across connection churn. A started load (Poll), a
            // load with dependent opens, and every published model survive.
            for lane in self.lanes.values_mut() {
                lane.controls.retain(|job| {
                    if let Kind::Load(name) = &job.ticket.kind
                        && matches!(job.action, Action::Load { .. })
                        && !self.clients.contains_key(&job.ticket.key.client)
                        && self.models[name].active == 0
                    {
                        self.models.remove(name);
                        return false;
                    }
                    true
                });
            }
        }
    }

    fn withdraw_open(&mut self, id: u64) {
        let session = &self.sessions[&id];
        if let Some(lane) = self.lanes.get_mut(&session.device) {
            if lane
                .flight
                .as_ref()
                .is_some_and(|ticket| ticket.session == id)
            {
                // A late success needs a real lane close, not just a refund.
                return;
            }
            lane.controls.retain(|job| job.ticket.session != id);
        }
        if let Some(model) = self.models.get_mut(&session.model) {
            model.opening.retain(|open| open.session != id);
        }
        self.remove_session(id);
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
        // The socket reader owns lifetime uniqueness (including rejected IDs).
        let key = Key {
            client,
            request: header.request_id,
        };
        peer.requests.insert(key.request, (header, None));
        // Existing streams' controls need no registry mutation. Never bypass a
        // prerequisite request (e.g. a Generate waiting behind this same cut).
        let immediate = matches!(body, Op::Cancel { .. } | Op::Credit { .. })
            && !self
                .deferred
                .iter()
                .any(|(queued, _)| queued.client == client);
        if (self.barrier.is_some() || !self.deferred.is_empty()) && !immediate {
            // Do not run another poll past an ordered stop while an earlier
            // control/barrier still owns the right to mutate the registry.
            let target = match &body {
                Op::Cancel { request_id } => Some(Key {
                    client,
                    request: *request_id,
                }),
                Op::Close => self
                    .sessions
                    .get(&header.session_id)
                    .filter(|session| session.client == client)
                    .and_then(|session| session.generation),
                _ => None,
            };
            if let Some(target) = target {
                self.hold(target);
            }
            self.deferred.push_back((key, body));
        } else {
            self.submit(key, body);
        }
    }

    fn submit(&mut self, key: Key, body: Op) {
        if key.client == 0 {
            self.close(key.request, key);
            return;
        }
        let Some(header) = self.header(key) else {
            return;
        };
        let result = match body {
            Op::Load {
                model_id,
                path,
                device,
            } => self.load(key, device, model_id, path),
            Op::Unload { model_id } => self.unload(key, model_id),
            Op::Open {
                model_id,
                max_tokens,
            } => self.open(key, model_id, max_tokens),
            Op::Inspect => {
                self.barrier = Some(Barrier {
                    key,
                    reports: None,
                    error: None,
                });
                Ok(())
            }
            Op::Credit { grants } => {
                let result = self.credit(key.client, &grants);
                self.finish(key, result);
                Ok(())
            }
            Op::Cancel { request_id } => self.cancel(key, request_id),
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
        device: Device,
        model_id: String,
        path: PathBuf,
    ) -> Result<(), Fault> {
        let lane = self.lanes.get(&device).ok_or(Fault::Unsupported)?;
        if lane.failed {
            return Err(Fault::BackendFailure);
        }
        if self.models.contains_key(model_id.as_str()) {
            return Err(Fault::AlreadyExists);
        }
        let name: Rc<str> = Rc::from(model_id.as_str());
        self.bind(key, device);
        self.models.insert(
            Rc::clone(&name),
            Model {
                device,
                info: None,
                active: 0,
                opening: VecDeque::new(),
                unloading: false,
            },
        );
        self.enqueue(
            device,
            key,
            0,
            Kind::Load(name),
            Action::Load { model_id, path },
        );
        Ok(())
    }

    fn unload(&mut self, key: Key, model_id: String) -> Result<(), Fault> {
        let (name, model) = self
            .models
            .get_key_value(model_id.as_str())
            .ok_or(Fault::NotFound)?;
        if model.info.is_none() || model.unloading || model.active != 0 {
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

    fn publish(&mut self, device: Device, name: &Rc<str>, mut info: Info) -> Result<(), Fault> {
        info.charge = wire::encoded_len(&info.summary(name, device, usize::MAX))?;
        let total = self
            .inspect_bytes
            .checked_add(info.charge)
            .and_then(|size| size.checked_add(usize::from(self.published != 0)))
            .filter(|&size| size <= wire::MAX_PAYLOAD)
            .ok_or(Fault::ResourceLimit)?;
        // The coordinator serializes this check and the publication even when
        // loads on two devices finish concurrently. No provisional estimate.
        let model = self.models.get_mut(name).ok_or(Fault::NotFound)?;
        model.info = Some(info);
        self.inspect_bytes = total;
        self.published += 1;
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

    fn loaded(&mut self, device: Device, key: Key, name: &Rc<str>, result: Result<Outcome, Fault>) {
        let info = match result {
            Ok(Outcome::Loaded {
                inputs,
                outputs,
                max_tokens,
                sample_rate,
                resident_bytes,
            }) => Info {
                inputs,
                outputs,
                max_tokens,
                sample_rate,
                resident_bytes,
                charge: 0,
            },
            other => {
                self.finish(key, Err(other.err().unwrap_or(Fault::BackendFailure)));
                self.remove_model(name);
                return;
            }
        };
        if self.publish(device, name, info).is_err() {
            let cleanup = Key {
                client: 0,
                request: self.lanes[&device].owner,
            };
            self.enqueue(
                device,
                cleanup,
                0,
                Kind::Reject(Rc::clone(name), key),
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

    fn open(&mut self, key: Key, model_id: String, limit: Option<u64>) -> Result<(), Fault> {
        let (name, model) = self
            .models
            .get_key_value(model_id.as_str())
            .ok_or(Fault::NotFound)?;
        if model.unloading {
            return Err(Fault::Busy);
        }
        if self.sessions.len() >= self.max_sessions || model.active >= self.per_model {
            return Err(Fault::ResourceLimit);
        }
        let id = allocate(&mut self.last_session)?;
        let name = Rc::clone(name);
        let device = model.device;
        let model = self.models.get_mut(&name).ok_or(Fault::NotFound)?;
        // The routing record *is* the global reservation, from admission until
        // failed open or close acknowledgement (including disconnected opens).
        model.active += 1;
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
        let open = Open {
            key,
            session: id,
            model_id,
            limit,
        };
        if model.info.is_some() {
            self.start_open(open);
        } else {
            model.opening.push_back(open);
        }
        self.bind(key, device);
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
        let Some(info) = &self.models[&route.model].info else {
            return;
        };
        let max_tokens = limit.unwrap_or(info.max_tokens);
        if max_tokens == 0
            || max_tokens > info.max_tokens
            || !self.clients.contains_key(&key.client)
        {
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
        };
        self.enqueue(route.device, key, session, Kind::Open, action);
    }

    fn opened(&mut self, key: Key, session: u64, result: Result<(), Fault>) {
        if let Err(error) = result {
            self.remove_session(session);
            self.finish(key, Err(error));
            return;
        }
        if let Some(route) = self.sessions.get_mut(&session) {
            route.opened = true;
            route.current = None;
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
            model.active -= 1;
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
        let Reply {
            device,
            key,
            result,
            stats,
        } = reply;
        let Some(lane) = self.lanes.get_mut(&device) else {
            return;
        };
        let Some(ticket) = lane.flight.take() else {
            return;
        };
        if ticket.key != key {
            lane.flight = Some(ticket);
            self.lane_failed(device);
            return;
        }
        if lane.stats.is_none() || matches!(ticket.kind, Kind::Report) {
            lane.stats = Some(stats);
        }
        if matches!(ticket.kind, Kind::Load(_)) {
            lane.loading = matches!(result, Ok(Outcome::Pending));
        }
        let session = ticket.session;
        if matches!(result, Ok(Outcome::Pending))
            && matches!(ticket.kind, Kind::Load(_) | Kind::Prefill)
        {
            if matches!(ticket.kind, Kind::Prefill) && self.sessions[&session].closing {
                self.enqueue(device, key, session, Kind::StopPrefill, Action::Cancel);
            } else {
                lane.queue(Control::retry(ticket));
            }
            return;
        }
        match ticket.kind {
            Kind::Load(name) => self.loaded(device, key, &name, result),
            Kind::Reject(name, original) => {
                if ack(result).is_err() {
                    self.lane_failed(device);
                    return;
                }
                self.finish(original, Err(Fault::ResourceLimit));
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
            Kind::Generate => self.generated(key, result),
            Kind::Cancel => self.end_stream(key, ack(result), true),
            Kind::Close => {
                self.remove_session(session);
                self.finish(key, ack(result));
            }
            Kind::Report => self.reported(ack(result)),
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
        if let Some(info) = &model.info {
            self.published -= 1;
            self.inspect_bytes -= info.charge + usize::from(self.published != 0);
        }
        Some(model)
    }

    fn lane_failed(&mut self, device: Device) {
        let Some(lane) = self.lanes.get_mut(&device) else {
            return;
        };
        let reporting = lane
            .flight
            .iter()
            .chain(lane.urgent.iter().map(|job| &job.ticket))
            .any(|t| matches!(t.kind, Kind::Report));
        *lane = Lane::new(lane.owner, lane.bytes);
        lane.failed = true;
        if reporting {
            self.reported(Err(Fault::BackendFailure));
        }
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

    fn reports(&mut self) -> usize {
        let mut count = 0;
        for lane in self.lanes.values_mut().filter(|lane| lane.stats.is_some()) {
            let key = Key {
                client: 0,
                request: lane.owner,
            };
            let ticket = Ticket {
                key,
                session: 0,
                kind: Kind::Report,
            };
            lane.queue(Control::new(ticket, Action::Report));
            count += 1;
        }
        count
    }

    fn reported(&mut self, result: Result<(), Fault>) {
        if let Some(cut) = &mut self.barrier
            && let Some(left) = &mut cut.reports
        {
            *left -= 1;
            if let Err(error) = result {
                cut.error = Some(error);
            }
        }
    }

    fn inspect(&mut self, key: Key) {
        let Some(header) = self.header(key) else {
            return;
        };
        let models: Vec<_> = self
            .models
            .iter()
            .filter_map(|(name, model)| {
                model
                    .info
                    .as_ref()
                    .map(|info| info.summary(name, model.device, model.active))
            })
            .collect();
        let devices: Vec<_> = self
            .lanes
            .iter()
            .map(|(&device, lane)| {
                let Stats {
                    resident_bytes,
                    peak_bytes,
                    adapter,
                } = lane.stats.unwrap_or_default();
                DeviceSummary {
                    device,
                    resident_bytes,
                    peak_bytes,
                    adapter,
                }
            })
            .collect();
        let frame = wire::success(
            header,
            &Inspection {
                models: &models,
                devices: &devices,
            },
        );
        if let Some(peer) = self.clients.get_mut(&key.client) {
            peer.requests.remove(&key.request);
        }
        self.send(
            key.client,
            frame.unwrap_or_else(|fault| wire::error(header, fault)),
            false,
        );
    }

    fn controls_pending(&self) -> bool {
        self.lanes.values().any(|lane| {
            !lane.urgent.is_empty()
                || !lane.controls.is_empty()
                || lane.flight.as_ref().is_some_and(|ticket| {
                    !matches!(ticket.kind, Kind::Generate) || self.streams[&ticket.key].stopping()
                })
        })
    }

    fn advance(&mut self) {
        // An Inspect cut waits for earlier control mutations and a fresh report
        // per initialized lane, never for a stream's next credit or terminal.
        for processed in 0..=BATCH {
            self.cleanup();
            if let Some(cut) = &self.barrier {
                if cut.reports.is_none() {
                    if self.controls_pending() {
                        return;
                    }
                    let count = self.reports();
                    if let Some(cut) = &mut self.barrier {
                        cut.reports = Some(count);
                    }
                }
                if self
                    .barrier
                    .as_ref()
                    .is_none_or(|cut| cut.reports != Some(0))
                {
                    return;
                }
                if let Some(cut) = self.barrier.take() {
                    if let Some(error) = cut.error {
                        self.finish(cut.key, Err(error));
                    } else {
                        self.inspect(cut.key);
                    }
                }
            }
            if processed == BATCH {
                break;
            }
            let Some((key, body)) = self.deferred.pop_front() else {
                break;
            };
            self.submit(key, body);
        }
        self.cleanup();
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

pub(crate) fn run(
    config: Config,
    rx: Receiver<Event>,
    events: SyncSender<Event>,
) -> io::Result<()> {
    let mut host = Coordinator::new(&config)?;
    drop(config);
    let channels = Channels { rx, events };
    let devices: Vec<_> = host.lanes.keys().copied().collect();
    let mut wake = None;
    loop {
        match channels.receive(wake) {
            Ok(event) => host.handle(event)?,
            Err(RecvTimeoutError::Disconnected) => return Ok(()),
            Err(RecvTimeoutError::Timeout) => {}
        }
        // Drain controls already waiting at this yield without allowing a
        // producer to starve eligible lane work with an unbounded batch.
        for event in channels.rx.try_iter().take(BATCH - 1) {
            host.handle(event)?;
        }
        host.advance();
        let now = Instant::now();
        wake = (host.barrier.is_none() && !host.deferred.is_empty()).then_some(now);
        for &device in &devices {
            if let Some(work) = host.next_work(device, now, &mut wake)
                && let Some(lane) = host.lanes.get_mut(&device)
                && lane.send(device, work, &channels.events).is_err()
            {
                host.lane_failed(device);
                wake = Some(now);
            }
        }
    }
}
