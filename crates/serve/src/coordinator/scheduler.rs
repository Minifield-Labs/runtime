//! A turn ends at publication, not at a lane yield. A reserved turn owns one
//! writer slot and still includes its credit in the checked grant balance.

use super::{
    Action, Client, Coordinator, Device, Fault, Key, Kind, Lane, Outcome, Priority, SessionStep,
    Ticket, Work, wire,
};
use minifield_executor_core::session::GenerateParams;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::time::{Duration, Instant};

pub(super) const DATA_CAPACITY: usize = super::WRITER_CAPACITY - 4;
const RETRY: Duration = Duration::from_micros(250);

enum Turn {
    Waiting, // A preceding session mutation hasn't settled.
    Parked,
    Writer,
    Ready,
    Polling,
    Pending(Instant),
    Cancelling,
}

#[derive(Clone, Copy)]
enum Stop {
    Cancel(Key),
    Close,
}

pub(super) struct Stream {
    pub(super) device: Device,
    session: u64,
    priority: Priority,
    balance: u32,
    start: Option<GenerateParams>,
    turn: Turn,
    held: bool,
    stop: Option<Stop>,
}

impl Stream {
    pub(super) fn new(
        device: Device,
        session: u64,
        priority: Priority,
        balance: u32,
        params: GenerateParams,
    ) -> Self {
        Self {
            device,
            session,
            priority,
            balance,
            start: Some(params),
            turn: Turn::Waiting,
            held: false,
            stop: None,
        }
    }

    pub(super) fn stopping(&self) -> bool {
        self.stop.is_some()
    }

    pub(super) fn reserved(&self) -> bool {
        matches!(self.turn, Turn::Polling | Turn::Pending(_))
    }
}

impl Client {
    fn block(&mut self, stream: &mut Stream, key: Key) {
        stream.turn = Turn::Writer;
        self.blocked.push_back(key);
    }

    pub(super) fn resume(
        &mut self,
        streams: &mut BTreeMap<Key, Stream>,
        lanes: &mut BTreeMap<Device, Lane>,
    ) {
        if self.slots >= DATA_CAPACITY {
            return;
        }
        // Selection removed a prefix of each tier. Restore it in order ahead
        // of peers not yet examined, but never overtake an unfinished turn.
        for key in self.blocked.drain(..).rev() {
            if let Some(stream) = streams.get_mut(&key)
                && let Some(lane) = lanes.get_mut(&stream.device)
            {
                stream.turn = Turn::Ready;
                let tier = lane.ready.tier(stream.priority);
                let pending = tier
                    .front()
                    .and_then(|head| streams.get(head))
                    .is_some_and(Stream::reserved);
                tier.insert(usize::from(pending), key);
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Ready([VecDeque<Key>; 3]);

impl Ready {
    fn tier(&mut self, priority: Priority) -> &mut VecDeque<Key> {
        &mut self.0[match priority {
            Priority::Live => 0,
            Priority::Speculative => 1,
            Priority::Warmup => 2,
        }]
    }

    fn select(
        &mut self,
        streams: &mut BTreeMap<Key, Stream>,
        clients: &mut BTreeMap<u64, Client>,
        now: Instant,
        wake: &mut Option<Instant>,
    ) -> Option<Key> {
        for tier in &mut self.0 {
            while let Some(key) = tier.pop_front() {
                let Some(client) = clients.get_mut(&key.client) else {
                    continue;
                };
                let Some(stream) = streams.get_mut(&key) else {
                    continue;
                };
                if stream.held {
                    continue;
                }
                if let Turn::Pending(at) = stream.turn {
                    if at > now {
                        tier.push_front(key);
                        earlier(wake, at);
                        return None;
                    }
                } else if client.slots >= DATA_CAPACITY {
                    // Another device or a control may have filled this writer
                    // since activation. Only a slot return will wake it.
                    client.block(stream, key);
                    continue;
                }
                return Some(key);
            }
        }
        None
    }
}

fn earlier(wake: &mut Option<Instant>, at: Instant) {
    *wake = Some(wake.map_or(at, |previous| previous.min(at)));
}

pub(super) struct Control {
    pub(super) ticket: Ticket,
    pub(super) action: Action,
    after: Option<Instant>,
}

impl Control {
    pub(super) fn new(ticket: Ticket, action: Action) -> Self {
        Self {
            ticket,
            action,
            after: None,
        }
    }

    pub(super) fn retry(ticket: Ticket) -> Self {
        Self {
            ticket,
            action: Action::Poll,
            after: Some(Instant::now() + RETRY),
        }
    }

    fn urgent(&self) -> bool {
        matches!(self.action, Action::Cancel | Action::Close | Action::Report)
            || matches!(self.ticket.kind, Kind::Reject(..))
    }
}

pub(super) enum LastTurn {
    Stream,
    Control,
    Urgent,
}

impl Lane {
    pub(super) fn queue(&mut self, job: Control) {
        if job.urgent() {
            self.urgent.push_back(job);
        } else {
            self.controls.push_back(job);
        }
    }

    fn control(&mut self, now: Instant, wake: &mut Option<Instant>) -> Option<Control> {
        if let Some(job) = self.urgent.pop_front() {
            self.last = LastTurn::Urgent;
            return Some(job);
        }
        let index = self.controls.iter().position(|job| {
            // Stage at most one source bundle at a time on this device.
            if self.loading && matches!(job.action, Action::Load { .. }) {
                return false;
            }
            if let Some(at) = job.after
                && at > now
            {
                earlier(wake, at);
                return false;
            }
            true
        })?;
        self.last = LastTurn::Control;
        self.controls.remove(index)
    }

    fn choose(
        &mut self,
        clients: &mut BTreeMap<u64, Client>,
        streams: &mut BTreeMap<Key, Stream>,
        now: Instant,
        wake: &mut Option<Instant>,
    ) -> Option<Control> {
        // Alternate ordinary control polls (including loaders and prefill)
        // with inference. Cleanup and an inspection cut run at the next yield.
        let control_first = match self.last {
            LastTurn::Stream => true,
            LastTurn::Control => !self.urgent.is_empty(),
            LastTurn::Urgent => false,
        };
        if control_first && let Some(job) = self.control(now, wake) {
            return Some(job);
        }
        let Some(key) = self.ready.select(streams, clients, now, wake) else {
            return if control_first {
                None
            } else {
                self.control(now, wake)
            };
        };
        let stream = streams.get_mut(&key)?;
        if !stream.reserved() {
            clients.get_mut(&key.client)?.slots += 1;
        }
        stream.turn = Turn::Polling;
        self.last = LastTurn::Stream;
        let ticket = Ticket {
            key,
            session: stream.session,
            kind: Kind::Generate,
        };
        Some(Control::new(
            ticket,
            stream.start.take().map_or(Action::Poll, Action::Generate),
        ))
    }
}

impl Coordinator {
    pub(super) fn next_work(
        &mut self,
        device: Device,
        now: Instant,
        wake: &mut Option<Instant>,
    ) -> Option<Work> {
        let lane = self.lanes.get_mut(&device)?;
        if lane.flight.is_some() || lane.failed {
            return None;
        }
        let Control { ticket, action, .. } =
            lane.choose(&mut self.clients, &mut self.streams, now, wake)?;
        let work = Work {
            key: ticket.key,
            session: ticket.session,
            action,
        };
        lane.flight = Some(ticket);
        Some(work)
    }

    pub(super) fn return_slot(&mut self, client: u64) {
        if let Some(peer) = self.clients.get_mut(&client) {
            peer.slots -= 1;
            peer.resume(&mut self.streams, &mut self.lanes);
        }
    }

    pub(super) fn hold(&mut self, key: Key) {
        if let Some(stream) = self.streams.get_mut(&key) {
            stream.held = true;
        }
    }

    pub(super) fn activate(&mut self, key: Key) {
        let Some(stream) = self.streams.get_mut(&key) else {
            return;
        };
        stream.turn = Turn::Parked;
        if stream.balance == 0 || stream.held || !self.clients.contains_key(&key.client) {
            return;
        }
        // Check writer capacity only at selection, in FIFO order. Otherwise
        // the publisher taking the last slot parks ahead of its ready peers.
        stream.turn = Turn::Ready;
        if let Some(lane) = self.lanes.get_mut(&stream.device) {
            lane.ready.tier(stream.priority).push_back(key);
        }
    }

    pub(super) fn credit(&mut self, client: u64, grants: &[(u64, u32)]) -> Result<(), Fault> {
        if grants.is_empty() {
            return Err(Fault::InvalidRequest);
        }
        let mut distinct = BTreeSet::new();
        for &(request, amount) in grants {
            if amount == 0 || !distinct.insert(request) {
                return Err(Fault::InvalidRequest);
            }
            let stream = self
                .streams
                .get(&Key { client, request })
                .filter(|s| !s.stopping())
                .ok_or(Fault::NotFound)?;
            stream
                .balance
                .checked_add(amount)
                .ok_or(Fault::ResourceLimit)?;
        }
        for &(request, amount) in grants {
            let key = Key { client, request };
            if let Some(stream) = self.streams.get_mut(&key) {
                stream.balance += amount;
                if matches!(stream.turn, Turn::Parked) {
                    self.activate(key);
                }
            }
        }
        Ok(())
    }

    pub(super) fn cancel(&mut self, key: Key, request: u64) -> Result<(), Fault> {
        let target = Key {
            client: key.client,
            request,
        };
        let stream = self
            .streams
            .get(&target)
            .filter(|s| !s.stopping())
            .ok_or(Fault::NotFound)?;
        self.bind(key, stream.device);
        self.stop(target, Stop::Cancel(key));
        Ok(())
    }

    pub(super) fn stop_for_close(&mut self, key: Key) {
        self.stop(key, Stop::Close);
    }

    fn stop(&mut self, key: Key, reason: Stop) {
        let Some(stream) = self.streams.get_mut(&key) else {
            return;
        };
        stream.stop = Some(reason);
        if let Some(session) = self.sessions.get_mut(&stream.session) {
            session.generation = None;
        }
        if matches!(stream.turn, Turn::Polling) {
            // The lane can already have committed a chunk. Its reply decides
            // whether cancellation or the natural terminal wins.
            return;
        }
        if matches!(stream.turn, Turn::Writer)
            && let Some(client) = self.clients.get_mut(&key.client)
        {
            client.blocked.retain(|&queued| queued != key);
        }
        if matches!(stream.turn, Turn::Ready | Turn::Pending(_))
            && let Some(lane) = self.lanes.get_mut(&stream.device)
        {
            lane.ready
                .tier(stream.priority)
                .retain(|&queued| queued != key);
        }
        if stream.start.is_some() {
            self.end_stream(key, Ok(()), true);
        } else {
            self.cancel_started(key);
        }
    }

    fn cancel_started(&mut self, key: Key) {
        let Some(stream) = self.streams.get_mut(&key) else {
            return;
        };
        let reserved = stream.reserved();
        stream.turn = Turn::Cancelling;
        let ticket = Ticket {
            key,
            session: stream.session,
            kind: Kind::Cancel,
        };
        if let Some(lane) = self.lanes.get_mut(&stream.device) {
            lane.queue(Control::new(ticket, Action::Cancel));
        }
        if reserved {
            self.return_slot(key.client);
        }
    }

    pub(super) fn generated(&mut self, key: Key, result: Result<Outcome, Fault>) {
        let Some(stream) = self.streams.get_mut(&key) else {
            return;
        };
        match result {
            Ok(Outcome::Pending) => {
                if stream.stopping() {
                    self.cancel_started(key);
                } else {
                    stream.turn = Turn::Pending(Instant::now() + RETRY);
                    if let Some(lane) = self.lanes.get_mut(&stream.device) {
                        lane.ready.tier(stream.priority).push_front(key);
                    }
                }
            }
            Ok(Outcome::Step(SessionStep::Generated { chunk, done })) => {
                let stopping = stream.stopping();
                if let Some(chunk) = chunk {
                    stream.balance -= 1;
                    // The reservation moves to the writer; only Written returns it.
                    stream.turn = Turn::Parked;
                    if let Some(header) = self.header(key) {
                        match wire::chunk(header, chunk) {
                            Ok(frame) => self.send(key.client, frame, true),
                            Err(_) => self.disconnect(key.client, false),
                        }
                    }
                }
                if done {
                    self.end_stream(key, Ok(()), false);
                } else if stopping {
                    self.cancel_started(key);
                } else {
                    self.activate(key);
                }
            }
            Err(error) => self.end_stream(key, Err(error), false),
            Ok(_) => self.end_stream(key, Err(Fault::BackendFailure), false),
        }
    }

    pub(super) fn end_stream(&mut self, key: Key, result: Result<(), Fault>, interrupted: bool) {
        let Some(stream) = self.streams.remove(&key) else {
            return;
        };
        if stream.reserved() {
            self.return_slot(key.client);
        }
        if let Some(session) = self.sessions.get_mut(&stream.session) {
            if session.generation == Some(key) {
                session.generation = None;
            }
            if matches!(stream.turn, Turn::Waiting) {
                session.queue.retain(|(queued, _)| *queued != key);
            }
        }
        self.finish(
            key,
            if interrupted {
                Err(Fault::Cancelled)
            } else {
                result
            },
        );
        if let Some(Stop::Cancel(cancel)) = stream.stop {
            self.finish(
                cancel,
                if interrupted {
                    result
                } else {
                    Err(Fault::NotFound)
                },
            );
        }
        if !matches!(stream.turn, Turn::Waiting) {
            self.session_done(stream.session);
        }
    }
}
