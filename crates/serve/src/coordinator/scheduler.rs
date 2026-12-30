//! A turn ends at publication, not at a lane yield. A reserved turn owns one
//! writer slot and still includes its credit in the checked grant balance.

mod decode;
#[cfg(test)]
mod tests;

use super::{
    Action, Client, Coordinator, Device, Fault, Key, Kind, Lane, Outcome, Priority, SessionStep,
    Ticket, Work, wire,
};
use minifield_executor_core::session::{GenerateParams, OutputKind};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::rc::Rc;
use std::time::{Duration, Instant};

pub(super) const DATA_CAPACITY: usize = super::WRITER_CAPACITY - 4;
const RETRY: Duration = Duration::from_micros(250);

pub(super) fn retry_at() -> Instant {
    Instant::now() + RETRY
}

enum Turn {
    Waiting, // A preceding session mutation hasn't settled.
    Parked,
    Writer,
    Ready,
    Polling,
    Yielded, // Cooperative boundary, runnable without waiting for a device.
    Pending(Instant),
    Stage,
    Cancelling,
}

enum Retry {
    Timed,
    Early,
    Fallback(Instant), // Original deadline while the early poll is runnable or in flight.
}

#[derive(Clone, Copy)]
enum Stop {
    Cancel(Key),
    Close,
}

type Membership = Rc<[(Key, u64)]>;

pub(super) struct Stream {
    pub(super) device: Device,
    session: u64,
    priority: Priority,
    balance: u32,
    start: Option<GenerateParams>,
    text: bool,
    backbone: bool,
    joined: Option<Membership>,
    // New and long-parked turns join the round selected by the FIFO head.
    // An immediate regrant retains the next round earned at publication.
    round: Option<u64>,
    turn: Turn,
    retry: Retry,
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
        let text =
            params.advance && matches!(params.output, OutputKind::Tokens | OutputKind::Logits);
        Self {
            device,
            session,
            priority,
            balance,
            start: Some(params),
            text,
            backbone: text,
            joined: None,
            round: None,
            turn: Turn::Waiting,
            retry: Retry::Timed,
            stop: None,
        }
    }

    pub(super) fn stopping(&self) -> bool {
        self.stop.is_some()
    }

    pub(super) fn reserved(&self) -> bool {
        matches!(
            self.turn,
            Turn::Polling | Turn::Yielded | Turn::Pending(_) | Turn::Stage
        )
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
                let reserved = tier
                    .iter()
                    .take_while(|head| streams[*head].reserved())
                    .count();
                tier.insert(reserved, key);
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Ready {
    // Only explicit permit waiters sleep on this flag. A holder can be
    // runnable between submissions even when neither device has pending work.
    pub(super) stage_reserved: bool,
    queues: [VecDeque<Key>; 3],
    rounds: [u64; 3],
}

impl Ready {
    fn tier(&mut self, priority: Priority) -> &mut VecDeque<Key> {
        &mut self.queues[priority as usize]
    }

    fn select(
        &mut self,
        streams: &mut BTreeMap<Key, Stream>,
        clients: &mut BTreeMap<u64, Client>,
        now: Instant,
        wake: &mut Option<Instant>,
    ) -> Option<Key> {
        for (tier, round) in self.queues.iter_mut().zip(&mut self.rounds) {
            // Leave unfinished turns in place, including the one in flight.
            // A later Pending reply must not jump ahead of sleeping peers.
            let mut index = 0;
            while let Some(&key) = tier.get(index) {
                let (Some(client), Some(stream)) =
                    (clients.get_mut(&key.client), streams.get_mut(&key))
                else {
                    tier.remove(index);
                    continue;
                };
                match stream.turn {
                    Turn::Stage if self.stage_reserved => index += 1,
                    Turn::Pending(at) if at > now => {
                        earlier(wake, at);
                        index += 1;
                    }
                    Turn::Ready if client.slots >= DATA_CAPACITY => {
                        // Another device or a control may have filled this writer
                        // since activation. Only a slot return will wake it.
                        tier.remove(index);
                        client.block(stream, key);
                    }
                    _ => {
                        // FIFO still chooses the primary. A new same-tier round
                        // opens only when no older turn can run on this device.
                        if stream.round.is_some_and(|due| due > *round) {
                            let oldest = tier
                                .iter()
                                .filter_map(|peer| {
                                    let stream = streams.get(peer)?;
                                    let client = clients.get(&peer.client)?;
                                    let due = stream.round?;
                                    stream
                                        .runnable(client, now, self.stage_reserved)
                                        .then_some(due)
                                })
                                .min();
                            if let Some(oldest) = oldest {
                                *round = (*round).max(oldest);
                            }
                        }
                        return Some(key);
                    }
                }
            }
        }
        None
    }
}

fn earlier(wake: &mut Option<Instant>, at: Instant) {
    *wake = Some(wake.map_or(at, |previous| previous.min(at)));
}

enum Wait {
    None,
    Device(Instant),
    Stage,
}

pub(super) struct Control {
    pub(super) ticket: Ticket,
    pub(super) action: Action,
    wait: Wait,
}

impl Control {
    pub(super) fn new(ticket: Ticket, action: Action) -> Self {
        Self {
            ticket,
            action,
            wait: Wait::None,
        }
    }

    pub(super) fn resume(ticket: Ticket, result: &Result<Outcome, Fault>) -> Self {
        let wait = match result {
            Ok(Outcome::Pending) => Wait::Device(retry_at()),
            Ok(Outcome::WaitingForStage) => Wait::Stage,
            _ => Wait::None,
        };
        Self {
            ticket,
            action: Action::Poll,
            wait,
        }
    }

    fn urgent(&self) -> bool {
        matches!(self.action, Action::Cancel | Action::Close)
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
            match job.wait {
                Wait::Stage => !self.ready.stage_reserved,
                Wait::Device(at) if at > now => {
                    earlier(wake, at);
                    false
                }
                _ => true,
            }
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
        // with inference. Cleanup runs at the next yield.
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
        stream.round = stream
            .round
            .max(Some(self.ready.rounds[stream.priority as usize]));
        let start = stream.reserve(clients.get_mut(&key.client)?);
        self.last = LastTurn::Stream;
        let ticket = Ticket {
            key,
            session: stream.session,
            kind: Kind::Generate,
        };
        Some(Control::new(
            ticket,
            start.map_or(Action::Poll, Action::Generate),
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
        let mut job = lane
            .choose(&mut self.clients, &mut self.streams, now, wake)
            .or_else(|| {
                // Every paired turn also polls retirement. Only send a dedicated
                // poll when no client work is eligible, without a writer permit.
                let at = lane.continuation.as_ref()?.retire?;
                if at > now {
                    earlier(wake, at);
                    return None;
                }
                let ticket = Ticket {
                    key: Key {
                        client: 0,
                        request: lane.owner,
                    },
                    session: 0,
                    kind: Kind::Retire,
                };
                Some(Control::new(ticket, Action::Retire))
            })?;
        if lane.continuation.is_none() && matches!(job.ticket.kind, Kind::Generate) {
            lane.ready.coalesce(
                &mut job,
                &self.sessions,
                &mut self.streams,
                &mut self.clients,
                now,
            );
        }
        let Control { ticket, action, .. } = job;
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

    pub(super) fn activate(&mut self, key: Key) {
        let Some(stream) = self.streams.get_mut(&key) else {
            return;
        };
        stream.turn = Turn::Parked;
        if stream.balance == 0 || !self.clients.contains_key(&key.client) {
            return;
        }
        // Check writer capacity only at selection, in FIFO order. Otherwise
        // the publisher taking the last slot parks ahead of its ready peers.
        stream.turn = Turn::Ready;
        if let Some(lane) = self.lanes.get_mut(&stream.device) {
            if lane.continuation.is_some() && stream.priority == Priority::Live {
                stream.retry = Retry::Early;
            }
            let current = lane.ready.rounds[stream.priority as usize];
            stream.round = stream.round.filter(|&due| due > current);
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
        stream.retry = Retry::Timed;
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
        if matches!(
            stream.turn,
            Turn::Ready | Turn::Yielded | Turn::Pending(_) | Turn::Stage
        ) && let Some(lane) = self.lanes.get_mut(&stream.device)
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
        self.settle_turn(key, result, None, &mut None);
    }

    fn settle_turn(
        &mut self,
        key: Key,
        result: Result<Outcome, Fault>,
        joined: Option<Membership>,
        retry: &mut Option<Instant>,
    ) {
        let Some(stream) = self.streams.get_mut(&key) else {
            return;
        };
        stream.joined = joined;
        stream.backbone = matches!(result, Ok(Outcome::Backbone));
        if let Retry::Fallback(at) = stream.retry {
            // Progress discards the deadline. Another Pending must honor it
            // before the next early poll, even if it's already due.
            stream.retry = Retry::Early;
            if matches!(result, Ok(Outcome::Pending)) && !stream.stopping() {
                stream.turn = Turn::Pending(at);
                return;
            }
        }
        match result {
            Ok(Outcome::Yielded | Outcome::Backbone) if !stream.stopping() => {
                stream.turn = Turn::Yielded;
                return;
            }
            Ok(Outcome::WaitingForStage) if !stream.stopping() => {
                stream.turn = Turn::Stage;
                return;
            }
            Ok(Outcome::Pending) if !stream.stopping() => {
                let at = *retry.get_or_insert_with(retry_at);
                stream.turn = if matches!(stream.retry, Retry::Early) {
                    stream.retry = Retry::Fallback(at);
                    Turn::Yielded
                } else {
                    Turn::Pending(at)
                };
                return;
            }
            _ => {}
        }
        // Unlink before cancellation, publication or terminal ID retirement.
        // Selection skipped only sleeping peers, so the common case is index 0.
        if let Some(lane) = self.lanes.get_mut(&stream.device) {
            let tier = lane.ready.tier(stream.priority);
            if let Some(index) = tier.iter().position(|&queued| queued == key) {
                tier.remove(index);
            }
        }
        match result {
            Ok(
                Outcome::Yielded | Outcome::Pending | Outcome::Backbone | Outcome::WaitingForStage,
            ) => {
                self.cancel_started(key);
            }
            Ok(Outcome::Step(SessionStep::Generated { chunk, done })) => {
                let stopping = stream.stopping();
                if let Some(chunk) = chunk {
                    stream.balance -= 1;
                    stream.backbone = stream.text && !done;
                    stream.round = stream.round.map(|served| served.saturating_add(1));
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
