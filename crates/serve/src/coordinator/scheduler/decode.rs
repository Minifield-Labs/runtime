//! Extend the selected turn without changing who runs first or moving queue entries.

use super::{
    Action, BTreeMap, Client, Control, Coordinator, DATA_CAPACITY, Device, GenerateParams, Instant,
    Key, Kind, Membership, Outcome, Rc, Ready, SessionStep, Stream, Turn,
};
use crate::api::{DecodeReply, DecodeTurn};
use crate::coordinator::Session;
use minifield_executor_core::session::MAX_DECODE_BATCH;

impl Stream {
    pub(super) fn runnable(&self, client: &Client, now: Instant, stage_reserved: bool) -> bool {
        match self.turn {
            Turn::Ready => client.slots < DATA_CAPACITY,
            Turn::Yielded => true,
            Turn::Pending(at) => at <= now,
            Turn::Stage => !stage_reserved,
            _ => false,
        }
    }

    pub(super) fn reserve(&mut self, client: &mut Client) -> Option<GenerateParams> {
        if !self.reserved() {
            client.slots += 1;
        }
        self.turn = Turn::Polling;
        self.start.take()
    }

    fn active(&self, key: Key, session: &Session) -> bool {
        self.balance != 0
            && !self.stopping()
            && !session.closing
            && session.current == Some(key)
            && session.generation == Some(key)
    }
}

impl Ready {
    pub(super) fn coalesce(
        &self,
        job: &mut Control,
        sessions: &BTreeMap<u64, Session>,
        streams: &mut BTreeMap<Key, Stream>,
        clients: &mut BTreeMap<u64, Client>,
        now: Instant,
    ) {
        let primary = job.ticket.key;
        let stream = &streams[&primary];
        let source = &sessions[&stream.session];
        if (!stream.backbone && stream.joined.is_none()) || !stream.active(primary, source) {
            return;
        }
        let priority = stream.priority;
        let joined = stream.joined.clone();
        let mut turns = Vec::new();
        let mut consider = |key: Key, expected: Option<u64>, turns: &mut Vec<DecodeTurn>| {
            if key == primary {
                return;
            }
            let (Some(peer), Some(client)) = (streams.get_mut(&key), clients.get_mut(&key.client))
            else {
                return;
            };
            let session = &sessions[&peer.session];
            if peer.device != source.device
                || !peer.runnable(client, now, self.stage_reserved)
                || !peer.active(key, session)
                || !Rc::ptr_eq(&source.model, &session.model)
            {
                return;
            }
            let round = self.rounds[peer.priority as usize];
            if let Some(group) = &joined {
                // A cancelled request ID can already belong to another turn,
                // even a new generation of the same session.
                if expected != Some(peer.session)
                    || !peer
                        .joined
                        .as_ref()
                        .is_some_and(|other| Rc::ptr_eq(group, other))
                {
                    return;
                }
            } else if !peer.backbone
                || peer.joined.is_some()
                || (peer.priority == priority && peer.round.is_some_and(|due| due > round))
            {
                return;
            }
            if turns.is_empty() {
                turns.reserve_exact(MAX_DECODE_BATCH);
                turns.push(DecodeTurn {
                    key: primary,
                    session: job.ticket.session,
                    start: match job.action {
                        Action::Generate(params) => Some(params),
                        _ => None,
                    },
                });
            }
            // Lower tiers rotate in resident FIFO order. Piggybacking while an
            // incompatible head waits must not build up a debt of future rounds.
            peer.round = Some(round);
            turns.push(DecodeTurn {
                key,
                session: peer.session,
                start: peer.reserve(client),
            });
        };
        if let Some(group) = &joined {
            for &(key, session) in group.iter() {
                consider(key, Some(session), &mut turns);
            }
        } else {
            for &key in self.queues.iter().flatten() {
                consider(key, None, &mut turns);
                if turns.len() == MAX_DECODE_BATCH {
                    break;
                }
            }
        }
        if !turns.is_empty() {
            job.ticket.kind =
                Kind::Decode(turns.iter().map(|row| (row.key, row.session)).collect());
            job.action = Action::Decode(turns);
        }
    }
}

impl Coordinator {
    // Validate the whole envelope before publishing even its first row. Stops
    // during the flight leave the original stream Polling until this point.
    pub(in crate::coordinator) fn valid_decode(
        &self,
        device: Device,
        members: &[(Key, u64)],
        rows: &[DecodeReply],
    ) -> bool {
        let mut sleeping = None;
        members.len() == rows.len()
            && members.iter().zip(rows).all(|(&(key, session), row)| {
                if (key, session) != (row.key, row.session)
                    || !self.streams.get(&key).is_some_and(|s| {
                        s.device == device
                            && s.session == session
                            && matches!(s.turn, Turn::Polling)
                    })
                {
                    return false;
                }
                match &row.result {
                    Ok(Outcome::Pending | Outcome::Yielded) => {
                        if !row.joined {
                            return true;
                        }
                        let pending = matches!(row.result, Ok(Outcome::Pending));
                        *sleeping.get_or_insert(pending) == pending
                    }
                    Ok(Outcome::Step(SessionStep::Generated { chunk, done })) => {
                        !row.joined && (*done || chunk.is_some())
                    }
                    Ok(Outcome::Backbone) | Err(_) => !row.joined,
                    _ => false,
                }
            })
    }

    pub(in crate::coordinator) fn decoded(
        &mut self,
        mut members: Vec<(Key, u64)>,
        rows: Vec<DecodeReply>,
    ) {
        let mut results = rows.iter();
        members.retain(|(key, _)| {
            results.next().is_some_and(|row| row.joined) && !self.streams[key].stopping()
        });
        let joined: Option<Membership> = if let Some(&(key, _)) = members.first() {
            if let Some(previous) = &self.streams[&key].joined
                && previous.as_ref() == members.as_slice()
            {
                Some(Rc::clone(previous))
            } else {
                Some(Rc::from(members))
            }
        } else {
            None
        };
        let mut retry = None;
        for row in rows {
            let membership = if row.joined && !self.streams[&row.key].stopping() {
                joined.clone()
            } else {
                None
            };
            self.settle_turn(row.key, row.result, membership, &mut retry);
        }
    }
}
