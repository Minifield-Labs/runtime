use super::*;
use crate::api::{DecodeReply, DecodeTurn, Event};
use crate::coordinator::tests::{Peer, three_sessions};
use minifield_executor_core::session::{OutputKind, Sampling};

fn group(host: &mut Coordinator, now: Instant, ids: &[u64]) -> Vec<DecodeTurn> {
    let work = host.next_work(CPU, now, &mut None).expect("group");
    let Action::Decode(rows) = work.action else {
        panic!("expected group {ids:?}")
    };
    assert_eq!((work.key, work.session), (rows[0].key, rows[0].session));
    assert_eq!(
        rows.iter().map(|row| row.key.request).collect::<Vec<_>>(),
        ids
    );
    assert!(host.next_work(CPU, now, &mut None).is_none());
    rows
}

fn settle(
    host: &mut Coordinator,
    rows: Vec<DecodeTurn>,
    mut result: impl FnMut(Key) -> (Result<Outcome, Fault>, bool),
) {
    let key = rows[0].key;
    let replies = rows
        .into_iter()
        .map(|row| {
            let (result, joined) = result(row.key);
            DecodeReply {
                key: row.key,
                session: row.session,
                result,
                joined,
            }
        })
        .collect();
    reply(host, CPU, key, Ok(Outcome::Decode(replies)));
}

fn triple() -> (Coordinator, Peer, [u64; 3], u64) {
    let (mut host, peer, [a, b, other]) = three_sessions();
    host.per_model = 3;
    let c = peer.open(&mut host, 6, "A");
    (host, peer, [a, b, c], other)
}

#[test]
fn regrants_and_late_arrivals_cannot_reopen_an_exhausted_round() {
    for (initial, resume) in [(1, 1), (0, 1), (1, 3)] {
        let (mut host, peer, sessions, _) = triple();
        host.max_sessions = 5;
        host.per_model = 4;
        let fourth = peer.open(&mut host, 7, "A");
        let now = Instant::now();
        for (id, session) in (10..).zip(sessions) {
            peer.generate(&mut host, id, session, Live, 6);
        }
        peer.generate(&mut host, 13, fourth, Live, initial);
        for turn in 0..6 {
            if turn >= resume {
                peer.grant(&mut host, 20, &[(13, 1)]);
                peer.frame(&mut host, 20, 1);
            }
            let expected: &[u64] = if (turn == 0 && initial != 0) || turn >= resume {
                &[10, 11, 12, 13]
            } else {
                &[10, 11, 12]
            };
            let rows = group(&mut host, now, expected);
            settle(&mut host, rows, |_| (Ok(step(false)), false));
            for &id in expected {
                peer.frame(&mut host, id, 2);
            }
        }
        assert!(host.next_work(CPU, now, &mut None).is_none());
        assert_eq!(host.clients[&1].slots, 0);
    }
}

#[test]
fn regrant_does_not_buy_a_second_publication_before_the_fifth_turn() {
    let (mut host, peer, sessions, _) = triple();
    host.max_sessions = 6;
    host.per_model = 5;
    let fourth = peer.open(&mut host, 7, "A");
    let fifth = peer.open(&mut host, 8, "A");
    let now = Instant::now();
    for (id, session) in (10..).zip(sessions) {
        peer.generate(&mut host, id, session, Live, 2);
    }
    peer.generate(&mut host, 13, fourth, Live, 1);
    peer.generate(&mut host, 14, fifth, Live, 2);
    let rows = group(&mut host, now, &[10, 11, 12, 13]);
    settle(&mut host, rows, |_| (Ok(step(false)), false));
    for id in 10..14 {
        peer.frame(&mut host, id, 2);
    }
    peer.grant(&mut host, 20, &[(13, 1)]);
    peer.frame(&mut host, 20, 1);
    let work = host.next_work(CPU, now, &mut None).expect("waiting fifth");
    assert_eq!(work.key.request, 14);
    assert!(matches!(work.action, Action::Generate(_)));
    reply(&mut host, CPU, work.key, Ok(step(false)));
    peer.frame(&mut host, 14, 2);
    let rows = group(&mut host, now, &[10, 11, 12, 13]);
    assert!(rows.iter().all(|row| row.start.is_none()));
}

#[test]
fn same_tier_fifth_and_other_resident_get_a_turn_before_the_next_round() {
    let (mut host, peer, [a, b, c], other) = triple();
    host.max_sessions = 6;
    host.per_model = 5;
    let fourth = peer.open(&mut host, 7, "A");
    let fifth = peer.open(&mut host, 8, "A");
    let now = Instant::now();
    for (id, session) in (10..).zip([a, b, c, fourth, fifth, other]) {
        peer.generate(&mut host, id, session, Live, 2);
    }
    for fresh in [true, false] {
        let rows = group(&mut host, now, &[10, 11, 12, 13]);
        assert!(rows.iter().all(|r| r.start.is_some() == fresh));
        settle(&mut host, rows, |_| (Ok(step(false)), false));
        for id in 10..14 {
            peer.frame(&mut host, id, 2);
        }
        for id in [14, 15] {
            let work = host
                .next_work(CPU, now, &mut None)
                .expect("remaining first turns");
            assert_eq!(work.key.request, id);
            assert!(!matches!(work.action, Action::Decode(_)));
            reply(&mut host, CPU, work.key, Ok(step(false)));
            peer.frame(&mut host, id, 2);
        }
    }
    assert!(host.next_work(CPU, now, &mut None).is_none());
}

#[test]
fn lower_tier_rotates_behind_incompatible_head_even_with_one_partner_permit() {
    let (mut host, peer, [a, b, c], other) = triple();
    let now = Instant::now();
    peer.generate(&mut host, 11, other, Speculative, 1);
    let due = suspend(&mut host, now, 11);
    peer.generate(&mut host, 10, a, Live, 4);
    peer.generate(&mut host, 12, b, Speculative, 1);
    peer.generate(&mut host, 13, c, Speculative, 2);
    for id in 0..DATA_CAPACITY - 3 {
        peer.grant(&mut host, 20 + id as u64, &[(11, 1)]);
    }
    for (i, partner) in [12, 13, 12, 13].into_iter().enumerate() {
        let at = if i == 0 { now } else { due };
        let rows = group(&mut host, at, &[10, partner]);
        assert_eq!(host.clients[&1].slots, DATA_CAPACITY);
        settle(&mut host, rows, |_| (Ok(step(false)), false));
        for j in 0..2 {
            peer.frame(&mut host, 20 + (2 * i + j) as u64, 1);
        }
        if i == 0 {
            host.credit(1, &[(12, 1)]).expect("regrant parked partner");
        }
    }
    let head = host.next_work(CPU, due, &mut None).expect("unblocked tier");
    assert_eq!(head.key.request, 11);
    assert!(matches!(head.action, Action::Poll));
}

#[test]
fn private_media_does_not_wait_for_text_or_steal_an_issued_single() {
    let (mut host, peer, [media, text, _]) = three_sessions();
    let now = Instant::now();
    peer.send(
        &mut host,
        6,
        10,
        media,
        Op::Generate {
            params: GenerateParams {
                output: OutputKind::Codes,
                advance: true,
                finish: false,
                max_steps: Some(2),
                sampling: Sampling::default(),
            },
            priority: Live,
            credits: 2,
        },
    );
    peer.generate(&mut host, 11, text, Speculative, 2);
    let due = suspend(&mut host, now, 10);
    let single = take(&mut host, now, 11);
    reply(&mut host, CPU, single, Ok(Outcome::Pending));
    let key = take(&mut host, due, 10);
    reply(&mut host, CPU, key, Ok(Outcome::Backbone));
    let Turn::Pending(at) = host.streams[&single].turn else {
        panic!("text retry")
    };
    let later = due.max(at);
    let work = host
        .next_work(CPU, later, &mut None)
        .expect("private text still busy");
    assert!(matches!(work.action, Action::Poll));
    assert_eq!(work.key, key);
    reply(&mut host, CPU, key, Ok(Outcome::Pending));
    host.streams.get_mut(&key).expect("sleeping").turn = Turn::Pending(later + RETRY);
    let resumed = take(&mut host, later, 11);
    reply(&mut host, CPU, resumed, Ok(step(false)));
    peer.frame(&mut host, 11, 2);
    let media = take(&mut host, later + RETRY, 10);
    reply(&mut host, CPU, media, Ok(Outcome::Backbone));
    let rows = group(&mut host, later + RETRY, &[10, 11]);
    assert!(rows.iter().all(|r| r.start.is_none()));
    settle(&mut host, rows, |key| {
        (
            Ok(if key.request == 10 {
                Outcome::Yielded
            } else {
                step(true)
            }),
            false,
        )
    });
    peer.frame(&mut host, 11, 2);
    peer.frame(&mut host, 11, 1);
    assert_eq!(host.clients[&1].slots, 1);
    assert_eq!(take(&mut host, later + RETRY, 10), media);
}

#[test]
fn joined_retries_share_deadline_reservations_and_reject_recycled_members() {
    for cancelled in [10, 11] {
        let (mut host, peer, ids, other) = triple();
        let now = Instant::now();
        for (id, session) in (10..).zip(ids) {
            peer.generate(&mut host, id, session, Speculative, u32::MAX);
        }
        let rows = group(&mut host, now, &[10, 11, 12]);
        assert!(rows.iter().all(|r| r.start.is_some()));
        settle(&mut host, rows, |_| (Ok(Outcome::Pending), true));
        let mut wake = None;
        assert!(host.next_work(CPU, now, &mut wake).is_none());
        let due = wake.expect("retry");
        for stream in host.streams.values() {
            assert!(matches!(stream.turn, Turn::Pending(at) if at == due));
        }
        peer.grant(&mut host, 15, &[(11, 1)]);
        peer.error(&mut host, 15, "resource_limit");
        peer.send(
            &mut host,
            9,
            16,
            0,
            Op::Cancel {
                request_id: cancelled,
            },
        );
        assert_eq!(host.clients[&1].slots, 2);
        let cancel = host.next_work(CPU, now, &mut None).expect("cancel");
        assert!(matches!(cancel.action, Action::Cancel));
        reply(&mut host, CPU, cancel.key, Ok(Outcome::Ack));
        peer.error(&mut host, cancelled, "cancelled");
        peer.frame(&mut host, 16, 1);
        let reused = if cancelled == 10 { ids[0] } else { ids[1] };
        peer.generate(&mut host, cancelled, reused, Speculative, 1);
        peer.generate(&mut host, 17, other, Live, 1);
        let high = take(&mut host, due, 17);
        reply(&mut host, CPU, high, Ok(step(false)));
        peer.frame(&mut host, 17, 2);
        let rows = group(&mut host, due, &[21 - cancelled, 12]);
        assert!(rows.iter().all(|r| r.start.is_none()));
        assert_eq!(host.clients[&1].slots, 2);
        settle(&mut host, rows, |_| (Ok(step(true)), false));
        for id in [21 - cancelled, 12] {
            peer.frame(&mut host, id, 2);
            peer.frame(&mut host, id, 1);
        }
        assert_eq!(host.clients[&1].slots, 0);
        let fresh = host.next_work(CPU, due, &mut None).expect("new request");
        assert_eq!(fresh.key.request, cancelled);
        assert!(matches!(fresh.action, Action::Generate(_)));
    }
}

#[test]
fn joined_retry_at_writer_limit_keeps_both_permits_and_refunds_empty_terminal() {
    let (mut host, peer, [a, b, _]) = three_sessions();
    let now = Instant::now();
    peer.generate(&mut host, 10, a, Live, 1);
    peer.generate(&mut host, 11, b, Speculative, 1);
    let rows = group(&mut host, now, &[10, 11]);
    settle(&mut host, rows, |_| (Ok(Outcome::Pending), true));
    let mut wake = None;
    assert!(host.next_work(CPU, now, &mut wake).is_none());
    for id in 2..DATA_CAPACITY {
        peer.grant(&mut host, 20 + id as u64, &[(11, 1)]);
    }
    let retry = group(&mut host, wake.expect("retry"), &[10, 11]);
    assert_eq!(host.clients[&1].slots, DATA_CAPACITY);
    assert!(retry.iter().all(|r| r.start.is_none()));
    settle(&mut host, retry, |key| {
        let outcome = if key.request == 10 {
            Outcome::Step(SessionStep::Generated {
                chunk: None,
                done: true,
            })
        } else {
            step(false)
        };
        (Ok(outcome), false)
    });
    assert_eq!(host.clients[&1].slots, DATA_CAPACITY);
    for id in 2..DATA_CAPACITY {
        peer.frame(&mut host, 20 + id as u64, 1);
    }
    peer.frame(&mut host, 10, 1);
    peer.frame(&mut host, 11, 2);
    assert_eq!(host.clients[&1].slots, 0);
    assert_eq!(
        host.streams[&Key {
            client: 1,
            request: 11
        }]
            .balance,
        u32::try_from(DATA_CAPACITY - 2).expect("bounded slots")
    );
}

#[test]
fn nonadvancing_and_private_peers_stay_unstarted_in_their_fifo_positions() {
    let (mut host, peer, [a, b, c], _) = triple();
    let now = Instant::now();
    peer.generate(&mut host, 10, a, Live, 1);
    for (request, session, output, advance) in [
        (11, b, OutputKind::Logits, false),
        (12, c, OutputKind::Pcm, true),
    ] {
        peer.send(
            &mut host,
            6,
            request,
            session,
            Op::Generate {
                params: GenerateParams {
                    output,
                    advance,
                    max_steps: Some(1),
                    sampling: Sampling::default(),
                    finish: false,
                },
                priority: Speculative,
                credits: 1,
            },
        );
    }
    for id in 10..=12 {
        let work = host
            .next_work(CPU, now, &mut None)
            .expect("independent turn");
        assert_eq!(work.key.request, id);
        assert!(matches!(work.action, Action::Generate(_)));
        assert_eq!(host.clients[&1].slots, 1);
        reply(&mut host, CPU, work.key, Ok(step(true)));
        peer.frame(&mut host, id, 2);
        peer.frame(&mut host, id, 1);
    }
}

#[test]
fn in_flight_cancel_settles_each_committed_chunk_before_or_instead_of_cancel() {
    let (mut host, peer, ids, _) = triple();
    let now = Instant::now();
    for (id, session) in (10..).zip(ids) {
        peer.generate(&mut host, id, session, Live, 1);
    }
    let rows = group(&mut host, now, &[10, 11, 12]);
    for request_id in [10, 11] {
        peer.send(&mut host, 9, request_id + 10, 0, Op::Cancel { request_id });
    }
    settle(&mut host, rows, |key| {
        (
            match key.request {
                12 => Err(Fault::BackendFailure),
                id => Ok(step(id == 11)),
            },
            false,
        )
    });
    peer.frame(&mut host, 10, 2);
    peer.frame(&mut host, 11, 2);
    peer.frame(&mut host, 11, 1);
    peer.error(&mut host, 21, "not_found");
    peer.error(&mut host, 12, "backend_failure");
    assert_eq!(host.clients[&1].slots, 0);
    let cancel = host.next_work(CPU, now, &mut None).expect("cancel");
    assert!(matches!(cancel.action, Action::Cancel));
    assert_eq!(cancel.key.request, 10);
    reply(&mut host, CPU, cancel.key, Ok(Outcome::Ack));
    peer.error(&mut host, 10, "cancelled");
    peer.frame(&mut host, 20, 1);
    assert!(!host.lanes[&CPU].failed);
    assert!(host.next_work(CPU, now, &mut None).is_none());
    assert_eq!(host.clients[&1].slots, 0);
}

#[test]
fn same_request_on_different_clients_survives_peer_disconnect_or_close() {
    for disconnect in [false, true] {
        let (mut host, peer, [a, _, _]) = three_sessions();
        host.per_model = 3;
        let other = Peer::connect(&mut host, 2);
        let b = other.open(&mut host, 1, "A");
        let now = Instant::now();
        peer.generate(&mut host, 10, a, Live, 1);
        other.generate(&mut host, 10, b, Live, 1);
        let rows = group(&mut host, now, &[10, 10]);
        assert_eq!((rows[0].key.client, rows[1].key.client), (1, 2));
        if disconnect {
            host.handle(Event::Disconnected { client: 2 })
                .expect("disconnect");
        } else {
            other.send(&mut host, 10, 11, b, Op::Close);
        }
        settle(&mut host, rows, |_| (Ok(Outcome::Yielded), true));
        let cancel = host.next_work(CPU, now, &mut None).expect("cancel");
        assert!(matches!(cancel.action, Action::Cancel));
        assert_eq!(cancel.session, b);
        reply(&mut host, CPU, cancel.key, Ok(Outcome::Ack));
        if !disconnect {
            other.error(&mut host, 10, "cancelled");
        }
        let survivor = host.next_work(CPU, now, &mut None).expect("sole survivor");
        assert!(matches!(survivor.action, Action::Poll));
        assert_eq!(survivor.session, a);
        reply(&mut host, CPU, survivor.key, Ok(step(true)));
        peer.frame(&mut host, 10, 2);
        peer.frame(&mut host, 10, 1);
        let close = host.next_work(CPU, now, &mut None).expect("deferred close");
        assert_eq!(close.session, b);
        assert!(matches!(close.action, Action::Close));
        reply(&mut host, CPU, close.key, Ok(Outcome::Ack));
        if !disconnect {
            other.frame(&mut host, 11, 1);
            assert_eq!(host.clients[&2].slots, 0);
        }
        assert_eq!(host.clients[&1].slots, 0);
        assert!(!host.sessions.contains_key(&b));
    }
}

#[test]
fn malformed_group_or_lane_loss_fails_all_before_any_publication() {
    for failure in 0..6 {
        let (mut host, peer, [a, b, _]) = three_sessions();
        let now = Instant::now();
        peer.generate(&mut host, 10, a, Live, 1);
        peer.generate(&mut host, 11, b, Live, 1);
        let rows = group(&mut host, now, &[10, 11]);
        let key = rows[0].key;
        let mut replies: Vec<_> = rows
            .into_iter()
            .map(|row| DecodeReply {
                key: row.key,
                session: row.session,
                result: Ok(step(true)),
                joined: false,
            })
            .collect();
        match failure {
            0 => replies[1].session = a,
            1 => replies.swap(0, 1),
            2 => replies[1].joined = true,
            3 => replies[1].result = Ok(Outcome::Decode(vec![])),
            4 => replies.truncate(1),
            _ => {
                host.handle(Event::LaneFailed(CPU)).expect("lane failure");
            }
        }
        if failure != 5 {
            reply(&mut host, CPU, key, Ok(Outcome::Decode(replies)));
        }
        assert!(host.lanes[&CPU].failed);
        peer.error(&mut host, 10, "backend_failure");
        peer.error(&mut host, 11, "backend_failure");
        assert_eq!(host.clients[&1].slots, 0);
        assert!(host.streams.is_empty());
    }
}
