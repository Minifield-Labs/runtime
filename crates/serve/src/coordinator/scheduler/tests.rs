#![allow(clippy::expect_used)]

use super::*;
mod coalescing;

use crate::coordinator::tests::{
    CPU, PRIMARY, distinct_sessions, pair_reply, paired_sessions, reply, step,
};
use crate::wire::Op;
use Priority::{Live, Speculative, Warmup};
use minifield_executor_core::session::InputChunk;

fn take(host: &mut Coordinator, now: Instant, request: u64) -> Key {
    let work = host.next_work(CPU, now, &mut None).expect("eligible turn");
    assert_eq!(work.key.request, request);
    work.key
}

fn suspend(host: &mut Coordinator, now: Instant, request: u64) -> Instant {
    let key = take(host, now, request);
    reply(host, CPU, key, Ok(Outcome::Pending));
    match host.streams[&key].turn {
        Turn::Pending(at) => Some(at),
        _ => None,
    }
    .expect("retry deadline")
}

#[test]
fn cooperative_yields_preserve_priority_and_rotate_only_after_publication() {
    for (tiers, expected) in [
        ([Warmup, Speculative, Live], [12, 12, 11, 11, 10, 10]),
        ([Live; 3], [10, 11, 12, 10, 11, 12]),
    ] {
        let (mut host, peer, ids) = distinct_sessions();
        for (request, (id, tier)) in (10..).zip(ids.into_iter().zip(tiers)) {
            peer.generate(&mut host, request, id, tier, 0);
        }
        peer.grant(&mut host, 13, &[(10, 2), (11, 2), (12, 2)]);
        peer.frame(&mut host, 13, 1);
        let now = Instant::now();
        for request in expected {
            let key = take(&mut host, now, request);
            for _ in 0..2 {
                reply(&mut host, CPU, key, Ok(Outcome::Yielded));
                let mut wake = None;
                let work = host
                    .next_work(CPU, now, &mut wake)
                    .expect("runnable continuation");
                assert_eq!(work.key, key);
                assert!(matches!(work.action, Action::Poll));
                assert_eq!(host.clients[&1].slots, 1);
                assert_eq!(wake, None);
            }
            reply(&mut host, CPU, key, Ok(step(false)));
            peer.frame(&mut host, request, 2);
        }
        assert!(host.next_work(CPU, now, &mut None).is_none());
        assert_eq!(host.clients[&1].slots, 0);
    }
}

#[test]
fn preemption_and_cancellation_at_a_cooperative_yield_return_each_reservation_once() {
    let (mut host, peer, [a, b, _]) = distinct_sessions();
    let now = Instant::now();
    peer.generate(&mut host, 10, a, Warmup, 1);
    let low = take(&mut host, now, 10);
    peer.generate(&mut host, 11, b, Live, 1);
    reply(&mut host, CPU, low, Ok(Outcome::Yielded));
    let high = take(&mut host, now, 11);
    assert_eq!(host.clients[&1].slots, 2);
    peer.send(&mut host, 9, 12, 0, Op::Cancel { request_id: 10 });
    assert_eq!(host.clients[&1].slots, 1);
    peer.send(&mut host, 9, 13, 0, Op::Cancel { request_id: 11 });
    reply(&mut host, CPU, high, Ok(Outcome::Yielded));
    assert_eq!(host.clients[&1].slots, 0);
    for key in [low, high] {
        let work = host
            .next_work(CPU, now, &mut None)
            .expect("retire generation");
        assert_eq!(work.key, key);
        assert!(matches!(work.action, Action::Cancel));
        reply(&mut host, CPU, key, Ok(Outcome::Ack));
        peer.error(&mut host, key.request, "cancelled");
        peer.frame(&mut host, key.request + 2, 1);
        peer.generate(&mut host, key.request, work.session, Live, 0);
    }
    assert!(host.next_work(CPU, now, &mut None).is_none());
    assert_eq!(host.clients[&1].slots, 0);
}

#[test]
fn paired_live_retries_once_in_place_then_yields_until_the_original_deadline() {
    let (mut host, peer, [a, b, c]) = paired_sessions();
    let now = Instant::now();
    peer.generate(&mut host, 5, a, Live, 1);
    peer.generate(&mut host, 6, b, Live, 1);
    let first = host.next_work(PRIMARY, now, &mut None).expect("first turn");
    assert_eq!(first.session, a);
    pair_reply(&mut host, first.key, Outcome::Pending, false);
    let Retry::Fallback(due) = host.streams[&first.key].retry else {
        panic!("missing original deadline");
    };

    // A control gets its normal turn, but the equal-tier peer hasn't overtaken us.
    peer.send(&mut host, 5, 7, c, Op::Prefill(InputChunk::Tokens(vec![1])));
    let control = host.next_work(PRIMARY, now, &mut None).expect("prefill");
    assert!(matches!(control.action, Action::Prefill(_)));
    pair_reply(
        &mut host,
        control.key,
        Outcome::Step(SessionStep::Prefilled),
        false,
    );
    peer.frame(&mut host, 7, 1);
    let poll = |host: &mut Coordinator, at| {
        let work = host.next_work(PRIMARY, at, &mut None).expect("live poll");
        assert_eq!(work.key, first.key);
        assert!(matches!(work.action, Action::Poll));
        assert_eq!(host.clients[&work.key.client].slots, 1);
    };
    poll(&mut host, now);
    pair_reply(&mut host, first.key, Outcome::Pending, false);
    let mut wake = None;
    let other = host.next_work(PRIMARY, now, &mut wake).expect("ready peer");
    assert_eq!(other.session, b);
    assert_eq!(wake, Some(due));
    pair_reply(&mut host, other.key, step(false), false);
    peer.frame(&mut host, 6, 2);
    let before = due
        .checked_sub(Duration::from_nanos(1))
        .expect("before deadline");
    assert!(host.next_work(PRIMARY, before, &mut None).is_none());

    // The timed poll and each progress boundary rearm one immediate attempt.
    for outcome in [Outcome::Yielded, Outcome::Backbone, step(false)] {
        poll(&mut host, due);
        pair_reply(&mut host, first.key, Outcome::Pending, false);
        poll(&mut host, due);
        pair_reply(&mut host, first.key, outcome, false);
    }
    peer.frame(&mut host, 5, 2);
    assert!(host.next_work(PRIMARY, due, &mut None).is_none());
    peer.grant(&mut host, 8, &[(5, 1)]);
    peer.frame(&mut host, 8, 1);
    poll(&mut host, due);
    pair_reply(&mut host, first.key, Outcome::Pending, false);
    poll(&mut host, due);
    pair_reply(&mut host, first.key, step(true), false);
    peer.frame(&mut host, 5, 2);
    peer.frame(&mut host, 5, 1);
    assert_eq!(host.clients[&first.key.client].slots, 0);
}

#[test]
fn paired_lower_tiers_wait_and_stage_release_rearms_live_retry() {
    let (mut host, peer, [a, b, c]) = paired_sessions();
    let now = Instant::now();
    let next = |host: &mut Coordinator, request| {
        let work = host
            .next_work(PRIMARY, now, &mut None)
            .expect("paired turn");
        assert_eq!(work.key.request, request);
        work
    };
    for (request, session, priority) in [(5, a, Warmup), (6, b, Speculative)] {
        peer.generate(&mut host, request, session, priority, 1);
        let work = next(&mut host, request);
        pair_reply(&mut host, work.key, Outcome::Pending, session == b);
        assert!(host.next_work(PRIMARY, now, &mut None).is_none());
    }
    peer.generate(&mut host, 7, c, Live, 1);
    let live = next(&mut host, 7);
    pair_reply(&mut host, live.key, Outcome::Pending, true);
    assert!(matches!(next(&mut host, 7).action, Action::Poll));
    pair_reply(&mut host, live.key, Outcome::WaitingForStage, true);
    assert!(host.next_work(PRIMARY, now, &mut None).is_none());

    let cancel = |host: &mut Coordinator, request_id| {
        peer.send(host, 9, 8, 0, Op::Cancel { request_id });
        let work = next(host, request_id);
        assert!(matches!(work.action, Action::Cancel));
        pair_reply(host, work.key, Outcome::Ack, false);
        peer.error(host, request_id, "cancelled");
        peer.frame(host, 8, 1);
    };
    cancel(&mut host, 6);
    assert!(matches!(next(&mut host, 7).action, Action::Poll));
    pair_reply(&mut host, live.key, Outcome::Pending, false);
    assert!(matches!(next(&mut host, 7).action, Action::Poll));
    pair_reply(&mut host, live.key, Outcome::Pending, false);
    cancel(&mut host, 7);
    assert_eq!(host.clients[&live.key.client].slots, 1);
    assert!(host.next_work(PRIMARY, now, &mut None).is_none());
}

#[test]
fn sleeping_prefix_yields_to_peers_without_reversing_the_next_round() {
    let (mut host, peer, ids) = distinct_sessions();
    for (request, id) in (10..).zip(ids) {
        peer.generate(&mut host, request, id, Live, 2);
    }
    // Freeze selection before any of the replies set their retry deadlines.
    let now = Instant::now();
    let first = suspend(&mut host, now, 10);
    let second = suspend(&mut host, now, 11);
    let mut wake = None;
    let work = host.next_work(CPU, now, &mut wake).expect("ready peer");
    assert_eq!(work.key.request, 12);
    assert_eq!(wake, Some(first));
    reply(&mut host, CPU, work.key, Ok(step(false)));
    peer.frame(&mut host, 12, 2);
    assert_eq!(host.clients[&1].slots, 2);

    // Both are due. Only a publication rotates an unfinished turn.
    let retry = suspend(&mut host, second, 10);
    for request in [10, 11, 12, 10, 11] {
        let work = host.next_work(CPU, retry, &mut None).expect("next turn");
        assert_eq!(work.key.request, request);
        assert!(matches!(work.action, Action::Poll));
        reply(&mut host, CPU, work.key, Ok(step(false)));
        peer.frame(&mut host, request, 2);
    }
    assert!(host.next_work(CPU, retry, &mut None).is_none());
    assert_eq!(host.clients[&1].slots, 0);
}

#[test]
fn a_later_peer_can_retry_first_without_stealing_the_sleepers_place() {
    let (mut host, peer, [a, b, _]) = distinct_sessions();
    let now = Instant::now();
    peer.generate(&mut host, 10, a, Live, 1);
    peer.generate(&mut host, 11, b, Live, 1);
    suspend(&mut host, now, 10);
    let due = suspend(&mut host, now, 11);
    // Force distinct deadlines even on a coarse monotonic clock.
    let key = take(&mut host, due, 10);
    reply(&mut host, CPU, key, Ok(Outcome::Pending));
    let later = due + RETRY;
    host.streams.get_mut(&key).expect("sleeper").turn = Turn::Pending(later);
    let mut wake = None;
    let work = host.next_work(CPU, due, &mut wake).expect("due peer");
    assert_eq!(work.key.request, 11);
    assert!(matches!(work.action, Action::Poll));
    assert_eq!(wake, Some(later));
    reply(&mut host, CPU, work.key, Ok(Outcome::Pending));
    assert_eq!(take(&mut host, later, 10), key);
    assert_eq!(host.clients[&1].slots, 2);
}

#[test]
fn all_sleeping_uses_earliest_deadline_across_tiers_and_resumes_at_equality() {
    let (mut host, peer, [a, b, c]) = distinct_sessions();
    let now = Instant::now();
    peer.generate(&mut host, 10, a, Speculative, 1);
    let first = suspend(&mut host, now, 10);
    peer.generate(&mut host, 11, b, Live, 1);
    peer.generate(&mut host, 12, c, Warmup, 1);
    let high = suspend(&mut host, now, 11);
    let last = suspend(&mut host, now, 12);
    for initial in [None, Some(last), Some(now)] {
        let mut wake = initial;
        assert!(host.next_work(CPU, now, &mut wake).is_none());
        assert_eq!(wake, Some(initial.unwrap_or(first).min(first)));
        assert_eq!(host.clients[&1].slots, 3);
    }
    // A full writer cannot block an already reserved turn or charge it twice.
    for i in 3..DATA_CAPACITY {
        peer.grant(&mut host, 20 + i as u64, &[(12, 1)]);
    }
    let resumed = host.next_work(CPU, high, &mut None).expect("due live turn");
    assert_eq!(resumed.key.request, 11);
    assert!(matches!(resumed.action, Action::Poll));
    assert_eq!(host.clients[&1].slots, DATA_CAPACITY);
    reply(&mut host, CPU, resumed.key, Ok(step(false)));
    let key = take(&mut host, last, 10);
    reply(&mut host, CPU, key, Ok(step(false)));
    take(&mut host, last, 12);
}

#[test]
fn writer_resume_preserves_multiple_sleepers_and_cancel_unlinks_before_reuse() {
    let (mut host, peer, [a, b, c]) = distinct_sessions();
    let now = Instant::now();
    peer.generate(&mut host, 10, a, Live, 1);
    peer.generate(&mut host, 11, b, Live, 1);
    peer.generate(&mut host, 12, c, Live, 1);
    suspend(&mut host, now, 10);
    let due = suspend(&mut host, now, 11);
    for i in 2..DATA_CAPACITY {
        peer.grant(&mut host, 20 + i as u64, &[(12, 1)]);
    }
    assert!(host.next_work(CPU, now, &mut None).is_none());
    peer.frame(&mut host, 22, 1);
    let key = take(&mut host, due, 10);
    reply(&mut host, CPU, key, Ok(step(false)));
    suspend(&mut host, due, 11);
    peer.send(&mut host, 9, 40, 0, Op::Cancel { request_id: 11 });
    let cancel = host.next_work(CPU, now, &mut None).expect("cancel sleeper");
    assert!(matches!(cancel.action, Action::Cancel));
    reply(&mut host, CPU, cancel.key, Ok(Outcome::Ack));
    for i in 3..DATA_CAPACITY {
        peer.frame(&mut host, 20 + i as u64, 1);
    }
    peer.frame(&mut host, 10, 2);
    peer.error(&mut host, 11, "cancelled");
    peer.frame(&mut host, 40, 1);
    assert_eq!(host.clients[&1].slots, 0);
    peer.generate(&mut host, 11, b, Warmup, 0);
    let key = take(&mut host, due, 12);
    reply(&mut host, CPU, key, Ok(step(true)));
    assert!(host.next_work(CPU, due, &mut None).is_none());
    peer.grant(&mut host, 41, &[(11, 1)]);
    let work = host.next_work(CPU, due, &mut None).expect("new request");
    assert_eq!(work.session, b);
    assert!(matches!(work.action, Action::Generate(_)));
}

#[test]
fn ready_writer_and_waiting_cancellations_cannot_activate_reused_ids() {
    let (mut host, peer, [a, b, c]) = distinct_sessions();
    let now = Instant::now();
    peer.send(&mut host, 5, 9, a, Op::Prefill(InputChunk::Tokens(vec![1])));
    let prefill = take(&mut host, now, 9);
    peer.generate(&mut host, 10, a, Live, 1);
    peer.generate(&mut host, 11, b, Live, 1);
    for request_id in [10, 11] {
        peer.send(&mut host, 9, 20, 0, Op::Cancel { request_id });
        peer.error(&mut host, request_id, "cancelled");
        peer.frame(&mut host, 20, 1);
    }
    peer.generate(&mut host, 10, b, Warmup, 0);
    peer.generate(&mut host, 11, c, Warmup, 0);
    reply(
        &mut host,
        CPU,
        prefill,
        Ok(Outcome::Step(SessionStep::Prefilled)),
    );
    peer.frame(&mut host, 9, 1);
    assert!(host.next_work(CPU, now, &mut None).is_none());
    peer.generate(&mut host, 12, a, Live, 1);
    for i in 0..DATA_CAPACITY {
        peer.grant(&mut host, 30 + i as u64, &[(12, 1)]);
    }
    assert!(host.next_work(CPU, now, &mut None).is_none());
    peer.send(&mut host, 9, 20, 0, Op::Cancel { request_id: 12 });
    // The reader can submit the reused ID before delayed Written events
    // release the old writer backlog. They must not unpark its replacement.
    peer.generate(&mut host, 12, a, Live, 0);
    for i in 0..DATA_CAPACITY {
        peer.frame(&mut host, 30 + i as u64, 1);
    }
    peer.error(&mut host, 12, "cancelled");
    peer.frame(&mut host, 20, 1);
    assert!(host.next_work(CPU, now, &mut None).is_none());
    peer.grant(&mut host, 50, &[(10, 1), (11, 1), (12, 1)]);
    for (request, session) in [(12, a), (10, b), (11, c)] {
        let work = host.next_work(CPU, now, &mut None).expect("new generation");
        assert_eq!((work.key.request, work.session), (request, session));
        reply(&mut host, CPU, work.key, Ok(step(false)));
    }
    assert!(host.next_work(CPU, now, &mut None).is_none());
}
