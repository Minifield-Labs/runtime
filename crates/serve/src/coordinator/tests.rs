#![allow(clippy::expect_used)]

use super::scheduler::DATA_CAPACITY;
use super::*;
use crate::api::Stats;
use minifield_executor_core::session::{
    GenerateParams, InputChunk, OutputChunk, OutputKind, Sampling,
};
use std::sync::mpsc::sync_channel;
use std::time::Duration;

const CPU: Device = Device::Cpu;
const OTHER: Device = Device::Cuda(1);

fn coordinator(devices: &[Device]) -> Coordinator {
    Coordinator::new(&Config {
        socket: "unused".into(),
        limits: devices.iter().map(|&device| (device, 1 << 20)).collect(),
        max_sessions: 4,
        max_sessions_per_model: 2,
    })
    .expect("valid baseline")
}

// Exercise the coordinator's two channel boundaries, controlling each yield explicitly.
struct Peer {
    id: u64,
    frames: Receiver<Frame>,
    _socket: UnixStream,
}

impl Peer {
    fn connect(host: &mut Coordinator, id: u64) -> Self {
        let (writer, frames) = sync_channel(WRITER_CAPACITY);
        let (stream, socket) = UnixStream::pair().expect("socket pair");
        host.handle(Event::Connected {
            client: id,
            writer,
            stream,
        })
        .expect("connect");
        Self {
            id,
            frames,
            _socket: socket,
        }
    }

    fn send(&self, host: &mut Coordinator, op: u8, request_id: u64, session_id: u64, body: Op) {
        let header = Header {
            op,
            request_id,
            session_id,
            flags: 0,
            payload_len: 0,
        };
        host.handle(Event::Request {
            client: self.id,
            request: Request { header, body },
        })
        .expect("request");
    }

    fn frame(&self, host: &mut Coordinator, request: u64, flags: u16) -> Vec<u8> {
        let mut bytes = Vec::new();
        self.frames
            .try_recv()
            .expect("published frame")
            .write_to(&mut bytes)
            .expect("encode");
        assert_eq!(bytes[6..8], flags.to_le_bytes());
        assert_eq!(bytes[8..16], request.to_le_bytes());
        host.handle(Event::Written { client: self.id })
            .expect("return slot");
        bytes
    }

    fn error(&self, host: &mut Coordinator, request: u64, code: &str) {
        let bytes = self.frame(host, request, 5);
        let body: serde_json::Value = serde_json::from_slice(&bytes[28..]).expect("error object");
        assert_eq!(body["code"], code);
    }

    fn start_load(&self, host: &mut Coordinator, request: u64, device: Device, name: &str) -> Work {
        self.send(
            host,
            1,
            request,
            0,
            Op::Load {
                model_id: name.to_owned(),
                device,
                path: "bundle".into(),
            },
        );
        let work = next(host, device);
        assert!(matches!(&work.action, Action::Load { model_id, .. } if model_id == name));
        work
    }

    fn load(&self, host: &mut Coordinator, request: u64, name: &str) {
        let work = self.start_load(host, request, CPU, name);
        reply(host, CPU, work.key, Ok(loaded()));
        self.frame(host, request, 1);
    }

    fn request_open(&self, host: &mut Coordinator, request: u64, name: &str) {
        self.send(
            host,
            4,
            request,
            0,
            Op::Open {
                model_id: name.to_owned(),
                max_tokens: None,
            },
        );
    }

    fn open(&self, host: &mut Coordinator, request: u64, name: &str) -> u64 {
        self.request_open(host, request, name);
        let work = next(host, CPU);
        assert!(matches!(
            work.action,
            Action::Open {
                max_tokens: 128,
                ..
            }
        ));
        reply(host, CPU, work.key, Ok(Outcome::Ack));
        let bytes = self.frame(host, request, 1);
        assert_ne!(work.session, 0);
        assert_eq!(bytes[16..24], work.session.to_le_bytes());
        work.session
    }

    fn generate(
        &self,
        host: &mut Coordinator,
        request: u64,
        session: u64,
        priority: Priority,
        credits: u32,
    ) {
        let params = GenerateParams {
            output: OutputKind::Tokens,
            max_steps: Some(20),
            sampling: Sampling::default(),
            advance: true,
            finish: false,
        };
        self.send(
            host,
            6,
            request,
            session,
            Op::Generate {
                params,
                priority,
                credits,
            },
        );
    }

    fn grant(&self, host: &mut Coordinator, request: u64, grants: &[(u64, u32)]) {
        self.send(
            host,
            11,
            request,
            0,
            Op::Credit {
                grants: grants.to_vec(),
            },
        );
    }
}

fn loaded() -> Outcome {
    Outcome::Loaded {
        inputs: vec!["tokens"],
        outputs: vec!["tokens"],
        max_tokens: 128,
        sample_rate: Some(8000),
        resident_bytes: 321,
    }
}

fn poll(host: &mut Coordinator, device: Device) -> Option<Work> {
    host.advance();
    host.next_work(device, Instant::now() + Duration::from_secs(1), &mut None)
}

fn next(host: &mut Coordinator, device: Device) -> Work {
    poll(host, device).expect("eligible work")
}

fn reply(host: &mut Coordinator, device: Device, key: Key, result: Result<Outcome, Fault>) {
    let stats = Stats {
        resident_bytes: u64::MAX,
        peak_bytes: u64::MAX,
        adapter: None,
    };
    host.handle(Event::Completed(Reply {
        device,
        key,
        result,
        stats,
    }))
    .expect("lane reply");
    host.advance();
}

fn step(done: bool) -> Outcome {
    Outcome::Step(SessionStep::Generated {
        chunk: Some(OutputChunk::Token(7)),
        done,
    })
}

fn three_sessions() -> (Coordinator, Peer, [u64; 3]) {
    let mut host = coordinator(&[CPU]);
    let peer = Peer::connect(&mut host, 1);
    peer.load(&mut host, 1, "A");
    peer.load(&mut host, 2, "B");
    let ids = [
        peer.open(&mut host, 3, "A"),
        peer.open(&mut host, 4, "A"),
        peer.open(&mut host, 5, "B"),
    ];
    (host, peer, ids)
}

#[test]
fn simultaneous_release_rotates_streams_not_models_and_preserves_partial_turns() {
    use Priority::{Live, Speculative, Warmup};
    for (priorities, expected) in [
        ([Live; 3], [10, 11, 12, 10, 11, 12, 10, 11, 12]),
        (
            [Warmup, Live, Speculative],
            [11, 11, 11, 12, 12, 12, 10, 10, 10],
        ),
        (
            [Speculative, Live, Speculative],
            [11, 11, 11, 10, 12, 10, 12, 10, 12],
        ),
    ] {
        let (mut host, peer, ids) = three_sessions();
        for ((id, priority), request) in ids.into_iter().zip(priorities).zip(10..) {
            peer.generate(&mut host, request, id, priority, 0);
        }
        assert!(poll(&mut host, CPU).is_none());
        peer.grant(&mut host, 13, &[(10, 3), (11, 3), (12, 3)]);
        peer.frame(&mut host, 13, 1);
        let mut remaining = BTreeMap::from([(10, 3), (11, 3), (12, 3)]);
        for request in expected {
            let work = next(&mut host, CPU);
            assert_eq!(work.key.request, request);
            if request == 11 {
                reply(&mut host, CPU, work.key, Ok(Outcome::Pending));
                let resumed = next(&mut host, CPU);
                assert!(matches!(resumed.action, Action::Poll));
                assert_eq!(resumed.key.request, request);
            }
            let count = remaining.get_mut(&request).expect("stream");
            *count -= 1;
            reply(&mut host, CPU, work.key, Ok(step(*count == 0)));
            peer.frame(&mut host, request, 2);
            if *count == 0 {
                peer.frame(&mut host, request, 1);
            }
        }
        assert!(poll(&mut host, CPU).is_none());
        assert!(peer.frames.try_recv().is_err());
        assert_eq!(host.clients[&1].slots, 0);
    }
}

#[test]
fn parked_live_does_not_block_then_preempts_and_resumes_exact_partial_turn() {
    let (mut host, peer, [a, b, c]) = three_sessions();
    peer.generate(&mut host, 10, a, Priority::Warmup, 1);
    peer.generate(&mut host, 11, b, Priority::Warmup, 1);
    peer.generate(&mut host, 12, c, Priority::Live, 0);
    let first = next(&mut host, CPU);
    assert_eq!(first.session, a);
    reply(&mut host, CPU, first.key, Ok(Outcome::Pending));
    peer.grant(&mut host, 13, &[(12, 1)]);
    peer.frame(&mut host, 13, 1);
    let high = next(&mut host, CPU);
    assert_eq!(high.session, c);
    reply(&mut host, CPU, high.key, Ok(step(false)));
    peer.frame(&mut host, 12, 2);
    let resumed = next(&mut host, CPU);
    assert_eq!(resumed.session, a);
    assert!(matches!(resumed.action, Action::Poll));
    reply(&mut host, CPU, resumed.key, Ok(step(false)));
    peer.frame(&mut host, 10, 2);
    assert_eq!(next(&mut host, CPU).session, b);
}

#[test]
fn invalid_grants_are_atomic_including_reserved_credit_and_foreign_ids() {
    let (mut host, peer, [a, b, _]) = three_sessions();
    let other = Peer::connect(&mut host, 2);
    let session = other.open(&mut host, 1, "B");
    other.generate(&mut host, 10, session, Priority::Live, 0);
    peer.generate(&mut host, 10, a, Priority::Live, 0);
    peer.generate(&mut host, 11, b, Priority::Speculative, u32::MAX);
    let work = next(&mut host, CPU);
    reply(&mut host, CPU, work.key, Ok(Outcome::Pending));
    for (id, grant, code) in [
        (12, (11, 1), "resource_limit"),
        (13, (89, 1), "not_found"),
        (14, (10, 2), "invalid_request"),
        (15, (11, 0), "invalid_request"),
    ] {
        peer.grant(&mut host, id, &[(10, 1), grant]);
        peer.error(&mut host, id, code);
    }
    other.grant(&mut host, 11, &[(11, 1)]);
    other.error(&mut host, 11, "not_found");
    assert_eq!(next(&mut host, CPU).session, b);
    reply(&mut host, CPU, work.key, Ok(step(false)));
    peer.frame(&mut host, 11, 2);
    peer.grant(&mut host, 16, &[(11, 1)]);
    peer.frame(&mut host, 16, 1);
    other.grant(&mut host, 12, &[(10, 1)]);
    other.frame(&mut host, 12, 1);
    assert_eq!(next(&mut host, CPU).session, session);
}

#[test]
fn cancel_parked_pending_and_in_flight_settles_once_and_returns_reservations() {
    let (mut host, peer, [session, _, _]) = three_sessions();
    peer.generate(&mut host, 10, session, Priority::Live, 0);
    peer.send(&mut host, 9, 11, 0, Op::Cancel { request_id: 10 });
    peer.error(&mut host, 10, "cancelled");
    peer.frame(&mut host, 11, 1);
    assert!(poll(&mut host, CPU).is_none());
    for (id, result) in [(12, Outcome::Pending), (14, step(false)), (16, step(true))] {
        peer.generate(&mut host, id, session, Priority::Live, 1);
        let work = next(&mut host, CPU);
        assert!(matches!(work.action, Action::Generate(_)));
        peer.send(&mut host, 9, id + 1, 0, Op::Cancel { request_id: id });
        assert!(poll(&mut host, CPU).is_none());
        reply(&mut host, CPU, work.key, Ok(result));
        if id != 12 {
            peer.frame(&mut host, id, 2);
        }
        if id == 16 {
            peer.frame(&mut host, id, 1);
            peer.error(&mut host, id + 1, "not_found");
        } else {
            let cancel = next(&mut host, CPU);
            assert!(matches!(cancel.action, Action::Cancel));
            reply(&mut host, CPU, cancel.key, Ok(Outcome::Ack));
            peer.error(&mut host, id, "cancelled");
            peer.frame(&mut host, id + 1, 1);
        }
        assert_eq!(host.clients[&1].slots, 0);
        assert!(peer.frames.try_recv().is_err());
    }
    peer.send(&mut host, 9, 20, 0, Op::Cancel { request_id: 16 });
    peer.error(&mut host, 20, "not_found");
}

#[test]
fn saturated_requests_leave_one_slot_for_credit_cancel_and_close() {
    let mut host = coordinator(&[CPU]);
    host.max_sessions = MAX_ACTIVE;
    host.per_model = MAX_ACTIVE;
    let peer = Peer::connect(&mut host, 1);
    peer.load(&mut host, 1, "A");
    let spare = peer.open(&mut host, 2, "A");
    for i in 0..(MAX_ACTIVE - 1) as u64 {
        let session = peer.open(&mut host, 3 + i, "A");
        peer.generate(&mut host, 1000 + i, session, Priority::Live, 0);
    }
    assert!(poll(&mut host, CPU).is_none());
    peer.generate(&mut host, 2000, spare, Priority::Live, 0);
    peer.error(&mut host, 2000, "resource_limit");

    peer.grant(&mut host, 2001, &[(1000, 1)]);
    peer.frame(&mut host, 2001, 1);
    let work = next(&mut host, CPU);
    assert_eq!(work.key.request, 1000);
    reply(&mut host, CPU, work.key, Ok(step(false)));
    peer.frame(&mut host, 1000, 2);

    peer.send(&mut host, 9, 2002, 0, Op::Cancel { request_id: 1000 });
    let cancel = next(&mut host, CPU);
    assert!(matches!(cancel.action, Action::Cancel));
    // The asynchronous Cancel now occupies the last request slot.
    peer.grant(&mut host, 2003, &[(1001, 1)]);
    peer.error(&mut host, 2003, "resource_limit");
    reply(&mut host, CPU, cancel.key, Ok(Outcome::Ack));
    peer.error(&mut host, 1000, "cancelled");
    peer.frame(&mut host, 2002, 1);

    peer.generate(&mut host, 2004, spare, Priority::Live, 0);
    peer.send(&mut host, 10, 2005, spare, Op::Close);
    peer.error(&mut host, 2004, "cancelled");
    let close = next(&mut host, CPU);
    assert!(matches!(close.action, Action::Close));
    reply(&mut host, CPU, close.key, Ok(Outcome::Ack));
    peer.frame(&mut host, 2005, 1);
    assert!(poll(&mut host, CPU).is_none());
}

#[test]
fn one_writer_permit_at_a_time_rotates_equal_tier_streams() {
    let (mut host, peer, [a, b, _]) = three_sessions();
    peer.generate(&mut host, 10, a, Priority::Live, 20);
    for _ in 1..DATA_CAPACITY {
        let work = next(&mut host, CPU);
        reply(&mut host, CPU, work.key, Ok(step(false)));
    }
    peer.generate(&mut host, 11, b, Priority::Live, 20);
    for request in [10, 11, 10, 11, 10, 11] {
        let work = next(&mut host, CPU);
        assert_eq!(work.key.request, request);
        reply(&mut host, CPU, work.key, Ok(step(false)));
        assert!(poll(&mut host, CPU).is_none());
        // Each Written returns just one slot from the original backlog.
        peer.frame(&mut host, 10, 2);
    }
}

#[test]
fn writer_wakeup_restores_queue_order_behind_an_unfinished_turn() {
    let (mut host, peer, [a, b, _]) = three_sessions();
    let other = Peer::connect(&mut host, 2);
    let c = other.open(&mut host, 1, "B");
    peer.generate(&mut host, 10, a, Priority::Live, 20);
    for _ in 1..DATA_CAPACITY {
        let work = next(&mut host, CPU);
        reply(&mut host, CPU, work.key, Ok(step(false)));
    }
    other.generate(&mut host, 2, c, Priority::Live, 1);
    peer.generate(&mut host, 11, b, Priority::Live, 1);
    // The grant reply fills the writer. Selection parks A, then starts C
    // before reaching B, which shares A's writer.
    peer.grant(&mut host, 12, &[(11, 1)]);
    let work = next(&mut host, CPU);
    assert_eq!(work.session, c);
    reply(&mut host, CPU, work.key, Ok(Outcome::Pending));
    peer.frame(&mut host, 10, 2);
    assert_eq!(next(&mut host, CPU).session, c);
    reply(&mut host, CPU, work.key, Ok(step(true)));
    assert_eq!(next(&mut host, CPU).session, a);
}

#[test]
fn writer_capacity_parks_only_that_client_and_preserves_terminal_room() {
    let (mut host, peer, [session, _, _]) = three_sessions();
    let other = Peer::connect(&mut host, 2);
    let second = other.open(&mut host, 1, "B");
    peer.generate(&mut host, 10, session, Priority::Live, 20);
    for _ in 0..DATA_CAPACITY {
        let work = next(&mut host, CPU);
        reply(&mut host, CPU, work.key, Ok(step(false)));
    }
    assert!(poll(&mut host, CPU).is_none());
    other.generate(&mut host, 10, second, Priority::Warmup, 1);
    let work = next(&mut host, CPU);
    assert_eq!(work.session, second);
    reply(&mut host, CPU, work.key, Ok(step(true)));
    other.frame(&mut host, 10, 2);
    other.frame(&mut host, 10, 1);
    peer.frame(&mut host, 10, 2);
    let resumed = next(&mut host, CPU);
    assert_eq!(resumed.session, session);
    reply(&mut host, CPU, resumed.key, Ok(step(false)));
    assert!(poll(&mut host, CPU).is_none());
    peer.send(&mut host, 9, 11, 0, Op::Cancel { request_id: 10 });
    let cancel = next(&mut host, CPU);
    reply(&mut host, CPU, cancel.key, Ok(Outcome::Ack));
    for _ in 0..DATA_CAPACITY {
        peer.frame(&mut host, 10, 2);
    }
    peer.error(&mut host, 10, "cancelled");
    peer.frame(&mut host, 11, 1);
    assert_eq!(host.clients[&1].slots, 0);
}

#[test]
fn unused_reservations_return_on_pending_cancel_empty_terminal_and_error() {
    let (mut host, peer, [session, _, _]) = three_sessions();
    peer.generate(&mut host, 10, session, Priority::Live, 1);
    let started = next(&mut host, CPU);
    reply(&mut host, CPU, started.key, Ok(Outcome::Pending));
    assert_eq!(host.clients[&1].slots, 1);
    peer.send(&mut host, 9, 11, 0, Op::Cancel { request_id: 10 });
    peer.send(&mut host, 7, 12, session, Op::Snapshot);
    let cancel = next(&mut host, CPU);
    assert!(matches!(cancel.action, Action::Cancel));
    assert_eq!(host.clients[&1].slots, 0);
    reply(&mut host, CPU, cancel.key, Ok(Outcome::Ack));
    peer.error(&mut host, 10, "cancelled");
    peer.frame(&mut host, 11, 1);
    let snapshot = next(&mut host, CPU);
    assert!(matches!(snapshot.action, Action::Snapshot));
    reply(&mut host, CPU, snapshot.key, Ok(Outcome::Snapshot(9)));
    peer.frame(&mut host, 12, 1);
    peer.generate(&mut host, 13, session, Priority::Live, 1);
    let empty = next(&mut host, CPU);
    reply(
        &mut host,
        CPU,
        empty.key,
        Ok(Outcome::Step(SessionStep::Generated {
            chunk: None,
            done: true,
        })),
    );
    peer.frame(&mut host, 13, 1);
    peer.generate(&mut host, 14, session, Priority::Live, 1);
    let failed = next(&mut host, CPU);
    reply(&mut host, CPU, failed.key, Err(Fault::ResourceLimit));
    peer.error(&mut host, 14, "resource_limit");
    assert_eq!(host.clients[&1].slots, 0);
    assert!(poll(&mut host, CPU).is_none());
}

#[test]
fn snapshots_are_bounded_owned_and_map_wire_ids_to_the_correct_lane_id() {
    let (mut host, peer, [session, other, _]) = three_sessions();
    let mut first = 0;
    for id in 10..74 {
        peer.send(&mut host, 7, id, session, Op::Snapshot);
        let work = next(&mut host, CPU);
        reply(&mut host, CPU, work.key, Ok(Outcome::Snapshot(700 + id)));
        let frame = peer.frame(&mut host, id, 1);
        let decoded: serde_json::Value = serde_json::from_slice(&frame[28..]).expect("snapshot");
        let wire = decoded["snapshot_id"].as_u64().expect("id");
        if id == 10 {
            first = wire;
        }
        assert_ne!(wire, 0);
    }
    peer.send(&mut host, 7, 74, session, Op::Snapshot);
    peer.error(&mut host, 74, "resource_limit");
    peer.send(&mut host, 8, 75, other, Op::Restore { snapshot_id: first });
    peer.error(&mut host, 75, "not_found");
    peer.send(
        &mut host,
        8,
        76,
        session,
        Op::Restore { snapshot_id: first },
    );
    let work = next(&mut host, CPU);
    assert!(matches!(work.action, Action::Restore(710)));
    reply(&mut host, CPU, work.key, Ok(Outcome::Ack));
    peer.frame(&mut host, 76, 1);
}

#[test]
fn pending_open_failure_disconnect_and_lane_loss_release_exact_capacity() {
    let mut host = coordinator(&[CPU]);
    let peer = Peer::connect(&mut host, 1);
    let other = Peer::connect(&mut host, 2);
    peer.load(&mut host, 1, "A");
    peer.request_open(&mut host, 2, "A");
    let first = next(&mut host, CPU);
    peer.request_open(&mut host, 3, "A");
    other.request_open(&mut host, 1, "A");
    other.error(&mut host, 1, "resource_limit");
    reply(&mut host, CPU, first.key, Err(Fault::ResourceLimit));
    peer.error(&mut host, 2, "resource_limit");
    let second = next(&mut host, CPU);
    host.handle(Event::Disconnected { client: 1 })
        .expect("disconnect");
    reply(&mut host, CPU, second.key, Ok(Outcome::Ack));
    let close = next(&mut host, CPU);
    assert_eq!(close.session, second.session);
    assert!(matches!(close.action, Action::Close));
    reply(&mut host, CPU, close.key, Ok(Outcome::Ack));
    let a = other.open(&mut host, 2, "A");
    other.open(&mut host, 3, "A");
    other.generate(&mut host, 4, a, Priority::Live, 1);
    next(&mut host, CPU);
    host.handle(Event::LaneFailed(CPU)).expect("lane failure");
    other.error(&mut host, 4, "backend_failure");
    assert!(host.sessions.is_empty());
    assert_eq!(host.clients[&2].slots, 0);
}

#[test]
fn disconnect_rolls_back_queued_open_but_settles_started_load_and_pending_turn() {
    let mut host = coordinator(&[CPU]);
    let peer = Peer::connect(&mut host, 1);
    let other = Peer::connect(&mut host, 2);
    let load = peer.start_load(&mut host, 1, CPU, "A");
    peer.request_open(&mut host, 2, "A");
    host.handle(Event::Disconnected { client: 1 })
        .expect("disconnect");
    reply(&mut host, CPU, load.key, Ok(loaded()));
    assert!(poll(&mut host, CPU).is_none());
    let id = other.open(&mut host, 1, "A");
    other.generate(&mut host, 2, id, Priority::Live, 1);
    let turn = next(&mut host, CPU);
    reply(&mut host, CPU, turn.key, Ok(Outcome::Pending));
    host.handle(Event::Disconnected { client: 2 })
        .expect("disconnect");
    let cancel = next(&mut host, CPU);
    assert!(matches!(cancel.action, Action::Cancel));
    reply(&mut host, CPU, cancel.key, Ok(Outcome::Ack));
    let close = next(&mut host, CPU);
    assert!(matches!(close.action, Action::Close));
    reply(&mut host, CPU, close.key, Ok(Outcome::Ack));
    assert!(other.frames.try_recv().is_err());
    assert!(host.sessions.is_empty());
    assert_eq!(host.models["A"].active, 0);
}

#[test]
fn pipelined_controls_and_inspect_wait_for_mutations_not_stream_terminal() {
    let mut host = coordinator(&[CPU]);
    let peer = Peer::connect(&mut host, 1);
    let load = peer.start_load(&mut host, 1, CPU, "A");
    peer.request_open(&mut host, 2, "A");
    reply(&mut host, CPU, load.key, Ok(loaded()));
    peer.frame(&mut host, 1, 1);
    let open = next(&mut host, CPU);
    reply(&mut host, CPU, open.key, Ok(Outcome::Ack));
    peer.frame(&mut host, 2, 1);
    peer.send(
        &mut host,
        5,
        3,
        open.session,
        Op::Prefill(InputChunk::Tokens(vec![1])),
    );
    peer.send(&mut host, 7, 4, open.session, Op::Snapshot);
    peer.generate(&mut host, 5, open.session, Priority::Live, 0);
    peer.send(&mut host, 3, 6, 0, Op::Inspect);
    peer.request_open(&mut host, 7, "A");
    let prefill = next(&mut host, CPU);
    assert!(matches!(prefill.action, Action::Prefill(_)));
    reply(&mut host, CPU, prefill.key, Ok(Outcome::Pending));
    assert!(matches!(next(&mut host, CPU).action, Action::Poll));
    reply(
        &mut host,
        CPU,
        prefill.key,
        Ok(Outcome::Step(SessionStep::Prefilled)),
    );
    peer.frame(&mut host, 3, 1);
    let snapshot = next(&mut host, CPU);
    assert!(matches!(snapshot.action, Action::Snapshot));
    reply(&mut host, CPU, snapshot.key, Ok(Outcome::Snapshot(5)));
    peer.frame(&mut host, 4, 1);
    let report = next(&mut host, CPU);
    assert!(matches!(report.action, Action::Report));
    reply(&mut host, CPU, report.key, Ok(Outcome::Ack));
    let bytes = peer.frame(&mut host, 6, 1);
    let body: serde_json::Value = serde_json::from_slice(&bytes[28..]).expect("inspection");
    assert_eq!(body["models"][0]["active_sessions"], 1);
    assert!(matches!(next(&mut host, CPU).action, Action::Open { .. }));
}

#[test]
fn inspect_reserves_adapter_details_before_device_initialization() {
    let device = Device::Wgpu;
    let mut host = coordinator(&[device]);
    let peer = Peer::connect(&mut host, 1);
    let load = peer.start_load(&mut host, 1, device, "A");
    reply(&mut host, device, load.key, Ok(loaded()));
    peer.frame(&mut host, 1, 1);
    peer.send(&mut host, 3, 2, 0, Op::Inspect);
    let report = next(&mut host, device);
    assert!(matches!(report.action, Action::Report));
    host.handle(Event::Completed(Reply {
        device,
        key: report.key,
        result: Ok(Outcome::Ack),
        stats: Stats {
            resident_bytes: u64::MAX,
            peak_bytes: u64::MAX,
            adapter: Some(wire::Adapter {
                device_type: wire::AdapterType::IntegratedGpu,
                vendor: u32::MAX,
                device: u32::MAX,
            }),
        },
    }))
    .expect("report");
    host.advance();
    let bytes = peer.frame(&mut host, 2, 1);
    let body: serde_json::Value = serde_json::from_slice(&bytes[28..]).expect("inspection");
    let adapter = &body["devices"][0]["adapter"];
    assert_eq!(adapter["device_type"], "integrated_gpu");
    assert_eq!(adapter["vendor"], u32::MAX);
    assert_eq!(adapter["device"], u32::MAX);
    assert_eq!(
        bytes.len() - 28,
        host.inspect_bytes - (usize::MAX.to_string().len() - 1)
    );
}

#[test]
fn concurrent_admission_reserves_worst_case_inspect_and_reclaims_exact_charge() {
    let mut host = coordinator(&[CPU, OTHER]);
    let peer = Peer::connect(&mut host, 1);
    let first = "\"\n\\\u{1}é";
    let entry = |name, device| {
        wire::encoded_len(&ModelSummary {
            model_id: name,
            device,
            inputs: &["tokens"],
            outputs: &["tokens"],
            resident_bytes: 321,
            active_sessions: usize::MAX,
            max_tokens: 128,
            sample_rate: Some(8000),
        })
        .expect("entry charge")
    };
    let baseline = host.inspect_bytes;
    let remaining = wire::MAX_PAYLOAD - baseline - entry(first, CPU) - entry("", OTHER) - 1;
    let mut large = "a".repeat(remaining + 1);
    let a = peer.start_load(&mut host, 1, CPU, first);
    let b = peer.start_load(&mut host, 2, OTHER, &large);
    peer.send(&mut host, 3, 3, 0, Op::Inspect);
    reply(&mut host, CPU, a.key, Ok(loaded()));
    reply(&mut host, OTHER, b.key, Ok(loaded()));
    peer.frame(&mut host, 1, 1);
    assert!(peer.frames.try_recv().is_err());
    assert!(poll(&mut host, CPU).is_none());
    let cleanup = next(&mut host, OTHER);
    assert!(matches!(cleanup.action, Action::Unload(id) if id == large));
    reply(&mut host, OTHER, cleanup.key, Ok(Outcome::Ack));
    peer.error(&mut host, 2, "resource_limit");
    for device in [CPU, OTHER] {
        let report = next(&mut host, device);
        assert!(matches!(report.action, Action::Report));
        reply(&mut host, device, report.key, Ok(Outcome::Ack));
    }
    let bytes = peer.frame(&mut host, 3, 1);
    assert!(bytes.len() - 28 <= host.inspect_bytes);
    assert_eq!(host.inspect_bytes, baseline + entry(first, CPU));
    large.truncate(remaining);
    let retry = peer.start_load(&mut host, 4, OTHER, &large);
    reply(&mut host, OTHER, retry.key, Ok(loaded()));
    peer.frame(&mut host, 4, 1);
    assert_eq!(host.inspect_bytes, wire::MAX_PAYLOAD);
    peer.open(&mut host, 5, first);
    peer.send(&mut host, 3, 6, 0, Op::Inspect);
    for device in [CPU, OTHER] {
        let report = next(&mut host, device);
        reply(&mut host, device, report.key, Ok(Outcome::Ack));
    }
    let bytes = peer.frame(&mut host, 6, 1);
    assert_eq!(
        bytes.len() - 28,
        wire::MAX_PAYLOAD - 2 * (usize::MAX.to_string().len() - 1)
    );
    peer.send(&mut host, 2, 7, 0, Op::Unload { model_id: large });
    let unload = next(&mut host, OTHER);
    reply(&mut host, OTHER, unload.key, Ok(Outcome::Ack));
    peer.frame(&mut host, 7, 1);
    assert_eq!(host.inspect_bytes, baseline + entry(first, CPU));
}
