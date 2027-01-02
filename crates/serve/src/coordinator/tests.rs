#![allow(clippy::expect_used)]

use super::scheduler::DATA_CAPACITY;
use super::*;
use crate::api::{DecodeReply, Stats};
use minifield_executor_core::session::{
    GenerateParams, InputChunk, OutputChunk, OutputKind, Sampling,
};
use std::path::Path;
use std::sync::mpsc::sync_channel;
use std::time::Duration;

pub(super) const CPU: Device = Device::Cpu;
const OTHER: Device = Device::Cuda(1);

fn coordinator(devices: &[Device]) -> Coordinator {
    configured(devices, PrefixSharing::Isolated)
}

fn configured(devices: &[Device], prefix_sharing: PrefixSharing) -> Coordinator {
    Coordinator::new(&Config {
        socket: "unused".into(),
        cuda_pair: None,
        pair_route: None,
        kernel_cache: Arc::default(),
        limits: devices.iter().map(|&device| (device, 1 << 20)).collect(),
        max_sessions: 4,
        max_sessions_per_model: 2,
        prefix_sharing,
    })
    .expect("valid baseline")
}

#[test]
fn open_delivers_the_operator_policy_to_each_device() {
    for policy in [PrefixSharing::Isolated, PrefixSharing::Resident] {
        let mut host = configured(&[CPU, OTHER], policy);
        let peer = Peer::connect(&mut host, 1);
        for (device, name) in [(CPU, "a"), (OTHER, "b")] {
            let load = peer.start_load(&mut host, 1, device, name);
            reply(&mut host, device, load.key, Ok(loaded()));
            peer.frame(&mut host, 1, 1);
            peer.request_open(&mut host, 2, name);
            let open = next(&mut host, device);
            assert!(matches!(open.action, Action::Open { sharing, .. } if sharing == policy));
            reply(&mut host, device, open.key, Ok(Outcome::Ack));
            peer.frame(&mut host, 2, 1);
        }
    }
}

#[test]
fn kernel_cache_survives_lane_failure() {
    let config = Config {
        socket: "unused".into(),
        cuda_pair: None,
        pair_route: None,
        kernel_cache: Arc::new(KernelCacheConfig {
            enabled: true,
            directory: "private".into(),
            ..KernelCacheConfig::default()
        }),
        limits: BTreeMap::from([(OTHER, 1 << 20)]),
        max_sessions: 1,
        max_sessions_per_model: 1,
        prefix_sharing: PrefixSharing::Resident,
    };
    let mut host = Coordinator::new(&config).expect("valid baseline");
    host.lane_failed(OTHER);
    assert_eq!(host.lanes[&OTHER].kernel_cache, config.kernel_cache);
    assert_eq!(host.prefix_sharing, config.prefix_sharing);
}

// Exercise the coordinator's two channel boundaries, controlling each yield explicitly.
pub(super) struct Peer {
    id: u64,
    version: Version,
    frames: Receiver<Frame>,
    _socket: UnixStream,
}

impl Peer {
    pub(super) fn connect(host: &mut Coordinator, id: u64) -> Self {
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
            version: Version::V1,
            _socket: socket,
        }
    }

    pub(super) fn send(
        &self,
        host: &mut Coordinator,
        op: u8,
        request_id: u64,
        session_id: u64,
        body: Op,
    ) {
        let header = Header {
            version: self.version,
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

    fn receive(&self, request: u64, flags: u16) -> Vec<u8> {
        let mut bytes = Vec::new();
        self.frames
            .try_recv()
            .expect("published frame")
            .write_to(&mut bytes)
            .expect("encode");
        assert_eq!(bytes[6..8], flags.to_le_bytes());
        assert_eq!(bytes[8..16], request.to_le_bytes());
        bytes
    }

    pub(super) fn frame(&self, host: &mut Coordinator, request: u64, flags: u16) -> Vec<u8> {
        let bytes = self.receive(request, flags);
        host.handle(Event::Written { client: self.id })
            .expect("return slot");
        bytes
    }

    fn inspect(&self, host: &mut Coordinator, request: u64) -> serde_json::Value {
        self.send(host, 3, request, 0, Op::Inspect);
        let bytes = self.frame(host, request, 1);
        serde_json::from_slice(&bytes[28..]).expect("inspection")
    }

    pub(super) fn error(&self, host: &mut Coordinator, request: u64, code: &str) {
        let bytes = self.frame(host, request, 5);
        let body: serde_json::Value = serde_json::from_slice(&bytes[28..]).expect("error object");
        assert_eq!(body["code"], code);
    }

    fn request_load(&self, host: &mut Coordinator, request: u64, device: Device, name: &str) {
        self.load_path(host, request, device, name, Path::new("bundle"));
    }

    fn load_path(
        &self,
        host: &mut Coordinator,
        request: u64,
        device: Device,
        name: &str,
        path: &Path,
    ) {
        self.send(
            host,
            1,
            request,
            0,
            Op::Load {
                model_id: name.to_owned(),
                device,
                source: LoadSource {
                    path: path.into(),
                    placement: None,
                    companion: None,
                    companion_config: None,
                    repack_int8: None,
                    kv_precision: None,
                    free_vram_reserve_bytes: None,
                },
            },
        );
    }

    fn start_load(&self, host: &mut Coordinator, request: u64, device: Device, name: &str) -> Work {
        self.request_load(host, request, device, name);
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

    pub(super) fn open(&self, host: &mut Coordinator, request: u64, name: &str) -> u64 {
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

    fn fork(&self, host: &mut Coordinator, request: u64, parent: u64, snapshot_id: Option<u64>) {
        self.send(host, 12, request, parent, Op::Fork { snapshot_id });
    }

    pub(super) fn generate(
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

    pub(super) fn grant(&self, host: &mut Coordinator, request: u64, grants: &[(u64, u32)]) {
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

fn mixed_sessions(
    host: &mut Coordinator,
    peer: &Peer,
    path: &Path,
    execute: &mut impl FnMut(Work) -> Reply,
) -> [u64; 2] {
    let mut drive = |host: &mut Coordinator, request| {
        for _ in 0..1024 {
            if !host.clients[&1].requests.contains_key(&request) {
                let frame = peer.frame(host, request, 1);
                return u64::from_le_bytes(frame[16..24].try_into().expect("session id"));
            }
            let work = next(host, CPU);
            host.handle(Event::Completed(execute(work)))
                .expect("control reply");
        }
        panic!("control did not complete");
    };
    peer.load_path(host, 1, CPU, "mixed", path);
    drive(host, 1);
    peer.request_open(host, 2, "mixed");
    let parent = drive(host, 2);
    peer.send(
        host,
        5,
        3,
        parent,
        Op::Prefill(InputChunk::Tokens(vec![1, 2])),
    );
    drive(host, 3);
    peer.fork(host, 4, parent, None);
    let child = drive(host, 4);
    assert_ne!(child, parent);
    peer.send(host, 5, 5, child, Op::Prefill(InputChunk::Tokens(vec![3])));
    drive(host, 5);
    [parent, child]
}

pub(crate) fn drive_mixed(path: &Path, output: OutputKind, mut execute: impl FnMut(Work) -> Reply) {
    let mut host = Coordinator::new(&Config {
        socket: "unused".into(),
        cuda_pair: None,
        pair_route: None,
        kernel_cache: Arc::default(),
        limits: BTreeMap::from([(CPU, 64 << 20)]),
        max_sessions: 2,
        max_sessions_per_model: 2,
        prefix_sharing: PrefixSharing::Isolated,
    })
    .expect("CPU lane");
    let peer = Peer::connect(&mut host, 1);
    let [parent, child] = mixed_sessions(&mut host, &peer, path, &mut execute);
    for (request, session, output, priority) in [
        (10, parent, output, Priority::Live),
        (11, child, OutputKind::Tokens, Priority::Speculative),
    ] {
        peer.send(
            &mut host,
            6,
            request,
            session,
            Op::Generate {
                params: GenerateParams {
                    output,
                    max_steps: Some(2),
                    sampling: Sampling::default(),
                    advance: true,
                    finish: false,
                },
                priority,
                credits: 0,
            },
        );
    }
    assert!(poll(&mut host, CPU).is_none());
    peer.grant(&mut host, 12, &[(10, 2), (11, 2)]);
    peer.frame(&mut host, 12, 1);
    let mut chunks = [0; 2];
    let mut done = [false; 2];
    for _ in 0..1024 {
        let work = next(&mut host, CPU);
        host.handle(Event::Completed(execute(work)))
            .expect("generation reply");
        while let Ok(frame) = peer.frames.try_recv() {
            let mut bytes = Vec::new();
            frame.write_to(&mut bytes).expect("encode");
            let request = u64::from_le_bytes(bytes[8..16].try_into().expect("request id"));
            let index = match request {
                10 => 0,
                11 => 1,
                _ => panic!("unexpected request {request}"),
            };
            assert!(!done[index]);
            assert_eq!(bytes[16..24], [parent, child][index].to_le_bytes());
            match u16::from_le_bytes([bytes[6], bytes[7]]) {
                2 => chunks[index] += 1,
                1 => done[index] = true,
                _ => panic!("unexpected reply {bytes:?}"),
            }
            host.handle(Event::Written { client: 1 })
                .expect("return slot");
        }
        if done == [true; 2] {
            break;
        }
    }
    assert_eq!(done, [true; 2]);
    assert_eq!(chunks, [2; 2]);
    assert_eq!(host.clients[&1].slots, 0);
    assert!(poll(&mut host, CPU).is_none());
}

fn loaded() -> Outcome {
    Outcome::Loaded {
        inputs: vec!["tokens"],
        outputs: vec!["tokens"],
        max_tokens: 128,
        sample_rate: Some(8000),
        resident_bytes: 321,
        placement: None,
    }
}

fn poll(host: &mut Coordinator, device: Device) -> Option<Work> {
    host.next_work(device, Instant::now() + Duration::from_secs(1), &mut None)
}

fn next(host: &mut Coordinator, device: Device) -> Work {
    poll(host, device).expect("eligible work")
}

pub(super) fn reply(
    host: &mut Coordinator,
    device: Device,
    key: Key,
    result: Result<Outcome, Fault>,
) {
    reply_with_stats(
        host,
        device,
        key,
        result,
        Stats {
            resident_bytes: u64::MAX,
            peak_bytes: u64::MAX,
            ..Stats::default()
        },
    );
}

fn reply_with_stats(
    host: &mut Coordinator,
    device: Device,
    key: Key,
    result: Result<Outcome, Fault>,
    stats: Stats,
) {
    host.handle(Event::Completed(Reply {
        device,
        key,
        result,
        stats,
        pair: None,
    }))
    .expect("lane reply");
}

pub(super) fn step(done: bool) -> Outcome {
    Outcome::Step(SessionStep::Generated {
        chunk: Some(OutputChunk::Token(7)),
        done,
    })
}

pub(super) fn distinct_sessions() -> (Coordinator, Peer, [u64; 3]) {
    let mut host = coordinator(&[CPU]);
    let peer = Peer::connect(&mut host, 1);
    let ids = ["A", "B", "C"].map(|name| {
        peer.load(&mut host, 1, name);
        peer.open(&mut host, 2, name)
    });
    (host, peer, ids)
}

pub(super) fn three_sessions() -> (Coordinator, Peer, [u64; 3]) {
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
fn shutdown_and_listener_failure_retire_all_workers_even_with_a_full_reply_queue() {
    use std::sync::mpsc::{RecvTimeoutError, TrySendError, channel};
    use std::thread;

    for listener_failed in [false, true] {
        let mut host = coordinator(&[CPU, OTHER]);
        let peer = Peer::connect(&mut host, 1);
        if listener_failed {
            host.handle(Event::Disconnected { client: peer.id })
                .expect("client disconnect");
        }
        let (events, rx) = sync_channel(1);
        let stop = if listener_failed {
            Event::ListenerFailed(io::ErrorKind::ConnectionAborted.into())
        } else {
            Event::Shutdown
        };
        events.send(stop).expect("fill event queue");
        let (retired, done) = channel();
        for device in [CPU, OTHER] {
            let lane = host.lanes.get_mut(&device).expect("configured lane");
            let (sender, commands) = sync_channel(1);
            let (ready, blocked) = sync_channel(0);
            let events = events.clone();
            let retired = retired.clone();
            lane.sender = Some(sender);
            lane.worker = Some(thread::spawn(move || {
                let event = Event::Completed(Reply {
                    device,
                    key: Key {
                        client: 1,
                        request: 1,
                    },
                    result: Ok(Outcome::Ack),
                    stats: Stats::default(),
                    pair: None,
                });
                let Err(TrySendError::Full(event)) = events.try_send(event) else {
                    panic!("the shutdown event should own the only slot");
                };
                ready.send(()).expect("report backpressure");
                let disconnected = events.send(event).is_err();
                let stopped = matches!(
                    commands.recv_timeout(Duration::from_secs(2)),
                    Err(RecvTimeoutError::Disconnected)
                );
                retired
                    .send((device, disconnected, stopped))
                    .expect("retired");
            }));
            blocked.recv().expect("worker reached full queue");
        }
        drop(retired);
        // The lane record can disappear while its worker is still posting.
        host.handle(Event::LaneFailed(OTHER)).expect("lane failure");
        let result = serve(Service {
            channels: Channels { rx, events },
            host,
        });
        if listener_failed {
            assert_eq!(
                result.expect_err("listener failure").kind(),
                io::ErrorKind::ConnectionAborted
            );
        } else {
            result.expect("signal shutdown");
        }
        let mut stopped = BTreeMap::new();
        let mut saw_disconnect = false;
        for (device, disconnected, closed) in done.try_iter() {
            stopped.insert(device, closed);
            saw_disconnect |= disconnected;
        }
        // Reading the stop event can free one slot, never both. The other
        // writer must be released by receiver teardown before serve returns.
        assert!(saw_disconnect);
        assert_eq!(stopped, BTreeMap::from([(CPU, true), (OTHER, true)]));
        assert!(peer.frames.try_recv().is_err());
    }
}

#[test]
fn coalescing_simultaneous_release_rotates_streams_not_models_and_preserves_partial_turns() {
    use Priority::{Live, Speculative, Warmup};
    for (priorities, expected) in [
        ([Live; 3], [10, 12, 10, 12, 10, 12]),
        ([Warmup, Live, Speculative], [11, 11, 11, 12, 12, 12]),
        ([Speculative, Live, Speculative], [11, 11, 11, 12, 12, 12]),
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
            if request == 12 {
                let count = remaining.get_mut(&request).expect("stream");
                *count -= 1;
                reply(&mut host, CPU, work.key, Ok(step(*count == 0)));
                peer.frame(&mut host, request, 2);
                if *count == 0 {
                    peer.frame(&mut host, request, 1);
                }
                continue;
            }
            let Action::Decode(rows) = work.action else {
                panic!("expected pair")
            };
            let order = [request, 21 - request];
            assert_eq!(
                rows.iter().map(|row| row.key.request).collect::<Vec<_>>(),
                order
            );
            let pending = rows
                .iter()
                .map(|row| DecodeReply {
                    key: row.key,
                    session: row.session,
                    result: Ok(Outcome::Pending),
                    joined: true,
                })
                .collect();
            reply(&mut host, CPU, work.key, Ok(Outcome::Decode(pending)));
            let resumed = next(&mut host, CPU);
            assert_eq!(resumed.key, work.key);
            let Action::Decode(retry) = resumed.action else {
                panic!("expected continuation")
            };
            assert_eq!(retry.len(), rows.len());
            let replies = retry
                .iter()
                .zip(rows)
                .map(|(row, first)| {
                    assert!(row.start.is_none());
                    assert_eq!(row.key, first.key);
                    let count = remaining.get_mut(&row.key.request).expect("stream");
                    *count -= 1;
                    DecodeReply {
                        key: row.key,
                        session: row.session,
                        result: Ok(step(*count == 0)),
                        joined: false,
                    }
                })
                .collect();
            reply(&mut host, CPU, work.key, Ok(Outcome::Decode(replies)));
            for id in order {
                peer.frame(&mut host, id, 2);
                if remaining[&id] == 0 {
                    peer.frame(&mut host, id, 1);
                }
            }
        }
        assert!(poll(&mut host, CPU).is_none());
        assert!(peer.frames.try_recv().is_err());
        assert_eq!(host.clients[&1].slots, 0);
    }
}

#[test]
fn parked_live_does_not_block_then_preempts_and_resumes_exact_partial_turn() {
    let (mut host, peer, [a, b, c]) = distinct_sessions();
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
fn cancelled_queued_id_can_move_sessions_before_written_notifications() {
    let (mut host, peer, [a, b, _]) = three_sessions();
    peer.send(&mut host, 5, 9, a, Op::Prefill(InputChunk::Tokens(vec![1])));
    let prefill = next(&mut host, CPU);
    peer.generate(&mut host, 10, a, Priority::Live, 1);
    peer.send(&mut host, 9, 11, 0, Op::Cancel { request_id: 10 });
    let error = peer.receive(10, 5);
    let body: serde_json::Value = serde_json::from_slice(&error[28..]).expect("cancelled");
    assert_eq!(body["code"], "cancelled");
    peer.receive(11, 1);

    // The writer has delivered both terminals, but its slot returns can race
    // with the reader accepting another request with the same ID.
    peer.generate(&mut host, 10, b, Priority::Live, 0);
    for _ in 0..2 {
        host.handle(Event::Written { client: peer.id })
            .expect("late slot return");
    }
    reply(
        &mut host,
        CPU,
        prefill.key,
        Ok(Outcome::Step(SessionStep::Prefilled)),
    );
    peer.frame(&mut host, 9, 1);
    peer.send(&mut host, 7, 12, a, Op::Snapshot);
    let snapshot = next(&mut host, CPU);
    assert_eq!(snapshot.session, a);
    assert!(matches!(snapshot.action, Action::Snapshot));
    reply(&mut host, CPU, snapshot.key, Ok(Outcome::Snapshot(1)));
    peer.frame(&mut host, 12, 1);
    peer.grant(&mut host, 11, &[(10, 1)]);
    peer.frame(&mut host, 11, 1);
    let generation = next(&mut host, CPU);
    assert_eq!(generation.session, b);
    reply(&mut host, CPU, generation.key, Ok(step(true)));
    peer.frame(&mut host, 10, 2);
    peer.frame(&mut host, 10, 1);
    assert!(poll(&mut host, CPU).is_none());
    assert_eq!(host.clients[&peer.id].slots, 0);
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

fn fork_source() -> (Coordinator, Peer, u64) {
    let mut host = coordinator(&[CPU]);
    let peer = Peer::connect(&mut host, 1);
    peer.load(&mut host, 1, "A");
    let parent = peer.open(&mut host, 2, "A");
    (host, peer, parent)
}

#[test]
fn fork_requires_owned_idle_source_before_snapshot_lookup_or_reservation() {
    let (mut host, peer, parent) = fork_source();
    let other = Peer::connect(&mut host, 2);
    for (op, body, result) in [
        (
            5,
            Op::Prefill(InputChunk::Tokens(vec![1])),
            Outcome::Step(SessionStep::Prefilled),
        ),
        (7, Op::Snapshot, Outcome::Snapshot(77)),
        (8, Op::Restore { snapshot_id: 1 }, Outcome::Ack),
        (10, Op::Close, Outcome::Ack),
    ] {
        peer.send(&mut host, op, 3, parent, body);
        let work = next(&mut host, CPU);
        peer.fork(&mut host, 4, parent, Some(99));
        peer.error(&mut host, 4, "busy");
        other.fork(&mut host, 1, parent, None);
        other.error(&mut host, 1, "not_found");
        reply(&mut host, CPU, work.key, Ok(result));
        peer.frame(&mut host, 3, 1);
    }
    peer.fork(&mut host, 5, parent, None);
    peer.error(&mut host, 5, "not_found");
    assert!(host.sessions.is_empty());
}

#[test]
fn fork_rejects_parked_and_stopping_generations() {
    let (mut host, peer, parent) = fork_source();
    peer.generate(&mut host, 3, parent, Priority::Live, 0);
    peer.fork(&mut host, 4, parent, None);
    peer.error(&mut host, 4, "busy");
    peer.grant(&mut host, 5, &[(3, 1)]);
    peer.frame(&mut host, 5, 1);
    let turn = next(&mut host, CPU);
    peer.send(&mut host, 9, 6, 0, Op::Cancel { request_id: 3 });
    reply(&mut host, CPU, turn.key, Ok(Outcome::Pending));
    let cancel = next(&mut host, CPU);
    assert!(matches!(cancel.action, Action::Cancel));
    peer.fork(&mut host, 7, parent, None);
    peer.error(&mut host, 7, "busy");
    reply(&mut host, CPU, cancel.key, Ok(Outcome::Ack));
    peer.error(&mut host, 3, "cancelled");
    peer.frame(&mut host, 6, 1);
    assert!(poll(&mut host, CPU).is_none());
}

#[test]
fn fork_reserves_like_open_and_publishes_only_on_ack_before_parent_close() {
    let (mut host, peer, parent) = fork_source();
    peer.send(&mut host, 7, 3, parent, Op::Snapshot);
    let save = next(&mut host, CPU);
    reply(&mut host, CPU, save.key, Ok(Outcome::Snapshot(77)));
    let bytes = peer.frame(&mut host, 3, 1);
    let body: serde_json::Value = serde_json::from_slice(&bytes[28..]).expect("snapshot");
    let wire = body["snapshot_id"].as_u64().expect("id");
    peer.fork(&mut host, 4, parent, Some(77));
    peer.error(&mut host, 4, "not_found");
    peer.fork(&mut host, 5, parent, Some(wire));
    peer.fork(&mut host, 6, parent, None);
    peer.error(&mut host, 6, "busy");
    peer.request_open(&mut host, 7, "A");
    peer.error(&mut host, 7, "resource_limit");
    peer.send(&mut host, 10, 8, parent, Op::Close);
    let fork = next(&mut host, CPU);
    assert!(matches!(fork.action, Action::Fork { source, snapshot: Some(77) } if source == parent));
    assert_ne!(fork.session, parent);
    peer.fork(&mut host, 9, fork.session, None);
    peer.error(&mut host, 9, "not_found");
    assert_eq!(
        peer.inspect(&mut host, 10)["models"][0]["active_sessions"],
        1
    );
    reply(&mut host, CPU, fork.key, Ok(Outcome::Ack));
    let bytes = peer.frame(&mut host, 5, 1);
    assert_eq!(bytes[16..24], fork.session.to_le_bytes());
    assert_eq!(
        peer.inspect(&mut host, 11)["models"][0]["active_sessions"],
        2
    );
    let close = next(&mut host, CPU);
    assert!(matches!(close.action, Action::Close));
    assert_eq!(close.session, parent);
    reply(&mut host, CPU, close.key, Ok(Outcome::Ack));
    peer.frame(&mut host, 8, 1);
    peer.fork(&mut host, 12, fork.session, Some(wire));
    peer.error(&mut host, 12, "not_found");
    assert_eq!(
        peer.inspect(&mut host, 13)["models"][0]["active_sessions"],
        1
    );
}

#[test]
fn fork_failure_refunds_the_child_and_resumes_queued_parent_work() {
    let (mut host, peer, parent) = fork_source();
    peer.request_open(&mut host, 3, "A");
    let open = next(&mut host, CPU);
    peer.fork(&mut host, 4, parent, None);
    peer.error(&mut host, 4, "resource_limit");
    reply(&mut host, CPU, open.key, Err(Fault::ResourceLimit));
    peer.error(&mut host, 3, "resource_limit");
    peer.fork(&mut host, 5, parent, None);
    let fork = next(&mut host, CPU);
    peer.send(&mut host, 7, 6, parent, Op::Snapshot);
    reply(&mut host, CPU, fork.key, Err(Fault::ResourceLimit));
    let bytes = peer.frame(&mut host, 5, 5);
    assert_eq!(bytes[16..24], parent.to_le_bytes());
    let body: serde_json::Value = serde_json::from_slice(&bytes[28..]).expect("error");
    assert_eq!(body["code"], "resource_limit");
    let save = next(&mut host, CPU);
    assert_eq!(save.session, parent);
    assert!(matches!(save.action, Action::Snapshot));
    reply(&mut host, CPU, save.key, Ok(Outcome::Snapshot(31)));
    peer.frame(&mut host, 6, 1);
    assert!(peer.open(&mut host, 7, "A") > fork.session);
    assert_eq!(host.models["A"].active, 2);
}

#[test]
fn fork_disconnect_withdraws_queued_or_settles_inflight_before_closing() {
    for success in [None, Some(false), Some(true)] {
        let (mut host, peer, parent) = fork_source();
        peer.fork(&mut host, 3, parent, None);
        let flight = success.map(|ok| (next(&mut host, CPU), ok));
        host.handle(Event::Disconnected { client: 1 })
            .expect("disconnect");
        let mut expected = vec![parent];
        if let Some((work, ok)) = flight {
            assert!(
                matches!(work.action, Action::Fork { source, snapshot: None } if source == parent)
            );
            assert_eq!(host.models["A"].reserved, 2);
            assert!(host.lanes[&CPU].urgent.is_empty());
            let result = if ok {
                expected.push(work.session);
                Ok(Outcome::Ack)
            } else {
                Err(Fault::ResourceLimit)
            };
            reply(&mut host, CPU, work.key, result);
        }
        while !expected.is_empty() {
            assert_eq!(host.models["A"].reserved, expected.len());
            assert_eq!(host.models["A"].active, expected.len());
            let close = next(&mut host, CPU);
            assert!(matches!(close.action, Action::Close));
            let index = expected
                .iter()
                .position(|&id| id == close.session)
                .expect("owned cursor");
            expected.swap_remove(index);
            reply(&mut host, CPU, close.key, Ok(Outcome::Ack));
        }
        assert!(poll(&mut host, CPU).is_none());
        assert!(peer.frames.try_recv().is_err());
        assert!(host.sessions.is_empty());
        let other = Peer::connect(&mut host, 2);
        other.open(&mut host, 1, "A");
        other.open(&mut host, 2, "A");
    }
}

#[test]
fn fork_writer_failure_after_ack_closes_both_and_returns_global_capacity() {
    let (mut host, peer, [_, _, parent]) = three_sessions();
    let other = Peer::connect(&mut host, 2);
    other.load(&mut host, 1, "C");
    peer.fork(&mut host, 6, parent, None);
    let fork = next(&mut host, CPU);
    other.request_open(&mut host, 2, "C");
    other.error(&mut host, 2, "resource_limit");
    drop(peer.frames);
    reply(&mut host, CPU, fork.key, Ok(Outcome::Ack));
    for _ in 0..4 {
        let close = next(&mut host, CPU);
        assert!(matches!(close.action, Action::Close));
        reply(&mut host, CPU, close.key, Ok(Outcome::Ack));
    }
    assert!(host.sessions.is_empty());
    assert_eq!(host.models["B"].reserved, 0);
    assert_eq!(host.models["B"].active, 0);
    other.open(&mut host, 3, "C");
}

#[test]
fn fork_lane_loss_fails_both_routes_once() {
    let (mut host, peer, parent) = fork_source();
    peer.fork(&mut host, 3, parent, None);
    let fork = next(&mut host, CPU);
    peer.send(&mut host, 10, 4, parent, Op::Close);
    host.handle(Event::LaneFailed(CPU)).expect("lane failed");
    peer.error(&mut host, 3, "backend_failure");
    peer.error(&mut host, 4, "backend_failure");
    reply(&mut host, CPU, fork.key, Ok(Outcome::Ack));
    assert!(peer.frames.try_recv().is_err());
    assert!(host.sessions.is_empty());
    assert!(host.models.is_empty());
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
    let inspection = other.inspect(&mut host, 5);
    assert!(inspection["models"].as_array().expect("models").is_empty());
    assert_eq!(inspection["devices"][0]["resident_bytes"], 0);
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
fn endpoint_load_keeps_its_version_and_rechecks_waiting_opens() {
    let mut host = coordinator(&[CPU]);
    let legacy = Peer::connect(&mut host, 1);
    let mut peer = Peer::connect(&mut host, 2);
    peer.version = Version::V2;
    let owner = Peer::connect(&mut host, 3);
    let load = owner.start_load(&mut host, 1, CPU, "A");
    peer.request_open(&mut host, 2, "A");
    reply(&mut host, CPU, load.key, Ok(Outcome::Yielded));
    host.handle(Event::Disconnected { client: owner.id })
        .expect("disconnect");
    let resume = next(&mut host, CPU);
    let mut feature = loaded();
    if let Outcome::Loaded { inputs, .. } = &mut feature {
        inputs.push("mel_block");
    }
    reply(&mut host, CPU, resume.key, Ok(feature));
    let cleanup = next(&mut host, CPU);
    assert!(matches!(cleanup.action, Action::Unload(id) if id == "A"));
    reply(&mut host, CPU, cleanup.key, Ok(Outcome::Ack));
    peer.error(&mut host, 2, "not_found");

    let retry = peer.start_load(&mut host, 3, CPU, "A");
    legacy.request_open(&mut host, 4, "A");
    peer.request_open(&mut host, 5, "A");
    let mut synthesis = loaded();
    if let Outcome::Loaded {
        inputs, outputs, ..
    } = &mut synthesis
    {
        inputs.push("conditioned_tokens");
        outputs.push("conditioned_pcm");
    }
    reply(&mut host, CPU, retry.key, Ok(synthesis));
    peer.frame(&mut host, 3, 1);
    legacy.error(&mut host, 4, "not_found");
    let open = next(&mut host, CPU);
    assert_eq!(open.key.client, peer.id);
    reply(&mut host, CPU, open.key, Ok(Outcome::Ack));
    peer.frame(&mut host, 5, 1);
    // The refused waiter must not keep the second session slot.
    let other = peer.open(&mut host, 6, "A");
    assert_eq!(
        legacy.inspect(&mut host, 7)["models"],
        serde_json::json!([])
    );
    assert_eq!(
        peer.inspect(&mut host, 8)["models"][0]["active_sessions"],
        2
    );

    // A rejected unit returns its writer slot without joining a ready text row.
    peer.send(
        &mut host,
        6,
        9,
        open.session,
        Op::Generate {
            params: GenerateParams {
                output: OutputKind::ConditionedPcm { min_steps: 0 },
                max_steps: Some(32),
                sampling: Sampling {
                    seed: Some(7),
                    ..Sampling::default()
                },
                advance: true,
                finish: true,
            },
            priority: Priority::Live,
            credits: 1,
        },
    );
    peer.generate(&mut host, 10, other, Priority::Live, 1);
    let unit = next(&mut host, CPU);
    assert!(matches!(unit.action, Action::Generate(_)));
    reply(&mut host, CPU, unit.key, Err(Fault::ResourceLimit));
    peer.error(&mut host, 9, "resource_limit");
    let text = next(&mut host, CPU);
    assert_eq!(text.session, other);
    reply(&mut host, CPU, text.key, Ok(step(true)));
    peer.frame(&mut host, 10, 2);
    peer.frame(&mut host, 10, 1);
    assert_eq!(host.clients[&peer.id].slots, 0);
}

#[test]
fn yielded_load_keeps_the_staging_slot_without_arming_a_retry() {
    let mut host = coordinator(&[CPU]);
    let peer = Peer::connect(&mut host, 1);
    let first = peer.start_load(&mut host, 1, CPU, "A");
    peer.request_load(&mut host, 2, CPU, "B");

    // Eligibility must not depend on how much wall time the test consumes.
    let now = Instant::now();
    reply(&mut host, CPU, first.key, Ok(Outcome::Yielded));
    let mut wake = None;
    let continuation = host.next_work(CPU, now, &mut wake).expect("runnable load");
    assert_eq!(continuation.key, first.key);
    assert!(matches!(continuation.action, Action::Poll));
    assert_eq!(wake, None);
    assert!(peer.frames.try_recv().is_err());

    reply(&mut host, CPU, first.key, Ok(loaded()));
    peer.frame(&mut host, 1, 1);
    let second = next(&mut host, CPU);
    assert!(matches!(second.action, Action::Load { model_id, .. } if model_id == "B"));
    reply(&mut host, CPU, second.key, Ok(loaded()));
    peer.frame(&mut host, 2, 1);
}

#[test]
fn yielded_prefill_runs_immediately_but_close_still_retires_the_started_operation() {
    for close_in_flight in [false, true] {
        let mut host = coordinator(&[CPU]);
        let peer = Peer::connect(&mut host, 1);
        peer.load(&mut host, 1, "A");
        let session = peer.open(&mut host, 2, "A");
        peer.send(
            &mut host,
            5,
            3,
            session,
            Op::Prefill(InputChunk::Tokens(vec![1])),
        );
        let first = next(&mut host, CPU);
        let now = Instant::now();
        reply(&mut host, CPU, first.key, Ok(Outcome::Yielded));
        let mut wake = None;
        let continuation = host
            .next_work(CPU, now, &mut wake)
            .expect("runnable prefill");
        assert_eq!(continuation.key, first.key);
        assert!(matches!(continuation.action, Action::Poll));
        assert_eq!(wake, None);
        if close_in_flight {
            peer.send(&mut host, 10, 4, session, Op::Close);
        }
        reply(&mut host, CPU, first.key, Ok(Outcome::Yielded));
        if !close_in_flight {
            peer.send(&mut host, 10, 4, session, Op::Close);
        }
        let cancel = next(&mut host, CPU);
        assert!(matches!(cancel.action, Action::Cancel));
        assert_eq!(cancel.session, session);
        reply(&mut host, CPU, cancel.key, Ok(Outcome::Ack));
        peer.error(&mut host, 3, "cancelled");
        let close = next(&mut host, CPU);
        assert!(matches!(close.action, Action::Close));
        reply(&mut host, CPU, close.key, Ok(Outcome::Ack));
        peer.frame(&mut host, 4, 1);
        assert!(poll(&mut host, CPU).is_none());
        assert!(peer.frames.try_recv().is_err());
    }
}

#[test]
fn inspect_does_not_wait_for_or_reorder_session_mutations() {
    let mut host = coordinator(&[CPU]);
    let peer = Peer::connect(&mut host, 1);
    let load = peer.start_load(&mut host, 1, CPU, "A");
    peer.request_open(&mut host, 2, "A");
    reply(&mut host, CPU, load.key, Ok(loaded()));
    peer.frame(&mut host, 1, 1);
    let open = next(&mut host, CPU);
    let opening = peer.inspect(&mut host, 8);
    assert_eq!(opening["models"][0]["active_sessions"], 0);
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
    let prefill = next(&mut host, CPU);
    assert!(matches!(prefill.action, Action::Prefill(_)));
    let body = peer.inspect(&mut host, 6);
    assert_eq!(body["models"][0]["active_sessions"], 1);
    peer.request_open(&mut host, 7, "A");
    reply(&mut host, CPU, prefill.key, Ok(Outcome::Pending));
    let second = next(&mut host, CPU);
    assert!(matches!(second.action, Action::Open { .. }));
    reply(&mut host, CPU, second.key, Ok(Outcome::Ack));
    peer.frame(&mut host, 7, 1);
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
    assert!(poll(&mut host, CPU).is_none());
    peer.send(&mut host, 10, 9, second.session, Op::Close);
    let close = next(&mut host, CPU);
    assert!(matches!(close.action, Action::Close));
    assert_eq!(
        peer.inspect(&mut host, 10)["models"][0]["active_sessions"],
        2
    );
    reply(&mut host, CPU, close.key, Ok(Outcome::Ack));
    peer.frame(&mut host, 9, 1);
    assert_eq!(
        peer.inspect(&mut host, 11)["models"][0]["active_sessions"],
        1
    );
}

#[test]
fn stalled_load_does_not_block_inspection_prefill_or_generation_on_another_lane() {
    let mut host = coordinator(&[CPU, OTHER]);
    let loader = Peer::connect(&mut host, 1);
    let runner = Peer::connect(&mut host, 2);
    runner.load(&mut host, 1, "A");
    let session = runner.open(&mut host, 2, "A");
    let load = loader.start_load(&mut host, 1, OTHER, "B");
    loader.request_open(&mut host, 2, "B");

    // Hold the first load reply indefinitely. No telemetry or control may
    // require a yield from that device in order to serve a different one.
    let body = loader.inspect(&mut host, 3);
    assert_eq!(body["models"].as_array().expect("models").len(), 1);
    assert_eq!(body["models"][0]["model_id"], "A");
    assert_eq!(body["models"][0]["active_sessions"], 1);
    assert_eq!(body["devices"][1]["resident_bytes"], 0);
    runner.send(
        &mut host,
        5,
        3,
        session,
        Op::Prefill(InputChunk::Tokens(vec![7])),
    );
    runner.generate(&mut host, 4, session, Priority::Live, 1);
    let prefill = next(&mut host, CPU);
    assert!(matches!(prefill.action, Action::Prefill(_)));
    reply_with_stats(
        &mut host,
        CPU,
        prefill.key,
        Ok(Outcome::Pending),
        Stats {
            resident_bytes: 400,
            peak_bytes: 456,
            ..Stats::default()
        },
    );
    let retry = next(&mut host, CPU);
    assert!(matches!(retry.action, Action::Poll));
    let body = runner.inspect(&mut host, 5);
    assert_eq!(body["devices"][0]["resident_bytes"], 400);
    assert_eq!(body["devices"][0]["peak_bytes"], 456);
    reply(
        &mut host,
        CPU,
        retry.key,
        Ok(Outcome::Step(SessionStep::Prefilled)),
    );
    runner.frame(&mut host, 3, 1);
    let generation = next(&mut host, CPU);
    assert!(matches!(generation.action, Action::Generate(_)));
    reply(&mut host, CPU, generation.key, Ok(step(true)));
    runner.frame(&mut host, 4, 2);
    runner.frame(&mut host, 4, 1);
    assert!(poll(&mut host, CPU).is_none());

    reply(&mut host, OTHER, load.key, Ok(Outcome::Pending));
    let retry = next(&mut host, OTHER);
    assert!(matches!(retry.action, Action::Poll));
    let body = runner.inspect(&mut host, 6);
    assert_eq!(body["models"].as_array().expect("models").len(), 1);
    assert_eq!(body["devices"][1]["resident_bytes"], u64::MAX);
    reply_with_stats(
        &mut host,
        OTHER,
        retry.key,
        Err(Fault::InvalidRequest),
        Stats {
            resident_bytes: 0,
            peak_bytes: u64::MAX,
            ..Stats::default()
        },
    );
    loader.error(&mut host, 1, "invalid_request");
    loader.error(&mut host, 2, "not_found");
    let body = runner.inspect(&mut host, 7);
    assert_eq!(body["models"].as_array().expect("models").len(), 1);
    assert_eq!(body["devices"][1]["resident_bytes"], 0);
    assert_eq!(body["devices"][1]["peak_bytes"], u64::MAX);
}

const PRIMARY: Device = Device::Cuda(2);

fn pair_host() -> (Coordinator, Peer) {
    paired_host(None)
}

fn paired_host(pair_route: Option<PairRoute>) -> (Coordinator, Peer) {
    let mut host = Coordinator::new(&Config {
        socket: "unused".into(),
        cuda_pair: Some([PRIMARY, OTHER]),
        pair_route,
        kernel_cache: Arc::default(),
        limits: BTreeMap::from([(CPU, 1024), (PRIMARY, 1024), (OTHER, 2048)]),
        max_sessions: 3,
        max_sessions_per_model: 3,
        prefix_sharing: PrefixSharing::Isolated,
    })
    .expect("paired lane");
    let mut peer = Peer::connect(&mut host, 2);
    peer.version = Version::V2;
    (host, peer)
}

fn request_pair(host: &mut Coordinator, peer: &Peer, request: u64, name: &str) {
    peer.send(
        host,
        1,
        request,
        0,
        Op::Load {
            model_id: name.into(),
            device: PRIMARY,
            source: LoadSource {
                path: "bundle".into(),
                placement: Some(wire::Placement {
                    continuation_device: OTHER,
                    max_tokens: 32,
                }),
                companion: None,
                companion_config: None,
                repack_int8: None,
                kv_precision: None,
                free_vram_reserve_bytes: None,
            },
        },
    );
}

#[test]
fn pair_reserves_both_members_and_retires_after_rejected_load() {
    let (mut host, peer) = pair_host();
    let baseline = host.inspections.v2.bytes;
    let legacy = Peer::connect(&mut host, 1);
    for member in [PRIMARY, OTHER] {
        legacy.request_load(&mut host, 1, member, "A");
        legacy.error(&mut host, 1, "unsupported");
    }
    request_pair(&mut host, &peer, 1, "A");
    let work = next(&mut host, PRIMARY);
    assert!(matches!(work.action, Action::Load { .. }));
    assert!(host.inspections.v2.bytes > baseline);
    legacy.request_open(&mut host, 2, "A");
    legacy.error(&mut host, 2, "not_found");
    let body = peer.inspect(&mut host, 2);
    assert_eq!(body["models"], serde_json::json!([]));
    assert_eq!(body["devices"][1]["limit_bytes"], 2048);
    assert_eq!(body["devices"][2]["limit_bytes"], 1024);
    legacy.load(&mut host, 3, "B");
    let body = peer.inspect(&mut host, 3);
    assert_eq!(body["models"], legacy.inspect(&mut host, 4)["models"]);
    assert_eq!(body["models"][0]["model_id"], "B");
    legacy.send(
        &mut host,
        2,
        5,
        0,
        Op::Unload {
            model_id: "B".into(),
        },
    );
    let unload = next(&mut host, CPU);
    reply(&mut host, CPU, unload.key, Ok(Outcome::Ack));
    legacy.frame(&mut host, 5, 1);
    host.complete(Reply {
        device: PRIMARY,
        key: work.key,
        result: Err(Fault::ResourceLimit),
        stats: Stats::default(),
        pair: Some(Box::new(crate::api::PairStats {
            continuation: Stats {
                peak_bytes: 128,
                ..Stats::default()
            },
            reserved: false,
            retire: true,
        })),
    });
    peer.error(&mut host, 1, "resource_limit");
    assert_eq!(host.inspections.v2.bytes, baseline);
    assert!(matches!(next(&mut host, PRIMARY).action, Action::Retire));
    host.lane_failed(PRIMARY);
    let body = peer.inspect(&mut host, 4);
    assert_eq!(body["devices"][1]["peak_bytes"], 128);
    assert_eq!(body["devices"][0]["available"], true);
    assert_eq!(body["devices"][1]["available"], false);
    assert_eq!(body["devices"][2]["available"], false);
}

fn pair_reply(host: &mut Coordinator, key: Key, outcome: Outcome, reserved: bool) {
    host.complete(Reply {
        device: PRIMARY,
        key,
        result: Ok(outcome),
        stats: Stats::default(),
        pair: Some(Box::new(crate::api::PairStats {
            continuation: Stats::default(),
            reserved,
            retire: false,
        })),
    });
}

fn paired_model() -> Outcome {
    let mut model = loaded();
    if let Outcome::Loaded {
        inputs,
        outputs,
        max_tokens,
        sample_rate,
        placement,
        ..
    } = &mut model
    {
        inputs.push("embeddings");
        outputs.push("logits");
        *max_tokens = 32;
        *sample_rate = None;
        *placement = Some(Box::new(ModelPlacement {
            continuation_device: OTHER,
            stages: [PRIMARY, OTHER].map(|device| wire::StageSummary {
                device,
                start: usize::from(device == OTHER),
                end: usize::from(device == OTHER) + 1,
                weight_bytes: if device == PRIMARY { 160 } else { 161 },
            }),
            config_sha256: [1; 32],
            asset_sha256: [2; 32],
        }));
    }
    model
}

#[test]
fn v2_retires_unrepresentable_paired_endpoints_without_publishing() {
    for (input, output) in [
        ("mel", "logits"),
        ("codes", "pcm"),
        ("tokens", "codes"),
        ("tokens", "pcm"),
    ] {
        let (mut host, peer) = pair_host();
        let baseline = host.inspections.v2.bytes;
        request_pair(&mut host, &peer, 1, "A");
        let load = next(&mut host, PRIMARY);
        let mut model = paired_model();
        if let Outcome::Loaded {
            inputs, outputs, ..
        } = &mut model
        {
            if !inputs.contains(&input) {
                inputs.push(input);
            }
            if !outputs.contains(&output) {
                outputs.push(output);
            }
        }
        pair_reply(&mut host, load.key, model, false);
        assert_eq!(peer.inspect(&mut host, 2)["models"], serde_json::json!([]));
        let cleanup = next(&mut host, PRIMARY);
        assert!(matches!(cleanup.action, Action::Unload(id) if id == "A"));
        pair_reply(&mut host, cleanup.key, Outcome::Ack, false);
        peer.error(&mut host, 1, "unsupported");
        assert_eq!(host.inspections.v2.bytes, baseline);
        request_pair(&mut host, &peer, 3, "A");
        let retry = next(&mut host, PRIMARY);
        pair_reply(&mut host, retry.key, paired_model(), false);
        peer.frame(&mut host, 3, 1);
    }
}

#[test]
fn permit_waiters_yield_to_holder_and_resume_by_priority_on_cancellation() {
    let (mut host, peer) = pair_host();
    request_pair(&mut host, &peer, 1, "A");
    let load = next(&mut host, PRIMARY);
    pair_reply(&mut host, load.key, paired_model(), false);
    peer.frame(&mut host, 1, 1);
    let [low, medium, high] = [2, 3, 4].map(|id| {
        peer.request_open(&mut host, id, "A");
        let open = next(&mut host, PRIMARY);
        pair_reply(&mut host, open.key, Outcome::Ack, false);
        peer.frame(&mut host, id, 1);
        open.session
    });
    peer.generate(&mut host, 5, low, Priority::Warmup, 1);
    let holder = next(&mut host, PRIMARY);
    peer.generate(&mut host, 6, medium, Priority::Speculative, 1);
    peer.generate(&mut host, 7, high, Priority::Live, 1);
    pair_reply(&mut host, holder.key, Outcome::Yielded, true);
    for request in [7, 6] {
        let waiter = next(&mut host, PRIMARY);
        assert_eq!(waiter.key.request, request);
        pair_reply(&mut host, waiter.key, Outcome::WaitingForStage, true);
    }
    request_pair(&mut host, &peer, 8, "B");
    let control = next(&mut host, PRIMARY);
    assert!(matches!(control.action, Action::Load { .. }));
    pair_reply(&mut host, control.key, Outcome::WaitingForStage, true);
    for _ in 0..2 {
        let poll = next(&mut host, PRIMARY);
        assert_eq!(poll.key, holder.key);
        pair_reply(&mut host, holder.key, Outcome::Yielded, true);
    }
    peer.send(&mut host, 9, 9, 0, Op::Cancel { request_id: 5 });
    let cancel = next(&mut host, PRIMARY);
    assert!(matches!(cancel.action, Action::Cancel));
    pair_reply(&mut host, cancel.key, Outcome::Ack, false);
    peer.error(&mut host, 5, "cancelled");
    peer.frame(&mut host, 9, 1);
    for request in [7, 8, 6] {
        let poll = next(&mut host, PRIMARY);
        assert_eq!(poll.key.request, request);
        assert!(matches!(poll.action, Action::Poll));
        if request == 8 {
            pair_reply(&mut host, poll.key, Outcome::Pending, false);
        } else {
            pair_reply(&mut host, poll.key, step(true), false);
            peer.frame(&mut host, request, 2);
            peer.frame(&mut host, request, 1);
        }
    }
    assert_eq!(host.clients[&2].slots, 0);
}

const ROUTE: PairRoute = PairRoute {
    max_tokens: 32,
    cut: Some(1),
};

fn routed_load(kv_precision: KvPrecision) -> Op {
    Op::Load {
        model_id: "A".into(),
        device: PRIMARY,
        source: LoadSource {
            path: "root".into(),
            companion: Some("media".into()),
            companion_config: Some("settings".into()),
            repack_int8: Some(true),
            kv_precision: Some(kv_precision),
            free_vram_reserve_bytes: None,
            placement: None,
        },
    }
}

fn unload_a(peer: &Peer, host: &mut Coordinator, request: u64) {
    peer.send(
        host,
        2,
        request,
        0,
        Op::Unload {
            model_id: "A".into(),
        },
    );
}

#[test]
fn pair_route_keeps_v1_payload_and_session_ownership_across_pending_load() {
    let (mut host, v2) = paired_host(Some(ROUTE));
    let v1 = Peer::connect(&mut host, 1);
    let baseline = host.inspections;
    v1.send(&mut host, 1, 1, 0, routed_load(KvPrecision::F32));
    let load = next(&mut host, PRIMARY);
    let Action::Load { source, route, .. } = load.action else {
        panic!("expected load")
    };
    assert_eq!(route, Some(ROUTE));
    assert_eq!(source.path, Path::new("root"));
    assert_eq!(source.companion.as_deref(), Some(Path::new("media")));
    assert_eq!(
        source.companion_config.as_deref(),
        Some(Path::new("settings"))
    );
    assert_eq!(source.repack_int8, Some(true));
    assert_eq!(source.kv_precision, Some(KvPrecision::F32));
    assert_eq!(source.placement, None);
    pair_reply(&mut host, load.key, Outcome::Pending, false);
    let pending = host.inspections;
    assert_eq!(pending.v2, baseline.v2);
    v1.request_open(&mut host, 2, "A");
    assert_eq!(v1.inspect(&mut host, 3)["models"], serde_json::json!([]));
    v2.request_open(&mut host, 1, "A");
    v2.error(&mut host, 1, "not_found");
    request_pair(&mut host, &v2, 2, "A");
    v2.error(&mut host, 2, "already_exists");
    let resume = next(&mut host, PRIMARY);
    assert!(matches!(resume.action, Action::Poll));
    complete_media_load(&mut host, resume.key);
    assert_eq!(&v1.frame(&mut host, 1, 1)[28..], b"{}");
    let body = v1.inspect(&mut host, 4);
    let expected = serde_json::json!({
        "model_id": "A", "device": "cuda:2", "max_tokens": 32, "sample_rate": 8000,
        "inputs": ["tokens", "embeddings", "mel", "codes"],
        "outputs": ["tokens", "logits", "codes", "pcm"],
        "resident_bytes": 321, "active_sessions": 0
    });
    assert_eq!(body["models"], serde_json::json!([expected]));
    assert_eq!(body["devices"][1]["resident_bytes"], 161);
    assert_eq!(body["devices"][1]["peak_bytes"], 700);
    assert_eq!(body["devices"][2]["resident_bytes"], 160);
    assert_eq!(body["devices"][2]["peak_bytes"], 600);
    let charge = expected.to_string().len() + usize::MAX.to_string().len() - 1;
    assert_eq!(host.inspections.v1.bytes, baseline.v1.bytes + charge);
    assert!(host.inspections.v1.bytes <= pending.v1.bytes);
    assert_eq!(v2.inspect(&mut host, 3)["models"], serde_json::json!([]));
    unload_a(&v2, &mut host, 4);
    v2.error(&mut host, 4, "not_found");
    let open = next(&mut host, PRIMARY);
    assert!(matches!(
        open.action,
        Action::Open {
            sharing: PrefixSharing::Isolated,
            max_tokens: 32,
            ..
        }
    ));
    pair_reply(&mut host, open.key, Outcome::Ack, false);
    v1.frame(&mut host, 2, 1);
    v2.fork(&mut host, 5, open.session, None);
    v2.error(&mut host, 5, "not_found");
    v1.generate(&mut host, 5, open.session, Priority::Live, 0);
    assert!(poll(&mut host, PRIMARY).is_none());
    v1.send(&mut host, 9, 6, 0, Op::Cancel { request_id: 5 });
    v1.error(&mut host, 5, "cancelled");
    v1.frame(&mut host, 6, 1);
    v1.send(&mut host, 10, 7, open.session, Op::Close);
    let close = next(&mut host, PRIMARY);
    assert!(matches!(close.action, Action::Close));
    pair_reply(&mut host, close.key, Outcome::Ack, false);
    v1.frame(&mut host, 7, 1);
    unload_a(&v1, &mut host, 8);
    let unload = next(&mut host, PRIMARY);
    pair_reply(&mut host, unload.key, Outcome::Ack, false);
    v1.frame(&mut host, 8, 1);
    assert_eq!(host.inspections, baseline);
}

fn complete_media_load(host: &mut Coordinator, key: Key) {
    let mut model = paired_model();
    if let Outcome::Loaded {
        inputs,
        outputs,
        sample_rate,
        ..
    } = &mut model
    {
        inputs.extend(["mel", "codes"]);
        outputs.extend(["codes", "pcm"]);
        *sample_rate = Some(8000);
    }
    host.complete(Reply {
        key,
        device: PRIMARY,
        result: Ok(model),
        stats: Stats {
            resident_bytes: 160,
            peak_bytes: 600,
            ..Stats::default()
        },
        pair: Some(Box::new(crate::api::PairStats {
            continuation: Stats {
                resident_bytes: 161,
                peak_bytes: 700,
                ..Stats::default()
            },
            reserved: false,
            retire: false,
        })),
    });
}

#[test]
fn pair_route_rejects_mismatched_loads_and_refunds_both_views() {
    let (mut host, v2) = paired_host(Some(ROUTE));
    let v1 = Peer::connect(&mut host, 1);
    let baseline = host.inspections;
    v1.request_load(&mut host, 1, OTHER, "A");
    v1.error(&mut host, 1, "unsupported");
    v2.request_load(&mut host, 1, PRIMARY, "A");
    v2.error(&mut host, 1, "unsupported");
    request_pair(&mut host, &v1, 1, "A");
    v1.error(&mut host, 1, "unsupported_version");
    v1.send(&mut host, 1, 1, 0, routed_load(KvPrecision::Int8G64));
    v1.error(&mut host, 1, "unsupported");
    let queued = Peer::connect(&mut host, 3);
    queued.request_load(&mut host, 1, PRIMARY, "A");
    host.handle(Event::Disconnected { client: queued.id })
        .expect("withdraw");
    assert_eq!(host.inspections, baseline);
    assert!(poll(&mut host, PRIMARY).is_none());

    for (context, cut, endpoint, code) in [
        (31, 1, "mel", "resource_limit"),
        (32, 2, "mel", "unsupported"),
        (32, 1, "mel_block", "unsupported"),
        (32, 1, "conditioned_tokens", "unsupported"),
    ] {
        let load = v1.start_load(&mut host, 1, PRIMARY, "A");
        v1.request_open(&mut host, 2, "A");
        let mut model = paired_model();
        if let Outcome::Loaded {
            inputs,
            max_tokens,
            placement: Some(p),
            ..
        } = &mut model
        {
            inputs.push(endpoint);
            *max_tokens = context;
            p.stages[0].end = cut;
            p.stages[1].start = cut;
            p.stages[1].end = cut + 1;
        }
        pair_reply(&mut host, load.key, model, false);
        assert_eq!(v1.inspect(&mut host, 3)["models"], serde_json::json!([]));
        request_pair(&mut host, &v2, 1, "A");
        v2.error(&mut host, 1, "already_exists");
        let cleanup = next(&mut host, PRIMARY);
        assert!(matches!(cleanup.action, Action::Unload(id) if id == "A"));
        pair_reply(&mut host, cleanup.key, Outcome::Ack, false);
        v1.error(&mut host, 1, code);
        v1.error(&mut host, 2, "not_found");
        assert_eq!(host.inspections, baseline);
        assert!(host.sessions.is_empty());
    }

    request_pair(&mut host, &v2, 1, "A");
    let load = next(&mut host, PRIMARY);
    assert!(matches!(load.action, Action::Load { route: None, .. }));
    pair_reply(&mut host, load.key, paired_model(), false);
    v2.frame(&mut host, 1, 1);
    assert_eq!(host.inspections.v1, baseline.v1);
    assert_eq!(
        v2.inspect(&mut host, 2)["models"][0]["continuation_device"],
        "cuda:1"
    );
    assert_eq!(v1.inspect(&mut host, 3)["models"], serde_json::json!([]));
    unload_a(&v1, &mut host, 4);
    v1.error(&mut host, 4, "not_found");
    let private = v1.start_load(&mut host, 5, PRIMARY, "B");
    v1.request_open(&mut host, 6, "B");
    host.complete(Reply {
        key: private.key,
        device: PRIMARY,
        result: Err(Fault::Cancelled),
        stats: Stats::default(),
        pair: None,
    });
    v1.error(&mut host, 5, "cancelled");
    v1.error(&mut host, 6, "not_found");
    assert_eq!(host.inspections.v1, baseline.v1);
    let retry = v1.start_load(&mut host, 7, PRIMARY, "B");
    pair_reply(&mut host, retry.key, loaded(), false);
    v1.error(&mut host, 7, "backend_failure");
    assert_eq!(host.inspections, baseline);
}

#[test]
fn pair_route_reserves_escaped_name_in_only_the_matching_inspection_before_dispatch() {
    let (mut host, v2) = paired_host(Some(ROUTE));
    let v1 = Peer::connect(&mut host, 1);
    let name = "\"\n\\\u{1}é";
    let maximum = serde_json::json!({
        "model_id": name, "device": "cuda:2", "max_tokens": 32, "sample_rate": u32::MAX,
        "inputs": ["tokens", "embeddings", "mel", "codes"],
        "outputs": ["tokens", "logits", "codes", "pcm"],
        "resident_bytes": u64::MAX, "active_sessions": usize::MAX
    });
    // Leave room for one comma and exactly one maximum private entry.
    host.inspections.v1 = Budget {
        bytes: wire::MAX_PAYLOAD - maximum.to_string().len() - 1,
        charged: 1,
    };
    let baseline = host.inspections;
    v1.request_load(&mut host, 1, PRIMARY, &format!("{name}x"));
    v1.error(&mut host, 1, "resource_limit");
    assert!(poll(&mut host, PRIMARY).is_none());
    assert_eq!(host.inspections, baseline);
    v1.request_load(&mut host, 2, PRIMARY, name);
    assert_eq!(host.inspections.v1.bytes, wire::MAX_PAYLOAD);
    assert_eq!(host.inspections.v2, baseline.v2);
    request_pair(&mut host, &v2, 1, "B");
    let load = next(&mut host, PRIMARY);
    assert_eq!(load.key.client, v1.id);
    pair_reply(&mut host, load.key, paired_model(), false);
    v1.frame(&mut host, 2, 1);
    let load = next(&mut host, PRIMARY);
    assert_eq!(load.key.client, v2.id);
    pair_reply(&mut host, load.key, paired_model(), false);
    v2.frame(&mut host, 1, 1);
    assert_eq!(v1.inspect(&mut host, 3)["models"][0]["model_id"], name);
    assert_eq!(v2.inspect(&mut host, 2)["models"][0]["model_id"], "B");
    host.lane_failed(PRIMARY);
    assert_eq!(host.inspections, baseline);
}

fn telemetry_charge(device: Device) -> usize {
    let mut maximum = DeviceSummary::maximum(device);
    let full = wire::encoded_len(&maximum).expect("maximum device");
    maximum.telemetry = None;
    full - wire::encoded_len(&maximum).expect("legacy device")
}

#[test]
fn inspect_reserves_adapter_details_before_device_initialization() {
    let device = Device::Wgpu;
    let mut host = coordinator(&[device]);
    let peer = Peer::connect(&mut host, 1);
    let load = peer.start_load(&mut host, 1, device, "A");
    reply_with_stats(
        &mut host,
        device,
        load.key,
        Ok(loaded()),
        Stats {
            resident_bytes: u64::MAX,
            peak_bytes: u64::MAX,
            adapter: Some(wire::Adapter {
                device_type: wire::AdapterType::IntegratedGpu,
                vendor: u32::MAX,
                device: u32::MAX,
            }),
            ..Stats::default()
        },
    );
    peer.frame(&mut host, 1, 1);
    peer.send(&mut host, 3, 2, 0, Op::Inspect);
    let bytes = peer.frame(&mut host, 2, 1);
    let body: serde_json::Value = serde_json::from_slice(&bytes[28..]).expect("inspection");
    let adapter = &body["devices"][0]["adapter"];
    assert_eq!(adapter["device_type"], "integrated_gpu");
    assert_eq!(adapter["vendor"], u32::MAX);
    assert_eq!(adapter["device"], u32::MAX);
    assert_eq!(
        bytes.len() - 28,
        host.inspections.v1.bytes - (usize::MAX.to_string().len() - 1)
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
            placement: None,
        })
        .expect("entry charge")
    };
    let baseline = host.inspections.v2.bytes;
    let remaining = wire::MAX_PAYLOAD - baseline - entry(first, CPU) - entry("", OTHER) - 1;
    let mut large = "a".repeat(remaining + 1);
    let a = peer.start_load(&mut host, 1, CPU, first);
    let b = peer.start_load(&mut host, 2, OTHER, &large);
    let empty = peer.inspect(&mut host, 3);
    assert!(empty["models"].as_array().expect("models").is_empty());
    reply(&mut host, CPU, a.key, Ok(loaded()));
    reply(&mut host, OTHER, b.key, Ok(loaded()));
    peer.frame(&mut host, 1, 1);
    assert!(peer.frames.try_recv().is_err());
    assert!(poll(&mut host, CPU).is_none());
    let cleanup = next(&mut host, OTHER);
    assert!(matches!(cleanup.action, Action::Unload(id) if id == large));
    peer.send(&mut host, 3, 8, 0, Op::Inspect);
    let bytes = peer.frame(&mut host, 8, 1);
    assert!(bytes.len() - 28 <= host.inspections.v1.bytes);
    let body: serde_json::Value = serde_json::from_slice(&bytes[28..]).expect("inspection");
    assert_eq!(body["models"].as_array().expect("models").len(), 1);
    assert_eq!(body["models"][0]["model_id"], first);
    reply(&mut host, OTHER, cleanup.key, Ok(Outcome::Ack));
    peer.error(&mut host, 2, "resource_limit");
    assert_eq!(host.inspections.v2.bytes, baseline + entry(first, CPU));
    large.truncate(remaining);
    let retry = peer.start_load(&mut host, 4, OTHER, &large);
    reply(&mut host, OTHER, retry.key, Ok(loaded()));
    peer.frame(&mut host, 4, 1);
    assert_eq!(host.inspections.v2.bytes, wire::MAX_PAYLOAD);
    peer.open(&mut host, 5, first);
    peer.send(&mut host, 3, 6, 0, Op::Inspect);
    let bytes = peer.frame(&mut host, 6, 1);
    assert_eq!(
        bytes.len() - 28,
        wire::MAX_PAYLOAD
            - telemetry_charge(CPU)
            - telemetry_charge(OTHER)
            - 2 * (usize::MAX.to_string().len() - 1)
    );
    peer.send(&mut host, 2, 7, 0, Op::Unload { model_id: large });
    let unload = next(&mut host, OTHER);
    reply(&mut host, OTHER, unload.key, Ok(Outcome::Ack));
    peer.frame(&mut host, 7, 1);
    assert_eq!(host.inspections.v2.bytes, baseline + entry(first, CPU));
}
