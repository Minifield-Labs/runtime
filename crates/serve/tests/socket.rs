#![cfg(unix)]

#[path = "support/assets.rs"]
mod assets;
#[path = "support/conditioned.rs"]
mod conditioned;
#[path = "socket/playback.rs"]
mod playback;
mod support;

use assets::{Cpu, companion, gguf, quantized_gguf};
use minifield_engine_api::EncoderSegments;
use minifield_executor_core::{
    EncoderInput, PointerAnswer, PointerQuestion, PointerQuestionKind,
    session::{BundleSource, InputChunk, OutputChunk, OutputKind, Sampling},
};
use serde_json::{Value, json};
use std::{
    fs,
    io::{Read, Write},
    os::unix::{
        fs::{MetadataExt, PermissionsExt},
        net::UnixListener,
    },
    path::Path,
    process::Stdio,
    thread,
    time::Instant,
};
use support as bundle;
use support::{
    Bundle, CANCEL, CHUNK, CLOSE, CONTEXT, CREDIT, Client, Directory, FORK, GENERATE, INSPECT,
    LIMIT, LOAD, Load, OK, OPEN, PREFILL, Process, RESTORE, Result, SNAPSHOT, Server, Stream,
    UNLOAD, VOCAB, WAIT, WIDTH, advance, command, device, header, logits, model, number, pcm,
};

const CPU_BYTES: u64 = 64 << 20;
const PROMPT: [u32; 7] = [2, 4, 7, 1, 9, 6, 3];

#[test]
fn numeric_stream_frames_are_v2_only() -> Result {
    let server = Server::start(&[("cpu", CPU_BYTES)], 1, 1)?;
    let mut v1 = server.connect()?;
    let mut v2 = server.connect()?;
    v2.version = 2;

    // Only a well-formed, version-compatible frame reaches session lookup.
    for (op, body) in [
        (
            PREFILL,
            json!({"mel_block":{"frames":[[0.25]],"trim_left":0,"trim_right":0,
                "position":0,"reset":true}}),
        ),
        (
            PREFILL,
            json!({"conditioned_tokens":{"tokens":[3],"indices":[]}}),
        ),
        (
            GENERATE,
            json!({"output":"conditioned_pcm","priority":"Live","credits":1,
                "max_steps":0,"min_steps":0,"seed":u64::MAX,"finish":true}),
        ),
    ] {
        v1.reject(op, 1, &body, "invalid_request")?;
        v2.reject(op, 1, &body, "not_found")?;
    }
    server.terminate()
}

#[test]
fn cow_shared_socket() -> Result {
    support::shared_socket("cpu")
}

#[test]
fn fork_cpu_continuations() -> Result {
    support::fork::matrix("cpu", false)?;
    support::fork::matrix("cpu", true)
}

#[test]
fn fork_reserves_both_caps_and_keeps_limits_and_snapshots_private() -> Result {
    let server = Server::start(&[("cpu", CPU_BYTES)], 3, 2)?;
    let path = server.path("bundle");
    Bundle::hybrid().save(&path)?;
    let mut owner = server.connect()?;
    let mut peer = server.connect()?;
    for name in ["a", "b"] {
        owner.load(name, &path, "cpu")?;
    }
    let parent = owner.open_with("a", &json!({"max_tokens":4}))?;
    peer.reject(FORK, parent, &json!({}), "not_found")?;
    owner.reject(FORK, u64::MAX, &json!({}), "not_found")?;
    let child = owner.fork(parent, None)?;
    owner.prefill(child, &json!({"tokens":[1,2,3]}))?;
    owner.reject(PREFILL, child, &json!({"tokens":[4,5]}), "resource_limit")?;
    owner.prefill(parent, &json!({"tokens":[4,5]}))?;
    let saved = owner.snapshot(parent)?;
    let other = owner.snapshot(child)?;
    for (session, foreign) in [(child, saved), (parent, other), (parent, u64::MAX)] {
        let body = json!({"snapshot_id":foreign});
        owner.reject(FORK, session, &body, "not_found")?;
        owner.reject(RESTORE, session, &body, "not_found")?;
    }
    // Model a is full but the global pool still has room for b.
    owner.reject(FORK, parent, &json!({}), "resource_limit")?;
    let b = peer.open("b")?;
    peer.reject(FORK, b, &json!({}), "resource_limit")?;
    let report = peer.inspect()?;
    assert_eq!(model(&report, "a")?["active_sessions"], 2);
    assert_eq!(model(&report, "b")?["active_sessions"], 1);
    owner.close(child)?;
    let sibling = peer.fork(b, None)?;
    peer.close(sibling)?;
    let branch = owner.fork(parent, Some(saved))?;
    owner.close(parent)?;
    for op in [RESTORE, FORK] {
        owner.reject(op, branch, &json!({"snapshot_id":saved}), "not_found")?;
    }
    owner.reject(FORK, parent, &json!({}), "not_found")?;
    peer.reject(UNLOAD, 0, &json!({"model_id":"a"}), "busy")?;
    assert_eq!(model(&peer.inspect()?, "a")?["active_sessions"], 1);
    owner.reject(GENERATE, branch, &advance("tokens", 3), "resource_limit")?;
    owner.tokens(branch, 2)?;
    drop(owner);
    peer.wait_active("a", 0)?;
    peer.unload("a")?;
    peer.close(b)?;
    peer.unload("b")
}

#[test]
fn fork_during_prefill_never_publishes_a_partial_cursor() -> Result {
    let (_server, mut client) = loaded()?;
    let parent = client.open("a")?;
    let input = json!({"tokens":PROMPT.repeat(7)});
    let prefill = client.send(PREFILL, parent, &input)?;
    let request = client.send(FORK, parent, &json!({}))?;
    let first = client.read()?;
    let second = client.read()?;
    let first_is_prefill = first.id == prefill;
    let (ack, fork) = if first_is_prefill {
        (first, second)
    } else {
        (second, first)
    };
    ack.ack(PREFILL, prefill, parent);
    let child = if fork.flags == OK {
        assert!(first_is_prefill);
        fork.ack(FORK, request, fork.session);
        fork.session
    } else {
        fork.error(FORK, request, parent, "busy");
        client.send_as(request, FORK, parent, &json!({}))?;
        let reply = client.read()?;
        reply.ack(FORK, request, reply.session);
        reply.session
    };
    assert_ne!(child, 0);
    assert_ne!(child, parent);
    client.send_as(request, PREFILL, child, &json!({"tokens":[5]}))?;
    client.read()?.ack(PREFILL, request, child);
    let reference = client.open("a")?;
    client.prefill(reference, &input)?;
    client.prefill(reference, &json!({"tokens":[5]}))?;
    same_rows(&client.scores(child, 2)?, &client.scores(reference, 2)?);
    client.close(reference)?;
    client.close(parent)?;
    client.close(child)
}

#[test]
fn fork_streams_have_independent_credits_and_cancellation() -> Result {
    let (_server, mut client) = loaded()?;
    let reference = client.start("a")?;
    let expected = client.tokens(reference, 3)?;
    client.close(reference)?;
    let parent = client.start("a")?;
    let child = client.fork(parent, None)?;
    let mut park = |session, priority: &str| -> Result<Stream> {
        let body = json!({"output":"tokens","max_steps":2,"priority":priority,"credits":0});
        let id = client.send(GENERATE, session, &body)?;
        Ok(Stream {
            id,
            session,
            steps: 2,
        })
    };
    let live = park(parent, "Live")?;
    let speculative = park(child, "Speculative")?;
    for session in [parent, child] {
        client.reject(FORK, session, &json!({}), "busy")?;
    }
    for stream in [speculative, live] {
        assert_eq!(client.one_chunk(stream)?["token"], expected[0]);
    }
    client.cancel(speculative)?;
    assert_eq!(client.tokens(child, 2)?, expected[1..]);
    client.close(child)?;
    let remaining = Stream { steps: 1, ..live };
    let chunks = client.release_with(&[remaining], |body| number(&body["token"]))?;
    assert_eq!(chunks, [(live.id, u64::from(expected[1]))]);
    assert_eq!(client.tokens(parent, 1)?, expected[2..]);
    client.close(parent)
}

#[test]
fn kernel_cache_cpu_does_not_create_storage_or_accept_client_policy() -> Result {
    use std::os::unix::ffi::OsStrExt;
    let dir = Directory::new()?;
    let cache = dir
        .0
        .canonicalize()?
        .join(std::ffi::OsStr::from_bytes(b"cache-\xff"));
    let server = Server::with_options(&[("cpu", CPU_BYTES)], 2, 2, Some("resident"), Some(&cache))?;
    let path = server.path("bundle");
    Bundle::hybrid().save(&path)?;
    let mut client = server.connect()?;
    client.reject(
        LOAD,
        0,
        &json!({"model_id":"a","device":"cpu","path":path,"kernel_cache":"client"}),
        "invalid_request",
    )?;
    client.load("a", &path, "cpu")?;
    client.start("a")?;
    server.terminate()?;
    assert!(!cache.try_exists()?);
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn kernel_cache_clear_is_exclusive_and_scoped_before_startup() -> Result {
    use minifield_kernel_cache::Key;
    use std::{os::unix::fs::OpenOptionsExt, process::Command};

    let dir = Directory::new()?;
    let root = dir.0.canonicalize()?;
    let socket = root.join("s");
    let payload = b"test PTX\0";
    let name = Key::new("arch", "driver", b"source", &[]).filename(payload);
    let entry = root.join(name);
    let temp = root.join(format!("{}.tmp.123", "a".repeat(64)));
    let foreign = root.join("other.tmp.123");
    for path in [&entry, &temp, &foreign] {
        fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)?
            .write_all(payload)?;
    }
    let binary = env!("CARGO_BIN_EXE_minifield-serve");
    let clear = "--clear-kernel-cache";
    for output in [
        Command::new(binary).arg(clear).output()?,
        Command::new(binary).args([clear, ""]).output()?,
        Command::new(binary).args([clear, "--socket"]).output()?,
        Command::new(binary)
            .arg(clear)
            .arg(&root)
            .arg(clear)
            .arg(&root)
            .output()?,
        Command::new(binary)
            .arg(clear)
            .arg(&root)
            .arg("--socket")
            .arg(&socket)
            .output()?,
        command(&socket).arg(clear).arg(&root).output()?,
    ] {
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        assert!(!socket.try_exists()?);
    }
    assert_eq!(fs::read(&entry)?, payload);
    assert_eq!(fs::read(&temp)?, payload);
    let missing = root.join("missing");
    for path in [&root, &missing] {
        let output = Command::new(binary).arg(clear).arg(path).output()?;
        assert!(output.status.success(), "{output:?}");
        assert!(output.stdout.is_empty() && output.stderr.is_empty());
    }
    assert!(!entry.try_exists()? && !temp.try_exists()? && !missing.try_exists()?);
    assert_eq!(fs::read(foreign)?, payload);
    Ok(())
}

fn cpu() -> Result<(Server, Client)> {
    let server = Server::start(&[("cpu", CPU_BYTES)], 12, 8)?;
    let client = server.connect()?;
    Ok((server, client))
}

fn loaded() -> Result<(Server, Client)> {
    let (server, mut client) = cpu()?;
    let path = server.path("a");
    Bundle::hybrid().save(&path)?;
    client.load("a", &path, "cpu")?;
    Ok((server, client))
}

fn single(output: &str) -> Value {
    json!({"output":output,"priority":"Live","credits":1})
}

impl Client {
    fn start(&mut self, model_id: &str) -> Result<u64> {
        let session = self.open(model_id)?;
        self.prefill(session, &json!({"tokens":PROMPT}))?;
        Ok(session)
    }

    fn one(&mut self, session: u64, output: &str) -> Result<Value> {
        let [chunk]: [Value; 1] = self
            .generate(session, &single(output))?
            .try_into()
            .map_err(|_| "expected one result")?;
        Ok(chunk)
    }
}

fn same_bits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (x, y) in actual.iter().zip(expected) {
        assert_eq!(x.to_bits(), y.to_bits(), "{x:?} != {y:?}");
    }
}

fn same_rows(actual: &[Vec<f32>], expected: &[Vec<f32>]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        same_bits(a, b);
    }
}

fn argmax(row: &[f32]) -> Result<u32> {
    let index = (1..row.len()).fold(0, |best, i| if row[i] > row[best] { i } else { best });
    Ok(u32::try_from(index)?)
}

#[test]
fn startup_requires_valid_limits_and_never_replaces_an_existing_path() -> Result {
    let dir = Directory::new()?;
    let existing = dir.0.join("occupied");
    fs::write(&existing, b"keep")?;
    let vacant = dir.0.join("vacant");
    // The numeric limit fits u64 but the loader's retained host budget does not.
    let excessive = format!("cpu={}", u64::MAX / 3);
    let valid = "cpu=1048576";
    for (path, limit, extra) in [
        (&existing, valid, &[][..]),
        (&vacant, "cpu=0", &[]),
        (&vacant, excessive.as_str(), &[]),
        (&vacant, valid, &["--prefix-sharing"]),
        (&vacant, valid, &["--prefix-sharing", "auto"]),
        (
            &vacant,
            valid,
            &[
                "--prefix-sharing",
                "isolated",
                "--prefix-sharing",
                "resident",
            ],
        ),
    ] {
        let mut child = Process(
            command(path)
                .args([
                    "--memory-limit",
                    limit,
                    "--max-sessions",
                    "2",
                    "--max-sessions-per-model",
                    "1",
                ])
                .args(extra)
                .stderr(Stdio::null())
                .spawn()?,
        );
        let deadline = Instant::now() + WAIT;
        loop {
            if let Some(status) = child.0.try_wait()? {
                assert!(!status.success());
                let mut stdout = child.0.stdout.take().ok_or("no readiness pipe")?;
                assert_eq!(stdout.read(&mut [0])?, 0, "invalid startup emitted output");
                break;
            }
            assert!(!vacant.exists(), "invalid startup created a socket");
            assert!(
                Instant::now() < deadline,
                "invalid startup did not terminate"
            );
            thread::yield_now();
        }
    }
    assert_eq!(fs::read(existing)?, b"keep");
    assert!(!vacant.exists());
    let (server, mut client) = cpu()?;
    assert_eq!(
        fs::metadata(server.path("s"))?.permissions().mode() & 0o777,
        0o600
    );
    assert_eq!(
        client.inspect()?,
        json!({"models":[],"devices":[{"device":"cpu","resident_bytes":0,"peak_bytes":0}]})
    );
    server.terminate()
}

#[test]
fn signals_release_the_socket_for_restart_with_idle_or_blocked_clients() -> Result {
    let dir = Directory::new()?;
    let socket = dir.0.join("s");
    let bundle = dir.0.join("bundle");
    Bundle::hybrid().save(&bundle)?;
    for signal in ["TERM", "INT"] {
        let mut idle = Process::start(&socket, &[("cpu", CPU_BYTES)], 2, 2, None, None)?;
        idle.stop(signal)?;
        assert!(!socket.try_exists()?);

        let mut server = Process::start(&socket, &[("cpu", CPU_BYTES)], 2, 2, None, None)?;
        let mut client = Client::connect(&socket, WAIT)?;
        client.load("a", &bundle, "cpu")?;
        let session = client.start("a")?;
        client.park(session, 2, "Live")?;
        client.load(&"x".repeat(2 << 20), &bundle, "cpu")?;
        let mut blocked = Client::connect(&socket, WAIT)?;
        blocked.send(INSPECT, 0, &json!({}))?;
        // Observe the writer starting its large reply, then stop consuming it.
        let mut reply = [0; 28];
        blocked.io.read_exact(&mut reply)?;
        assert!(u32::from_le_bytes(reply[24..].try_into()?) > 2 << 20);
        let mut partial = Client::connect(&socket, WAIT)?;
        partial.inspect()?;
        partial.io.write_all(b"MF")?; // Leave a reader partway through a frame.
        server.stop(signal)?;
        assert!(!socket.try_exists()?);
        assert_eq!(client.io.read(&mut [0])?, 0);
    }
    Ok(())
}

#[test]
fn signal_cleanup_preserves_another_listener_at_the_original_path() -> Result {
    let dir = Directory::new()?;
    let socket = dir.0.join("s");
    let mut server = Process::start(&socket, &[("cpu", CPU_BYTES)], 2, 2, None, None)?;
    fs::rename(&socket, dir.0.join("moved"))?;
    let _replacement = UnixListener::bind(&socket)?;
    let before = fs::symlink_metadata(&socket)?;
    server.stop("TERM")?;
    let after = fs::symlink_metadata(&socket)?;
    assert_eq!((after.dev(), after.ino()), (before.dev(), before.ino()));
    Ok(())
}

#[test]
fn framing_rejections_preserve_alignment_and_fatal_errors_close_only_the_offender() -> Result {
    let (server, mut peer) = cpu()?;
    let mut invalid_version = header(INSPECT, 4, 0, 2);
    invalid_version[4] = 99;
    let mut invalid_magic = header(INSPECT, 4, 0, 2);
    invalid_magic[0] = b'!';
    for (raw, code) in [
        (invalid_version, "unsupported_version"),
        (invalid_magic, "invalid_request"),
        (header(INSPECT, 4, 0, 0), "invalid_request"),
        (header(INSPECT, 4, 0, LIMIT + 1), "resource_limit"),
        (header(INSPECT, 4, 0, u32::MAX), "resource_limit"),
    ] {
        let mut client = server.connect()?;
        client.io.write_all(&raw)?; // No body: rejection must precede allocation or reading.
        client.read()?.error(INSPECT, 4, 0, code);
        assert_eq!(client.io.read(&mut [0])?, 0);
        peer.inspect()?;
    }
    let mut client = server.connect()?;
    client.reject(255, 0, &json!({"unrecognized":true}), "unsupported")?;
    for (id, flags, payload) in [(8, 0_u16, b"{?"), (6, 1, b"{}"), (5, 0, b"\xff\x00")] {
        let mut raw = header(INSPECT, id, 0, 2);
        raw[6..8].copy_from_slice(&flags.to_le_bytes());
        client.io.write_all(&raw)?;
        client.io.write_all(payload)?;
        client.read()?.error(INSPECT, id, 0, "invalid_request");
        client.send_as(id, INSPECT, 0, &json!({}))?;
        client.read()?.check(INSPECT, id, 0, OK);
    }
    client.inspect()?;
    peer.inspect()?;
    Ok(())
}

#[test]
fn numeric_stream_placement_binds_versions_and_rejects_invalid_loads() -> Result {
    let (server, mut legacy) = cpu()?;
    for (bound, next) in [(1, 2), (2, 1), (2, 99)] {
        let mut client = server.connect()?;
        client.version = bound;
        client.inspect()?;
        let mut raw = header(INSPECT, 5, 0, 2);
        raw[4] = next;
        client.io.write_all(&raw)?;
        client.read()?.error(INSPECT, 5, 0, "unsupported_version");
        assert_eq!(client.io.read(&mut [0])?, 0);
    }

    let mut client = server.connect()?;
    client.version = 2;
    let pair = json!({
        "model_id":"a", "path":server.path("absent"), "device":"cuda:0",
        "continuation_device":"cuda:1", "max_tokens":64
    });
    legacy.reject(LOAD, 0, &pair, "invalid_request")?;
    client.reject(LOAD, 0, &pair, "unsupported")?;
    for (field, value) in [
        ("continuation_device", json!("cuda:00")),
        ("continuation_device", json!(null)),
        ("device", json!("cpu")),
        ("max_tokens", json!(0)),
        ("max_tokens", json!(131_073)),
        ("max_tokens", json!(1.5)),
        ("companion", json!("other")),
        ("repack_int8", json!(false)),
        ("kv_precision", json!("int8_g64")),
    ] {
        let mut invalid = pair.clone();
        invalid[field] = value;
        client.reject(LOAD, 0, &invalid, "invalid_request")?;
    }
    for missing in ["max_tokens", "continuation_device"] {
        let mut invalid = pair.clone();
        invalid.as_object_mut().ok_or("load")?.remove(missing);
        client.reject(LOAD, 0, &invalid, "invalid_request")?;
    }

    let report = client.inspect()?;
    assert_eq!(report["models"], json!([]));
    let stats = device(&report, "cpu")?;
    assert_eq!(stats["limit_bytes"], CPU_BYTES);
    assert_eq!(stats["available"], true);
    assert_eq!(stats["pending_operations"], 0);
    assert_eq!(stats["resident_bytes"], 0);
    assert_eq!(
        legacy.inspect()?["devices"],
        json!([{"device":"cpu","resident_bytes":0,"peak_bytes":0}])
    );
    Ok(())
}

#[test]
fn numeric_stream_conditioned_playback() -> Result {
    let (server, mut legacy) = loaded()?;
    let mut client = server.connect()?;
    client.version = 2;
    let path = server.path("media");
    conditioned::fixture().save(&path)?;
    let baseline = client.inspect()?;
    legacy.reject(LOAD, 0, &cpu_load("media", &path), "unsupported")?;
    let rejected = client.inspect()?;
    assert_eq!(rejected["models"], baseline["models"]);
    let weights = |report: &Value| number(&device(report, "cpu")?["resident_weight_bytes"]);
    assert_eq!(weights(&rejected)?, weights(&baseline)?);

    client.load("media", &path, "cpu")?;
    let visible = legacy.inspect()?;
    model(&visible, "a")?;
    assert!(model(&visible, "media").is_err());
    legacy.reject(
        OPEN,
        0,
        &json!({"model_id":"media","limits":{}}),
        "not_found",
    )?;
    legacy.reject(UNLOAD, 0, &json!({"model_id":"media"}), "not_found")?;
    playback::exercise(&mut client, "media")?;
    client.unload("media")?;
    assert_eq!(weights(&client.inspect()?)?, weights(&baseline)?);
    server.terminate()
}

#[test]
fn numeric_stream_current_scores_allow_one_explicit_choice_at_the_context_limit() -> Result {
    let (server, mut legacy) = loaded()?;
    let old = legacy.start("a")?;
    legacy.reject(GENERATE, old, &single("logits"), "invalid_request")?;
    let greedy = legacy.scores(old, 2)?;
    let mut client = server.connect()?;
    client.version = 2;
    let session = client.open_with("a", &json!({"max_tokens":PROMPT.len()+1}))?;
    client.prefill(session, &json!({"tokens":PROMPT}))?;
    let snapshot = client.snapshot(session)?;
    for (field, value) in [
        ("sampling", json!({})),
        ("finish", json!(false)),
        ("max_steps", json!(null)),
        ("max_steps", json!(0)),
    ] {
        let mut invalid = single("logits");
        invalid[field] = value;
        client.reject(GENERATE, session, &invalid, "invalid_request")?;
    }
    let out_of_range = [1e80_f64; WIDTH];
    let overflow = json!({"embeddings":[out_of_range]});
    client.reject(PREFILL, session, &overflow, "invalid_request")?;
    let duplicate = br#"{"output":"logits","priority":"Live","credits":1,"credits":0}"#;
    let mut raw = header(GENERATE, 1, session, u32::try_from(duplicate.len())?);
    raw[4] = 2;
    client.io.write_all(&raw)?;
    client.io.write_all(duplicate)?;
    client
        .read()?
        .error(GENERATE, 1, session, "invalid_request");

    let mut request = single("logits");
    request["credits"] = json!(0);
    let parked = Stream {
        id: client.send(GENERATE, session, &request)?,
        session,
        steps: 1,
    };
    client.inspect()?;
    client.cancel(parked)?;
    let resumed = Stream {
        id: client.send(GENERATE, session, &request)?,
        ..parked
    };
    same_bits(&client.release(&[resumed])?[0].1, &greedy[0]);
    same_bits(&logits(client.one(session, "logits")?)?, &greedy[0]);

    let forced = (argmax(&greedy[0])? + 1) % u32::try_from(VOCAB)?;
    let mut explicit = PROMPT.to_vec();
    explicit.push(forced);
    let expected = Cpu::read(&server.path("a"))?.scores(InputChunk::Tokens(explicit), 1)?;
    assert_ne!(expected[0], greedy[1]);
    client.prefill(session, &json!({"tokens":[forced]}))?;
    same_bits(&logits(client.one(session, "logits")?)?, &expected[0]);
    client.restore(session, snapshot)?;
    same_bits(&client.scores(session, 1)?[0], &greedy[0]);
    same_bits(&logits(client.one(session, "logits")?)?, &greedy[1]);
    client.close(session)?;
    legacy.close(old)
}

#[test]
fn duplicate_id_after_a_chunk_is_fatal_only_to_the_active_connection() -> Result {
    let (server, mut peer) = loaded()?;
    let mut client = server.connect()?;
    let session = client.start("a")?;
    let stream = client.park(session, 2, "Live")?;
    let first = client.one_credit(stream)?;
    client.send_as(stream.id, INSPECT, 0, &json!({}))?;
    client
        .read()?
        .error(INSPECT, stream.id, 0, "invalid_request");
    assert_eq!(client.io.read(&mut [0])?, 0);
    peer.wait_active("a", 0)?;
    let other = peer.start("a")?;
    same_bits(&first, &peer.scores(other, 1)?[0]);
    peer.close(other)
}

#[test]
fn terminal_ids_can_be_reused_immediately_without_disturbing_other_sessions() -> Result {
    let (server, mut client) = loaded()?;
    let expected = Cpu::read(&server.path("a"))?.scores(InputChunk::Tokens(PROMPT.to_vec()), 3)?;
    let ongoing = client.start("a")?;
    let parked = client.park(ongoing, 3, "Warmup")?;
    let session = client.open("a")?;
    let id = u64::MAX;
    client.send_as(id, PREFILL, session, &json!({"tokens":[VOCAB]}))?;
    client
        .read()?
        .error(PREFILL, id, session, "invalid_request");
    client.send_as(id, PREFILL, session, &json!({"tokens":PROMPT}))?;
    client.read()?.ack(PREFILL, id, session);
    for row in &expected {
        client.send_as(id, GENERATE, session, &advance("logits", 1))?;
        let chunk = client.read()?;
        chunk.check(GENERATE, id, session, CHUNK);
        same_bits(&logits(chunk.body)?, row);
        client.read()?.ack(GENERATE, id, session);
    }
    client.send_as(id, CLOSE, session, &json!({}))?;
    client.read()?.ack(CLOSE, id, session);
    same_bits(&client.one_credit(parked)?, &expected[0]);
    client.cancel(parked)?;
    client.send_as(parked.id, GENERATE, ongoing, &advance("logits", 2))?;
    for row in &expected[1..] {
        let chunk = client.read()?;
        chunk.check(GENERATE, parked.id, ongoing, CHUNK);
        same_bits(&logits(chunk.body)?, row);
    }
    client.read()?.ack(GENERATE, parked.id, ongoing);
    client.close(ongoing)
}

fn cpu_load<'a>(model_id: &'a str, path: &'a Path) -> Load<'a> {
    Load {
        model_id,
        path,
        device: "cpu",
    }
}

fn weights(report: &Value) -> Result<u64> {
    number(&device(report, "cpu")?["resident_bytes"])
}

#[test]
fn resident_directory_and_gguf_execute_without_sources_and_unload_independently() -> Result {
    let (server, mut client) = loaded()?;
    let directory = server.path("a");
    let file = server.path("other.gguf");
    gguf(&file)?;
    let a = Cpu::read(&directory)?;
    let b = Cpu::read(&file)?;
    client.load("b", &file, "cpu")?;
    client.reject(LOAD, 0, &cpu_load("a", &file), "already_exists")?;
    fs::remove_dir_all(directory)?;
    fs::remove_file(file)?;
    let report = client.inspect()?;
    assert_eq!(report["models"].as_array().ok_or("models")?.len(), 2);
    for (id, reference) in [("a", &a), ("b", &b)] {
        assert!(reference.bytes() > 0);
        assert_eq!(
            model(&report, id)?,
            &json!({
                "model_id":id,"device":"cpu","inputs":["tokens","embeddings"],
                "outputs":["tokens","logits"],"resident_bytes":reference.bytes(),
                "active_sessions":0,"max_tokens":CONTEXT
            })
        );
    }
    let peak = number(&device(&report, "cpu")?["peak_bytes"])?;
    assert_eq!(weights(&report)?, a.bytes() + b.bytes());
    assert!(peak >= weights(&report)?);
    let first = client.start("a")?;
    let second = client.start("b")?;
    let left = client.scores(first, 2)?;
    same_rows(&left, &a.scores(InputChunk::Tokens(PROMPT.to_vec()), 2)?);
    client.close(first)?;
    client.unload("a")?;
    assert!(model(&client.inspect()?, "a").is_err());
    let right = client.scores(second, 2)?;
    same_rows(&right, &b.scores(InputChunk::Tokens(PROMPT.to_vec()), 2)?);
    assert_ne!(left, right);
    client.close(second)?;
    client.unload("b")?;
    let after = client.inspect()?;
    assert_eq!(after["models"], json!([]));
    assert_eq!(weights(&after)?, 0);
    assert!(number(&device(&after, "cpu")?["peak_bytes"])? >= peak);
    Ok(())
}

#[test]
fn packed_kv_sessions_restore_cancel_and_release_independently() -> Result {
    let (server, mut client) = cpu()?;
    let path = server.path("wide");
    Bundle::wide_attention().save(&path)?;
    let request = json!({"model_id":"packed","device":"cpu","path":path,"kv_precision":"int8_g64"});
    let narrow = server.path("narrow");
    Bundle::new(false, true).save(&narrow)?;
    let mut invalid = request.clone();
    invalid["path"] = json!(narrow);
    client.reject(LOAD, 0, &invalid, "unsupported")?;
    client.ack(LOAD, 0, &request)?;
    let idle = weights(&client.inspect()?)?;
    let live = client.open_with("packed", &json!({"max_tokens":68}))?;
    let mut other = server.connect()?;
    let peer = other.start("packed")?;
    let first = weights(&client.inspect()?)?;
    assert!(first > idle);
    let tokens: Vec<_> = PROMPT.into_iter().cycle().take(63).collect();
    client.prefill(live, &json!({"tokens":tokens}))?;
    let both = weights(&client.inspect()?)?;
    assert!(both > first);
    let snapshot = client.snapshot(live)?;
    let expected = client.scores(live, 4)?;
    assert!(weights(&client.inspect()?)? > both);
    client.restore(live, snapshot)?;
    let stream = client.park(live, 4, "Live")?;
    same_bits(&client.one_credit(stream)?, &expected[0]);
    client.cancel(stream)?;
    client.reject(PREFILL, live, &json!({"tokens":PROMPT}), "resource_limit")?;
    same_rows(&client.scores(live, 3)?, &expected[1..]);
    let independent = other.scores(peer, 2)?;
    assert_ne!(independent[0], expected[0]);
    drop(other);
    client.wait_active("packed", 1)?;
    client.close(live)?;
    assert_eq!(weights(&client.inspect()?)?, idle);
    let reopened = client.start("packed")?;
    same_rows(&client.scores(reopened, 2)?, &independent);
    client.close(reopened)?;
    client.unload("packed")
}

#[test]
fn packed_kv_and_weight_repacking_are_independent_for_single_and_split_gguf() -> Result {
    use minifield_executor_core::{KvOptions, KvPrecision};
    let (server, mut client) = cpu()?;
    let root = server.path("wide.gguf");
    let media = server.path("media.gguf");
    assets::kv_gguf(&root)?;
    companion(&media, true)?;
    for pair in [false, true] {
        for repack_int8 in [false, true] {
            let mut request = json!({"model_id":"kv","path":root,"device":"cpu",
                "kv_precision":"int8_g64","repack_int8":repack_int8});
            let bytes = fs::read(&root)?;
            let source = if pair {
                request["companion"] = json!(media);
                BundleSource::GgufPair {
                    bytes,
                    companion: fs::read(&media)?,
                    config: None,
                    repack_int8,
                }
            } else {
                BundleSource::Gguf { bytes, repack_int8 }
            };
            let reference = Cpu::with_kv(
                source,
                KvOptions {
                    precision: KvPrecision::Int8G64,
                    ..KvOptions::default()
                },
            )?;
            client.ack(LOAD, 0, &request)?;
            let session = client.start("kv")?;
            same_rows(
                &client.scores(session, 2)?,
                &reference.scores(InputChunk::Tokens(PROMPT.to_vec()), 2)?,
            );
            assert_eq!(
                number(&model(&client.inspect()?, "kv")?["resident_bytes"])?,
                reference.bytes()
            );
            client.close(session)?;
            client.unload("kv")?;
        }
    }
    Ok(())
}

#[test]
fn explicit_repacking_reduces_single_and_paired_residency_and_runs_both_assets() -> Result {
    let (server, mut client) = cpu()?;
    let root = server.path("root.gguf");
    let media = server.path("media.gguf");
    let config = server.path("media.json");
    quantized_gguf(&root)?;
    companion(&media, false)?;
    fs::write(&config, br#"{"codec":{"sample_rate":8000}}"#)?;
    let mut sizes = [0; 4];
    for (size, (id, pair, packed)) in sizes.iter_mut().zip([
        ("single", false, false),
        ("single-packed", false, true),
        ("pair", true, false),
        ("pair-packed", true, true),
    ]) {
        let mut load = serde_json::to_value(cpu_load(id, &root))?;
        let bytes = fs::read(&root)?;
        let source = if pair {
            load["companion"] = json!(media);
            load["companion_config"] = json!(config);
            BundleSource::GgufPair {
                bytes,
                companion: fs::read(&media)?,
                config: Some(fs::read(&config)?),
                repack_int8: packed,
            }
        } else {
            BundleSource::Gguf {
                bytes,
                repack_int8: packed,
            }
        };
        if pair || packed {
            load["repack_int8"] = json!(packed);
        }
        let reference = Cpu::load(source)?;
        client.ack(LOAD, 0, &load)?;
        let report = client.inspect()?;
        let entry = model(&report, id)?;
        let bytes = number(&entry["resident_bytes"])?;
        assert_eq!(bytes, reference.bytes());
        assert_eq!(weights(&report)?, bytes);
        *size = bytes;
        let session = client.start(id)?;
        same_rows(
            &client.scores(session, 2)?,
            &reference.scores(InputChunk::Tokens(PROMPT.to_vec()), 2)?,
        );
        client.close(session)?;
        if pair {
            assert_eq!(entry["sample_rate"], 8000);
            let codes: Vec<Vec<u32>> = (0..3)
                .map(|t| (0..64).map(|b| (b + t) % 4).collect())
                .collect();
            let session = client.open(id)?;
            client.prefill(session, &json!({"codes":codes}))?;
            let expected = reference_pcm(
                reference.run(
                    InputChunk::Codes(codes),
                    OutputKind::Pcm,
                    None,
                    Sampling::default(),
                )?,
                3,
                2,
            )?;
            let drain = json!({"output":"pcm","priority":"Live","credits":4,"finish":true});
            assert_eq!(pcm(&mut client, session, &drain)?, expected);
            client.close(session)?;
        } else {
            assert!(entry.get("sample_rate").is_none());
        }
        client.unload(id)?;
        assert_eq!(weights(&client.inspect()?)?, 0);
    }
    let [single, packed, pair, packed_pair] = sizes;
    assert!(packed < single && packed_pair < pair);
    // The companion has its own eligible projection, in addition to the root's.
    assert!(pair - packed_pair > single - packed);
    Ok(())
}

#[test]
fn rejected_pairs_and_directory_options_never_publish_or_interrupt_a_session() -> Result {
    let (server, mut client) = loaded()?;
    let session = client.start("a")?;
    let before = client.inspect()?;
    let directory = server.path("a");
    let root = server.path("root");
    let media = server.path("media");
    let config = server.path("config");
    let missing = server.path("absent");
    gguf(&root)?;
    companion(&media, false)?;
    fs::write(&config, br#"{"codec":{"sample_rate":8000}}"#)?;
    for (path, mut request) in [
        (&directory, json!({"repack_int8":false})),
        (&directory, json!({"repack_int8":true})),
        (&directory, json!({"companion":media})),
        (&root, json!({"companion_config":config})),
        (&root, json!({"companion":root})),
        (&root, json!({"companion":media})),
        (&root, json!({"companion":directory})),
        (
            &root,
            json!({"companion":media,"companion_config":directory}),
        ),
    ] {
        request["model_id"] = json!("pair");
        request["device"] = json!("cpu");
        request["path"] = json!(path);
        client.reject(LOAD, 0, &request, "invalid_request")?;
    }
    for (file, supplement) in [(&missing, &config), (&media, &missing)] {
        client.reject(
            LOAD,
            0,
            &json!({"model_id":"pair","device":"cpu","path":root,
                    "companion":file,"companion_config":supplement}),
            "not_found",
        )?;
    }
    let mut pair = json!({"model_id":"pair","device":"cpu","path":root,
                          "companion":media,"companion_config":config});
    fs::write(&config, b"{")?;
    client.reject(LOAD, 0, &pair, "invalid_request")?;
    fs::File::create(&config)?.set_len((1 << 20) + 1)?;
    client.reject(LOAD, 0, &pair, "resource_limit")?;
    fs::write(&config, br#"{"codec":{"sample_rate":8000}}"#)?;
    companion(&media, true)?;
    client.reject(LOAD, 0, &pair, "invalid_request")?;
    let after = client.inspect()?;
    assert_eq!(after["models"], before["models"]);
    assert_eq!(weights(&after)?, weights(&before)?);
    same_rows(
        &client.scores(session, 1)?,
        &Cpu::read(&directory)?.scores(InputChunk::Tokens(PROMPT.to_vec()), 1)?,
    );
    pair.as_object_mut()
        .ok_or("pair")?
        .remove("companion_config");
    client.ack(LOAD, 0, &pair)?;
    assert_eq!(model(&client.inspect()?, "pair")?["sample_rate"], 8000);
    client.close(session)
}

#[test]
fn nonfinite_embedding_rejects_load_and_releases_cpu_for_retry() -> Result {
    const TABLE: &str = "model.embed_tokens.weight";
    let (server, mut client) = cpu()?;
    let path = server.path("weights");
    let mut bundle = Bundle::new(false, true);
    bundle.save(&path)?;
    let expected = Cpu::read(&path)?.scores(InputChunk::Tokens(PROMPT.to_vec()), 2)?;

    let last = |bundle: &mut Bundle, value| -> Result {
        let (_, values) = bundle.tensors.get_mut(TABLE).ok_or("embedding")?;
        *values.last_mut().ok_or("empty embedding")? = value;
        bundle.save_weights(&path, Some(TABLE))
    };
    let original = *bundle.tensors[TABLE].1.last().ok_or("empty embedding")?;
    last(&mut bundle, f32::from_bits(0x7fc0_0000))?;
    let load = cpu_load("a", &path);
    let id = client.send(LOAD, 0, &load)?;
    let error = client.read()?;
    error.check(LOAD, id, 0, support::ERROR);
    assert_eq!(error.body, json!({"code":"invalid_request"}));
    let rejected = client.inspect()?;
    assert_eq!(rejected["models"], json!([]));
    assert_eq!(weights(&rejected)?, 0);

    last(&mut bundle, original)?;
    client.send_as(id, LOAD, 0, &load)?;
    client.read()?.ack(LOAD, id, 0);
    let session = client.start("a")?;
    same_rows(&client.scores(session, 2)?, &expected);
    client.close(session)?;
    client.unload("a")?;
    let unloaded = client.inspect()?;
    assert_eq!(unloaded["models"], json!([]));
    assert_eq!(weights(&unloaded)?, 0);
    Ok(())
}

#[test]
fn malformed_oversized_and_aggregate_load_failures_leave_capacity_reusable() -> Result {
    let dir = Directory::new()?;
    let path = dir.0.join("weights");
    Bundle::hybrid().save(&path)?;
    let single = {
        let (_server, mut client) = cpu()?;
        client.load("measure", &path, "cpu")?;
        weights(&client.inspect()?)?
    };
    assert!(single > 0);
    let too_small = Server::start(&[("cpu", single - 1)], 2, 2)?;
    let mut denied = too_small.connect()?;
    denied.reject(LOAD, 0, &cpu_load("too-large", &path), "resource_limit")?;
    assert_eq!(weights(&denied.inspect()?)?, 0);
    let server = Server::start(&[("cpu", single + 3 * single / 4)], 2, 2)?;
    let mut client = server.connect()?;
    client.load("one", &path, "cpu")?;
    let before = client.inspect()?;
    let malformed = server.path("malformed");
    Bundle::hybrid().save(&malformed)?;
    fs::write(malformed.join("config.json"), b"{")?;
    client.reject(LOAD, 0, &cpu_load("two", &malformed), "invalid_request")?;
    fs::File::create(malformed.join("config.json"))?.set_len(u64::from(LIMIT) + 1)?;
    client.reject(LOAD, 0, &cpu_load("two", &malformed), "resource_limit")?;
    client.reject(LOAD, 0, &cpu_load("two", &path), "resource_limit")?;
    let after = client.inspect()?;
    assert_eq!(after["models"], before["models"]);
    assert_eq!(weights(&after)?, single);
    let session = client.open("one")?;
    client.prefill(session, &json!({"tokens":[4]}))?;
    same_rows(
        &client.scores(session, 1)?,
        &Cpu::read(&path)?.scores(InputChunk::Tokens(vec![4]), 1)?,
    );
    client.close(session)?;
    client.unload("one")?;
    client.load("two", &path, "cpu")?;
    assert_eq!(weights(&client.inspect()?)?, single);
    Ok(())
}

#[test]
fn single_frame_inspect_reserves_aggregate_space_and_rolls_back_rejected_load() -> Result {
    let (server, mut client) = cpu()?;
    let path = server.path("bundle");
    Bundle::hybrid().save(&path)?;
    let reference = Cpu::read(&path)?;
    assert!(reference.bytes() * 2 < CPU_BYTES);
    let first = "x".repeat(9 << 20);
    let second = "y".repeat(9 << 20);
    client.load(&first, &path, "cpu")?;
    let original = weights(&client.inspect()?)?;
    assert_eq!(original, reference.bytes());
    client.reject(LOAD, 0, &cpu_load(&second, &path), "resource_limit")?;
    {
        let report = client.inspect()?;
        assert_eq!(report["models"].as_array().ok_or("models")?.len(), 1);
        let only = model(&report, &first)?; // Exact, untruncated ID.
        assert_eq!(number(&only["resident_bytes"])?, original);
        assert_eq!(weights(&report)?, original);
    }
    let session = client.start(&first)?;
    same_rows(
        &client.scores(session, 1)?,
        &reference.scores(InputChunk::Tokens(PROMPT.to_vec()), 1)?,
    );
    client.close(session)?;
    client.unload(&first)?;
    client.load(&second, &path, "cpu")?;
    let recovered = client.inspect()?;
    assert_eq!(recovered["models"].as_array().ok_or("models")?.len(), 1);
    assert_eq!(
        number(&model(&recovered, &second)?["resident_bytes"])?,
        original
    );
    let mut v2 = server.connect()?;
    v2.version = 2;
    let report = v2.inspect()?;
    assert_eq!(report["models"], recovered["models"]);
    assert_eq!(device(&report, "cpu")?["resident_weight_bytes"], original);
    Ok(())
}

#[test]
fn session_admission_ownership_context_and_disconnect_cleanup_are_transactional() -> Result {
    let server = Server::start(&[("cpu", CPU_BYTES)], 3, 2)?;
    let path = server.path("bundle");
    Bundle::hybrid().save(&path)?;
    let mut owner = server.connect()?;
    let mut peer = server.connect()?;
    for name in ["a", "b"] {
        owner.load(name, &path, "cpu")?;
    }
    let initial = weights(&owner.inspect()?)?;
    owner.reject(
        OPEN,
        0,
        &json!({"model_id":"a","limits":{"max_tokens":CONTEXT+1}}),
        "resource_limit",
    )?;
    let a = owner.open_with("a", &json!({"max_tokens":4}))?;
    let b = peer.open("a")?;
    assert_ne!(a, b);
    owner.reject(
        OPEN,
        0,
        &json!({"model_id":"a","limits":{}}),
        "resource_limit",
    )?;
    let c = peer.open("b")?;
    owner.reject(
        OPEN,
        0,
        &json!({"model_id":"b","limits":{}}),
        "resource_limit",
    )?;
    owner.reject(UNLOAD, 0, &json!({"model_id":"b"}), "busy")?;
    let report = owner.inspect()?;
    assert_eq!(model(&report, "a")?["active_sessions"], 2);
    assert_eq!(model(&report, "b")?["active_sessions"], 1);
    assert_eq!(weights(&report)?, initial);
    owner.prefill(a, &json!({"tokens":[1,2]}))?;
    let snap = owner.snapshot(a)?;
    peer.reject(CLOSE, a, &json!({}), "not_found")?;
    peer.reject(RESTORE, b, &json!({"snapshot_id":snap}), "not_found")?;
    owner.reject(PREFILL, a, &json!({"tokens":[3,4,5]}), "resource_limit")?;
    owner.reject(GENERATE, a, &advance("tokens", 3), "resource_limit")?;
    same_rows(
        &owner.scores(a, 2)?,
        &Cpu::read(&path)?.scores(InputChunk::Tokens(vec![1, 2]), 2)?,
    );
    owner.reject(PREFILL, a, &json!({"tokens":[3]}), "resource_limit")?;
    owner.reject(GENERATE, a, &advance("tokens", 1), "resource_limit")?;
    owner.close(a)?;
    owner.reject(SNAPSHOT, a, &json!({}), "not_found")?;
    let fresh = owner.open("a")?;
    assert_ne!(fresh, a);
    owner.reject(RESTORE, fresh, &json!({"snapshot_id":snap}), "not_found")?;
    peer.prefill(c, &json!({"tokens":[1]}))?;
    let lost = peer.snapshot(c)?;
    peer.park(c, 3, "Live")?;
    peer.inspect()?;
    drop(peer);
    owner.wait_active("b", 0)?;
    owner.wait_active("a", 1)?;
    let reopened = owner.open("b")?;
    owner.reject(RESTORE, reopened, &json!({"snapshot_id":lost}), "not_found")?;
    owner.reject(CLOSE, c, &json!({}), "not_found")?;
    owner.close(reopened)?;
    owner.close(fresh)?;
    owner.unload("b")?;
    owner.unload("a")
}

#[test]
fn coalescing_nonreading_writer_cannot_stall_other_clients_or_eof_cleanup() -> Result {
    let (server, mut observer) = loaded()?;
    let path = server.path("a");
    observer.load(&"q".repeat(2 << 20), &path, "cpu")?;
    let mut blocked = server.connect()?;
    let slow = blocked.start("a")?;
    // Leave both a large reply and a credited stream unread. The trailing Open
    // witnesses receipt of both requests, regardless of socket buffer size.
    blocked.send(INSPECT, 0, &json!({}))?;
    blocked.send(GENERATE, slow, &advance("logits", 32))?;
    blocked.send(OPEN, 0, &json!({"model_id":"a","limits":{}}))?;
    observer.wait_active("a", 2)?;
    let session = observer.start("a")?;
    same_rows(
        &observer.scores(session, 3)?,
        &Cpu::read(&path)?.scores(InputChunk::Tokens(PROMPT.to_vec()), 3)?,
    );
    drop(blocked);
    observer.wait_active("a", 1)?;
    observer.close(session)?;
    observer.unload("a")
}

#[test]
fn controls_with_matching_request_numbers_never_cross_connections() -> Result {
    let (server, _owner) = loaded()?;
    let mut first = server.connect()?;
    let mut second = server.connect()?;
    let x = first.start("a")?;
    let y = second.start("a")?;
    let left = first.park(x, 3, "Live")?;
    let right = second.park(y, 3, "Warmup")?;
    assert_eq!(left.id, right.id);
    first.inspect()?;
    second.inspect()?;
    let row = second.one_credit(right)?;
    first.cancel(left)?;
    first.reject(CANCEL, 0, &json!({"request_id":right.id}), "not_found")?;
    second.cancel(right)?;
    same_bits(&first.scores(x, 1)?[0], &row);
    same_rows(&first.scores(x, 2)?, &second.scores(y, 2)?);
    Ok(())
}

#[test]
fn permits_cancel_and_rejected_batches_commit_only_visible_steps() -> Result {
    let (server, mut client) = loaded()?;
    let expected = Cpu::read(&server.path("a"))?.scores(InputChunk::Tokens(PROMPT.to_vec()), 4)?;
    let session = client.start("a")?;
    let parked = client.park(session, 3, "Speculative")?;
    client.inspect()?;
    client.reject(SNAPSHOT, session, &json!({}), "busy")?;
    client.cancel(parked)?;
    let active = client.park(session, 4, "Live")?;
    client.inspect()?;
    client.reject(
        CREDIT,
        0,
        &json!({"grants":[
            {"request_id":active.id,"credits":u32::MAX}, {"request_id":parked.id,"credits":1}
        ]}),
        "not_found",
    )?;
    client.inspect()?;
    same_bits(&client.one_credit(active)?, &expected[0]);
    client.cancel(active)?;
    same_rows(&client.scores(session, 3)?, &expected[1..]);
    client.reject(
        CREDIT,
        0,
        &json!({"grants":[{"request_id":active.id,"credits":1}]}),
        "not_found",
    )?;
    client.close(session)
}

fn assert_rounds(chunks: &[(u64, Vec<f32>)], streams: &[Stream], expected: &[Vec<f32>]) {
    let width = streams.len();
    assert_eq!(chunks.len(), width * expected.len());
    // One atomic grant makes the entire tier ready in grant order.
    for (round, row) in chunks.chunks_exact(width).zip(expected) {
        for ((id, actual), stream) in round.iter().zip(streams) {
            assert_eq!(*id, stream.id, "not a per-stream rotation");
            same_bits(actual, row);
        }
    }
}

#[test]
fn continuously_ready_results_use_priority_then_fifo_across_models() -> Result {
    let (server, mut client) = cpu()?;
    let path = server.path("classifier");
    Bundle::classifier(false).save(&path)?;
    for name in ["a", "b"] {
        client.load(name, &path, "cpu")?;
    }
    // Classes complete in one poll. All four requests become ready in the
    // same grant, in reverse priority order.
    let mut streams = Vec::new();
    for (name, tier) in [
        ("b", "Warmup"),
        ("a", "Speculative"),
        ("a", "Live"),
        ("b", "Live"),
    ] {
        let session = client.start(name)?;
        let id = client.send(
            GENERATE,
            session,
            &json!({"output":"classes","priority":tier,"credits":0}),
        )?;
        streams.push(Stream {
            id,
            session,
            steps: 1,
        });
    }
    let chunks = client.release_with(&streams, |mut body| {
        Ok(serde_json::from_value::<Vec<f32>>(body["classes"].take())?)
    })?;
    let order: Vec<_> = chunks.iter().map(|(id, _)| *id).collect();
    assert_eq!(order, [2, 3, 1, 0].map(|i| streams[i].id));
    Ok(())
}

#[test]
fn equal_priority_rotates_every_stream_once_per_round_across_two_models() -> Result {
    let (server, mut client) = loaded()?;
    client.load("b", &server.path("a"), "cpu")?;
    let expected = Cpu::read(&server.path("a"))?.scores(InputChunk::Tokens(PROMPT.to_vec()), 3)?;
    let sessions = [client.start("a")?, client.start("a")?, client.start("b")?];
    let mut streams = Vec::new();
    for session in sessions {
        streams.push(client.park(session, 3, "Live")?);
    }
    client.inspect()?;
    let chunks = client.release(&streams)?;
    // CPU token steps yield cooperatively but remain ready until publication.
    assert_rounds(&chunks, &streams, &expected);
    Ok(())
}

#[test]
fn coalescing_compatible_lower_tiers_progress_in_each_live_cpu_round() -> Result {
    let (server, mut client) = loaded()?;
    client.load("b", &server.path("a"), "cpu")?;
    let expected = Cpu::read(&server.path("a"))?.scores(InputChunk::Tokens(PROMPT.to_vec()), 3)?;
    let mut streams = Vec::new();
    for (name, tier) in [
        ("a", "Warmup"),
        ("b", "Speculative"),
        ("a", "Live"),
        ("b", "Live"),
    ] {
        let session = client.start(name)?;
        streams.push(client.park(session, 3, tier)?);
    }
    client.inspect()?;
    let chunks = client.release(&streams)?;
    // Each Live primary publishes first, followed by its same-resident peer.
    // The next primary is still the other Live stream, not another turn for a.
    assert_rounds(
        &chunks,
        &[streams[2], streams[0], streams[3], streams[1]],
        &expected,
    );
    Ok(())
}

#[test]
fn higher_tiers_preempt_at_a_yield_then_resume_the_lower_stream() -> Result {
    let (server, mut client) = loaded()?;
    // Exercise strict primary selection without same-resident piggybacks.
    for model in ["b", "c", "d"] {
        client.load(model, &server.path("a"), "cpu")?;
    }
    let expected = Cpu::read(&server.path("a"))?.scores(InputChunk::Tokens(PROMPT.to_vec()), 3)?;
    let low = client.start("a")?;
    let mut warmup = client.park(low, 3, "Warmup")?;
    client.inspect()?;
    same_bits(&client.one_credit(warmup)?, &expected[0]);
    warmup.steps -= 1;
    let s = client.start("b")?;
    let speculative = client.park(s, 2, "Speculative")?;
    let x = client.start("c")?;
    let y = client.start("d")?;
    let live = [client.park(x, 2, "Live")?, client.park(y, 2, "Live")?];
    client.inspect()?;
    let chunks = client.release(&[warmup, speculative, live[0], live[1]])?;
    assert_rounds(&chunks[..4], &live, &expected[..2]);
    assert_rounds(&chunks[4..6], &[speculative], &expected[..2]);
    assert_rounds(&chunks[6..], &[warmup], &expected[1..]);
    Ok(())
}

fn features(count: i16, width: i16) -> Vec<Vec<f32>> {
    (0..count)
        .map(|t| {
            (0..width)
                .map(|i| f32::from((t * 7 + i * 11) % 29 - 14) / 8.0)
                .collect()
        })
        .collect()
}

fn assert_greedy(client: &mut Client, session: u64, expected: &[Vec<f32>]) -> Result {
    same_rows(&client.scores(session, 3)?, &expected[..3]);
    assert_eq!(
        client.tokens(session, 2)?,
        [argmax(&expected[3])?, argmax(&expected[4])?]
    );
    // The last token in the previous request must have been fed back, too.
    same_rows(&client.scores(session, 1)?, &expected[5..]);
    client.close(session)
}

#[test]
fn incremental_tokens_and_embeddings_match_one_shot_through_the_final_append() -> Result {
    let (server, mut client) = loaded()?;
    let reference = Cpu::read(&server.path("a"))?;
    let tokens = reference.scores(InputChunk::Tokens(PROMPT.to_vec()), 6)?;
    assert!(tokens.windows(2).any(|rows| rows[0] != rows[1]));
    let mut changed = PROMPT;
    changed[5] = 11;
    // The same last token with different retained context cannot serve as a replay oracle.
    assert_ne!(
        tokens[0],
        reference.scores(InputChunk::Tokens(changed.to_vec()), 1)?[0]
    );
    let embeddings = features(9, i16::try_from(WIDTH)?);
    let continuous = reference.scores(InputChunk::Embeddings(embeddings.clone()), 6)?;
    assert_ne!(tokens[0], continuous[0]);
    for size in [16, 2] {
        let text = client.open("a")?;
        let rows = client.open("a")?;
        for chunk in PROMPT.chunks(size) {
            client.prefill(text, &json!({"tokens":chunk}))?;
        }
        for chunk in embeddings.chunks(size) {
            client.prefill(rows, &json!({"embeddings":chunk}))?;
        }
        for invalid in [
            json!({"tokens":[VOCAB]}),
            json!({"embeddings":[[1.0,2.0]]}),
            json!({"mel":[[1.0]]}),
            json!({"codes":[[0,1]]}),
        ] {
            client.reject(PREFILL, text, &invalid, "invalid_request")?;
        }
        client.reject(GENERATE, rows, &single("classes"), "invalid_request")?;
        assert_greedy(&mut client, text, &tokens)?;
        assert_greedy(&mut client, rows, &continuous)?;
    }
    Ok(())
}

#[test]
fn speculative_branches_restore_raw_scores_and_tokens_across_repeated_window_compaction() -> Result
{
    let (_server, mut client) = loaded()?;
    let live = client.start("a")?;
    let unbranched = client.start("a")?;
    for token in [11, 12, 13] {
        let snapshot = client.snapshot(live)?;
        client.prefill(live, &json!({"tokens":[0,2,4,6,token]}))?;
        let speculative = client.scores(live, 2)?;
        client.tokens(live, 3)?;
        let expected = client.scores(unbranched, 2)?;
        assert_ne!(speculative[0], expected[0]);
        for _ in 0..2 {
            client.restore(live, snapshot)?;
            same_rows(&client.scores(live, 2)?, &expected);
        }
        assert_eq!(client.tokens(live, 3)?, client.tokens(unbranched, 3)?);
        same_rows(&client.scores(live, 1)?, &client.scores(unbranched, 1)?);
    }
    Ok(())
}

fn classification(
    client: &mut Client,
    session: u64,
    reference: &Cpu,
    input: InputChunk,
) -> Result<Vec<f32>> {
    let mut expected = reference.run(input, OutputKind::Classes, None, Sampling::default())?;
    assert_eq!(expected.len(), 1);
    let Some(OutputChunk::Classes(scores)) = expected.pop() else {
        return Err("CPU classes".into());
    };
    assert_eq!(scores.len(), 3);
    assert!(scores.iter().any(|s| (s - scores[0]).abs() > 1e-6));
    client.reject(GENERATE, session, &advance("tokens", 1), "invalid_request")?;
    for _ in 0..2 {
        let actual: Vec<f32> =
            serde_json::from_value(client.one(session, "classes")?["classes"].take())?;
        same_bits(&actual, &scores);
    }
    client.close(session)?;
    Ok(scores)
}

#[test]
fn token_classifier_and_direct_and_learned_mel_return_real_nonadvancing_scores() -> Result {
    let (server, mut client) = cpu()?;
    for (name, learned, bins) in [
        ("direct", false, i16::try_from(WIDTH)?),
        ("learned", true, 3),
    ] {
        let path = server.path(name);
        Bundle::classifier(learned).save(&path)?;
        client.load(name, &path, "cpu")?;
        let report = client.inspect()?;
        assert_eq!(
            model(&report, name)?["inputs"],
            json!(["tokens", "embeddings", "mel"])
        );
        assert_eq!(model(&report, name)?["outputs"], json!(["classes"]));
        let reference = Cpu::read(&path)?;
        let tokens = client.start(name)?;
        let classes = classification(
            &mut client,
            tokens,
            &reference,
            InputChunk::Tokens(PROMPT.to_vec()),
        )?;
        let rows = features(19, bins);
        let session = client.open(name)?;
        client.prefill(session, &json!({"mel":&rows[..9]}))?;
        client.reject(PREFILL, session, &json!({"mel":[[1.0]]}), "invalid_request")?;
        client.prefill(session, &json!({"mel":&rows[9..]}))?;
        let audio = classification(&mut client, session, &reference, InputChunk::Mel(rows))?;
        assert_ne!(classes, audio);
    }
    Ok(())
}

fn near(number: &Value, expected: f64) -> Result {
    let value = number
        .as_f64()
        .ok_or("expected floating point pointer result")?;
    assert!((value - expected).abs() <= 1e-12, "{value} vs {expected}");
    Ok(())
}

fn answer(actual: &Value, expected: &PointerAnswer) -> Result {
    let probabilities = match expected {
        PointerAnswer::Choice {
            index,
            probabilities,
        } => {
            assert_eq!(actual["type"], "choice");
            assert_eq!(actual["index"], *index);
            probabilities
        }
        PointerAnswer::Ordinal {
            value,
            probabilities,
        } => {
            assert_eq!(actual["type"], "ordinal");
            near(&actual["value"], *value)?;
            probabilities
        }
        PointerAnswer::Binary {
            probability,
            probabilities,
        } => {
            assert_eq!(actual["type"], "binary");
            near(&actual["probability"], *probability)?;
            probabilities
        }
        PointerAnswer::Span { span, presence } => {
            assert_eq!(actual["type"], "extract");
            assert_eq!(actual.get("span"), Some(&json!(span)));
            return near(&actual["presence"], *presence);
        }
    };
    let values = actual["probabilities"]
        .as_array()
        .ok_or("missing probabilities")?;
    assert_eq!(values.len(), probabilities.len());
    for (value, probability) in values.iter().zip(probabilities) {
        near(value, *probability)?;
    }
    Ok(())
}

fn pointer_input() -> Result<(Value, InputChunk)> {
    let ids = vec![2, 1, 4, 7, 5, 9, 3, 2, 8, 0];
    let segments = vec![1, 1, 1, 1, 2, 2, 2, 2, 2, 0];
    let request = json!({"pointers":{"token_ids":ids,"segments":segments,"questions":[
        {"query_index":0,"option_indices":[1,2,3],"kind":{"type":"choice"}},
        {"query_index":1,"option_indices":[0,3,2],"kind":{"type":"ordinal"}},
        {"query_index":4,"option_indices":[5,6],"kind":{"type":"binary","positive_option":1}},
        {"query_index":8,"option_indices":[],"kind":{"type":"extract","absent_index":4,
            "source_start":5,"selectable":[true,false,true],"presence_threshold":0.0}}
    ]}});
    let questions = vec![
        PointerQuestion {
            query_index: 0,
            option_indices: vec![1, 2, 3],
            kind: PointerQuestionKind::Choice,
        },
        PointerQuestion {
            query_index: 1,
            option_indices: vec![0, 3, 2],
            kind: PointerQuestionKind::Ordinal,
        },
        PointerQuestion {
            query_index: 4,
            option_indices: vec![5, 6],
            kind: PointerQuestionKind::Binary { positive_option: 1 },
        },
        PointerQuestion {
            query_index: 8,
            option_indices: vec![],
            kind: PointerQuestionKind::Extract {
                absent_index: 4,
                source_start: 5,
                selectable: vec![true, false, true],
                presence_threshold: 0.0,
            },
        },
    ];
    let input = InputChunk::Pointer(EncoderInput {
        token_ids: ids,
        segments: EncoderSegments::new(segments)?,
        questions,
    });
    Ok((request, input))
}

#[test]
fn segmented_pointer_scores_and_typed_answers_match_independent_cpu_execution() -> Result {
    let (server, mut client) = cpu()?;
    let path = server.path("pointer");
    Bundle::pointer().save(&path)?;
    let (mut request, input) = pointer_input()?;
    let expected = Cpu::read(&path)?.run(input, OutputKind::Pointers, None, Sampling::default())?;
    let [OutputChunk::Pointers(output)] = expected.as_slice() else {
        return Err("CPU pointers".into());
    };
    assert!(output.start.iter().any(|v| v.abs() > 1e-6));
    assert_ne!(output.start, output.end);
    client.load("p", &path, "cpu")?;
    let session = client.open("p")?;
    client.prefill(session, &request)?;
    request["pointers"]["questions"][0]["option_indices"][0] = json!(4);
    client.reject(PREFILL, session, &request, "invalid_request")?;
    client.reject(
        PREFILL,
        session,
        &json!({"tokens":[2,1]}),
        "invalid_request",
    )?;
    let mut chunk = client.one(session, "pointers")?;
    let result = &mut chunk["pointers"];
    for (field, scores) in [("start", &output.start), ("end", &output.end)] {
        let values: Vec<f32> = serde_json::from_value(result[field].take())?;
        same_bits(&values, scores);
    }
    let answers = result["answers"]
        .as_array()
        .ok_or("missing pointer answers")?;
    assert_eq!(answers.len(), output.answers.len());
    for (got, expected) in answers.iter().zip(&output.answers) {
        answer(got, expected)?;
    }
    Ok(())
}

fn reference_pcm(chunks: Vec<OutputChunk>, frames: usize, frame_stack: usize) -> Result<Vec<i16>> {
    let mut samples = Vec::new();
    for chunk in chunks {
        let OutputChunk::Pcm {
            pcm,
            sample_rate: 8000,
        } = chunk
        else {
            return Err("CPU waveform".into());
        };
        samples.extend(pcm);
    }
    assert_eq!(samples.len(), frames * frame_stack * 2);
    assert!(samples.iter().any(|&v| v != 0));
    Ok(samples)
}

#[test]
fn default_pcm_drain_accepts_more_codes_and_replays_the_same_continuation() -> Result {
    let (server, mut client) = cpu()?;
    let path = server.path("single-book");
    let actual = support::replay_pcm(&mut client, &path, "cpu")?;
    let rows: Vec<_> = (0..32_u32).map(|i| vec![i % 4]).collect();
    let expected = reference_pcm(
        Cpu::read(&path)?.run(
            InputChunk::Codes(rows),
            OutputKind::Pcm,
            None,
            Sampling::default(),
        )?,
        32,
        1,
    )?;
    assert_eq!(actual, expected);
    Ok(())
}

#[test]
fn standalone_fsq_restores_queued_rows_and_overlap_then_drains_the_tail_just_once() -> Result {
    let (server, mut client) = cpu()?;
    let path = server.path("decoder");
    Bundle::decoder(false).save(&path)?;
    client.load("d", &path, "cpu")?;
    let report = client.inspect()?;
    assert_eq!(model(&report, "d")?["sample_rate"], 8000);
    assert_eq!(model(&report, "d")?["outputs"], json!(["pcm"]));
    let rows = vec![vec![0, 1], vec![1, 2], vec![3, 0], vec![2, 1], vec![1, 3]];
    let expected = reference_pcm(
        Cpu::read(&path)?.run(
            InputChunk::Codes(rows.clone()),
            OutputKind::Pcm,
            None,
            Sampling::default(),
        )?,
        rows.len(),
        3,
    )?;
    let drain = json!({"output":"pcm","priority":"Live","credits":8,"finish":true});
    let partial = json!({"output":"pcm","priority":"Live","credits":8,"finish":false});
    let full = client.open("d")?;
    client.prefill(full, &json!({"codes":rows}))?;
    assert_eq!(pcm(&mut client, full, &drain)?, expected);
    let split = client.open("d")?;
    client.prefill(split, &json!({"codes":&rows[..2]}))?;
    let queued = client.snapshot(split)?;
    client.prefill(split, &json!({"codes":[[3,2]]}))?;
    client.restore(split, queued)?;
    for bad in [
        json!({"codes":[[1]]}),
        json!({"codes":[[0,1],[4,2]]}),
        json!({"tokens":[1]}),
    ] {
        client.reject(PREFILL, split, &bad, "invalid_request")?;
    }
    let mut actual = pcm(&mut client, split, &partial)?;
    assert!(actual.len() < 12, "no retained overlap");
    assert_eq!(actual, expected[..actual.len()]);
    let overlap = client.snapshot(split)?;
    client.prefill(split, &json!({"codes":[[1,1],[0,3],[2,0]]}))?;
    let divergent = pcm(&mut client, split, &drain)?;
    assert_ne!(divergent, expected[actual.len()..]);
    client.restore(split, overlap)?;
    client.prefill(split, &json!({"codes":&rows[2..]}))?;
    actual.extend(pcm(&mut client, split, &partial)?);
    let tail = pcm(&mut client, split, &drain)?;
    assert!(!tail.is_empty());
    actual.extend(tail);
    assert_eq!(actual, expected);
    client.reject(GENERATE, split, &drain, "invalid_request")?;
    client.reject(PREFILL, split, &json!({"codes":[[0,0]]}), "invalid_request")
}

const SEEDED: Sampling = Sampling {
    temperature: 1.25,
    top_k: 2,
    rep_penalty: 1.5,
    rep_window: 3,
    seed: Some(123_456),
};

fn sampled(output: &str, steps: u64, seed: Option<u64>) -> Value {
    let mut request = advance(output, steps);
    request["sampling"] = json!({
        "temperature":SEEDED.temperature,"top_k":SEEDED.top_k,
        "rep_penalty":SEEDED.rep_penalty,"rep_window":SEEDED.rep_window
    });
    if let Some(seed) = seed {
        request["sampling"]["seed"] = json!(seed);
    }
    request
}

fn park_request(
    client: &mut Client,
    session: u64,
    mut request: Value,
    tier: &str,
) -> Result<Stream> {
    let steps = usize::try_from(number(&request["max_steps"])?)?;
    request["credits"] = json!(0);
    request["priority"] = json!(tier);
    let id = client.send(GENERATE, session, &request)?;
    Ok(Stream { id, session, steps })
}

fn continuation(client: &mut Client, session: u64, output: &str) -> Result<Vec<Value>> {
    let mut chunks = client.generate(session, &sampled(output, 1, None))?;
    if output == "pcm" {
        let mut finish = single("pcm");
        finish["finish"] = json!(true);
        chunks.extend(client.generate(session, &finish)?);
    }
    chunks.extend(client.generate(session, &sampled("logits", 2, None))?);
    chunks.extend(client.generate(session, &sampled("tokens", 2, None))?);
    Ok(chunks)
}

#[test]
fn coalescing_divergent_forks_match_seeded_serial_steps_and_continuations() -> Result {
    let (server, mut client) = cpu()?;
    let path = server.path("composed");
    Bundle::decoder(true).save(&path)?;
    client.load("c", &path, "cpu")?;
    for output in ["logits", "codes", "pcm"] {
        let left = client.start("c")?;
        let right = client.fork(left, None)?;
        let mut streams = Vec::new();
        let mut references = Vec::new();
        for (session, suffix, kind, tier, seed) in [
            (left, &[5][..], output, "Live", SEEDED.seed),
            (right, &[8, 6, 14][..], "tokens", "Speculative", Some(991)),
        ] {
            let serial = client.start("c")?;
            let input = json!({"tokens":suffix});
            client.prefill(serial, &input)?;
            client.prefill(session, &input)?;
            let request = sampled(kind, 3, seed);
            let expected = client.generate(serial, &request)?;
            assert_eq!(expected.len(), 3);
            references.push((kind, expected, continuation(&mut client, serial, kind)?));
            client.close(serial)?;
            streams.push(park_request(&mut client, session, request, tier)?);
        }
        client.inspect()?;
        let chunks = client.release_with(&streams, Ok)?;
        for (stream, (kind, expected, next)) in streams.into_iter().zip(references) {
            let actual = chunks
                .iter()
                .filter(|(id, _)| *id == stream.id)
                .map(|(_, body)| body);
            assert!(
                actual.eq(&expected),
                "{kind} diverged from serial generation"
            );
            assert_eq!(continuation(&mut client, stream.session, kind)?, next);
            client.close(stream.session)?;
        }
    }
    Ok(())
}

#[test]
fn coalescing_one_credit_isolates_context_rejection_pause_and_cancel() -> Result {
    let (_server, mut client) = loaded()?;
    let reference = client.start("a")?;
    let expected = client.scores(reference, 4)?;
    let short = client.open_with("a", &json!({"max_tokens":PROMPT.len()+1}))?;
    client.prefill(short, &json!({"tokens":PROMPT}))?;
    let parent = client.start("a")?;
    let child = client.fork(parent, None)?;
    let rejected = client.park(short, 2, "Live")?;
    let live = client.park(parent, 3, "Live")?;
    let sibling = client.park(child, 3, "Speculative")?;
    client.inspect()?;
    let grants = [rejected, live, sibling].map(|s| json!({"request_id":s.id,"credits":1}));
    let credit = client.send(CREDIT, 0, &json!({"grants":grants}))?;
    let mut remaining = vec![credit, rejected.id, live.id, sibling.id];
    while !remaining.is_empty() {
        let frame = client.read()?;
        let i = remaining
            .iter()
            .position(|id| *id == frame.id)
            .ok_or("unexpected reply")?;
        remaining.swap_remove(i);
        if frame.id == credit {
            frame.ack(CREDIT, credit, 0);
        } else if frame.id == rejected.id {
            frame.error(GENERATE, rejected.id, short, "resource_limit");
        } else {
            let stream = if frame.id == live.id { live } else { sibling };
            frame.check(GENERATE, stream.id, stream.session, CHUNK);
            same_bits(&logits(frame.body)?, &expected[0]);
        }
    }
    client.inspect()?;
    client.cancel(live)?;
    same_rows(&client.scores(short, 1)?, &expected[..1]);
    same_rows(&client.scores(parent, 3)?, &expected[1..]);
    let rest = Stream {
        steps: 2,
        ..sibling
    };
    assert_rounds(&client.release(&[rest])?, &[rest], &expected[1..3]);
    same_rows(&client.scores(child, 1)?, &expected[3..]);
    Ok(())
}

#[test]
fn coalescing_eos_commits_only_the_stopping_streams_last_token() -> Result {
    let (server, mut client) = loaded()?;
    let reference = Cpu::read(&server.path("a"))?;
    let prompt = 0;
    let eos = argmax(&reference.scores(InputChunk::Tokens(vec![prompt]), 1)?[0])?;
    let mut sibling = None;
    for token in 1..u32::try_from(VOCAB)? {
        let scores = reference.scores(InputChunk::Tokens(vec![token]), 2)?;
        let first = argmax(&scores[0])?;
        if first != eos {
            sibling = Some((token, first, argmax(&scores[1])?));
            break;
        }
    }
    let (other, first, second) = sibling.ok_or("no distinct sibling winner")?;
    let mut bundle = Bundle::hybrid();
    bundle.config["eos_token_id"] = json!(eos);
    let path = server.path("stop");
    bundle.save(&path)?;
    client.load("stop", &path, "cpu")?;
    let parent = client.open("stop")?;
    let child = client.fork(parent, None)?;
    client.prefill(parent, &json!({"tokens":[prompt]}))?;
    client.prefill(child, &json!({"tokens":[other]}))?;
    let mut stop = park_request(&mut client, parent, advance("tokens", 2), "Live")?;
    stop.steps = 1;
    let peer = park_request(&mut client, child, advance("tokens", 2), "Live")?;
    client.inspect()?;
    let chunks = client.release_with(&[stop, peer], |body| number(&body["token"]))?;
    for (stream, expected) in [(stop, &[eos][..]), (peer, &[first, second][..])] {
        let ids = chunks
            .iter()
            .filter(|(id, _)| *id == stream.id)
            .map(|(_, token)| *token);
        assert!(ids.eq(expected.iter().copied().map(u64::from)));
    }
    assert!(client.generate(parent, &advance("tokens", 1))?.is_empty());
    Ok(())
}

fn codes(
    client: &mut Client,
    session: u64,
    steps: u64,
    seed: Option<u64>,
) -> Result<Vec<Vec<u32>>> {
    let chunks = client.generate(session, &sampled("codes", steps, seed))?;
    assert_eq!(chunks.len(), usize::try_from(steps)?);
    chunks
        .into_iter()
        .map(|mut chunk| {
            let row: Vec<u32> = serde_json::from_value(chunk["codes"].take())?;
            assert_eq!(row.len(), 2);
            assert!(row.iter().all(|&code| code < 4));
            Ok(row)
        })
        .collect()
}

#[test]
fn predictor_restores_feedback_repetition_and_rng_before_continuation() -> Result {
    let (server, mut client) = cpu()?;
    let path = server.path("composed");
    Bundle::decoder(true).save(&path)?;
    client.load("c", &path, "cpu")?;
    let reference = Cpu::read(&path)?;
    let frames = reference.run(
        InputChunk::Tokens(PROMPT.to_vec()),
        OutputKind::Codes,
        Some(8),
        SEEDED,
    )?;
    let mut expected = Vec::new();
    for frame in frames {
        let OutputChunk::Codes(row) = frame else {
            return Err("CPU prediction".into());
        };
        expected.push(row);
    }
    assert!(expected.windows(2).any(|pair| pair[0] != pair[1]));
    let control = client.start("c")?;
    assert_eq!(codes(&mut client, control, 8, SEEDED.seed)?, expected);
    let feedback = client.scores(control, 2)?;
    assert_ne!(
        feedback,
        reference.scores(InputChunk::Tokens(PROMPT.to_vec()), 2)?
    );
    let session = client.start("c")?;
    assert_eq!(codes(&mut client, session, 2, SEEDED.seed)?, expected[..2]);
    let snapshot = client.snapshot(session)?;
    client.prefill(session, &json!({"tokens":[12,13,14]}))?;
    codes(&mut client, session, 3, Some(991))?;
    assert_ne!(client.scores(session, 2)?, feedback);
    client.restore(session, snapshot)?;
    assert_eq!(codes(&mut client, session, 6, None)?, expected[2..]);
    same_rows(&client.scores(session, 2)?, &feedback);
    Ok(())
}

#[test]
fn predictor_pcm_matches_one_shot_and_requires_a_drain_before_codes() -> Result {
    let (server, mut client) = cpu()?;
    let path = server.path("composed");
    Bundle::decoder(true).save(&path)?;
    client.load("c", &path, "cpu")?;
    let reference = Cpu::read(&path)?;
    let expected = reference_pcm(
        reference.run(
            InputChunk::Tokens(PROMPT.to_vec()),
            OutputKind::Pcm,
            Some(6),
            SEEDED,
        )?,
        6,
        3,
    )?;
    let control = client.start("c")?;
    let mut complete = sampled("pcm", 6, SEEDED.seed);
    complete["finish"] = json!(true);
    assert_eq!(pcm(&mut client, control, &complete)?, expected);
    let session = client.start("c")?;
    let mut initial = sampled("pcm", 2, SEEDED.seed);
    initial["finish"] = json!(false);
    let mut split = pcm(&mut client, session, &initial)?;
    client.reject(GENERATE, session, &advance("codes", 1), "invalid_request")?;
    let mut rest = sampled("pcm", 4, None);
    rest["finish"] = json!(false);
    split.extend(pcm(&mut client, session, &rest)?);
    let mut finish = single("pcm");
    finish["finish"] = json!(true);
    split.extend(pcm(&mut client, session, &finish)?);
    assert_eq!(split, expected);
    codes(&mut client, session, 1, None)?;
    Ok(())
}
