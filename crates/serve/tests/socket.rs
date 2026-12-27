#![cfg(unix)]

#[path = "support/assets.rs"]
mod assets;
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
use support::{
    Bundle, CHUNK, CLOSE, CONTEXT, CREDIT, Client, Directory, GENERATE, INSPECT, LIMIT, LOAD, Load,
    OK, OPEN, PREFILL, Process, Result, Server, Stream, UNLOAD, VOCAB, WAIT, WIDTH, command,
    device, header, logits, model, number,
};

const SNAPSHOT: u8 = 7;
const RESTORE: u8 = 8;
const CANCEL: u8 = 9;
const CPU_BYTES: u64 = 64 << 20;
const PROMPT: [u32; 7] = [2, 4, 7, 1, 9, 6, 3];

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

fn advance(output: &str, steps: u64) -> Value {
    json!({"output":output,"max_steps":steps,"priority":"Live","credits":steps})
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

    fn snapshot(&mut self, session: u64) -> Result<u64> {
        let id = self.send(SNAPSHOT, session, &json!({}))?;
        let reply = self.read()?;
        reply.check(SNAPSHOT, id, session, OK);
        let snapshot = number(&reply.body["snapshot_id"])?;
        assert_ne!(snapshot, 0);
        Ok(snapshot)
    }

    fn restore(&mut self, session: u64, snapshot: u64) -> Result {
        self.ack(RESTORE, session, &json!({"snapshot_id":snapshot}))
    }

    fn generate(&mut self, session: u64, request: &Value) -> Result<Vec<Value>> {
        let id = self.send(GENERATE, session, request)?;
        let mut chunks = Vec::new();
        for _ in 0..=number(&request["credits"])? {
            let frame = self.read()?;
            if frame.flags == CHUNK {
                frame.check(GENERATE, id, session, CHUNK);
                chunks.push(frame.body);
            } else {
                frame.ack(GENERATE, id, session);
                return Ok(chunks);
            }
        }
        Err("generation exceeded its credit budget".into())
    }

    fn one(&mut self, session: u64, output: &str) -> Result<Value> {
        let [chunk]: [Value; 1] = self
            .generate(session, &single(output))?
            .try_into()
            .map_err(|_| "expected one result")?;
        Ok(chunk)
    }

    fn scores(&mut self, session: u64, steps: usize) -> Result<Vec<Vec<f32>>> {
        let chunks = self.generate(session, &advance("logits", u64::try_from(steps)?))?;
        assert_eq!(chunks.len(), steps);
        chunks.into_iter().map(logits).collect()
    }

    fn tokens(&mut self, session: u64, steps: usize) -> Result<Vec<u32>> {
        let chunks = self.generate(session, &advance("tokens", u64::try_from(steps)?))?;
        assert_eq!(chunks.len(), steps);
        chunks
            .into_iter()
            .map(|c| Ok(u32::try_from(number(&c["token"])?)?))
            .collect()
    }

    fn one_credit(&mut self, stream: Stream) -> Result<Vec<f32>> {
        let grant = self.send(
            CREDIT,
            0,
            &json!({"grants":[{"request_id":stream.id,"credits":1}]}),
        )?;
        let first = self.read()?;
        let second = self.read()?;
        let (control, chunk) = if first.id == grant {
            (first, second)
        } else {
            (second, first)
        };
        control.ack(CREDIT, grant, 0);
        chunk.check(GENERATE, stream.id, stream.session, CHUNK);
        self.inspect()?;
        logits(chunk.body)
    }

    fn cancel(&mut self, stream: Stream) -> Result {
        let id = self.send(CANCEL, 0, &json!({"request_id":stream.id}))?;
        let first = self.read()?;
        let second = self.read()?;
        let (control, target) = if first.id == id {
            (first, second)
        } else {
            (second, first)
        };
        target.error(GENERATE, stream.id, stream.session, "cancelled");
        control.ack(CANCEL, id, 0);
        self.send_as(stream.id, CANCEL, 0, &json!({"request_id":stream.id}))?;
        self.read()?.error(CANCEL, stream.id, 0, "not_found");
        self.inspect()?;
        Ok(())
    }

    fn wait_active(&mut self, name: &str, expected: usize) -> Result {
        // There is no cross-client ordering before the reader reports EOF or a control.
        let deadline = Instant::now() + WAIT;
        loop {
            let report = self.inspect()?;
            if model(&report, name)?["active_sessions"] == expected {
                return Ok(());
            }
            assert!(
                Instant::now() < deadline,
                "session count never reached {expected}"
            );
        }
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
    for (path, limit) in [
        (&existing, "cpu=1048576"),
        (&vacant, "cpu=0"),
        (&vacant, excessive.as_str()),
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
        let mut idle = Process::start(&socket, &[("cpu", CPU_BYTES)], 2, 2)?;
        idle.stop(signal)?;
        assert!(!socket.try_exists()?);

        let mut server = Process::start(&socket, &[("cpu", CPU_BYTES)], 2, 2)?;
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
    let mut server = Process::start(&socket, &[("cpu", CPU_BYTES)], 2, 2)?;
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
fn a_nonreading_writer_cannot_stall_other_clients_or_eof_cleanup() -> Result {
    let (server, mut observer) = loaded()?;
    let path = server.path("a");
    observer.load(&"q".repeat(2 << 20), &path, "cpu")?;
    let mut blocked = server.connect()?;
    // Queue a reply larger than a local socket buffer, then an ordered mutation on that connection.
    blocked.send(INSPECT, 0, &json!({}))?;
    blocked.send(OPEN, 0, &json!({"model_id":"a","limits":{}}))?;
    observer.wait_active("a", 1)?;
    let session = observer.start("a")?;
    same_rows(
        &observer.scores(session, 1)?,
        &Cpu::read(&path)?.scores(InputChunk::Tokens(PROMPT.to_vec()), 1)?,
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
        Ok(serde_json::from_value(body["classes"].take())?)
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
fn higher_tiers_preempt_at_a_yield_then_resume_the_lower_stream() -> Result {
    let (server, mut client) = loaded()?;
    client.load("b", &server.path("a"), "cpu")?;
    let expected = Cpu::read(&server.path("a"))?.scores(InputChunk::Tokens(PROMPT.to_vec()), 3)?;
    let low = client.start("a")?;
    let mut warmup = client.park(low, 3, "Warmup")?;
    client.inspect()?;
    same_bits(&client.one_credit(warmup)?, &expected[0]);
    warmup.steps -= 1;
    let s = client.start("b")?;
    let speculative = client.park(s, 2, "Speculative")?;
    let x = client.start("a")?;
    let y = client.start("b")?;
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

fn pcm(client: &mut Client, session: u64, request: &Value) -> Result<Vec<i16>> {
    let mut samples = Vec::new();
    for mut chunk in client.generate(session, request)? {
        assert_eq!(chunk["sample_rate"], 8000);
        let data: Vec<i16> = serde_json::from_value(chunk["pcm"].take())?;
        assert!(!data.is_empty());
        samples.extend(data);
    }
    assert!(!samples.is_empty());
    Ok(samples)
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
    let mut bundle = Bundle::new(true, false);
    bundle.config["codec"] = json!({
        "codebook_count":1,"codebook_size":4,"fsq_dim":2,"levels":[2,2],
        "frame_stack":1,"n_fft":8,"hop_length":2,"sample_rate":8000
    });
    bundle.tensor("codec.input_proj.weight", &[WIDTH, 2]);
    bundle.tensor("codec.output_proj.weight", &[10, WIDTH]);
    bundle.save(&path)?;
    client.load("stream", &path, "cpu")?;
    let session = client.open("stream")?;
    let rows: Vec<_> = (0..32_u32).map(|i| vec![i % 4]).collect();
    let batch = json!({"codes":&rows[..16]});
    let drain = json!({"output":"pcm","priority":"Live","credits":16});
    let finish = json!({"output":"pcm","priority":"Live","credits":1,"finish":true});

    client.prefill(session, &batch)?;
    let mut actual = pcm(&mut client, session, &drain)?;
    let checkpoint = client.snapshot(session)?;
    client.prefill(session, &batch)?;
    let continuation = pcm(&mut client, session, &drain)?;
    let tail = pcm(&mut client, session, &finish)?;
    // The first hop starts inside the (FFT - hop) / 2 left trim. Later drains
    // emit full hops, and only the explicit finish releases the matching tail.
    assert_eq!(actual.len(), 29);
    assert_eq!(continuation.len(), 32);
    assert_eq!(tail.len(), 3);
    client.restore(session, checkpoint)?;
    client.prefill(session, &batch)?;
    assert_eq!(pcm(&mut client, session, &drain)?, continuation);
    assert_eq!(pcm(&mut client, session, &finish)?, tail);
    client.reject(GENERATE, session, &finish, "invalid_request")?;

    actual.extend(continuation);
    actual.extend(tail);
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
