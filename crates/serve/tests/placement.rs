//! Explicit two-device gate, separate from single-device qualification.
#![cfg(all(feature = "cuda", target_os = "linux"))]

#[path = "support/bundle.rs"]
mod bundle;
#[path = "support/client.rs"]
mod client;
#[path = "support/conditioned.rs"]
mod conditioned;
#[path = "support/decoder.rs"]
mod decoder;
#[path = "support/gguf.rs"]
mod gguf_writer;
#[path = "support/paired.rs"]
mod paired;
#[path = "socket/playback.rs"]
mod playback;
#[path = "placement/route.rs"]
mod route;
#[path = "support/split.rs"]
mod split;

use bundle::{Bundle, WIDTH};
use client::{
    Client, Directory, GENERATE, INSPECT, LOAD, OK, PREFILL, Process, Result, Stream, command,
    device, logits, model, number,
};
use paired::{LONG_CONTEXT, PROMPT, compare, fixture};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};

const MEMBERS: [(&str, u64); 2] = [("cuda:0", 256 << 20), ("cuda:1", 3 << 20)];

fn idle(client: &mut Client, members: [(&str, u64); 2]) -> Result {
    let deadline = Instant::now() + client::WAIT;
    loop {
        let report = client.inspect()?;
        assert!(model(&report, "pair").is_err());
        let mut retired = true;
        for (name, limit) in members {
            let arena = device(&report, name)?;
            assert_eq!(arena["available"], true);
            assert_eq!(arena["limit_bytes"], limit);
            for key in [
                "resident_weight_bytes",
                "cache_bytes",
                "staged_branch_bytes",
                "pending_operation_bytes",
                "pending_operations",
            ] {
                retired &= number(&arena[key])? == 0;
            }
            retired &= number(&arena["resident_bytes"])? == number(&arena["scratch_bytes"])?;
        }
        if retired {
            return Ok(());
        }
        assert!(
            Instant::now() < deadline,
            "pair did not release non-pool bytes"
        );
    }
}

fn admit(client: &mut Client, path: &Path) -> Result<Value> {
    for (member, _) in MEMBERS {
        client.reject(
            LOAD,
            0,
            &json!({"device":member,"model_id":"pair","path":path}),
            "unsupported",
        )?;
    }
    let mut load = json!({
        "model_id":"pair", "path":path, "device":"cuda:0", "continuation_device":"cuda:1",
        "max_tokens":LONG_CONTEXT
    });
    // F32 K and V alone need 4 MiB per layer at this context. Only the suffix
    // has a budget below that bound. Inspect must not see the candidate.
    let pending = client.send(LOAD, 0, &load)?;
    let probe = client.send(INSPECT, 0, &json!({}))?;
    let first = client.read()?;
    let second = client.read()?;
    let (snapshot, failed) = if first.id == probe {
        (first, second)
    } else {
        (second, first)
    };
    snapshot.check(INSPECT, probe, 0, OK);
    assert!(model(&snapshot.body, "pair").is_err());
    model(&snapshot.body, "control")?;
    failed.error(LOAD, pending, 0, "resource_limit");
    idle(client, MEMBERS)?;

    load["max_tokens"] = json!(64);
    client.ack(LOAD, 0, &load)?;
    let report = client.inspect()?;
    let entry = model(&report, "pair")?;
    assert_eq!(entry["device"], "cuda:0");
    assert_eq!(entry["continuation_device"], "cuda:1");
    assert_eq!(entry["active_sessions"], 0);
    assert_eq!(entry["max_tokens"], 64);
    for (key, file) in [
        ("config_sha256", "config.json"),
        ("asset_sha256", "model.safetensors"),
    ] {
        let hash = Sha256::digest(fs::read(path.join(file))?);
        assert_eq!(entry[key], format!("{hash:x}"));
    }
    let stages = entry["stages"].as_array().ok_or("missing stage reports")?;
    assert_eq!(stages.len(), 2);
    let mut total = 0;
    for (i, (name, _)) in MEMBERS.into_iter().enumerate() {
        let stage = &stages[i];
        assert_eq!(stage["device"], name);
        assert_eq!(stage["start"], i);
        assert_eq!(stage["end"], i + 1);
        let weights = number(&stage["weight_bytes"])?;
        assert!(weights > 0);
        assert_eq!(device(&report, name)?["resident_weight_bytes"], weights);
        total += weights;
    }
    assert_eq!(entry["resident_bytes"], total);
    Ok(report)
}

fn exercise(client: &mut Client, loaded: &Value) -> Result {
    let cpu = client.open("control")?;
    let gpu = client.open("pair")?;
    let prompt = json!({"tokens":PROMPT});
    client.prefill(gpu, &prompt)?;
    let saved = client.snapshot(gpu)?;
    let parked = client.park(gpu, 3, "Live")?;
    client.prefill(cpu, &prompt)?;
    let expected = client.scores(cpu, 2)?;
    let first = client.one_credit(parked)?;
    compare(&first, &expected[0]);
    let rest = client.tokens(cpu, parked.steps - 1)?;
    client.cancel(parked)?;
    // Exactly the credited append survived. Both caches and the score row
    // must rewind together, including on a fork from the earlier checkpoint.
    let current = json!({"output":"logits","priority":"Live","credits":1});
    let mut chunks = client.generate(gpu, &current)?;
    assert_eq!(chunks.len(), 1);
    let current = client::logits(chunks.remove(0))?;
    compare(&current, &expected[1]);
    let next = client.scores(gpu, 1)?;
    assert_eq!(next[0], current);
    assert_eq!(client.tokens(gpu, rest.len())?, rest);
    let fork = client.fork(gpu, Some(saved))?;
    client.restore(gpu, saved)?;
    for session in [gpu, fork] {
        let replay = client.scores(session, 2)?;
        assert_eq!(replay[0], first);
        assert_eq!(replay[1], current);
        assert_eq!(client.tokens(session, rest.len())?, rest);
    }
    let live = client.inspect()?;
    assert_eq!(model(&live, "pair")?["active_sessions"], 2);
    for (name, limit) in MEMBERS {
        let arena = device(&live, name)?;
        let before = device(loaded, name)?;
        assert!(number(&arena["dispatches"])? > number(&before["dispatches"])?);
        assert!(number(&arena["cache_bytes"])? > number(&before["cache_bytes"])?);
        let resident = number(&arena["resident_bytes"])?;
        assert!((resident..=limit).contains(&number(&arena["peak_bytes"])?));
    }
    for session in [fork, gpu, cpu] {
        client.close(session)?;
    }
    client.unload("pair")?;
    idle(client, MEMBERS)?;
    client.unload("control")?;
    assert_eq!(client.inspect()?["models"], json!([]));
    Ok(())
}

fn start(dir: &Directory, members: [(&str, u64); 2]) -> Result<(Process, Client)> {
    let socket = dir.0.join("s");
    let mut cmd = command(&socket);
    for (name, limit) in members {
        cmd.arg("--memory-limit").arg(format!("{name}={limit}"));
    }
    cmd.args([
        "--memory-limit",
        "cpu=67108864",
        "--cuda-pair",
        "cuda:0,cuda:1",
        "--max-sessions",
        "3",
        "--max-sessions-per-model",
        "2",
    ]);
    let process = Process::spawn(cmd)?;
    let mut client = Client::connect(&socket, Duration::from_secs(120))?;
    client.version = 2;
    Ok((process, client))
}

#[test]
#[ignore = "requires Linux with CUDA ordinals 0 and 1 and NVRTC"]
fn cuda_pair_placement() -> Result {
    let dir = Directory::new()?;
    let path = dir.0.join("bundle");
    fixture().save(&path)?;
    let (mut process, mut client) = start(&dir, MEMBERS)?;
    client.load("control", &path, "cpu")?;
    let loaded = admit(&mut client, &path)?;
    exercise(&mut client, &loaded)?;
    process.stop("TERM")
}

#[test]
#[ignore = "requires Linux with CUDA ordinals 0 and 1 and NVRTC"]
fn numeric_stream_cuda_pair_conditioned_playback() -> Result {
    let dir = Directory::new()?;
    let path = dir.0.join("media");
    conditioned::fixture().save(&path)?;
    let members = MEMBERS.map(|(name, _)| (name, 256 << 20));
    let (mut process, mut client) = start(&dir, members)?;
    client.load("control", &path, "cpu")?;
    let (expected, reference_pcm) = playback::exercise(&mut client, "control")?;
    client.ack(
        LOAD,
        0,
        &json!({
            "model_id":"pair", "path":path, "device":"cuda:0",
            "continuation_device":"cuda:1", "max_tokens":16
        }),
    )?;
    let loaded = client.inspect()?;
    let entry = model(&loaded, "pair")?;
    assert_eq!(entry["max_tokens"], 16);
    let (actual, samples) = playback::exercise(&mut client, "pair")?;
    compare(&actual, &expected);
    assert_eq!(samples, reference_pcm);
    let live = client.inspect()?;
    for (i, (name, _)) in members.into_iter().enumerate() {
        assert_eq!(entry["stages"][i]["device"], name);
        let before = number(&device(&loaded, name)?["dispatches"])?;
        assert!(number(&device(&live, name)?["dispatches"])? > before);
    }
    client.unload("pair")?;
    idle(&mut client, members)?;
    client.unload("control")?;
    process.stop("TERM")
}
