//! Replay the same v1 frames on one CUDA device, then on a required pair.

use crate::{
    client::{
        Client, Directory, LOAD, OPEN, Process, Result, UNLOAD, command, device, model, number,
    },
    idle,
    paired::compare,
    split::{self, ID, TABLE, Trace, WEIGHTS},
};
use serde_json::{Value, json};
use std::{fs, path::Path, time::Duration};

const MEMBERS: [(&str, u64); 2] = [("cuda:0", 256 << 20), ("cuda:1", 192 << 20)];
const TIMEOUT: Duration = Duration::from_secs(120);

fn start(socket: &Path, log: &Path, route: bool) -> Result<(Process, Client)> {
    let mut cmd = command(socket);
    // A file cannot fill a pipe while the client is waiting for a terminal.
    cmd.stderr(fs::File::create(log)?);
    for (name, limit) in &MEMBERS[..if route { 2 } else { 1 }] {
        cmd.arg("--memory-limit").arg(format!("{name}={limit}"));
    }
    cmd.args(["--max-sessions", "2", "--max-sessions-per-model", "2"]);
    if route {
        cmd.args([
            "--cuda-pair",
            "cuda:0,cuda:1",
            "--pair-route-max-tokens",
            "64",
            "--pair-route-cut",
            "1",
        ]);
    }
    let process = Process::spawn(cmd)?;
    Ok((process, Client::connect(socket, TIMEOUT)?))
}

fn check_v1(client: &mut Client, weights: &[u64]) -> Result<Value> {
    let report = client.inspect()?;
    let bytes = weights.iter().sum::<u64>();
    assert_eq!(
        report["models"],
        json!([{"model_id":ID, "device":"cuda:0", "max_tokens":64,
            "active_sessions":0, "resident_bytes":bytes, "sample_rate":8000,
            "inputs":["tokens","embeddings","mel","codes"],
            "outputs":["tokens","logits","codes","pcm"]}])
    );
    assert_eq!(
        report["devices"].as_array().ok_or("devices")?.len(),
        weights.len()
    );
    for ((name, limit), &owned) in MEMBERS.into_iter().zip(weights) {
        let arena = device(&report, name)?;
        let resident = number(&arena["resident_bytes"])?;
        let peak = number(&arena["peak_bytes"])?;
        assert!(owned <= resident && resident <= peak && peak <= limit);
        assert_eq!(
            arena,
            &json!({"device":name,"resident_bytes":resident,"peak_bytes":peak})
        );
    }
    Ok(report)
}

fn serial(dir: &Directory, request: &Value) -> Result<Trace> {
    let log = dir.0.join("serial.log");
    let (mut process, mut client) = start(&dir.0.join("s"), &log, false)?;
    client.ack(LOAD, 0, request)?;
    check_v1(&mut client, &[WEIGHTS.iter().sum::<u64>() - TABLE])?;
    let expected = split::replay(&mut client)?;
    client.unload(ID)?;
    process.stop("TERM")?;
    assert!(!fs::read_to_string(log)?.contains("pair_"));
    Ok(expected)
}

fn admit(client: &mut Client, v2: &mut Client, request: &Value) -> Result<Value> {
    v2.reject(LOAD, 0, request, "unsupported")?;
    let mut second = request.clone();
    second["device"] = json!("cuda:1");
    client.reject(LOAD, 0, &second, "unsupported")?;
    let mut invalid = request.clone();
    invalid
        .as_object_mut()
        .ok_or("load")?
        .remove("companion_config");
    client.reject(LOAD, 0, &invalid, "invalid_request")?;
    for peer in [&mut *client, &mut *v2] {
        assert_eq!(peer.inspect()?["models"], json!([]));
        peer.reject(OPEN, 0, &json!({"model_id":ID,"limits":{}}), "not_found")?;
    }
    idle(v2, MEMBERS)?;
    client.ack(LOAD, 0, request)?;
    let public = check_v1(client, &WEIGHTS)?;
    let report = v2.inspect()?;
    assert_eq!(report["models"], json!([]));
    v2.reject(OPEN, 0, &json!({"model_id":ID,"limits":{}}), "not_found")?;
    v2.reject(UNLOAD, 0, &json!({"model_id":ID}), "not_found")?;
    for ((name, limit), bytes) in MEMBERS.into_iter().zip(WEIGHTS) {
        let arena = device(&report, name)?;
        assert_eq!(arena["limit_bytes"], limit);
        assert_eq!(arena["resident_weight_bytes"], bytes);
        for key in ["resident_bytes", "peak_bytes"] {
            assert_eq!(arena[key], device(&public, name)?[key]);
        }
    }
    Ok(report)
}

fn diagnostics(log: &Path, hashes: &[String; 2], loaded: &Value, retired: &Value) -> Result {
    let text = fs::read_to_string(log)?;
    for secret in [ID, "private-", "/tmp/", "-0.8125", "[2,11,6]", "[1,2]"] {
        assert!(!text.contains(secret), "private input in diagnostics");
    }
    let mut records = text.lines().filter(|line| line.starts_with('{'));
    for (event, counters) in [("pair_candidate", loaded), ("pair_removed", retired)] {
        let record: Value = serde_json::from_str(records.next().ok_or("missing pair report")?)?;
        assert_eq!(record.as_object().ok_or("report")?.len(), 6);
        assert_eq!(record["event"], event);
        assert_eq!(record["config_sha256"], hashes[0]);
        assert_eq!(record["asset_sha256"], hashes[1]);
        assert_eq!(record["cut"], 1);
        assert_eq!(record["max_step_rows"], 64);
        let stages = record["stages"].as_array().ok_or("stages")?;
        assert_eq!(stages.len(), 2);
        for (i, (name, limit)) in MEMBERS.into_iter().enumerate() {
            let stage = &stages[i];
            let arena = device(counters, name)?;
            assert_eq!(stage.as_object().ok_or("stage")?.len(), 10);
            assert_eq!(stage["device"], name);
            assert_eq!(stage["start"], i);
            assert_eq!(stage["end"], i + 1);
            assert_eq!(stage["weight_bytes"], WEIGHTS[i]);
            assert_eq!(stage["limit_bytes"], limit);
            assert!(number(&stage["free_bytes"])? > 0);
            let accounted = number(&stage["accounted_bytes"])?;
            let peak = number(&stage["peak_bytes"])?;
            assert!((accounted..=limit).contains(&peak));
            assert_eq!(arena["peak_bytes"], peak);
            assert_eq!(arena["dispatches"], number(&stage["dispatches"])?);
            // A post-drop event need not mean that all submitted work has retired.
            if number(&stage["pending_operations"])? == 0 {
                assert_eq!(arena["resident_bytes"], accounted);
            }
            if event == "pair_candidate" {
                assert!(accounted >= WEIGHTS[i]);
                assert!(number(&stage["free_bytes"])? >= 384 << 20);
            }
        }
    }
    assert!(records.next().is_none());
    Ok(())
}

#[test]
#[ignore = "requires Linux with CUDA ordinals 0 and 1 and NVRTC"]
fn cuda_pair_route_v1_split_replay() -> Result {
    let dir = Directory::new()?;
    let (request, hashes) = split::save(&dir.0, MEMBERS[0].0)?;
    let expected = serial(&dir, &request)?;
    let socket = dir.0.join("s");
    let log = dir.0.join("route.log");
    let (mut process, mut client) = start(&socket, &log, true)?;
    let mut v2 = Client::connect(&socket, TIMEOUT)?;
    v2.version = 2;
    let loaded = admit(&mut client, &mut v2, &request)?;
    let actual = split::replay(&mut client)?;
    assert_eq!(actual.scores.len(), expected.scores.len());
    for (row, reference) in actual.scores.iter().zip(&expected.scores) {
        compare(row, reference);
        // Both arms use the same CUDA math, not a cross-backend reference.
        assert!(
            row.iter()
                .zip(reference)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "routing changed a score"
        );
    }
    assert_eq!(actual.tokens, expected.tokens);
    assert_eq!(actual.codes, expected.codes);
    assert_eq!(actual.predicted, expected.predicted);
    assert_eq!(actual.supplied, expected.supplied);
    let live = v2.inspect()?;
    for (name, _) in MEMBERS {
        let before = number(&device(&loaded, name)?["dispatches"])?;
        assert!(number(&device(&live, name)?["dispatches"])? > before);
    }
    client.unload(ID)?;
    assert!(model(&client.inspect()?, ID).is_err());
    idle(&mut v2, MEMBERS)?;
    let retired = v2.inspect()?;
    process.stop("TERM")?;
    diagnostics(&log, &hashes, &loaded, &retired)
}
