//! Explicit hardware gates: lack of the selected device is a failure, never a CPU skip.
#![cfg(all(
    unix,
    any(
        feature = "wgpu",
        all(feature = "cuda", target_os = "linux"),
        all(feature = "metal", target_os = "macos")
    )
))]

mod support;

use serde_json::json;
use support::{Bundle, CREDIT, Result, Server, device, model, number};

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires a native Metal device"]
fn kernel_cache_metal_load_leaves_storage_untouched() -> Result {
    use std::{
        fs,
        io::Write as _,
        os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    };

    let dir = support::Directory::new()?;
    let cache = dir.0.canonicalize()?.join("cache");
    let bundle = dir.0.join("bundle");
    Bundle::new(true, true).save(&bundle)?;
    let run = || -> Result {
        let server = Server::with_options(&[("metal", 512 << 20)], 2, 2, None, Some(&cache))?;
        let mut client = server.connect()?;
        client.load("native", &bundle, "metal")?;
        assert_eq!(model(&client.inspect()?, "native")?["device"], "metal");
        server.terminate()
    };
    run()?;
    assert!(!cache.try_exists()?);

    // A cache open would purge this incompatible PTX entry.
    fs::DirBuilder::new().mode(0o700).create(&cache)?;
    let key = minifield_kernel_cache::Key::new("arch", "driver", b"source", &[]);
    let entry = cache.join(key.filename(b"ptx"));
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&entry)?
        .write_all(b"ptx")?;
    run()?;
    assert_eq!(fs::read(entry)?, b"ptx");
    assert_eq!(fs::read_dir(cache)?.count(), 1);
    Ok(())
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
#[test]
#[ignore = "requires Linux with CUDA and NVRTC"]
fn kernel_cache_lazy_load_reuses_artifact_across_processes() -> Result {
    use std::{
        fs,
        os::unix::fs::MetadataExt,
        time::{Duration, SystemTime},
    };
    let accelerator = "cuda:0";
    let dir = support::Directory::new()?;
    let cache = dir.0.canonicalize()?.join("cache");
    let bundle = dir.0.join("bundle");
    Bundle::new(true, true).save(&bundle)?;
    let run = |first: bool| -> Result<Vec<u32>> {
        let server = Server::with_options(
            &[("cpu", 64 << 20), (accelerator, 512 << 20)],
            2,
            2,
            Some("resident"),
            Some(&cache),
        )?;
        let mut client = server.connect()?;
        client.load("cpu", &bundle, "cpu")?;
        if first {
            assert!(!cache.try_exists()?);
        }
        client.load("native", &bundle, accelerator)?;
        assert_eq!(model(&client.inspect()?, "native")?["device"], accelerator);
        let session = client.open("native")?;
        client.prefill(session, &json!({"tokens":[1,5,2,9,4]}))?;
        let stream = client.park(session, 1, "Live")?;
        let rows = client.release(&[stream])?;
        let bits = rows[0].1.iter().map(|x| x.to_bits()).collect();
        server.terminate()?;
        Ok(bits)
    };
    let baseline = run(true)?;
    let mut files = fs::read_dir(&cache)?;
    let entry = files.next().ok_or("no native artifact")??;
    assert!(files.next().is_none());
    let file = fs::File::open(entry.path())?;
    let original = file.metadata()?;
    assert!(original.is_file() && original.len() > 0);
    let past = SystemTime::now() - Duration::from_secs(3600);
    file.set_modified(past)?;
    assert_eq!(run(false)?, baseline);
    let reused = entry.metadata()?;
    assert_eq!(reused.ino(), original.ino());
    assert!(reused.modified()? > past);
    Ok(())
}

fn argmax(row: &[f32]) -> usize {
    (1..row.len()).fold(0, |best, i| if row[i] > row[best] { i } else { best })
}

#[cfg(feature = "wgpu")]
#[test]
fn wgpu_qualification_requires_physical_adapter_evidence() {
    let mut arena = json!({"device":"wgpu"});
    assert!(physical_adapter(&arena).is_err());
    for kind in ["cpu", "virtual_gpu", "other"] {
        arena["adapter"] = json!({"device_type":kind,"vendor":1,"device":2});
        assert!(physical_adapter(&arena).is_err());
    }
    arena["adapter"] = json!({"device_type":"discrete_gpu"});
    assert!(physical_adapter(&arena).is_err());
    for kind in ["integrated_gpu", "discrete_gpu"] {
        // Some physical adapters report zero IDs.
        arena["adapter"] = json!({"device_type":kind,"vendor":0,"device":0});
        assert!(physical_adapter(&arena).is_ok());
    }
}

#[cfg(feature = "wgpu")]
fn physical_adapter(arena: &serde_json::Value) -> Result<&serde_json::Value> {
    let adapter = &arena["adapter"];
    if !matches!(
        adapter["device_type"].as_str(),
        Some("integrated_gpu" | "discrete_gpu")
    ) {
        return Err(format!("expected a physical WebGPU adapter, got {adapter}").into());
    }
    u32::try_from(number(&adapter["vendor"])?)?;
    u32::try_from(number(&adapter["device"])?)?;
    Ok(adapter)
}

fn parity(accelerator: &str) -> Result {
    let server = Server::start(&[("cpu", 64 << 20), (accelerator, 512 << 20)], 4, 2)?;
    let path = server.path("same-weights");
    Bundle::new(true, true).save(&path)?;
    let mut client = server.connect()?;
    let mut sessions = Vec::new();
    for name in ["cpu", accelerator] {
        client.load(name, &path, name)?;
        sessions.push(client.open(name)?);
    }
    let report = client.inspect()?;
    assert_eq!(report["devices"].as_array().ok_or("devices")?.len(), 2);
    for name in ["cpu", accelerator] {
        let entry = model(&report, name)?;
        assert_eq!(entry["device"], name);
        assert_eq!(entry["active_sessions"], 1);
        let weights = number(&entry["resident_bytes"])?;
        let arena = device(&report, name)?;
        assert!(weights > 0 && number(&arena["resident_bytes"])? >= weights);
        assert!(number(&arena["peak_bytes"])? >= number(&arena["resident_bytes"])?);
        #[cfg(feature = "wgpu")]
        if name == "wgpu" {
            use std::io::Write as _;
            let adapter = physical_adapter(arena)?;
            // Keep the serving lane's identity visible even when the test harness captures output.
            writeln!(
                std::io::stderr().lock(),
                "WebGPU serving adapter: {adapter}"
            )?;
        }
    }
    for &session in &sessions {
        client.prefill(session, &json!({"tokens":[1,5,2,9,4]}))?;
    }
    let cpu = client.park(sessions[0], 3, "Warmup")?;
    let gpu = client.park(sessions[1], 3, "Live")?;
    client.inspect()?;
    client.reject(
        CREDIT,
        0,
        &json!({"grants":[
            {"request_id":cpu.id,"credits":1}, {"request_id":gpu.id,"credits":1},
            {"request_id":99,"credits":1}
        ]}),
        "not_found",
    )?;
    client.inspect()?;
    // Grant both lanes in one control. Their relative completion order is not specified.
    let chunks = client.release(&[gpu, cpu])?;
    let rows = |id| {
        chunks
            .iter()
            .filter_map(move |(key, row)| (*key == id).then_some(row))
    };
    for (expected, actual) in rows(cpu.id).zip(rows(gpu.id)) {
        assert_eq!(argmax(expected), argmax(actual));
        for (&a, &b) in expected.iter().zip(actual) {
            assert!(
                (a - b).abs() <= 2e-5 + 2e-5 * a.abs(),
                "{accelerator}: {b} vs {a}"
            );
        }
    }
    client.close(sessions[0])?;
    client.unload("cpu")?;
    let solo = client.park(sessions[1], 1, "Warmup")?;
    client.release(&[solo])?;
    client.close(sessions[1])?;
    client.unload(accelerator)?;
    // Unload releases weights, not the backend. Exercise device-lane teardown
    // and require a clean process exit before the test directory disappears.
    server.terminate()?;
    support::shared_socket(accelerator)
}

fn packed_kv(accelerator: &str) -> Result {
    use support::{LOAD, PREFILL};
    let server = Server::start(&[("cpu", 64 << 20), (accelerator, 512 << 20)], 5, 2)?;
    let path = server.path("wide");
    Bundle::wide_attention().save(&path)?;
    let mut client = server.connect()?;
    let load = |name, device| json!({"model_id":name,"path":path,"device":device,"kv_precision":"int8_g64"});
    if accelerator == "wgpu" {
        client.reject(LOAD, 0, &load("unsupported", accelerator), "unsupported")?;
        assert_eq!(client.inspect()?["models"], json!([]));
        return server.terminate();
    }
    for name in ["cpu", accelerator] {
        client.ack(LOAD, 0, &load(name, name))?;
    }
    let report = client.inspect()?;
    assert_eq!(model(&report, accelerator)?["device"], accelerator);
    let resident =
        |report: &serde_json::Value| number(&device(report, accelerator)?["resident_bytes"]);
    let idle = resident(&report)?;
    let mut streams = Vec::new();
    let mut sessions = Vec::new();
    for (token, len) in [(1, 63), (7, 129)] {
        let input = json!({"tokens":vec![token; len]});
        for name in ["cpu", accelerator] {
            let id = client.open(name)?;
            client.prefill(id, &input)?;
            sessions.push(id);
            streams.push(client.park(id, 3, "Live")?);
        }
    }
    let report = client.inspect()?;
    assert_eq!(model(&report, accelerator)?["active_sessions"], 2);
    let active = resident(&report)?;
    assert!(active > idle);
    if accelerator.starts_with("cuda:") {
        let mut blocked = load("blocked", accelerator);
        blocked["free_vram_reserve_bytes"] = json!(u64::MAX);
        client.ack(LOAD, 0, &blocked)?;
        let id = client.open("blocked")?;
        client.reject(PREFILL, id, &json!({"tokens":[3]}), "resource_limit")?;
        client.close(id)?;
        client.unload("blocked")?;
    }
    let chunks = client.release(&streams)?;
    let rows = |id| {
        chunks
            .iter()
            .filter_map(move |(key, row)| (*key == id).then_some(row))
    };
    for pair in streams.chunks_exact(2) {
        for (expected, actual) in rows(pair[0].id).zip(rows(pair[1].id)) {
            assert_eq!(argmax(expected), argmax(actual));
            for (&a, &b) in expected.iter().zip(actual) {
                assert!(
                    (a - b).abs() <= 0.01 + 0.005 * a.abs(),
                    "{accelerator}: {b} vs {a}"
                );
            }
        }
    }
    let before_close = resident(&client.inspect()?)?;
    for id in sessions {
        client.close(id)?;
    }
    assert!(resident(&client.inspect()?)? < before_close);
    server.terminate()
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
#[test]
#[ignore = "requires Linux with CUDA and NVRTC"]
fn cuda_packed_kv() -> Result {
    packed_kv("cuda:0")
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires a native Metal device"]
fn metal_packed_kv() -> Result {
    packed_kv("metal")
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a real WebGPU adapter"]
fn wgpu_rejects_packed_kv() -> Result {
    packed_kv("wgpu")
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
#[test]
#[ignore = "requires Linux with CUDA and NVRTC"]
fn cuda_zero_and_unavailable_ordinal_do_not_fall_back() -> Result {
    use support::{LOAD, Load};
    parity("cuda:0")?;
    let server = Server::start(&[("cpu", 64 << 20), ("cuda:9999", 512 << 20)], 2, 2)?;
    let path = server.path("bundle");
    Bundle::new(true, true).save(&path)?;
    let mut client = server.connect()?;
    client.reject(
        LOAD,
        0,
        &Load {
            model_id: "none",
            path: &path,
            device: "cuda:9999",
        },
        "invalid_request",
    )?;
    assert_eq!(client.inspect()?["models"], json!([]));
    server.terminate()
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
#[test]
#[ignore = "requires a second CUDA device at ordinal 1"]
fn non_default_cuda_ordinal_matches_cpu() -> Result {
    parity("cuda:1")
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires a native Metal device"]
fn metal_matches_cpu() -> Result {
    parity("metal")
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a real WebGPU adapter"]
fn wgpu_matches_cpu() -> Result {
    parity("wgpu")
}
