//! Same-device, same-precision controls for explicit forks over MFRT.

use super::{Bundle, Client, Continuation, LOAD, Result, Server, VOCAB, WIDTH, model};
use serde_json::{Value, json};

#[cfg(feature = "wgpu")]
pub fn physical_adapter(arena: &Value) -> Result<&Value> {
    let adapter = &arena["adapter"];
    if !matches!(
        adapter["device_type"].as_str(),
        Some("integrated_gpu" | "discrete_gpu")
    ) {
        return Err(format!("expected a physical WebGPU adapter, got {adapter}").into());
    }
    u32::try_from(super::number(&adapter["vendor"])?)?;
    u32::try_from(super::number(&adapter["device"])?)?;
    Ok(adapter)
}

fn conditioned() -> Bundle {
    let mut bundle = Bundle::new(false, true);
    let mut encoder = bundle.tower("audio.sequence.", false, WIDTH);
    encoder["use_cache"] = json!(false);
    bundle.config["audio"] = json!({"mel_bins":WIDTH,"sequence":encoder});
    bundle.config["cross_attention"] = json!({"source_width":WIDTH,"num_key_value_heads":1});
    bundle.tensor("model.memory_proj.weight", &[WIDTH, WIDTH]);
    bundle.tensor("model.layers.0.cross_norm.weight", &[WIDTH]);
    let stem = "model.layers.0.cross_attn";
    for role in ["q_norm", "k_norm"] {
        bundle.tensor(&format!("{stem}.{role}.weight"), &[WIDTH]);
    }
    for role in ["q_proj", "k_proj", "v_proj", "out_proj"] {
        bundle.tensor(&format!("{stem}.{role}.weight"), &[WIDTH, WIDTH]);
    }
    bundle
}

fn start(client: &mut Client, prefix: &[Value]) -> Result<u64> {
    let session = client.open("branch")?;
    for input in prefix {
        client.prefill(session, input)?;
    }
    Ok(session)
}

fn bits(row: Vec<f32>) -> Vec<u32> {
    row.into_iter().map(f32::to_bits).collect()
}

fn continuation(client: &mut Client, session: u64) -> Result<Continuation> {
    Ok(Continuation {
        logits: client.scores(session, 2)?.into_iter().map(bits).collect(),
        tokens: client.tokens(session, 2)?,
    })
}

fn serial(client: &mut Client, prefix: &[Value], suffix: &Value) -> Result<Continuation> {
    let session = start(client, prefix)?;
    client.prefill(session, suffix)?;
    let output = continuation(client, session)?;
    client.close(session)?;
    Ok(output)
}

fn diverge(client: &mut Client, prefix: &[Value], sliding: bool) -> Result {
    let left = json!({"tokens":vec![7; if sliding { 65 } else { 3 }]});
    let right = json!({"tokens":[4,11]});
    let third = json!({"tokens":[12,6,2]});
    let parent_output = serial(client, prefix, &left)?;
    let saved_output = serial(client, prefix, &third)?;
    assert_ne!(parent_output.logits, saved_output.logits);

    // Preserve request boundaries, including a single committed step before cancellation.
    let reference = start(client, prefix)?;
    let lagging = if sliding {
        Some(continuation(client, reference)?)
    } else {
        None
    };
    client.prefill(reference, &right)?;
    let first = client
        .scores(reference, 1)?
        .pop()
        .ok_or("missing first score")?;
    let child_output = continuation(client, reference)?;
    client.close(reference)?;

    let parent = start(client, prefix)?;
    let saved = client.snapshot(parent)?;
    let child = client.fork(parent, None)?;
    client.prefill(parent, &left)?;
    if let Some(expected) = lagging {
        // The parent overwrote an entire ring. The child's second row reads the pinned history.
        assert_eq!(continuation(client, child)?, expected);
    }
    client.prefill(child, &right)?;
    let historical = client.fork(parent, Some(saved))?;
    client.prefill(historical, &third)?;
    assert_eq!(continuation(client, historical)?, saved_output);
    client.close(historical)?;

    let stream = client.park(child, 3, "Live")?;
    assert_eq!(bits(client.one_credit(stream)?), bits(first));
    client.cancel(stream)?;
    assert_eq!(continuation(client, parent)?, parent_output);
    client.restore(parent, saved)?;
    client.prefill(parent, &third)?;
    assert_eq!(continuation(client, parent)?, saved_output);
    client.close(parent)?;
    assert_eq!(continuation(client, child)?, child_output);
    client.close(child)
}

// Inspect reports lane totals, not KV alone. Use the warmed, idle model as the
// baseline; this fixture's other live state and directories fit below one page.
fn packed_pages(client: &mut Client, backend: &str, tokens: &[usize]) -> Result {
    const PAGE: u64 = 64 * 2 * (64 + 2);
    let mut peak = 0;
    let mut bytes = |client: &mut Client| -> Result<u64> {
        let report = client.inspect()?;
        let device = super::device(&report, backend)?;
        let live = super::number(&device["resident_bytes"])?;
        let high = super::number(&device["peak_bytes"])?;
        assert!(high >= live && high >= peak);
        peak = high;
        Ok(live)
    };
    let idle = bytes(client)?;
    for base in [128, 130] {
        let parent = start(client, &[json!({"tokens":&tokens[..base]})])?;
        let prefix = bytes(client)?;
        let child = client.fork(parent, None)?;
        assert_eq!(bytes(client)?, prefix);
        client.prefill(parent, &json!({"tokens":[7]}))?;
        let first = bytes(client)?;
        client.prefill(child, &json!({"tokens":[4]}))?;
        let both = bytes(client)?;
        client.close(parent)?;
        let remaining = bytes(client)?;
        assert!(both > first && remaining > idle && remaining <= both);
        if backend.starts_with("cuda:") {
            // A borrowed page can pin an entire static reservation or VMM
            // chunk. This small root fits in one chunk, so test the second
            // mapping here and distinguish multi-chunk growth in backend tests.
            if prefix - idle >= 2 << 20 {
                assert_eq!((both - idle) / (2 << 20), 2);
            } else {
                assert_eq!((both - idle) / PAGE, 5); // four static + one private
            }
        } else {
            let pages = |live| (live - idle) / PAGE;
            assert_eq!(pages(prefix), if base == 128 { 2 } else { 3 });
            assert_eq!(pages(first), 3);
            assert_eq!(pages(both), 4);
            assert_eq!(pages(remaining), 3);
        }
        client.close(child)?;
        assert_eq!(bytes(client)?, idle);
    }
    Ok(())
}

pub fn matrix(backend: &str, packed: bool) -> Result {
    let server = Server::start(&[(backend, 512 << 20)], 3, 3)?;
    let load = |name: &str, bundle: Bundle| -> Result<Client> {
        let path = server.path(name);
        bundle.save(&path)?;
        let mut client = server.connect()?;
        let precision = if packed { "int8_g64" } else { "f32" };
        client.ack(
            LOAD,
            0,
            &json!({
                "model_id":"branch", "path":path, "device":backend, "kv_precision":precision
            }),
        )?;
        let report = client.inspect()?;
        assert_eq!(model(&report, "branch")?["device"], backend);
        #[cfg(feature = "wgpu")]
        if backend == "wgpu" {
            physical_adapter(super::device(&report, backend)?)?;
        }
        Ok(client)
    };
    let frames = [[0.25; WIDTH], [-0.5; WIDTH], [0.75; WIDTH]];
    let tokens: Vec<_> = (0..130).map(|i| i % VOCAB).collect();
    for sliding in [false, true] {
        let mut bundle = Bundle::wide_attention();
        bundle.config["audio"] = json!({"mel_bins":WIDTH});
        if sliding {
            bundle.config["layer_types"] = json!(["sliding_attention"]);
            bundle.config["sliding_window"] = json!(64);
        }
        let mut client = load(if sliding { "ring" } else { "full" }, bundle)?;
        diverge(&mut client, &[json!({"tokens":tokens})], sliding)?;
        if !sliding {
            let mixed = [
                json!({"mel":frames}),
                json!({"tokens":&tokens[frames.len()..]}),
            ];
            diverge(&mut client, &mixed, false)?;
            if packed {
                packed_pages(&mut client, backend, &tokens)?;
            }
        }
        client.unload("branch")?;
    }
    if !packed && (backend == "cpu" || backend.starts_with("cuda:")) {
        let mut client = load("source", conditioned())?;
        let prefix = [json!({"mel":frames}), json!({"tokens":[3,8,1]})];
        diverge(&mut client, &prefix[..1], false)?;
        diverge(&mut client, &prefix, false)?;
        client.unload("branch")?;
    }
    server.terminate()
}
