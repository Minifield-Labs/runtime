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
