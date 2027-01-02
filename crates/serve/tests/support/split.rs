//! Small v1 split source with a tied head, `Q8_0` down projections, direct mel,
//! a masked predictor and a private waveform sequence.

use super::gguf_writer;
use crate::{
    Client, Result,
    bundle::{Bundle, VOCAB, WIDTH},
};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, io::Write, path::Path};

pub const ID: &str = "confidential-replay-id";
const H: u64 = WIDTH as u64;
pub const TABLE: u64 = VOCAB as u64 * H * 4;
// Four norms, QKVO, gate and up, then one packed group and scale per down row.
const BLOCK: u64 = 4 * (4 * H + 4 * H * H + 2 * H * 128) + H * (128 + 4);
const TOWER: u64 = 5 * H + 7 * H * H;
// Projection and bias, mask, head gains, four book tables and generated unit gain.
const PREDICTOR: u64 = 2 * H * H + 2 * H + H + 2 * H + 4 * 5 * H + H;
const CODEC: u64 = H * 4 + 10 * H;
pub const WEIGHTS: [u64; 2] = [
    TABLE + BLOCK,
    TABLE + BLOCK + 4 * (H + 2 * TOWER + PREDICTOR + CODEC),
];

fn geometry(prefix: &str, root: bool) -> Result<Vec<(String, u32, u32)>> {
    let width = u32::try_from(WIDTH)?;
    Ok([
        ("block_count", 4, if root { 2 } else { 1 }),
        ("context_length", 4, 64),
        ("embedding_length", 4, width),
        ("feed_forward_length", 4, if root { 128 } else { width }),
        (
            "vocab_size",
            4,
            if root { u32::try_from(VOCAB)? } else { 0 },
        ),
        ("attention.head_count", 4, 1),
        ("attention.head_count_kv", 4, 1),
        ("rope.dimension_count", 4, width),
        ("rope.freq_base", 6, 10_000_f32.to_bits()),
        ("attention.layer_norm_rms_epsilon", 6, 1e-5_f32.to_bits()),
    ]
    .map(|(key, kind, value)| (format!("{prefix}{key}"), kind, value))
    .into())
}

pub fn save(dir: &Path, device: &str) -> Result<(Value, [String; 2])> {
    let mut root = Bundle::with_ffn(false, true, 128);
    root.feed_forward("", 1, 128);
    root.attention("", 1);
    let mut media = Bundle::decoder(true);
    media.tensors.retain(|key, _| !key.starts_with("model."));
    media.tower("codec.sequence.", false, WIDTH);
    let mut fields = geometry("predictor.sequence.", false)?;
    fields.extend(geometry("codec.sequence.", false)?);
    for (key, value) in [
        ("audio.mel_bins", u32::try_from(WIDTH)?),
        ("codec.codebook_count", 2),
        ("codec.codebook_size", 4),
        ("codec.fsq_dim", 2),
        ("codec.frame_stack", 3),
        ("codec.n_fft", 8),
        ("codec.hop_length", 2),
    ] {
        fields.push((key.to_owned(), 4, value));
    }
    let primary = dir.join("private-root.gguf");
    let companion = dir.join("private-media.gguf");
    let supplement = dir.join("private-settings.json");
    let settings = br#"{"codec":{"sample_rate":8000},"predictor":{"sequence":{"use_cache":false},"eos_code":4,"reveal_schedule":[1,1]}}"#;
    fs::write(&supplement, settings)?;
    let mut config = Sha256::new();
    let mut asset = Sha256::new();
    for (path, (header, data)) in [
        (&primary, gguf_writer::encode(root, &geometry("", true)?)?),
        (&companion, gguf_writer::encode(media, &fields)?),
    ] {
        let mut file = fs::File::create(path)?;
        file.write_all(&header)?;
        file.write_all(&data)?;
        config.update(u64::try_from(header.len())?.to_le_bytes());
        config.update(&header);
        asset.update(u64::try_from(header.len() + data.len())?.to_le_bytes());
        asset.update(header);
        asset.update(data);
    }
    config.update(u64::try_from(settings.len())?.to_le_bytes());
    config.update(settings);
    let load = json!({"model_id":ID,"device":device,"path":primary,"companion":companion,
        "companion_config":supplement,"repack_int8":true});
    Ok((
        load,
        [config, asset].map(|hash| format!("{:x}", hash.finalize())),
    ))
}

#[derive(Debug, PartialEq)]
pub struct Trace {
    pub scores: Vec<Vec<f32>>,
    pub tokens: Vec<u32>,
    pub codes: Vec<Value>,
    pub predicted: Vec<Value>,
    pub supplied: Vec<Value>,
}

fn samples(chunks: &[Value]) -> Result<Vec<i16>> {
    let mut pcm = Vec::new();
    for chunk in chunks {
        assert_eq!(chunk["sample_rate"], 8000);
        let rows = Vec::<i16>::deserialize(&chunk["pcm"])?;
        assert!(!rows.is_empty());
        pcm.extend(rows);
    }
    assert_eq!(pcm.len(), 3 * 3 * 2);
    assert!(pcm.iter().any(|&x| x != 0));
    Ok(pcm)
}

fn suffix(client: &mut Client, session: u64) -> Result<Trace> {
    client.prefill(session, &json!({"tokens":[12,7]}))?;
    let mut scores = client.scores(session, 2)?;
    let tokens = client.tokens(session, 3)?;
    let saved = client.snapshot(session)?;
    let codes = client.generate(
        session,
        &json!({"output":"codes","priority":"Live","max_steps":3,"credits":3}),
    )?;
    assert_eq!(codes.len(), 3);
    let rows = codes
        .iter()
        .map(|c| <[u32; 2]>::deserialize(&c["codes"]))
        .collect::<serde_json::Result<Vec<_>>>()?;
    let feedback = client.scores(session, 1)?;
    client.restore(session, saved)?;
    let predicted = client.generate(
        session,
        &json!({"output":"pcm","priority":"Live","max_steps":3,"credits":8,"finish":true}),
    )?;
    assert_eq!(client.scores(session, 1)?, feedback);
    scores.extend(feedback);
    let drain = json!({"output":"pcm","priority":"Live","credits":8,"finish":true});
    client.restore(session, saved)?;
    client.prefill(session, &json!({"codes":rows}))?;
    let decoded = client.generate(session, &drain)?;
    assert_eq!(samples(&predicted)?, samples(&decoded)?);
    client.restore(session, saved)?;
    client.prefill(session, &json!({"codes":[[1,2],[0,3],[2,1]]}))?;
    let queued = client.snapshot(session)?;
    let supplied = client.generate(session, &drain)?;
    samples(&supplied)?;
    client.restore(session, queued)?;
    assert_eq!(client.generate(session, &drain)?, supplied);
    Ok(Trace {
        scores,
        tokens,
        codes,
        predicted,
        supplied,
    })
}

pub fn replay(client: &mut Client) -> Result<Trace> {
    let parent = client.open(ID)?;
    let mut row = [0.125_f32; WIDTH];
    row[0] = -0.8125;
    client.prefill(parent, &json!({"mel":[row]}))?;
    client.prefill(parent, &json!({"tokens":[2,11,6]}))?;
    let prefix = client.snapshot(parent)?;
    let parked = client.park(parent, 2, "Live")?;
    client.inspect()?;
    client.cancel(parked)?;
    let expected = suffix(client, parent)?;
    let child = client.fork(parent, Some(prefix))?;
    client.restore(parent, prefix)?;
    assert_eq!(suffix(client, parent)?, expected);
    client.close(parent)?;
    assert_eq!(suffix(client, child)?, expected);
    client.close(child)?;
    Ok(expected)
}
