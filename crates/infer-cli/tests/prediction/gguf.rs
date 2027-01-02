//! Two tied root layers and an optional private waveform decoder.

use super::bundle::{Bundle, VOCAB, WIDTH};
use std::{collections::BTreeMap, fs, io::Write, path::Path};

type Result = std::result::Result<(), Box<dyn std::error::Error>>;

pub const CODES: &[u8] = b"[[1,2],[0,3]]";

pub fn save(dir: &Path) -> Result {
    write(&dir.join("root"), false)?;
    write(&dir.join("media"), true)?;
    fs::write(dir.join("supplement"), br#"{"codec":{"sample_rate":8000}}"#)?;
    Ok(())
}

fn string(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend((value.len() as u64).to_le_bytes());
    bytes.extend(value.as_bytes());
}

fn write(path: &Path, media: bool) -> Result {
    let mut bundle = Bundle {
        config: serde_json::Value::Null,
        tensors: BTreeMap::new(),
    };
    let prefix = if media { "codec.sequence." } else { "" };
    let layers = if media { 1 } else { 2_u32 };
    let width = u32::try_from(WIDTH)?;
    let intermediate = if media { WIDTH } else { 128 };
    let mut fields = Vec::new();
    for (key, kind, value) in [
        ("block_count", 4_u32, layers),
        ("context_length", 4, 128),
        ("embedding_length", 4, width),
        ("feed_forward_length", 4, u32::try_from(intermediate)?),
        (
            "vocab_size",
            4,
            if media { 0 } else { u32::try_from(VOCAB)? },
        ),
        ("attention.head_count", 4, 1),
        ("attention.head_count_kv", 4, 1),
        ("rope.dimension_count", 4, width),
        ("rope.freq_base", 6, 10_000_f32.to_bits()),
        ("attention.layer_norm_rms_epsilon", 6, 1e-5_f32.to_bits()),
    ] {
        fields.push((format!("test.{prefix}{key}"), kind, value));
    }
    if media {
        for (key, value) in [
            ("audio.mel_bins", width),
            ("codec.codebook_count", 2),
            ("codec.codebook_size", 4),
            ("codec.fsq_dim", 2),
            ("codec.frame_stack", 2),
            ("codec.n_fft", 8),
            ("codec.hop_length", 2),
        ] {
            fields.push((format!("test.{key}"), 4, value));
        }
        bundle.tensor("codec.input_proj.weight", &[WIDTH, 4]);
        bundle.tensor("codec.output_proj.weight", &[10, WIDTH]);
    } else {
        bundle.tensor("token_embd.weight", &[VOCAB, WIDTH]);
    }
    bundle.tensor(&format!("{prefix}output_norm.weight"), &[WIDTH]);
    for index in 0..layers {
        let block = format!("{prefix}blk.{index}");
        for role in ["attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm"] {
            bundle.tensor(&format!("{block}.{role}.weight"), &[WIDTH]);
        }
        for role in ["attn_q", "attn_k", "attn_v", "attn_output"] {
            bundle.tensor(&format!("{block}.{role}.weight"), &[WIDTH, WIDTH]);
        }
        for role in ["ffn_gate", "ffn_up"] {
            bundle.tensor(&format!("{block}.{role}.weight"), &[intermediate, WIDTH]);
        }
        bundle.tensor(&format!("{block}.ffn_down.weight"), &[WIDTH, intermediate]);
    }
    encode(path, bundle, fields)
}

fn encode(path: &Path, bundle: Bundle, fields: Vec<(String, u32, u32)>) -> Result {
    let mut header = b"GGUF".to_vec();
    header.extend(3_u32.to_le_bytes());
    header.extend((bundle.tensors.len() as u64).to_le_bytes());
    header.extend((fields.len() as u64).to_le_bytes());
    for (name, kind, value) in fields {
        string(&mut header, &name);
        header.extend(kind.to_le_bytes());
        header.extend(value.to_le_bytes());
    }
    let mut data = Vec::new();
    for (name, (shape, values)) in bundle.tensors {
        string(&mut header, &name);
        header.extend(u32::try_from(shape.len())?.to_le_bytes());
        let q8 = shape == [WIDTH, 128];
        for dim in shape.into_iter().rev() {
            header.extend((dim as u64).to_le_bytes());
        }
        header.extend(if q8 { 8_u32 } else { 0 }.to_le_bytes());
        data.resize(data.len().next_multiple_of(32), 0);
        header.extend((data.len() as u64).to_le_bytes());
        if q8 {
            // Vary Q8_0 scales within each row so INT8 repacking changes the scores.
            let mut codes = (-127_i8..=127).cycle();
            for block in 0..values.len() / 32 {
                data.extend([0x1400_u16, 0x1000][block % 2].to_le_bytes());
                data.extend(codes.by_ref().take(32).flat_map(i8::to_le_bytes));
            }
        } else {
            data.extend(values.into_iter().flat_map(f32::to_le_bytes));
        }
    }
    header.resize(header.len().next_multiple_of(32), 0);
    let mut file = fs::File::create(path)?;
    file.write_all(&header)?;
    file.write_all(&data)?;
    Ok(())
}
