//! GGUF v3 encoding shared by the single-device and placed socket fixtures.

use crate::{
    Result,
    bundle::{Bundle, WIDTH},
};

fn string(data: &mut Vec<u8>, value: &str) {
    data.extend((value.len() as u64).to_le_bytes());
    data.extend(value.as_bytes());
}

fn role(mut name: String) -> String {
    for (source, target) in [
        ("model.embed_tokens", "token_embd"),
        ("model.embedding_norm", "output_norm"),
        ("model.layers", "blk"),
        ("operator_norm", "attn_norm"),
        ("feed_forward.w1", "ffn_gate"),
        ("feed_forward.w2", "ffn_down"),
        ("feed_forward.w3", "ffn_up"),
        ("self_attn.q_proj", "attn_q"),
        ("self_attn.k_proj", "attn_k"),
        ("self_attn.v_proj", "attn_v"),
        ("self_attn.out_proj", "attn_output"),
        ("self_attn.q_layernorm", "attn_q_norm"),
        ("self_attn.k_layernorm", "attn_k_norm"),
    ] {
        if name.contains(source) {
            name = name.replace(source, target);
        }
    }
    name
}

pub(super) fn encode(
    bundle: Bundle,
    fields: &[(impl AsRef<str>, u32, u32)],
) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut header = b"GGUF".to_vec();
    header.extend(3_u32.to_le_bytes());
    header.extend(u64::try_from(bundle.tensors.len())?.to_le_bytes());
    header.extend(u64::try_from(fields.len())?.to_le_bytes());
    for (key, kind, value) in fields {
        string(&mut header, &format!("arbitrary.{}", key.as_ref()));
        header.extend(kind.to_le_bytes());
        header.extend(value.to_le_bytes());
    }
    let mut data = Vec::new();
    for (name, (shape, values)) in bundle.tensors {
        string(&mut header, &role(name));
        // The widened FFN down projection and wide codec input each have one
        // complete INT8 group per row. All other matrices remain dense.
        let q8 = shape == [WIDTH, 128];
        header.extend(u32::try_from(shape.len())?.to_le_bytes());
        for dim in shape.into_iter().rev() {
            header.extend(u64::try_from(dim)?.to_le_bytes());
        }
        header.extend(if q8 { 8_u32 } else { 0 }.to_le_bytes());
        data.resize(data.len().next_multiple_of(32), 0);
        header.extend(u64::try_from(data.len())?.to_le_bytes());
        if q8 {
            let mut codes = (-127_i8..=127).cycle();
            for block in 0..values.len() / 32 {
                // Q8_0: an f16 scale (2^-10 or 2^-11) and 32 signed codes.
                let scale = if block % 2 == 0 { 0x1400_u16 } else { 0x1000 };
                data.extend(scale.to_le_bytes());
                data.extend(codes.by_ref().take(32).flat_map(i8::to_le_bytes));
            }
        } else {
            data.extend(values.into_iter().flat_map(f32::to_le_bytes));
        }
    }
    header.resize(header.len().next_multiple_of(32), 0);
    Ok((header, data))
}
