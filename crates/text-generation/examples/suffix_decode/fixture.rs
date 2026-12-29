use crate::measure::Result;
use minifield_executor_core::session::BundleSource;
use serde_json::{Value, json};

pub const PIECES: [&str; 18] = [
    "{", "\"id\"", ":1", ",\"name", "\":\"", "alpha", "\",", "\"ok", "\":", "true", ",\"tags",
    "\":[", "2", ",3", ",4", "]", "}", "\n",
];

pub fn cycle(records: usize) -> Vec<u32> {
    (0..18).cycle().take(records * PIECES.len()).collect()
}

pub fn validate(ids: &[u32]) -> Result<()> {
    let mut text = String::new();
    for &id in ids {
        text.push_str(PIECES.get(id as usize).ok_or("unmapped output")?);
    }
    if ids.is_empty()
        || !ids.len().is_multiple_of(PIECES.len())
        || !text.ends_with('\n')
        || text.lines().count() != ids.len() / PIECES.len()
    {
        return Err("incomplete record stream".into());
    }
    for line in text.lines() {
        if serde_json::from_str::<Value>(line)?
            != json!({"id":1,"name":"alpha","ok":true,"tags":[2,3,4]})
        {
            return Err("unexpected JSON output".into());
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub struct Model {
    pub format: &'static str,
    pub hidden: usize,
    pub dim: usize,
    pub heads: usize,
    pub vocab: usize,
    pub window: usize,
    pub width: usize,
    pub tied: bool,
    pub sandwich: bool,
    pub close_scores: bool,
}
impl Default for Model {
    fn default() -> Self {
        Self {
            format: "f32",
            hidden: 128,
            dim: 64,
            heads: 2,
            vocab: 37,
            window: 0,
            width: 3,
            tied: false,
            sandwich: false,
            close_scores: false,
        }
    }
}

struct Tensor {
    name: String,
    shape: Vec<usize>,
    values: Vec<f32>,
    scale: u16,
}

impl Model {
    pub fn source(self) -> Result<BundleSource> {
        let h = self.hidden;
        let q = self.heads * self.dim;
        let kv = q / 2;
        let gguf = self.format.starts_with("gguf");
        let layers = if gguf { 1 } else { 2 };
        let mut tensors = Vec::new();
        let mut add = |role: &str, shape: Vec<usize>, scale: u16| {
            // Exact binary powers keep the same construction in every source precision.
            let factor = f32::from_bits((u32::from(scale >> 10) + 112) << 23);
            let mut values = vec![factor; shape.iter().product()];
            if shape.len() > 1 {
                let salt = tensors.len() + 7;
                for (i, v) in values.iter_mut().enumerate() {
                    let r = i / h;
                    let c = i % h;
                    let sign = match role {
                        "model.embed_tokens" => i8::from(c == r),
                        "lm_head" => i8::from(r < 18 && (c + 1) % 18 == r && c < 18),
                        _ => match (i * 31 + i / 7 * 13 + salt * 17 + i / 53) % 11 {
                            0..=3 => -1,
                            4..=6 => 0,
                            _ => 1,
                        },
                    };
                    *v *= f32::from(sign);
                }
                if self.close_scores && role == "lm_head" {
                    // Duplicate the winner of each transition, alternating exact
                    // ties and a single representable weight step below it.
                    for row in 0usize..18 {
                        let index = (18 + row) * h + (row + 17) % 18;
                        values[index] = if row.is_multiple_of(2) {
                            1.
                        } else {
                            1.0f32.next_down()
                        };
                    }
                }
            }
            tensors.push(Tensor {
                name: format!("{role}.weight"),
                shape,
                values,
                scale,
            });
        };
        add("model.embed_tokens", vec![self.vocab, h], 0x3c00);
        if !self.tied {
            add("lm_head", vec![self.vocab, h], 0x3c00);
        }
        add("model.embedding_norm", vec![h], 0x3c00);
        for i in 0..layers {
            let mut layer = |role: &str, shape: Vec<usize>, scale| {
                add(&format!("model.layers.{i}.{role}"), shape, scale);
            };
            for role in ["operator_norm", "ffn_norm"] {
                layer(role, vec![h], 0x3c00);
            }
            if self.sandwich {
                for role in ["post_operator_norm", "post_ffn_norm"] {
                    layer(role, vec![h], 0x2000);
                }
            }
            for role in ["feed_forward.w1", "feed_forward.w2", "feed_forward.w3"] {
                layer(role, vec![h, h], 0x1800);
            }
            if i == 0 {
                for role in ["self_attn.q_layernorm", "self_attn.k_layernorm"] {
                    layer(role, vec![self.dim], 0x3c00);
                }
                for (role, n, k) in [
                    ("q_proj", q, h),
                    ("k_proj", kv, h),
                    ("v_proj", kv, h),
                    ("out_proj", h, q),
                ] {
                    layer(&format!("self_attn.{role}"), vec![n, k], 0x1800);
                }
                if !gguf {
                    layer("self_attn.gate_proj", vec![self.heads, h], 0x1800);
                }
            } else {
                layer("conv.in_proj", vec![3 * h, h], 0x2000);
                layer("conv.conv", vec![h, 1, self.width], 0x3400);
                layer("conv.out_proj", vec![h, h], 0x2000);
            }
        }
        if gguf {
            return self.gguf(tensors);
        }
        let config = json!({"hidden_size":h,"intermediate_size":h,"block_auto_adjust_ff_dim":false,
            "num_hidden_layers":2,"layer_types":[if self.window==0 {"full_attention"}else{"sliding_attention"},"conv"],
            "sliding_window":self.window.max(1),"conv_width":self.width,"num_attention_heads":self.heads,
            "num_key_value_heads":self.heads/2,"head_dim":self.dim,"rope_theta":10000,"rope_dim":self.dim/2,
            "norm_eps":0.00001,"attention_gate":true,"use_sandwich_norm":self.sandwich,
            "tie_word_embeddings":self.tied,"vocab_size":self.vocab,"max_position_embeddings":512,
            "dtype": match self.format {"f16"=>"float16","bf16"=>"bfloat16",_=>"float32"}});
        Ok(BundleSource::Safetensors {
            config: serde_json::to_vec(&config)?,
            weights: safe(tensors, self.format)?,
        })
    }
}

fn safe(tensors: Vec<Tensor>, format: &str) -> Result<Vec<u8>> {
    let mut header = json!({});
    let mut roles = json!({});
    let mut data = Vec::new();
    for Tensor {
        name,
        shape,
        values,
        scale,
    } in tensors
    {
        let start = data.len();
        let storage = match format {
            "mixed" if name.contains("w1.") => "int8",
            "mixed" if name.contains("w3.") => "ternary",
            "mixed" => "nf4",
            f => f,
        };
        if let [n, k] = shape[..]
            && k.is_multiple_of(128)
            && matches!(storage, "nf4" | "int8" | "ternary")
        {
            roles[&name] = json!(format!("{storage}-v1"));
            let per = match storage {
                "ternary" => 4,
                "nf4" => 2,
                _ => 1,
            };
            for block in values.chunks_exact(per) {
                let mut byte = 0;
                for (j, &v) in block.iter().enumerate() {
                    let codes = match storage {
                        "ternary" => [0, 1, 2],
                        "nf4" => [0, 7, 15],
                        _ => [255, 0, 1],
                    };
                    byte |= codes[if v < 0. {
                        0
                    } else if v > 0. {
                        2
                    } else {
                        1
                    }] << (8 * j / per);
                }
                data.push(byte);
            }
            let mid = data.len();
            header[format!("{name}.codes")] =
                json!({"dtype":"U8","shape":[n,k/per],"data_offsets":[start,mid]});
            for _ in 0..n * k / 128 {
                data.extend(scale.to_le_bytes());
            }
            header[format!("{name}.scales")] =
                json!({"dtype":"F16","shape":[n,k/128],"data_offsets":[mid,data.len()]});
        } else {
            for v in values {
                match format {
                    "f16" => data.extend(
                        (if v == 0. {
                            0
                        } else if v < 0. {
                            scale | 0x8000
                        } else {
                            scale
                        })
                        .to_le_bytes(),
                    ),
                    "bf16" => data.extend(&v.to_le_bytes()[2..]),
                    _ => data.extend(v.to_le_bytes()),
                }
            }
            let dtype = match format {
                "f16" => "F16",
                "bf16" => "BF16",
                _ => "F32",
            };
            header[name] = json!({"dtype":dtype,"shape":shape,"data_offsets":[start,data.len()]});
        }
    }
    if roles != json!({}) {
        header["__metadata__"] =
            json!({"format":"minifield.mixed.v1","tensor_quantization":roles.to_string()});
    }
    let bytes = serde_json::to_vec(&header)?;
    let mut file = (bytes.len() as u64).to_le_bytes().to_vec();
    file.extend(bytes);
    file.extend(data);
    Ok(file)
}

fn string(file: &mut Vec<u8>, s: &str) {
    file.extend((s.len() as u64).to_le_bytes());
    file.extend(s.as_bytes());
}
impl Model {
    fn gguf(self, tensors: Vec<Tensor>) -> Result<BundleSource> {
        let mut file = b"GGUF".to_vec();
        file.extend(3u32.to_le_bytes());
        file.extend((tensors.len() as u64).to_le_bytes());
        let fields = [
            ("block_count", 1),
            ("embedding_length", self.hidden),
            ("context_length", 512),
            ("feed_forward_length", self.hidden),
            ("attention.head_count", self.heads),
            ("attention.head_count_kv", self.heads / 2),
            ("rope.dimension_count", self.dim),
            ("vocab_size", self.vocab),
        ];
        file.extend((fields.len() as u64 + 2).to_le_bytes());
        for (key, n) in fields {
            string(&mut file, &format!("fixture.{key}"));
            file.extend(4u32.to_le_bytes());
            file.extend(u32::try_from(n)?.to_le_bytes());
        }
        for (key, v) in [
            ("rope.freq_base", 10000f32),
            ("attention.layer_norm_rms_epsilon", 1e-5),
        ] {
            string(&mut file, &format!("fixture.{key}"));
            file.extend(6u32.to_le_bytes());
            file.extend(v.to_le_bytes());
        }
        let mut data = Vec::new();
        for Tensor {
            mut name,
            shape,
            values,
            scale,
        } in tensors
        {
            for (src, dst) in [
                ("model.embed_tokens", "token_embd"),
                ("model.embedding_norm", "output_norm"),
                ("lm_head", "output"),
                ("model.layers.0.", "blk.0."),
                ("operator_norm", "attn_norm"),
                ("self_attn.q_layernorm", "attn_q_norm"),
                ("self_attn.k_layernorm", "attn_k_norm"),
                ("self_attn.q_proj", "attn_q"),
                ("self_attn.k_proj", "attn_k"),
                ("self_attn.v_proj", "attn_v"),
                ("self_attn.out_proj", "attn_output"),
                ("feed_forward.w1", "ffn_gate"),
                ("feed_forward.w2", "ffn_down"),
                ("feed_forward.w3", "ffn_up"),
            ] {
                name = name.replace(src, dst);
            }
            string(&mut file, &name);
            file.extend(u32::try_from(shape.len())?.to_le_bytes());
            for &d in shape.iter().rev() {
                file.extend((d as u64).to_le_bytes());
            }
            let quant = self.format.contains("q8") && shape.len() == 2;
            file.extend(if quant { 8u32 } else { 0 }.to_le_bytes());
            data.resize(data.len().next_multiple_of(32), 0);
            file.extend((data.len() as u64).to_le_bytes());
            if quant {
                for group in values.chunks_exact(32) {
                    data.extend(scale.to_le_bytes());
                    data.extend(
                        group
                            .iter()
                            .map(|&x| if x < 0. { 255u8 } else { u8::from(x > 0.) }),
                    );
                }
            } else {
                data.extend(values.into_iter().flat_map(f32::to_le_bytes));
            }
        }
        file.resize(file.len().next_multiple_of(32), 0);
        file.extend(data);
        Ok(BundleSource::Gguf {
            bytes: file,
            repack_int8: self.format.ends_with("repack"),
        })
    }
}
