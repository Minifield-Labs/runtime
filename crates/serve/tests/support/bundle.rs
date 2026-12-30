use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, io::Write, path::Path};

pub const WIDTH: usize = 16;
pub const VOCAB: usize = 16;
pub const CONTEXT: u64 = 64;

pub struct Bundle {
    pub config: Value,
    pub tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
}

impl Bundle {
    pub fn new(hybrid: bool, tokens: bool) -> Self {
        Self::with_ffn(hybrid, tokens, WIDTH)
    }

    pub fn with_ffn(hybrid: bool, tokens: bool, intermediate: usize) -> Self {
        let mut bundle = Self {
            config: Value::Null,
            tensors: BTreeMap::new(),
        };
        bundle.config = bundle.tower("", hybrid, intermediate);
        if tokens {
            bundle.config["vocab_size"] = json!(VOCAB);
            bundle.config["tie_word_embeddings"] = json!(true);
            bundle.tensor("model.embed_tokens.weight", &[VOCAB, WIDTH]);
        }
        bundle
    }

    pub fn tensor(&mut self, name: &str, shape: &[usize]) {
        // Different, reproducible dense coefficients for every role and row. Norms stay near one.
        let mut state = name
            .bytes()
            .fold(7_u32, |s, x| s.wrapping_mul(31).wrapping_add(u32::from(x)));
        let base = if name.ends_with("norm.weight") {
            1.0
        } else {
            0.0
        };
        let values = (0..shape.iter().product::<usize>())
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                base + (f32::from(state.to_be_bytes()[0]) - 127.5) / 1024.0
            })
            .collect();
        assert!(
            self.tensors
                .insert(name.to_owned(), (shape.to_vec(), values))
                .is_none()
        );
    }

    pub fn tower(&mut self, prefix: &str, hybrid: bool, intermediate: usize) -> Value {
        let mut config = json!({
            "hidden_size":WIDTH,"intermediate_size":intermediate,"block_auto_adjust_ff_dim":false,
            "layer_types":["full_attention"],"num_hidden_layers":1,
            "num_attention_heads":1,"num_key_value_heads":1,"head_dim":WIDTH,
            "norm_eps":1e-5,"rope_theta":10000.0,"max_position_embeddings":CONTEXT,
            "tie_word_embeddings":false,"vocab_size":0,"dtype":"float32"
        });
        self.tensor(&format!("{prefix}model.embedding_norm.weight"), &[WIDTH]);
        if hybrid {
            config["layer_types"] = json!(["conv", "sliding_attention"]);
            config["num_hidden_layers"] = json!(2);
            config["conv_width"] = json!(3);
            config["sliding_window"] = json!(4);
            let stem = format!("{prefix}model.layers.0.conv");
            self.tensor(&format!("{stem}.in_proj.weight"), &[3 * WIDTH, WIDTH]);
            self.tensor(&format!("{stem}.conv.weight"), &[WIDTH, 1, 3]);
            self.tensor(&format!("{stem}.out_proj.weight"), &[WIDTH, WIDTH]);
        }
        let last = usize::from(hybrid);
        for layer in 0..=last {
            self.feed_forward(prefix, layer, intermediate);
        }
        self.attention(prefix, last);
        config
    }

    pub(super) fn feed_forward(&mut self, prefix: &str, layer: usize, intermediate: usize) {
        let stem = format!("{prefix}model.layers.{layer}");
        for role in ["operator_norm", "ffn_norm"] {
            self.tensor(&format!("{stem}.{role}.weight"), &[WIDTH]);
        }
        for (role, shape) in [
            ("w1", [intermediate, WIDTH]),
            ("w2", [WIDTH, intermediate]),
            ("w3", [intermediate, WIDTH]),
        ] {
            self.tensor(&format!("{stem}.feed_forward.{role}.weight"), &shape);
        }
    }

    pub(super) fn attention(&mut self, prefix: &str, layer: usize) {
        let stem = format!("{prefix}model.layers.{layer}.self_attn");
        for role in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            self.tensor(&format!("{stem}.{role}.weight"), &[WIDTH, WIDTH]);
        }
        for role in ["q_layernorm", "k_layernorm"] {
            self.tensor(&format!("{stem}.{role}.weight"), &[WIDTH]);
        }
    }

    pub fn save(&self, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
        fs::create_dir(path)?;
        fs::write(path.join("config.json"), serde_json::to_vec(&self.config)?)?;
        self.save_weights(path, None)
    }

    pub fn save_weights(
        &self,
        path: &Path,
        bf16: Option<&str>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut header = json!({});
        if let Some(name) = bf16 {
            header["__metadata__"] = json!({
                "format":"minifield.mixed.v1",
                "tensor_quantization":json!({(name):"bf16"}).to_string()
            });
        }
        let mut data = Vec::new();
        for (name, (shape, values)) in &self.tensors {
            let start = data.len();
            let dtype = if bf16 == Some(name.as_str()) {
                for value in values {
                    let [a, b, lo, hi] = value.to_le_bytes();
                    assert_eq!([a, b], [0, 0], "fixture must be exactly representable");
                    data.extend([lo, hi]);
                }
                "BF16"
            } else {
                data.extend(values.iter().copied().flat_map(f32::to_le_bytes));
                "F32"
            };
            header[name] = json!({"dtype":dtype, "shape":shape, "data_offsets":[start,data.len()]});
        }
        let mut header = serde_json::to_vec(&header)?;
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut file = fs::File::create(path.join("model.safetensors"))?;
        file.write_all(&u64::try_from(header.len())?.to_le_bytes())?;
        file.write_all(&header)?;
        file.write_all(&data)?;
        Ok(())
    }
}
