//! In-memory bundles with independently specified physical tensors.

use super::{BundleLoadTask, BundleOptions, BundleSource, ResidentModel};
use crate::LoaderLimits;
use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{CompletionPoll, InferenceCompletion, ResourceLimits, Result};
use serde_json::{Value, json};
use std::{cell::RefCell, collections::BTreeMap, rc::Rc};

mod synthesis;

pub(super) fn backend() -> Rc<RefCell<CpuBackend>> {
    Rc::new(RefCell::new(CpuBackend::new(
        31,
        ResourceLimits {
            max_allocation_bytes: 32 << 20,
            max_total_bytes: 128 << 20,
            max_pending_operations: 4096,
        },
    )))
}

pub(super) fn options() -> BundleOptions {
    BundleOptions {
        loader: LoaderLimits {
            max_asset_bytes: 128 << 20,
            max_header_bytes: 1 << 20,
            max_source_tensor_bytes: 32 << 20,
            max_retained_host_bytes: 128 << 20,
            max_tensor_name_bytes: 256,
            max_tensors: 4096,
            max_rank: 4,
        },
        max_tokens: 64,
        tokenizer_hash: [0; 32],
        execution: crate::SequenceExecutionOptions::default(),
    }
}

pub(super) fn load(source: BundleSource) -> Result<ResidentModel<CpuBackend>> {
    finish_load(BundleLoadTask::new(backend(), source, options())?)
}

pub(super) fn finish_load(
    mut task: BundleLoadTask<CpuBackend>,
) -> Result<ResidentModel<CpuBackend>> {
    for _ in 0..20_000 {
        if let CompletionPoll::Ready(result) = task.poll_step() {
            return result;
        }
    }
    panic!("bundle did not reach a terminal state");
}

#[derive(Clone)]
#[must_use]
pub(super) struct Fixture {
    pub config: Value,
    pub tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
}

impl Fixture {
    pub fn text() -> Self {
        Self::wide(4)
    }

    pub fn wide(width: usize) -> Self {
        let mut fixture = Self {
            config: Value::Null,
            tensors: BTreeMap::new(),
        };
        fixture.config = fixture.sequence("", width, false);
        fixture.config["vocab_size"] = json!(6);
        fixture.config["tie_word_embeddings"] = json!(true);
        fixture.tensor("model.embed_tokens.weight", &[6, width]);
        fixture
    }

    fn tensor(&mut self, name: &str, shape: &[usize]) {
        let len = shape.iter().product::<usize>();
        // The independent decoder is a physical copy of the root backbone. Its
        // namespace must not change the values in the shared-vs-separate PCM test.
        let role = name.strip_prefix("codec.sequence.").unwrap_or(name);
        let phase = role.bytes().map(usize::from).sum::<usize>();
        let values = (0..len)
            .map(|i| {
                let Ok(sample) = u8::try_from((i * 17 + phase) % 31) else {
                    unreachable!()
                };
                let value = (f32::from(sample) - 15.0) / 64.0;
                if name.contains("norm.weight") {
                    1.0 + value
                } else {
                    value
                }
            })
            .collect();
        assert!(
            self.tensors
                .insert(name.to_owned(), (shape.to_vec(), values))
                .is_none()
        );
    }

    fn linear(&mut self, name: &str, output: usize, input: usize) {
        self.tensor(&format!("{name}.weight"), &[output, input]);
        self.tensor(&format!("{name}.bias"), &[output]);
    }

    fn sequence(&mut self, prefix: &str, width: usize, hybrid: bool) -> Value {
        let mut config = json!({
            "hidden_size":width, "intermediate_size":width, "num_attention_heads":1,
            "num_key_value_heads":1, "num_hidden_layers":1, "layer_types":["full_attention"],
            "rope_theta":10000.0, "norm_eps":1e-5, "max_position_embeddings":64,
            "vocab_size":0, "tie_word_embeddings":false, "dtype":"float32"
        });
        self.tensor(&format!("{prefix}model.embedding_norm.weight"), &[width]);
        if hybrid {
            config["layer_types"] = json!(["conv", "full_attention"]);
            config["num_hidden_layers"] = json!(2);
            config["conv_width"] = json!(3);
            let conv = format!("{prefix}model.layers.0.conv");
            self.tensor(&format!("{conv}.conv.weight"), &[width, 1, 3]);
            self.tensor(&format!("{conv}.in_proj.weight"), &[3 * width, width]);
            self.tensor(&format!("{conv}.out_proj.weight"), &[width, width]);
        }
        for index in 0..=usize::from(hybrid) {
            let name = format!("{prefix}model.layers.{index}");
            for norm in ["operator_norm", "ffn_norm"] {
                self.tensor(&format!("{name}.{norm}.weight"), &[width]);
            }
            for linear in ["w1", "w2", "w3"] {
                self.tensor(
                    &format!("{name}.feed_forward.{linear}.weight"),
                    &[width, width],
                );
            }
        }
        let attn = format!("{prefix}model.layers.{}.self_attn", usize::from(hybrid));
        for norm in ["q_layernorm", "k_layernorm"] {
            self.tensor(&format!("{attn}.{norm}.weight"), &[width]);
        }
        for linear in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            self.tensor(&format!("{attn}.{linear}.weight"), &[width, width]);
        }
        config
    }

    pub fn classifier(mut self) -> Self {
        self.config["num_labels"] = json!(3);
        let width = self.tensors["model.embed_tokens.weight"].0[1];
        self.tensor("classification_head.weight", &[3, width]);
        self
    }

    pub fn pointer(mut self) -> Self {
        self.config["use_cache"] = json!(false);
        self.config["pointer_head"] =
            json!({"format":"minifield.joint-pointer/1", "projection_dim":2});
        for name in ["start_query", "start_key", "end_query", "end_key"] {
            self.tensor(&format!("pointer.{name}.weight"), &[2, 4]);
        }
        self
    }

    pub fn direct(mut self) -> Self {
        self.config["audio"] = json!({"mel_bins":4});
        self
    }

    pub fn streamed(mut self) -> Self {
        self.config["max_position_embeddings"] = json!(160);
        self.config["streamed_encoder"] = json!({
            "input_size":2, "mean_pool":2,
            "temporal_stem":[
                {"output_size":3, "kernel_size":3, "padding":1, "stride":1, "activation":"gelu"},
                {"output_size":4, "kernel_size":3, "padding":1, "stride":2, "activation":"gelu"}
            ],
            "projector":{"hidden_size":3, "normalization":"none", "activation":"relu"},
            "sequence":{
                "hidden_size":4, "intermediate_size":5, "block_auto_adjust_ff_dim":false,
                "num_attention_heads":1, "num_key_value_heads":1, "head_dim":4,
                "num_hidden_layers":1, "layer_types":["full_attention"],
                "max_position_embeddings":160, "dtype":"float32", "use_cache":true,
                "norm_eps":0.002, "block_norm_eps":0.003, "norm_style":"pre_norm", "qk_norm":false,
                "attention_visibility":"append", "position_embedding":"absolute",
                "normalization":"layer_norm", "attention_bias":["q","v","out"],
                "feed_forward_activation":"gelu", "feed_forward_bias":true
            }
        });
        self.linear("audio.temporal_stem.0", 3, 6);
        self.linear("audio.temporal_stem.1", 4, 9);
        self.tensor("audio.position.weight", &[160, 4]);
        // Opposing slopes expose pooling before the rectifier.
        self.tensors.insert(
            "audio.projector.linear1.weight".into(),
            (
                vec![3, 4],
                vec![0.7, -0.4, 0., 0., -0.7, 0.4, 0., 0., 0., 0.5, 0.2, -0.3],
            ),
        );
        self.tensor("audio.projector.linear1.bias", &[3]);
        self.linear("audio.projector.linear2", 4, 3);
        let layer = "audio.sequence.model.layers.0";
        for norm in ["operator_norm", "ffn_norm"] {
            for suffix in ["weight", "bias"] {
                self.tensor(&format!("{layer}.{norm}.{suffix}"), &[4]);
            }
        }
        for suffix in ["weight", "bias"] {
            self.tensor(
                &format!("audio.sequence.model.embedding_norm.{suffix}"),
                &[4],
            );
        }
        for role in ["q", "v", "out"] {
            self.linear(&format!("{layer}.self_attn.{role}_proj"), 4, 4);
        }
        // Zero keys give a closed-form attention result over all visible values.
        self.tensors.insert(
            format!("{layer}.self_attn.k_proj.weight"),
            (vec![4, 4], vec![0.; 16]),
        );
        self.linear(&format!("{layer}.feed_forward.w1"), 5, 4);
        self.linear(&format!("{layer}.feed_forward.w2"), 4, 5);
        self
    }

    pub fn conditioned(mut self) -> Self {
        let mut encoder = self.sequence("audio.sequence.", 6, false);
        encoder["use_cache"] = json!(false);
        encoder["expanded_block"] = json!({
            "kernel_size":3, "batch_norm_eps":1e-5, "ffn_residual_scale":0.5
        });
        self.config["audio"] = json!({"mel_bins":6, "sequence":encoder});
        self.config["cross_attention"] = json!({"source_width":6,"num_key_value_heads":1});
        self.tensor("model.memory_proj.weight", &[4, 6]);
        for name in ["cross_norm", "cross_attn.q_norm", "cross_attn.k_norm"] {
            self.tensor(&format!("model.layers.0.{name}.weight"), &[4]);
        }
        for name in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            self.tensor(&format!("model.layers.0.cross_attn.{name}.weight"), &[4, 4]);
        }
        let stem = "audio.sequence.model.layers.0";
        for name in [
            "leading_norm.weight",
            "conv_norm.weight",
            "self_attn.out_proj.bias",
        ] {
            self.tensor(&format!("{stem}.{name}"), &[6]);
        }
        for matrix in ["w1", "w2", "w3"] {
            self.linear(&format!("{stem}.leading_ffn.{matrix}"), 6, 6);
            self.tensor(&format!("{stem}.feed_forward.{matrix}.bias"), &[6]);
        }
        self.linear(&format!("{stem}.conv.in_proj"), 12, 6);
        self.linear(&format!("{stem}.conv.out_proj"), 6, 6);
        self.tensor(&format!("{stem}.conv.conv.weight"), &[6, 1, 3]);
        self.tensors.insert(
            format!("{stem}.conv.parameters"),
            (vec![5, 6], vec![1.; 30]),
        );
        self
    }

    pub fn audio(mut self) -> Self {
        let sequence = self.sequence("audio.sequence.", 4, true);
        self.config["audio"] = json!({
            "mel_bins":3, "downsampler":{"stem_channels":2, "output_size":4},
            "sequence":sequence, "projector":{"hidden_size":5,"norm_eps":1e-5}
        });
        for conv in ["conv_in", "conv_mid", "conv_end"] {
            self.tensor(&format!("audio.downsampler.{conv}.weight"), &[2, 1, 3, 3]);
            self.tensor(&format!("audio.downsampler.{conv}.bias"), &[2]);
        }
        for lin in ["lin_mid", "lin_end"] {
            self.linear(&format!("audio.downsampler.{lin}"), 2, 2);
        }
        self.linear("audio.downsampler.lin_out", 4, 2);
        self.tensor("audio.projector.norm.weight", &[4]);
        self.tensor("audio.projector.norm.bias", &[4]);
        self.linear("audio.projector.linear1", 5, 4);
        self.linear("audio.projector.linear2", 4, 5);
        self
    }

    pub fn codec(mut self) -> Self {
        self.config["codec"] = json!({
            "codebook_count":2,"codebook_size":4,"fsq_dim":2,"frame_stack":2,
            "n_fft":8,"hop_length":2,"sample_rate":8000
        });
        let width = self.tensors["model.embed_tokens.weight"].0[1];
        self.tensor("codec.input_proj.weight", &[width, 4]);
        self.tensor("codec.output_proj.weight", &[10, width]);
        self
    }

    pub fn separate_decoder(mut self) -> Self {
        let sequence = self.sequence("codec.sequence.", 4, false);
        self.config["codec"]["sequence"] = sequence;
        self
    }

    pub fn predictor(self) -> Self {
        self.predictor_width(4)
    }

    pub fn predictor_width(mut self, width: usize) -> Self {
        let mut sequence = self.sequence("predictor.sequence.", width, false);
        sequence["use_cache"] = json!(false);
        self.config["predictor"] = json!({
            "codebook_count":2,"vocab_size":5,"eos_code":4,
            "reveal_schedule":[1,1], "sequence":sequence
        });
        let root = self.tensors["model.embed_tokens.weight"].0[1];
        self.linear("predictor.proj_in", 2 * width, root);
        self.tensor("predictor.mask_embd.weight", &[1, width]);
        self.tensor("predictor.head_norm.weight", &[2, width]);
        for book in 0..2 {
            let table = format!("predictor.codebook_embds.{book}.weight");
            self.tensor(&table, &[5, width]);
            // Opposite candidate pairs guarantee a nonnegative best score; EOS is zero.
            if let Some((_, values)) = self.tensors.get_mut(&table) {
                for i in 0..2 * width {
                    values[i + 2 * width] = -values[i];
                }
                values[4 * width..].fill(0.0);
            }
            self.tensor(&format!("predictor.out_embds.{book}.weight"), &[5, root]);
        }
        self
    }

    pub fn source(self) -> BundleSource {
        self.safe(&[])
    }

    pub fn safe(self, packed: &[(&str, &str)]) -> BundleSource {
        let mut header = json!({});
        if !packed.is_empty() {
            let schemes: BTreeMap<_, _> = packed.iter().copied().collect();
            header["__metadata__"] = json!({"format":"minifield.mixed.v1", "tensor_quantization":json!(schemes).to_string()});
        }
        let mut payload = Vec::new();
        for (name, (shape, data)) in self.tensors {
            assert_eq!(shape.iter().product::<usize>(), data.len());
            let start = payload.len();
            if let Some((_, scheme)) = packed.iter().find(|entry| entry.0 == name) {
                let per_byte = match *scheme {
                    "ternary-v1" => 4,
                    "nf4-v1" => 2,
                    "int8-v1" => 1,
                    _ => panic!("unknown packed test scheme"),
                };
                let scale = if *scheme == "int8-v1" {
                    // The synthetic coefficient grid is exactly representable
                    // with signed codes and a common F16 scale of 1/64.
                    payload.extend(data.iter().map(|&value| {
                        #[allow(clippy::cast_possible_truncation)]
                        let code = (value * 64.0) as i8;
                        if value != 0.0 {
                            assert_eq!((f32::from(code) / 64.0).to_bits(), value.to_bits());
                        }
                        code.to_le_bytes()[0]
                    }));
                    0x2400_u16
                } else {
                    payload.resize(start + data.len() / per_byte, 0x11);
                    0x2000_u16
                };
                let mid = payload.len();
                header[format!("{name}.codes")] = json!({"dtype":"U8", "shape":[shape[0],shape[1]/per_byte], "data_offsets":[start,mid]});
                for _ in 0..data.len() / 128 {
                    payload.extend(scale.to_le_bytes());
                }
                header[format!("{name}.scales")] = json!({"dtype":"F16", "shape":[shape[0],shape[1]/128], "data_offsets":[mid,payload.len()]});
            } else if matches!(self.config["dtype"].as_str(), Some("float16" | "bfloat16")) {
                let half = self.config["dtype"] == "float16";
                let dtype = if half { "F16" } else { "BF16" };
                for value in data {
                    // The fixture uses small multiples of 1/64, exactly
                    // representable and normal in both formats except zero.
                    let bits = value.to_bits();
                    let encoded = if half && value != 0.0 {
                        ((bits >> 16) & 0x8000) | (((bits & 0x7fff_ffff) >> 13) - (112 << 10))
                    } else {
                        bits >> 16
                    };
                    let Ok(word) = u16::try_from(encoded) else {
                        unreachable!()
                    };
                    payload.extend(word.to_le_bytes());
                }
                header[name] =
                    json!({"dtype":dtype, "shape":shape, "data_offsets":[start,payload.len()]});
            } else {
                payload.extend(data.into_iter().flat_map(f32::to_le_bytes));
                header[name] =
                    json!({"dtype":"F32", "shape":shape, "data_offsets":[start,payload.len()]});
            }
        }
        let header = header.to_string();
        let mut weights = (header.len() as u64).to_le_bytes().to_vec();
        weights.extend(header.as_bytes());
        weights.extend(payload);
        BundleSource::Safetensors {
            config: self.config.to_string().into_bytes(),
            weights,
        }
    }
}
