//! Synthetic sequence assets shared by CUDA qualification targets.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::similar_names
)]

use minifield_engine_api::{CompletionPoll, EncoderOps, InferenceCompletion};
use minifield_executor_core::{
    LoaderLimits, ModelWeightPlan, SequenceExecutionOptions, StorageDType, WeightFormat,
    parse_sequence_config,
    session::{BundleLoadTask, BundleOptions, BundleSource, ResidentModel},
};
use serde_json::json;
use std::{
    cell::RefCell,
    rc::Rc,
    time::{Duration, Instant},
};

pub fn finish<C: InferenceCompletion>(mut task: C) -> C::Output {
    let start = Instant::now();
    loop {
        assert!(
            start.elapsed() < Duration::from_secs(120),
            "completion timeout"
        );
        if let CompletionPoll::Ready(result) = task.poll_step() {
            return result.expect("completion failed");
        }
        std::thread::yield_now();
    }
}

pub struct Assets {
    config: Vec<u8>,
    weights: Vec<u8>,
}
impl Assets {
    pub fn new(h: usize, ff: usize, layers: &[&str]) -> Self {
        let config = json!({
            "hidden_size":h,"intermediate_size":ff,"num_attention_heads":h/64,
            "num_key_value_heads":h/128,"conv_L_cache":3,"vocab_size":128,
            "num_hidden_layers":layers.len(),"layer_types":layers,"rope_theta":10000.,
            "norm_eps":1e-5,"block_norm_eps":1e-5,"dtype":"float32",
            "tie_word_embeddings":false,"max_position_embeddings":4096
        })
        .to_string()
        .into_bytes();
        Self::build(h, config, WeightFormat::Int8V1, None)
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn build(
        h: usize,
        config: Vec<u8>,
        format: WeightFormat,
        uniform_head: Option<f32>,
    ) -> Self {
        let mut overrides = std::collections::HashMap::new();
        let metadata = match format {
            WeightFormat::Dense => json!({"format":"pt"}),
            WeightFormat::Nf4V1 => json!({"format":"minifield.nf4.v1"}),
            WeightFormat::TernaryV1 => json!({"format":"minifield.ternary.v1"}),
            WeightFormat::Int8V1 => {
                json!({"format":"minifield.int8.v1","group_size":"128","code_order":"little-endian-byte-sequential"})
            }
            WeightFormat::MixedV1 => {
                overrides.insert("lm_head.weight".to_owned(), WeightFormat::Int8V1);
                json!({"format":"minifield.mixed.v1","tensor_quantization":json!({"lm_head.weight":"int8-v1"}).to_string()})
            }
        };
        let plan = ModelWeightPlan::from_config_with_quantization(
            parse_sequence_config(&config).expect("config"),
            format,
            &overrides,
        )
        .expect("matrix plan");
        let mut header = json!({"__metadata__":metadata});
        let mut bytes = vec![];
        for (salt, req) in plan.generic_plan().requirements.iter().enumerate() {
            if req.tied_to_role.is_some() {
                continue;
            }
            let shape: Vec<_> = (0..req.source_shape.rank())
                .map(|i| req.source_shape.dim(usize::from(i)).expect("dimension") as usize)
                .collect();
            let count = shape.iter().product::<usize>();
            let start = bytes.len();
            let embedding = req.role.starts_with("token_embedding");
            let head = req.role.starts_with("untied_lm_head");
            let positive = |i: usize| {
                let row = (i / h + 128 - usize::from(head)) % 128;
                (row & (i % h)).count_ones() % 2 == 0
            };
            let dtype = match req.storage_dtype {
                StorageDType::U8 => {
                    let lanes = match format {
                        WeightFormat::TernaryV1 => 4,
                        WeightFormat::Nf4V1 => 2,
                        _ => 1,
                    };
                    for i in 0..count {
                        // A shifted orthogonal sign table gives greedy transitions a wide margin.
                        let v = if embedding || head {
                            if positive(i) { 31_i8 } else { -31 }
                        } else {
                            let mut z =
                                (i as u32).wrapping_add((salt as u32).wrapping_mul(0x9e37_79b9));
                            z = (z ^ (z >> 16)).wrapping_mul(0x7feb_352d);
                            z = (z ^ (z >> 15)).wrapping_mul(0x846c_a68b);
                            ((z ^ (z >> 16)) % 31) as i8 - 15
                        };
                        let code = if lanes == 1 {
                            v.to_ne_bytes()[0]
                        } else {
                            (0..lanes).fold(0_u8, |bits, lane| {
                                let sign = if embedding || head {
                                    positive(i * lanes + lane)
                                } else {
                                    (v as u8) & (1 << lane) != 0
                                };
                                let value = if lanes == 4 { 2 } else { 15 };
                                bits | ((value * u8::from(sign)) << (lane * 8 / lanes))
                            })
                        };
                        bytes.push(code);
                    }
                    "U8"
                }
                StorageDType::F16 => {
                    for i in 0..count {
                        // Keep the token identity visible across sandwich-normalized branches.
                        let base = if embedding && format == WeightFormat::TernaryV1 {
                            0x4800_u16
                        } else if embedding {
                            0x2400
                        } else if head {
                            0x0400
                        } else {
                            0x0c00
                        };
                        bytes.extend((base + ((i + salt) % 4) as u16 * 64).to_le_bytes());
                    }
                    "F16"
                }
                StorageDType::F32 => {
                    for i in 0..count {
                        let v = if req.tensor_name.contains("norm") {
                            1. + (i % 7) as f32 / 128.
                        } else if embedding || head {
                            let sign = if positive(i) { 1. } else { -1. };
                            if embedding {
                                16. * sign
                            } else {
                                uniform_head.unwrap_or(sign / 256.)
                            }
                        } else {
                            ((i % 11) as f32 - 5.)
                                / if format == WeightFormat::Int8V1 {
                                    32.
                                } else {
                                    1024.
                                }
                        };
                        bytes.extend(v.to_le_bytes());
                    }
                    "F32"
                }
                StorageDType::BF16 => panic!("unexpected fixture storage"),
            };
            header[&req.tensor_name] =
                json!({"dtype":dtype,"shape":shape,"data_offsets":[start,bytes.len()]});
        }
        let header = header.to_string();
        let mut weights = (header.len() as u64).to_le_bytes().to_vec();
        weights.extend(header.as_bytes());
        weights.extend(bytes);
        Self { config, weights }
    }
    pub fn load<B: EncoderOps + 'static>(
        &self,
        backend: Rc<RefCell<B>>,
        capacity: u64,
    ) -> ResidentModel<B> {
        self.load_with_kv(
            backend,
            capacity,
            minifield_engine_api::KvOptions::default(),
        )
    }

    pub fn load_with_kv<B: EncoderOps + 'static>(
        &self,
        backend: Rc<RefCell<B>>,
        capacity: u64,
        kv: minifield_engine_api::KvOptions,
    ) -> ResidentModel<B> {
        let options = BundleOptions {
            loader: LoaderLimits {
                max_asset_bytes: 256 << 20,
                max_header_bytes: 1 << 20,
                max_source_tensor_bytes: 64 << 20,
                max_retained_host_bytes: 512 << 20,
                max_tensor_name_bytes: 256,
                max_tensors: 4096,
                max_rank: 4,
            },
            max_tokens: capacity,
            tokenizer_hash: [0; 32],
            execution: SequenceExecutionOptions::default(),
        };
        let source = BundleSource::Safetensors {
            config: self.config.clone(),
            weights: self.weights.clone(),
        };
        finish(BundleLoadTask::new_with_kv_options(backend, source, options, kv).expect("bundle"))
    }
}
