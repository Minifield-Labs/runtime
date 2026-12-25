//! Safetensors shard parser and native INT8 `minifield.turn-compressed/1` loader.
//!
//! Filesystem-free: callers supply raw shard bytes (e.g. from disk or memory),
//! keeping `minifield-executor-core` portable to WASM and embedded hosts.

use super::{
    AudioDownsamplerWeights, AudioEncoderConfig, AudioEncoderWeights, AudioProjectorConfig,
    AudioProjectorWeights, Lfm3AttnWeights, Lfm3BackboneConfig, Lfm3BackboneWeights,
    Lfm3ConvWeights, Lfm3FfnWeights, Lfm3LayerKind, Lfm3LayerOpWeights, Lfm3LayerWeights,
    LinearWeight, TurnDetectorWeights, bf16_bytes_to_f32,
};
use minifield_engine_api::{AllocationClass, ExecutorError, InferenceOps, Result, Shape, TokenIds};
use serde_json::Value;
use std::collections::BTreeMap;

/// Parsed tensor entry from a single safetensors shard.
#[derive(Clone, Debug)]
pub struct RawSafetensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub data: Vec<u8>,
}

/// Parse one standard safetensors binary shard into owned raw tensors.
pub fn parse_safetensors_shard(bytes: &[u8]) -> Result<Vec<RawSafetensor>> {
    if bytes.len() < 8 {
        return Err(ExecutorError::InvalidLayout(
            "safetensors shard shorter than 8-byte header length",
        ));
    }
    let header_len = usize::try_from(u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]))
    .map_err(|_| ExecutorError::Overflow("safetensors header length exceeds usize"))?;
    let data_base = 8_usize
        .checked_add(header_len)
        .ok_or(ExecutorError::Overflow(
            "safetensors header offset overflows",
        ))?;
    if data_base > bytes.len() {
        return Err(ExecutorError::InvalidLayout(
            "safetensors header exceeds shard length",
        ));
    }
    let header: Value = serde_json::from_slice(&bytes[8..data_base])
        .map_err(|_| ExecutorError::InvalidLayout("safetensors header is not valid JSON"))?;
    let obj = header.as_object().ok_or(ExecutorError::InvalidLayout(
        "safetensors header must be an object",
    ))?;

    let mut out = Vec::with_capacity(obj.len());
    for (name, entry) in obj {
        if name == "__metadata__" {
            continue;
        }
        let map = entry.as_object().ok_or(ExecutorError::InvalidLayout(
            "safetensors entry must be an object",
        ))?;
        let dtype = map
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or(ExecutorError::InvalidLayout(
                "safetensors tensor missing dtype",
            ))?
            .to_owned();
        let shape_arr =
            map.get("shape")
                .and_then(Value::as_array)
                .ok_or(ExecutorError::InvalidLayout(
                    "safetensors tensor missing shape",
                ))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for dim in shape_arr {
            shape.push(dim.as_u64().ok_or(ExecutorError::InvalidLayout(
                "safetensors shape dim invalid",
            ))?);
        }
        let offsets = map.get("data_offsets").and_then(Value::as_array).ok_or(
            ExecutorError::InvalidLayout("safetensors tensor missing data_offsets"),
        )?;
        if offsets.len() != 2 {
            return Err(ExecutorError::InvalidLayout(
                "safetensors data_offsets must have 2 elements",
            ));
        }
        let start = usize::try_from(offsets[0].as_u64().ok_or(ExecutorError::InvalidLayout(
            "safetensors start offset invalid",
        ))?)
        .map_err(|_| ExecutorError::Overflow("safetensors start offset exceeds usize"))?;
        let end = usize::try_from(offsets[1].as_u64().ok_or(ExecutorError::InvalidLayout(
            "safetensors end offset invalid",
        ))?)
        .map_err(|_| ExecutorError::Overflow("safetensors end offset exceeds usize"))?;
        let abs_start = data_base
            .checked_add(start)
            .ok_or(ExecutorError::Overflow("safetensors abs start overflows"))?;
        let abs_end = data_base
            .checked_add(end)
            .ok_or(ExecutorError::Overflow("safetensors abs end overflows"))?;
        if abs_start > abs_end || abs_end > bytes.len() {
            return Err(ExecutorError::OutOfBounds(
                "safetensors tensor data_offsets exceed shard length",
            ));
        }
        out.push(RawSafetensor {
            name: name.clone(),
            dtype,
            shape,
            data: bytes[abs_start..abs_end].to_vec(),
        });
    }
    Ok(out)
}

#[derive(Default)]
struct TensorStore {
    dense: BTreeMap<String, RawSafetensor>,
    codes: BTreeMap<String, RawSafetensor>,
    scales: BTreeMap<String, RawSafetensor>,
}

impl TensorStore {
    fn insert_unpacked(&mut self, tensor: RawSafetensor) -> Result<()> {
        let (kind, logical) = if let Some(rest) = tensor.name.strip_prefix("bf16/") {
            (0_u8, rest.to_owned())
        } else if let Some(rest) = tensor.name.strip_prefix("codes/") {
            (1_u8, rest.to_owned())
        } else if let Some(rest) = tensor.name.strip_prefix("scales/") {
            (2_u8, rest.to_owned())
        } else {
            (0_u8, tensor.name.clone())
        };

        // Unpack `model.language_model.groups.{0..3}.*` (leading dim 5) -> `layers.{2 + g + idx*4}.*`.
        if let Some(after_groups) = logical.strip_prefix("model.language_model.groups.") {
            let Some((group_str, suffix)) = after_groups.split_once('.') else {
                return Err(ExecutorError::InvalidLayout(
                    "malformed grouped language_model tensor name",
                ));
            };
            let group: usize = group_str
                .parse()
                .map_err(|_| ExecutorError::InvalidLayout("invalid group index"))?;
            if tensor.shape.first().copied() != Some(5) {
                return Err(ExecutorError::InvalidShape(
                    "grouped language_model tensor must have leading dim 5",
                ));
            }
            if tensor.data.len() % 5 != 0 {
                return Err(ExecutorError::InvalidLayout(
                    "grouped tensor byte length not divisible by 5",
                ));
            }
            let chunk = tensor.data.len() / 5;
            let sub_shape = tensor.shape[1..].to_vec();
            for idx in 0..5_usize {
                let layer = 2 + group + idx * 4;
                let expanded_name = format!("model.language_model.layers.{layer}.{suffix}");
                let slice = RawSafetensor {
                    name: expanded_name.clone(),
                    dtype: tensor.dtype.clone(),
                    shape: sub_shape.clone(),
                    data: tensor.data[idx * chunk..(idx + 1) * chunk].to_vec(),
                };
                self.insert_direct(kind, expanded_name, slice);
            }
            return Ok(());
        }

        let mut single = tensor;
        single.name.clone_from(&logical);
        self.insert_direct(kind, logical, single);
        Ok(())
    }

    fn insert_direct(&mut self, kind: u8, name: String, tensor: RawSafetensor) {
        match kind {
            1 => {
                self.codes.insert(name, tensor);
            }
            2 => {
                self.scales.insert(name, tensor);
            }
            _ => {
                self.dense.insert(name, tensor);
            }
        }
    }

    fn decode_f32(raw: &RawSafetensor) -> Result<Vec<f32>> {
        match raw.dtype.as_str() {
            "BF16" => bf16_bytes_to_f32(&raw.data),
            "F32" => {
                if raw.data.len() % 4 != 0 {
                    return Err(ExecutorError::InvalidLayout(
                        "F32 tensor byte length not divisible by 4",
                    ));
                }
                let mut out = Vec::with_capacity(raw.data.len() / 4);
                for word in raw.data.chunks_exact(4) {
                    out.push(f32::from_le_bytes([word[0], word[1], word[2], word[3]]));
                }
                Ok(out)
            }
            _ => Err(ExecutorError::InvalidDType(
                "expected BF16 or F32 dense tensor",
            )),
        }
    }

    fn take_f32_buf<B: InferenceOps>(
        &mut self,
        backend: &mut B,
        candidates: &[&str],
        target_shape: &[u64],
    ) -> Result<B::Buffer> {
        let mut found = None;
        for &name in candidates {
            if let Some(raw) = self.dense.remove(name) {
                found = Some(raw);
                break;
            }
        }
        let raw = found.ok_or(ExecutorError::MissingRequiredTensor)?;
        let values = Self::decode_f32(&raw)?;
        let shape = Shape::new(target_shape)?;
        if shape.element_count()?
            != u64::try_from(values.len())
                .map_err(|_| ExecutorError::Overflow("tensor count overflows u64"))?
        {
            return Err(ExecutorError::InvalidShape(
                "dense tensor element count does not match expected shape",
            ));
        }
        backend.upload_f32_classified(shape, &values, AllocationClass::Weight)
    }

    fn take_linear<B: InferenceOps>(
        &mut self,
        backend: &mut B,
        candidates: &[&str],
        out_dim: u64,
        in_dim: u64,
    ) -> Result<LinearWeight<B>> {
        for &name in candidates {
            if self.codes.contains_key(name) && self.scales.contains_key(name) {
                let raw_codes = self
                    .codes
                    .remove(name)
                    .ok_or(ExecutorError::MissingRequiredTensor)?;
                let raw_scales = self
                    .scales
                    .remove(name)
                    .ok_or(ExecutorError::MissingRequiredTensor)?;
                let scales_f32 = Self::decode_f32(&raw_scales)?;
                let groups = in_dim / 128;
                let code_shape = Shape::new(&[out_dim, in_dim])?;
                let scale_shape = Shape::new(&[out_dim, groups])?;
                if code_shape.element_count()?
                    != u64::try_from(raw_codes.data.len())
                        .map_err(|_| ExecutorError::Overflow("codes len overflows u64"))?
                    || scale_shape.element_count()?
                        != u64::try_from(scales_f32.len())
                            .map_err(|_| ExecutorError::Overflow("scales len overflows u64"))?
                {
                    return Err(ExecutorError::InvalidShape(
                        "packed INT8 codes/scales shape mismatch",
                    ));
                }
                let codes = backend.upload_u8_classified(
                    code_shape,
                    &raw_codes.data,
                    AllocationClass::Weight,
                )?;
                let scales = backend.upload_f32_classified(
                    scale_shape,
                    &scales_f32,
                    AllocationClass::Weight,
                )?;
                return Ok(LinearWeight::Packed { codes, scales });
            }
        }
        let buf = self.take_f32_buf(backend, candidates, &[out_dim, in_dim])?;
        Ok(LinearWeight::Dense(buf))
    }
}

#[allow(clippy::too_many_lines)]
fn load_backbone<B: InferenceOps>(
    backend: &mut B,
    store: &mut TensorStore,
    prefix: &str,
    cfg: &Lfm3BackboneConfig,
    has_embeddings: bool,
) -> Result<Lfm3BackboneWeights<B>> {
    let h = u64::from(cfg.hidden_size);
    let ffn = u64::from(cfg.ffn_size);
    let q_dim = u64::from(cfg.query_heads) * u64::from(cfg.head_dim);
    let kv_dim = u64::from(cfg.kv_heads) * u64::from(cfg.head_dim);
    let d = u64::from(cfg.head_dim);

    let embed_tokens = if has_embeddings {
        let name = format!("{prefix}.embed_tokens.weight");
        Some(store.take_linear(backend, &[&name], u64::from(cfg.vocab_size), h)?)
    } else {
        None
    };

    let mut layers = Vec::with_capacity(cfg.layers.len());
    for (i, &kind) in cfg.layers.iter().enumerate() {
        let lp = format!("{prefix}.layers.{i}");
        let op_norm_k = format!("{lp}.operator_norm.weight");
        let operator_norm = store.take_f32_buf(backend, &[&op_norm_k], &[h])?;
        let post_operator_norm = if cfg.use_sandwich_norm {
            let k1 = format!("{lp}.post_operator_norm.weight");
            let k2 = format!("{lp}.post_attention_norm.weight");
            Some(store.take_f32_buf(backend, &[&k1, &k2], &[h])?)
        } else {
            None
        };

        let op = match kind {
            Lfm3LayerKind::ShortConv => {
                let in_k = format!("{lp}.conv.in_proj.weight");
                let ker_k = format!("{lp}.conv.conv.weight");
                let out_k = format!("{lp}.conv.out_proj.weight");
                Lfm3LayerOpWeights::ShortConv(Lfm3ConvWeights {
                    in_proj: store.take_linear(backend, &[&in_k], 3 * h, h)?,
                    conv_kernel: store.take_f32_buf(
                        backend,
                        &[&ker_k],
                        &[h, u64::from(cfg.conv_width)],
                    )?,
                    out_proj: store.take_linear(backend, &[&out_k], h, h)?,
                })
            }
            Lfm3LayerKind::FullAttention | Lfm3LayerKind::SlidingAttention => {
                let qk = format!("{lp}.self_attn.q_proj.weight");
                let kk = format!("{lp}.self_attn.k_proj.weight");
                let vk = format!("{lp}.self_attn.v_proj.weight");
                let ok1 = format!("{lp}.self_attn.o_proj.weight");
                let ok2 = format!("{lp}.self_attn.out_proj.weight");
                let qn1 = format!("{lp}.self_attn.q_norm.weight");
                let qn2 = format!("{lp}.self_attn.q_layernorm.weight");
                let kn1 = format!("{lp}.self_attn.k_norm.weight");
                let kn2 = format!("{lp}.self_attn.k_layernorm.weight");
                let gate_proj = if cfg.use_attn_gate {
                    let gk = format!("{lp}.self_attn.gate_proj.weight");
                    Some(store.take_linear(backend, &[&gk], u64::from(cfg.query_heads), h)?)
                } else {
                    None
                };
                Lfm3LayerOpWeights::Attention(Lfm3AttnWeights {
                    q_proj: store.take_linear(backend, &[&qk], q_dim, h)?,
                    k_proj: store.take_linear(backend, &[&kk], kv_dim, h)?,
                    v_proj: store.take_linear(backend, &[&vk], kv_dim, h)?,
                    o_proj: store.take_linear(backend, &[&ok1, &ok2], h, q_dim)?,
                    q_norm: store.take_f32_buf(backend, &[&qn1, &qn2], &[d])?,
                    k_norm: store.take_f32_buf(backend, &[&kn1, &kn2], &[d])?,
                    gate_proj,
                })
            }
        };

        let fn_k = format!("{lp}.ffn_norm.weight");
        let ffn_norm = store.take_f32_buf(backend, &[&fn_k], &[h])?;
        let post_ffn_norm = if cfg.use_sandwich_norm {
            let k1 = format!("{lp}.post_ffn_norm.weight");
            let k2 = format!("{lp}.post_ffw_norm.weight");
            Some(store.take_f32_buf(backend, &[&k1, &k2], &[h])?)
        } else {
            None
        };
        let w1k = format!("{lp}.feed_forward.w1.weight");
        let w3k = format!("{lp}.feed_forward.w3.weight");
        let w2k = format!("{lp}.feed_forward.w2.weight");
        let ffn_weights = Lfm3FfnWeights {
            w1: store.take_linear(backend, &[&w1k], ffn, h)?,
            w3: store.take_linear(backend, &[&w3k], ffn, h)?,
            w2: store.take_linear(backend, &[&w2k], h, ffn)?,
        };
        layers.push(Lfm3LayerWeights {
            operator_norm,
            post_operator_norm,
            op,
            ffn_norm,
            post_ffn_norm,
            ffn: ffn_weights,
        });
    }

    let fn1 = format!("{prefix}.embedding_norm.weight");
    let fn2 = format!("{prefix}.norm.weight");
    let final_norm = store.take_f32_buf(backend, &[&fn1, &fn2], &[h])?;
    Ok(Lfm3BackboneWeights {
        embed_tokens,
        layers,
        final_norm,
    })
}

/// Load Detector E (`minifield.turn-compressed/1`) shards directly into native backend buffers.
///
/// Unpacks `model.language_model.groups.{0..3}.*` into layers `2..21` and uploads
/// group-128 INT8 `codes` + `scales` directly without unpacking to BF16/F32.
#[allow(clippy::too_many_lines)]
pub fn load_turn_detector_weights<B: InferenceOps>(
    backend: &mut B,
    shards: &[Vec<u8>],
    enc_cfg: &AudioEncoderConfig,
    proj_cfg: &AudioProjectorConfig,
    lm_cfg: &Lfm3BackboneConfig,
) -> Result<TurnDetectorWeights<B>> {
    let mut store = TensorStore::default();
    for shard in shards {
        for tensor in parse_safetensors_shard(shard)? {
            store.insert_unpacked(tensor)?;
        }
    }

    let c = u64::from(enc_cfg.stem_channels);
    let enc_h = u64::from(enc_cfg.lfm.hidden_size);
    let downsampler = AudioDownsamplerWeights {
        conv_in_weight: store.take_f32_buf(
            backend,
            &[
                "model.audio_encoder.downsample.conv_in.weight",
                "model.audio_encoder.downsampler.conv_in.weight",
                "model.audio_encoder.conv_in.weight",
            ],
            &[c, 1, 3, 3],
        )?,
        conv_in_bias: store.take_f32_buf(
            backend,
            &[
                "model.audio_encoder.downsample.conv_in.bias",
                "model.audio_encoder.downsampler.conv_in.bias",
                "model.audio_encoder.conv_in.bias",
            ],
            &[c],
        )?,
        conv_mid_weight: store.take_f32_buf(
            backend,
            &[
                "model.audio_encoder.downsample.conv_mid.weight",
                "model.audio_encoder.downsampler.conv_mid.weight",
                "model.audio_encoder.conv_mid.weight",
            ],
            &[c, 1, 3, 3],
        )?,
        conv_mid_bias: store.take_f32_buf(
            backend,
            &[
                "model.audio_encoder.downsample.conv_mid.bias",
                "model.audio_encoder.downsampler.conv_mid.bias",
                "model.audio_encoder.conv_mid.bias",
            ],
            &[c],
        )?,
        lin_mid_weight: store.take_linear(
            backend,
            &[
                "model.audio_encoder.downsample.lin_mid.weight",
                "model.audio_encoder.downsampler.lin_mid.weight",
                "model.audio_encoder.lin_mid.weight",
            ],
            c,
            c,
        )?,
        lin_mid_bias: store.take_f32_buf(
            backend,
            &[
                "model.audio_encoder.downsample.lin_mid.bias",
                "model.audio_encoder.downsampler.lin_mid.bias",
                "model.audio_encoder.lin_mid.bias",
            ],
            &[c],
        )?,
        conv_end_weight: store.take_f32_buf(
            backend,
            &[
                "model.audio_encoder.downsample.conv_end.weight",
                "model.audio_encoder.downsampler.conv_end.weight",
                "model.audio_encoder.conv_end.weight",
            ],
            &[c, 1, 3, 3],
        )?,
        conv_end_bias: store.take_f32_buf(
            backend,
            &[
                "model.audio_encoder.downsample.conv_end.bias",
                "model.audio_encoder.downsampler.conv_end.bias",
                "model.audio_encoder.conv_end.bias",
            ],
            &[c],
        )?,
        lin_end_weight: store.take_linear(
            backend,
            &[
                "model.audio_encoder.downsample.lin_end.weight",
                "model.audio_encoder.downsampler.lin_end.weight",
                "model.audio_encoder.lin_end.weight",
            ],
            c,
            c,
        )?,
        lin_end_bias: store.take_f32_buf(
            backend,
            &[
                "model.audio_encoder.downsample.lin_end.bias",
                "model.audio_encoder.downsampler.lin_end.bias",
                "model.audio_encoder.lin_end.bias",
            ],
            &[c],
        )?,
        lin_out_weight: store.take_linear(
            backend,
            &[
                "model.audio_encoder.downsample.lin_out.weight",
                "model.audio_encoder.downsampler.lin_out.weight",
                "model.audio_encoder.lin_out.weight",
            ],
            enc_h,
            c * u64::from(enc_cfg.mel_bins / 8),
        )?,
        lin_out_bias: store.take_f32_buf(
            backend,
            &[
                "model.audio_encoder.downsample.lin_out.bias",
                "model.audio_encoder.downsampler.lin_out.bias",
                "model.audio_encoder.lin_out.bias",
            ],
            &[enc_h],
        )?,
    };

    let enc_lfm = load_backbone(
        backend,
        &mut store,
        "model.audio_encoder.lfm",
        &enc_cfg.lfm,
        false,
    )?;

    let p_in = u64::from(proj_cfg.in_dim);
    let p_mid = u64::from(proj_cfg.mid_dim);
    let p_out = u64::from(proj_cfg.out_dim);
    let audio_projector = AudioProjectorWeights {
        layer_norm_weight: store.take_f32_buf(
            backend,
            &["model.audio_projector.layer_norm.weight"],
            &[p_in],
        )?,
        layer_norm_bias: store.take_f32_buf(
            backend,
            &["model.audio_projector.layer_norm.bias"],
            &[p_in],
        )?,
        linear_1_weight: store.take_linear(
            backend,
            &["model.audio_projector.linear_1.weight"],
            p_mid,
            p_in,
        )?,
        linear_1_bias: store.take_f32_buf(
            backend,
            &["model.audio_projector.linear_1.bias"],
            &[p_mid],
        )?,
        linear_2_weight: store.take_linear(
            backend,
            &["model.audio_projector.linear_2.weight"],
            p_out,
            p_mid,
        )?,
        linear_2_bias: store.take_f32_buf(
            backend,
            &["model.audio_projector.linear_2.bias"],
            &[p_out],
        )?,
    };

    let language_model = load_backbone(backend, &mut store, "model.language_model", lm_cfg, true)?;

    // Pre-gather 8-way readout matrix ('A'..'H' = token IDs 41..=48) into an [8, H] F32 weight.
    let lm_h = u64::from(lm_cfg.hidden_size);
    let mut readout_weight =
        backend.allocate_f32_classified(Shape::new(&[8, lm_h])?, AllocationClass::Weight)?;
    let readout_ids = [41_u32, 42, 43, 44, 45, 46, 47, 48];
    match language_model.embed_tokens.as_ref() {
        Some(LinearWeight::Dense(table)) => {
            backend.gather_rows(&mut readout_weight, table, TokenIds::Host(&readout_ids))?;
        }
        Some(LinearWeight::Packed { codes, scales }) => {
            backend.packed_gather_rows(
                &mut readout_weight,
                codes,
                scales,
                TokenIds::Host(&readout_ids),
            )?;
        }
        None => return Err(ExecutorError::MissingRequiredTensor),
    }

    Ok(TurnDetectorWeights {
        audio_encoder: AudioEncoderWeights {
            downsampler,
            lfm: enc_lfm,
        },
        audio_projector,
        language_model,
        readout_weight,
    })
}
