//! Backend-owned weight structures for LFM3 backbones, audio encoder, projector, and Detector E.

use minifield_engine_api::{ExecutorError, InferenceOps, Result};

/// Either a dense F32 weight `[out, in]` or a group-128 packed weight (`U8` codes + `F32` scales).
pub enum LinearWeight<B: InferenceOps> {
    Dense(B::Buffer),
    Packed { codes: B::Buffer, scales: B::Buffer },
}

impl<B: InferenceOps> LinearWeight<B> {
    /// Project `input [T, K]` -> `output [T, N]`.
    pub fn project(&self, backend: &B, output: &mut B::Buffer, input: &B::Buffer) -> Result<()> {
        match self {
            Self::Dense(w) => backend.linear(output, input, w),
            Self::Packed { codes, scales } => backend.packed_linear(output, input, codes, scales),
        }
    }

    /// Project a paired `(gate, up)` weight with fused `SwiGLU` when both are packed.
    pub fn project_swiglu_pair(
        gate: &Self,
        up: &Self,
        backend: &B,
        output: &mut B::Buffer,
        input: &B::Buffer,
        scratch_gate: &mut B::Buffer,
        scratch_up: &mut B::Buffer,
    ) -> Result<()> {
        if let (
            Self::Packed {
                codes: ca,
                scales: sa,
            },
            Self::Packed {
                codes: cb,
                scales: sb,
            },
        ) = (gate, up)
        {
            backend.packed_swiglu_pair(output, input, ca, sa, cb, sb)
        } else {
            gate.project(backend, scratch_gate, input)?;
            up.project(backend, scratch_up, input)?;
            backend.swiglu(output, scratch_gate, scratch_up)
        }
    }

    /// Project two equal-shape weights sharing one input (`K`, `V`), fused when both are packed.
    pub fn project_pair(
        left: &Self,
        right: &Self,
        backend: &B,
        out_left: &mut B::Buffer,
        out_right: &mut B::Buffer,
        input: &B::Buffer,
    ) -> Result<()> {
        if let (
            Self::Packed {
                codes: ca,
                scales: sa,
            },
            Self::Packed {
                codes: cb,
                scales: sb,
            },
        ) = (left, right)
        {
            backend.packed_linear_pair(out_left, out_right, input, ca, sa, cb, sb)
        } else {
            left.project(backend, out_left, input)?;
            right.project(backend, out_right, input)
        }
    }
}

/// Gated short-convolution layer weights.
pub struct Lfm3ConvWeights<B: InferenceOps> {
    pub in_proj: LinearWeight<B>,
    pub conv_kernel: B::Buffer, // [hidden, width] F32
    pub out_proj: LinearWeight<B>,
}

/// GQA attention layer weights (with optional per-head sigmoid output gate).
pub struct Lfm3AttnWeights<B: InferenceOps> {
    pub q_proj: LinearWeight<B>,
    pub k_proj: LinearWeight<B>,
    pub v_proj: LinearWeight<B>,
    pub o_proj: LinearWeight<B>,
    pub q_norm: B::Buffer, // [head_dim] F32
    pub k_norm: B::Buffer, // [head_dim] F32
    pub gate_proj: Option<LinearWeight<B>>,
}

/// Operator branch of one LFM3 layer.
pub enum Lfm3LayerOpWeights<B: InferenceOps> {
    ShortConv(Lfm3ConvWeights<B>),
    Attention(Lfm3AttnWeights<B>),
}

/// `SwiGLU` feed-forward weights.
pub struct Lfm3FfnWeights<B: InferenceOps> {
    pub w1: LinearWeight<B>,
    pub w3: LinearWeight<B>,
    pub w2: LinearWeight<B>,
}

/// Complete weights for one hybrid LFM3 layer.
pub struct Lfm3LayerWeights<B: InferenceOps> {
    pub operator_norm: B::Buffer,
    pub post_operator_norm: Option<B::Buffer>,
    pub op: Lfm3LayerOpWeights<B>,
    pub ffn_norm: B::Buffer,
    pub post_ffn_norm: Option<B::Buffer>,
    pub ffn: Lfm3FfnWeights<B>,
}

/// Complete weights for an LFM3 / LFM2-audio backbone.
pub struct Lfm3BackboneWeights<B: InferenceOps> {
    pub embed_tokens: Option<LinearWeight<B>>,
    pub layers: Vec<Lfm3LayerWeights<B>>,
    pub final_norm: B::Buffer,
}

/// 8x Conv2d downsampler stem weights (`Lfm3OmniDownsampler`).
pub struct AudioDownsamplerWeights<B: InferenceOps> {
    pub conv_in_weight: B::Buffer,
    pub conv_in_bias: B::Buffer,
    pub conv_mid_weight: B::Buffer,
    pub conv_mid_bias: B::Buffer,
    pub lin_mid_weight: LinearWeight<B>,
    pub lin_mid_bias: B::Buffer,
    pub conv_end_weight: B::Buffer,
    pub conv_end_bias: B::Buffer,
    pub lin_end_weight: LinearWeight<B>,
    pub lin_end_bias: B::Buffer,
    pub lin_out_weight: LinearWeight<B>,
    pub lin_out_bias: B::Buffer,
}

/// Complete audio encoder weights (downsampler + 17L LFM2).
pub struct AudioEncoderWeights<B: InferenceOps> {
    pub downsampler: AudioDownsamplerWeights<B>,
    pub lfm: Lfm3BackboneWeights<B>,
}

/// Audio projector weights (`LayerNorm -> linear_1+bias -> GELU -> linear_2+bias`).
pub struct AudioProjectorWeights<B: InferenceOps> {
    pub layer_norm_weight: B::Buffer,
    pub layer_norm_bias: B::Buffer,
    pub linear_1_weight: LinearWeight<B>,
    pub linear_1_bias: B::Buffer,
    pub linear_2_weight: LinearWeight<B>,
    pub linear_2_bias: B::Buffer,
}

/// Complete Detector E weights (`audio_encoder`, `audio_projector`, `language_model`, 8-way readout).
pub struct TurnDetectorWeights<B: InferenceOps> {
    pub audio_encoder: AudioEncoderWeights<B>,
    pub audio_projector: AudioProjectorWeights<B>,
    pub language_model: Lfm3BackboneWeights<B>,
    /// Pre-gathered 8-way readout matrix `[8, hidden]` for tokens `'A'..'H'` (ids `41..=48`).
    pub readout_weight: B::Buffer,
}

/// Convert raw little-endian BF16 bytes into F32 values.
pub fn bf16_bytes_to_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() % 2 != 0 {
        return Err(ExecutorError::InvalidLayout(
            "BF16 tensor byte length must be even",
        ));
    }
    let count = bytes.len() / 2;
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| ExecutorError::ResourceLimit("BF16 decode allocation failed"))?;
    for pair in bytes.chunks_exact(2) {
        let bits = u32::from(u16::from_le_bytes([pair[0], pair[1]])) << 16;
        out.push(f32::from_bits(bits));
    }
    Ok(out)
}
