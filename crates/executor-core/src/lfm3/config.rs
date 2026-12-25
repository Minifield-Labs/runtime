//! Typed configurations and canonical presets for LFM3-Audio-2B and Detector E towers.

use minifield_engine_api::{ExecutorError, Result};

/// Per-layer operator type in an LFM3 / LFM2-audio stack.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Lfm3LayerKind {
    ShortConv,
    FullAttention,
    SlidingAttention,
}

/// Configuration for an LFM3 / LFM2-style hybrid conv + GQA backbone.
#[derive(Clone, Debug, PartialEq)]
pub struct Lfm3BackboneConfig {
    pub hidden_size: u32,
    pub ffn_size: u32,
    pub vocab_size: u32,
    pub query_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub conv_width: u32,
    pub sliding_window: u32,
    pub full_attn_theta: f32,
    pub full_attn_rotary_dim: u32,
    pub sliding_attn_theta: f32,
    pub sliding_attn_rotary_dim: u32,
    pub norm_eps: f32,
    pub use_sandwich_norm: bool,
    pub use_attn_gate: bool,
    pub layers: Vec<Lfm3LayerKind>,
}

impl Lfm3BackboneConfig {
    /// Validate geometry and invariants.
    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0
            || self.ffn_size == 0
            || self.query_heads == 0
            || self.kv_heads == 0
            || self.head_dim == 0
            || self.layers.is_empty()
        {
            return Err(ExecutorError::InvalidArgument(
                "LFM3 backbone dimensions and layer count must be nonzero",
            ));
        }
        if self.query_heads % self.kv_heads != 0 {
            return Err(ExecutorError::InvalidShape(
                "LFM3 query_heads must be a multiple of kv_heads",
            ));
        }
        if !self.norm_eps.is_finite() || self.norm_eps <= 0.0 {
            return Err(ExecutorError::InvalidArgument(
                "LFM3 norm_eps must be finite and positive",
            ));
        }
        Ok(())
    }

    /// 24-layer LFM3 text backbone (`d1-Omni-2B` / Detector E / `LFM3-Audio-2B`).
    #[must_use]
    pub fn lfm3_24l() -> Self {
        use Lfm3LayerKind::{FullAttention, ShortConv, SlidingAttention};
        let layers = vec![
            ShortConv,        // 0
            ShortConv,        // 1
            FullAttention,    // 2
            ShortConv,        // 3
            SlidingAttention, // 4
            ShortConv,        // 5
            FullAttention,    // 6
            ShortConv,        // 7
            SlidingAttention, // 8
            ShortConv,        // 9
            FullAttention,    // 10
            ShortConv,        // 11
            SlidingAttention, // 12
            ShortConv,        // 13
            FullAttention,    // 14
            ShortConv,        // 15
            SlidingAttention, // 16
            ShortConv,        // 17
            FullAttention,    // 18
            ShortConv,        // 19
            SlidingAttention, // 20
            ShortConv,        // 21
            FullAttention,    // 22
            ShortConv,        // 23
        ];
        Self {
            hidden_size: 2048,
            ffn_size: 7680,
            vocab_size: 128_000,
            query_heads: 16,
            kv_heads: 4,
            head_dim: 128,
            conv_width: 7,
            sliding_window: 256,
            full_attn_theta: 1_000_000.0,
            full_attn_rotary_dim: 64,
            sliding_attn_theta: 10_000.0,
            sliding_attn_rotary_dim: 128,
            norm_eps: 1e-5,
            use_sandwich_norm: true,
            use_attn_gate: true,
            layers,
        }
    }

    /// 17-layer LFM2 audio encoder stack (`H=768, FFN=1792, D=96, Q=8, KV=4, W=32, L=3`).
    #[must_use]
    pub fn audio_encoder_17l() -> Self {
        use Lfm3LayerKind::{ShortConv, SlidingAttention};
        let layers = vec![
            ShortConv,        // 0
            ShortConv,        // 1
            SlidingAttention, // 2
            ShortConv,        // 3
            ShortConv,        // 4
            SlidingAttention, // 5
            ShortConv,        // 6
            ShortConv,        // 7
            SlidingAttention, // 8
            ShortConv,        // 9
            ShortConv,        // 10
            SlidingAttention, // 11
            ShortConv,        // 12
            ShortConv,        // 13
            SlidingAttention, // 14
            SlidingAttention, // 15
            SlidingAttention, // 16
        ];
        Self {
            hidden_size: 768,
            ffn_size: 1792,
            vocab_size: 0,
            query_heads: 8,
            kv_heads: 4,
            head_dim: 96,
            conv_width: 3,
            sliding_window: 32,
            full_attn_theta: 1_000_000.0,
            full_attn_rotary_dim: 96,
            sliding_attn_theta: 1_000_000.0,
            sliding_attn_rotary_dim: 96,
            norm_eps: 1e-5,
            use_sandwich_norm: false,
            use_attn_gate: false,
            layers,
        }
    }

    /// 3-layer `MaskGIT` Depthformer (`H=1024, FFN=2816, Q=32, KV=8, D=32`).
    #[must_use]
    pub fn depthformer_3l() -> Self {
        Self {
            hidden_size: 1024,
            ffn_size: 2816,
            vocab_size: 2017,
            query_heads: 32,
            kv_heads: 8,
            head_dim: 32,
            conv_width: 1,
            sliding_window: 12,
            full_attn_theta: 1_000_000.0,
            full_attn_rotary_dim: 32,
            sliding_attn_theta: 1_000_000.0,
            sliding_attn_rotary_dim: 32,
            norm_eps: 1e-5,
            use_sandwich_norm: false,
            use_attn_gate: true,
            layers: vec![Lfm3LayerKind::FullAttention; 3],
        }
    }

    /// 8-layer Liquid-Codec decoder (`H=512, FFN=2304, Q=8, KV=2, D=64, W=30, L=7`).
    #[must_use]
    pub fn liquid_codec_8l() -> Self {
        use Lfm3LayerKind::{ShortConv, SlidingAttention};
        Self {
            hidden_size: 512,
            ffn_size: 2304,
            vocab_size: 0,
            query_heads: 8,
            kv_heads: 2,
            head_dim: 64,
            conv_width: 7,
            sliding_window: 30,
            full_attn_theta: 1_000_000.0,
            full_attn_rotary_dim: 64,
            sliding_attn_theta: 1_000_000.0,
            sliding_attn_rotary_dim: 64,
            norm_eps: 1e-5,
            use_sandwich_norm: true,
            use_attn_gate: true,
            layers: vec![
                ShortConv,        // 0
                ShortConv,        // 1
                SlidingAttention, // 2
                ShortConv,        // 3
                SlidingAttention, // 4
                ShortConv,        // 5
                SlidingAttention, // 6
                ShortConv,        // 7
            ],
        }
    }
}

/// Configuration for the 8x Conv2d downsampler + 17L LFM2 audio encoder.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioEncoderConfig {
    pub mel_bins: u32,
    pub stem_channels: u32,
    pub lfm: Lfm3BackboneConfig,
}

impl AudioEncoderConfig {
    /// Canonical `d1-Omni` / `LFM3-Audio` audio encoder configuration.
    #[must_use]
    pub fn lfm3_omni() -> Self {
        Self {
            mel_bins: 128,
            stem_channels: 256,
            lfm: Lfm3BackboneConfig::audio_encoder_17l(),
        }
    }
}

/// Configuration for `Lfm3OmniProjector` (`LayerNorm -> Linear+bias -> GELU -> Linear+bias`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioProjectorConfig {
    pub in_dim: u32,
    pub mid_dim: u32,
    pub out_dim: u32,
    pub norm_eps: f32,
}

impl AudioProjectorConfig {
    /// Canonical `d1-Omni` audio projector (`768 -> 2048 -> 2048`, exact-erf GELU).
    #[must_use]
    pub const fn lfm3_omni_audio() -> Self {
        Self {
            in_dim: 768,
            mid_dim: 2048,
            out_dim: 2048,
            norm_eps: 1e-5,
        }
    }
}
