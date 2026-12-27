//! Finite native CUDA entry-point registry. Names are also raw dispatch-counter keys.

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
#[repr(usize)]
pub(crate) enum Kernel {
    Elementwise = 0,
    RectCopy = 1,
    Gather = 2,
    Columns = 3,
    ArgmaxRows = 4,
    DenseLinear = 5,
    PackedGather = 6,
    PackedLinear = 7,
    PackedPair = 8,
    RmsNorm = 9,
    AddRmsNorm = 10,
    RmsNormAdd = 11,
    Rotary = 12,
    QkNormRope = 13,
    Attention = 14,
    CausalConv = 15,
    ConvHistory = 16,
    CenteredConv = 17,
    SigmoidGateHeads = 18,
    LayerNorm = 19,
    AddBias = 20,
    Gelu = 21,
    Silu = 22,
    #[allow(dead_code)]
    Conv2dStride2 = 23,
    AttentionFlashWarp = 24,
    AttentionFlashSplitk = 25,
    AttentionFlashReduce = 26,
    ArgmaxRowsWarp = 27,
    ArgmaxBlocksWarp = 28,
    ArgmaxFinalWarp = 29,
    RmsNormWarp = 30,
    RmsNormWarp32 = 31,
    AddRmsNormWarp = 32,
    RmsNormAddWarp = 33,
    QkNormRopeWarp = 34,
    CausalConvFused = 35,
    LayerNormWarp = 36,
    SigmoidGateHeadsVec4 = 37,
    AddBiasVec4 = 38,
    GeluVec4 = 39,
    SiluVec4 = 40,
    Conv2dStride2Tiled = 41,
    PackedLinearGemv = 42,
    PackedPairGemv = 43,
    PackedLinearGemvK4 = 44,
    PackedPairGemvK4 = 45,
    DenseLinearGemv = 46,
    PackedLinearMma = 47,
    PackedPairMma = 48,
    DenseLinearGemm = 49,
    BitplanePrep = 50,
    BitplaneScreen = 51,
    BitplaneSeed = 52,
    BitplaneEmit = 53,
    BitplaneExact = 54,
    BitplaneFinal = 55,
    BitplaneLinear = 56,
    BitplaneGather = 57,
}

impl Kernel {
    #[cfg(any(target_os = "linux", test))]
    pub(crate) const ALL: [Self; 58] = [
        Self::Elementwise,
        Self::RectCopy,
        Self::Gather,
        Self::Columns,
        Self::ArgmaxRows,
        Self::DenseLinear,
        Self::PackedGather,
        Self::PackedLinear,
        Self::PackedPair,
        Self::RmsNorm,
        Self::AddRmsNorm,
        Self::RmsNormAdd,
        Self::Rotary,
        Self::QkNormRope,
        Self::Attention,
        Self::CausalConv,
        Self::ConvHistory,
        Self::CenteredConv,
        Self::SigmoidGateHeads,
        Self::LayerNorm,
        Self::AddBias,
        Self::Gelu,
        Self::Silu,
        Self::Conv2dStride2,
        Self::AttentionFlashWarp,
        Self::AttentionFlashSplitk,
        Self::AttentionFlashReduce,
        Self::ArgmaxRowsWarp,
        Self::ArgmaxBlocksWarp,
        Self::ArgmaxFinalWarp,
        Self::RmsNormWarp,
        Self::RmsNormWarp32,
        Self::AddRmsNormWarp,
        Self::RmsNormAddWarp,
        Self::QkNormRopeWarp,
        Self::CausalConvFused,
        Self::LayerNormWarp,
        Self::SigmoidGateHeadsVec4,
        Self::AddBiasVec4,
        Self::GeluVec4,
        Self::SiluVec4,
        Self::Conv2dStride2Tiled,
        Self::PackedLinearGemv,
        Self::PackedPairGemv,
        Self::PackedLinearGemvK4,
        Self::PackedPairGemvK4,
        Self::DenseLinearGemv,
        Self::PackedLinearMma,
        Self::PackedPairMma,
        Self::DenseLinearGemm,
        Self::BitplanePrep,
        Self::BitplaneScreen,
        Self::BitplaneSeed,
        Self::BitplaneEmit,
        Self::BitplaneExact,
        Self::BitplaneFinal,
        Self::BitplaneLinear,
        Self::BitplaneGather,
    ];

    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Elementwise => "elementwise",
            Self::RectCopy => "rect_copy",
            Self::Gather => "gather",
            Self::Columns => "columns",
            Self::ArgmaxRows => "argmax_rows",
            Self::DenseLinear => "dense_linear",
            Self::PackedGather => "packed_gather",
            Self::PackedLinear => "packed_linear",
            Self::PackedPair => "packed_pair",
            Self::RmsNorm => "rms_norm",
            Self::AddRmsNorm => "add_rms_norm",
            Self::RmsNormAdd => "rms_norm_add",
            Self::Rotary => "rotary",
            Self::QkNormRope => "qk_norm_rope",
            Self::Attention => "attention",
            Self::CausalConv => "causal_conv",
            Self::ConvHistory => "conv_history",
            Self::CenteredConv => "centered_conv",
            Self::SigmoidGateHeads => "sigmoid_gate_heads",
            Self::LayerNorm => "layer_norm",
            Self::AddBias => "add_bias",
            Self::Gelu => "gelu",
            Self::Silu => "silu",
            Self::Conv2dStride2 => "conv2d_3x3_stride2",
            Self::AttentionFlashWarp => "attention_flash_warp",
            Self::AttentionFlashSplitk => "attention_flash_splitk",
            Self::AttentionFlashReduce => "attention_flash_reduce",
            Self::ArgmaxRowsWarp => "argmax_rows_warp",
            Self::ArgmaxBlocksWarp => "argmax_blocks_warp",
            Self::ArgmaxFinalWarp => "argmax_final_warp",
            Self::RmsNormWarp => "rms_norm_warp",
            Self::RmsNormWarp32 => "rms_norm_warp32",
            Self::AddRmsNormWarp => "add_rms_norm_warp",
            Self::RmsNormAddWarp => "rms_norm_add_warp",
            Self::QkNormRopeWarp => "qk_norm_rope_warp",
            Self::CausalConvFused => "causal_conv_fused",
            Self::LayerNormWarp => "layer_norm_warp",
            Self::SigmoidGateHeadsVec4 => "sigmoid_gate_heads_vec4",
            Self::AddBiasVec4 => "add_bias_vec4",
            Self::GeluVec4 => "gelu_vec4",
            Self::SiluVec4 => "silu_vec4",
            Self::Conv2dStride2Tiled => "conv2d_3x3_stride2_tiled",
            Self::PackedLinearGemv => "packed_linear_gemv",
            Self::PackedPairGemv => "packed_pair_gemv",
            Self::PackedLinearGemvK4 => "packed_linear_gemv_k4",
            Self::PackedPairGemvK4 => "packed_pair_gemv_k4",
            Self::DenseLinearGemv => "dense_linear_gemv",
            Self::PackedLinearMma => "packed_linear_mma",
            Self::PackedPairMma => "packed_pair_mma",
            Self::DenseLinearGemm => "dense_linear_gemm",
            Self::BitplanePrep => "bitplane_prep",
            Self::BitplaneScreen => "bitplane_screen",
            Self::BitplaneSeed => "bitplane_seed",
            Self::BitplaneEmit => "bitplane_emit",
            Self::BitplaneExact => "bitplane_exact",
            Self::BitplaneFinal => "bitplane_final",
            Self::BitplaneLinear => "bitplane_linear",
            Self::BitplaneGather => "bitplane_gather",
        }
    }
}

#[cfg(any(target_os = "linux", test))]
pub(crate) fn library_source() -> String {
    let baseline = include_str!("kernels.cu");
    let flash = include_str!("shaders/attention_flash.cu");
    let argmax = include_str!("shaders/argmax_warp.cu");
    let fused = include_str!("shaders/fused_ops.cu");
    let gemv = include_str!("shaders/packed_gemv.cu");
    let mma = include_str!("shaders/mma_gemm.cu");
    let bitplane = include_str!("shaders/bitplane.cu");
    let diagnostics = if cfg!(test) {
        "#define BITPLANE_INTERVAL_TEST"
    } else {
        ""
    };
    [
        baseline,
        flash,
        argmax,
        fused,
        gemv,
        mma,
        diagnostics,
        bitplane,
    ]
    .join("\n")
}

#[cfg(test)]
mod tests {
    use super::{Kernel, library_source};
    use std::collections::BTreeSet;

    #[test]
    fn every_registered_entry_point_has_one_source_definition_and_unique_name() {
        let source = library_source();
        let names: BTreeSet<_> = Kernel::ALL.iter().map(|kernel| kernel.name()).collect();
        assert_eq!(names.len(), Kernel::ALL.len());
        for (index, kernel) in Kernel::ALL.iter().enumerate() {
            assert_eq!(*kernel as usize, index);
            let definition = format!("extern \"C\" __global__ void {}(", kernel.name());
            assert_eq!(source.matches(&definition).count(), 1, "{}", kernel.name());
        }
    }
}
