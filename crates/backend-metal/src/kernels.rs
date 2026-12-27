//! Finite native entry-point registry. Names are also raw dispatch-counter keys.

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum Kernel {
    Elementwise,
    RectCopy,
    Gather,
    Columns,
    ArgmaxRows,
    ArgmaxRowsSimd,
    ArgmaxBlocksSimd,
    ArgmaxFinalSimd,
    DenseLinear,
    DenseLinearGemv,
    DenseLinearMma,
    PackedGather,
    PackedLinear,
    PackedLinearGemv,
    PackedLinearMma,
    PackedPair,
    PackedPairGemv,
    PackedPairMma,
    RmsNorm,
    RmsNormSimd,
    RmsNormSimd32,
    AddRmsNormSimd,
    RmsNormAdd,
    RmsNormAddSimd32,
    SigmoidGateHeads,
    LayerNorm,
    LayerNormSimd32,
    AddBias,
    Gelu,
    Silu,
    Conv2dStride2,
    Rotary,
    QkNormRopeSimd,
    Attention,
    AttentionFlashSimd,
    CausalConv,
    CausalConvStep,
    ConvHistory,
    CenteredConv,
    PackedLinearTile8,
    PackedPairTile8,
    BitplanePrep,
    BitplaneScreen,
    BitplaneSeed,
    BitplaneEmit,
    BitplaneExact,
    BitplaneFinal,
    BitplaneLinear,
    BitplaneGather,
}

impl Kernel {
    #[cfg(any(target_os = "macos", test))]
    pub(crate) const ALL: [Self; 49] = [
        Self::Elementwise,
        Self::RectCopy,
        Self::Gather,
        Self::Columns,
        Self::ArgmaxRows,
        Self::ArgmaxRowsSimd,
        Self::ArgmaxBlocksSimd,
        Self::ArgmaxFinalSimd,
        Self::DenseLinear,
        Self::DenseLinearGemv,
        Self::DenseLinearMma,
        Self::PackedGather,
        Self::PackedLinear,
        Self::PackedLinearGemv,
        Self::PackedLinearMma,
        Self::PackedPair,
        Self::PackedPairGemv,
        Self::PackedPairMma,
        Self::RmsNorm,
        Self::RmsNormSimd,
        Self::RmsNormSimd32,
        Self::AddRmsNormSimd,
        Self::RmsNormAdd,
        Self::RmsNormAddSimd32,
        Self::SigmoidGateHeads,
        Self::LayerNorm,
        Self::LayerNormSimd32,
        Self::AddBias,
        Self::Gelu,
        Self::Silu,
        Self::Conv2dStride2,
        Self::Rotary,
        Self::QkNormRopeSimd,
        Self::Attention,
        Self::AttentionFlashSimd,
        Self::CausalConv,
        Self::CausalConvStep,
        Self::ConvHistory,
        Self::CenteredConv,
        Self::PackedLinearTile8,
        Self::PackedPairTile8,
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
            Self::ArgmaxRowsSimd => "argmax_rows_simd",
            Self::ArgmaxBlocksSimd => "argmax_blocks_simd",
            Self::ArgmaxFinalSimd => "argmax_final_simd",
            Self::DenseLinear => "dense_linear",
            Self::DenseLinearGemv => "dense_linear_gemv",
            Self::DenseLinearMma => "dense_linear_mma",
            Self::PackedGather => "packed_gather",
            Self::PackedLinear => "packed_linear",
            Self::PackedLinearGemv => "packed_linear_gemv",
            Self::PackedLinearMma => "packed_linear_mma",
            Self::PackedPair => "packed_pair",
            Self::PackedPairGemv => "packed_pair_gemv",
            Self::PackedPairMma => "packed_pair_mma",
            Self::RmsNorm => "rms_norm",
            Self::RmsNormSimd => "rms_norm_simd",
            Self::RmsNormSimd32 => "rms_norm_simd32",
            Self::AddRmsNormSimd => "add_rms_norm_simd",
            Self::RmsNormAdd => "rms_norm_add",
            Self::RmsNormAddSimd32 => "rms_norm_add_simd32",
            Self::SigmoidGateHeads => "sigmoid_gate_heads",
            Self::LayerNorm => "layer_norm",
            Self::LayerNormSimd32 => "layer_norm_simd32",
            Self::AddBias => "add_bias",
            Self::Gelu => "gelu",
            Self::Silu => "silu_elementwise",
            Self::Conv2dStride2 => "conv2d_3x3_stride2",
            Self::Rotary => "rotary",
            Self::QkNormRopeSimd => "qk_norm_rope_simd",
            Self::Attention => "attention",
            Self::AttentionFlashSimd => "attention_flash_simd",
            Self::CausalConv => "causal_conv",
            Self::CausalConvStep => "causal_conv_step",
            Self::ConvHistory => "conv_history",
            Self::CenteredConv => "centered_conv",
            Self::PackedLinearTile8 => "packed_linear_tile8",
            Self::PackedPairTile8 => "packed_pair_tile8",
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

    pub(crate) const fn is_tile8(self) -> bool {
        matches!(self, Self::PackedLinearTile8 | Self::PackedPairTile8)
    }
}

#[cfg(any(target_os = "macos", test))]
pub(crate) fn library_source() -> String {
    // One library keeps the canonical NF4 table and SiLU expression shared by
    // the scalar and cooperative native bodies. Neither source imports WGPU.
    let baseline = include_str!("kernels.metal");
    let tiled = include_str!("shaders/packed_tile8.metal");
    let flash = include_str!("shaders/attention_flash.metal");
    let argmax = include_str!("shaders/argmax_simd.metal");
    let fused = include_str!("shaders/fused_ops.metal");
    let gemv = include_str!("shaders/packed_gemv.metal");
    let mma = include_str!("shaders/mma_gemm.metal");
    let bitplane = include_str!("shaders/bitplane.metal");
    let mut source = String::with_capacity(
        baseline.len()
            + tiled.len()
            + flash.len()
            + argmax.len()
            + fused.len()
            + gemv.len()
            + mma.len()
            + bitplane.len()
            + 7,
    );
    source.push_str(baseline);
    source.push('\n');
    source.push_str(tiled);
    source.push('\n');
    source.push_str(flash);
    source.push('\n');
    source.push_str(argmax);
    source.push('\n');
    source.push_str(fused);
    source.push('\n');
    source.push_str(gemv);
    source.push('\n');
    source.push_str(mma);
    source.push('\n');
    #[cfg(test)]
    source.push_str("#define BITPLANE_INTERVALS 1\n");
    source.push_str(bitplane);
    source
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
        for kernel in Kernel::ALL {
            let definition = format!("kernel void {}(", kernel.name());
            assert_eq!(source.matches(&definition).count(), 1, "{}", kernel.name());
        }
    }

    #[test]
    fn baseline_counter_names_are_preserved_with_cooperative_names() {
        let legacy = [
            "elementwise",
            "rect_copy",
            "gather",
            "columns",
            "argmax_rows",
            "dense_linear",
            "packed_gather",
            "packed_linear",
            "packed_pair",
            "rms_norm",
            "rotary",
            "attention",
            "causal_conv",
            "conv_history",
            "centered_conv",
        ];
        let names: BTreeSet<_> = Kernel::ALL.iter().map(|kernel| kernel.name()).collect();
        for name in legacy {
            assert!(names.contains(name), "{name}");
        }
        let tiled: Vec<_> = Kernel::ALL
            .into_iter()
            .filter(|kernel| kernel.is_tile8())
            .collect();
        assert_eq!(
            tiled.as_slice(),
            &[Kernel::PackedLinearTile8, Kernel::PackedPairTile8]
        );
        assert!(names.contains("rms_norm_simd"));
        assert!(names.contains("rms_norm_simd32"));
        assert!(names.contains("add_rms_norm_simd"));
        assert!(names.contains("qk_norm_rope_simd"));
        assert!(names.contains("attention_flash_simd"));
        assert!(names.contains("argmax_rows_simd"));
        assert!(names.contains("argmax_blocks_simd"));
        assert!(names.contains("argmax_final_simd"));
        assert!(names.contains("causal_conv_step"));
        assert!(names.contains("packed_linear_gemv"));
        assert!(names.contains("packed_pair_gemv"));
        assert!(names.contains("dense_linear_gemv"));
        assert!(names.contains("packed_linear_mma"));
        assert!(names.contains("packed_pair_mma"));
        assert!(names.contains("dense_linear_mma"));
        let additional = [
            "bitplane_prep",
            "bitplane_screen",
            "bitplane_seed",
            "bitplane_emit",
            "bitplane_exact",
            "bitplane_final",
            "bitplane_linear",
            "bitplane_gather",
            "rms_norm_add",
            "rms_norm_add_simd32",
            "sigmoid_gate_heads",
            "layer_norm",
            "layer_norm_simd32",
            "add_bias",
            "gelu",
            "silu_elementwise",
            "conv2d_3x3_stride2",
        ];
        for name in additional {
            assert!(names.contains(name), "{name}");
        }
        assert_eq!(
            names.len(),
            legacy.len() + tiled.len() + 15 + additional.len()
        );
    }
}
