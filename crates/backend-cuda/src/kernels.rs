//! Finite native CUDA entry-point registry. Names are also raw dispatch-counter keys.

// Keep the launch index, module lookup and dispatch-counter name in lockstep.
macro_rules! kernels {
    ($($(#[$attr:meta])* $variant:ident = $index:literal => $symbol:literal,)+) => {
        #[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
        #[repr(usize)]
        pub(crate) enum Kernel {
            $($(#[$attr])* $variant = $index,)+
        }

        impl Kernel {
            #[cfg(any(target_os = "linux", test))]
            pub(crate) const ALL: [Self; [$($symbol,)+].len()] = [$(Self::$variant,)+];

            pub(crate) const fn name(self) -> &'static str {
                match self {
                    $(Self::$variant => $symbol,)+
                }
            }
        }
    };
}

kernels! {
    Elementwise = 0 => "elementwise",
    RectCopy = 1 => "rect_copy",
    Gather = 2 => "gather",
    Columns = 3 => "columns",
    ArgmaxRows = 4 => "argmax_rows",
    DenseLinear = 5 => "dense_linear",
    PackedGather = 6 => "packed_gather",
    PackedLinear = 7 => "packed_linear",
    PackedPair = 8 => "packed_pair",
    RmsNorm = 9 => "rms_norm",
    AddRmsNorm = 10 => "add_rms_norm",
    RmsNormAdd = 11 => "rms_norm_add",
    Rotary = 12 => "rotary",
    QkNormRope = 13 => "qk_norm_rope",
    Attention = 14 => "attention",
    CausalConv = 15 => "causal_conv",
    ConvHistory = 16 => "conv_history",
    CenteredConv = 17 => "centered_conv",
    SigmoidGateHeads = 18 => "sigmoid_gate_heads",
    LayerNorm = 19 => "layer_norm",
    AddBias = 20 => "add_bias",
    Gelu = 21 => "gelu",
    Silu = 22 => "silu",
    #[allow(dead_code)]
    Conv2dStride2 = 23 => "conv2d_3x3_stride2",
    AttentionFlashWarp = 24 => "attention_flash_warp",
    AttentionFlashSplitk = 25 => "attention_flash_splitk",
    AttentionFlashReduce = 26 => "attention_flash_reduce",
    ArgmaxRowsWarp = 27 => "argmax_rows_warp",
    ArgmaxBlocksWarp = 28 => "argmax_blocks_warp",
    ArgmaxFinalWarp = 29 => "argmax_final_warp",
    RmsNormWarp = 30 => "rms_norm_warp",
    RmsNormWarp32 = 31 => "rms_norm_warp32",
    AddRmsNormWarp = 32 => "add_rms_norm_warp",
    RmsNormAddWarp = 33 => "rms_norm_add_warp",
    QkNormRopeWarp = 34 => "qk_norm_rope_warp",
    CausalConvFused = 35 => "causal_conv_fused",
    LayerNormWarp = 36 => "layer_norm_warp",
    SigmoidGateHeadsVec4 = 37 => "sigmoid_gate_heads_vec4",
    AddBiasVec4 = 38 => "add_bias_vec4",
    GeluVec4 = 39 => "gelu_vec4",
    SiluVec4 = 40 => "silu_vec4",
    Conv2dStride2Tiled = 41 => "conv2d_3x3_stride2_tiled",
    PackedLinearGemv = 42 => "packed_linear_gemv",
    PackedPairGemv = 43 => "packed_pair_gemv",
    PackedLinearGemvK4 = 44 => "packed_linear_gemv_k4",
    PackedPairGemvK4 = 45 => "packed_pair_gemv_k4",
    DenseLinearGemv = 46 => "dense_linear_gemv",
    PackedLinearMma = 47 => "packed_linear_mma",
    PackedPairMma = 48 => "packed_pair_mma",
    DenseLinearGemm = 49 => "dense_linear_gemm",
    Int8Quantize = 50 => "int8_quantize",
    Int8LinearDp4a = 51 => "int8_linear_dp4a",
    Int8PairDp4a = 52 => "int8_pair_dp4a",
    Int8LinearMma = 53 => "int8_linear_mma",
    Int8PairMma = 54 => "int8_pair_mma",
    GreedyGather = 55 => "greedy_gather",
    GreedyPackedGather = 56 => "greedy_packed_gather",
    GreedyRotary = 57 => "greedy_rotary",
    GreedyQkNormRope = 58 => "greedy_qk_norm_rope",
    GreedyQkNormRopeWarp = 59 => "greedy_qk_norm_rope_warp",
    KvAppend = 60 => "kv_append",
    GreedyAttention = 61 => "greedy_attention",
    GreedyAttentionFlashWarp = 62 => "greedy_attention_flash_warp",
    GreedyAttentionFlashSplitk = 63 => "greedy_attention_flash_splitk",
    KvAppendInt8 = 64 => "kv_append_int8",
    KvAppendInt8Indirect = 65 => "kv_append_int8_indirect",
    AttentionFlashInt8 = 66 => "attention_flash_int8",
    GreedyKvAppendInt8 = 67 => "greedy_kv_append_int8",
    GreedyAttentionFlashInt8 = 68 => "greedy_attention_flash_int8",
    BitplanePrep = 69 => "bitplane_prep",
    BitplaneScreen = 70 => "bitplane_screen",
    BitplaneSeed = 71 => "bitplane_seed",
    BitplaneEmit = 72 => "bitplane_emit",
    BitplaneExact = 73 => "bitplane_exact",
    BitplaneFinal = 74 => "bitplane_final",
    BitplaneLinear = 75 => "bitplane_linear",
    BitplaneGather = 76 => "bitplane_gather",
    CenteredGluConv = 77 => "centered_glu_conv",
    PackedLinearGemvB2 = 78 => "packed_linear_gemv_b2",
    PackedLinearGemvB3 = 79 => "packed_linear_gemv_b3",
    PackedLinearGemvB4 = 80 => "packed_linear_gemv_b4",
    PackedLinearGemvK4B2 = 81 => "packed_linear_gemv_k4_b2",
    PackedLinearGemvK4B3 = 82 => "packed_linear_gemv_k4_b3",
    PackedLinearGemvK4B4 = 83 => "packed_linear_gemv_k4_b4",
    PackedPairGemvB2 = 84 => "packed_pair_gemv_b2",
    PackedPairGemvB3 = 85 => "packed_pair_gemv_b3",
    PackedPairGemvB4 = 86 => "packed_pair_gemv_b4",
    PackedPairGemvK4B2 = 87 => "packed_pair_gemv_k4_b2",
    PackedPairGemvK4B3 = 88 => "packed_pair_gemv_k4_b3",
    PackedPairGemvK4B4 = 89 => "packed_pair_gemv_k4_b4",
    PrefixRotary = 90 => "prefix_rotary",
    CausalDepthwiseSilu = 91 => "causal_depthwise_silu",
    CausalFilterHistory = 92 => "causal_filter_history",
    GatedDelta = 93 => "gated_delta",
    SoftmaxTopk = 94 => "softmax_topk",
    IndexedLinearDense = 95 => "indexed_linear_dense",
    IndexedLinearNf4 = 96 => "indexed_linear_nf4",
    WeightedRows = 97 => "weighted_rows",
    TemporalWindows = 98 => "temporal_windows",
    Relu = 99 => "relu",
    MeanPoolRows = 100 => "mean_pool_rows",
    SignalLeakyRelu = 101 => "signal_leaky_relu",
    SignalMish = 102 => "signal_mish",
    SignalGeluTanh = 103 => "signal_gelu_tanh",
    SignalSnake = 104 => "signal_snake",
    NormalizeRows = 105 => "normalize_rows",
    ModulateNormalizeRows = 106 => "modulate_normalize_rows",
    ModulateResidualRows = 107 => "modulate_residual_rows",
    RelativeAttention = 108 => "relative_attention",
    PreciseNormalizedElu = 109 => "precise_normalized_elu",
    PreciseAbsolute = 110 => "precise_absolute",
    HarmonicSource = 111 => "harmonic_source",
    SignalTanh = 112 => "signal_tanh",
    CenteredSpectrum = 113 => "centered_spectrum",
    CenteredWaveform = 114 => "centered_waveform",
    PrefixMinRows = 115 => "prefix_min_rows",
    Dense16Linear = 116 => "dense16_linear",
    Dense16LinearGemv = 117 => "dense16_linear_gemv",
    Dense16LinearGemm = 118 => "dense16_linear_gemm",
    Dense16Gather = 119 => "dense16_gather",
    GreedyDense16Gather = 120 => "greedy_dense16_gather",
    Dense16LinearGemmSliced = 121 => "dense16_linear_gemm_sliced",
    DenseGatherOne = 122 => "dense_gather_one",
    RectGather = 123 => "rect_gather",
}

#[cfg(any(target_os = "linux", test))]
pub(crate) fn library_source() -> String {
    let baseline = include_str!("kernels.cu");
    let flash = include_str!("shaders/attention_flash.cu");
    let relative = include_str!("shaders/relative_attention.cu");
    let argmax = include_str!("shaders/argmax_warp.cu");
    let fused = include_str!("shaders/fused_ops.cu");
    let delta = include_str!("shaders/delta.cu");
    let signal = include_str!("shaders/signal.cu");
    let precise = include_str!("shaders/precise.cu");
    let spectrum = include_str!("shaders/spectrum.cu");
    let gemv = include_str!("shaders/packed_gemv.cu");
    let routing = include_str!("shaders/routing.cu");
    let mma = include_str!("shaders/mma_gemm.cu");
    let dense16 = include_str!("shaders/dense16.cu");
    let kv = include_str!("shaders/kv.cu");
    let int8 = include_str!("shaders/int8_gemv.cu");
    let int8_mma = include_str!("shaders/int8_mma.cu");
    let greedy = include_str!("shaders/greedy.cu");
    let bitplane = include_str!("shaders/bitplane.cu");
    let gather = concat!(include_str!("shaders/rect_gather.cu"), "\n");
    let diagnostics = if cfg!(test) {
        "#define BITPLANE_INTERVAL_TEST"
    } else {
        ""
    };
    [
        baseline,
        flash,
        relative,
        argmax,
        fused,
        delta,
        signal,
        precise,
        spectrum,
        gemv,
        routing,
        mma,
        int8,
        int8_mma,
        greedy,
        dense16,
        kv,
        diagnostics,
        bitplane,
        gather,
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
