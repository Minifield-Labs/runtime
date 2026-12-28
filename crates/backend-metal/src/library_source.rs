//! Exact shader inputs shared by Cargo's offline compiler and the native bridge.

pub(crate) const fn library_source() -> &'static str {
    concat!(
        include_str!("kernels.metal"),
        "\n",
        include_str!("shaders/packed_tile8.metal"),
        "\n",
        include_str!("shaders/attention_flash.metal"),
        "\n",
        include_str!("shaders/argmax_simd.metal"),
        "\n",
        include_str!("shaders/fused_ops.metal"),
        "\n",
        include_str!("shaders/packed_gemv.metal"),
        "\n",
        include_str!("shaders/mma_gemm.metal"),
        "\n",
        include_str!("shaders/kv.metal"),
        "\n",
        include_str!("shaders/bitplane.metal"),
    )
}
