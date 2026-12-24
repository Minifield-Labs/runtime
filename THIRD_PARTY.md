# Third-party notices

The project source is MIT licensed. Dependencies retain their own licenses, recorded in their packages and Cargo/Python lockfiles.

`tools/quant-reference` contains Q4 and MFQ8 reference code adapted from Wires (`unrvl-embdb`). Its original MIT notice is preserved in [LICENSE](tools/quant-reference/LICENSE). The [transfer audit](docs/wires-audit.md) and [source digests](docs/wires-provenance.json) identify the source snapshot and changes. This tool supports an existing training compatibility probe; it isn't an inference backend.

Kernel algorithms in `crates/backend-metal` and `crates/backend-wgpu` adapt techniques from three MIT-licensed repositories:

- [nanoattention](https://github.com/justrach/nanoattention) (MIT): 256-entry threadgroup byte lookup tables, IEEE-754 FP16 bit-cast INT8 decoding, reversed causal query scheduling, and fused norm/RoPE/short-convolution layouts.
- [inferrax](https://github.com/erfanzar/inferrax) (MIT): zero-barrier GQA-group online-softmax flash attention, sortable-uint argmax key encoding, 4-row/SIMD group-128 quantized GEMV, and SRAM-aliased `simdgroup_float8x8` SwiGLU epilogues.
- [mlxfast-qwen4-35b-a3b-engine](https://github.com/Layr-Labs/mlxfast-qwen4-35b-a3b-engine) (MIT, including MLX and Eigen Labs MIT components): butterfly-halving 4-row SIMD reductions, reads-first weight loading, single-barrier dual-SIMD reductions, and two-pass multi-workgroup argmax chunking.

Model weights, tokenizers, datasets, and external oracle assets aren't included under this repository's license. Synthetic fixtures created by this repository are identified as such. A converter records source identity and hashes; that record doesn't grant rights to redistribute a source model.
