# Third-party notices

The project source is MIT licensed. Dependencies retain their own licenses, recorded in their packages and Cargo/Python lockfiles.

`tools/quant-reference` contains Q4 and MFQ8 reference code adapted from Wires (`unrvl-embdb`). Its original MIT notice is preserved in [LICENSE](tools/quant-reference/LICENSE). The [transfer audit](docs/wires-audit.md) and [source digests](docs/wires-provenance.json) identify the source snapshot and changes. This tool supports an existing training compatibility probe; it isn't an inference backend.

Kernel algorithms in `crates/backend-metal` and `crates/backend-wgpu` adapt techniques from three MIT-licensed repositories:

- [nanoattention](https://github.com/justrach/nanoattention) (MIT): 256-entry threadgroup byte lookup tables, IEEE-754 FP16 bit-cast INT8 decoding, reversed causal query scheduling, and fused norm/RoPE/short-convolution layouts.
- [inferrax](https://github.com/erfanzar/inferrax) (MIT): zero-barrier GQA-group online-softmax flash attention, sortable-uint argmax key encoding, 4-row/SIMD group-128 quantized GEMV, and SRAM-aliased `simdgroup_float8x8` SwiGLU epilogues.
- [mlxfast-qwen4-35b-a3b-engine](https://github.com/Layr-Labs/mlxfast-qwen4-35b-a3b-engine) (MIT, including MLX and Eigen Labs MIT components): butterfly-halving 4-row SIMD reductions, reads-first weight loading, single-barrier dual-SIMD reductions, and two-pass multi-workgroup argmax chunking.

Model weights, tokenizers, datasets, and external oracle assets aren't included under this repository's license. Synthetic fixtures created by this repository are identified as such. A converter records source identity and hashes; that record doesn't grant rights to redistribute a source model.

## Shared checkpoints, paged KV, CUDA decode, suffix verification, PTX caching and split INT8 heads

The runtime independently implements techniques described by [Strata](https://github.com/Niko1221/Strata) ([MIT license](https://github.com/Niko1221/Strata/blob/main/LICENSE), blob `6687a423dde6b7aff1b748c07f5ee93ff788089c`):

- Immutable snapshot payloads, shared KV pages and tail copy-on-write.
- Group-64 paged KV, indirect append and fused attention.
- Group-128 activation quantization, signed DP4A projection kernels, signed `m16n8k32` Tensor Core prefill kernels and device-indirect CUDA graph capture and replay for greedy decode.
- CPU suffix index and copy cursor, continuation consensus, numeric progression, lazy JSON-escaped shadow suffix automaton and batched target verification.
- Opt-in CUDA PTX disk caching and aggressive clearing.
- Centered INT8 bitplanes, Cauchy-Schwarz screening and exact survivor verification. No upstream source was copied.

CUDA virtual memory chunk arithmetic alone also draws on [perence](https://github.com/PcificLtd/perence/blob/main/LICENSE). The following MIT license applies to each project:

```text
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors
Copyright (c) 2026 Pcific Marketplaces Ltd

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
