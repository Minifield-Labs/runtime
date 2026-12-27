# Minifield Runtime

Local LFM2 and LFM3 inference in Rust, with CPU, WebGPU, independent native Metal, and independent native CUDA backends. The runtime loads dense or packed weights, tokenizes input, runs generation, classification, or voice turn detection, and supports reusable prefixes and constrained decoding.

This is an early implementation with tested numerical paths and explicit limits. Hardware support and model quality require evidence for the actual bundle and device. Trained weights and a finished product integration aren't included.

## Start here

The repository pins Rust 1.89.0, including rustfmt, Clippy, and the WASM target. Portable checks also use Python 3.11+, uv, and Node.js 22+.

```sh
npm ci
scripts/check.sh quick
scripts/check.sh ci
```

`ci` runs portable tests, lints, contracts, JavaScript, and converter checks. GPU and browser qualification require actual hardware. See [the development procedure](docs/procedure.md).

Run a local language-model bundle on the CPU:

```sh
printf 'Hello' | cargo run --release --locked -p minifield-infer -- --model-dir /absolute/model --bos true --max-output-tokens 12 --max-context-tokens 64
```

The directory must contain `config.json`, `model.safetensors`, and `tokenizer/tokenizer.json`. The CLI consumes the prompt exactly as supplied. Callers own chat templates and product policy.

Use the [evaluation host](crates/evaluation-host/README.md) for complete classifier/pointer predictions and independent native Metal/WGPU comparisons. Use [bundle qualification](tools/qualification/README.md) for GPU classification and matched quantization benchmarks, [the browser harness](web/README.md) for WASM execution, and [offline converters](tools/converters/README.md) for packaging or explicitly requested quantization.

## Repository map

| Path | Responsibility |
| --- | --- |
| `crates/engine-api` | Finite operation, tensor, ownership, completion, and resource contracts |
| `crates/backend-cpu` | Scalar reference implementation and packed arithmetic |
| `crates/backend-wgpu` | WebGPU storage, WGSL dispatch, completion, and diagnostics |
| `crates/backend-metal` | Independent native Metal storage, MSL dispatch, and completion |
| `crates/backend-cuda` | Independent native CUDA storage, NVRTC JIT, cuBLAS/MMA dispatch, and completion |
| `crates/kernels-simd` | Isolated portable SIMD kernel work |
| `crates/executor-core` | Bounded loader, LFM2/LFM3 execution, voice turn detection, classification, and prefix state |
| `crates/text-tokenizer` | Bounded BPE assets, tokenization, and incremental decoding |
| `crates/text-generation` | Bounded generation and candidate/choice scoring |
| `crates/json-grammar` | Byte-level decoding constraints and token masks |
| `crates/decoding-protocol` | Schema validation, framing, and deterministic teacher traces |
| `crates/infer-cli` | Native plaintext host |
| `crates/runtime-telemetry` | Content-free inference records and work measurement |
| `crates/evaluation-host` | Frozen-request native classifier/pointer host and `minifield-voice-bench` |
| `web` | WASM bindings and browser development harness |
| `tools/converters` | Independent Python conversion package |
| `tools/qualification` | Native bundle correctness and timing reports |
| `tools/quant-reference` | Separate MFQ8/Q4 compatibility reference |
| `contracts`, `examples` | Pinned contracts and compact synthetic fixtures |
| `docs/research` | Historical plans and research proposals |

## Supported execution

The active models are LFM2 and LFM3 (including the 24L text backbone, 17L audio encoder with 8x Conv2d downsampler, audio projector, Detector E `minifield.turn-compressed/1` streaming turn-detection path, and LFM3-Audio-2B speech generation via GGUF v3 `F32`/`Q8_0` loading with optional group-128 INT8 repacking, 3L bidirectional MaskGIT Depthformer, 8L streaming LiquidCodec with mixed-radix 1280-point iSTFT, and streaming state snapshot/rollback) with the configuration subsets validated by the loaders. Dense F32/BF16/F16 assets execute as F32. Packed `minifield.ternary.v1`, `minifield.nf4.v1`, and signed `minifield.int8.v1` matrices use group-128 scales; mixed formats resolve per weight role. CPU, WebGPU, native Metal, and native CUDA implement the same `InferenceOps` contract. The complete-sequence pointer encoder uses `EncoderOps` for bidirectional attention and centered convolution.

The model file specifies weight representation. The runtime chooses compatible kernels from the backend, tensor shape, and explicit memory policy. Backend-private repacks stay in memory. Native Metal accelerates production LFM2 execution with uninitialized scratch allocation, zero-barrier GQA online-softmax flash attention, sortable-uint SIMD parallel argmax, fused residual/norm/RoPE/short-convolution kernels, 4-row/SIMD coalesced quantized and dense GEMV (with threadgroup byte lookup tables, FP16 bit-cast INT8 decoding, and butterfly reductions), and `simdgroup_float8x8` prefill GEMM. Native CUDA compiles embedded kernels in memory via dynamically loaded `libcuda.so.1` and `libnvrtc.so.12` (zero external crates.io dependencies), adding a power-of-two device scratch pool, zero-SMEM warp-32 FlashAttention (`D=32/64/96/128`, causal, sliding-window, and bidirectional) with Split-K FlashDecoding, two-pass sortable-uint argmax, fused LFM3 sandwich norms and partial-RoPE QK kernels, coalesced quantized GEMV (with 16-lane warp-shuffle NF4 LUTs and Split-K), dynamic `libcublas.so.12` dense SGEMM, and SM 86 Dual-Half FP22 Tensor Core MMA (`mma.sync.aligned.m16n8k16`) with per-group-128 FP32 scaling. WebGPU uses single-pass online-softmax attention for bidirectional encoder GQA without a global scores buffer. Experimental kernels require a Cargo feature and typed selection. See [architecture](docs/architecture.md).

Native Metal and WGPU-through-Metal are independently exercised on a reference Apple device. Native CUDA is exercised on Linux NVIDIA RTX A4000 (`sm_86`). Run `scripts/check.sh gpu` for WGPU, `scripts/check.sh gpu-metal` for native Metal, and `scripts/check.sh gpu-cuda` for native CUDA. Other GPU families, browser compatibility, and actual model bundles need their own qualification. General model imports and mobile compatibility matrices remain future work.

## Boundaries

Browser bindings and the native CLI report completed inference statistics to the configured
VictoriaLogs endpoint. See [runtime telemetry](docs/runtime-telemetry.md) for the complete
record, deployment opt-out, custom endpoints, and native library integration.

Runtime owns inference and its evidence. Applications own authorization, tool execution, UI, and product sessions. Training owns optimizer state, QAT, evaluation datasets, and release metadata. Converters operate offline; Rust builds never invoke Python.

This is a standalone repository with no sibling source imports. Weights, customer data, generated reports, and logs stay outside Git. See [contributing](CONTRIBUTING.md), [security reporting](SECURITY.md), and [third-party notices](THIRD_PARTY.md).
