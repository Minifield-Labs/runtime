# Kernel Optimization Principles

Don't optimize by brute-forcing random kernel variants. Most high-impact speedups across Metal, WebGPU, CUDA, and CPU/NEON fall out of five first principles applied in leverage order. Read [architecture](docs/architecture.md) and [the development procedure](docs/procedure.md) alongside this guide.

## 1. Five first principles

### Classify the physical bottleneck first (Roofline)
Every op lives in one of three regimes. Optimizing the wrong regime wastes time:

- **Memory-bandwidth bound** (`T=1..7` decode GEMV, wide LM heads, RMSNorm, argmax, elementwise): arithmetic intensity is ~1-2 FLOPs/byte. Only **total bytes moved** and **memory-level parallelism (MLP)** matter.
  - Reuse activations across multiple output rows per SIMD/warp (4 rows/SIMD cuts activation traffic 4x).
  - Issue packed weight loads first (`pw[4]`) before FMAs so DRAM fetches overlap in flight.
  - Fuse adjacent low-intensity ops (`add + rms_norm`, `qk_norm + rope`, `causal_conv_step`) to remove global write-then-read round-trips.
  - Stream attention with online softmax so `[T*H, K_len]` score matrices never touch global memory.
- **Compute or dequant-ALU bound** (`T >= 8` prefill GEMM): reusing weights across tokens pushes the bottleneck to matrix FLOPs/cycle and weight-unpack instructions.
  - Use hardware matrix units (`simdgroup_float8x8` on Metal 3, Tensor Cores on CUDA) instead of scalar inner loops.
  - Amortize weight decoding with byte lookup tables or shift-free bit-casts, and reuse group-128 scales across consecutive K sub-tiles.
- **Host, launch, or encoder-bubble bound** (many small dispatches, scratch allocations, encoder breaks):
  - Skip CPU zero-fill on scratch buffers that callers overwrite (`allocate_f32_uninit`).
  - Keep compute work inside one serial encoder: avoid inserting blit `copy()` calls mid-pass that force pipeline drains.
  - Avoid staging redundant host tables (such as duplicate cos/sin tables or dummy `[1]` segment buffers on causal attention).

### Match data geometry to the hardware's native width
GPUs execute in 32-lane SIMD groups (Metal) or 32-thread warps (CUDA). The biggest first-order gains come from eliminating idle lanes and awkward boundaries:

- **Never put 1 thread on a wide reduction**: spread reductions over `K=1024..4608` or `V=42030` across 32 or 256 lanes.
- **Match workgroup size to the active dimension**: launching 256 threads for `head_dim=64` leaves 75% of lanes idle during V-accumulation. Sizing to 64 threads lifts lane utilization from 25% to 100%.
- **Exploit register symmetry when `dim` is a small multiple of 32**: for `qk_norm_rope` at `head_dim=64`, 32 lanes holding 2 elements each means lane `i` holds both `x[i]` and `x[i + 32]` in registers, eliminating shuffles, shared memory, and barriers.
- **Align lane stride to the quantization group size (128)**: giving each lane 16 weights (NF4/INT8) or 32 weights (ternary) guarantees every lane's chunk stays inside one group-128 scale block, removing boundary branches and duplicate scale loads.
- **Saturate all GPU cores on narrow outer dimensions**: at `T=1`, 1 workgroup per argmax row puts 42k logits on 1 core while the rest sit idle. Two-pass chunking (for example 1024 elements/workgroup) lights up the entire GPU.

### Push communication down the memory hierarchy
Each step down is ~5-20x cheaper and removes synchronization:
`Global DRAM -> L1/L2 (via co-scheduling) -> Threadgroup/Shared SRAM -> Registers -> Cross-lane shuffles`

- **Co-schedule consumers of the same data**: placing all `G` GQA query heads of a KV head in one threadgroup lets them share the same K/V rows while hot in L1.
- **Prefer 1-barrier redundant SIMD reductions over 2-barrier broadcasts**: after each SIMD group stores `partials[sg]` and hits one barrier, every SIMD group independently computes `simd_sum(lane < NS ? partials[lane] : 0.0)` in registers instead of waiting on a leader reduce + second barrier + broadcast.
- **Pack multi-row reductions into one butterfly**: reducing 4 rows with butterfly halving takes 6 `simd_shuffle_xor` ops instead of 4x5 = 20, and leaves lanes `0..3` holding the 4 final sums for a coalesced store.

### Amortize expensive instructions and turn branches into bit-math
Inspect the innermost loop for the heaviest instruction and either run it less often, move it to a faster pipe, or reformulate it with bit-ops:

- **Coarsen rescaling**: unrolling 4 K/V steps in online-softmax attention cuts `exp` and accumulator rescaling by 4x.
- **Use IEEE-754 bit representations for branchless reductions and dequant**:
  - Mapping floats to monotonic `uint` keys turns `NaN`/`±Inf` poisoning, `-0.0`/`+0.0` canonicalization, and lowest-index tie-breaking into branchless `simd_max` + `simd_min`.
  - `0x6400` FP16 bit-casting decodes signed INT8 on the 2x-throughput FP16 pipe with zero int-to-float casts (exact for all integers up to 2048).
- **Guard the register file**: aggressive outer-loop unrolling causes silent register spills to device memory that destroy bandwidth-bound kernels. Use `#pragma clang loop unroll(disable)` (or `#pragma unroll 1`) on outer K-loops when registers are tight.

### Schedule for the wave tail, not the average
GPU wall time is dictated by the slowest finishing wave, not average work per block. In causal prefill attention, token `T-1` does `T`x more work than token `0`. Launching `token = T - 1 - group.y` runs the heaviest blocks first so tiny blocks pack cleanly into the wave tail.

## 2. The non-brute-force optimization loop

1. **Measure dispatch counts and time breakdown first**: don't spend effort on a 1% op.
2. **Compute the physical ceiling**: compare measured time against `bytes / peak_bandwidth` (decode/norms/attention) or `FLOPs / peak_TFLOPS` (prefill GEMM). The gap tells you which bottleneck you're actually hitting.
3. **Attack bottlenecks in leverage order**:
   1. Occupancy, parallelism, and lane utilization (typically 3x-10x).
   2. Memory traffic, op fusion, and eliminating scratch round-trips (typically 1.5x-3x).
   3. Hardware MMA, dequant representation, and scale reuse (typically 1.3x-2.5x).
   4. Barrier/shuffle count, unrolling, and tail scheduling (typically 1.05x-1.3x).
4. **Freeze a baseline release binary before editing**: copy the baseline `minifield-eval` executable to a scratch path outside Git so A/B runs compare identical inputs and thermal state without rebuilding `main`.
5. **One hypothesis per commit, strict keep-or-revert**: land one cohesive conventional commit per kernel, verify hardware parity + `clippy` + `fmt`, and drop or gate behind an opt-in option anything that doesn't improve latency or peak memory.

## 3. Cross-backend transfer guide

### Transfers nearly 1:1 (Metal, WebGPU, CUDA)
- Online-softmax attention without global score buffers, GQA head-group co-scheduling, 4x K/V unrolling, and reversed causal scheduling.
- Butterfly-halving multi-row SIMD/warp reductions, single-barrier dual-SIMD reductions, and sortable-uint parallel argmax.
- Fused `add + rms_norm`, register-paired `qk_norm + rope`, blit-free short-conv steps, reads-first weight loads, and group-128 aligned lane strides.

### Hardware-specific trade-offs
- **256-entry shared-memory byte LUTs**: fast on Apple Silicon threadgroup SRAM, but random byte-indexed `__shared__` lookups suffer heavy 32-way bank conflicts on CUDA. On CUDA (verified on RTX A4000 SM 86), 16-lane warp-shuffle register LUTs (`__shfl_sync(0xffffffffu, nf4_lut, nibble)`, keeping all 32 lanes convergent) eliminate shared memory and bank conflicts completely, while ternary decodes branchlessly with bit-ops and INT8 loads 16 bytes per lane via `uint4` (reaching ~470 GB/s effective bandwidth on `2048x7680` SwiGLU pairs, 16x over scalar).
- **Matrix hardware precision and Dual-Half FP22**: Apple Silicon `simdgroup_float8x8` gives exact FP32 inputs and accumulation. CUDA SM 86 FP16 Tensor Cores (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`) run 4x-8x faster than FP32 SIMT, and splitting activations into Dual-Half FP22 (`hi = cvt.rn.f16.f32(x)`, `lo = cvt.rn.f16.f32(x - float(hi))`) with per-group-128 FP32 scaling delivers ~22-bit mantissa accuracy at 23+ TFLOP/s (521x over scalar on `T=128` `2048x7680` INT8 SwiGLU pairs: 363.3 ms to 0.697 ms). Unscaled INT8 (`[-127..127]`) and ternary (`{-1, 0, 1}`) are exact in FP16 so they need only 2 MMA passes (`A_hi*B + A_lo*B`); NF4 levels are not FP16-exact, so adding `B_lo` (`A_hi*B_lo`) for `format == 1` preserves <1e-5 parity with zero cost to INT8 or ternary.
- **48-SM saturation on narrow decode shapes**: on discrete GPUs like RTX A4000 (48 SMs), `T=1` decode with small `N <= 2048` or `kv_heads = 4` underutilizes the chip. Split-K FlashDecoding (`attention_flash_splitk` + `attention_flash_reduce` for `T=1, effective_len >= 256`) and 4-warp-per-row Split-K GEMV (`packed_linear_gemv_k4` / `packed_pair_gemv_k4`) keep all 48 SMs active (cutting `T=1` `W=256` `D=128` GQA from 2.695 ms to 0.033 ms, 81.7x faster).
- **Zero-SMEM FlashAttention for `D=32/64/96/128`**: strided-32 lane ownership (`lane + i * 32` for `i in 0..D/32`) keeps 100% warp coalescing and 100% lane utilization across all four voice head dimensions (`D=32` Depthformer, `D=64` Liquid-Codec, `D=96` Audio Encoder, `D=128` LFM3 backbone) with zero shared memory and zero barriers. For `qk_norm_rope` at `D=96`, 3 elements/lane plus 2 `__shfl_sync(..., lane ^ 16)` shuffles pairs `(c, c + 48)` with zero shared memory.
- **WebGPU portability**: WGSL lacks portable matrix MMA, device-scope workgroup memory fences (needed for single-launch Split-K arrive-last), and host-visible coherent spin-gates. Keep Dawn binding read-only masks and strict control-flow uniformity in mind.
- **CPU / NEON**: prefer wide coalesced loads (`vld4q_f32`) and multiple independent accumulators to hide FMA latency, keeping a scalar reference fallback for every target.

## 4. Common performance traps

- **Silent fallback to scalar kernels**: always assert exact kernel names/counts in tests and inspect `dispatch_counts` in `minifield-eval` output.
- **Register spills**: check compiled pipeline limits (`maxTotalThreadsPerThreadgroup`, `staticThreadgroupMemoryLength`) and watch for sudden slowdowns after unrolling.
- **Shared-memory bank conflicts and SRAM bloat**: pad tile strides by `+1` or `+4` (or XOR-swizzle) to avoid bank conflicts, and alias epilogue buffers over input/weight tiles so threadgroup SRAM stays low enough for high wave occupancy.
- **Hidden encoder or host bubbles**: blit copies inside compute sequences, CPU `memset(0)` on overwritten scratch, or per-call host staging of constant tables.
- **Noisy benchmarks**: never measure cold shader compilation or single runs; always warm up, run repeated cycles (5+), report median and spread, and verify discrete outputs match baseline.

## 5. Correctness and parity guardrails

- Test awkward and boundary shapes explicitly: `T=1, 7, 8, 9, 47, 345`, non-tile-multiple `N`, `K=128, 256, 384`, wide vocab (`V=42030`), and empty or padding segments.
- **Never read masked-out values** in attention or segmented convolution: `0.0 * INFINITY` produces `NaN` and contaminates valid rows.
- Preserve exact `NaN`/`±Inf` poisoning and `-0.0`/`+0.0` lowest-index tie-breaking in argmax; keep `fast-math` disabled for norms, softmax, and reductions unless proven safe across extremes.
- Keep quantization quality evaluation separate from implementation parity (same decoded weights).

## 6. Evaluating external kernels

When auditing external repositories for kernel ideas:
1. Check license and provenance first (require permissive licenses compatible with MIT).
2. Filter out hardware-tier or architecture mismatches upfront (for example Metal 4 / M5-only MPP kernels or MoE-only routing when targeting Metal 3 / LFM2).
3. Test candidate ideas against this repository's real shapes (LFM2 `H=1024`, `D=64`, `Q=16`, `KV=8`, `conv_w=3`, group-128 ternary/NF4/INT8, dense F32).
4. Record what was skipped and why in the pull request, and add attribution in [THIRD_PARTY.md](THIRD_PARTY.md) on the same branch.
