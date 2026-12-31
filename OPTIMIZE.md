# Kernel Optimization Principles

Start with an operation, shape and device, then measure one change at a time. Apply the principles below as hypotheses, not as universal dispatch rules. Read [architecture](docs/architecture.md), [the development procedure](docs/procedure.md), and [the hill-climbing loop](HILL_CLIMB.md) alongside this guide.

## 1. Five first principles

### Classify the physical bottleneck first (Roofline)
Check for three common limits. A shape can move between them as the backend, precision or number of rows changes.

- **Memory-bandwidth bound** (for example `T=1..7` decode GEMV, wide LM heads, RMSNorm, argmax, elementwise): estimate actual bytes moved, including scale streams and intermediate results. Check memory-level parallelism.
  - Reuse activations across multiple output rows per SIMD/warp (4 rows/SIMD cuts activation traffic 4x).
  - Issue packed weight loads first (`pw[4]`) before FMAs so DRAM fetches overlap in flight.
  - Fuse adjacent low-intensity ops (`add + rms_norm`, `qk_norm + rope`, `causal_conv_step`) to remove global write-then-read round-trips.
  - Stream attention with online softmax so `[T*H, K_len]` score matrices never touch global memory.
- **Compute or dequant-ALU bound** (for example `T >= 8` prefill GEMM): reusing weights across tokens can shift the bottleneck to matrix FLOPs/cycle and weight-unpack instructions.
  - Use hardware matrix units (`simdgroup_float8x8` on Metal 3, Tensor Cores on CUDA) instead of scalar inner loops.
  - Amortize weight decoding with byte lookup tables or shift-free bit-casts, and reuse group-128 scales across consecutive K sub-tiles.
- **Host, launch, or encoder-bubble bound** (many small dispatches, scratch allocations, encoder breaks):
  - Skip CPU zero-fill on scratch buffers that callers overwrite (`allocate_f32_uninit`).
  - Keep compute work inside one serial encoder: avoid inserting blit `copy()` calls mid-pass that force pipeline drains.
  - Avoid staging redundant host tables (such as duplicate cos/sin tables or dummy `[1]` segment buffers on causal attention).

### Match data geometry to the hardware's native width
The examples assume 32-lane SIMD groups on the measured Apple hardware or 32-thread warps on CUDA. Don't assume a 32-lane subgroup in portable WGSL.

- **Never put 1 thread on a wide reduction**: spread reductions over `K=1024..4608` or `V=42030` across 32 or 256 lanes.
- **Match workgroup size to the active dimension**: launching 256 threads for `head_dim=64` leaves 75% of lanes idle during V-accumulation. Sizing to 64 threads lifts lane utilization from 25% to 100%.
- **Exploit register symmetry when `dim` is a small multiple of 32**: for `qk_norm_rope` at `head_dim=64`, 32 lanes holding 2 elements each means lane `i` holds both `x[i]` and `x[i + 32]` in registers, eliminating shuffles, shared memory, and barriers.
- **Align lane stride to the quantization group size (128)**: giving each lane 16 weights (NF4/INT8) or 32 weights (ternary) guarantees every lane's chunk stays inside one group-128 scale block, removing boundary branches and duplicate scale loads.
- **Saturate all GPU cores on narrow outer dimensions**: at `T=1`, 1 workgroup per argmax row puts 42k logits on 1 core while the rest sit idle. Two-pass chunking (for example 1024 elements/workgroup) lights up the entire GPU.

### Push communication down the memory hierarchy
Look for opportunities to share data closer to the consumer, accounting for register pressure and synchronization:
`Global DRAM -> L1/L2 (via co-scheduling) -> Threadgroup/Shared SRAM -> Registers -> Cross-lane shuffles`

- **Co-schedule consumers of the same data**: placing all `G` GQA query heads of a KV head in one threadgroup lets them share the same K/V rows while hot in L1.
- For short batches of dense matrix-vector products, group neighboring blocks by weight tile. Varying the token first lets L2 serve repeated reads before a large matrix displaces the tile.
- **Prefer 1-barrier redundant SIMD reductions over 2-barrier broadcasts**: after each SIMD group stores `partials[sg]` and hits one barrier, every SIMD group independently computes `simd_sum(lane < NS ? partials[lane] : 0.0)` in registers instead of waiting on a leader reduce + second barrier + broadcast.
- **Pack multi-row reductions into one butterfly**: reducing 4 rows with butterfly halving takes 6 `simd_shuffle_xor` ops instead of 4x5 = 20, and leaves lanes `0..3` holding the 4 final sums for a coalesced store.

### Amortize expensive instructions and turn branches into bit-math
Inspect the innermost loop for the heaviest instruction and either run it less often, move it to a faster pipe, or reformulate it with bit-ops:

- **Share work across independent outputs**: in attention, loop over visible keys before value dimensions. Apply each probability to the whole value row without changing the key order of any sum. For ordered CPU softmax, reuse a bounded prefix of scores and exponentials across passes. Measure both short windows and contexts that exceed the buffer.
  - For ordered CPU dot products, interleave independent columns instead of splitting a reduction. Measure narrow outputs and scalar tails as well as full tiles.
- **Coarsen rescaling**: unrolling 4 K/V steps in online-softmax attention cuts `exp` and accumulator rescaling by 4x.
- **Use IEEE-754 bit representations for branchless reductions and dequant**:
  - Mapping floats to monotonic `uint` keys turns `NaN`/`±Inf` poisoning, `-0.0`/`+0.0` canonicalization, and lowest-index tie-breaking into branchless `simd_max` + `simd_min`.
  - For CPU finite checks, reduce unsigned magnitude bits over fixed-size blocks and branch between blocks. Count bytes checked separately from bytes copied when timing partial transfers.
  - `0x6400` FP16 bit-casting can decode signed INT8 without int-to-float casts (FP16 represents every integer up to 2048 exactly).
- **Guard the register file**: aggressive outer-loop unrolling causes silent register spills to device memory that destroy bandwidth-bound kernels. Use `#pragma clang loop unroll(disable)` (or `#pragma unroll 1`) on outer K-loops when registers are tight.

### Schedule for the wave tail, not the average
GPU wall time is dictated by the slowest finishing wave, not average work per block. In causal prefill attention, token `T-1` does `T`x more work than token `0`. Launching `token = T - 1 - group.y` runs the heaviest blocks first so tiny blocks pack cleanly into the wave tail.

## 2. The non-brute-force optimization loop

1. **Measure dispatch counts and time breakdown first**: don't spend effort on a 1% op.
2. **Compute the physical ceiling**: compare measured time against `bytes / peak_bandwidth` (decode/norms/attention) or `FLOPs / peak_TFLOPS` (prefill GEMM). The gap tells you which bottleneck you're actually hitting.
3. **Choose a hypothesis from the measurements**: occupancy and lane utilization; traffic, fusion and scratch round-trips; matrix instructions, decoding and scale reuse; or synchronization, unrolling and tail scheduling. Don't multiply gains from independent experiments.
4. **Freeze a baseline release binary before editing**: copy the baseline `minifield-eval` executable to a scratch path outside Git so A/B runs compare identical inputs and thermal state without rebuilding `main`.
5. **One hypothesis per commit, strict keep-or-revert**: land one cohesive conventional commit per kernel, verify hardware parity + `clippy` + `fmt`, and drop or gate behind an opt-in option anything that doesn't improve latency or peak memory.

## 3. Cross-backend transfer guide

### Ideas to remeasure on each backend

Sharing an `InferenceOps` operation doesn't imply a common kernel. Qualify native MSL, WGSL through WGPU, browser WebGPU and native CUDA separately.
- Online-softmax attention without global score buffers, GQA head-group co-scheduling, 4x K/V unrolling, and reversed causal scheduling.
- Butterfly-halving multi-row SIMD/warp reductions, single-barrier dual-SIMD reductions, and sortable-uint parallel argmax.
- Fused `add + rms_norm`, register-paired `qk_norm + rope`, blit-free short-conv steps, reads-first weight loads, and group-128 aligned lane strides.

### Hardware-specific trade-offs
The following CUDA measurements are historical kernel comparisons on an RTX A4000 (48 SMs, `sm_86`), not end-to-end estimates or results for other devices. For a separate native WGPU study see [FFN prefill experiments](docs/ffn-prefill-experiments.md).

- **Byte lookup tables**: a 256-entry threadgroup table on Apple hardware doesn't transfer directly to CUDA. Random `__shared__` indices can cause bank conflicts. A 16-entry register table (`__shfl_sync(0xffffffffu, nf4_lut, nibble)` with all lanes convergent) avoids shared memory for NF4. Ternary uses bit operations and INT8 loads 16 bytes per lane via `uint4`. The `2048x7680` SwiGLU pair measurement reached ~470 GB/s effective bandwidth (16x the scalar path).
- **Matrix precision**: Metal's `simdgroup_float8x8` and CUDA's `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` have different input precision. For the latter, split activations into `hi = f16(x)` and `lo = f16(x - f32(hi))` with FP32 scaling per group of 128. Unscaled INT8 (`[-127,127]`) and ternary levels are FP16-exact (`A_hi*B + A_lo*B`); NF4 also needs the weight correction `A_hi*B_lo`. Check error against FP32, not just winning indices. At `T=128`, `2048x7680` INT8 SwiGLU pairs went from 363.3 ms scalar to 0.697 ms (~521x, 23+ TFLOP/s).
- **Narrow decode**: at `T=1`, small `N <= 2048` or `kv_heads=4` can leave SMs idle. Split-K attention (`effective_len >= 256`) and 4-warp-per-row split-K GEMV expose more parallel work. The `T=1, W=256, D=128` GQA measurement fell from 2.695 ms to 0.033 ms (~81.7x).
- **CUDA flash attention for `D=32/64/96/128/160`**: strided-32 ownership (`lane + i * 32` for `i in 0..D/32`) lets each warp cover a head with no shared memory or barriers. For `qk_norm_rope` at `D=96`, three elements per lane and two `__shfl_sync(..., lane ^ 16)` shuffles pair `(c, c + 48)`. A specialized dispatch set isn't a model schema.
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
2. Filter out hardware-tier or operation mismatches upfront (for example Metal 4-only matrix operations when targeting Metal 3, or expert routing for a dense FFN).
3. Test representative shapes, not a preset: `H=1024`, `D=64`, 16 query heads, 8 KV heads, `conv_width=3`, group-128 ternary/NF4/INT8 and dense F32. Also exercise `heads * D != H`, partial rotary dimensions, and sliding windows shorter than the input chunk.
4. Record what was skipped and why in the pull request, and add attribution in [THIRD_PARTY.md](THIRD_PARTY.md) on the same branch.
