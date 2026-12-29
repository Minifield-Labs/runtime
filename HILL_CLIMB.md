# Performance Hill-Climbing Loop

Use this reusable prompt and operating loop for iterative, hardware-backed performance engineering across any backend or subsystem in `Minifield-Labs/runtime` (CUDA, native Metal, WebGPU, CPU, `executor-core`, and `minifield-serve`).

Before starting, read [AGENTS.md](AGENTS.md), [OPTIMIZE.md](OPTIMIZE.md), [ADDING_MODELS.md](ADDING_MODELS.md), [docs/architecture.md](docs/architecture.md), and [docs/procedure.md](docs/procedure.md). Follow all repository rules: keep the runtime model-agnostic, use conventional commits on feature branches, never commit to `main` or merge pull requests, update docs in the same PR, and keep build artifacts clean.

## Target environment

Fill in these four lines before starting a hill-climbing session:

- **Target backend & hardware:** `<e.g., CUDA sm_86 (RTX A4000), native Metal 3 (Apple M3), WebGPU, or CPU>`
- **Reference models & replay harness (outside Git):** `<path to local models, fixtures, and replay scripts>`
- **Persistent ledger path (outside Git):** `<e.g., <bench-dir>/perf-ledger.md>`
- **Max open stacked PRs:** `4`

## 1. Measure and profile the real deployed path first

Never guess bottlenecks from source code alone, and never optimize a synthetic micro-benchmark until a real end-to-end profile points to it.

1. **Freeze a golden F32 baseline before any edits:** Run the unmodified release binaries (`minifield-serve` over its Unix socket and `minifield-infer` or the relevant host binary) across all supported resident modalities (streaming audio, speech/codec generation, text decode, classification/routing, and conditioned encoder-decoder). Save the exact reference outputs (token IDs, logits summary, class scores, and PCM/WAV samples) under `<bench-dir>/baseline/`.
2. **Guarantee exclusive device access:** Check `nvidia-smi` or your host coordination lock before running any timed measurement or profile. Never run A/B benchmarks concurrently with another GPU job on the same device.
3. **Profile the compiled release binary at the start of every cycle:**
   - **CUDA:** `nsys profile --trace=cuda,osrt,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --osrt-threshold=1000` (avoid `--gpu-metrics-device`, which requires host counter permissions unavailable in most containers).
   - **Native Metal:** Metal System Trace / Instruments and GPU command-buffer timestamps.
   - **WebGPU / CPU:** per-stage wall-clock timing, dispatch counters, and CPU sampling (`perf` or Instruments).
4. **Separate every time component:** Break down GPU compute, memory bandwidth, host-to-device and device-to-host copies, host pinned/scratch allocations, fence/sync idle gaps, per-frame latency vs. frame count (such as leading silent frames), and cold-load time vs. steady-state resident latency. Verify directly in the trace which kernels and fast paths actually fired; never assume an opt-in flag is active.
5. **Maintain `<ledger>` outside Git:** Record current baseline and cumulative stack metrics (p50/p95 across alternating pairs), the top 3 remaining bottlenecks with exact ms share and hardware bound, open stacked PRs, and tried dead ends so failed experiments are never repeated.

## 2. Pick one surgical, high-leverage bottleneck

Run one focused optimization per branch. Prefer changes in this priority order:

1. **Eliminate pure waste first:** polling sleeps, per-call pinned or scratch host allocations, redundant fences, GPU-to-CPU-to-GPU round-trips, unused head or vocabulary compute, and unnecessary buffer copies.
2. **Wire and unify existing fast paths:** ensure `minifield-serve` and every modality actually hit the optimized kernels, VMM caches, and graph replay already in the repository.
3. **Kernel and memory-layout improvements:** only when the profiler proves the GPU is busy and bound by a real bandwidth or compute ceiling.

Prefer small, surgical, multi-modality wins over large speculative rewrites. Before editing code, write a 5-line hypothesis in `<ledger>`:

- Target bottleneck and its current ms share in the real trace
- Why the current code behaves that way (the original correctness or safety invariant you must preserve)
- Proposed change and why it generalizes to any model using those primitives
- Expected wall-clock gain and the exact A/B command that will prove or disprove it
- Any expected secondary tradeoff (such as peak scratch or cold-load behavior)

## 3. Generalization, safety, and precision rules

- **Zero model-specific logic:** Never add model names, family names, product names, or hardcoded dimensions or schedules anywhere in `runtime/`. This is enforced by `scripts/check_repository.py`. Every change must generalize to any model using those layer types or backend operations.
- **Preserve every safety invariant:** Cancellation, memory accounting, fence retirement, snapshot/restore isolation, overlapping reader exclusivity, and error quarantine are non-negotiable. Never weaken them for speed.
- **Keep precision honest:** Never loosen a numerical tolerance, skip a validation check, or silently trade accuracy for speed.
  - Bit-exact or zero-drift optimizations, as well as standard F32 parallel reductions (such as warp reductions and online softmax) that stay within existing F32 parity tolerances and preserve exact discrete outputs (token IDs, PCM samples, and argmax), belong on the default path. Don't keep a slow scalar fallback just to preserve `max_abs_delta = 0` against scalar summation order.
  - Lossy optimizations (quantized activations, approximate kernels) must remain explicitly opt-in or clearly documented, and must report exact logit, token, and audio deltas against `<bench-dir>/baseline/`.

## 4. Lean test hygiene

Tests must guard correctness and prevent silent fallbacks without bloating the repository:

- **Keep tests proportional:** Target net test lines proportional to (ideally smaller than) the production diff. Never commit model weights, audio clips, or machine-specific paths.
- **Write at most two focused checks per optimization:**
  1. One parity, edge-case, or safety test covering real boundaries (overlapping readers, wrap or growth, memory pressure/eviction, cancellation, or fault handling).
  2. One lightweight assertion proving the fast path actually ran (dispatch count, graph hit count, or pending-byte accounting) so it can't silently fall back later.
- **Test contracts, not internals:** Avoid brittle tests tied to private helper layouts. Delete obsolete code and redundant tests in the same PR.

## 5. Alternating A/B verification and keep/discard bar

For every candidate change:

1. **Run alternating matched AB/BA pairs** (at least 5 to 6 pairs, with warmups and steady cycles) on an exclusive device across all affected resident workloads.
2. **Report full evidence honestly:** Include p50/p95 ms, faster-pair count (for example `6/6`), peak accounted bytes, `max_abs_delta`, discrete parity (exact token IDs, PCM samples, and argmax), and any cold-load or memory tradeoffs. Never hide secondary regressions.
3. **Re-profile with the same profiler** to confirm the targeted bottleneck shrank and no new stall appeared downstream. If an external profiler (such as `nsys`) crashes only during process teardown after capturing the request timeline and the unprofiled binary exits cleanly, note it and move on instead of burning cycles debugging profiler shutdown.
4. **Run the repository gates:** `scripts/check.sh ci`, `scripts/check.sh wasm`, the target hardware gate (`gpu-cuda`, `gpu-metal`, or `gpu`), and the `minifield-serve` real-device gate in [docs/procedure.md](docs/procedure.md). If an unrelated gate fails (such as a single-GPU skip or a pre-existing baseline failure), reproduce it on the unmodified base commit to prove it's pre-existing, report it accurately, and never loosen a threshold.
5. **Apply the keep bar and explicit tradeoff rules:**
   - **Keep bar:** Open a PR for a reproducible, noise-free win (at least >= 5% end-to-end on a real resident workload, or >= 15% on a major stage; >= 3% is acceptable for small, zero-complexity cleanups) with zero tolerance loosening.
   - **Separate noise from real regressions:** Don't block on run-to-run variance on unaffected resident workloads (<= 2% median or inconsistent pair direction). Block only on a consistent resident regression (> 2% median worse in >= 5/6 pairs).
   - **Allow explicit, bounded tradeoffs:** Steady-state resident latency outranks one-time cold-load time and small evictable scratch. A modest cold-load increase (for example 5% to 10%) or small bounded scratch increase should never block a large continuous-streaming or decode speedup (for example 20% to 50%+). Document the tradeoff honestly in the PR description and mitigate it cheaply only if straightforward (such as releasing idle scratch on unload).
   - Otherwise revert cleanly, log a 3-line dead-end entry in `<ledger>`, and move to the next bottleneck.

## 6. Stacked PR workflow and machine hygiene

- **Stay coordinated before branching:** Run `git fetch origin` and `gh pr list` at the start of each cycle so you account for recently merged work or concurrent PRs touching the same files.
- **Stack PRs by default (max depth 4):** Branch PR 1 from `origin/main` (`--base main`). Branch each follow-up PR from the previous open PR's branch (`--base <prev-branch>`) so every profile measures cumulative wins and PRs never conflict. When the bottom PR merges into `main`, rebase the remaining stack onto `origin/main` and retarget the new bottom PR to `main`. Once 4 stacked PRs are open and verified, pause for human review and record the next profiled target in `<ledger>`.
- **Clear PR descriptions:** Include the before/after workload table, profiler delta, exact reproduction commands, parity checks, preserved invariants, and updated docs ([docs/architecture.md](docs/architecture.md), [docs/procedure.md](docs/procedure.md), and [OPTIMIZE.md](OPTIMIZE.md) when a reusable principle emerges).
- **Disk and artifact hygiene:** Keep `CARGO_TARGET_DIR` outside the repository with `CARGO_INCREMENTAL=0` and debug info disabled (`CARGO_PROFILE_DEV_DEBUG=0`, `CARGO_PROFILE_TEST_DEBUG=0`, `CARGO_PROFILE_RELEASE_DEBUG=0`, plus `SPLIT_DEBUGINFO=off` on macOS). Delete `.nsys-rep` and `.sqlite` trace files after recording their findings in `<ledger>`, and clean disposable build artifacts between cycles.
- **Stopping condition:** Never commit directly to `main`, never force-push shared history, and never merge your own PRs. If the top remaining bottlenecks are within ~10% of the hardware roofline (or every remaining option requires an API or product tradeoff), stop churning, write a concise status summary in `<ledger>`, and wait for human direction.
