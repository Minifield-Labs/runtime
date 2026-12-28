# Adding Support for a New Model

Use this reusable prompt and checklist when adding support for a new model architecture to `Minifield-Labs/runtime`, proving exact numerical parity against its reference implementation, and optimizing end-to-end execution on target hardware without introducing model-specific code or bloated tests.

Before writing code, read [AGENTS.md](AGENTS.md), [OPTIMIZE.md](OPTIMIZE.md), [docs/architecture.md](docs/architecture.md), and [docs/procedure.md](docs/procedure.md). Follow all repository rules: conventional commits on feature branches, pull requests only (never commit to `main` or merge pull requests), documentation updates in the same PR, and clean build artifacts.

## Target model

Fill in these four lines before handing this guide to an agent:

- **Reference weights/config path (outside Git):** `<path to local weights and config>`
- **Reference implementation / oracle:** `<reference script, framework, or commit>`
- **Target devices & binaries:** `<e.g., CUDA sm_86, native Metal, WebGPU; minifield-serve + minifield-infer>`
- **Target workload & latency bar:** `<e.g., streaming audio prefill + PCM generation, or text decode, matching or beating oracle>`

## Phase 1: Architecture audit and model-agnostic mapping

Inspect the target model's `config.json` or GGUF metadata, tensor names and dtypes, and reference implementation before editing any code. Map every component onto `runtime/`'s existing abstract primitives:

- Sequence blocks, normalization styles, rotary embeddings, attention, convolution, or state-space variants, projections, output heads, and media encoders or decoders
- Weight storage formats (dense, INT8, NF4, ternary, GGUF, SafeTensors)
- Session and `minifield-serve` input and output capabilities

Write a short gap list before coding:

1. What already works out of the box with zero changes.
2. What general primitives, config fields, weight-loader mappings, or backend ops are genuinely missing.
3. Any design risks (KV cache layout, streaming state, snapshot/restore semantics, or cancellation boundaries).

Hard architecture rule (zero exceptions):

- Never put model names, family names, product names, or hardcoded dimensions or schedules anywhere in `runtime/` (not in filenames, crate names, structs, enums, CLI flags, tests, or error messages). This is enforced by `scripts/check_repository.py`.
- Every new capability must be driven purely by config and tensor metadata and expressed as a reusable layer type, operation, or modality primitive. Test yourself: if a different model uses these same layer types with different sizes, does `runtime` run it with zero code changes?

## Phase 2: Golden reference oracle (outside Git)

Before editing `runtime/`, run the unmodified reference implementation on 1 to 2 small, deterministic real inputs and save the reference outputs outside Git (for example `<bench-dir>/oracle/`):

- Exact reference outputs (final logits or top-k, generated token IDs, class scores, or PCM/WAV output)
- Layer-0 and final-layer hidden-state checkpoints so any numerical divergence can be isolated quickly
- Baseline reference timings on the same hardware (time-to-first-output, ms/token or ms/frame, prefill ms)

Never validate a new model solely against synthetic math you wrote yourself.

## Phase 3: General implementation and real-model parity (PR 1)

Implement only the missing general primitives, loader bindings, and session or server wiring identified in Phase 1:

- Preserve every safety invariant: cancellation, memory accounting, fence retirement, snapshot/restore isolation, and error quarantine.
- Extend shared abstractions cleanly instead of duplicating an existing executor or backend path.
- Load the real checkpoint through the actual serving and CLI paths (`minifield-serve` and `minifield-infer`) and verify parity against `<bench-dir>/oracle/`.
- Keep precision honest: never loosen a tolerance to hide a bug. If F32 outputs diverge from the oracle, trace layer by layer (embeddings, block 0, norm, attention/conv, FFN, head) until the root cause is fixed.

Open **PR 1** against `main` once general support, real-model parity, and all repository checks pass.

## Phase 4: Profile-driven optimization on the real binary (PR 2+, stacked)

Once parity passes, profile the compiled release binaries (`minifield-serve` and `minifield-infer`) running the real model and workload. Branch PR 2 from PR 1 (`--base <pr1-branch>`) and stack any follow-up performance PRs cleanly (max stack depth 4).

1. **Profile before optimizing:** Capture an Nsight Systems trace (`nsys profile --trace=cuda,osrt`, avoiding `--gpu-metrics-device` in containers) or the target platform's GPU profiler alongside per-stage wall-clock timing. Separate GPU compute, memory bandwidth, host/device transfers, fence/sync waits, and scheduler or poll idle gaps.
2. **Verify existing fast paths actually fire:** Check kernel names and dispatch or graph counters directly in the trace. Never assume INT8 decode/prefill, paged VMM KV, or CUDA Graphs are active until the trace proves they ran on the deployed path.
3. **Optimize in priority order:**
   - First, eliminate pure waste: polling sleeps, redundant fences, GPU-to-CPU-to-GPU round-trips, unused head or vocabulary compute, and per-step buffer copies.
   - Second, wire and reuse existing optimized kernels, VMM caches, and graph replay across the new primitives.
   - Third, write or specialize general kernels only where the trace shows the GPU is busy and bound by a real bandwidth or compute ceiling.
4. **Verify parity and speedup on every change:**
   - Keep bit-exact or zero-drift optimizations on the default path. Keep lossy quantized paths explicitly opt-in or clearly documented, and report exact logit, token, and audio deltas against `<bench-dir>/oracle/`.
   - Require alternating matched A/B measurements showing a reproducible end-to-end speedup (at least >= 5% end-to-end, or >= 15% on a major stage) and compare against the Phase 2 oracle latency bar. Revert anything that doesn't clear the bar.

## Phase 5: Lean tests, docs, and hygiene

- **No bloated tests:** Never commit external model weights, audio files, or machine-specific paths into Git. Keep net test lines proportional to (ideally smaller than) the production diff.
- **At most two focused checks per new primitive or optimization:**
  1. One small synthetic parity or contract test covering real edge cases (shape boundaries, wrap or growth, cancellation, and fault handling).
  2. One lightweight assertion proving the fast path or dispatch actually ran so it can't silently fall back later.
- **Test contracts, not internals:** Avoid brittle tests coupled to private helper layouts. Delete obsolete code and redundant tests when replacing a slow path.
- **Update documentation in the same PR:** Keep [docs/architecture.md](docs/architecture.md), [docs/procedure.md](docs/procedure.md), and [OPTIMIZE.md](OPTIMIZE.md) (when a reusable optimization pattern emerges) aligned with the implemented state.
- **Required gates before opening each PR:** Run `scripts/check.sh ci`, `scripts/check.sh wasm`, the target hardware gate (`scripts/check.sh gpu-cuda`, `gpu-metal`, or `gpu`), and the `minifield-serve` real-device gate in [docs/procedure.md](docs/procedure.md).
- **PR description and cleanup:** Report exact before/after hardware numbers and oracle comparison, the reproduction command, parity results, preserved invariants, and updated docs. Clean temporary build intermediates and `.nsys-rep`/`.sqlite` trace files after each cycle.
