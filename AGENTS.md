# Repository instructions

## Definition of done

- Work in this local workspace on a feature branch, run the appropriate checks, and open a pull request.
- Never commit directly to `main` or merge a pull request unless the user explicitly requests it.
- Don't make source commits in remote deployments or other instances of this repository.
- Preserve unrelated work. Never force-push, discard changes, or rewrite shared history.
- Report the pull request and checks run. If a check or publication step is blocked, report the blocker and remaining step accurately.

This repository is part of Minifield Labs and must work as a standalone clone.

- Compose inference from validated configuration and tensors. Keep model-, vendor-, and product-specific presets and policy out of the runtime. Identity metadata is descriptive only. Never use it to dispatch execution.
- Keep code within this repository's responsibility, as described in README.md.
- Keep core inference in Rust, with browser integration in JavaScript. Platform owns product setup, durable jobs, artifact distribution, and releases; runtime owns local inference and evidence for the exact delivered bundle.
- Exchange versioned artifacts or the environment protocol. Never import a sibling repository by filesystem path or rely on a parent package manager.
- Keep private fixtures, expected outcomes, judge results, and lineage out of model-visible input. Preserve the application's authorization checks.
- Keep datasets, model weights, run output, customer data, and credentials out of Git. Only small synthetic contract fixtures belong in examples/.
- Keep consumed contracts and their checksums immutable. Introduce a new version for changes and check compatibility explicitly.
- Read the local README before changing a module. Preserve other contributors' work.
- Use conventional commits. Don't publish remotes, start paid jobs, or collect customer data as part of scaffolding.
- Run `uv run --locked --project tools/qualification python scripts/check_contracts.py` after changing contracts or examples. This checks structure and fixture consistency; product behavior requires its own tests.
- Write concise documentation, use contractions naturally, and avoid em dashes.

- Read `docs/architecture.md`, `docs/procedure.md`, `OPTIMIZE.md`, `ADDING_MODELS.md`, and `HILL_CLIMB.md` for active boundaries, checks, kernel optimization principles, new-model qualification, and the iterative performance hill-climbing workflow. Keep Rust crates under `crates/`, independent offline tools under `tools/`, and browser hosting under `web/`.
- Core inference configuration is typed. Parse deployment environment variables in hosts only. Model files describe representations; runtime dispatch chooses compatible kernels.
- Keep tests deterministic and self-contained. Use compact synthetic fixtures, never external weights, private data, or local setup. The only runtime environment read allowed in tests is the literal `MINIFIELD_REQUIRE_GPU` hardware switch.
- Run `scripts/check.sh ci` before merge. GPU changes need `scripts/check.sh gpu` (WebGPU), `scripts/check.sh gpu-metal` (native Metal on macOS), and `scripts/check.sh gpu-cuda` (native CUDA on Linux). Browser changes need actual browser qualification, not just a WASM build. Report hardware and results accurately. Never count a skipped or blocked check as a pass.
- Land one cohesive conventional commit per kernel or dispatch change, passing the affected hardware gate, `clippy -D warnings`, and `fmt` before moving to the next. Keep a kernel only if matched benchmarks show improved latency or peak memory with exact discrete parity; revert or gate it behind an opt-in option otherwise.
- Before porting an external kernel, verify permissive license compatibility and target hardware tier (for example Metal 3 vs Metal 4), record what was skipped and why in the pull request, and update `THIRD_PARTY.md` on the same branch.
- For ordinary local Rust builds and tests, pass `CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_PROFILE_DEV_SPLIT_DEBUGINFO=off CARGO_PROFILE_TEST_SPLIT_DEBUGINFO=off` so compiler intermediates and `.dSYM` bundles don't accumulate.
