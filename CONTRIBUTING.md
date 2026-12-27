# Contributing

Read [architecture](docs/architecture.md), [the development procedure](docs/procedure.md), and [kernel optimization principles](OPTIMIZE.md) before changing a format, kernel, or dispatch rule. Use the pinned Rust toolchain and locked dependencies. Python converter tooling is an independent package under `tools/converters`.

Keep a change focused on one observable behavior or one structural boundary. Use conventional commit subjects. A pull request should explain the concrete problem, the resulting behavior, the checks that ran, and any external assets or hardware those checks required.

Run `scripts/check.sh quick` while developing and `scripts/check.sh ci` before review. Use deterministic synthetic tests without external assets or runtime configuration. Only the hardware gates may require `MINIFIELD_REQUIRE_GPU`. Kernel or dispatch changes also require `scripts/check.sh gpu` on a real WebGPU adapter, `scripts/check.sh gpu-metal` on macOS for native Metal and `scripts/check.sh gpu-cuda` on Linux for native CUDA. Browser changes require the actual browser qualification described in [web/README.md](web/README.md). Compilation alone doesn't establish browser support.

A new encoding needs independent byte fixtures, malformed-input rejection, dequantized reference comparisons, and actual bundle qualification. A new kernel needs boundary-shape tests, dispatch evidence showing it ran, and matched before-and-after benchmark evidence showing it improves latency or peak memory without regressing parity. When porting techniques from external repositories, verify permissive license compatibility, note what was skipped and why in the pull request, and update [THIRD_PARTY.md](THIRD_PARTY.md). Keep quality loss from quantization separate from implementation parity and performance.

Keep models, customer data, generated reports, and run logs outside Git. Commit only compact synthetic contract fixtures or their deterministic generators. Preserve notices when adapting source. Avoid imports from sibling repositories and dependencies on a parent workspace.
