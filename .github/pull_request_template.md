## Summary

- What changed:
- What was intentionally skipped or deferred (and why):

## Benchmarks

Device / adapter: `<e.g. Apple M1 Max, 32 GiB>` (or `Not applicable` for non-performance changes)
Settings: `<warmups, measured cycles, frozen input set>`

| Benchmark | Baseline (ms) | Candidate (ms) | Speedup | Peak Memory | MaxAbsDiff | Discrete |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| | | | | | | |

## Checks

Mark skipped hardware gates honestly; never count a skipped check as a pass.

- [ ] `scripts/check.sh quick`
- [ ] `scripts/check.sh ci`
- [ ] `scripts/check.sh gpu-metal` (macOS native Metal)
- [ ] `scripts/check.sh gpu` (real WebGPU adapter)
- [ ] `scripts/check.sh wasm`
- [ ] `scripts/check.sh browser` (when browser bindings/host change)

## Docs and provenance

- [ ] Updated `THIRD_PARTY.md` for any adapted external kernel or algorithm
- [ ] Updated `README.md`, `docs/architecture.md`, or `docs/procedure.md` where behavior or dispatch changed
