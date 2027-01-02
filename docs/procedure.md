# Development and release procedure

Ship a reproducible runtime whose admitted formats, numerical behavior, and tested platforms are explicit. Each change needs checks proportional to the behavior it can affect.

## Development loop

1. Read the relevant crate/tool documentation and identify the observable change.
2. Preserve artifact and public API compatibility unless an explicit version change is intended.
3. Add a regression for a real failure or a new boundary. Mechanical moves should preserve behavior and public signatures.
4. Run `scripts/check.sh quick`, then affected hardware/format checks.
5. Run `scripts/check.sh ci` before review. Record commands, results, skips, and hardware requirements accurately.
6. Review the final diff, documentation, and tracked files. Use conventional commits.

Use the pinned Rust 1.89.0 toolchain, Python 3.11+ with uv, Node.js 22+ and `npm ci`. Use `--locked` with Cargo and uv. Core libraries don't read environment configuration or import sibling repositories. Hosts pass typed settings.

Repository tests use compact deterministic synthetic data, either checked in or generated locally. Don't fetch weights, read private expected results, depend on machine paths or configure tests through environment variables. `MINIFIELD_REQUIRE_GPU` is the one hardware-test switch. Keep application quality measurements and private data outside the test suite and Git.

## Required checks

| Change | Required evidence |
| --- | --- |
| Every code change | Formatting, relevant tests, `quick` |
| Merge candidate | `ci`: formatting, locked all-target workspace tests, all-feature Clippy and rustdoc with warnings denied, contract pins, repository audit and self-test, quantization reference, qualification and converter tests/lints, JS and real Rust converter compatibility |
| WebGPU shader, ownership, dispatch | `gpu` on a real adapter, including representation and shape boundaries |
| Native Metal shader, ownership, dispatch | `gpu-metal` on macOS, requiring native device construction and MSL compilation |
| Native CUDA shader, ownership, dispatch | `gpu-cuda` on Linux, requiring native CUDA device construction and NVRTC compilation |
| CUDA host or packaging | Locked CUDA-feature builds, real CPU/CUDA predictions and invalid-device rejection; inspect both CUDA archives |
| Unix server or protocol | Schema and wire checks, synthetic CPU socket tests, feature checks and real-device parity for each advertised backend |
| Loading/execution or visible output | Actual bundle qualification against matched expected results |
| Browser bindings/host | `wasm`, actual browser execution, JavaScript tests |
| Performance claim | Matched repeated benchmark, correctness pass, artifact/device identity, raw samples |
| Quantization algorithm | Independent byte fixtures, malformed inputs, same-weight parity, separate quality evaluation |

`gpu` requires an adapter and fails when none is available. `gpu-metal` requires macOS and a native Metal device; `gpu-cuda` requires Linux and a native CUDA device. Both native gates run all explicitly ignored hardware parity cases and fail on other operating systems. Portable workspace tests may skip adapter-dependent cases; that output doesn't establish GPU qualification. `wasm` checks compilation only.

Hosted CI covers portable checks and WASM compilation. Hardware release evidence comes from a real supported host. Report missing prerequisites as blocked. A skipped GPU test, zero selected cases, native WGPU parity or a WASM build isn't a browser pass.

For signed INT8 vocabulary heads, also run `cargo +1.89.0 test --locked -p minifield-executor-core --test bitplane_head -- --ignored --test-threads=1` on both a supported native Metal device and a Linux CUDA device. Require tied and independent loads, masked selection, exact split scores against serial decoding, partial verified commits and CUDA graph fallback. Use the [head benchmark](architecture.md#opt-in-signed-int8-vocabulary-heads) for matched timings.

## Borrowed CUDA upload checks

On Linux with CUDA, run `MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test --locked -p minifield-backend-cuda --lib borrowed_ -- --ignored --test-threads=1`. Overwrite pageable and page-locked sources immediately after return. With earlier writes queued, the device must see the original values, including at 1 and 4 MiB. Check that unconfirmed writes stay charged and can't be reused.

## Ranged weight checks

Run the [ranged upload](architecture.md#ranged-safetensors-uploads) cases with nonzero test counts:

```sh
cargo +1.89.0 test --locked -p minifield-engine-api -p minifield-backend-cpu -p minifield-executor-core --lib ranged_weight
cargo +1.89.0 test --locked -p minifield-executor-core --test loader_boundaries
# Linux with CUDA
MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test --locked -p minifield-backend-cuda --lib ranged_weight -- --ignored --test-threads=1
```

Use a read cap smaller than a tensor and check exact dense values, packed bytes and scales through a short final window. Exercise offsets above 4 GiB without allocating the entire asset. Cancel mid-tensor, switch backend instances and change a final byte to another valid value. Require no partial publication and recovery of live charges after retirement. On CUDA, drop a writer with a copy pending and check that both the pinned source and destination stay charged until confirmed completion.

## Rotary operation checks

Run `cargo +1.89.0 test --locked -p minifield-backend-cpu --lib prefix_rotary` and, on Linux with CUDA, `MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test --locked -p minifield-backend-cuda --test parity prefix_rotary -- --ignored --test-threads=1`. Require nonzero case counts, finite rotated pairs at distinct nonzero positions, bit-identical tails in every head and actual CUDA prefix dispatch. Compare the [two pairing rules](architecture.md#rotary-operations) at a partial width, where they differ.

## CPU buffer checks

Run `cargo +1.89.0 test --locked -p minifield-backend-cpu --lib rejects_nonfinite`. Compare F32 admission with `is_finite` across 64-value boundaries and in the tail. Include signed zeros, subnormals, finite extremes, both infinities and NaNs of either sign. For rectangular copies, verify that a nonfinite value outside the rectangle in either buffer prevents any write.

## CPU dense projection checks

Run `cargo +1.89.0 test --locked -p minifield-backend-cpu --lib -- linear verification_dense independent_rows`. Compare output bits with sequential F32 dot products below, at and above eight columns, including multiple rows and empty dimensions. Check that eager failure leaves the first nonfinite cell and all later destinations untouched. Verification must flag the affected rows and zero only nonfinite results.

## CPU causal attention checks

Run `cargo +1.89.0 test --locked -p minifield-backend-cpu --lib -- gqa verification_attention`. For [dense F32 attention](architecture.md#attention-and-cache-storage), compare output and cache bits against a scalar reference across a cached prefix, a multi-row append and a sliding window. Include 511, 512 and 513 visible keys and a longer context with the maximum beyond the first 512 keys. Check that a late nonfinite score prevents any eager publication and that verification isolates failures without dropping valid rows.

## Causal filter and delta checks

Run `cargo +1.89.0 test --locked -p minifield-backend-cpu --lib causal_delta` and, on Linux with CUDA, `MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test --locked -p minifield-backend-cuda --test parity causal_delta -- --ignored --test-threads=1`. Require nonzero case counts and native dispatch for both [operations](architecture.md#causal-filtering-and-gated-delta-updates). Compare every row, the raw history and the final matrix for an uninterrupted run and a split ending in a one-row append.

## Routed row checks

Run `cargo +1.89.0 test --locked -p minifield-backend-cpu --lib routed_rows` and, on Linux with CUDA, `MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test --locked -p minifield-backend-cuda --test parity routed_rows -- --ignored --test-threads=1`. Require nonzero case counts, exact [route IDs](architecture.md#routed-rows) including cutoff ties, finite weighted results against independently decoded weights and sticky failure after a later valid call. Check native indexed dense and NF4 dispatch rather than full-bank projection.

## Composed causal block checks

Run the [composition](architecture.md#composed-causal-blocks) cases in addition to the operation checks above. Require nonzero test counts and actual native dispatch on CUDA.

```sh
cargo +1.89.0 test --locked -p minifield-executor-core --lib --tests -- composed_ delta_branch shared_routing
# Linux with CUDA
MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test --locked -p minifield-executor-core -p minifield-backend-cuda --lib --tests -- --ignored --test-threads=1 composed_ delta_branch shared_routing
```

Compare hidden rows, scores and the next token after uninterrupted and chunked token and embedding inputs. Check exact replay on restore and independent continuations after fork. Cancel during a later chunk and repeat with insufficient cache. Neither failure may change the previous continuation. A bad route on an earlier row must prevent publication even when the last row is finite and no scores were requested.

## Streamed feature block checks

Run the [block prefill](architecture.md#streamed-feature-blocks) cases with
nonzero test counts:

```sh
cargo +1.89.0 test --locked -p minifield-executor-core --lib mel_block
# Linux with CUDA
MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test --locked -p minifield-executor-core --lib mel_block -- --ignored --test-threads=1
```

Compare projected rows and full finite root scores against an independent
calculation. Include asymmetric trims, a partial final pool group and a
second block after tokens and advancing generation. Check native dispatch
on CUDA. Vary the root limit independently of the encoder table. Verify that
a stale position, an overrun of either limit and cancellation during reset
leave both continuations unchanged. Compare fork and restore with serial
replay under both prefix-sharing policies.

## Complete encoder and decoder check

For a conditioned bundle, freeze the valid mel rows and numeric prompt from an
independent implementation. Run `minifield-infer --input mel-tokens --output tokens`
with an explicit generation limit. Replay the same rows and IDs as two prefills over
the Unix socket. Compare every token including EOS and check full finite logits for
each step against the reference. Restore once before the prompt and once after it.
Require identical replay and verify that changing the recording with a fixed prompt
changes scores. Measure load, encoding, prompt and steady-state decoding separately.

## Unix server gate

Review the [socket protocol](serve-protocol.md) against the [version 1](serve-v1.schema.json) and [version 2](serve-v2.schema.json) schemas, including header offsets, lengths, flags, operation tags and payloads. Independently compare each schema's exact UTF-8 bytes' SHA-256 with its reviewed literal in `crates/serve/tests/protocol.rs`; don't refresh a pin to clear a failure. Keep v1 bytes and framing unchanged. An incompatible change needs a new version and a separate pin. The server schemas are outside `contracts/`; don't change the existing contract lock for them.

On Unix, run the server tests and feature checks in addition to `ci` and `wasm`:

```sh
python3 scripts/check_repository.py
uv run --locked --project tools/qualification python -c 'import json,jsonschema; jsonschema.Draft202012Validator.check_schema(json.load(open("docs/serve-v1.schema.json")))'
uv run --locked --project tools/qualification python -c 'import json,jsonschema; jsonschema.Draft202012Validator.check_schema(json.load(open("docs/serve-v2.schema.json")))'
cargo +1.89.0 test --locked -p minifield-serve --test protocol --test socket
cargo +1.89.0 test --locked -p minifield-serve
cargo +1.89.0 check --locked -p minifield-serve --all-features --all-targets
cargo +1.89.0 check --locked -p minifield-serve --features wgpu
# macOS
cargo +1.89.0 check --locked -p minifield-serve --features metal
```

Require the protocol pin, golden frames and real CPU socket cases to run. Repeat the public operations against the newly built binary before release:

1. Follow the [Unix startup example](../README.md#serve-resident-models-on-unix) with a fresh mode-0700 directory and a short socket path. Specify both session caps and a positive byte budget per device. Wait for `ready` on stdout and verify socket mode `0600`. A disabled device or occupied path must fail startup without disturbing an existing listener.
2. Check concurrent residency, budget recovery, isolation across clients and exact snapshot replay. During a slow load, require `Inspect` to return published models, session counts and last completed device reports without waiting or exposing the candidate. Check `Prefill` and `Generate` on another device before the load finishes. Wait for the load terminal before checking admission.
3. Check cancellation with no credit, atomic grants, priority and equal-tier rotation across models. A stream waiting for its next poll must let ready peers and lower tiers run without consuming another credit. Reuse a request ID after success, recoverable error and cancellation, keeping the session open. For cancellation, wait for the target's terminal, not just the `Cancel` reply. Duplicating an outstanding ID must disconnect that client.
4. Test `SIGINT` and `SIGTERM` while idle and with blocked clients. Require successful exit, closed connections and removal of the owned socket. Restart on the same path. If the entry was replaced, the replacement must survive shutdown. After an unhandled termination, verify the process is gone and the entry is its stale socket before unlinking it. Never clear the path unconditionally on startup.

Run each applicable server gate on real hardware, alongside `scripts/check.sh gpu`, `gpu-metal` or `gpu-cuda` respectively:

```sh
# Unix with a WGPU adapter
MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test --locked -p minifield-serve --features wgpu --test devices -- --ignored --test-threads=1
# macOS with native Metal
MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test --locked -p minifield-serve --features metal --test devices -- --ignored --test-threads=1
MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test --locked -p minifield-evaluation --features metal --bin minifield-eval -- --ignored --exact tests::kernel_cache_metal_request_ignores_directory_and_limit
# Linux with CUDA
MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test --locked -p minifield-serve --features cuda --bin minifield-serve -- --ignored --exact lane::tests::cuda_load_yields_before_any_device_wait
MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test --locked -p minifield-serve --features cuda --test devices -- --ignored --test-threads=1
```

Record the OS, adapter, CUDA ordinal where applicable, actual device assignment, comparison with CPU, and nonzero test count for each gate. Require simultaneous CPU and selected-device execution without substitution. Report unavailable devices separately; compiling a feature on another OS doesn't qualify it.

On Metal, require both evaluation and serving to leave the supplied kernel cache path untouched. For CUDA cache changes, also [qualify cross-process PTX reuse](../crates/evaluation-host/README.md#qualify-cuda-cross-process-reuse).

### Current scores and paired placement

On CPU, check both protocol versions on separate connections and reject switching versions on a live connection. In v2, read current logits twice without `max_steps` or `sampling`. Require identical scores, then prefill a different token from the greedy winner and compare the next scores with explicit replay. Check that v1 still requires `max_steps` and advances. Include zero-credit parking and cancellation.

Check a graph with both optional endpoints. Send interleaved blocks and tokens, including a reset, a position error and a selected row. Read the scores before and after conditioned output. Require the same scores, deterministic seeded PCM after restore and no leaked state across a finish or a fork. Include a unit with no output samples, a zero-step drain and a rejected change of seed. Check that v1 can't load or open the graph. Keep its schema pin unchanged.

Run these startup and CLI checks without hardware. Then run the ignored targets on Linux with two available CUDA devices, separately from the single-card gates above. Require nonzero case counts for each command.

```sh
cargo +1.89.0 test --locked -p minifield-native-bundle --test placement
cargo +1.89.0 test --locked -p minifield-serve --bin minifield-serve cuda_pair
cargo +1.89.0 test --locked -p minifield-executor-core --lib -- session::tests::placed duplex_wave placed_gguf ranged_weight_gguf
cargo +1.89.0 test --locked -p minifield-infer --test prediction -- placement ordered_inputs gguf
cargo +1.89.0 test --locked -p minifield-serve --test protocol --test socket
# Linux with two CUDA devices
MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test --locked -p minifield-executor-core --lib paired_endpoint_cuda -- --ignored --test-threads=1
cargo +1.89.0 test --locked -p minifield-serve --features cuda --bin minifield-serve cuda_pair
MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test --locked -p minifield-serve --features cuda --test placement -- --ignored --test-threads=1
MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test --locked -p minifield-infer --features cuda --test placement -- --ignored --test-threads=1
```

For a release comparison, run the [paired CLI](../README.md#run-a-prediction) first. Wait for exit and release of both devices before starting the [paired server](../README.md#two-cuda-devices-and-current-scores). Use identical files, context, budgets and numeric inputs. Match `config_sha256` and `asset_sha256` in v2 `Inspect` to the files. Record requested and actual ordinals, driver, cut, contiguous layer ranges, per-device weight and peak charges, pending work, free memory and process peak RSS. Don't sum independent historical peaks.

Check tied and independent heads. For a tied head, verify one source table and one resident copy per device, including both streams for packed weights. Reject a deficit on either device before payload upload. Check that cancellation during an upload releases each copy after its own fence retires.

For placed GGUF, compare the same single file and split bundle against an independent single-device load with matching repack settings. Check the two digests, logical parameters, each stage's actual weights, scores, predicted codes and samples. Exercise windows smaller than the largest matrix and reject one byte below the minimum block or transfer allowance. Change a late member, cancel during upload and invalidate one lease. Confirm neither stage publishes a partial model and both release retired work before retry.

For the paired CLI, repeat with and without an explicit companion and supplemental settings. Check the combined byte cap and each individual header bound. Replace a file after its last read but before final publication. Require failure without a partial output or stale reservation. Repeat with the unchanged files and compare the result against the matching one-device load.

For ordinary mel, check complete and causal encoders against an uninterrupted single-device run. Split inside a stride, restore, then append a different suffix. Compare scores, predicted codes, feedback positions and samples through the final drain. Repeat with supplied codes and no predictor. Check the paired CLI with a private decoder sequence. V2 must reject these paired endpoint sets without changing Inspect or either schema pin.

For prefill overlap, use at least 3 chunks and a partial last chunk. Check both a token sequence and continuous rows against serial replay. Cancel with work pending on both lanes, then replay from the last committed prefix. Verify both reservations become available and retired work drains. A device trace must show entry working on the next chunk while continuation processes the previous one. Measure uninstrumented latency separately, in both run orders, with identical inputs and placement. Compare against one device too when the model fits.

For a matched single-device comparison, request a paired step ceiling of 64 and verify actual row groups and FFN activation placement on both devices. Use isolated sessions with the same weights, KV format, inputs and final-row pruning. Include 64, 65, 96, 97, 128 and 129 tokens, a sliding wrap and a 512-row crossing. Check every score bit and the next generated token. Repeat with a 32-row ceiling, one ineligible stage, media boundaries and pressure on just one lane. A rejected step must leave the prior committed state available on both lanes.

Keep the complete transfer in wall time, including pinned device-to-host readback, host processing and the receiving upload. Warm both devices identically outside the measured interval. Record the cut, ordinal order, device clocks, link, free bytes and reclamation. Reverse both test order and card order. Compare device timelines separately from uninstrumented runs. Don't attribute a change in kernel selection or group count to overlap.

Successful placement, replay from an immutable checkpoint and agreement between native hosts don't establish reference equivalence. When expert scores are nearly tied, streamed encoder drift can change which experts are selected and amplify downstream differences. Even identical supplied codes can yield different waveform samples if pitch or phase differs. Before release, verify each bundle against an independent same-weight reference using numerical tolerances agreed in advance. Compare full finite scores and require exact token IDs, including the next step after restore and fork.

Reject a single-device load on either member, reversed request order and an insufficient continuation budget. Require no candidate in `Inspect` before joint success, successful retry after rejection and independent progress on another configured device. Check credit stalls, cancellation and replay. After closing and unloading, wait for retirement on both devices and distinguish retained pools from live model or session charges. Repeat the load to check recovery.

For models with media endpoints, match the exact feature frames, trims, selected indices, append boundaries, seeds and draw budgets between hosts. Compare sample counts, rate and PCM, including the tail, between hosts and against the independent reference. Count the immutable prepared prompt in resident bytes separately from physical weights. Measure cold load, first returned samples and first audible playback separately. Report any forced inputs and any mismatch with the reference independently of the playback result.

### Private paired replay

Use a private socket and the same server binary in both arms. For the reference, configure the entry device alone. For the candidate, add the continuation budget, `--cuda-pair cuda:0,cuda:1` and `--pair-route-max-tokens "$CONTEXT"`. Match the request's original context, repacking choice, F32 KV, isolated prefixes and session limits. Set `--pair-route-cut "$CUT"` only when testing a specific feasible split. Repeat with ordinals reversed. Don't change a production service for this check.

Replay the same v1 request bytes. Check ordinary features, token appends, predicted and supplied frames, snapshot, restore and fork. Compare the exact scores, tokens, sample rate and PCM through the final drain. Verify that the entry endpoint reports aggregate model storage once, both device counters remain visible and no placement fields appear in v1. Check that a v2 client can't see, open or unload a private replay model. Reject a missing companion, wrong precision, oversized context or infeasible cut without a published model. Retry a valid load.

Redirect stderr to a private file or drain it continuously so a full pipe can't stall the worker. Match `pair_candidate` and `pair_removed` JSON records using the source and configuration digests. A candidate isn't proof of publication: also require Load success and Inspect. Record the cut, step ceiling, device order, contiguous ranges, stage weights, limits, accounted bytes, individual peaks, free bytes, pending operations and dispatch counts. Check pending work again after retirement. Never sum the device peaks or treat removal as proof that all deferred releases have finished.

### Independent decode rows

Run the CPU arithmetic, executor, scheduler, real lane and socket cases. On each native host, run its packed KV preflight and both ignored executor filters directly. Require a nonzero test count for each command, including the split-head case on both devices and the separate conditioned-source case on CUDA.

```sh
cargo +1.89.0 test --locked -p minifield-backend-cpu --lib independent_rows
cargo +1.89.0 test --locked -p minifield-executor-core --lib decode_rows
cargo +1.89.0 test --locked -p minifield-serve --bin minifield-serve coalesc
cargo +1.89.0 test --locked -p minifield-serve --test socket coalesc
# macOS with native Metal
MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test --locked -p minifield-backend-metal --test parity kv_decode_preflight_preserves_history -- --ignored --test-threads=1
# Linux with CUDA
MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test --locked -p minifield-backend-cuda --test parity kv_decode_preflight_preserves_history -- --ignored --test-threads=1
MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test --locked -p minifield-backend-cuda --test parity independent_rows -- --ignored --test-threads=1
# On both native hosts
MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test --locked -p minifield-executor-core --lib decode_rows -- --ignored --test-threads=1
MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test --locked -p minifield-executor-core --lib mixed_decode_native -- --ignored --test-threads=1
```

Packed KV preflight must reject invalid offsets, shapes and foreign buffers before writing, preserving previously committed history. On `sm_86`, require bitwise equality against single-row CUDA projections for each width from two through four. Check single, paired, fused and canonical vocabulary projections, including partial tiles and split-K. Require the matching `_b2`, `_b3` or `_b4` dispatch for eligible signed GEMV, ordinary dispatch for mixed formats and dependent rows, and DP4A only when explicitly enabled and eligible. Even then the canonical vocabulary head must keep unquantized activations.

Compare two to four divergent sessions against serial runs on the same backend and precision, including the next continuation. Require exact tokens, codes, PCM, termination and positions, and check finite scores against the native parity bounds. Include a Live media stream with Speculative text, a credit pause, cancellation and a blocked writer. Check the lane's resident count for one shared append per actual group and zero for serial work. Socket arrival order alone doesn't prove dispatch.

For performance comparisons, hold model, prompts, precision and sampling fixed. Alternate warmed runs of the primary alone, two streams taking separate steps and the same streams sharing steps. Record actual group widths, primary step latency, combined throughput, accounted and physical peak memory and pinned allocations relative to readbacks. Check dispatch traces: grouped steps are eager, and signed weight storage alone doesn't select activation quantization.

### Packed branch storage

Run these focused checks in addition to the server and hardware gates above:

```sh
cargo +1.89.0 test --locked -p minifield-engine-api kv_
cargo +1.89.0 test --locked -p minifield-backend-cpu -p minifield-executor-core kv_branch
cargo +1.89.0 test --locked -p minifield-serve --test socket fork_cpu_continuations
# macOS
MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test --locked -p minifield-backend-metal kv_ -- --ignored --test-threads=1
# Linux with CUDA
for filter in kv_branch vmm greedy_graph_packed; do
  MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test --locked -p minifield-backend-cuda "$filter" -- --ignored --test-threads=1 || exit 1
done
```

The CPU socket case and the `metal_packed_kv` and `cuda_packed_kv` device cases compare forks with serial continuations on the same device and precision. Require identical scores and tokens after divergence, restore, cancellation and parent close. For the warmed full-attention model, compare `Inspect` before and after `Fork`, after **each** writer and after each close. Fork must leave device bytes unchanged. At 128 or 130 initial rows, CPU and Metal need three 8,448-byte pages after the first append, four after the second and three after parent close, plus smaller state and tables. Closing both must return to the warmed baseline, not reset the peak.

`Inspect` reports all device allocations. Use backend cache reports for exact byte deltas, retained submissions and release after fences. On CUDA the small socket fixture fits in one 2 MiB chunk, so it can't rule out a full copy. Require the multi-chunk VMM and forced-static cases separately. Report the actual backing and dispatches, not just requested options.

In the `greedy_graph_packed` CUDA gate, require `branch_protection_and_eager_suffix` to reject a protected write on the original mapping before replay and to decline capture for the first append after an imported-only prefix. Static branches stay eager. Require `private_suffix_replay_and_trim` to capture on an initialized private VMM suffix, reject replay while a nested branch protects the target row, then replay after release. Trimming and dropping the branch during replay must retain the original page protection and cache charges until the fence retires.

## Native CUDA gate

For dense GEMV changes, compare single-token decode and short multi-token prefill separately. In a CUDA trace, group `dense_linear_gemv` launches by grid height (token count). Check the partial final tile and the dispatch count in CUDA parity tests.

For F16 and BF16 weights, compare against the same words promoted to F32. Require bitwise GEMV parity at one through seven tokens, including odd output counts, zero width and unaligned widths. Test ordinary batches of 8, 9, 12, 16, 32, 35, 64 and 79 tokens with partial tiles and both small and large grids. Record maximum absolute score differences against the existing F32 limit and check exact argmax, tokens, codes and PCM. Dependent verification must retain one-row arithmetic. Check the actual upload dtype, two-byte resident charge, tied roles, non-finite input rejection and dispatch counts for `dense16_linear`, `dense16_linear_gemv`, `dense16_linear_gemm`, `dense16_linear_gemm_sliced` and `dense16_gather`. A scalar dispatch on a vector-eligible shape is a failure.

Check all three hosts with `cargo +1.89.0 check --locked -p minifield-evaluation -p minifield-infer -p minifield-serve --features cuda`. On Linux with a CUDA device, run `scripts/check.sh gpu-cuda`, the CUDA server gate above and the host comparison below. Set `Q` to an empty, canonical scratch directory outside Git. This uses a generated classifier, not an external checkpoint.

```sh
uv run --locked --project tools/converters minifield-convert fixture "$Q/classifier" --classes 8
nvidia-smi --query-gpu=index,name,driver_version --format=csv
cargo +1.89.0 test --locked -p minifield-infer --features cuda --test prediction -- --ignored --exact cuda_classifier_matches_cpu --nocapture
cargo +1.89.0 build --locked --release -p minifield-evaluation -p minifield-infer -p minifield-serve --features cuda --bins
for device in cpu cuda:0; do
  printf '%s\n' '[1,3,4]' | MINIFIELD_TELEMETRY=0 "${CARGO_TARGET_DIR:-target}/release/minifield-infer" \
    --backend "$device" --model-dir "$Q/classifier" --input tokens --output classes \
    --max-context-tokens 64 > "$Q/$device.json" || exit 1
done
```

Record the driver, device, requested ordinal, actual reported backend, test count and exit statuses. Require eight finite scores per run, a nonconstant CPU result, equal first argmax and `abs(gpu - cpu) <= 2e-5 + 2e-5 * abs(cpu)` per score. Repeat with `--backend cuda:9999`: require failure, a diagnostic on stderr and no prediction on stdout. The telemetry opt-out applies only to the standalone binary.

For CUDA readback changes, check overlapping readers and abandonment in the native gate. Trace a warmed resident request with `nsys profile --trace=cuda,osrt`. Compare `cuMemHostAlloc` and `cuMemFreeHost` counts with the number and size of DtoH copies. Separate model loading from requests, and check that a smaller read after a large one still returns only the requested values.

When extending CUDA attention widths, verify both segmented prefill and long causal decode against the CPU. Check dispatch of `attention_flash_warp`, `attention_flash_splitk` and `attention_flash_reduce` at the new width. Compare F32 errors and exact generated IDs separately, since online softmax changes reduction order.

### Offline CUDA compiler ratchet

The Linux `gpu-cuda` gate runs [tools/check_spills.py](../tools/check_spills.py) after its OS guard and before device tests. It compiles a temporary Rust harness with `rustc +1.89.0 --edition=2024` that includes `crates/backend-cuda/src/kernels.rs`, prints `Kernel::ALL` names in order and prints release `library_source()`. It compiles that source with NVRTC 12 (`--gpu-architecture=compute_86 --fmad=false --std=c++17`), then runs `ptxas -arch=sm_86 -v` and `cuobjdump --dump-resource-usage`. It compares the exact name sets, rejects missing or duplicate rows and invalid fields, cross-checks stack and register values, and fails if any required tool or compiler output is missing.

Each `ptxas` entry must report its own named properties, stack and spill counts, then registers. After a complete entry, `ptxas` may report a compiler helper without an entry declaration. Its properties must name a unique non-entry function and immediately precede a zero-byte stack and spill row. Helpers don't replace entries or reduce their measured charges.

Budgets live in [tools/spill_baseline.txt](../tools/spill_baseline.txt). A missing budget means zero spill stores/loads, stack and local bytes; a clean unlisted kernel with those zero prints its measured registers for review and passes, while comparing its registers requires a reviewed budget entry. Any increase over an existing budget or a baseline row missing from compiled output fails. Existing nonzero legacy budgets are printed every run. Capture a candidate explicitly:

```sh
python3 tools/check_spills.py --print-baseline > tools/spill_baseline.txt
```

Checking mode never rewrites or raises budgets. Missing NVRTC 12, `ptxas`, `cuobjdump` or the harness fails the gate and is not masked.

The `sm_86` budgets account for stack frames on two paths that retain standard trigonometric argument reduction rather than fast approximations. `harmonic_source` takes the double-precision sine of a wrapped phase (48 bytes). `centered_waveform` takes the sine of a potentially large finite angle before converting polar bins with sine and cosine (32 bytes). These are measured compiler charges, not minimum requirements. Both budgets still allow zero spill stores, spill loads and local bytes.

### Output drift diagnostics

[tools/qualification/diagnostics.py](../tools/qualification/diagnostics.py) is a Python 3.11+ stdlib-only CLI with `scores`, `teacher-force` and `rotate`. It never opens a CUDA device. Offline comparison needs only a paired trace; live commands need a running MFRT v1 server (`minifield-serve`) with a resident model that admits `tokens` and produces the requested output and enough `max_tokens`.

The one score file format is strict paired JSON with no unknown fields, duplicate keys or nonfinite values. Tokens are u32 integers, never booleans. Both sides must have the same `prefix` and `targets`; each score row has at least two finite values and each target indexes its row. Files are bounded to 64 MiB.

```json
{
  "schema_version": 1,
  "reference": {
    "prefix": [1, 3, 4],
    "targets": [0, 1],
    "scores": [[0.0, 1.0, 2.0], [-0.5, 0.25, 0.75]]
  },
  "candidate": {
    "prefix": [1, 3, 4],
    "targets": [0, 1],
    "scores": [[0.0, 1.0, 2.0], [-0.5, 0.25, 0.75]]
  }
}
```

```sh
python3 tools/qualification/diagnostics.py scores --input paired.json
```

NLL uses stable `(max - target) + log(fsum(exp(x - max)))`. Mean drift is signed `candidate - reference` and judged by absolute value: below `0.05` is noise, at least `1.0` is corruption, and the interval is flagged for review. Greedy ties use the lowest index. On the first argmax divergence, `heapq.nlargest(2, ...)` reports each side's top-2 IDs, scores and margin; a matching trace prints no divergence. Exit status is `0` pass, `2` review, `1` corruption, divergence, invalid data or error.

Teacher-forcing actively restores a pre-step snapshot and prefills each known target after a one-step `logits` request, rather than free-running. It prints the Inspect capability preflight, bounds targets to 64 and prefix plus targets to 131072, caps total retained reply payload bytes at 64 MiB across the whole trace, rejects excess chunks or bytes before retention, compares two resident models with the same policy and exits with the comparison status. Provide comma-separated u32 token lists:

```sh
python3 tools/qualification/diagnostics.py teacher-force \
  --socket /tmp/mfrt-private/serve.sock --model MODEL --reference-model REFERENCE \
  --prefix 1,3,4 --targets 5,6
```

Slot rotation takes two to four distinct `--prompt` token lists, `--max-steps` in `1..256`, `--output tokens|logits`, and `--repeat` in `1..8` (default `2`, total identical runs including the serial oracle). It runs the serial oracle, fresh-session repeats and all cyclic rotations. Each rotation opens and prefills sessions individually, queues Generates with `credits: 0`, releases all with one atomic `Credit` grant, then reads exact framed replies in one demultiplexing loop with timeouts. It checks request ID, opcode, session, flags, payload size, bodies, chunk count and retained bytes before retaining them, with per-request chunk limits (0 for control, 1 for teacher-forcing, `max_steps` for generation) and a 64 MiB retained-reply cap per teacher trace or demultiplexing batch. It compares outputs by logical prompt index and closes sessions normally. On error it closes the socket, which is MFRT cancellation/close for that connection. Malformed or deeply nested JSON, oversized integers, invalid timeouts and NLL overflow fail with diagnostics rather than tracebacks. The preflight prints that send order or interleaving does not establish shared batching; verify dispatch with server counters or a trace under [independent decode rows](#independent-decode-rows).

```sh
python3 tools/qualification/diagnostics.py rotate \
  --socket /tmp/mfrt-private/serve.sock --model MODEL \
  --prompt 1,3,4 --prompt 1,5,6 --max-steps 4 --repeat 2
```

### Optional CUDA projections and graph replay

On a Linux CUDA host, compare the default kernels with each opt-in mode:

```sh
for mode in dp4a mma graph combined; do
  cargo +1.89.0 run --locked --release -p minifield-backend-cuda --example cuda_ampere -- \
    --compare "$mode" --warmups 2 --cycles 7 --prompt 128 --steps 16
done
cargo +1.89.0 test --locked -p minifield-backend-cuda --test parity greedy:: -- \
  --ignored --nocapture --test-threads=1
```

`CudaOptions::int8_decode` selects DP4A for one to four rows on `sm_86` or newer. `int8_prefill` selects signed MMA for at least 16 rows on `sm_80` or newer. Both quantize activations for eligible group-128 INT8 projections and can change near ties. Inspect actual dispatches, not just the requested mode. These switches and `decode_graph` default off, independently of the server's KV precision.

For the ordinary `sm_86` FFN, compare both placements of SwiGLU at 32 and 64 rows with activation quantization off. Require bit-identical down-projection outputs, including multiple scale groups, plus exact scores and generated IDs on matched appends. Check neighboring lengths, the pruned final row, missing optional operations and mixed formats. The paired and down kernel names are the same on both paths, so launch counts alone can't establish a speedup.

For token prefill scheduling, compare isolated and unmerged executions at 63, 64, 65, 96, 97, 128 and 129 rows. Include a sliding wrap and a 512-row boundary. Check every score bit, the next token, observed forward passes, cancellation during the first layer slice and tight-memory fallback. `scripts/check.sh gpu-cuda` includes the native session case. Alternate warmed server runs against the same FFN policy and report median append time and peak accounted bytes separately.

`graph` and `combined` use F32 copy-on-write attention pages. Require eager fallback with no captures or replays and `model.timed=false`. Don't report fallback timing as graph throughput. Use the `greedy::` hardware tests to check replay on stable storage, recapture at the dense split-K boundary, eager fallback for static packed allocations and F32 page changes, and behavior across snapshot restores.

For packed replay, use a Linux RTX A4000 with CUDA virtual memory support. Compare the same synthetic short convolution, full attention and sliding attention model with `Int8G64` KV in both arms. Only `decode_graph` changes.

```sh
for steps in 65 80; do
  cargo +1.89.0 run --locked --release -p minifield-backend-cuda --example cuda_ampere -- \
    --compare packed --warmups 2 --cycles 5 --steps "$steps" || exit 1
done
```

Each invocation prints one JSON object. With automatic prompts of 910 and 890 tokens respectively, decode crosses a 32-token window boundary and one 2 MiB increase in full-cache backing. In `model.correctness`, check every generated token and every finite vocabulary score for exact equality. Step numbers start at one. Require captures on the first step and at the observed increase, one graph launch and control update per step, hits on all other steps and no direct launches in the replay arm. An eager fallback doesn't qualify.

`model.warmup` and `model.pairs` alternate arm order with fresh sessions. `decode_s` measures completed decode only, including capture and growth but excluding prefill and score inspection. Report the median and spread of `steps / decode_s` and the median paired packed/default throughput ratio from `model.summary`. The separate steady rates omit the same two capture steps from both arms. No speed threshold applies.

## Schema-constrained generation

Schema-constrained verification is opt-in behind `minifield-json-grammar`'s
`verification` feature over the existing public executor and
`minifield-text-generation` request/result types. It uses a bounded exact 3/8
schema-only suffix predictor (`spec::SuffixDrafter`) with only the
most recent continuation, while ordinary `minifield-text-generation` suffix
drafting keeps its original 3/6 index and unchanged crate policy. Schema mode
requires greedy sampling, rejects non-None consensus and decimal options,
requires `proposal_limit <= 15` and nonzero history capacity, and preserves
serial/EOS/stop and incomplete-budget errors. Check the grammar and real batch
path on CPU with:

```sh
cargo +1.89.0 test --locked -p minifield-json-grammar --features verification --lib --test verified_generation
cargo +1.89.0 test --locked -p minifield-text-generation --lib --test verified_generation
cargo +1.89.0 run --locked --release -p minifield-json-grammar \
  --features verification --example schema_decode -- --warmups 2 --cycles 6
```

Require matching serial and drafted IDs, a validated schema document, honest
forward-pass counts and fewer target passes than serial masked generation.
Keep the unconstrained suffix control unchanged with
`cargo +1.89.0 run --locked --release -p minifield-text-generation --example suffix_decode -- --backend cpu --warmups 2 --cycles 7 --max-draft 15`.

## Four measurements

**Encoding conformance:** known bytes, layout order, scale rounding, codebook values, reserved codes, dimensions, malformed headers. Use hand-defined fixtures and independently decoded values.

**Implementation parity:** CPU/GPU, raw/repacked, and full/cached execution on the same decoded weights. Require finite values, declared absolute/relative tolerances, and stable argmax. Exercise dispatch boundaries, awkward dimensions, limits, cancellation, and recovery.

**Quantization quality:** compare the quantized artifact with a dense/training reference on frozen evaluation data. Report task accuracy, rejection and false rejection where relevant, plus logit/argmax diagnostics. Runtime parity can't establish model quality.

**Performance:** use the same assets, prompts, context, precision, adapter, and power conditions. Separate initialization, warmup, cached-base prefill, steady inference, and wall time. Record sample counts and dispersion before interpreting small differences. For kernel optimization branches, build and copy the baseline `minifield-eval` release binary to a temporary path outside Git before making edits, so matched A/B comparisons run against the same frozen inputs and hardware state without rebuilding `main`.

## Bundle qualification

Use an explicit profile as described in [tools/qualification](../tools/qualification/README.md). Paths resolve relative to the profile, so private directories never enter source.

```sh
scripts/check.sh qualify /absolute/profile.json
scripts/check.sh bench /absolute/profile.json
```

The runner records hashes, source identity, adapter, requested/effective policy, dispatches, timings, resource accounting, tokens, and logits. Benchmarks interleave raw/down/auto across full/cached execution, with warmups and repeated runs. Incomplete/nonfinite output, unexpected fallback, incompatible references, and declared gate failures reject.

Historical [FFN measurements](ffn-prefill-experiments.md) explain LUT2 and useful shapes. They belong to their recorded revision/device. Use a fresh matched baseline when accepting a change.

### Split GGUF prediction checks

Use the [prediction CLI](../crates/infer-cli/README.md) directly for paired media paths. Keep manual checks separate from the synthetic repository tests. Prepare a matched primary and companion, their reference outputs and an empty scratch directory `Q` outside Git. Record the revision, backend, hashes of both containers, any JSON supplement and each input, and the comparison tolerances before the run. Use raw JSON arrays: token IDs, time-major mel rows at the declared width and code frames in book order. Don't add a BOS, text wrapper or tokenizer.

Set `INFER` to the built binary, `PRIMARY` and `COMPANION` to the input paths and `CONFIG` only if missing media settings require a [JSON supplement](architecture.md#split-media-metadata). Set `ASSET` to cover both containers and the optional JSON together, `RUNTIME` to at least that limit with room for decoded weights and working storage, and `CONTEXT` to cover the inputs and expanded decoder rows. Set `DEVICE` to `cpu` or an explicit CUDA ordinal such as `cuda:0`. Place `tokens.json`, `mel.json` and `codes.json` in `Q`. For a pair supporting all these paths, run in Bash:

```bash
pair=(--gguf "$PRIMARY" --companion "$COMPANION" --backend "$DEVICE"
      --max-asset-bytes "$ASSET" --max-runtime-bytes "$RUNTIME"
      --max-context-tokens "$CONTEXT")
if [[ -n ${CONFIG:-} ]]; then pair+=(--companion-config "$CONFIG"); fi
predict() {
  MINIFIELD_TELEMETRY=0 "$INFER" "${pair[@]}" --input "$1" --output "$2" "${@:3}" \
    < "$Q/$1.json" > "$Q/$DEVICE-$1.$2"
}
predict tokens logits || exit 1
predict mel logits || exit 1
predict tokens wav --max-output-tokens 1 || exit 1
predict codes wav || exit 1
```

Require one finite score per vocabulary row and compare scores and argmax with the matching references. Direct codes test the decoder, not prediction: check mono 16-bit WAV headers, sample rate, exactly `frames * frame_stack * hop_length` samples and reference PCM. For conditioned synthesis use an input known to produce a non-EOS frame; an empty WAV doesn't demonstrate synthesis. Record unsupported paths separately. Repeat on each claimed device; compare `--repack-int8 true` against a reference for that lossy conversion, not byte equality with the default decode.

With synthetic pairs, compare scalar KV counts with equivalent block arrays containing zeros for convolution. Compare raw frequencies and padded rotary masks with their explicit active widths. Use different input and output matrices so an accidental tie changes logits. Require inconsistent attention counts, a conflicting supplement, a missing required field, duplicate or unused weights and an aggregate asset limit one byte short to fail with a diagnostic and empty stdout.

### Resident GGUF prediction checks

Use the same inputs and references over [MFRT v1](serve-protocol.md). Send `Load` with `model_id`, `device`, primary `path`, `companion` and, only if needed, `companion_config`. Use server-local paths. Check the combined file sizes, including the supplement, against `2 × device budget + 16 MiB` and the supplement alone against 1 MiB. Repeat with `repack_int8` omitted and `true`, checking scores against the matching reference and comparing `Inspect` model `resident_bytes` on eligible weights. Also check a single GGUF without companion fields. Reject a supplement alone or any GGUF option on a directory, including `repack_int8:false`. Failed loads must leave existing sessions usable.

After `Load` succeeds, verify the device and declared inputs and outputs with `Inspect`. For each supported path, `Open` a fresh session with room for the input and advancing steps. Send one `Prefill` field containing the corresponding JSON array. Use `priority:"Live"` and positive `credits` on `Generate`; replenish with `Credit` as needed. Read through the separate final reply, then `Close`.

| Prefill | Generate fields | Comparison |
| --- | --- | --- |
| `tokens` or `mel` | `{"output":"logits","max_steps":1}` | First raw score vector against CLI logits. Unlike the CLI score query, this also advances the session. |
| `tokens` | `{"output":"pcm","max_steps":1,"finish":true}` | One predicted frame plus tail against conditioned synthesis. |
| `codes` | `{"output":"pcm","finish":true}` | All submitted frames plus tail, without prediction. |

For both audio paths, check the reported sample rate and concatenate signed 16-bit samples in chunk order. Compare with the WAV data, not its header. A terminal is not a PCM chunk.

## Browser gate

Run `scripts/check.sh wasm` and `npm test`, then [actual browser qualification](../web/README.md) with installed Chrome, hardware WebGPU and the `wasm-bindgen` CLI matching `web/Cargo.toml`. Use a synthetic eight-class classifier, repeated prompts sharing a prefix and a separate synthetic generation bundle with compositional choice tails, selectors and grammar coverage. The converter's small classifier tokenizer alone isn't a generation fixture.

Build the native `classify` example and use the **same** classifier and prompts in both runs. With the scratch files prepared as described in the browser guide:

```sh
cargo +1.89.0 build --locked --release -p minifield-web-demo --example classify
"${CARGO_TARGET_DIR:-target}/release/examples/classify" "$Q/classifier" "$Q/prompts.json" \
  --classes 8 --context 512 --lut2 raw --prefix false > "$Q/native.json"
scripts/check.sh browser --bundle "$Q/classifier" --generation-bundle "$Q/lm" \
  --prompts "$Q/prompts.json" --classes 8 --expected "$Q/native.json" \
  --out "$Q/browser.json" --module blob
```

Require `passed` and `nativeComparison`, a real adapter, matching asset hashes, finite full/cached/native scores, exact argmax and `abs(delta) <= 0.000025 + 0.00001 * abs(reference)`. Check all 64 scheduler yields, rejected empty input followed by recovery, streaming, choice, warmed constrained generation, zero budget and content-free telemetry including opt-out and failed delivery. Record browser, adapter, revision and WASM identity. A browser-specific failure blocks browser support.

## Publication checklist

The [runtime build workflow](../.github/workflows/build.yml) produces nine `.tar.gz` archives. Each includes `LICENSE`, `THIRD_PARTY.md` and `REVISION`. Each native row covers x86_64 and aarch64. Six archives include `minifield-serve`.

| Count | Platform and package | Other contents | `minifield-serve` backends |
| --- | --- | --- | --- |
| 2 | Linux `minifield-infer-<target>` | CPU `minifield-infer` | CPU, `wgpu` |
| 2 | macOS `minifield-infer-<target>` | CPU `minifield-infer` | CPU, `metal`, `wgpu` |
| 2 | Windows `minifield-infer-<target>` | CPU `minifield-infer.exe` | Not built or shipped |
| 2 | Linux `minifield-cuda-<target>` | CUDA-enabled `minifield-eval` and `minifield-infer` | CPU, `cuda` |
| 1 | Browser `minifield-web-wasm32-unknown-unknown` | Paired JS and WASM, type declarations and `assets.json` under `pkg/` | Not built or shipped |

A pull request changing `build.yml` runs **Build runtime**. Require all nine target jobs and exactly nine uploaded archives. Check the logged `tar -tzf` listings against the table and `REVISION` against the build SHA. Require executable servers in all six Unix packages, all three binaries in each CUDA package and no server in Windows or browser packages. Both publication jobs must be skipped for pull requests. A local `check` doesn't verify release packaging.

Pushes and manual runs on `main` publish a Cloudflare R2 release and a dated GitHub Release (`vYYYY.MM.DD.<run_number>`) with the archives and `SHA256SUMS`. The nightly run at 03:17 America/Toronto publishes to Cloudflare R2 only.

- A fresh clone runs portable checks without sibling repositories, private models, or global Python packages.
- README commands, supported-format claims, active links, and crate paths match the tree.
- Contracts and locks are pinned. Attribution and third-party notices are retained.
- Only compact synthetic fixtures are tracked. Weights, customer prompts, credentials, generated reports, and personal paths stay outside Git.
- Hardware claims name the tested device/browser and evidence. Gaps are explicit.
- Experimental kernels are opt-in and can't silently replace defaults.
- Resource and input limits have boundary tests and useful errors.
- Archive qualification output with the release revision and asset hashes outside Git.

A product release also needs application authorization, privacy, session behavior, and task-quality gates. This repository doesn't implement or certify those application behaviors.
