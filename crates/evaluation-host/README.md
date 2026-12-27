# Evaluation host

`minifield-eval` loads an actual runtime bundle once, prepares frozen inputs, warms the selected backend, and reports completed predictions. The qualification controller owns candidate/champion pairing and the `15` second gap between fresh measured processes.

Build the CPU reference host:

```sh
cargo build --locked --release -p minifield-evaluation
```

Build the WGPU host and evaluate on a hardware Metal adapter:

```sh
cargo build --locked --release -p minifield-evaluation --features wgpu
./target/release/minifield-eval --request /absolute/request.json
```

Build the dedicated native Metal host on macOS:

```sh
cargo build --locked --release -p minifield-evaluation --features metal
```

Build the native CUDA host on Linux:

```sh
cargo build --locked --release -p minifield-evaluation --features cuda
```

Set `backend` in the request to `cpu_reference` for the Rust CPU implementation, `wgpu_metal` for WGPU on a hardware Metal adapter, `native_metal` for native Metal on macOS, or `native_cuda` for native CUDA on Linux. GPU selections require the corresponding build feature and a usable device. The host never substitutes WGPU or CPU for a missing backend or device.

## Native kernel disk cache

Add `--kernel-cache DIR` to `--request PATH` to reuse compiled PTX on native CUDA. This process option isn't a JSON field or a tokenization option. Caching defaults off. CPU, WGPU and native Metal accept valid cache flags but don't read or write the cache directory. Native Metal uses the embedded `metallib` when available, with runtime MSL compilation as the fallback.

For CUDA, use a physical local path without symlinks to a trusted private directory owned by you (mode `0700`). The compiled code isn't authenticated. Incompatible entries and entries unused for over seven days are purged. Cache failures fall back to live compilation.

With a directory, `--kernel-cache-max-mb N` overrides the 64 MiB cap in positive whole MiB. Entries can exceed half the cap; eviction targets half only under pressure. Writes that can't fit are skipped. Run `minifield-eval --clear-kernel-cache DIR` alone for [scoped cleanup](../../README.md#native-kernel-disk-cache). Neither the request nor the result schema changes. Backend construction still counts toward initialization time.

### Qualify CUDA cross-process reuse

On Linux with CUDA and NVRTC, use a fresh physical scratch directory `Q` outside Git. Build once and run each route in a fresh process:

```sh
DEVICE=cuda:0
cargo +1.89.0 build --locked --release -p minifield-evaluation --features cuda --bin minifield-eval --example kernel_cache
EVAL="${CARGO_TARGET_DIR:-target}/release/minifield-eval"
PROBE="${CARGO_TARGET_DIR:-target}/release/examples/kernel_cache"
"$PROBE" --backend "$DEVICE" --expect disabled > "$Q/disabled.json"
"$PROBE" --backend "$DEVICE" --kernel-cache "$Q/probe" --kernel-cache-max-mb 64 --expect populated > "$Q/populated.json"
"$PROBE" --backend "$DEVICE" --kernel-cache "$Q/probe" --expect hit > "$Q/hit.json"
"$PROBE" --backend "$DEVICE" --kernel-cache "$Q/matched" --rounds 6 > "$Q/matched.json"
"$EVAL" --clear-kernel-cache "$Q/probe"
"$EVAL" --clear-kernel-cache "$Q/matched"
```

Require identical device identity, output bits and nonzero dispatch counts across routes. A hit must load the complete CUDA module and resolve every registered function without opening NVRTC or compiling source. A file alone isn't proof. Compare paired constructor samples separately from first population and full evaluation.

For a full-host comparison use identical `native_cuda` requests, first in correctness phase, then in measure phase with two warmups and six cycles. Keep the [frozen baseline](../../docs/procedure.md#four-measurements) at `BASE`. Prime the cache with correctness and verify it with the probe:

```sh
"$BASE" --request "$Q/correct.json" > "$Q/base-correct.json"
"$EVAL" --request "$Q/correct.json" > "$Q/off-correct.json"
"$EVAL" --request "$Q/correct.json" --kernel-cache "$Q/eval-cache" > "$Q/fill-correct.json"
"$EVAL" --request "$Q/correct.json" --kernel-cache "$Q/eval-cache" > "$Q/hit-correct.json"
"$PROBE" --backend "$DEVICE" --kernel-cache "$Q/eval-cache" --expect hit > "$Q/eval-cache-proof.json"
```

Check matching hashes, finite nonconstant scores with identical bits, predictions, completed counts and raw dispatches. Repeat with `measure.json` for at least six rounds, alternating order and leaving 15 seconds between measured processes. Give each fill a new directory, keeping the primed one for hits. Report medians and spread for process wall time, initialization, warmup and measured cycles separately. Repeat full and cached classification independently. Clear each trial directory with the standalone command.

## Request contract

The input is strict JSON with `schema_version: 1`. Unknown fields reject.

```json
{
  "schema_version": 1,
  "backend": "wgpu_metal",
  "arithmetic": "f32",
  "task": "classifier",
  "bundle": "/absolute/bundle",
  "tokenizer": "/absolute/bundle/tokenizer/tokenizer.json",
  "inputs": "/absolute/classifier-inputs.json",
  "classes": 3,
  "context": 512,
  "mode": "full",
  "warmups": 2,
  "measured_cycles": 6,
  "phase": "measure",
  "deadline_seconds": 120,
  "lut2_mode": "auto",
  "max_lut2_bytes": 67108864
}
```

The bundle contains a sequence `config.json` and `model.safetensors`. The configuration declares the layer order and dimensions; the tensor names, shapes and stored representations must agree. `architecture`, `model_type` and `architectures` are optional metadata and do not select the computation. Activations and accumulation use F32. Stored weights may use an admitted dense, INT8, NF4, ternary, or mixed representation. Each representation needs its own matched reference.

`phase` is `correctness` or `measure`. Correctness requires `measured_cycles: 1`. Both phases use the same model, completion, readback, and decision path. Configured warmups precede the recorded cycles in either phase. The controller normally sets correctness warmups to `0`.

For `task: classifier`, `classes` must match the rows of the dense `classification_head.weight` tensor `[classes, hidden_size]` and `num_labels` if present in the config. Mode is `full` or `cached`. Cached mode finds the longest shared token prefix while leaving at least `1` tail token per case. It prepares this base once outside measured work; every cycle completes a fresh tail prediction from that immutable base.

For `task: pointer`, use `mode: full` and omit `classes`. The bidirectional encoder requires these fields in `config.json` (example projection width `4`):

```json
{
  "use_cache": false,
  "pointer_head": {"format": "minifield.joint-pointer/1", "projection_dim": 4}
}
```

Supply four dense tensors, `pointer.start_query.weight`, `pointer.start_key.weight`, `pointer.end_query.weight`, and `pointer.end_key.weight`, each shaped `[projection_dim, hidden_size]`. A causal cache, mismatched head dimensions, or invalid question rejects the request before warmup.

`lut2_mode` is `raw`, `off`, `down`, or `auto`. It selects admitted lossless representations for the causal classifier. Pointer inference consumes its canonical stored operands. The model file and same-precision reference stay fixed when changing this runtime option.

## Frozen inputs

Classifier cases supply exactly one of `text` or `token_ids`. Text tokenization happens before warmup and measurement. Frozen IDs bypass tokenization but retain the tokenizer asset hash in the evidence.

```json
{
  "schema_version": 1,
  "task": "classifier",
  "cases": [
    {"id": "request-a", "token_ids": [1, 31, 42]},
    {"id": "request-b", "token_ids": [1, 31, 57]}
  ]
}
```

Pointer cases supply frozen token IDs and question roles. Segment `0` marks padding. Each nonzero segment label occupies one contiguous request; rotary positions restart inside each segment. Omitting `segments` makes every token active in a single segment.

```json
{
  "schema_version": 1,
  "task": "pointer",
  "cases": [{
    "id": "request-a",
    "token_ids": [1, 20, 21, 30, 31],
    "segments": [1, 1, 1, 1, 1],
    "questions": [
      {"query_index": 0, "option_indices": [1, 2], "kind": {"type": "choice"}},
      {"query_index": 0, "option_indices": [], "kind": {
        "type": "extract", "absent_index": 1, "source_start": 3,
        "selectable": [true, true], "presence_threshold": 0.5
      }}
    ]
  }]
}
```

The other question kinds are `{"type":"ordinal"}` and `{"type":"binary","positive_option":1}`. Allowed candidates must be in the query's active segment. Question counts are bounded to `64`; token capacity is bounded by the caller, model config, and encoder's `8192` token limit.

To freeze texts with the actual runtime tokenizer:

```sh
./target/release/minifield-eval --tokenize /absolute/tokenizer.json /absolute/texts.json
```

`texts.json` is an array of strings. Stdout is the corresponding array of token-ID arrays, with automatic BOS insertion disabled.

## Timing and completion policy

Initialization includes reading and hashing the consumed assets, admission, upload, opening one session, validating frozen inputs, and preparing any cached base. The same session serves warmup and all measured cycles. Warmup duration is separate. Every recorded cycle measures one complete prediction, including host task construction, recording, submission, polling, readback, and decoded decisions.

The completion loop checks its deadline before and after every poll and sleeps `1` ms after `Pending`. This fixed policy contributes to end-to-end latency. CPU recording may finish inside a single poll; a late result still fails. Deadline checks also cover loading and final host decoding. A failure exits without a success record.

Measured cycles run back to back on fixed inputs. No sleep or optional output length changes the work inside a cycle. The outer controller spaces independent processes and pairs revisions. Warmup dispatches are excluded from measured dispatch counts.

## Output and evidence

Stdout contains one JSON object. Its fields are `schema_version`, `backend`, `artifacts`, `initialization_seconds`, `warmup_seconds`, `cases`, `dispatch_counts`, and `resources`.

Backend evidence records `implementation`, `api`, `device`, and `driver`. WGPU preserves driver-reported strings, including empty values, inside an explicit versioned identity. Native Metal records its registry ID and Objective-C binding version, with unavailable driver versions stated explicitly. Native CUDA records the driver version, compute capability, and device ordinal. Artifact evidence hashes the exact consumed weights, config, tokenizer, and inputs.

Each case records `completed_predictions`, `elapsed_seconds`, per-cycle `latencies_seconds`, continuous `outputs`, and discrete `predictions`. Classifier outputs are logits and predictions are stable first-maximum class indices. Pointer outputs concatenate start logits `[Q,T]`, end logits `[Q,T]`, then continuous answer values in question order:

- Choice: option probabilities.
- Ordinal: continuous expected level, then option probabilities.
- Binary: positive-option probability, then option probabilities.
- Extraction: presence probability.

Discrete pointer decisions are `choice/index`, `ordinal/level` (an integer), `binary/value` (a boolean), `span/start/end` (half-open source-relative tokens), or `absent`. The controller checks continuous tolerance and exact discrete decisions separately. Backend logits retain their F32 values, promoted exactly to FP64 for JSON reporting. Pointer probability, presence, expected-level, and span-score calculations use FP64 host arithmetic, matching the pinned training decoder; they aren't rounded to F32 before a threshold or tie decision.

The decoder applies Neumaier compensation to softmax denominators and ordinal expectations in candidate order. This fixes a Python 3.12/3.13 numerical policy explicitly: tiny positive terms survive accumulation, so threshold decisions match the pinned source. Integer ordinal levels round half away from zero. Admission checks the rounded level; the continuous expectation retains any endpoint rounding residue. The host preserves these FP64 continuous values through JSON reporting.

Dispatch counts are the difference between snapshots immediately after warmup and after the measured loops. Decreasing or disappearing counters and changed backend identity reject. GPU responses also include `gpu_dispatches`, the checked sum of measured raw-kernel deltas. This stable aggregate permits a frozen dispatch requirement while candidates introduce new kernel names. Raw names/counts remain recorded; CPU responses omit the aggregate. Resources report current and peak backend-accounted bytes. The peak spans initialization, warmup, and measured work; it isn't driver memory or process RSS. CPU internal mathematical vectors aren't included in this backend counter.

## Checks

```sh
cargo test --locked -p minifield-evaluation
cargo clippy --locked -p minifield-evaluation --all-targets --features wgpu -- -D warnings
```

Tests load compact synthetic classifier and pointer assets through the real CPU loader/executors, compare full/cached results, verify consumed hashes, exercise fixed work and continuous/discrete serialization, reject nonfinite values, check deadlines across CPU recording, and prove unsupported backend selections fail. Hardware measurements require the controller's actual-bundle qualification.
