# Runtime inference telemetry

The browser bindings and native CLI report one terminal record per started inference,
not one per token, frame or chunk. Browser `classify`, `classify_cached` and `choose` and
native last-position logits and classes use `single_step`. Text generation, including
browser `generate` and `generate_json`, uses `autoregressive`. The CLI also reports one
record for a PCM or WAV prediction. Model loading, browser pointer calls and `warm_tools`
don't emit inference records. Rejected input after model load emits a failed inference
with zero predictions.

The default receiver is `https://telemetry.minifieldlabs.com/insert/jsonline`, the deployed
VictoriaLogs JSON-line endpoint. VictoriaLogs assigns receipt time; records contain elapsed
durations and no start/end timestamps. This schema is `minifield.runtime-inference/1`.

## Deployment configuration

Delivery is enabled by default in the CLI binary and browser bindings. The record builder
does not send requests. To keep a run local, disable delivery or select a loopback receiver
before inference.

Browser configuration applies to the WASM module instance. Set it in the same Worker that
loads the runtime, before calling inference:

```js
import init, { configure_telemetry, flush_telemetry } from "./pkg/minifield_web_demo.js";
await init();
configure_telemetry({
  integrationId: "example-command",
  productId: "example-product",
  applicationId: "example-app",
  applicationVersion: "1.2.0",
  environment: "production",
});

// Deployment opt-out:
configure_telemetry({ enabled: false });

// Optional alternative receiver:
configure_telemetry({ enabled: true, endpoint: "https://metrics.example.com/insert/jsonline" });

// Before explicitly terminating the inference Worker:
await flush_telemetry();
```

Origin defaults to the executing page/Worker's HTTP(S) origin, with path, query, and fragment
removed. `websiteOrigin` can explicitly name the embedding application origin. Localhost
defaults to `development`; other origins default to `production`. Preview/test deployments
should set their environment explicitly. Integration ID defaults to `minifield-web`.
Deployment labels accept up to 128 ASCII letters, digits, or `._:/@+-`.

The CLI supports `MINIFIELD_TELEMETRY=0` (also `false` or `off`) to disable delivery.
Optional settings are `MINIFIELD_TELEMETRY_ENDPOINT`, `MINIFIELD_ENVIRONMENT`,
`MINIFIELD_INTEGRATION_ID`, `MINIFIELD_PRODUCT_ID`, `MINIFIELD_APPLICATION_ID`, and
`MINIFIELD_APPLICATION_VERSION`. Defaults are the receiver above, `production`, and
`minifield-infer`. Native library embedders supply their own origin/platform fields and
delivery through `run_with_reporter`; `run_with_io` performs no network I/O.

Endpoints require HTTPS; loopback HTTP is accepted for local tests. Configuration changes
discard pending browser batches and abort active requests. Browser batching waits up to 1
second, keeps at most 64 queued records / 48 KiB, and permits 1 request in flight.
Overflow records are dropped. Requests use write-only `no-cors` delivery, omit credentials
and referrer, use the required `follow` redirect mode, and time out after 5 seconds. The native binary makes one
bounded request after producing stdout, waiting at most 5 seconds before exit. Delivery failure never changes inference
results. Delivery is best effort; these are operational statistics, not billing records.

## Record fields

All listed fields are present. `null` means unavailable or inapplicable; zero is a measured
zero. IDs use `inf_` plus a UUIDv7 encoded according to the
[TypeID specification](https://github.com/jetify-com/typeid).

| Field | Meaning |
| --- | --- |
| `schema_version` | `minifield.runtime-inference/1` |
| `inference_id` | Unique UUIDv7 TypeID for this terminal inference |
| `mode` | `single_step` or `autoregressive` |
| `status` | `completed` or `failed` for the current host APIs |
| `error_code` | Bounded stage code on failure, never error text |
| `runtime.version` | Runtime package version |
| `runtime.build_id` | SHA256 of Rust/WGSL/Metal/browser module sources, Cargo files, target, and build profile |
| `runtime.git_commit` | Build-time source revision, nullable for source archives |
| `runtime.target` | `native` or `wasm` |
| `model.id` | `sha256:` followed by the bundle fingerprint |
| `model.name` | Human-readable model name, currently unavailable from the raw-assets load API |
| `model.revision` | Bundle fingerprint |
| `model.bundle_sha256` | Domain-separated SHA256 of config, weights, and tokenizer SHA256 digests, in that order |
| `model.architecture` | Optional validated label from the model metadata, otherwise null |
| `model.parameter_count` | Logical dense-equivalent parameters across the whole admitted bundle |
| `model.weight_formats` | Sorted, distinct floating, packed and scale formats across that bundle |
| `origin.integration_id` | SDK/deployment integration label |
| `origin.product_id` | Optional product label |
| `origin.website_origin` | Scheme, host, and port only; nullable for native |
| `origin.application_id` | Optional native/browser application label |
| `origin.application_version` | Optional application release |
| `origin.environment` | `production`, `preview`, `development`, or `test` |
| `hardware.kind` | `cpu` for native CPU or a software adapter, `gpu` for CUDA or a GPU adapter |
| `hardware.vendor` | Coarse vendor from the actual device when known, otherwise null |
| `hardware.architecture` | Device architecture when known (e.g. `arm` or `x64` on CPU), otherwise null |
| `platform.host` | `native` or `browser` |
| `platform.os` | `{family, major_version}` or null; version currently null |
| `platform.browser` | `{family, major_version}` or null; full user-agent string excluded |
| `execution.backend` | Actual executing backend: `cpu`, `cuda` or `webgpu` |
| `execution.compute_precisions` | `["fp32"]` for current production kernels |
| `execution.elapsed_ms` | Input preparation through terminal inference result; excludes loading and delivery |
| `execution.tokenization_ms` | Elapsed through tokenization, when available |
| `execution.time_to_first_token_ms` | Time to first emitted token; null for single-step or no token |
| `execution.tokens` | `{input, output}` logical tokens only; non-token input is null and non-token output is zero |
| `execution.cache` | `{token_positions_reused, rebuilds}` for prefix branching within this call |
| `execution.prefill` | Phase record described below |
| `execution.decode` | Phase record for autoregression, null for single-step |
| `execution.estimated_flops` | Decimal string for estimated sequence work, preserving integer precision |
| `execution.flops_estimator_version` | `sequence-dense-equivalent/1` |
| `execution.flops_estimate_coverage` | `complete` for successful calls within the estimator's scope, `partial` for failures |
| `execution.fallback_used` | A cached attempt required full-prompt recomputation |
| `single_step` | `{predictions_produced, alternatives_evaluated}` or null |
| `autoregressive` | `{decoding_mode, constraint, max_output_tokens, stop_reason}` or null |

## Model and device identity

`model.architecture` is descriptive, not an execution selector. A supplied label is eligible
only if it is 1–64 ASCII bytes, starts with a letter or digit and otherwise contains only
letters, digits, `_` or `-`. An absent or ineligible value is JSON `null`. The runtime
doesn't trim or truncate a label, extract a filename or try another field to replace an
ineligible value. This reporting rule does not change the configuration or reject inference.
Use public, non-sensitive labels.

The bundle fingerprint is
`SHA256("minifield.runtime-bundle/1\0" || config_digest || weights_digest || tokenizer_digest)`.
The separator ends with one zero byte. Each digest is 32 raw bytes, not hexadecimal text.
For a directory the first two digests cover the exact config and SafeTensors file bytes.
For a single GGUF they cover the original header up to the aligned tensor-data start
(including alignment padding) and the entire file, respectively. For a pair, the config
digest hashes the primary and companion aligned headers followed by the exact JSON
supplement bytes (empty if absent). The weights digest hashes both complete files in
primary, companion order. Each part in either paired digest is prefixed by its byte length
as a little-endian unsigned 64-bit integer. The final digest covers the tokenizer
bytes if consumed, or is 32 zero bytes if not. Renaming files doesn't change identity;
changing a consumed file, even its descriptive metadata, changes its fingerprint.

The inventory counts the root sequence, nested sequences, projections, tables, biases
and norms. Tied aliases and shared decoder weights count once. Packed matrices count as
their unpacked shapes, without scales or backend-private copies. Storage labels include
`fp32`, `bf16`, `fp16` (also for stored half-precision scales), `int8`, `nf4` and `ternary`
as admitted per tensor. GGUF reports the normalized representation actually admitted,
including any eligible INT8 repack, not a format guessed from the filename.

Hardware describes the executing device, not the model or the requested backend.
WebGPU may use a software adapter. The browser reports no GPU architecture because the
adapter interface doesn't expose one; it doesn't substitute the CPU architecture, backend
name or a marketing name. Unknown vendors stay null. No machine ID is created.

## Phase and prediction counts

Each phase contains `elapsed_ms`, `forward_passes`, `token_positions_processed`, and
`estimated_flops`. Prefill covers input preparation after tokenization and all prompt-side
passes, including cache creation and discarded work before fallback. Decode begins after
the first usable prefix. A failed prefill leaves decode measurements unavailable. Single-step
calls charge **all** passes to prefill, including criterion scoring or work performed after
preparing the input. Returning last-position logits or classes does not append a sampled
token. Neither scores nor audio samples are generated tokens.

`predictions_produced` is 1 for a successful single-step call and 0 on failure.
`alternatives_evaluated` reports the classifier width or number of criteria when available.
Choice input tokens count the base once plus all criterion tails. Cache reuse counts each branched prefix,
including prefixes constructed within the same inference. Decode KV-cache reads are already
accounted for by the FLOP estimator and aren't added to the prompt-cache reuse counter.

Autoregression currently uses `greedy` decoding. Constraint is `none` or `tool_call`.
The requested maximum is retained; stop reason distinguishes `end_token`, `output_limit`,
`context_limit`, `constraint_complete`, and `error`. Browser and native plaintext generation
don't append the last token at the output limit. For example, three emitted tokens can use
one prefill and two decode passes. Native stepped token generation from numeric input advances
even the final token, so three emitted tokens can use three decode passes. A zero generation
budget requires no model work. Counters measure actual passes, not a formula based on output
length.

## FLOP estimator

`sequence-dense-equivalent/1` estimates arithmetic for recorded sequence passes, using
2 FLOPs per multiply-add. It counts matrix products, QK/AV attention over visible keys
and short convolutions. It uses actual row counts, windows, cached context, final-layer
feed-forward row reduction and the classifier or vocabulary head width when scored.
Mixed precision doesn't change the equivalent arithmetic count. Warmup outside an
inference is excluded; new caches and fallback recomputation inside it are included.

This scope differs from the whole-bundle parameter inventory. Media calls include work
recorded by the participating sequences, not all arithmetic in downsampling, auxiliary
projections, code selection or waveform synthesis. Feature and code rows can contribute
to positions processed without counting as input tokens. The estimate also excludes
normalization, nonlinearities, dequantization, sampling and data movement. `complete`
means every recorded pass is included within this scope, not that all pipeline operations,
hardware instructions or energy were measured.

## Data and verification

Records exclude prompts, generated text, token IDs, model payloads, frame data, codes,
samples, scores, selected classes, tool names, file paths, full URLs, error messages,
machine identifiers and user/session identifiers. Browser transport sends no cookies and
no referrer. No storage or session identifier is used for telemetry.

For local qualification, `cargo +1.89.0 test --locked -p minifield-runtime-telemetry`
checks TypeIDs, label filtering, bundle hashes, formats, logical counts and phase totals.
`cargo +1.89.0 test --locked -p minifield-infer` exercises terminal callbacks, including
mixed media inventory, rejected input and zero-output work, without production delivery.
`npm test` checks batch bounds, configuration, opt-out, origin stripping and failed delivery.

The [browser harness](../web/README.md#actual-browser-qualification) checks actual WebGPU
classification and delivery to a loopback receiver.
With `--generation-bundle`, it also checks generation, choice, cached constrained generation
and zero-budget output. Its synthetic LM must have a 65,536-token head, a contiguous tokenizer
covering ASCII and single-token `true`/`false`, and weights that greedily select `a`.
Browser qualification uses environment `test` and a local receiver. For a manual CLI
run with a local receiver, set `MINIFIELD_ENVIRONMENT=test` **and**
`MINIFIELD_TELEMETRY_ENDPOINT=http://127.0.0.1:8080/insert/jsonline` (adjust the port
for your receiver). Setting the environment alone does not redirect delivery.
