# Minifield Runtime

Local inference in Rust on CPU, WebGPU, native Metal and native CUDA. One sequence engine runs token and continuous inputs, full or cached classification, segmented pointer prediction and optional audio input, code prediction and waveform decoding. A bundle's configuration and tensors determine its operations. Model names are optional metadata, not presets.

## Run a prediction

Use [minifield-infer](crates/infer-cli/README.md) with one local source: `--model-dir DIR` containing `config.json` and `model.safetensors`, or `--gguf FILE` for a supported GGUF v3 bundle. For split bundles, add `--companion FILE` and, only if needed, `--companion-config FILE` for missing media settings. No companion files are discovered automatically. The default backend is CPU.

```sh
printf 'Hello' | cargo run --locked --release -p minifield-infer -- \
  --model-dir ./bundle --bos true --max-output-tokens 12 --max-context-tokens 64
```

Text endpoints also need `tokenizer/tokenizer.json` under the bundle directory or beside the GGUF file. The [tokenizer](crates/text-tokenizer/README.md) supports a specific byte-level BPE profile, not arbitrary tokenizers. Its mapped IDs needn't cover every model output row. The CLI consumes the supplied prompt without adding a template.

Machine inputs are a single JSON array through EOF. Numeric input doesn't add a BOS or need a tokenizer for numeric or audio output. For example, read raw last-position scores from a classifier or decode two frames with a two-codebook decoder:

```sh
printf '%s\n' '[1,3,4]' | minifield-infer --backend cpu --gguf ./classifier.gguf \
  --input tokens --output classes
printf '%s\n' '[[0,1],[2,3]]' | minifield-infer --model-dir ./decoder \
  --input codes --output wav > output.wav
```

`--input mel` takes time-major model features, not a recording. `--output logits` returns vocabulary scores, `classes` returns class scores and `pcm` writes the same signed 16-bit little-endian mono samples as the WAV data. The requested pairing must exist in the bundle. Diagnostics go to stderr. CUDA-enabled Linux binaries accept `--backend cuda` or `cuda:N` and don't substitute another backend.

For a [conditioned decoder](docs/architecture.md#conditioned-generation), supply a JSON pair of mel rows and explicit prompt IDs. The host prepares features, builds the prompt and decodes the generated IDs.

```sh
minifield-infer --model-dir ./conditioned --input mel-tokens --output tokens \
  --max-output-tokens 128 < request.json
```

For example, score mel features with a sequence GGUF and a matching media companion:

```sh
minifield-infer --gguf "$PRIMARY" --companion "$MEDIA" --companion-config "$CONFIG" \
  --max-asset-bytes "$ASSET" --max-runtime-bytes "$RUNTIME" \
  --input mel --output logits < features.json
```

Omit `--companion-config` if the pair is self-contained. Both GGUF files and any JSON supplement count together against `--max-asset-bytes` (default 512 MiB). The supplement is also limited to 1 MiB. Set `--max-runtime-bytes` (default 2 GiB) at least as high as the asset limit. For single or paired GGUF, `--repack-int8 true` opts into lossy in-memory conversion of eligible matrices. It defaults to `false`.

For [paired causal execution](docs/architecture.md#paired-causal-execution) on Linux with CUDA, select two distinct ordinals and give an explicit context limit. For example, to read the current scores after two token IDs:

```sh
printf '%s\n' '[1,3]' | minifield-infer --model-dir "$BUNDLE" \
  --backend cuda:0 --continuation-device cuda:1 --max-context-tokens 4096 \
  --max-asset-bytes "$ASSET" --max-runtime-bytes "$PER_DEVICE" \
  --input tokens --output logits
```

Use a SafeTensors directory or replace `--model-dir "$BUNDLE"` with `--gguf "$PRIMARY"` and any companion options above. Both sources support tied and independent vocabulary heads. A tied model stores the token table once in the file and keeps a copy on each device. Set `ASSET` for the source bytes and `PER_DEVICE` for each device's weights, state and working storage, in bytes. Add `--continuation-max-runtime-bytes N` to give the second device a different limit. Only in paired mode can a runtime limit be smaller than the asset limit. Neither device can borrow the other's budget.

The [paired CLI](crates/infer-cli/README.md#two-cuda-devices) also accepts mel features, features followed by token IDs and supplied code frames when the bundle declares those inputs. The first device encodes features. The second predicts codes or decodes samples. A paired waveform decoder needs its own `codec.sequence`. Check the [server's paired endpoints](docs/serve-protocol.md#paired-placement-v2) separately.

Successful placement, replay from an immutable checkpoint and agreement between native hosts don't establish reference equivalence. When expert scores are nearly tied, streamed encoder drift can change which experts are selected and amplify downstream differences. Even identical supplied codes can yield different waveform samples if pitch or phase differs. Before release, [verify each bundle](docs/procedure.md#current-scores-and-paired-placement) against an independent reference using numerical tolerances agreed in advance.

For ordered numeric inputs, use [the CLI's `chunks` format](crates/infer-cli/README.md). You can mix token IDs, embeddings, streamed mel blocks and selections of token rows on a model that declares those inputs. To render a single conditioned unit, use `--output wav` or `--output pcm` with `--seed N` and an explicit `--max-output-tokens N` code-draw limit. The CLI reads one request to EOF and emits one result.

The CLI and browser bindings report content-free inference statistics by default. See [runtime telemetry](docs/runtime-telemetry.md) for the fields, endpoint and deployment opt-out (`MINIFIELD_TELEMETRY=0` for the CLI).

## Serve resident models on Unix

Run `minifield-serve` in the foreground on Linux or macOS. Use a new private directory (mode `0700`) and a short, unused socket path:

```sh
dir=$(mktemp -d /tmp/mfrt.XXXXXXXX) || exit 1
printf 'Socket: %s/s\n' "$dir" >&2
minifield-serve --socket "$dir/s" --memory-limit cpu=1073741824 \
  --max-sessions 8 --max-sessions-per-model 4
```

Wait for `ready` on stdout. This example allows eight open sessions across all clients, at most four per model, and a 1 GiB CPU backend budget. Leave room for caches and working storage as well as weights. Device accounting isn't a limit on process RSS.

A source build (`cargo build --locked --release -p minifield-serve`) includes CPU by default. Native Linux packages add `wgpu`, native macOS packages add `metal` and `wgpu`, and Linux CUDA packages add `cuda`. Enable each desired device with its own `--memory-limit DEVICE=BYTES` using `cpu`, `wgpu`, `metal` or a CUDA ordinal such as `cuda:0`. Only configured devices are available. An unavailable backend fails rather than switching to CPU.

Only give trusted clients access to the `0600` socket: they can supply paths readable by the server and manage the shared registry. The server doesn't authorize application users.

By default, independent sessions don't reuse one another's prompts. Add `--prefix-sharing resident` only if all clients may learn about matching prompts through timing or memory usage. This lets sessions on the same loaded model reuse matching token prefills without sharing mutable state or snapshot IDs. Use `--prefix-sharing isolated` to select the default explicitly.

Use the [socket protocol](docs/serve-protocol.md) to `Load` a server-local bundle directory or GGUF file under a client-chosen ID. Keep one protocol version per connection. Model options belong in the framed request, not on the server command line. For example, the version 1 `Load` payload for a split bundle with INT8 repacking is:

```json
{"model_id":"pair","device":"cpu","path":"/data/sequence.gguf","companion":"/data/media.gguf","companion_config":"/data/media.json","repack_int8":true}
```

For a single GGUF omit both companion fields. The optional `companion_config` requires `companion`. The same 1 MiB supplement limit applies, but the server limits the combined input to twice the device budget plus 16 MiB. `repack_int8` defaults to `false` and applies to both files in a pair. For a directory omit all three GGUF options, even an explicit `false`.

For any source, `Load` defaults to `"kv_precision":"f32"`. On one device, set `"kv_precision":"int8_g64"` to use a smaller, lossy causal attention cache on CPU, native Metal or CUDA. This doesn't change the weights. Each causal head width must be a multiple of 64. On CUDA only, packed cache growth leaves 384 MiB free by default; set `free_vram_reserve_bytes` in the same request to change that floor. This doesn't increase the server's device budget.

Wait for `Load` success before relying on `Inspect`: it lists published models and capabilities with the last reported device counters, without waiting for ongoing loads or execution. `Open` creates independent state over shared weights. Send numeric inputs with `Prefill` and grant one credit per output chunk from `Generate`. Use nonzero request IDs unique among outstanding requests on the connection. Reuse an ID only after its final success or error, not after a chunk. `Close` or disconnect releases the session and its snapshots. Models remain shared across connections until `Unload` while idle or server exit.

To try another continuation without replaying input, send `Fork` (op 12) on the idle parent session with `{}` for its current state or `{"snapshot_id":7}` for a snapshot it owns. Use the new session ID in the success header on the same connection. The child inherits the parent's context limit and committed input, not its snapshot IDs. Each branch counts toward both session caps and can continue after the other closes. Fork works with either prefix-sharing policy.

The server can advance two to four ready sessions on the same resident model together. It never waits for a partner. Priority selects the first stream, so a compatible lower-priority stream can also publish in that turn. Track replies by request ID. Each stream still needs its own credit and can pause, finish or be cancelled independently.

With `int8_g64`, diverging full-attention branches share complete 64-token pages. Budget for private tails, sliding windows and [device allocation granularity](docs/architecture.md#execution-policy-and-limits). A successful fork doesn't reserve memory for future appends.

To stop, press Ctrl-C (`SIGINT`) or send `SIGTERM` and wait for exit. The server closes connections and removes its own socket, not a replacement entry. Startup never replaces an existing path. After a crash or `SIGKILL`, confirm the server has stopped and the entry is its stale socket before removing it. Remove the empty private directory with `rmdir "$dir"`.

### Two CUDA devices and current scores

On Linux with CUDA, reserve one ordered pair at startup. Supply positive byte limits for both devices. Other configured devices remain independent. Without `--cuda-pair`, two limits still enable two independent workers.

```sh
dir=$(mktemp -d /tmp/mfrt.XXXXXXXX) || exit 1
minifield-serve --socket "$dir/s" --memory-limit "cuda:0=$FIRST" \
  --memory-limit "cuda:1=$SECOND" --cuda-pair cuda:0,cuda:1 \
  --max-sessions 2 --max-sessions-per-model 2
```

Neither member accepts a single-device `Load`. For client-selected placement, use version 2, name the devices in startup order and bound the context at load time:

```json
{"model_id":"split","device":"cuda:0","continuation_device":"cuda:1","path":"/data/bundle","max_tokens":4096}
```

Use a SafeTensors directory, F32 KV and a tied or independent vocabulary head. Admission checks each device separately, with a default free-memory floor of 384 MiB on each (`free_vram_reserve_bytes`). Paired sessions don't reuse other sessions' prefills or share decode turns. After successful `Load`, check both stage ranges, device counters and file hashes in version 2 `Inspect`.

For a long prefill, the first device can start the next chunk while the second finishes the previous one. The client still sends one request and receives one completion. Generation waits for the complete prefix.

For an isolated comparison with an unchanged v1 client, the operator can instead opt into [private endpoint replay](docs/serve-protocol.md#private-endpoint-replay). This requires a separate test server, explicit limits and both devices. It never falls back to one device. Leave it off for ordinary service.

On a version 2 connection, after `Open` and `Prefill`, send `{"output":"logits","priority":"Live","credits":1}` to `Generate` for one current score vector without appending a token. Omit both `max_steps` and `sampling`. This works on one device too. Wait for the terminal before sending a selected token with `Prefill`. Supplying `max_steps` still advances the session, as in version 1.

For a streamed encoder or conditioned synthesis graph, use version 2 even on one device. Check the advertised inputs and outputs before use. `mel_block` continues or resets the encoder. `conditioned_tokens` retains selected hidden rows on the model's device. `conditioned_pcm` consumes those rows without advancing the root or replacing its scores. See [the wire contract](docs/serve-protocol.md) for credits and [turn boundaries](docs/architecture.md#generating-from-selected-token-rows) for seed and drain rules.

## Native kernel disk cache

Caching compiled CUDA PTX is off by default. Add `--kernel-cache DIR` to a CUDA prediction, evaluation or server command. The server opens the cache only when a CUDA worker starts. Clients can't choose the directory. This is separate from session state, cached prefixes and device memory budgets.

Metal, CPU and WGPU accept valid cache options but never access the cache directory. Native Metal loads an embedded `metallib` when available and falls back to compiling MSL, independently of these flags.

Use a dedicated local directory you trust: compiled code isn't authenticated. Use a physical path without symlinks or `..` (on macOS, `/private/tmp` rather than `/tmp`). A new directory is private; an existing one must belong to the current user with mode `0700`. Single-device opens purge incompatible entries, so use a separate directory for each target or build. Entries unused for more than seven days expire. Cache errors or rejected entries fall back to live compilation on the requested device.

The default cap is 64 MiB. With `--kernel-cache DIR`, add `--kernel-cache-max-mb N` for a positive whole number of MiB. A file can use the full cap. Only under pressure does eviction remove least recently used entries toward half the cap. A write that can't fit is skipped.

A CUDA pair shares one directory and one cap. Paired opens retain entries for other targets until expiration or eviction. Both devices can reuse the same PTX only when architecture, driver, ABI, source and compiler flags match. Use `--clear-kernel-cache DIR` once for the pair.

The cache reserves `<key>.tmp.<pid>` for pending writes, where `key` is a 64-character lowercase hexadecimal SHA-256 digest and `pid` is a positive decimal process ID without leading zeros. Maintenance removes pending files older than 60 seconds. Explicit clear removes them regardless of age.

To remove only runtime cache entries and pending files, run any one of these standalone commands. No model, request, socket or GPU is required. Missing directories are left absent; unsafe paths or cleanup errors fail the command.

```sh
minifield-infer --clear-kernel-cache "$CACHE"
minifield-eval --clear-kernel-cache "$CACHE"
minifield-serve --clear-kernel-cache "$CACHE"
```

## Supported execution

[Architecture and bundle schema](docs/architecture.md) describes validated layer geometry, tied and independent heads, optional media components and bounded cooperative sessions. SafeTensors and GGUF v3 accept finite F32, BF16 and F16 dense weights. Single-device CUDA keeps eligible BF16 and F16 projection and embedding matrices at two bytes per element and widens them inside F32 operations. Paired placement and other backends promote them at load. Norms, biases, convolution parameters and packed scales stay F32. Ternary, NF4 and signed INT8 matrices use group-128 scales, including mixed per-role formats. GGUF v3 also supports Q8_0, with an optional in-memory INT8 repack for eligible matrices. Neither container implies support for arbitrary operations or layouts.

Rust callers can place a GGUF file or a primary and companion together with `PlacedLoadTask::new_gguf`. The loader keeps the original files in host memory and uploads [bounded windows](docs/architecture.md#paired-causal-execution) to the devices that need each tensor.

For [composed causal blocks](docs/architecture.md#composed-causal-blocks), use JSON and SafeTensors. A sequence can interleave gated delta updates with attention and combine selected experts with a shared feed-forward branch. These blocks use eager execution, not grouped decode or graph replay.

Hosts expose different parts of the engine. The [evaluation host](crates/evaluation-host/README.md) measures frozen classifier and pointer requests. The [browser harness](web/README.md) uses WebGPU for generation, constrained decoding, choice scoring, classification and pointer prediction. [Offline conversion](tools/converters/README.md) supports a narrower set of inputs than the loader. Rust inference doesn't invoke Python.

## Build and qualify

The repository pins Rust 1.89.0 with rustfmt, Clippy and the WASM target. Portable checks also need Python 3.11+, uv and Node.js 22+.

```sh
npm ci
scripts/check.sh quick
scripts/check.sh ci
scripts/check.sh wasm
```

Tests use compact synthetic data. Run `scripts/check.sh gpu` on a real WGPU adapter, `scripts/check.sh gpu-metal` on macOS and `scripts/check.sh gpu-cuda` on Linux. Native WGPU through Metal, independent native Metal and browser WebGPU require separate evidence. Compilation and skipped tests don't establish hardware support. See the [development procedure](docs/procedure.md) for the Chrome/WebGPU gate, CUDA CLI comparison and release checks.

Releases include six native CPU CLI archives, two Linux CUDA archives with `minifield-infer` and `minifield-eval`, and one browser package with paired JavaScript and WASM. All six Linux and macOS archives also include `minifield-serve`; Windows and browser packages don't. No trained weights are included.

## Repository map

| Path | Responsibility |
| --- | --- |
| `crates/engine-api` | Operations, tensors, ownership, completions and resource contracts |
| `crates/backend-cpu`, `crates/kernels-simd` | CPU reference, packed arithmetic and isolated SIMD kernels |
| `crates/backend-wgpu` | WebGPU storage, WGSL dispatch, completion and diagnostics |
| `crates/backend-metal` | Independent native Metal storage, MSL dispatch and completion |
| `crates/backend-cuda` | Native CUDA storage, NVRTC, cuBLAS/MMA dispatch and completion |
| `crates/kernel-cache` | Opt-in storage, eviction and clearing of CUDA PTX |
| `crates/executor-core` | Checked loaders, sequence execution, media components, resident models, sessions and snapshots |
| `crates/text-tokenizer`, `crates/text-generation` | Bounded BPE, incremental decoding, generation and choice scoring |
| `crates/json-grammar`, `crates/decoding-protocol` | Token constraints, schema validation, framing and teacher traces |
| `crates/infer-cli`, `crates/evaluation-host` | One-off native prediction and repeatable native evaluation |
| `crates/native-bundle` | Checked file reads and paired CUDA setup for native hosts |
| `crates/serve` | Unix socket host for resident models, independent sessions and credit-controlled streams |
| `crates/runtime-telemetry` | Content-free records and work measurement |
| `web` | WASM bindings and browser development harness |
| `tools/converters` | Offline packaging, preparation and explicit quantization |
| `tools/qualification` | [Native correctness and matched timing reports](tools/qualification/README.md) |
| `tools/quant-reference` | Independent MFQ8/Q4 compatibility reference |
| `contracts`, `examples` | Pinned contracts and compact synthetic fixtures |
| `docs/research` | Historical plans and research proposals |

## Boundaries

Applications own templates, authorization, tool execution, UI and product policy. Training owns optimization, evaluation datasets and model quality. Qualify the actual bundle and device before making deployment or performance claims.

This is a standalone repository with no sibling source imports. Keep weights, customer data, generated reports and logs outside Git. See [adding new model support](ADDING_MODELS.md), [performance hill-climbing](HILL_CLIMB.md), [kernel optimization principles](OPTIMIZE.md), [contributing](CONTRIBUTING.md), [security reporting](SECURITY.md) and [third-party notices](THIRD_PARTY.md).
