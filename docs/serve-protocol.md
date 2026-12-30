# MFRT v1: local inference over a Unix socket

`minifield-serve` keeps named model graphs resident. Clients send numeric inputs and request explicit outputs. There is no tokenizer, automatic BOS, text template, model discovery, or inference fallback in this protocol. See [bundle geometry and sessions](architecture.md) for the operations a bundle can expose.

The [v1 schema](serve-v1.schema.json) pins decoded messages and the binary layout in `x-framing`. Its exact UTF-8 bytes are pinned by SHA-256 in [the protocol test](../crates/serve/tests/protocol.rs). Fork is an additive v1 extension: existing messages and framing are unchanged. Older servers may return `unsupported` for Fork. An incompatible protocol needs another version, schema and reviewed pin, not a change to v1.

## Trust and lifetime

Run the service in the foreground with an existing private socket directory and explicit device and session budgets. For example, after creating a mode-0700 directory `/tmp/mfrt-private` owned by the serving user:

```sh
minifield-serve --socket /tmp/mfrt-private/serve.sock --memory-limit cpu=268435456 \
  --max-sessions 16 --max-sessions-per-model 8
```

Wait for the `ready` line on stdout before connecting. The socket has mode 0600. The server refuses to replace an existing directory entry. Keep the complete path short enough for the local Unix socket implementation.

Send `SIGINT` or `SIGTERM` for orderly shutdown. The server disconnects clients, removes its socket if the path still names the original socket, and exits with status zero. Wait for exit before restarting. After a crash or `SIGKILL`, make sure no server is listening and check ownership before removing a stale socket.

This is a **trusted local interface**, not an authorization boundary. Any client that can connect can name server-readable bundle paths, list loaded models and unload idle models. Don't expose the socket to untrusted users or forward it over a network. No application identity or authentication is carried in a frame. Paths are resolved by the server, not transferred by the client. Device names are `cpu`, `metal`, `wgpu`, or `cuda:N` for an unsigned decimal 32-bit ordinal. Leading zeroes on ordinals are normalized. Repeat `--memory-limit DEVICE=BYTES` once per device; the binary must support each device.

Each device budget is a positive decimal byte count. The server rejects a budget before binding if `3 × BYTES + 16 MiB` would exceed the maximum u64, since the loader must represent its source and retained-data limits.

Model IDs are nonempty opaque strings, unique in the server registry. A loaded model survives client disconnects until unloaded or the process stops. Each Open or Fork shares the model's weights but gets private mutable state owned by that connection. Closing or losing the connection invalidates all of its sessions and snapshots, not other clients' handles. IDs from another connection do not confer access.

The operator can set `--prefix-sharing isolated|resident` once at startup. The default, `isolated`, keeps independent opens from reusing one another's prefills. With `resident`, sessions on the same loaded model with equal limits can reuse a committed token prefill from a matching starting state, including across connections. Send identical token IDs with matching prefill boundaries. Reuse is optional, not a latency guarantee. Enable it only when all clients trust each other: timing and device byte counts can reveal matching prompts. Clients can't select the policy in a frame.

The operator can separately enable the [CUDA kernel disk cache](../README.md#native-kernel-disk-cache) with `--kernel-cache DIR` and an optional `--kernel-cache-max-mb N`. Only a CUDA worker accesses this directory, on first use. It stores compiled code, not weights, prompts or session state. Cache options aren't accepted in `Load` or any other frame.

## Frames

Use a Unix stream. Read a fixed **28-byte** header and then exactly `payload_len` bytes. Both reads and writes may be short. All integers are unsigned little-endian, with no ABI padding (`<4sBBHQQI`).

| Offset | Bytes | Field | Value |
| ---: | ---: | --- | --- |
| 0 | 4 | magic | ASCII `MFRT` |
| 4 | 1 | version | `1` |
| 5 | 1 | op | Opcode below |
| 6 | 2 | flags | `0` request, `1` final success, `2` output chunk, `5` final error |
| 8 | 8 | request_id | Nonzero u64, unique among requests in flight on this connection |
| 16 | 8 | session_id | Zero or an allocated u64 as specified below |
| 24 | 4 | payload_len | Number of following bytes, **not** including the header |

The body is one UTF-8 JSON object, `{}` even for empty requests and replies. No delimiter follows it. The maximum is **16,777,216 bytes (16 MiB)** per payload in either direction, including whitespace and escaping. Use the exact flag values, not arbitrary bit combinations. Use integer JSON literals for IDs, counts and indices, with a decoder capable of preserving full u64 precision. Unsigned IDs and counters do not wrap. Floats must be finite at the indicated precision. Unknown or duplicate fields, positional arrays in place of objects, and explicit null for omitted request fields are invalid.

Example Inspect request, ID 7, followed by its two-byte body:

```text
4d 46 52 54  01 03 00 00  07 00 00 00 00 00 00 00
00 00 00 00 00 00 00 00  02 00 00 00  7b 7d
```

The schema represents this as `{"version":1,"op":3,"flags":0,"request_id":7,"session_id":0,"payload":{}}`. Magic and byte length are framing checks, not JSON envelope fields. **Only the payload object goes on the wire after the header.** The schema describes shapes; the receiver also checks byte counts, numeric representation, matrix geometry, references, state transitions and budgets.

Request IDs need not be monotonic. You may reuse an ID immediately after reading its complete terminal reply (1 or 5), including after cancellation or a recoverable error. A chunk or a reply to a separate Cancel request doesn't release the target ID. Reusing an in-flight ID is fatal. Reusing a request ID doesn't affect sessions.

Replies echo op, request ID and session ID, except that successful Open and Fork replies supply a new nonzero session ID in the header. While connected, each accepted request receives exactly one terminal. Generate may first emit zero or more chunks (2); there is no stream-start ACK. Different IDs can interleave, so demultiplex by request ID and preserve order within each stream. A successful Generate terminal is always `{}`, including after the last PCM samples.

## Requests and successful replies

Each row gives an example body. `S` means the session ID from a previous successful Open or Fork. The examples are independent; some need different model capabilities.

| Op | Name | Session | Request | Final success |
| ---: | --- | --- | --- | --- |
| 1 | Load | 0 | `{"model_id":"a","path":"./bundle","device":"cpu"}` | `{}` |
| 2 | Unload | 0 | `{"model_id":"a"}` | `{}` |
| 3 | Inspect | 0 | `{}` | Registry and device report below |
| 4 | Open | 0 | `{"model_id":"a","limits":{"max_tokens":64}}` | `{}` with new `S` |
| 5 | Prefill | S | `{"tokens":[1,3,4]}` | `{}` |
| 6 | Generate | S | `{"output":"tokens","priority":"Live","credits":2,"max_steps":2}` | `{}` after chunks |
| 7 | Snapshot | S | `{}` | `{"snapshot_id":12}` |
| 8 | Restore | S | `{"snapshot_id":12}` | `{}` |
| 9 | Cancel | 0 | `{"request_id":27}` | `{}`; separate terminal on 27 |
| 10 | Close | S | `{}` | `{}` |
| 11 | Credit | 0 | `{"grants":[{"request_id":27,"credits":3},{"request_id":29,"credits":1}]}` | `{}` |
| 12 | Fork | S | `{}` or `{"snapshot_id":12}` | `{}` with new `S` |

### Admission and Inspect

Load requires `model_id`, `device` and `path`. Use a directory containing `config.json` and `model.safetensors`, or a GGUF v3 file. All paths are nonempty server-local strings without NUL. For example, to load a split bundle with missing media settings:

```json
{"model_id":"a","device":"cpu","path":"./primary.gguf","companion":"./media.gguf","companion_config":"./extra.json","repack_int8":true}
```

Only a GGUF file accepts these options. Supplying any of them for a directory, even `"repack_int8":false`, returns `invalid_request`.

- `companion` names a second GGUF file. Both files form one model on the requested device. No companion is discovered automatically.
- `companion_config` requires `companion`. It names a JSON file of at most **1 MiB** supplying only [missing media settings](architecture.md#split-media-metadata), not overrides. Omit it if the pair is complete.
- `repack_int8` is a boolean, default `false`. By default Q8_0 weights decode to F32. Set it to `true` for lossy in-memory INT8 repacking of eligible matrices in a single GGUF or both files in a pair. Other weights stay dense. Source files don't change.

For a directory, single GGUF or pair, select causal KV storage separately from weight repacking. For example:

```json
{"model_id":"b","device":"cuda:0","path":"./bundle","kv_precision":"int8_g64","free_vram_reserve_bytes":402653184}
```

- `kv_precision` defaults to `"f32"`. `"int8_g64"` stores 64-token pages with signed bytes and a half-precision scale per 64 values. It's lossy and can change scores and generated tokens. It applies to all sessions opened on this model. Causal attention requires CPU, native Metal or CUDA and a head dimension divisible by 64 in this mode. Unsupported configurations fail Load rather than switching precision or device. Complete encoders and convolution don't use this cache.
- `free_vram_reserve_bytes` is an unsigned 64-bit integer, allowed only for `"int8_g64"` on `cuda:N`. Omission leaves a 384 MiB floor (402653184 bytes); zero disables that floor. The server checks available device memory before committing packed KV storage. The configured device budget still applies. A successful Load or Open doesn't guarantee room for later growth. If growth returns `resource_limit`, release unneeded sessions or reduce the request before retrying.

On compatible CUDA drivers, idle slots reserve only virtual addresses for KV. Active slots map 2 MiB chunks. Without compatible virtual memory support, CUDA allocates a static paged pool on first use. Inspect counts physical storage against the device, not the reserved address range. Page rounding, retained snapshots and outstanding work can keep usage above the size of the visible tokens.

The asset ceiling is twice the device budget plus 16 MiB. It applies to the SafeTensors weights file or to the **combined** GGUF files and any supplemental JSON. GGUF headers count against this asset bound. Directory `config.json` and the SafeTensors header are each bounded by 16 MiB. Each source tensor is limited by the device budget. The loader also bounds retained source and staging together to the asset ceiling plus one device budget.

A graph is published only after full validation, upload and admission. A failed load doesn't evict a resident model. Only idle models may be unloaded.

Inspect returns a snapshot of the published registry without waiting for earlier requests or polling devices. A pending Load is absent. `active_sessions` counts successful Opens and Forks until close completes, not pending reservations. Each device reports its latest counters received by the server, including from unfinished or failed work. They can lag in-flight work. To observe a mutation, wait for its successful terminal before sending Inspect. Example:

```json
{
  "models": [
    {"model_id":"a","device":"cpu","inputs":["tokens","embeddings"],"outputs":["tokens","logits"],"resident_bytes":8192,"active_sessions":1,"max_tokens":512},
    {"model_id":"b","device":"cpu","inputs":["embeddings","codes"],"outputs":["pcm"],"resident_bytes":4096,"active_sessions":0,"max_tokens":256,"sample_rate":8000}
  ],
  "devices": [
    {"device":"cpu","resident_bytes":16384,"peak_bytes":20480},
    {"device":"cuda:0","resident_bytes":0,"peak_bytes":0}
  ]
}
```

Lists are deterministic and contain no paths. Every configured device has one entry, with zero counters before initialization. Model bytes count distinct uploaded weights and repacks, not source files or copies per session. Device counters report accounted allocations, including live state, scratch, retained work and pools; they are not process RSS or a sum to add to model bytes. Peak usage can survive Unload or a rejected load. `sample_rate` is omitted if unavailable.

Shared KV pages count once, even when retained by several cursors or snapshots. Diverging cursors allocate private pages as needed. Closing a session need not reduce device bytes if another owner still uses those pages or the backend retains a pool.

An initialized `wgpu` device also reports the adapter selected by the backend serving that device. For example:

```json
{"device":"wgpu","resident_bytes":16384,"peak_bytes":20480,"adapter":{"device_type":"integrated_gpu","vendor":4660,"device":42}}
```

`device_type` is `integrated_gpu` or `discrete_gpu`. The server rejects software, virtual and unclassified adapters rather than substituting them for GPU hardware. `vendor` and `device` are the adapter's backend-reported u32 IDs, not ordinals. Other devices and uninitialized `wgpu` entries omit `adapter`. For hardware qualification, check the model's device and record its matching adapter from Inspect after Load. The `wgpu` label alone or a separate adapter probe does not establish which hardware served the model.

The **entire** report must always fit one payload. Admission reserves compact JSON bytes for every configured device, including the largest possible adapter report for `wgpu` even before initialization, worst-case decimal widths of growing counters, escaped model IDs, capability metadata and array separators. Concurrent completions are admitted against the same aggregate charge. If a candidate would exceed 16 MiB, the server releases the candidate and returns `resource_limit` without publishing it. Unload reclaims its charge. Reports are never paginated or truncated.

### Sessions and prefill

Open requires `limits`; use `"limits":{}` for the admitted model cap. A supplied `max_tokens` is positive and cannot exceed that cap. The host ceiling is 131,072 logical tokens, further limited by the model. Context includes prior inputs and advancing generation. Both global and per-model session limits include pending Open and Fork reservations. Either limit can cause `resource_limit`. Unload stays `busy` while any session is reserved or open. Don't overlap mutations on a session. Prefill commits its whole input on success; no partial append is visible after a rejected request. Consecutive prefills can extend context.

Send exactly one of these fields. Arrays and rows are nonempty; matrices are rectangular, time-major, and must match the model width. No special IDs are inserted. The request limit is 131,072 tokens, embedding rows or code rows, or 1,048,576 mel frames. The byte cap and model or remaining context can be tighter. Excess is rejected, not clipped.

| Input | Example | Elements |
| --- | --- | --- |
| Tokens | `{"tokens":[1,4]}` | Vocabulary IDs, u32 |
| Embeddings | `{"embeddings":[[0.2,-0.1],[0.0,0.1]]}` | f32 rows |
| Mel | `{"mel":[[0.2,0.3]]}` | f32 features, not recorded samples |
| Codes | `{"codes":[[0,1],[2,3]]}` | u32 codebook IDs per frame |
| Pointers | Example below | One complete segmented input |

For [conditioned generation](architecture.md#conditioned-generation), send one or more
`mel` prefills followed by a `tokens` prefill on the same session. Wait for each terminal.
Tokens require a source, and generation requires the decoder prompt. Further mel is
rejected once the prompt commits. The context limit counts both encoded frames and
decoder tokens. A snapshot from before the prompt can be reused with a new prompt.

```json
{"pointers":{
  "token_ids":[4,7,3,2,5,0],
  "segments":[1,1,1,2,2,0],
  "questions":[
    {"query_index":0,"option_indices":[1,2],"kind":{"type":"choice"}},
    {"query_index":0,"option_indices":[1,2],"kind":{"type":"ordinal"}},
    {"query_index":0,"option_indices":[1,2],"kind":{"type":"binary","positive_option":1}},
    {"query_index":3,"option_indices":[],"kind":{"type":"extract","absent_index":3,"source_start":4,"selectable":[true],"presence_threshold":0.5}}
  ]
}}
```

Omit `segments` to use a single active segment. Otherwise supply one u32 per token; zero is padding and every active label occupies one contiguous run. Token indices are zero-based. Each query, its distinct options, absence marker and selectable positions must be active and in the same segment. Choice and ordinal require options. Binary requires exactly two; `positive_option` is the position in that list. The extract mask begins at `source_start`, fits within the input and cannot select the absence marker. Its threshold is in [0,1]. Each of `token_ids`, `segments` and `questions` is bounded to 131,072 entries at the wire, with tighter pointer engine limits of 8,192 tokens and 4,096 questions. The projected response also has to fit.

Snapshot and Restore operate on an idle session. A snapshot is reusable only on its originating session; up to 64 are retained per session. Restore replaces the full cursor, including rolling state, last scores, sampler history and RNG, pending input and waveform overlap. Close cancels outstanding work at a safe yield and releases the session and its snapshots. Closed handles are never reusable.

### Forking a session

Send `(op, flags, request_id, session_id) = (12, 0, request, parent)` with `{}` for the current committed state or `{"snapshot_id":N}` for a saved state. `N` must be a nonzero u64 owned by the parent. Omit the field rather than sending `null`. Success returns `(12, 1, request, child)` with `{}`. An error returns `(12, 5, request, parent)` with the usual `{"code":"..."}` body and publishes no child.

Fork requires an idle parent on the same connection. Unknown, foreign, unopened or closed sessions and missing or foreign snapshots return `not_found`. A closing parent or one with running or queued work returns `busy`, even for a saved state. This includes a generation parked without credit or still cancelling. Fork doesn't wait for that work. Once accepted, it holds the parent busy until completion; later mutations, including Close, wait behind it.

The child inherits the model, device, context limit and full selected cursor without replay, including committed inputs, sampler state and decoder state. It inherits no snapshot IDs, running requests or credits. Fork leaves the parent and its saved states unchanged. Either session can advance, take snapshots, fork again or close independently.

Fork works under both `isolated` and `resident` without matching prompts. Branches and snapshots can share immutable backing, but a snapshot ID is only valid for Restore or Fork on its originating session. Snapshots aren't serialized and don't survive shutdown.

### Generate and chunks

Every Generate requires `output`, `priority` and `credits` (u32, zero allowed). Where shown, `max_steps` is a positive u64. The listed objects are **chunk bodies**, not terminals.

| Output | `max_steps` | Example chunk | Effect |
| --- | --- | --- | --- |
| `tokens` | Required | `{"token":5}` | Select and append one token per step, including the last |
| `logits` | Required | `{"logits":[0.25,-0.5,0.75]}` | Raw pre-append scores; also append the selected token |
| `classes` | Omit | `{"classes":[-0.25,0.75]}` | One nonadvancing result of raw scores |
| `pointers` | Omit | See below | One nonadvancing result |
| `codes` | Required | `{"codes":[0,3]}` | One predicted row; advance feedback |
| `pcm` | Omit for submitted codes; required for prediction | `{"pcm":[-2,0,4],"sample_rate":8000}` | Drain queued rows or advance predicted frames, returning mono signed i16 samples |

For advancing requests only, optional `sampling` fields override greedy defaults. For example:

```json
{"output":"logits","priority":"Speculative","credits":0,"max_steps":5,"sampling":{"temperature":0.6,"top_k":8,"rep_penalty":1.1,"rep_window":4,"seed":19}}
```

`temperature` is nonnegative f32, zero for greedy. `top_k` is a nonnegative host-size integer, zero for all candidates, at most vocabulary size. `rep_penalty` is positive f32 (default 1); `rep_window` is nonnegative, defaults to zero and cannot exceed session context. Omitting the u64 seed continues the session RNG. Sampling can affect the selected token but does not transform returned logits. A stop condition can end generation before `max_steps`.

Only PCM accepts `finish`. It defaults to **false**. `{"output":"pcm","priority":"Live","credits":16}` drains queued code frames and retains overlap for later input. The Generate terminal ends this request, not the decoder stream. You can snapshot the overlap, prefill more code rows and continue. Predictive PCM takes `max_steps`; queued codes must be drained first.

To end synthesis, send `{"output":"pcm","priority":"Live","credits":16,"finish":true}` with the last queued rows or after draining them. This emits the trimmed tail exactly once in chunks, never in the terminal. Predictor EOS also finishes synthesis. Finish pending PCM before switching to predicted codes. A finalized decoder cannot continue without restoring an earlier snapshot.

For example, a single binary question over two tokens could return:

```json
{"pointers":{"start":[0.0,0.0],"end":[0.0,0.0],"answers":[{"type":"binary","probability":0.5,"probabilities":[0.5,0.5]}]}}
```

`start` and `end` are flat row-major f32 score planes `[questions,tokens]`. The answer per question is one of:

- `{"type":"choice","index":1,"probabilities":[0.25,0.75]}`: zero-based option index.
- `{"type":"ordinal","value":0.75,"probabilities":[0.25,0.75]}`: unrounded ordinal value.
- `{"type":"binary","probability":0.75,"probabilities":[0.25,0.75]}`: positive-option probability.
- `{"type":"extract","span":[0,2],"presence":0.9}`: half-open source-relative token span, or `"span":null` for absence.

Answer values and probabilities are f64. Before inference, the server conservatively bounds score projections and pointer replies using both score planes, typed answer overhead and option counts. A projection that cannot be guaranteed to fit returns `resource_limit`. Serialization also checks actual size and rejects nonfinite output rather than substituting JSON null.

## Flow control, ordering and cancellation

A request with zero credits is registered but parked. One permit and a free writer slot are reserved before starting or polling generation. Unfinished work retains its reservation. Each published chunk consumes one permit; control replies, errors and terminals consume none. The last available credit can therefore deliver both a final chunk and the separate terminal. A generation that ends without a chunk returns its unused reservation. Credit requires a nonempty list of distinct active generation requests on the same connection. Increments are positive u32 and totals must fit u32, including reserved permits. Validation and application are all-or-none across devices, before any newly eligible stream is dispatched.

At a device yield, priority selects the **primary** stream: ready `Live` outranks `Speculative`, which outranks `Warmup`. Within a tier, rotate individual streams across the entire device after each publication, not clients or models. If two streams use one model and one uses another, each gets one turn in a continuously ready three-stream round.

When the primary is ready for a causal append, up to three other ready sessions on that same resident model can share the step, even across connections or priority tiers. A `Speculative` stream can therefore publish alongside `Live` without preempting it. The server doesn't wait for partners. Each participant needs its own credit and writer space. This works with either prefix-sharing policy and doesn't require a common prompt or a Fork.

Advancing tokens and logits can share an append with predicted codes after prediction, or with predictive PCM after prediction and waveform decoding. Only the feedback append is shared, not prediction, waveform decoding or prefill. A stream can continue alone on the next step. One stream reaching EOS, losing credit or being cancelled doesn't stop its peers. Replies, request IDs and Inspect counters are unchanged.

An unfinished step stays immediately eligible in its current position on CPU or when the backend has no pending operations. A higher-priority ready stream can still preempt it at the yield. With outstanding device work, a timed retry lets ready peers and lower tiers run while the step waits. In both cases the unfinished step keeps its credit and writer reservation and can be cancelled. Zero-credit streams and blocked writers don't prevent unrelated ready work or control processing.

Cancel names the generation's request ID, not a session. A parked stream can be cancelled. No further work is scheduled after the cancellation cut. If a poll is already in flight, a committed chunk wins and is queued before cancellation; an unfinished step is discarded after safe retirement. Only published steps remain committed. The target receives `{"code":"cancelled"}` and Cancel gets its own `{}`; don't depend on their relative order. If natural completion won, Cancel returns `not_found` and the target has no second terminal. Wait for cancellation cleanup before reusing the session.

## Bounds and recovery

The host accepts up to 64 simultaneous connections; excess connections are closed. Each connection permits 256 active requests. At 255 active requests, only Credit, Cancel or Close may use the last slot; other requests return `resource_limit`. This lets clients resume or cancel parked streams without disconnecting. There's no lifetime quota on request IDs.

The host bounds queued events to 64 and each client's writer to 16 frames, reserving four for controls and terminals. Keep reading replies even while sending requests. Data production pauses under backpressure. Exhausting control space or stalling a socket write beyond its 30-second timeout can disconnect that client.

A final error is an object such as `{"code":"invalid_request"}`. It never contains a path, request body or backend diagnostic.

| Code | Meaning |
| --- | --- |
| `unsupported_version` | Unsupported header version; a v1 error precedes disconnect |
| `invalid_request` | Bad header role, flags, JSON, field, shape, combination or asset, including nonfinite model weights |
| `resource_limit` | Frame, projection, registry, device, context or host budget exceeded |
| `not_found` | Missing model, file, session, snapshot or active target, including foreign or expired handles |
| `already_exists` | Conflicting model ID |
| `busy` | Conflicting active work or a non-idle model |
| `unsupported` | Unknown opcode or unsupported operation/device |
| `cancelled` | Target generation was cancelled |
| `backend_failure` | Device or execution failure |

A bad magic, unsupported version, zero payload length, payload over 16 MiB, duplicate in-flight request ID or irrecoverable framing failure is fatal. With a usable header the server sends a correlated error when possible, then closes. It need not read an advertised body for a fatal header. EOF between frames is clean; a partial header or body is a transport failure.

An invalid bounded body, unknown op, bad flags, zero request ID, wrong session role or ordinary operation error rejects only that request after consuming the bounded body. Continue at the next header with any available nonzero ID. If a committed step can no longer be delivered because encoding or transport failed, the connection is torn down and its sessions released; clients cannot reuse an invisibly advanced session.
