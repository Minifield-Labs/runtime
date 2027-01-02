# Runtime architecture

A model is a validated configuration plus a physical tensor inventory. One sequence engine records the operations for token and continuous inputs, causal and complete sequences, and the sequence components of audio pipelines. The names of models, producers and products never select equations, defaults or kernels.

## Dependency direction

```text
native hosts / browser bindings / qualification
     |             generation + tokenizer + grammar
     |                         |
     +----- resident model + session -----+
                |                        |
       checked loaders          sequence / audio / codec
                |                        |
                +------ engine-api ------+
                     /    |    |    \
                   CPU   WGPU Metal CUDA

offline converters -> versioned files -> loaders
```

Hosts choose a backend, bound reads, supply bytes and settings, tokenize when needed and schedule polls. `minifield-executor-core` doesn't open files, read environment variables or select a concrete backend. `SequenceExecutor` records against `InferenceOps`; `EncoderOps` adds complete, segmented execution. `SequenceClassifier` and `SequencePointerEncoder` adapt the same backbone. `decoding-protocol` is a separate schema and framing component. Applications own templates, policy, authorization and tool execution.

## Bundle admission

`BundleLoadTask` accepts `config.json` plus `model.safetensors`, one little-endian GGUF v3 container, or a primary GGUF and an explicit media companion (`BundleSource::GgufPair`). Both loaders produce `SequenceModelConfig` and checked role bindings. They bound metadata, offsets, extents, staging and uploads, check shapes rather than element counts alone, and reject missing, duplicate, unexpected or ambiguous roles. Each physical weight is consumed once, including declared ties and slices. Hashes bind the exact input bytes. No graph is published before its uploads and final fence complete.

Identity is optional and opaque. JSON checks `architecture`, then `model_type`, then `architectures[0]` for a string. GGUF uses `general.architecture` or a scoped `model_type`. None is a required prefix or an admission test. Different labels can change hashes, not numerical behavior. [Telemetry](runtime-telemetry.md) separately filters labels for safe reporting.

### JSON sequence geometry

`parse_sequence_config` accepts an object. Here's an attention-only example, deliberately without a model name or convolution width:

```json
{
  "hidden_size": 12,
  "intermediate_size": 24,
  "block_auto_adjust_ff_dim": false,
  "num_hidden_layers": 1,
  "layer_types": ["full_attention"],
  "num_attention_heads": 2,
  "num_key_value_heads": 1,
  "head_dim": 4,
  "rope_theta": 10000,
  "norm_eps": 0.00001,
  "tie_word_embeddings": true,
  "vocab_size": 32,
  "max_position_embeddings": 64,
  "dtype": "float32"
}
```

- `hidden_size` is residual width `H`. The number of ordered `layer_types` must equal `num_hidden_layers`. Each entry is `conv` or `short_conv`, `full_attention`, `sliding_attention` or `gated_delta`. Only short convolution needs `conv_width` or `conv_L_cache`; only sliding attention needs a positive `sliding_window`. Short convolution is bias-free. A sequence without attention doesn't require attention or rotary geometry.
- Each block has a SwiGLU FFN. Its width `F` is `intermediate_size` unless `block_auto_adjust_ff_dim` is true. Then truncate `2 * intermediate_size / 3`, multiply by `block_ffn_dim_multiplier`, truncate again and round up to `block_multiple_of`. Matching aliases such as `block_dim`, `conv_dim` and `block_ff_dim` must agree with the corresponding original dimensions.
- For attention, `num_attention_heads` (or `num_heads`) must be a positive multiple of `num_key_value_heads`. `head_dim` (`D`) defaults to `H / heads` only for exact division. Explicit `heads * D` can differ from `H`: the example has query width 8 and KV width 4.
- `norm_style` is `pre_norm` (default) or `sandwich_norm`. Both use input RMS normalization. Sandwich mode also normalizes each branch before residual addition. `norm_eps` and `block_norm_eps` (defaults to `norm_eps`) must be finite and positive. `attention_gate` defaults to false; if set, apply one sigmoid per head before the output projection. `qk_norm` defaults to true. Boolean aliases `use_sandwich_norm` and `use_attn_gate` must agree with explicit settings.
- Full attention uses `rope_theta` and `rope_dim` (default `D`). `sliding_rope_theta` and `sliding_rope_dim` inherit the full settings unless specified. Matching `full_attn_theta`, `full_attn_rotary_dim`, `sliding_attn_theta`, `sliding_attn_rotary_dim` and default `rope_parameters.rope_theta` are accepted. Use positive finite bases and positive even rotary widths at most `D`. By default, rotate the first `rope_dim / 2` split-half pairs across the full head, retaining denominator `D`; scaled RoPE isn't supported.
- `max_position_embeddings`, when present, bounds logical context. Optional `bos_token_id` and `eos_token_id` must lie in the vocabulary. Token models declare a positive `vocab_size` and an explicit boolean `tie_word_embeddings` (alias `tie_embedding`). Continuous-only sequences omit the vocabulary or set it to zero, with no tie, token IDs, embedding or LM head. A root without a prediction head needs a consumer for its hidden rows, such as a predictor or shared decoder.

### Composed causal blocks

Declare these objects alongside `layer_types` in JSON. Each applies to all matching layers. Supply all listed fields and no extra ones. Omit the objects to keep the original attention and FFN behavior.

- `gated_delta` is required exactly when `layer_types` includes `gated_delta`. Set `key_heads` (`A`), `key_dim` (`K`), `value_heads` (`B`), `value_dim` (`V`) and `kernel_size` (`W`) to positive integers, with `B` a multiple of `A`. Set `l2_epsilon` to a finite positive number. The [filter and update](#causal-filtering-and-gated-delta-updates) consume `C = 2*A*K + B*V` projected channels without rotary positions. RMS-normalize each output head over `V` with the shared gain and block epsilon, multiply by SiLU of the gate projection, then project from `P = B*V` back to `H`.
- `attention_output` requires attention and replaces both `attention_gate` and `use_attn_gate`. Set `gate` to `none`, `head` or `element` for no gate, one sigmoid per query head or one per attended coordinate before output projection. `rotary_basis` selects [pairing and frequencies](#rotary-operations): `head` retains the full-head basis and `prefix` rotates only the contiguous active prefix. Q/K normalization still spans `D`.
- `feed_forward` sets `kind` to `routed_shared` for every block. Set `experts` (`E`), `selected` (`L`) and `expert_width` (`J`) to positive integers with `L <= E <= 2^24`. The usual width `F` applies only to the shared SwiGLU. From the same normalized input, compute the [weighted sum](#routed-rows) of selected width-`J` SwiGLUs and add the shared output multiplied by a scalar sigmoid gate. Apply the FFN residual once.

Use causal execution on a backend with the required operations. Complete sequences, expanded blocks and cross attention can't use this composition. Appends run eagerly without graph replay, dependent suffix verification or independent decode grouping. Rust callers matching `LayerKind` exhaustively must handle `LayerKind::Composed(BlockSpec)`; `SequenceModelConfig::block(index)` returns the mixer and FFN for either spelling.

### Roles and heads

Shapes below are logical row-major `[out,in]` for matrices, before packing. `model.embed_tokens.weight` is `[vocab_size,H]` when present. `model.embedding_norm.weight` is the final `[H]` gain. The table gives the remaining names under `model.layers.I.` for zero-based layer `I`.

| SafeTensors role | Shape | When required |
| --- | --- | --- |
| `operator_norm.weight`, `ffn_norm.weight` | `[H]` each | Every block |
| `post_operator_norm.weight`, `post_ffn_norm.weight` | `[H]` each | Every sandwich block |
| `feed_forward.w1.weight`, `feed_forward.w3.weight`, `feed_forward.w2.weight` | `[F,H]`, `[F,H]`, `[H,F]` | Gate, up, down |
| `conv.in_proj.weight`, `conv.conv.weight`, `conv.out_proj.weight` | `[3H,H]`, `[H,1,conv_width]`, `[H,H]` | Short convolution |
| `self_attn.q_proj.weight`, `self_attn.out_proj.weight` | `[heads*D,H]`, `[H,heads*D]` | Attention |
| `self_attn.k_proj.weight`, `self_attn.v_proj.weight` | `[kv_heads*D,H]` each | Attention |
| `self_attn.q_layernorm.weight`, `self_attn.k_layernorm.weight` | `[D]` each | Attention with `qk_norm` |
| `self_attn.gate_proj.weight` | `[heads,H]` or `[heads*D,H]` | Head gate (including `attention_gate`) or element gate, respectively |
| `delta.qkv.weight`, `delta.gate.weight`, `delta.out.weight` | `[C,H]`, `[P,H]`, `[H,P]` | Gated delta |
| `delta.step.weight`, `delta.mix.weight` | `[B,H]` each | Gated delta, dense |
| `delta.conv.weight`, `delta.norm.weight` | `[C,1,W]`, `[V]` | Gated delta, dense, oldest tap first |
| `delta.log_rate.weight`, `delta.step_bias.weight` | `[B]` each | Gated delta, dense |
| `feed_forward.router.weight`, `feed_forward.shared_gate.weight` | `[E,H]`, `[1,H]` | Routed and shared FFN, dense |
| `feed_forward.experts.w1.weight`, `feed_forward.experts.w3.weight`, `feed_forward.experts.w2.weight` | `[E*J,H]`, `[E*J,H]`, `[E*H,J]` | Expert-major banks, dense or NF4 |

Where accepted, `model.norm`, `o_proj`, `q_norm`, `k_norm`, `post_attention_norm` and `post_ffw_norm` are alternative spellings, not extra weights. Never supply both names for one role.

- **Language model:** with `tie_word_embeddings: true`, the input embedding also projects to vocabulary logits. With `false`, supply a separate `lm_head.weight` of shape `[vocab_size,H]`; mixed storage can encode the two matrices independently. Raw logits have `vocab_size` entries, not necessarily the number of mapped tokenizer IDs. Classifier and pointer heads replace this projection and don't admit a separate LM weight.
- **Classifier:** a dense `classification_head.weight` of shape `[C,H]` replaces the vocabulary projection even with tied input embeddings. Its class count must agree with any explicit class count and `num_labels` (`1..=65536`). Predictions are raw last-position class scores, not probabilities.
- **Joint pointer:** declare `"use_cache": false` and `"pointer_head": {"format":"minifield.joint-pointer/1","projection_dim":64}` with width `1..=4096`. Supply four dense `pointer.{start_query,start_key,end_query,end_key}.weight` matrices `[projection_dim,H]`. GGUF and mixed SafeTensors can combine F32, F16 and BF16 across the backbone and pointer projections; pointer activations and scores stay F32. This is a complete-sequence, pointer-only graph. Questions and selectable positions stay within active segments; segment zero is padding. The [evaluation host](../crates/evaluation-host/README.md) supports up to 8192 tokens and 64 questions; the [browser](../web/README.md) defaults to 2048 tokens (configurable up to 8192) and allows 32 questions. Caller and model limits can be tighter.

### SafeTensors storage

Absent `__metadata__.format` or `pt` selects dense storage. `dtype` supports `float32`, `bfloat16`, `float16` and their short names `f32`, `bf16`, `f16`. Every dense tensor is checked for finite little-endian values. Binary16 and bfloat16 subnormals are valid; all-ones exponents reject. Ordinary CUDA uploads keep eligible rank-two projection and table weights in their source dtype. Other backends promote them to F32. Tied roles share one physical upload and its byte charge per device. Norms, biases, convolution parameters, mask rows, head norms, dense expert banks, recurrent and routing controls, synthesis weights and packed scales stay F32 on the device. Storage metadata records both source and upload dtype. Unknown format markers reject. For packed matrix `X` of shape `[N,K]`, `K` must be divisible by 128. Store `X.codes` as U8 and `X.scales` as F16 `[N,K/128]`, one scale per contiguous row-local group.

| `format` | Code shape | Byte interpretation |
| --- | --- | --- |
| [`minifield.ternary.v1`](ternary-format-v1.md) | `[N,K/4]` | Low two bits first; 0, 1, 2 mean -1, 0, +1; 3 rejects |
| [`minifield.nf4.v1`](nf4-format-v1.md) | `[N,K/2]` | Low nibble first, all 16 codebook indices valid |
| `minifield.int8.v1` | `[N,K]` | Two's-complement signed byte, -128 reserved |

`minifield.mixed.v1` uses the JSON-encoded string `__metadata__.tensor_quantization` mapping logical tensor names to `ternary-v1`, `nf4-v1`, `int8-v1` or dense storage (`dense`, `f32`, `bf16`, `f16`). Unlisted mixed matrices stay dense. Norms, biases, convolution kernels and classifier and pointer heads stay dense. A split pair is one logical matrix; ties share both streams. A layout tag distinguishes canonical bytes from backend-private repacks.

### Ranged SafeTensors uploads

Rust callers with a checked `WeightPlan` can use `loaders::safetensors::RangedWeightLoadTask::begin(request, window_bytes)` on CPU or native CUDA. Supply the expected length and SHA-256 in `LoadRequest`. Keep the same `AssetProvider` and backend instance across polls. A host can wrap an open descriptor in `CallbackAssetProvider`: fill each requested range exactly or return an error. The callback runs synchronously, so a slow read can delay a poll.

The window limits each source read, not the total asset, header or destination size. Budget separately for metadata, decoded F32 values and upload staging. Ranged writers promote F16 and BF16 to F32 even on CUDA, and keep packed codes byte-exact. The loader hashes the original bytes in file order and waits for each chunk before advancing. `RangedWeightOps` writes consecutive ranges into a private weight allocation. A failed digest or cancelled load publishes no weights. On CUDA, dropping a writer doesn't free a pending copy's destination or pinned source before completion is confirmed.

### Paired causal execution

`PlacedLoadTask::new` accepts a ranged SafeTensors source.
`PlacedLoadTask::new_gguf` accepts an owned `BundleSource::Gguf` or
`BundleSource::GgufPair`. Both place one checked inventory on two independent
backend instances. The entry stage looks up tokens and the continuation
computes vocabulary scores. Each contiguous layer range keeps its own cache.
For a tied head, supply only the embedding table. Each source window goes
to both devices, including both codes and scales for a packed table.
The parameter count includes the table once. Each device pays for its
own copy and must confirm its upload before publication.

The planner checks per-device allocations, peak demand and free-memory
headroom separately. Both stages use ranged
writers: admission, byte reports and actual residency count four bytes
per element for dense weights, including F16 and BF16 sources. Both uploads
and the whole-asset digest must succeed before a resident model becomes visible.

For GGUF, placement follows each tensor's role, not the file containing it.
Use the same [companion settings](#split-media-metadata), repack choice and
source hashes as a single-device load. The loader retains the original source
vectors through the upload. Budget their capacities, including any supplement,
plus the index and staging space. A window bounds the source slice and each
promoted output independently. It must fit a whole scalar, a decoded Q8_0
block (128 bytes) or a repack group (136 input bytes), as applicable.
For a tied table, allow one transfer copy per device. Repacking produces
codes and scales once per window and submits them in order. Neither stage
can publish its copy while the other still has an outstanding transfer.

The native paired loader opens every named GGUF member and checks the
combined file sizes before reserving payload memory. Each poll reads up to
4 MiB into the final source buffers. It checks each open descriptor and
its path after reading and again before returning the model. Replacing
a file mid-load invalidates the whole pair, even at the same length.

The entry device runs the optional feature encoder and projector, for
ordinary mel segments or streamed blocks. The continuation device runs the
optional code predictor and waveform decoder, or conditioned synthesis with
its own sequence, prompt and flow. A paired codec must declare its own
`codec.sequence`. Single-device codecs can still reuse the root weights.
Each endpoint belongs to the same authenticated inventory as the root.
The planner includes their weights, histories and workspace on the device
that uses them. It distinguishes driver capacity from host staging. Under
driver-memory pressure, CUDA reclaims only idle device scratch, not pinned
host storage, and checks driver free memory again. The aggregate byte budget
can also evict idle storage at allocation time. In either case CUDA credits
device scratch only after a confirmed free. If a device free can't be
confirmed, the request fails without charging the proposed allocation.
Unreleased device scratch stays charged and further admissions on that
context are blocked until teardown. An impossible placement fails before any
payload upload. With synthesis, the model stays private until prompt
preparation finishes under the same two-device reservation.

A paired mel block must fit the encoder's position table **before** trimming
the stem output. Its retained rows must also fit alongside the active cache.
Placement budgets for a full encoder history. During an append, the entry
stage charges new storage only for the pages it writes, including a private
copy of the shared tail. Untouched pages, snapshots and work awaiting a
fence remain charged as long as they're live. A checkpoint can share the
existing pages without reserving space for a hypothetical encoder run.

For ordinary mel, `ResidentModel::mel_rows` reports the root extent of
a fresh segment before prefill. Appending to a causal segment can replace
its last incomplete stride. A complete encoder can revise the entire segment.
Both stages retain the previous root prefix until replacement succeeds.
Predicted codes feed back into both stages as one embedding row per frame.
Supplied code frames advance the decoder alone. A fork or restore preserves
the frame cursor and waveform overlap together with the two root histories.

Selected token rows stay on the continuation device. Endpoint tasks reserve
the pair for the duration of their device work, releasing it before the
next root operation. A waiting session yields instead of polling a busy
device in a loop.

A prefill or decode step transfers all live F32 residual rows at the cut,
before the next layer's input normalization. When the next prefill rows are
already known, entry can process them while continuation consumes the
previous handoff. Each stage advances its own history in order. At most
one chunk runs on each device, and the next handoff waits for both stages.
This preserves the existing per-device workspace and transfer bounds.
The pair stays reserved while a handoff is live. If another operation
tries to acquire either device, the pipeline drains the current handoff
and yields the pair before resuming. The waiting operation never sees
the pending prefix.

Neither prefix publishes until the last chunk clears both stages and
passes the numerical checks. Cancellation or a failed stage leaves the
previous pair intact. Fork and restore carry both histories together.
Paired sessions use eager execution and F32 KV, without explicit local views,
cross-session prefix lookup or independent decode batching.

[Private endpoint replay](serve-protocol.md#private-endpoint-replay) keeps
the placement decision in the host, outside the wire decoder. The server
checks the same two leases and reserves inspection space before starting a
load. An explicit v2 pair and a routed v1 endpoint have different visibility,
including while an Open waits for publication. Both use the same device lane
and the same joint rollback and retirement rules. Only the experimental
route requests a 64-row step ceiling; actual grouping still depends on both
stages and the input.

### GGUF v3 bindings

GGUF resolves complete, scoped metadata suffixes independently of the namespace spelling. Conflicting matches reject. Root lookup excludes nested `audio.`, `predictor.` and `codec.` keys. Dimensions must agree with the contiguous block inventory and reversed GGML tensor dimensions. Missing dimensions must be unambiguous; the loader never fills gaps from a named preset.

- Geometry uses `block_count`, `embedding_length`, `context_length`, `feed_forward_length`, `vocab_size`, `attention.head_count`, `attention.head_count_kv`, `attention.key_length` or `head_dim`, `attention.layer_norm_rms_epsilon` and `shortconv.l_cache`. The convolution roles identify short-convolution blocks. Other blocks default to full attention. `attention.sliding_window_pattern` can mark sliding blocks with a per-block boolean or 0/1 array, or give a period `N` with every Nth attention full. It doesn't replace convolution blocks. `attention.sliding_window` gives the window size.
- `attention.head_count_kv` accepts a scalar or one integer per block in order. In the array, convolution entries must be zero. Full and sliding attention must share one positive count consistent with both K and V projections. A list of attention layers alone doesn't cover a hybrid tower.
- `rope.freq_base`, `rope.dimension_count`, `rope.freq_base_swa` and `rope.dimension_count_swa` describe full and sliding rotation. Each scope checks its own vectors. With neither a width nor a vector, use the full head. Projection width alone doesn't identify partial rotation.
- For pair `i` starting at zero, raw inverse frequencies must match `theta^(-2*i/D)` even for partial rotation. Metadata arrays `rope.freqs` and `rope.inv_freq` and explicit `rope.inv_freq` tensors are raw only. F32 vector tensors `rope_freqs.weight`, `rope_freqs` and `rope.freqs` also accept a divisor mask: one or more exact ones followed by zero or more finite values at least `1e10`. Only the leading ones rotate. Arbitrary scaling and holes in the active prefix aren't supported. For sliding attention append `_swa` before any `.weight` suffix.
- A vector of `P` pairs must fit the head (`2*P <= D`). All raw pairs are active. For a mask with `A` active pairs, the effective width is `2*A` even if `dimension_count` gives the padded width `2*P`. An explicit width must match the active or stored extent.
- A rotary tensor requires enough information in its own GGUF to determine the sequence geometry and rotary base. Neither the other container nor supplemental JSON can supply missing information for that check or reinterpret a validated tensor.
- For a token LM, `output.weight` of shape `[vocab_size,H]` selects an independent vocabulary projection. Without it, reuse `token_embd.weight`. Explicit tie flags must agree with this inventory.
- `token_embd.weight`, `output_norm.weight` and optional `classification_head.weight` bind the root. `blk.I.` roles, each with `.weight`, are `attn_norm`, `ffn_norm`, `post_attention_norm`, `post_ffw_norm`, `attn_q_norm`, `attn_k_norm`, `attn_gate`, `attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_gate`, `ffn_down`, `ffn_up` and `shortconv.{in_proj,conv,out_proj}`. Post-norm and Q/K norm pairs and gate presence determine their options consistently across applicable layers.
- Supported tensors are F32 (tag 0), F16 (tag 1), BF16 (tag 30) and Q8_0 (tag 8). F16 and BF16 follow the same little-endian finite checks, role eligibility, tied weights and backend storage rules as SafeTensors. A Q8_0 block holds a little-endian F16 scale and 32 signed bytes (34 bytes total); rows must contain complete blocks. The default decodes to F32. Opting into `--repack-int8 true` recomputes a scale from four decoded blocks per row-local group of 128 for eligible matrices: `absmax / 127` (1 for a zero group), then round and clamp to `[-127,127]`. This is a lossy in-memory conversion with F32 scales, not a byte reinterpretation. Dense-only roles and incompatible widths stay dense. The source file doesn't change.

### Split media metadata

Pass `--gguf FILE --companion FILE` to the [CLI](../crates/infer-cli/README.md). The host doesn't search for a companion. Each file has its own header, alignment and tensor offsets. One load task checks the combined roles and dimensions; neither file overrides the other. The asset limit covers both files and any JSON supplement together.

Header and physical tensor limits apply across both containers. For a pair, `weights_hash` hashes both complete GGUFs in primary-then-companion order. `config_hash` hashes their aligned headers in that order followed by the raw JSON bytes (empty if absent). Both use SHA-256 with each input prefixed by its byte length as a little-endian `u64`, including the zero length for an absent supplement. Single-GGUF hashes don't use these prefixes.

The companion can describe the encoder under `audio` and code prediction under `gen.audio`. The two scopes are distinct: `embedding_length`, `feed_forward_length`, `block_count`, attention head counts and normalization epsilon apply to their own sequences. `audio.num_mel_bins` specifies feature width. `audio.window_size` makes all encoder attention sliding. Don't combine it with `sliding`, `sliding_window` or `sliding_window_pattern` under `audio.sequence.attention`, even if the values agree. The loader checks projection widths, book counts, vocabulary and table shapes against the inventory. Tensor shapes alone don't identify rotary bases, a reveal schedule, EOS semantics or timing.

If required settings are missing, supply `--companion-config FILE` (at most 1 MiB). Use one JSON object with nested keys, not dotted strings. Omit it when the pair is complete. Supply only missing fields, not a second root config. Unknown keys, duplicate declarations, overlap with existing metadata and conflicts with the weights reject.

| Object | Supplemental fields |
| --- | --- |
| `audio` | `mel_bins`, `projector.norm_eps`, `sequence` |
| `predictor` | `eos_code`, `reveal_schedule`, `sequence` |
| `codec` | `frame_stack`, `n_fft`, `hop_length`, `sample_rate`, `spectrum`, `sequence` |
| Each `sequence` | `norm_eps`, `block_norm_eps`, `use_cache`, `context_length`, `rope`, `attention` |
| `sequence.rope` | `freq_base`, `freq_base_swa`, `dimension_count`, `dimension_count_swa` |
| `sequence.attention` | `sliding_window`, `sliding`, `sliding_window_pattern` |

For example, `{"audio":{"sequence":{"use_cache":false}}}` supplies only a missing encoder execution mode. Supply `n_fft` explicitly when absent: adjacent even and odd transform sizes can produce the same bin count.

## Optional media components

`audio`, `predictor` and `codec` are top-level JSON objects or corresponding GGUF metadata scopes. Each nested `sequence` uses the geometry above but consumes continuous rows without token weights. Its tensors use the component prefix, for example `audio.sequence.model.layers.0.` or `audio.sequence.blk.0.` and `audio.sequence.output_norm.weight`. Adjacent widths, component contexts, positive sizes, products and exact inventories must agree before upload. Auxiliary tensor names below take `.weight` unless a bias is specified. Host arrays are time-major; numeric inputs never insert a BOS.

### Mel input

`"audio": {"mel_bins": 12}` admits direct mel frames of width 12 for the example backbone. With no learned blocks, `audio.mel_bins` must equal `H`. These are finite model features, not waveform samples. Optional learned stages run in this order:

1. `audio.downsampler` declares `stem_channels` (`C`) and `output_size` (`A`). `conv_in`, `conv_mid` and `conv_end` have `[C,1,3,3]` weights; the latter two are depthwise. Each uses stride 2 and padding 1. `lin_mid` and `lin_end` mix channels with `[C,C]`. After SiLU stages, flatten channels then frequency and apply `lin_out` `[A,C*ceil(mel_bins/8)]`. All six roles under `audio.downsampler.` have output-width biases. `T` frames yield `ceil(T/8)` rows.
2. `audio.sequence` matches the preceding width (`A` or `mel_bins`). It runs causally by default; `use_cache: false` requests complete bidirectional execution.
3. `audio.projector` declares `hidden_size` (`P`) and positive finite `norm_eps`. With incoming width `U`, `audio.projector.norm` `[U]` applies LayerNorm, then `linear1` `[P,U]`, GELU and `linear2` `[H,P]`. All three have biases. Without a projector the incoming width must already equal `H`.

Consecutive mel chunks continue one segment. A downsampler may revise its last incomplete stride; a complete encoder can revisit its segment. Changing modality or advancing generation seals that segment.

### Streamed feature blocks

For a stepped session on one backend, declare `streamed_encoder` in JSON
instead of `audio`. Use dense SafeTensors and a causal root without cross
attention. This input is `mel_block`, not `mel`. The configuration has five
required fields; physical names still start with `audio.`.

1. `input_size` is the number of channels in each finite, time-major F32 row.
2. `temporal_stem` is a nonempty array of stages. Each declares `output_size`
   (`O`), `kernel_size` (`K`), `stride` (`S`), nonnegative `padding` (`D`)
   and `activation: "gelu"`. For incoming width `C`, supply
   `audio.temporal_stem.I.weight` `[O,K*C]` in tap-then-channel order and
   `.bias` `[O]`, starting at `I = 0`. Each stage zero-pads both ends by
   `D` and produces `1 + floor((T + 2*D - K)/S)` rows from `T` rows.
   Apply the bias and GELU at every stage.
3. `sequence` is the [append encoder](#full-visibility-within-an-append)
   of width `A` matching the final stage. Supply `audio.sequence.` weights
   and `audio.position.weight` `[max_position_embeddings,A]`.
4. `projector` requires `hidden_size` (`J`), `normalization: "none"` and
   `activation: "relu"`. Apply `audio.projector.linear1` `[J,A]`, ReLU and
   `audio.projector.linear2` `[H,J]` with both output-width biases. Omit
   normalization weights and epsilon.
5. `mean_pool` is a positive integer window and stride. Average complete
   groups of projected rows separately in each block.

Pass `InputChunk::MelBlock { frames, trim_left, trim_right, position, reset }`
to `prefill`. The trims remove rows from the **final stem output**, not from
the input. Add the stored position rows starting at `position` to the `R`
remaining rows and encode them as one block. `position` must equal the
committed encoder length, or zero when `reset` starts a fresh encoder.
All `R` rows count against the encoder position table, even if the last pool
group is incomplete. Only `floor(R/mean_pool)` rows count against the root
session limit. Both counts must be positive.

`Prefilled` publishes both histories together. A failed or cancelled reset
replaces neither. Reset never clears the root, and intervening tokens or
generation never advance the encoder. Fork and restore preserve both cursors.
Use the stepped interface, not an explicit root view.

### Full visibility within an append

The continuous encoder can process a block of `R` already positioned rows
against `P` cached rows. Each query sees all `P + R` keys at its own layer,
including later rows of the current block. Earlier rows are not recomputed.
Splitting one block into two changes visibility. Only the current keys and
values join the F32 history, even when a separate causal stack uses packed KV.
Forks retain the original prefix and copy a shared partial page before writing.

This internal sequence mode requires dense F32 weights and the declarations
`attention_visibility: "append"`, `position_embedding: "absolute"`,
`normalization: "layer_norm"`,
`feed_forward_activation: "gelu"`, `attention_bias: ["q","v","out"]`,
`feed_forward_bias: true`, `qk_norm: false` and `use_cache: true`. It is not a
standalone sequence or a replacement for ordinary mel input. Use only full
attention with pre-normalization, no rotary fields, no gate and unadjusted `F`.

For input `x`, normalize with `operator_norm` to obtain `n`. Project `n` to
`Q`, `K`, `V`, adding biases of widths `heads*D` and `kv_heads*D` to `Q`
and `V` only. Concatenate past and current keys and values in time order.
Apply softmax to the query-key scores scaled once by `1/sqrt(D)`. With `a`
the resulting weighted values, compute:

```text
y = x + out_proj(a)
x = y + w2(GELU(w1(ffn_norm(y))))
```

`out_proj`, `w1` and `w2` include biases of widths `H`, `F` and `H`.
GELU uses the exact error function; there is no `w3`. Each LayerNorm subtracts
the row mean, divides by the square root of population variance plus epsilon,
then applies its own `[H]` gain and bias (`.weight` and `.bias`). Both block
norms use `block_norm_eps`. Apply `model.embedding_norm` with `norm_eps` once
after the last residual, returning all `R` rows.

### Conditioned generation

A dense SafeTensors bundle can use a complete audio sequence as immutable source memory
for a separate causal vocabulary decoder. CPU and native CUDA support these branches.
Both stacks use pre-normalized attention layers. Existing bundles keep their original
topology when the optional objects are absent.

- Set `audio.sequence.use_cache` to `false`. Its optional `expanded_block` object requires
  a positive integer `kernel_size` and positive finite `batch_norm_eps` and `ffn_residual_scale`.
  Each block runs a leading SwiGLU, self-attention, a centered GLU convolution and the
  usual SwiGLU, in that order. Each has a pre-norm and residual. Both feed-forward
  residuals use the declared scale. Other residuals use unit scale.
- Under each `audio.sequence.model.layers.i.` prefix, `leading_norm.weight` and
  `conv_norm.weight` have encoder width `A`. `leading_ffn` has the same three weight
  shapes as `feed_forward`. Both also have output-width biases for each projection.
  `self_attn.out_proj` has a bias. `conv.in_proj` and `conv.out_proj` have weights
  `[2A,A]` and `[A,A]` and biases. Split the first projection in half and multiply the
  first half by the sigmoid of the second. `conv.conv.weight` is `[A,1,K]` in increasing
  time order, with tap `floor(K/2)` at the current frame. Pad with zeros at segment
  boundaries. `conv.parameters` is `[5,A]` in order of depthwise bias, running mean,
  running variance, gain and offset. Apply evaluation batch norm then SiLU before the
  output projection.
- Set root `cross_attention.source_width` to the audio output width `S`, replacing `H`
  as the target of the optional audio projector. `model.memory_proj.weight` is `[H,S]`.
  The positive `cross_attention.num_key_value_heads` must divide the decoder query
  head count. Let `Q` and `V` be the query and cross KV head counts times head width `D`.
  Each `model.layers.i.` adds `cross_norm.weight` `[H]` and a `cross_attn.` group with
  `q_proj.weight` `[Q,H]`, `k_proj.weight` and `v_proj.weight` `[V,H]`, `out_proj.weight`
  `[H,Q]` and `q_norm.weight` and `k_norm.weight` `[D]`. After the self-attention
  residual, normalize, attend over all source rows using per-head RMS-normalized
  queries and keys without rotary positions, then add the result before the FFN.
  Cross attention requires F32 caches and excludes prediction and codec components.

Prefill mel, then a nonempty token prompt. Source rows count toward the session limit,
while decoder positions start at zero. The first prompt builds each layer's source
K/V once. A fork before the first prompt retains the encoded source rows. After
the prompt, appends, snapshots and forks share the source's immutable projected K/V.
Prompt-only prefix sharing is disabled. Restore a pre-prompt snapshot or open a new
session to change the recording. The host supplies waveform preprocessing and prompt
conventions.

### Code prediction

`predictor` declares `codebook_count` (`K`), its own `vocab_size` (`V`), `eos_code` (`E < V`), `reveal_schedule` and a complete `sequence` of width `U` and capacity at least `K`. Positive reveal counts must sum to `K`. The sequence is noncausal (`use_cache: false` if specified).

Under `predictor.`, `proj_in` `[K*U,H]` with `[K*U]` bias projects the last root hidden row. `mask_embd` `[1,U]` marks unknown codes. Each pass scores all books with `head_norm` `[K,U]` and tied `codebook_embds.I` `[V,U]` tables, revealing the scheduled count before the next pass. `I` is the decimal book index. EOS in any book ends the frame without decoding or feedback. Otherwise sum `out_embds.I` `[V,H]` rows for feedback. A compatible decoder needs the same book count and must admit every possible non-EOS code. Code prediction can coexist with a tied or independent LM head.

### Conditioned synthesis inventory

For a causal vocabulary root, the JSON bundle schema checks four objects
together: `causal_synthesis`, `condition`, `flow` and `harmonic`. None can
be supplied alone. Use SafeTensors with dense F32 storage for all four
components and F32 caches. The root can have mixed storage and a tied or
independent head. A `streamed_encoder` can supply input. Don't combine these
objects with a classifier, pointer head, cross attention, `predictor` or
`codec`. The loader checks the whole bundle, runs the fixed prompt through
the flow stages and validates the result before publishing the model. All
sessions on that resident model share the immutable prompt state.

`causal_synthesis` contains four required objects:

- `sequence` uses the [sequence roles](#roles-and-heads) under
  `causal_synthesis.sequence.`. Declare a bounded context, full attention,
  pre-normalization, both norm epsilons, unadjusted FFN width, full-head
  rotary width, `qk_norm: false` and `tie_word_embeddings: false`. Omit
  `use_cache`. Its input table and output head have `V` rows and width `U`.
- `conditioning` maps a root hidden row of `input_width` through biased
  `input` and `output` projections with `activation: "relu"` between them.
  Supply weights `[intermediate_size,input_width]` and `[U,intermediate_size]`
  and output-width biases under `causal_synthesis.conditioning.`. L2
  normalization uses positive `l2_epsilon` before addition of a row from
  `text.weight` `[text_vocab_size,U]`. The text table needn't cover the
  root vocabulary. Both `text_eos_token_id` and `audio_bos_token_id` index
  this table, not the code sequence.
- `sampling` declares positive `temperature` and `repetition_penalty`,
  `repetition_window`, `max_draws` of at least two, `eos_token_id: V-1`,
  `eos_allowed: "first_or_final"` and `discard_last_draw: true`. Only the
  preceding draws can enter the cache. EOS isn't a feature code.
- `stream` starts with `prefix_codes` copies of `silence_code`. A nonfinal
  call consumes `chunk_codes` and retains `flow.lookahead` additional codes.
  The largest final call contains `chunk_codes + lookahead - 1` codes. Set
  `floor_frames` within the prefix, `pad_first_nonfinal` as a boolean,
  `notch_center_frames` in feature frames and positive `notch_half_samples`
  in waveform samples.

`flow.vocab_size` is `V-1`. At `R = flow.frames_per_code`, the old-first
relative encoder's `history_codes` correspond to `estimator.history_frames`
at the new-first estimator. The guided Euler solver uses a separate history
for every step and guidance lane. `flow.feature_size`, `condition.bands`
and `harmonic.input_size` must agree. The product of the harmonic stage
repeats times `spectral.hop` gives `frame_hop`; `sample_rate` must be
divisible by `R * frame_hop`.

The `condition` object declares the following physical tables, **without**
a `.weight` suffix. All dimensions are explicit.

| Role | Shape | Constraint |
| --- | --- | --- |
| `condition.speaker` | `[speaker_width]` | Width equals `flow.speaker_size` |
| `condition.prompt_codes` | `[prompt_codes]` | At least `flow.lookahead` entries, integral code IDs stored as F32 |
| `condition.prompt_mel` | `[prompt_frames,bands]` | `prompt_frames = prompt_codes * R` |
| `condition.flow_noise` | `[flow_noise_frames,bands]` | Covers the prompt, retained estimator history and largest final call together |
| `condition.source_noise` | `[source_noise_samples,harmonics]` | Nonempty cyclic sample table with one column per oscillator partial |

### Generating from selected token rows

For a model advertising `conditioned_tokens` and `conditioned_pcm`:

1. Prefill `InputChunk::ConditionedTokens { tokens, indices }`. Every token
   advances the root. `indices` selects strictly increasing, zero-based rows
   within this append. Each selection pairs the token with its own normalized
   hidden row after the token was fed. Selected IDs must fit the conditioning
   table. Pending selections accumulate across successful prefills.
2. Generate `OutputKind::ConditionedPcm { min_steps }` with `advance: true`,
   `max_steps: Some(n)` and a seed in otherwise default `Sampling`. Reuse the
   same seed throughout a turn. A unit draws at most `n` codes, including the
   discarded last draw. Use `min_steps: 0` for a first or final unit and `n`
   for an intermediate unit. The code sequence has its own context limit.
3. Poll through `Pending`. One successful terminal result consumes the queued
   selections and advances the independent code, flow and waveform state.
   It carries either a mono PCM chunk at the declared sample rate or no
   samples yet if the decoder needs more input. The root position and
   scores don't change.
4. Set `finish: true` for the last unit. To drain an active turn without
   another draw, use zero steps and no pending selections. Finishing resets
   only the synthesis turn. A new turn may use a new seed.

A snapshot or fork includes pending selections and the active turn. Cancel
discards the current unpublished operation, leaving committed rows, history,
random state and sample clocks available for a new request.

### Waveform decoding

For a standalone codes-to-waveform path, add this block to the sequence config and supply the two projections:

```json
{
  "codec": {
    "codebook_count": 2, "codebook_size": 4, "fsq_dim": 2,
    "frame_stack": 3, "n_fft": 8, "hop_length": 2, "sample_rate": 8000
  }
}
```

Each input frame contains `codebook_count` (`K`) unsigned indices below `codebook_size` (`S`). `fsq_dim` (`F`) is the number of coordinates per book. Use a dense `codec.codebook.weight` `[S,F]` **or** decode least-significant radix first using `levels` (F integers at least 2 with product S). Omit `levels` only for an exact uniform integer Fth root, such as binary levels in the example. Normalize each digit as `(digit - floor(level/2)) / floor(level/2)`.

- A codec can consume queued code rows directly, or follow a predictor for conditioned synthesis. Without `codec.sequence`, it reuses the root weights with independent causal state. A separate `codec.sequence` supplies its own causal width `U` (`use_cache: true` if specified); otherwise `U = H`.
- Concatenate coordinates in book order. Optional `projection_size` (`Q`) adds `codec.quant_proj.weight` `[Q,K*F]`. `codec.input_proj.weight` is `[U,Q]` with that projection or `[U,K*F]` without. Repeat each projected row `frame_stack` times. `codec.output_proj.weight` is `[2*bins,U]`, where `bins = floor(n_fft/2)+1`. Each projection can have an output-width `.bias`.
- `spectrum` defaults to `cartesian` (real bins then imaginary bins); `polar` means log magnitude then phase. Require `n_fft >= 2`, `0 < hop_length <= n_fft` and a positive sample rate. Streaming inverse FFT and windowed overlap-add trim the boundaries once. Finished length is decoded frames times `frame_stack * hop_length`. PCM is mono signed i16, clipped to `[-1,1]` before scaling by 32767 and rounding. WAV wraps the same little-endian samples at `sample_rate`.

### GGUF companion tensor names

Encoder, predictor and decoder sequences can use `a.`, `a.gen.code.` and `a.gen.wav.tfm.` respectively. Block spellings include `ln1`, `ln2`, `attn_out`, `attn_post_norm`, `ffn_post_norm` and `conv_pw1/conv_dw/conv_pw2`. The encoder downsampler uses `a.conv1d.` and the projector uses `mm.a.mlp.`. These are alternative physical spellings, not extra components or sources of default geometry.

Under `a.gen.code.`, `embd.weight` and `out_embd.weight` split into contiguous book slices. The code embedding stack must be `[K,V,U]`. Only the feedback stack accepts either `[K,V,H]` or `[K*V,H]`. The same scope binds `proj_in`, the raw `[U]` vector `mask_embd` and `head_norm`. `a.gen.wav.quant.first.{codebook,out_proj}` binds the table and quant projection; `a.gen.wav.tfm.{in_proj,out_proj}` binds the decoder projections.

## Sessions and completion

The server returns to the scheduler after every load, prefill or generation quantum. Once the lane has polled retired fences, it uses the pending operation count in its regular resource report to decide whether to delay the next poll. A zero count permits an immediate retry. Publication and memory release still require the original completion checks.

An isolated token prefill normally takes up to 32 rows at a time. With more than 64 tokens left, CUDA `sm_86` can combine two nonterminal quanta on a single-stage sequence with F32 KV, signed group-128 mixer and FFN projections and ordinary, unquantized activations. Each poll then records at most 2 layers instead of 4. The last 64 or fewer tokens keep their original boundaries. No extra tokens are generated or published.

The larger single-device step must fit the per-allocation limits, live backend budget and free device memory, including temporary KV pages, slab consolidation and readback. Low headroom keeps the smaller step. Shared, marked, source-conditioned, embedding and audio prefills keep their original chunk sizes.

For [paired execution](#paired-causal-execution), a caller can request a `PlacementPolicy::max_step_rows` of at least 64. Both stages must qualify for the same signed projections and short FFN operations before either switches. Otherwise, each group stays at or below 32 rows. On a qualified pair, the same nonterminal token groups can overlap across devices. Each stage records at most 2 layers per poll for a 64-row group. The pair budgets for its requested step size on both devices and checks live capacity before each wave. If the wave no longer fits, prefill fails without publishing either partial history. The paired path doesn't consolidate pages across groups.

Media stages on the same backend can hand off immutable device buffers without
a host readback. A handoff publishes all its results together only after the
submission fence succeeds and the backend instance and generation still match.
Cancellation, abandonment or a recording error discards provisional results.
The backend keeps queued operands alive and retires outstanding scratch with
the fence. If it can't create a fence, the media context retains its scratch
and refuses further submissions. A long temporal projection can yield between
groups of tiles without exposing a partly written output.

Poll `BundleLoadTask` with `InferenceCompletion::poll_step` and yield on `Pending`. A `ResidentModel` shares immutable weights across opens on its creating backend lane. Check `capabilities()` for admitted inputs, outputs, sample rate and maximum context. `open(SessionLimits { max_tokens })` starts fresh state within that maximum. The root and causal `audio` encoder each use at most `max_tokens` rows after any downsampling, including on branches. The [streamed encoder](#streamed-feature-blocks) has its own position limit independent of `max_tokens`. The waveform decoder uses at most `max_tokens * frame_stack` spectral rows. Each sequence's own position limit and sliding windows can reduce these bounds further. No backend borrow spans a yield.

Ordinary opens use `session::PrefixSharing::Isolated`. With `open_with_prefix_sharing(limits, PrefixSharing::Resident)`, compatible sessions on the same resident model and lane can reuse a completed token prefill. Both opens must opt in, with equal limits, matching starting state and the same tokens and prefill boundaries. This doesn't share mutable cursors, sampling state or snapshot IDs. Use it only within one trust boundary: timing and memory use can reveal a match. The [Unix host](serve-protocol.md) selects the policy for all opens at startup.

Under either policy, call `Session::fork()` on an idle stepped session to branch its committed state, or `fork_from_snapshot(id)` to branch a checkpoint it owns. Neither replays input or changes the parent. The child uses the same resident graph, backend lease, limits and sharing policy. It starts idle with an independent cursor and no snapshot IDs. Even an empty fork uses the stepped interface. An active operation, an explicit-view session or a stale lease prevents forking. A snapshot is an in-memory checkpoint, not a serialized model or durable session.

Closing a branch doesn't invalidate the others. Every live cursor and checkpoint can keep immutable cache pages and saved outputs alive. F32 attention detaches shared pages on write.

A gated delta layer keeps `4*((W-1)*C + B*K*V)` bytes of F32 history and matrix state per generation before padding. Forks and snapshots share both. Budget for the committed state and a separate destination, plus an intermediate generation during multi-chunk prefill. Snapshots, branches and unfinished work can retain additional generations.

For F32 full attention, a single token prefill can group newly written pages into aligned blocks of 512 rows, even when the session processes just 32 tokens per step. Completing a block costs an extra copy and can temporarily keep both layouts live. Later steps gather each block with fewer device commands, but still read all active KV rows into contiguous working storage. This bounds the size of each consolidation, not decode latency. Previously published prefixes aren't repacked. Partial tails and sliding windows keep small pages so a branch writing one row doesn't copy an entire block. Budget for working storage and private branch pages in addition to the shared cache.

- Start one `prefill` while idle. `Session::poll` advances bounded work; `Prefilled` commits the entire input atomically. Inputs include tokens, embedding rows, mel frames, queued code frames or a segmented pointer request as admitted. Full attention keeps active history. Sliding attention retains at most `window - 1` old KV rows, with absolute rotary positions. A window of one needs no previous rows. Short convolution keeps `conv_width - 1` rows. Complete segments restart positions, exclude padding and other segments, and apply `abs(i-j) < window` for sliding attention.
- Start `generate` once, then poll until `Generated { chunk, done }` reports `done`. Consume the last chunk on that same poll. Each poll publishes at most one chunk with its corresponding state. `Pending` means yield, including synthesis steps that haven't produced visible samples. An absent chunk is terminal only.
- Advancing token/logit generation uses a positive step limit. Logits describe the pre-append position; each emitted step commits its selected token, including the last. A one-step nonadvancing logit read only inspects the current scores. Classes and pointers are single nonadvancing results. Predictive codes or PCM use a positive frame bound. Direct code-to-PCM drains the queue without a step limit.
- For PCM, `finish: false` keeps overlap for another call. `finish: true` or predictor EOS flushes the tail once and finalizes the decoder, even when EOS precedes the first frame. Before switching from unfinished PCM to code prediction, drain the stream with `Pcm`, `max_steps: None`, `finish: true`. Restore an earlier state before continuing a finished decoder.
- Cancellation or error discards unpublished work, not earlier emitted results. Idle `snapshot` returns a reusable same-session ID. `restore` checks ownership and backend generation before replacing state, including prefixes, positions, sampling history and RNG, mel boundaries, code queues, overlap and finish flags. It doesn't replay prompts or reset work counters. `close` cancels pending work and releases that session's snapshots and state.

### Independent decode rows

`Session::poll_decode_batch` advances one shared operation for two to four distinct sessions on the same resident graph. Start with sessions reporting `ready_for_backbone_batch()` and continue with members of that same operation while `in_backbone_batch()` is true. A remaining session can use ordinary `poll`. The [Unix server](serve-protocol.md#flow-control-ordering-and-cancellation) picks a primary by priority and takes only ready partners with credit and writer capacity. It never waits to fill a group.

CPU, native Metal and CUDA use the same independent-row contract. Each row appends one sampled token or one feedback embedding using single-step arithmetic. Code prediction runs privately first. Predictive PCM also decodes its waveform before feedback. The rows share backbone projections, not positions, attention history, convolution state, projected source memory or sampling state. Each result commits independently. A numerical failure or cancellation in one row discards its unpublished state without cancelling the other rows. A fully trimmed audio frame can remain unpublished while a text peer returns a chunk.

Media feedback on a vocabulary model can retain the current normalized hidden row instead of projecting vocabulary scores. Subsequent text sampling or score inspection projects that row on demand, including after restore or fork. A classifier still needs current class scores. Multi-row decode runs eagerly, never through CUDA graph replay, and doesn't enable opt-in activation quantization. `ResidentModel::decode_batches()` counts shared backbone operations, not rows or polls. It's not an Inspect counter.

CUDA's signed INT8 projection path, qualified on `sm_86`, reuses each group of 128 weights and its scale across two, three or four independent rows. The actual number of rows entering the projection determines the kernel, not the number of sessions offered to the scheduler. Each row keeps its own F32 accumulators and the single-row reduction order. This applies to aligned single and paired projections, including fused SwiGLU and the canonical vocabulary projection. Both weights in a pair must be signed INT8.

For a single projection, the four-way split reduction (K4) shares each activation across two adjacent output rows. If the output count is odd, the last block writes only the final valid row. Paired projections still process one row from each matrix per block. Both paths combine the four partial sums in the same order as single-row decode.

This reuse doesn't quantize activations. It leaves single-row decode, prefill, dependent suffix verification, mixed-format pairs and split vocabulary heads on their existing paths. Explicit `CudaOptions::int8_decode` still takes precedence for eligible non-vocabulary projections on `sm_86` or newer. The canonical vocabulary projection never takes that quantizing route.

### Explicit session views

Specialized plaintext, browser and evaluation hosts can instead use idle executor, classifier or pointer views on a session opened at resident capacity. Their explicit prefixes and completions use `poll_step`, not the stepped session cursor. Don't mix these modes. Greedy plaintext generation can stop after sampling its last output without another append. Choice scoring reads selected columns; cached classification branches from one immutable base.

[Suffix verification](../crates/text-generation/README.md#token-generation-with-suffix-verification) scores a pending input and up to 15 proposed continuations in one causal pass. Only the accepted input prefix is committed. A rejected draft and everything after it stay out of the published history and cache. Restoring a checkpoint doesn't undo the work charged for scoring those rows. Packed causal attention doesn't support verification of a dependent suffix, so this path uses ordinary single-token appends without changing precision. Compare with serial decoding under the same KV precision and prompt boundary.

The opt-in [schema-constrained path](../crates/text-generation/README.md#schema-constrained-verification), behind `minifield-json-grammar`'s `verification` feature, compiles a bounded JSON Schema profile into a clean-room byte grammar with a vocabulary byte trie and portable scalar GBNF, refines suffix drafts conservatively against forced tokens and stops at the first legal ambiguous draft token, and scores row-specific masks through the same verified score batch and commit boundary over the existing public executor and generation request/result types. It uses an independent bounded exact 3/8 `spec::SuffixDrafter` with only the most recent continuation, while ordinary `minifield-text-generation` suffix verification keeps its original 3/6 index and unchanged dependency/build surface. Schema mode supports greedy selection only, rejects consensus and decimal suffix options, emits canonical compact declared-order JSON, rejects unsupported assertions instead of ignoring them, keeps grammar and drafter state on emitted choices only, and never emits stop tokens or selects them before document completion. Without row-local verification it falls back to ordinary single-token appends under the same masks. The unmasked generation APIs don't allocate masks, build tries or clone a grammar.

## Execution policy and limits

### Rotary operations

For head width `D` and even active width `R`, `split_half_rotary` and fused `qk_norm_rope` rotate pairs `(i, i + D/2)` for `i < R/2` with frequency denominator `D`. The separate `prefix_rotary` operation on CPU and native CUDA pairs `(i, i + R/2)` and copies `[R,D)` bit for bit. Each row supplies one absolute position for all its heads. Convert the position to F32 and multiply by the F32 reciprocal of `theta^(2*i/R)` before taking sine and cosine. A partial width alone doesn't select this operation.

### Relative attention

On CPU and native CUDA, `InferenceOps::relative_attention` takes `R` queries and `L >= R` keys and values, with old rows first and the current block last. All rows pack `H` heads of width `D`. Supply contiguous F32 queries and a separate output `[R,H*D]`, keys and values `[L,H*D]`, projected positions `[2*L-1,H*D]` and two biases `[H,D]`. All dimensions must be positive.

For each head and zero-based query `i`, compute one score per key `j`:

```text
score[j] = (dot(query[i] + content_bias, key[j])
          + dot(query[i] + position_bias, positions[R-1-i+j])) / sqrt(D)
```

Apply stable softmax over all `L` scores and return the weighted sum of the values. The shift uses the query count, so a single query reads position rows `0` through `L-1` even with history. The operation doesn't generate positions, mask later rows or update a cache. Backends without this capability return `Unsupported` without writing the output.

### Temporal rows

CPU and native CUDA support three contiguous F32 operations on `InferenceOps`. Check each capability separately. The default methods return `Unsupported` without writing the destination.

`temporal_windows` reads time-major `[T,C]`. Repeat each input row `repeat` times, then pad with zeros on the left and right. The padded length is `P = T*repeat + pad_left + pad_right`. For `K` taps the effective width is `E = 1 + (K-1)*dilation`. Require positive dimensions, repeat, dilation and stride, checked arithmetic and `P >= E`. This gives `U = 1 + floor((P-E)/stride)` windows.

Request only the tile `[M,K*C]` needed for the next projection, with `M > 0` and `first_row + M <= U`. Column `k*C+c` of tile row `m` reads channel `c` at padded position `(first_row+m)*stride + k*dilation`. Only the sequence ends get padding, never the tile edges. Applying `linear` with taps in increasing time order and then optional `add_bias` gives dense cross-correlation without storing all windows at once.

`relu` replaces negative values with zero, preserving NaNs and positive infinity. `mean_pool_rows` maps `[R,H]` to `[floor(R/w),H]` for `1 <= w <= R`. For each column, sum each nonoverlapping group in row order in F32, then divide once by `w`. Discard an incomplete final group.

### Precise temporal projections and harmonic source

CPU and native CUDA offer `precise_temporal` and `harmonic_source` as separate capabilities. Other backends return `Unsupported`. Use nonempty contiguous tensors and distinct writable destinations. `allocate_u8_classified` reserves opaque storage, not an initial value. Each double occupies eight little-endian bytes. This representation applies only to these operations, not to ordinary feature or weight types.

- `NormalizedElu` reads F32 `[R,C]` or opaque U8 `[R,8*C]`. Use the [temporal window](#temporal-rows) geometry above. For each F32 `[O,K*C]` weight row, multiply each coefficient by the corresponding gain divided by the row's L2 norm. Zero norms are invalid. Cross-correlate, add bias and apply `x` for nonnegative values or `expm1(x)` otherwise. Gain and bias are F32 `[O]`. Compute in double precision and keep all `U` rows as U8 `[U,8*O]`.
- `Absolute` reads U8 `[R,8*C]`, applies F32 `[O,C]` weights and `[O]` bias in double precision and takes the absolute value before rounding once to F32 `[R,O]`.

For `harmonic_source`, supply nonnegative F32 pitch `[F,1]`, F32 noise `[N,H]`, an absolute frame offset and an optional U8 `[1,8*H]` vector of phases in cycles. Omit the prior to start at zero. For partial `h` from 1 through `H`, compute `(pitch*h/sample_rate) % 1` in F32. Sum those increments in double precision over fresh frames in order. At each frame take `(prior + hop*sum) % 1` and round `sin(2*pi*phase)` to F32. Repeat this value for `hop` samples, without interpolation.

Use positive `sample_rate` and `hop`, finite nonnegative threshold and amplitudes, and a finite positive `unvoiced_divisor` giving a finite noise scale. Require `H <= 2^24`, `F*hop <= 2^53` and a `u64` sample clock including the exclusive end.

Above `voiced_threshold`, multiply the sine by `amplitude` and add noise scaled by `voiced_noise`. At or below the threshold, emit only noise scaled by `amplitude/unvoiced_divisor`. For output sample `t`, use noise row `(frame_offset*hop + t) % N`. Neither unvoiced frames nor noise wrap reset the phase. Commit the final phases and advanced frame offset together only after successful completion of the F32 `[F*hop,H]` result. Restore both for replay.

### Centered spectrum and waveform

CPU and native CUDA provide two independent `InferenceOps` capabilities on contiguous F32 tensors. Other backends return `Unsupported`. These are complete transforms, not the [streaming codec](#waveform-decoding).

Use `CenteredSpectrumSpec` with even `fft_size` (`N`) from 2 through 1024 and `0 < hop < N`. The bound limits each direct transform to `N*(N/2+1)` sample-bin pairs per frame and the shared plan to 12 KiB. Upload `coefficients()` once as a read-only `[N,3]` tensor. For row `n`, let `a = 2*pi*n/N`; store `[0.5-0.5*cos(a), cos(a), sin(a)]`, rounding each coefficient once from double precision. The first column is the periodic Hann window. Both operations require a separate writable output.

- `centered_spectrum` accepts `[S,1]` with `S > N/2`. Reflect `N/2` samples at both ends without repeating the endpoints. Center a window at every multiple of `hop` from zero through `S` inclusive. Write the unnormalized one-sided DFT with negative sine for the imaginary part. Each of the `1+floor(S/hop)` rows contains `B = N/2+1` real values followed by `B` imaginary values.
- `centered_waveform` takes `[J,2*B]` with `J >= 2`. The halves are **not** Cartesian: use `min(exp(x), magnitude_limit)` from the first half and `sin(y)` radians from the second. Require finite inputs and a finite positive limit. In the real inverse, count DC and Nyquist once using only their real parts, count interior bins twice and divide by `N`. Multiply each frame by the window, overlap-add at the given hop and divide each sample by the sum of squared contributing windows. Trim `N/2` samples from each end to return `[(J-1)*hop,1]` without clipping or a later drain. A zero denominator in the retained region is invalid.

### Signal rows

CPU and native CUDA expose three separate `InferenceOps` capabilities. Each takes nonempty contiguous F32 `[T,C]` input and writes a distinct output of the same shape. Channel vectors are contiguous F32 `[C]`, shared across rows. All epsilons must be finite and positive. Unsupported backends return `Unsupported` without writing the output.

- `signal_rows` applies one `SignalActivation` elementwise. `Tanh` computes `tanh(x)`. `LeakyRelu` multiplies negative values by a finite nonnegative slope. `Mish` computes `x*tanh(softplus(x))`. `GeluTanh` computes `0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x³)))` without changing the exact-erf `gelu` operation. `Snake` uses the signed channel coefficient `a = alpha[c]` directly in `x + sin(a*x)²/(a + epsilon)`.
- `normalize_rows` divides each row by `max(sqrt(sum(x²)), epsilon)`. This is an L2 norm, not an RMS average. Zero rows stay zero.
- `modulate_rows` accepts two `RowModulation` modes. `Normalize` subtracts the row mean and divides by `sqrt(population_variance + epsilon)`, then multiplies by `1 + scale[c]` and adds `shift[c]`. `Residual` uses a full `[T,C]` skip input and returns `skip[t,c] + gate[c]*input[t,c]` without transforming the gate.

### F32 spans and prefix minima

CPU and native CUDA support two independent `InferenceOps` operations on nonempty contiguous F32 tensors. Both fill a separate writable output. Backends without the requested capability return `Unsupported` without writing it.

- `copy_f32_span` copies `elements` consecutive values from `source_offset`, both measured in elements, not bytes. The range must fit the input and fill the entire output. Input and output can each have rank one through four. The copy preserves every bit, including signed zeros and nonfinite values, in storage order.
- `prefix_min_rows` takes matching `[T,C]` tensors and `1 <= rows <= T`. Find each column's minimum over **all** `T` input rows, keeping the first on ties. Write those minima into each of the first `rows` output rows and copy the remaining rows unchanged. A nonfinite value anywhere in a column causes failure or a nonfinite minimum for that column.

### Causal filtering and gated delta updates

CPU and native CUDA expose two F32 operations with separate prior and next state. Start both states at zero. `causal_depthwise_silu` applies each channel's `W` taps oldest first, then SiLU. Keep the last `W-1` **raw** rows, including an empty `[0,C]` history for one tap.

`gated_delta` consumes rows packed as query `[A,K]`, key `[A,K]` and value `[B,V]`. Each query/key pair serves `B/A` consecutive value heads. Divide each query and key by `sqrt(sum(x²) + epsilon)` and divide the query again by `sqrt(K)`. Each value head carries a `[K,V]` matrix. Multiply it by `exp(-exp(log_rate) * softplus(step + step_bias))`, predict the value with the key, then add the outer product of the key and `sigmoid(mix) * (value - prediction)`. Read with the query **after** this correction. Pass only the final matrix and raw history to the next chunk.

### Routed rows

On CPU and native CUDA, `softmax_topk` computes F32 probabilities over all experts for each input row, selects the largest `L` (lower ID wins ties), then renormalizes the selected probabilities. It returns pairs in increasing expert ID order. `indexed_linear` reads only the chosen matrices from an expert-major dense or group-128 NF4 bank. It broadcasts an input row to its routes for expansion or takes one row per route for contraction. `weighted_rows` sums those results in the supplied order.

One zero-initialized F32 `[1]` fault flag covers all routing calls in a submission. Nonfinite routing data or results and invalid expert IDs set it to one. Later successful calls never clear it. The executor checks it asynchronously once before publishing any output or prefix, even when scores are deferred. A failed check leaves the committed prefix unchanged.

### Attention and cache storage

Dense CPU F32 causal attention makes separate passes for the maximum, softmax denominator and weighted sum. One 2 KiB stack buffer per call holds scores for the first 512 visible keys of each query head, starting at the sliding window's left edge. After finding the maximum over all visible keys, the denominator pass replaces those scores with exponentials. Later keys are recomputed on each pass, so longer contexts don't need more score storage. Each head divides by the full denominator and applies each probability to the whole value head in key order.

Dense CUDA attention uses online softmax for head widths of one through five warp strides and up to eight query heads per key/value head. The warp keeps the running sum and output in registers without a score matrix. Long causal rows can use split-K with bounded partials. Eager dispatch and graph topology share the same shape check.

`KvOptions` selects causal attention storage independently of weight formats. `SequenceExecutor`, `SequenceClassifier` and `BundleLoadTask` accept it through `new_with_kv_options`. Existing constructors default to `KvPrecision::F32`. A resident graph shares the policy across opens, not the mutable state. Complete encoders and short convolution are unchanged.

`KvPrecision::Int8G64` requires CPU, native Metal or CUDA for causal attention and a head dimension divisible by 64. Each 64-token page stores K and V separately with signed codes and one F16 scale per 64 values per head and row. Attention reads these lossy values directly, accumulating in F32. Each group costs 66 bytes instead of 256 before page padding, allocation granularity and tables. Short contexts can cost more than dense storage.

Packed snapshots, forks and shared prefills pin visible rows. Forking doesn't allocate a second KV store. The first writer can append in unoccupied space. On a conflicting write, full attention shares complete 64-row pages and copies only the partial tail, including codes and scales, once for the layer group. At 128 rows there's no copy. At 130 rows the conflicting writer copies two rows into its private page. A restore can't overwrite a page another branch still reads, even if an intermediate branch has closed. Sliding attention instead copies at most `window - 1` visible rows into a private ring.

CPU and Metal grow storage by page. Metal and CUDA use device address tables, so attention reads shared pages and private suffixes without reassembling history. With compatible driver support, CUDA reserves virtual addresses for private capacity and maps 2 MiB chunks on demand. A borrowed page pins backing through the end of the chunk containing its last byte. Without that support, the original static allocation covers the slot's capacity on first use. A branch allocates private runs as needed, but a shared page keeps its entire original static allocation live. Both paths check `free_vram_reserve_bytes` (default 384 MiB) in addition to allocation and aggregate device limits.

With `CudaOptions::decode_graph` enabled, an owned, unmasked one-token greedy append can replay with a writable `Int8G64` virtual memory mapping. A branch with only imported history takes its first private step eagerly. Once the private suffix has initialized rows, including a copied partial tail, its stable page table permits capture and replay just like the original mapping. Each launch rechecks write protection: a nested fork can make a previously writable position read-only. Attempts to overwrite protected rows fail before launch, even on a graph cache hit.

A sliding-window wrap alone doesn't require a new graph; growth of the physical mapping does. F32 copy-on-write pages, shared cache pools and static packed allocations, including static branches, use eager attention. See [CUDA qualification](procedure.md#optional-cuda-projections-and-graph-replay) for the separate replay and fallback comparisons.

`SequenceExecutionOptions` sets `lut2_mode` (`SequenceLut2Mode`) and `max_lut2_bytes` (64 MiB by default). `Off` keeps canonical ternary codes only. `DownOnly` admits eligible FFN down projections. `Auto` (default) also admits matched gate/up pairs together, prioritizing down projections. Only a supporting backend can build these extra streams. A capability or duplicate-storage limit can leave roles on canonical execution; other backend failures propagate. Changing mode later only selects streams already admitted. Raw and LUT2 buffers aren't interchangeable.

Packed gate/up and K/V pairs need matching formats for paired dispatch. Mixed pairs use independent operations. At 96 or more FFN rows, compatible packed projections can fuse SwiGLU into the pair producer. Last-position-only scoring can prune the final FFN to one row; requests for all hidden rows and complete encoders cannot. See the [historical FFN measurements](ffn-prefill-experiments.md) for the crossover, not a universal speed claim.

CUDA `sm_86` also fuses the activation at exactly 32 and 64 FFN rows during ordinary causal execution, so each down-projection tile reads an already activated row. This requires a standard sequence without a classifier, three signed group-128 INT8 matrices in every FFN and both packed operations. Paired stages must also qualify together for the larger token groups. Activation-quantized prefill, verification, biased branches and other short row counts keep their existing paths. A short context doesn't require extra backend operations.

Backends own their dispatch and synchronization. WGPU uses WGSL and asynchronous readback, including single-pass online-softmax encoder attention. Native Metal uses independent MSL pipelines and an Objective-C bridge. Linux CUDA dynamically loads the driver, NVRTC and cuBLAS; specialized warp attention for head dimensions 32, 64, 96 and 128 isn't a schema restriction. `WgpuOptions` controls diagnostics and optional NF4 staging precision. Research kernels require explicit opt-in. No host silently substitutes a different device.

Use `resource_report().cache_bytes` for live cache usage. Don't sum `KvStats.payload_bytes` across slots: each slot includes its shared pages. Physical backing, padding and address tables count once per allocation until the last reference and outstanding submission retire. Unmapped virtual addresses don't count. A restore can release a private tail without lowering the historical peak. See the [packed branch checks](procedure.md#packed-branch-storage) and the [evaluation host's snapshot benchmark](../crates/evaluation-host/README.md).

Every buffer belongs to one backend instance and generation. Stale or foreign values reject. Abandoned work keeps storage charged until confirmed completion; an unconfirmed backend failure can quarantine the context. `resident_bytes()` counts distinct weight storage, admitted repacks and immutable device constants, not source bytes. The predictor's unit RMS gain counts once per resident graph, not once per session or frame. It isn't a learned parameter. Backend resource reports also cover live caches, scratch and retained work. WebGPU includes physical padding, pools, staging and uniform storage. `peak_accounted_bytes` isn't process RSS, driver memory or a measure of CPU mathematical temporaries.

CPU finiteness checks reject both infinities and all NaNs, including in a partial final block. A rectangular copy checks the entire source and destination before writing, not just the selected rows and columns.

Dense CPU F32 projections share each input value across eight independent output columns and compute remaining columns individually. Each dot product starts at positive zero and accumulates in input order with separate multiplication and addition. Eager execution writes only the row-major prefix before the first nonfinite result. Verification records the affected row, zeros only the failing cells and continues.

CUDA can keep one pinned host buffer per device for F32 readback. A successful read can return it to the scratch pool only after the event has retired and the reader has copied the result. While in use, pending bytes cover the full pinned capacity and the requested result. While idle, the pin counts as evictable scratch. Dropping the last live weight releases any idle pin, even if failed uploads still carry a weight charge. Reads already in flight can still return their results, but won't recache their pins after that drop. A smaller read that can't afford the cached capacity can still request an exact-size buffer. Graph control uploads always use private storage.

Callers can reuse borrowed host bytes as soon as a CUDA upload returns, including page-locked memory. The copy waits for earlier writes to the destination on the backend stream. A pageable transfer can finish on the device after the call, but later work on the backend stream waits for it. A failed upload whose device write can't be confirmed isn't reused and stays charged until the context is destroyed.

CUDA dense F32 GEMV assigns adjacent blocks to different tokens using the same 16 weight rows. Each block owns a distinct slice of the output. This allows cache reuse across tokens without changing the dot product order or requiring synchronization between blocks. Single-token calls use the row tile directly.

CUDA F16 and BF16 projections widen weights in registers or shared memory. Inputs, outputs and accumulation stay F32, without rounding activations to half precision or TF32. Short batches use the same row tiles, block order and warp reductions as promoted F32 GEMV. Small or unaligned widths retain their sequential dot-product order. Ordinary batches of eight or more rows use tiled F32 GEMM. Small grids split the reduction across four warps per block; this can change low score bits relative to cuBLAS. Dependent verification retains one-row arithmetic. Both embedding gather paths read the two-byte tables directly and preserve NaN poisoning for invalid IDs. An eager single host-supplied row id gathers directly from F32 or native 16-bit tables without a selector tensor, while device selectors, multi-row gathers and graph capture retain the selector path. No second weight copy is kept.

### Opt-in signed INT8 vocabulary heads

`BitplaneHeadPolicy::Disabled` is the default. To opt in, set `BitplaneHeadPolicy::Auto { expected_rows: 8 }` for a workload that projects eight rows together. Count the **rows entering the greedy head**, not prompt length, context capacity or generation steps. Ordinary sequence prefill and decode score only the last position. Use `expected_rows: 1` or leave the policy disabled for that workload. Both keep canonical INT8 and use standard packed matrix-vector multiplication and reduction without splitting or screening.

Pass the policy to `BundleLoadTask::new_with_bitplane_head(backend, source, options, policy)` or `ModelWeightLoadTask::begin_with_bitplane_head(request, policy)`. For a standalone matrix, use `PreparedInt8Head::upload(backend, vocab, width, codes, scales, policy)` with signed two's-complement bytes and the original decoded F32 group scales. `spec()` returns `None` for canonical storage. For direct batched selection on a loaded sequence model, `SequenceExecutor::prepared_head()` borrows the split weights, if present, for `InferenceOps::bitplane_argmax` on the same backend. Supply normalized device rows and manage completion as for other backend calls.

`Auto` selects split storage only for **4 through 16 expected rows on CUDA** (`sm_80+`) or **8 through 16 on Metal** (Metal 3). Only signed group-128 INT8 vocabulary outputs with 16,384 through 16,777,216 entries and a positive width divisible by 256 qualify, including tied embeddings and mixed models. Other batches, shapes and devices retain canonical storage. Invalid weights and allocation failures aren't permission to switch formats.

The representation is fixed at upload. A canonical head stays canonical even for later wide batches. A split head screens actual batches in the device's range using high bits, then checks contenders with native packed arithmetic. Unsafe bounds require exact evaluation, not exclusion. Tile diagnostics are available only for screened batches. Outside the range, including single-row sequence calls sharing a split head, the backend projects the full vocabulary from the split weights and runs ordinary argmax. That fallback can be slower than canonical INT8. It doesn't keep a second weight copy.

Use `BundleLoadTask::new_with_kv_and_bitplane_head(backend, source, options, kv, policy)` to choose both policies. Split vocabulary heads use ordinary device steps, not CUDA graph replay. Graph recording also excludes attention caches whose page addresses can change, including F32 copy-on-write pages. A split head doesn't prevent suffix verification when the cache supports it. Verification projects each normalized row in one-token reduction order, not with a wide matrix kernel or screened selection. Committing a shorter prefix keeps the exact scores for the last accepted input.

The optional shared allow mask uses one bit per vocabulary entry, least significant bit first. Blocked entries can't win or poison the result. An all-zero mask or a nonfinite allowed logit yields a NaN token marker; ties choose the lowest allowed index. Full scores, probabilities and top-k still require all logits. With a split head, a greedy prefix retains its normalized row rather than temporary logits and projects it again if scores are requested. Tied embedding lookup uses the same weights without another table.

For vocabulary size `V` and width `K`, both layouts use `V*K` code bytes. Canonical scales take `4*V*K/128` bytes. Split storage adds `32*V` bytes for bounds and uses `2*V*K/128` scale bytes only if every scale round-trips exactly through F16, otherwise `4*V*K/128`. Storage can increase, especially at smaller widths. At `V=128000`, `K=2048` with losslessly compacted scales both heads use 270,336,000 bytes before transient storage.

To compare completed native calls, set `DEVICE=metal` on macOS or `DEVICE=cuda:0` on Linux and `Q` to a directory outside Git. Use the same idle device and power settings for both orders.

```sh
cargo +1.89.0 build --locked --release -p minifield-executor-core --example bitplane_head
for t in 1 4 8; do
  for order in ab ba; do
    "${CARGO_TARGET_DIR:-target}/release/examples/bitplane_head" --backend "$DEVICE" --vocab 128000 --width 2048 --tokens "$t" --warmups 5 --cycles 15 --order "$order" > "$Q/head-$DEVICE-$t-$order.json"
  done
done
```

Each warmed sample times the full head call through a completed device fence. Both arms then read and validate every token before starting another call. `inclusive_samples_us` includes that readback, including host staging, and `readback_us` reports its contribution. Cold and warmup totals include readback.

A is Disabled and B is Auto with `expected_rows` set to `--tokens`. Each JSON record covers broad signed and separated correlated inputs. A failed comparison exits nonzero. Require exact winners, the intended dispatches and no resident or peak regression. For screened batches require pruning on the separated input and a median improvement larger than the combined median absolute deviations in both orders. For narrower batches require the same canonical projection and reduction in both arms. Those timings don't measure the fallback on an already split head and aren't a speedup claim. Logical byte counts aren't measured memory bandwidth. Backend peaks include scratch pools, not driver memory or process RSS. Collect a separate native allocation trace for physical high-water evidence; a null physical peak isn't a passing measurement.

## Host and conversion boundaries

[Text tokenization](../crates/text-tokenizer/README.md) accepts an ordered Unicode Split, ByteLevel, BPE and a BOS-only template, not arbitrary tokenizer JSON. IDs are contiguous from zero and below 64,402 in this profile. BOS ID 1 is inserted only on request. An unmapped generated ID fails decoding; a wider model head doesn't extend tokenizer coverage. Machine-only [CLI](../crates/infer-cli/README.md) paths require no tokenizer.

[Offline conversion](../tools/converters/README.md) is a narrower Python tool, not a general importer for every runtime graph. Structural `convert` copies supported canonical dense F32/BF16 sequence assets unchanged. `quantize` explicitly changes matrix values and records the algorithm and provenance. Protected classifier and pointer preparation has separate precision rules. These commands don't automatically convert GGUF, arbitrary attention variants or composed audio graphs. The converter manifest describes inference assets, not a product release. Synthetic cross-language checks compare exact encodings and actual Rust CPU predictions; see the [qualification procedure](procedure.md).
