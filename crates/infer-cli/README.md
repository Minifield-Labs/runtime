# `minifield-infer`

Run one prediction on a local model. The command reads stdin through EOF, writes only the
completed prediction to stdout, and flushes it. Input, model, limit and inference errors exit
nonzero with a diagnostic on stderr and no prediction bytes. The host adds no chat template,
policy or trailing newline.

```sh
printf 'Hello' | cargo +1.89.0 run --locked -p minifield-infer -- \
  --model-dir /absolute/model --bos true --max-output-tokens 12 --max-context-tokens 64

printf '[1,3,4]' | minifield-infer --gguf /absolute/model.gguf --input tokens --output logits
printf '[1,3,4]' | minifield-infer --model-dir /absolute/classifier --input tokens --output classes
printf '[[0,3],[1,2],[2,0]]' | minifield-infer --model-dir /absolute/codec \
  --input codes --output wav > speech.wav
```

## Model and device

Select exactly one source: `--model-dir DIR` containing `config.json` and `model.safetensors`,
or `--gguf FILE` for a GGUF v3 bundle. Only GGUF accepts `--repack-int8 true|false` (default
`false`), enabling native INT8 repacking for compatible quantized matrices. If either endpoint
is text, provide `tokenizer/tokenizer.json` in `DIR` or beside the primary GGUF. Numeric input to
scores or audio never reads a tokenizer. The bundle's declared capabilities determine whether
the requested input and output can be paired.

For a split bundle, pass the sequence weights as `--gguf FILE` and the media weights as
`--companion FILE`. Add `--companion-config FILE` only with a companion to supply missing
[media settings](../../docs/architecture.md) as JSON. Conflicting declarations fail.
The CLI never searches for a companion or a supplement. Both GGUF files use the same
backend, repack setting and limits.

```sh
minifield-infer --gguf "$PRIMARY" --companion "$MEDIA" --companion-config "$CONFIG" \
  --max-asset-bytes "$ASSET_LIMIT" --max-runtime-bytes "$RUNTIME_LIMIT" \
  --input mel --output logits < features.json
```

Use `--input tokens --output logits` for token IDs or `--input codes --output wav` for
code frames on the same bundle when those endpoints are declared.

`--backend cpu|cuda|cuda:N` defaults to CPU. `cuda` selects ordinal 0. CUDA requires Linux,
a supported device and driver, and a feature-enabled build:

```sh
cargo +1.89.0 build --locked --release -p minifield-infer --features cuda
```

An unavailable backend or invalid ordinal fails rather than falling back to CPU.

CUDA builds can persist compiled PTX across processes. Caching is off by default. Add
`--kernel-cache DIR` and optionally `--kernel-cache-max-mb N` (positive whole MiB, default 64).
Use a trusted local directory you own (mode `0700`, no symlinks): compiled code isn't authenticated.
CPU ignores the cache. Incompatible entries and entries unused for more than seven days are
removed. Under pressure the cache evicts toward half the cap and skips writes that can't fit.
Cache failures fall back to live compilation. To [clear the cache](../../README.md#native-kernel-disk-cache)
without reading stdin or sending telemetry, run `minifield-infer --clear-kernel-cache DIR` alone.

## Input and output

`--input text|tokens|mel|mel-tokens|codes` and `--output text|tokens|logits|classes|pcm|wav` both default to
`text`. Text input is strict UTF-8 with whitespace preserved. Numeric input is exactly one
nonempty JSON array, with no surrounding object:

- `tokens`: `[id, ...]`, unsigned IDs in the model vocabulary.
- `mel`: `[[feature, ...], ...]`, one time-ordered row of finite numbers per frame, with the
  declared mel width. Supply model features, not waveform samples.
- `mel-tokens` takes a pair `[frames, ids]`. For example, `[[[0.2, 0.3], [0.1, 0.4]], [1, 4]]`
  supplies two frames of width two, followed by a two-token decoder prompt. Both arrays
  must be nonempty. This is equivalent to sequential mel and token prefills on one session.
- `codes`: `[[index, ...], ...]`, one time-ordered row of unsigned indices per frame, one per
  codebook in book order, each below the codec's codebook size. Choose `pcm` or `wav`.

`--output tokens` writes a JSON array of newly generated greedy IDs, including any emitted
EOS. When both sides are numeric the host handles the tokenizer. Set `--max-output-tokens`
for the desired generation bound.

`text` uses greedy generation, stops on the configured EOS if present and skips special
tokens during UTF-8 decoding. `logits` and `classes` return one flat JSON array of raw
last-position vocabulary or classifier scores, not probabilities. Neither operation samples
or appends a token. `pcm` emits signed 16-bit little-endian mono samples at the model's sample
rate. `wav` wraps those same bytes in a RIFF/WAVE header. Code input drains every frame,
including the final overlap tail. Audio from text, tokens or mel requires a predictor and codec.

## Limits

For text to text specify all of `--bos true|false`, `--max-output-tokens N` and
`--max-context-tokens N`. Otherwise BOS defaults to false, the generated step limit to 1 and
context to 512 positions. BOS insertion is only valid on text input. The admitted context is
the smaller of the host limit and the model's declared context. The output limit counts
text tokens or predicted audio frames; zero requests no generation. It does not truncate
one-shot scores or directly supplied code frames.

`--max-prompt-bytes N` bounds stdin (default 4 MiB). `--max-asset-bytes N` bounds the weights
or the combined GGUF inputs (default 512 MiB), including headers, embedded tokenizer metadata
and any companion JSON. That JSON is also limited to 1 MiB. For larger bundles, raise both
the asset and runtime limits, allowing for expanded weights, caches and working storage.
`--max-runtime-bytes N` bounds backend allocations and prediction storage (2 GiB) and must
be at least the asset limit. Separate `config.json` and `tokenizer.json` files are limited
to 1 MiB and 8 MiB respectively. Limits are unsigned decimal integers; only the generated
step limit may be zero. Options may not be repeated.

Model loading and inference use bounded polling. If a device stalls during plaintext
generation, the command cancels the pending operation and fails without writing partial text.

## Library and telemetry

`run_with_io` performs no networking. `run_with_reporter` also supplies one content-free
terminal inference record to the caller. Both return `Prediction` with text and token IDs,
raw scores, or samples and sample rate. The binary makes a best-effort report after output
handling. Set `MINIFIELD_TELEMETRY=0` to disable delivery. See
[runtime telemetry](../../docs/runtime-telemetry.md) for configuration and fields.

Library callers can pass a typed `KernelCacheConfig` to `run_with_reporter_and_kernel_cache`.
The original entry points leave disk caching disabled.

Run the self-contained checks with `cargo +1.89.0 test --locked -p minifield-infer`.
On a Linux CUDA host, also run:

```sh
cargo +1.89.0 test --locked -p minifield-infer --features cuda --test prediction -- \
  --ignored --exact cuda_classifier_matches_cpu
```
