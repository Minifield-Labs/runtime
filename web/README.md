# Browser WebGPU harness

The browser harness loads a local sequence bundle and runs generation, classification, or pointer prediction in Rust/WASM on WebGPU. JavaScript supplies the assets and receives results. Model quality depends on the supplied weights.

## Build and run

```sh
npm ci
cargo install wasm-bindgen-cli --version 0.2.127 --locked
npm run build:web
python3 -m http.server 8642 --bind 127.0.0.1
```

The CLI version must match `web/Cargo.toml`. The build reads
`wasm32-unknown-unknown/release/minifield_web_demo.wasm` under `CARGO_TARGET_DIR`
(default `target/`; relative paths start at the runtime root). It replaces the
generated `web/pkg/` only after compiling and bundling successfully.
Deploy `minifield_web_demo.js` and `minifield_web_demo_bg.wasm` together. The JavaScript
includes telemetry and has no external module imports. For blob URL imports in a
Worker, pass WASM bytes to `init({ module_or_path: bytes })`. TypeScript definitions
and `assets.json` are optional build metadata.

Put a local bundle at `models/demo/`, or open `http://localhost:8642/web/index.html?bundle=../models/your-model`. The bundle contains `config.json`, `model.safetensors`, and `tokenizer/tokenizer.json`. Serve only a directory whose contents you're willing to expose locally.

The page is a development harness. Product UI, application authorization, and tool execution belong to the host application.

## Actual browser qualification

```sh
scripts/check.sh browser --bundle /absolute/bundle --prompts /absolute/prompts.json --classes 8 --expected /absolute/native-result.json --out /absolute/browser-result.json
```

This command builds the WASM package, then launches installed Chrome with an isolated temporary profile. Use `--chrome /absolute/executable` or `CHROME_BIN` to select the browser. Node.js 22+ and the matching wasm-bindgen CLI are required. No browser download or existing user profile is used.

Prompts are a nonempty JSON array of nonempty strings. `--expected` accepts a native qualification result, native classifier JSON result, or hash-bound expected-logit fixture. The weight, config, tokenizer, and prompt hashes and class count must match. Omitting expected evidence checks full/cached parity and recovery only.

The check verifies all ten callable exports and their public methods, then runs actual WebGPU inference, full and cached classification, 64 concurrent scheduler yields, empty-input rejection, and successful inference afterward. It requires finite outputs, matching argmax, and the declared tolerances. It records browser/adapter identity, WASM/asset hashes, source revision/dirty status, timing samples, and comparison results. A deadline or absent adapter fails the command.

Compilation uses `scripts/check.sh wasm`. JavaScript helper checks use `npm test`. Neither command establishes browser inference support.

The runner uses official [Chrome headless](https://developer.chrome.com/docs/automation-and-testing/headless) and [DevTools Runtime](https://chromedevtools.github.io/devtools-protocol/tot/Runtime/) interfaces.

### Synthetic native and browser comparison

From the runtime root, with the build prerequisites above, uv, and a hardware GPU,
create a fresh scratch directory. The repeated prompts exercise a cached base and
one-token tails. Use the same unmodified classifier assets and prompts for both runs.

```sh
Q=$(mktemp -d)
Q=$(cd "$Q" && pwd -P)
(cd tools/converters && uv run --locked minifield-convert fixture "$Q/classifier" --classes 8)
printf '%s\n' '["aaaaaaaaaaaaaaaaaaaax","aaaaaaaaaaaaaaaaaaaax","aaaaaaaaaaaaaaaaaaaab"]' > "$Q/prompts.json"
cargo +1.89.0 build --release --locked -p minifield-web-demo --example classify
"${CARGO_TARGET_DIR:-target}/release/examples/classify" "$Q/classifier" "$Q/prompts.json" \
  --classes 8 --context 512 --lut2 raw --prefix false > "$Q/native.json"
```

For generation, create a separate temporary bundle with single-token selectors,
composable tails and bytes for the assistant grammar. The default converter
tokenizer merges `a` and `b`, so it won't exercise these choices. Tied zero
embeddings give a deterministic greedy tie, not a measure of model quality.

```sh
uv run --locked --project tools/converters python - "$Q/lm" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file, save_file
from minifield_converters.fixture import fixture_tokenizer

root = Path(sys.argv[1])
(root / "tokenizer").mkdir(parents=True)
assets = Path("crates/executor-core/tests/fixtures")
config = json.loads((assets / "synthetic-hybrid-001-config.json").read_text())
config["vocab_size"] = 65536
(root / "config.json").write_text(json.dumps(config))
weights = load_file(str(assets / "synthetic-hybrid-001-weights.safetensors"))
weights["model.embed_tokens.weight"] = np.zeros(
    (config["vocab_size"], config["hidden_size"]), dtype=np.float32
)
save_file(weights, str(root / "model.safetensors"), metadata={"format": "pt"})
tok = fixture_tokenizer()
symbols = ["a", "<|startoftext|>", "b", "x", "true", "false", "c", "<extra>"]
for byte in range(128):
    symbol = chr(byte if 33 <= byte <= 126 else 256 + min(byte, 33))
    if symbol not in symbols:
        symbols.append(symbol)
tok["model"].update(vocab={s: i for i, s in enumerate(symbols)}, merges=[])
for i in (4, 5, 7):
    tok["added_tokens"].append(dict(tok["added_tokens"][0], id=i, content=symbols[i], special=i == 7))
(root / "tokenizer/tokenizer.json").write_text(json.dumps(tok))
PY
scripts/check.sh browser --bundle "$Q/classifier" --generation-bundle "$Q/lm" \
  --prompts "$Q/prompts.json" --classes 8 --expected "$Q/native.json" \
  --out "$Q/browser.json" --module blob
```

Require `passed: true` and `nativeComparison: true` in the report. The generation
bundle adds checks for streamed fragments, choice scoring, warmed constrained
generation, zero output budget, and content-free telemetry delivered to the
runner's local sink. Save the evidence outside Git and remove the scratch assets.
A classifier-only run doesn't qualify generation.

## Binding behavior

Generation and classifier calls report a content-free terminal record. Configure origin/environment or
disable delivery with `configure_telemetry`; flush before terminating a Worker with
`flush_telemetry`. See [runtime telemetry](../docs/runtime-telemetry.md) for the complete record
and deployment settings. Build with `npm run build:web` and distribute the paired
JavaScript and WASM files from `web/pkg/`.

- Async backend creation and cooperative completion polling keep the browser event loop active. `__minifieldYield` uses a queued MessageChannel scheduler; every concurrent waiter resolves.
- Each loader opens one session for repeated calls. Call `free()` on the returned object once its operations have finished.
- `load` returns a `WebDemo`. `generate` runs bounded greedy inference with incremental token callbacks. Generation adds the tokenizer's BOS and stops at the configured `eos_token_id` if present.
- `warm_tools` caches the system prefix. `generate_json` applies grammar masks over the model vocabulary to on-device argmax. Grammar validity and registered tool names don't establish application authorization or complete JSON Schema validation.
- `choose` prefills shared context once and scores criterion tails serially, reading only selector logits.
- `load_classifier` returns a `WebClassifier` with an explicit dense head `[classes, hidden]`. Prompts use the caller's exact template without an added BOS.
- `classify` starts fresh state. `classify_cached` reuses a shared prefix when possible, with independent class width and input vocabulary. Callers own prompts, action masks, and application state.
- `load_tokenizer(bytes)` returns a `WebTokenizer` without loading weights or opening a GPU device. Use it to lay out requests before loading a model.

### Pointer requests

`load_pointer_encoder(config, weights, tokenizer, maxTokens?)` returns a `WebPointerEncoder` for a bidirectional bundle with `use_cache: false` and `pointer_head` declaring `format: "minifield.joint-pointer/1"` and `projection_dim`. The joint token limit defaults to 2048. Set `maxTokens` to an integer from 1 through 8192; a shorter model context takes precedence. Longer sequences cost GPU memory and time.

Both objects expose `tokenize(text, bos)`, returning `ids` and half-open UTF-8 byte `offsets` into the original text. An inserted BOS has offset `[0,0]`. Tokens from a literal replacement can share a source span. Byte offsets aren't JavaScript string indices.

`predict(JSON)` accepts `token_ids`, optional `segment_ids`, and 1–32 explicit pointer questions, then returns scores and decoded answers. The JSON byte limit is 256 times the effective joint token limit, with a minimum of 131,072 bytes so short contexts can still carry all 32 questions. Hosts own wording, joint layouts, and conversion from source-relative token spans to source characters. Pointer calls don't emit telemetry.

## Native bundle evidence

Use [tools/qualification](../tools/qualification/README.md) for repeated native measurements. The native example emits one structured JSON result with asset hashes, token IDs, logits, timings, dispatch counts, policy, and adapter details.

```sh
cargo run --release --locked -p minifield-web-demo --example classify -- /absolute/bundle /absolute/prompts.json --classes 8 --lut2 auto --prefix true
```

The default tokenizer path is `tokenizer/tokenizer.json`. Legacy bundles require an explicit `--tokenizer` path. Native results complement the browser check.
