# `minifield-text-generation`

This crate provides portable, bounded greedy plaintext generation over a caller-provided
`TokenExecutor` and `Tokenizer`. It has no filesystem, network, prompt-template, tool, routing,
or model-loading policy.

`generate` uses the executor's greedy sample from the complete admitted vocabulary. The
executor rejects non-finite logits and breaks maximum ties by lowest ID. The model's
`vocab_size` isn't the number of IDs mapped by the [BPE tokenizer](../text-tokenizer/README.md).
An unmapped output ID is a decoding error, not a token to skip.

`GenerationRequest` specifies BOS insertion, special-token rendering, explicit stop IDs,
context capacity and output budget. Only completed prefixes can yield candidates. The last
output token needs no extra append. `generate_task` exposes the same loop as a pollable
Rust future; hosts yield on pending work, deliver token events and supply cancellation.

`choose` performs typed binary-criterion choice scoring over a `TokenChoiceExecutor`. A shared
`base_prompt` is prefilled once in a single multi-token pass with `prefill_choice_base`, then each
named criterion's `tail` is evaluated serially: `append_choice_logits` branches the immutable base,
appends the short tail, and reads back only its true/false selector logits (no generated tokens, no
published branch prefix, no full-vocabulary readback). `prepare_choice` tokenizes the base and
criteria up front, requiring every tail and selector to be a compositional continuation, and
`finish_choice` softmaxes each criterion's true-minus-false evidence so async hosts can pump the
completions themselves.

Run the compact checks with:

```text
cargo +1.89.0 test -p minifield-text-generation --locked
cargo +1.89.0 clippy -p minifield-text-generation --all-targets --locked -- -D warnings
cargo +1.89.0 check -p minifield-text-generation --target wasm32-unknown-unknown --locked
```

The crate compiles for WASM but does not supply a browser executor or browser smoke harness.

## Token generation with suffix verification

Pass the complete prompt IDs, context and output limits, explicit stop IDs and
`Sampling` policy in `VerifiedRequest`. Set `draft` to `None` for ordinary
single-token decoding or `Some(SuffixDraftConfig { .. })` to propose up to
15 draft tokens alongside one pending token. A proposal limit of zero still
uses verification with one input row. The caller supplies the random stream;
a seed starts a new stream and an omitted seed continues it.

With `int8_g64` causal attention, a later speculative row can't report
errors independently. Generation therefore validates the draft settings
but uses ordinary single-token appends, without building an index or
counting verification rounds. Direct batched verification is unsupported
in this mode. The KV precision doesn't change.

For short repeating patterns, the drafter can extend a partial copy using
an older occurrence that agrees with the available tokens and fills the
requested width. It considers at most eight matches. With consensus enabled,
all matching continuations must agree, including older ones, and the shortest
continuation caps the copy.

`generate_verified` and `generate_verified_task` prefill the entire prompt.
`generate_verified_with_state` also exposes committed rounds and the final
prefix. For measurements starting **before** the first output decision,
use `generate_verified_from_pending` for both ordinary and verified runs.
Still pass the entire prompt. `Prefilled` then marks completion through the
penultimate prompt token, or an empty prefix for a single-token prompt.
The first decode pass consumes that final prompt token, without emitting it.
Changing this boundary can change prefill arithmetic, so compare like boundaries.

A positive output budget needs a nonempty prompt. Zero output does no model
work. Each selection must fit both the caller's context and the executor's
capacity. At the output limit the last emitted ID is pending: append it once
to the returned prefix to continue. An explicit stop isn't emitted, and its
prefix already includes every emitted ID.

## Schema-constrained verification

Schema-masked verification is an opt-in extension of `minifield-json-grammar`
behind its `verification` feature. It uses the existing public executor and
generation request/result types without changing this crate's ordinary
suffix, sampling, or dependency policy. See the
[`spec` module](../json-grammar/src/spec.rs) for `SchemaGrammar`-masked greedy
generation, `refine_drafts`, and the bounded exact 3/8 `SuffixDrafter`.
Schema mode rejects consensus and decimal suffix options, requires greedy
sampling and a valid proposal limit/history capacity, and never emits stop
tokens or advances the grammar for rejected rows. Run its CPU example with:

```sh
cargo +1.89.0 run --locked --release -p minifield-json-grammar \
  --features verification --example schema_decode -- --warmups 2 --cycles 6
```

## Qualifying suffix verification

Use the release example to check a real backend against its own serial decode.
It builds synthetic weights in memory. Set `D` to `cpu`, `metal` on macOS,
`cuda:0` on Linux, or `wgpu` with a hardware adapter. Set `MINIFIELD_REVISION`
to the source revision when building. An unavailable device is an error.

```sh
cargo +1.89.0 build --locked --release -p minifield-text-generation --example suffix_decode
EX="${CARGO_TARGET_DIR:-target}/release/examples/suffix_decode"
"$EX" --backend "$D" --check
"$EX" --backend "$D" --warmups 2 --cycles 7 --max-draft 15
```

The second command pairs whole requests with and without drafting. Compare the
same workload's raw `pairs`, including prefill. The repeated JSON records,
divergent prompt and seeded samples measure different acceptance rates. The
resource peak includes earlier work and WebGPU pools; don't use it to compare
isolated memory peaks.

Measure dispatch changes separately. Choose `CASE` from `metal_dense`,
`metal_packed`, `cuda_dense`, `cuda_packed`, `cuda_split`, `wgpu_dense`,
`wgpu_nf4` or `wgpu_conv`, matching `D`.

```sh
MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test --locked --release -p minifield-text-generation \
  --test verified_devices "$CASE" -- --ignored --exact --nocapture --test-threads=1
"$EX" --backend "$D" --operation "$CASE" --warmups 2 --cycles 7
```

Repeat the test with `metal_verified_rows`, `cuda_verified_rows` or
`wgpu_verified_rows` for full-device parity. Save stdout outside Git. Require
a nonzero test count, exact outputs and actual launch counts. For each changed
shape, format and mode, compare synchronized paired latency, excluding warmups.
A win needs lower median cost and a majority of faster pairs beyond noise.
Remeasure inconclusive results. Single-row and unchanged dispatches are controls.