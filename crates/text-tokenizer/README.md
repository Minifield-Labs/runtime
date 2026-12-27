# `minifield-text-tokenizer`

This crate implements a byte-level BPE tokenizer in Rust. It is a
backend-neutral library: callers supply tokenizer JSON bytes and text, while
this crate performs no filesystem, network, model, generation, prompt, or tool
execution work.

`Tokenizer::from_json_bytes` admits only the declared profile: a `null`
normalizer or a `Sequence` of literal `Replace` rules (nonempty string patterns,
applied in order), the ordered Unicode-aware Split expression followed by
`ByteLevel`, BPE with no
dropout, unknown-token, byte-fallback, or merge-ignore mode, and the BOS-only
template. It validates vocabulary IDs, merge definitions, added-token IDs and
content, then encodes ordinary text and exact added-token substrings. BOS ID 1
is emitted only through `EncodeOptions { add_special_tokens: true }`; no EOS is
inserted. The post-processor's `ByteLevel` step accepts either value of
`add_prefix_space` with `trim_offsets: false`.

`encode` normalizes the whole input before matching added tokens and running
BPE. `Tokenizer::normalize` returns the normalized text and its source map;
`encode_with_normalization` returns IDs and the map together.
`Normalized::original_span` maps half-open normalized byte ranges back to
original bytes. Every byte produced by a replacement covers the full replaced
span, even when several tokens share that span. Each intermediate string must
fit `max_input_bytes`. Across all rules, scans may total at most 64 MiB per call.

The model head has 65,536 scores. IDs 64,402 through 65,535 intentionally have
no tokenizer mapping. `decode` and `token_bytes` return `UnmappedToken` for
those IDs rather than silently dropping them. `StreamingDecoder` buffers an
incomplete UTF-8 scalar across token chunks and returns an error if final bytes
are invalid. `skip_special_tokens` skips only definitions marked `special`; the
six non-special added tokens remain visible.

The default resource limits reject oversized assets, input, pretokenized
pieces, output ID sequences, BPE rank-lookups, and added-token matching. The
simple merger charges each adjacent rank lookup across the entire `encode`
call against `max_merge_steps`. Added-token matching charges every attempted
trie byte edge, including failed edges, against `max_added_token_steps` across
the same call. Both work limits default to 16,777,216 steps and return their
specific work-limit error before doing work beyond the budget.

Run the self-contained suite with:

```text
cargo +1.89.0 test -p minifield-text-tokenizer --locked
cargo +1.89.0 clippy -p minifield-text-tokenizer --all-targets --locked -- -D warnings
```
