# Ternary packed format v1

Created September 18, 2026. Status: v1 contract.
Format identifier: `minifield.ternary.v1`.

This is the byte contract between a weight producer and the runtime loader,
operations and kernels. Changes to the stored representation require a new
format version. Backend-private repacks don't change this format.

## Example tensor inventory

Consider a single `model.safetensors` with 132 BF16 source tensors,
229,693,184 parameters, a 65,536-row vocabulary and a tied LM head. These
dimensions illustrate the encoding, not an admission requirement. The
[sequence config and inventory](architecture.md) determine the actual roles.

Packed (ternary codes + scales):

| Tensor pattern | Shape | Rows N | K |
| --- | --- | --- | --- |
| `model.embed_tokens.weight` | [65536, 1024] | 65536 | 1024 |
| `model.layers.N.self_attn.q_proj.weight` | [1024, 1024] | 1024 | 1024 |
| `model.layers.N.self_attn.k_proj.weight` | [512, 1024] | 512 | 1024 |
| `model.layers.N.self_attn.v_proj.weight` | [512, 1024] | 512 | 1024 |
| `model.layers.N.self_attn.out_proj.weight` | [1024, 1024] | 1024 | 1024 |
| `model.layers.N.conv.in_proj.weight` | [3072, 1024] | 3072 | 1024 |
| `model.layers.N.conv.out_proj.weight` | [1024, 1024] | 1024 | 1024 |
| `model.layers.N.feed_forward.w1.weight` | [2560, 1024] | 2560 | 1024 |
| `model.layers.N.feed_forward.w2.weight` | [1024, 2560] | 1024 | 2560 |
| `model.layers.N.feed_forward.w3.weight` | [2560, 1024] | 2560 | 1024 |

Dense (unchanged, BF16 or F32 as produced):

| Tensor pattern | Shape |
| --- | --- |
| `model.embedding_norm.weight` | [1024] |
| `model.layers.N.operator_norm.weight` | [1024] |
| `model.layers.N.ffn_norm.weight` | [1024] |
| `model.layers.N.self_attn.q_layernorm.weight` | [64] |
| `model.layers.N.self_attn.k_layernorm.weight` | [64] |
| `model.layers.N.conv.conv.weight` | [1024, 1, 3] |

Notes:

- `embed_tokens` serves two consumers: row gather (embedding lookup) and
  full matvec (tied LM head). It is packed once; the gather path dequantizes
  the selected row, the LM head uses the packed matvec.
- Attention layers: indices 2, 4, 6, 8, 10, 12. Conv layers: 0, 1, 3, 5, 7,
  9, 11, 13. Per `layer_types` in the model config.
- The 83 matrices (one embedding, 24 attention, 16 conv projection
  and 42 FFN) become 83 pairs of streams; 49 tensors stay dense.
  The streams occupy 60,997,632 bytes plus 110,080 bytes of dense BF16,
  versus 918,772,736 bytes for all parameters expanded to F32.

## Packed representation (safetensors container)

For each packed source tensor `X` of shape `[N, K]` (row-major, `K` the
reduction dimension), the artifact stores two tensors:

- `X.codes`: dtype `U8`, shape `[N, K/4]`. Each byte holds four 2-bit codes.
  Weight `j` of a row is coded by bits `[2*(j%4), 2*(j%4)+1]` of byte `j/4`,
  little-endian: weight 0 occupies the lowest two bits of byte 0.
- `X.scales`: dtype `F16`, shape `[N, K/128]`. One scale per contiguous
  128-weight group within the row. Grouping is per-row only.

Dequantization:

```
w[j] = (q[j] - 1) * scales[j / 128]
q in {0, 1, 2} decodes to {-1, 0, +1} times the group scale.
```

- `q = 3` is reserved in v1. It would decode to `+2 * scale`; consumers must
  reject a packed artifact containing code 3 rather than decode it.
- Scales are finite, nonnegative IEEE-754 binary16 values converted to F32
  before multiplication. The stored fp16 value is the semantic value.
- v1 requires `K % 128 == 0` for every packed tensor. The example uses
  K in {1024, 2560}; no tail handling exists.
- v1 requires two-dimensional packed tensors. The LM head shares the packed
  embedding tensor; there is no separate `lm_head` entry.

Container metadata: the safetensors `__metadata__` block must contain:

| Key | Value |
| --- | --- |
| `format` | `minifield.ternary.v1` |
| `group_size` | `128` |
| `code_order` | `little-endian-byte-sequential` |
| `quantizer` | producer's versioned algorithm identifier |
| `source_model` | producer's opaque source identifier |
| `source_revision` | exact source revision |
| `producer` | tool name + version string |

Dense tensors keep their original names and declared dense dtype. The runtime
treats `X.codes`/`X.scales` as one logical tensor `X`. In `minifield.mixed.v1`
the `tensor_quantization` entry `ternary-v1` selects this encoding per role.
Provenance never selects an executor.

## Reference quantizer (producer-side)

The format defines the code semantics, not the quantization algorithm.
The [offline converter](../tools/converters/README.md) names its rule
`minifield-converters/ternary-absmax-stored-fp16/1`:

- For each group of 128 finite F32 values, round `max(abs(w))` to F16 to
  get `d`. Reject scale overflow. If `d` is zero (including underflow),
  emit only `q = 1`.
- Otherwise divide by the **stored** scale in F64, round the quotient to
  F32 and use `q = clamp(round_half_away_from_zero(quotient) + 1, 0, 2)`.
  The producer never emits code 3.
- This is lossless for already-ternary values with an F16-representable
  scale. General quantization is lossy.

## Validation

1. **Packing:** check exact codes, scales and decoded values on synthetic
   vectors, including group boundaries. Reject code 3, incomplete pairs,
   bad dtypes, non-finite scales and incompatible dimensions.
2. **Kernel:** compare packed linear operations to independently decoded
   F32 operations on the same weights. Require exact integer accumulation
   where applicable and the declared per-operation tolerance for floating
   accumulation. Compare raw and repacked execution, including short rows.
3. **End to end:** the [converter compatibility check](../tools/converters/README.md)
   runs synthetic language and classifier bundles through the actual CPU
   loader and checks cached and fresh predictions. Compare continuous
   scores as well as discrete decisions. Accuracy relative to the original
   pre-quantization weights is a separate quality measurement.

GGUF v3 `Q8_0` blocks aren't this encoding. Don't interleave scales and
codes in a v1 SafeTensors stream.

## Worked examples

`d` = group scale.

- `[d, -d, 0, 0.5d]`: `w/d = [1, -1, 0, 0.5]`, round-half-away gives
  `[1, -1, 0, 1]`, so `q = [2, 0, 1, 2]`, byte `0x92`. Dequantizes to
  `[d, -d, 0, d]`. The 0.5d case shows the rounding rule, not an error.
- All-zero group of 128: each quartet has `q = [1, 1, 1, 1]`,
  so the code stream contains 32 bytes of `0x55` and the scale is `0`.
- `[-0.49d, -0.51d]`: `w/d = [-0.49, -0.51]` rounds to `[0, -1]`,
  `q = [1, 0]`. The -0.51 case flips to -d; ties and near-ties follow the
  same rule.

See the [hand-packed vector manifest](../crates/executor-core/tests/fixtures/ternary-v1-001/manifest.json)
for complete 128-weight groups, including a non-unit scale.

## Out of scope for v1

Int8 activation quantization, KV cache compression, tail groups (`K % 128`),
non-2D packed tensors, alternate group sizes, and alternate code orders
(e.g. TQ2_0 digit-major). Each would be a new format version.
