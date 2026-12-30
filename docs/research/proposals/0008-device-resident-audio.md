# 0008: Device-resident audio intermediates

**Status: planning only (D2).** The completion wakeup (D1) did not qualify. D2 has no implementation parent. The D1-first gate remains in force: do not start until D1 qualifies and has an open PR, or an explicit decision authorizes evaluating D2 on a different baseline. Freeze and profile the actual parent either way.

## Question and baseline

Can the predictor and waveform decoder pass hidden rows directly to the next operation without a host round trip? The opportunity is removing dependencies between stages, not just shortening PCIe transfers.

[Retained Nsight summaries, binary hashes and replay procedure (#81)](https://github.com/Minifield-Labs/runtime/pull/81) cover two controls: **F32 / native weights** (`586f79551a` / `cceb9cf991`), both with F32 KV. Each case had one warmup and one profiled resident `minifield-serve` request per control on an RTX A4000 (`sm_86`). Output digests matched. These are eight-frame **Generate only** ranges, excluding load and prefill, not paired latency measurements.

| Output | Upload calls (F32 / native) | Readback calls (both) | Copy ms, both directions (F32 / native) | Idle ms (F32 / native) |
| --- | ---: | ---: | ---: | ---: |
| Streaming PCM | 504 / 344 | 120 | 1.37 / 1.27 | 128.59 / 132.98 |
| Speech PCM | 504 / 344 | 120 | 1.42 / 1.27 | 104.50 / 138.36 |
| Predicted codes | 456 / 296 | 96 | 1.31 / 1.19 | 88.78 / 107.75 |
| Direct playback | 48 / 48 | 24 | 0.10 / 0.09 | 26.69 / 39.79 |

Copy time sums activity durations. Idle is range wall time outside the union of kernels, copies and memsets. It includes scheduling, completion waits and client I/O, not necessarily recoverable time. Codes and playback are independent controls: don't add their timings or infer copy ownership from matching totals. The native control already includes [#79](https://github.com/Minifield-Labs/runtime/pull/79). Its 160 fewer uploads (640 bytes) per PCM request and unchanged readback count are not D2 results.

## Transfer budget before implementation

Estimate at most `2P + 2` removable upload/readback pairs per PCM frame: two handoffs per reveal pass and two in the decoder. With three passes, even removing all eight pairs misses the 60% target in **both** directions. Each cell gives average **upload / readback calls per frame**.

| Control | Observed | After eight pairs (estimate) | Maximum for 60% reduction |
| --- | ---: | ---: | ---: |
| F32 | 63 / 15 | 55 / 7 | 25.2 / 6 |
| Native | 43 / 15 | 35 / 7 | 17.2 / 6 |

Even on native weights, the plan would need to remove at least another 17.8 uploads and one readback per frame on average.

On the actual parent, label each producer, consumer, copy and completion. Count calls and bytes separately in each direction, including device-to-device copies. Audit the remaining transfers in step 5 before expanding scope. **Stop if the trace cannot identify enough safely removable calls to meet both budgets.** Count all host transfers, not just hidden rows.

## Proposed execution path

1. Add a crate-private device-row input and hidden result alongside the host API in `sequence/executor/forward.rs`. Pass ownership of a checked F32 buffer, its row extent and backend lease, not a pointer or a borrow across polls. Reuse the existing complete and causal recorders, work accounting, slice limits and prefix validation. Complete segments restart positions; causal rows advance a private prefix. Keep `ForwardOutput` and ordinary token and host-vector callers unchanged.
2. In `session/media.rs`, separate recording a device result from requesting a host readback. Keep the producer's operands, biased intermediates and output charged until the last consumer is covered by a confirmed boundary. Release unrelated scratch at its existing safe boundary. Validate lease, generation, shape, dtype and aliasing before dispatch. Preserve the finite-value checks now performed on host vectors: carry device error status with the final result and reject before publication. If that cannot be guaranteed, retain the checked host path.
3. In `codec/predictor.rs`, keep the frame-local projection and masked embeddings. Feed `project` or `update` into one complete `[books, width]` segment, then pass the normalized hidden rows directly to `scores`. Read the `[books, vocabulary]` scores once per pass. Keep the reveal order, code zero, history, RNG and tie handling unchanged. EOS in any revealed book discards the partial frame without feedback or decoding.
4. In `codec/decoder.rs`, expand the projected input row to `frame_stack` rows on device. Pass the causal hidden result directly to the output projection. Verify the exact prefix advance, then read `[frame_stack, 2 * bins]` once per frame. Keep inverse transform, overlap, trimming and the one-time tail flush on the host. Direct playback must work without a predictor.
5. Account for the remaining transfers before expanding scope. Trace feedback into the root append, hidden and vocabulary reads, selector uploads, rotary tables and segment metadata. Audit `audio/mod.rs`, downsampling and projection separately for mel prefill. Preserve the stable checkpoint and replaceable edge row. Test any extra removal independently; never credit prefill savings to Generate or changes from a different parent to this treatment.

## Ownership and qualification

A queued buffer isn't a published frame. On cancellation, error or drop, retire submitted work through the existing fence queue and quarantine if completion cannot be confirmed. Preserve the source prefix, prior overlap, RNG and history. Keep the [session](../../architecture.md#sessions-and-completion) and [credit and cancellation](../../serve-protocol.md#flow-control-ordering-and-cancellation) contracts, including a fully trimmed frame with no visible samples. No changes to admission, ordering or independent ready rows. No extra session-wide workspace or spinning.

Add at most two focused checks: compare serial and device paths through a partial reveal, cancellation and resumed output with exact codes and PCM; assert the device path issues one score readback per reveal pass and one spectral readback per decoded frame. Independently exercise both codebook representations, early EOS, nonfinite rows, repeated finish, snapshot/fork isolation, blocked writers and mixed ready rows using the existing suites.

Run the [native gates](../../procedure.md#native-cuda-gate) and [paired comparison](../../../HILL_CLIMB.md#5-alternating-ab-verification-and-keepdiscard-bar) on the actual parent and treatment. Keep cold load, traces and six alternating resident pairs separate. Require at least 60% fewer host transfer calls per generated frame **in each direction**, lower absolute GPU idle time, at least 10% less end-to-end wall time for both streaming and speech with at least five wins each, exact discrete output, unchanged score tolerances and no peak VRAM increase. Report process CPU, peak charges and unaffected workloads. Reject hidden fallbacks, busy waits and any control with a median resident regression over 2% in at least five of six pairs.

Result: control only. No speedup or transfer reduction measured for D2.
