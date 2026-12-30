# 0008: Device-resident audio intermediates

Status: planned, conditional (D2). No treatment has run. The measured control predates the proposed completion wakeup (D1). Start implementation only after D1 qualifies and has an open PR, or after a separate decision to change the base. Freeze and profile the actual parent either way.

## Question and baseline

Can the predictor and waveform decoder pass hidden rows directly to the next operation without a host round trip? The opportunity is removing dependencies between stages, not just shortening PCIe transfers.

One warmed, instrumented `minifield-serve` request per case on CUDA `sm_86`, revision `586f79551a`, F32 KV. These counts cover **Generate only**, for eight frames. They exclude loading and prefill. Codes and direct playback are independent controls, not timings to add together.

| Output | Host to device calls | Device to host calls | Copy engine time, both directions | Time with no device activity |
| --- | ---: | ---: | ---: | ---: |
| Streaming PCM | 504 | 120 | 1.37 ms | 128.59 ms |
| Speech PCM | 504 | 120 | 1.42 ms | 104.50 ms |
| Predicted codes | 456 | 96 | 1.31 ms | 88.78 ms |
| Direct playback | 48 | 24 | 0.10 ms | 26.69 ms |

Idle time includes scheduling, client I/O and other dependencies. It isn't time saved by this proposal. Label each producer, consumer, copy and completion in the next trace. Count calls and bytes separately in each direction and report device copies as well.

**Transfer budget.** For `P` reveal passes, two intermediate boundaries per pass and two per decoded frame suggest at most `2P + 2` round trips removed by these handoffs alone. With three passes that is eight uploads and eight readbacks per frame, against 63 and 15 observed. Even eliminating all eight would leave 55 and seven. A 60% reduction in each direction requires averages no greater than 25.2 and six on this control. Do not call a reduction in hidden-row copies a reduction in all transfers.

## Proposed execution path

1. Add a crate-private device-row input and hidden result alongside the host API in `sequence/executor/forward.rs`. Pass ownership of a checked F32 buffer, its row extent and backend lease, not a pointer or a borrow across polls. Reuse the existing complete and causal recorders, work accounting, slice limits and prefix validation. Complete segments restart positions; causal rows advance a private prefix. Keep `ForwardOutput` and ordinary token and host-vector callers unchanged.
2. In `session/media.rs`, separate recording a device result from requesting a host readback. Keep the producer's operands, biased intermediates and output charged until the last consumer is covered by a confirmed boundary. Release unrelated scratch at its existing safe boundary. Validate lease, generation, shape, dtype and aliasing before dispatch. Preserve the finite-value checks now performed on host vectors: carry device error status with the final result and reject before publication. If that cannot be guaranteed, retain the checked host path.
3. In `codec/predictor.rs`, keep the frame-local projection and masked embeddings. Feed `project` or `update` into one complete `[books, width]` segment, then pass the normalized hidden rows directly to `scores`. Read the `[books, vocabulary]` scores once per pass. Keep the reveal order, code zero, history, RNG and tie handling unchanged. EOS in any revealed book discards the partial frame without feedback or decoding.
4. In `codec/decoder.rs`, expand the projected input row to `frame_stack` rows on device. Pass the causal hidden result directly to the output projection. Verify the exact prefix advance, then read `[frame_stack, 2 * bins]` once per frame. Keep inverse transform, overlap, trimming and the one-time tail flush on the host. Direct playback must work without a predictor.
5. Account for the remaining transfers before expanding scope. Trace feedback into the root append, hidden and vocabulary reads, selector uploads, rotary tables and segment metadata. Audit `audio/mod.rs`, downsampling and projection separately for mel prefill. Preserve the stable checkpoint and replaceable edge row. Test any extra removal independently; never credit prefill savings to Generate or changes from a different parent to this treatment.

## Ownership and qualification

A queued buffer isn't a published frame. On cancellation, error or drop, retire submitted work through the existing fence queue and quarantine on failed retirement. Preserve the source prefix, prior overlap, RNG and history. Keep the [session](../../architecture.md#sessions-and-completion) and [credit and cancellation](../../serve-protocol.md#flow-control-ordering-and-cancellation) contracts, including a fully trimmed frame with no visible samples. No extra session-wide workspace or spinning.

Add at most two focused checks: compare serial and device paths through a partial reveal, cancellation and resumed output with exact codes and PCM; assert the device path issues one score readback per reveal pass and one spectral readback per decoded frame. Independently exercise both codebook representations, early EOS, nonfinite rows, repeated finish, snapshot/fork isolation, blocked writers and mixed ready rows using the existing suites.

Run the [native gates](../../procedure.md#native-cuda-gate) and [paired comparison](../../../HILL_CLIMB.md#5-alternating-ab-verification-and-keepdiscard-bar) on the actual parent and treatment. Keep cold load, traces and six alternating resident pairs separate. Require at least 60% fewer host transfers per generated frame **in each direction**, lower absolute GPU idle time, at least 10% less end-to-end wall time for both streaming and speech with at least five wins each, exact discrete output, unchanged score tolerances and no peak VRAM increase. Report process CPU, peak charges and unaffected workloads. Reject hidden fallbacks, busy waits and consistent regressions.

Result: control only. No speedup or transfer reduction measured for D2.
