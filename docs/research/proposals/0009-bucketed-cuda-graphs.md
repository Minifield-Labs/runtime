# 0009: Replay CUDA graphs across compatible rows

Status: conditional proposal (D3), not triggered. [Device-resident audio](0008-device-resident-audio.md) has not run. This plan does not enable graph replay, introduce a batching policy or change a public API.

## Decision before implementation

[PR #82](https://github.com/Minifield-Labs/runtime/pull/82) reports one warmed CUDA trace per case and weight format **before D2**, both with F32 KV. During Generate alone, the F32 control (`586f79551a`) recorded 6,866 kernels and 128.59 ms idle for streaming PCM, and 7,394 kernels and 104.50 ms idle for speech PCM. Native weights (`cceb9cf991`) recorded 6,506 kernels and 132.98 ms idle for streaming, and 7,034 kernels and 138.36 ms idle for speech.

Across the **whole native streaming request**, all eight largest gaps (28.64 ms combined) followed a device-to-host copy and included completion polling. Seven of the eight largest speech gaps also followed a readback. D2 could remove or shift those dependencies. Neither idle time, kernel count nor summed launch API time establishes how much wall time replay could save.

1. Do not start D3 until D2 is accepted and a fresh profile of that frozen revision shows enough exposed launch time to meet the keep bar below. Trace steady requests by phase and record both real single-row traffic and existing [independent decode rows](../../architecture.md#independent-decode-rows). A single-session trace cannot establish the benefit of multi-row replay.
2. In each candidate range, merge kernel, copy and memset intervals across streams. Match the next activity after each gap to its issuing API by correlation ID. Separate time before submission from work already queued. Exclude client work, sampling, credits, readback waits, allocations, synchronization and profiler overhead from launch savings. Leave unmatched or ambiguous time unassigned.
3. Inspect consecutive ready kernels with no missing data or host decision. Count only exposed gaps in those runs, not the overlapping API durations. Compare to the same stage and end-to-end wall time. Stop if the plausible removable time cannot cover the gain threshold plus staging, padding and capture. If the trace is inconclusive, improve attribution rather than implementing a cache.

## First experiment: a bounded replay cache

The current `crates/backend-cuda/src/graph.rs` binds a greedy step to its owner, sampled allocation, expected position, topology and storage. Keep this path and its eligibility checks intact. Start with a single eligible stage selected by the trace. Don't broaden support for cache layouts in the same experiment.

- **Namespace.** Scope executables to one device, lease generation, resident weight identity, operation, precision, capacity, layout and kernel topology. Within that namespace key by `(row_bucket, tile_bucket)`. Derive the row bucket from ready rows and the tile bucket from required work. Split on topology changes, including split reductions or compaction. Never key solely by row count or reuse across different weights.
- **Bindings.** Capture stable addresses for immutable weights, scratch and fixed-size device descriptors. Stage a validated descriptor per row before each launch: signed slot, absolute position, history length, segment offset and extent, input and output offsets, and references to the current KV tables. Resolve addresses only from owned backend allocations. Every changing operand must be indirect or staged, including selectors and destinations. A graph that captured a session pointer is not reusable.
- **Padding.** Mark inactive rows `slot = -1` before every launch. Predicate all reads, writes and reductions for those rows, including KV, RNG and sampling. Keep barrier participation valid. Empty batches launch nothing. Never delay a ready stream to fill a bucket. Feedback rows remain independent, and dependent verification rows are not partners.
- **Lifetime.** Preflight shapes, permissions, mapping bounds, active spans, aliases and writable KV history even on a hit. A fork can revoke writes. Retain descriptors, host pins, executable, weights, pages and scratch through retirement. Don't rewrite a slot still in flight. Bound entries and bytes against the device budget; evict only idle storage. Use eager execution for unsupported or busy entries before submission. No allocation or polling inside capture.
- **Failure.** A rejected binding must not mutate history. After an uncertain asynchronous launch, never retry the same append eagerly. Invalidate potentially written history, retire or quarantine affected submissions and preserve unaffected committed rows. Cancellation stops publication, not storage retention. Keep the existing [credit and cancellation rules](../../serve-protocol.md#flow-control-ordering-and-cancellation).

## Separate experiment: conditional prediction

D2 deliberately keeps score selection on the host. A graph cannot cross that dependency merely by adding an `IF` node. First prove that reveal decisions, EOS, update order and any RNG transitions needed by the next pass can run on device with exact behavior. Otherwise stop at one graph per eligible segment. Do not change sampling to make capture possible.

For a fixed, bounded schedule on a supporting CUDA driver, evaluate `cuGraphConditionalHandleCreate` with a device predicate and guarded pass bodies. An `IF` selects a body once; it does not loop. Reset the predicate on each launch, bound work by the validated schedule and skip later updates and feedback on EOS. Respect the existing cancellation and cooperative yield budget. Compare against the same device-resident logic without conditional nodes so selection savings aren't credited to graph replay.

## Evidence and stop criteria

Add at most two focused checks per experiment. First compare replay with eager execution across changed positions, row permutations, partial buckets, cancelled peers and restore/fork write protection. Check continuation and untouched padding. Second require actual graph hits across different live sessions in one bucket using `CudaGraphStats`, with control updates and launch counts, not just an enabled flag. Confirm graph nodes in Nsight. Account for misses, eviction, cold capture, direct launches and any new spills.

Run the [CUDA replay checks](../../procedure.md#optional-cuda-projections-and-graph-replay) and [independent-row checks](../../procedure.md#independent-decode-rows). Require exact token IDs, argmax, codes, PCM samples, termination, positions and continuation against eager execution at the same precision. Preserve exact finite vocabulary scores for packed replay and all existing score tolerances elsewhere.

Apply the [paired gate](../../../HILL_CLIMB.md#5-alternating-ab-verification-and-keepdiscard-bar) against accepted D2 in six alternating pairs on an exclusive device. Include control staging and in-request recapture. Require at least **15% lower wall time for a major stage or 5% lower end-to-end latency on a real resident workload**, with at least five of six wins on the qualifying metric. Require no new spills, bounded memory and no consistent resident regression. Re-profile to show that exposed launch gaps actually fell.

Result: no post-D2 trace, bucket measurements or conditional-graph results. Keep eager dispatch as the control.
