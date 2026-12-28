//! Physical cache ownership and bit-exact branch replay on a deterministic CPU lane.

use super::super::pages::{self, PAGE_ROWS, Page};
use super::{
    CompletionPoll, CpuBackend, ForwardOutput, InferenceCompletion, LayerCache, Rc,
    SequenceExecutor, SequenceOutput, SequencePrefix, TokenChunk, TokenExecutor, close, configured,
    embeddings, hybrid, ready, run,
};
use minifield_engine_api::{ExecutorError, TokenChoiceExecutor};
use std::rc::Weak;

type Exec = SequenceExecutor<CpuBackend>;
type Prefix = SequencePrefix<CpuBackend>;
type Pair = Page<CpuBackend>;

fn tokens(n: usize) -> Vec<u32> {
    (0..n)
        .map(|i| u32::try_from((7 * i + 1) % 64).expect("token"))
        .collect()
}

fn prefill(exec: &mut Exec, ids: &[u32]) -> Prefix {
    ready(exec.prefill(TokenChunk::all(ids)).expect("prefill"))
}

fn logits(exec: &mut Exec, prefix: &Prefix) -> Vec<f32> {
    ready(exec.next_logits(prefix).expect("logits"))
}

fn identical(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!(x.is_finite() && y.is_finite());
        assert_eq!(x.to_bits(), y.to_bits(), "element {i}: {x} vs {y}");
    }
}

fn same_output(a: &ForwardOutput<CpuBackend>, b: &ForwardOutput<CpuBackend>) {
    identical(&a.hidden, &b.hidden);
    identical(&a.scores, &b.scores);
    let a = a.prefix.as_ref().expect("causal");
    let b = b.prefix.as_ref().expect("causal");
    assert_eq!(a.logical_length(), b.logical_length());
    assert_eq!(a.token_history(), b.token_history());
    assert_eq!(a.storage.sampled_id, b.storage.sampled_id);
}

fn idle(exec: &Exec, bytes: u64) {
    exec.poll_retired().expect("retire");
    let report = exec.resource_report().expect("idle report");
    assert_eq!(report.cache_bytes, bytes);
    assert_eq!(report.staged_branch_bytes, 0);
    assert_eq!(report.pending_operations, 0);
    assert_eq!(report.pending_operation_bytes, 0);
}

fn page(prefix: &Prefix, layer: usize, index: u64) -> &Rc<Pair> {
    let LayerCache::Attention { pages, .. } = &prefix.storage.layers[layer] else {
        panic!("expected attention");
    };
    pages.page(index).expect("resident page")
}

fn root(prefix: &Prefix, layer: usize) -> *const () {
    let LayerCache::Attention { pages, .. } = &prefix.storage.layers[layer] else {
        panic!("expected attention");
    };
    pages.root_id()
}

fn backing(pair: &Pair) -> (u64, u64) {
    (
        pair.key.buffer.descriptor().allocation,
        pair.value.buffer.descriptor().allocation,
    )
}

fn weak_pages(prefix: &Prefix) -> Vec<Weak<Pair>> {
    let mut weak = Vec::new();
    for layer in &prefix.storage.layers {
        if let LayerCache::Attention { pages, .. } = layer {
            for index in 0..pages.capacity.div_ceil(PAGE_ROWS) {
                if let Some(pair) = pages.page(index)
                    && (index == 0 || pages.page(index - 1).is_none_or(|p| !Rc::ptr_eq(p, pair)))
                {
                    weak.push(Rc::downgrade(pair));
                }
            }
        }
    }
    weak
}

pub(super) fn assert_layout(prefix: &Prefix, capacity: u64, window: u32) {
    let end = prefix.logical_length();
    let window = u64::from(window);
    for (index, cap, active) in [
        (1, capacity, end),
        (2, capacity.min(window), end.min(window - 1)),
    ] {
        let LayerCache::Attention { pages, length } = &prefix.storage.layers[index] else {
            panic!("expected attention");
        };
        assert_eq!(*length, active);
        assert_eq!(pages.end, end);
        assert_eq!(pages.capacity, cap);
        assert_eq!(pages.width, 8);
        let mut rows = 0;
        let mut slot = 0;
        while slot < cap.div_ceil(PAGE_ROWS) {
            let Some(pair) = pages.page(slot) else {
                slot += 1;
                continue;
            };
            let first = slot;
            while pages.page(slot).is_some_and(|p| Rc::ptr_eq(p, pair)) {
                slot += 1;
            }
            let count = cap.min(slot * PAGE_ROWS) - first * PAGE_ROWS;
            assert_eq!(pair.key.shape.dim(0).expect("rows"), count);
            assert_eq!(pair.key.shape, pair.value.shape);
            assert_eq!(pair.key.buffer.len() as u64, count * 8);
            assert_eq!(pair.value.buffer.len(), pair.key.buffer.len());
            rows += count;
        }
        assert!(pages.page(cap.div_ceil(PAGE_ROWS)).is_none());
        assert!(rows <= cap);
        if active == 0 {
            assert_eq!(rows, 0);
        }
        for position in end - active..end {
            let physical = position % cap;
            let pair = pages.page(physical / PAGE_ROWS).expect("visible row");
            assert!(physical % PAGE_ROWS < pair.key.shape.dim(0).expect("rows"));
        }
    }
}

fn constrained_choice() -> Exec {
    super::configured_with_limits(
        3,
        1,
        64,
        3,
        4,
        super::ResourceLimits {
            max_allocation_bytes: 1 << 20,
            max_total_bytes: 1 << 20,
            max_pending_operations: 1,
        },
    )
}

#[test]
fn cow_choice_drop_releases_only_pending_slot_before_retirement() {
    let mut exec = constrained_choice();
    let ids = TokenChunk::all(&[1, 2]);
    let selectors = &[3, 5, 3];
    let expected = ready(exec.prefill_choice_logits(ids, selectors).expect("control"));
    drop(exec.prefill_choice_logits(ids, selectors).expect("pending"));
    idle(&exec, 0);
    identical(
        &expected,
        &ready(exec.prefill_choice_logits(ids, selectors).expect("reuse")),
    );

    let base = ready(exec.prefill_choice_base(ids).expect("base"));
    let live = exec.resource_report().expect("base report").cache_bytes;
    let tail = TokenChunk::all(&[4]);
    let expected = ready(
        exec.append_choice_logits(&base, tail, selectors)
            .expect("control"),
    );
    drop(
        exec.append_choice_logits(&base, tail, selectors)
            .expect("pending"),
    );
    idle(&exec, live);
    identical(
        &expected,
        &ready(
            exec.append_choice_logits(&base, tail, selectors)
                .expect("reuse"),
        ),
    );
}

#[test]
fn cow_choice_oversized_selectors_reject_before_recording() {
    // One element above the per-buffer limit.
    check_choice_rejection((1 << 18) + 1);
}

#[test]
fn cow_choice_aggregate_oom_rejects_before_recording() {
    // Fits the per-buffer limit exactly, but not alongside resident weights.
    check_choice_rejection(1 << 18);
}

fn check_choice_rejection(count: usize) {
    let mut exec = constrained_choice();
    let ids = TokenChunk::all(&[1, 2]);
    let selectors = vec![3; count];
    let work = exec.inference_work();
    assert!(matches!(
        exec.prefill_choice_logits(ids, &selectors),
        Err(ExecutorError::ResourceLimit(_))
    ));
    assert_eq!(exec.inference_work(), work);
    idle(&exec, 0);
    let scores = ready(exec.prefill_choice_logits(ids, &[3, 3]).expect("reuse"));
    identical(&scores[..1], &scores[1..]);

    let base = ready(exec.prefill_choice_base(ids).expect("base"));
    let live = exec.resource_report().expect("base report").cache_bytes;
    let work = exec.inference_work();
    let tail = TokenChunk::all(&[4]);
    assert!(matches!(
        exec.append_choice_logits(&base, tail, &selectors),
        Err(ExecutorError::ResourceLimit(_))
    ));
    assert_eq!(exec.inference_work(), work);
    idle(&exec, live);
    let scores = ready(
        exec.append_choice_logits(&base, tail, &[3, 3])
            .expect("reuse"),
    );
    identical(&scores[..1], &scores[1..]);
}

#[test]
fn cow_checkpoint_fork_preserves_unscored_scored_and_masked_publications() {
    let mut exec = hybrid(3);
    let ids = [1, 2, 5];
    let base = ready(
        exec.prefill_choice_base(TokenChunk::all(&ids))
            .expect("base"),
    );
    let fork = ready(exec.fork(&base).expect("unscored fork"));
    assert!(Rc::ptr_eq(&base.storage, &fork.storage));
    assert_eq!(exec.sampled_token(&fork).expect("sample"), None);
    assert!(exec.next_logits(&fork).is_err());
    let scored = prefill(&mut exec, &ids);
    let masked = ready(
        exec.append_known_masked(&scored, TokenChunk::all(&[3]), Rc::from([1 << 9]))
            .expect("mask"),
    );
    let resampled = ready(
        exec.append_known_masked(&masked, TokenChunk::all(&[]), Rc::from([1 << 17]))
            .expect("resample"),
    );
    assert_eq!(exec.sampled_token(&masked).expect("masked"), Some(9));
    assert_eq!(exec.sampled_token(&resampled).expect("resampled"), Some(17));
    for layer in [1, 2] {
        assert_eq!(root(&masked, layer), root(&resampled, layer));
    }
    identical(&logits(&mut exec, &masked), &logits(&mut exec, &resampled));
    for source in [&scored, &masked, &resampled] {
        let fork = ready(exec.fork(source).expect("fork"));
        assert!(Rc::ptr_eq(&source.storage, &fork.storage));
        identical(&logits(&mut exec, source), &logits(&mut exec, &fork));
        let token = exec.sampled_token(source).expect("sample").expect("id");
        let next = ready(exec.append_argmax(fork).expect("greedy"));
        assert_eq!(next.token_history().last(), Some(&token));
    }
    let mut cancelled = exec.fork(&scored).expect("fork");
    cancelled.cancel().expect("cancel");
    assert!(matches!(
        cancelled.poll_step(),
        CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
    ));
    let mut stale = exec.fork(&scored).expect("fork before invalidation");
    exec.advance_backend_generation().expect("invalidate");
    assert!(matches!(
        stale.poll_step(),
        CompletionPoll::Ready(Err(ExecutorError::StaleBuffer))
    ));
}

#[test]
fn cow_checkpoint_64_retained_forks_do_no_work_or_traversal() {
    let mut exec = configured(67, 1, 548, 3, 4);
    for n in [1, 545] {
        let source = prefill(&mut exec, &tokens(n));
        let before = exec.resource_report().expect("baseline");
        let work = exec.inference_work();
        let counts = pages::counts();
        let saved = exec.snapshot_state(&source).expect("snapshot");
        let clones = vec![saved.clone(); 64];
        let forks: Vec<_> = clones
            .iter()
            .map(|p| ready(exec.fork(p).expect("fork")))
            .collect();
        for fork in &forks {
            let restored = exec.restore_state(fork).expect("restore");
            assert!(Rc::ptr_eq(&source.storage, &restored.storage));
        }
        assert_eq!(counts, pages::counts());
        assert_eq!(work, exec.inference_work());
        idle(&exec, before.cache_bytes);
        if n == 545 {
            let next = ready(
                exec.append_known(&forks[0], TokenChunk::all(&[3]))
                    .expect("radix branch"),
            );
            assert_ne!(root(&source, 1), root(&next, 1));
            let tail = source.logical_length() / PAGE_ROWS;
            for index in 0..tail {
                assert!(Rc::ptr_eq(page(&source, 1, index), page(&next, 1, index)));
            }
            let private = Rc::downgrade(page(&next, 1, tail));
            assert!(!Rc::ptr_eq(page(&source, 1, tail), page(&next, 1, tail)));
            assert_layout(&next, 548, 67);
            let expected = logits(&mut exec, &next);
            drop(next);
            idle(&exec, before.cache_bytes);
            assert_eq!(private.strong_count(), 0);
            let restored = exec
                .restore_state(&saved)
                .expect("restore after divergence");
            let replay = ready(
                exec.append_known(&restored, TokenChunk::all(&[3]))
                    .expect("replay"),
            );
            identical(&expected, &logits(&mut exec, &replay));
        }
        drop((forks, clones, saved, source));
        idle(&exec, 0);
    }
}

#[test]
fn cow_page_boundaries_wrap_and_mixed_rows_replay_bitwise() {
    let ids = tokens(171);
    for window in [1, 2, 31, 32, 33, 67] {
        for conv in [1, 3] {
            let mut exec = configured(window, 1, 171, conv, 6);
            let control = configured(window, 1, 171, conv, 6);
            let whole = run(&control, None, &ids);
            let mut cursor = prefill(&mut exec, &[]);
            assert_layout(&cursor, 171, window);
            let mut reference = None;
            let mut start = 0;
            for end in [1, 31, 32, 33, 101, 170, 171] {
                let saved = exec.snapshot_state(&cursor).expect("snapshot");
                let restored = exec.restore_state(&saved).expect("restore");
                let pass = |lane: &Exec, base: Option<&Prefix>| {
                    let part = &ids[start..end];
                    let mode = SequenceOutput::ScoresAndHidden;
                    if end == 101 {
                        ready(
                            lane.forward_embeddings(base, embeddings(part), mode)
                                .expect("continuous"),
                        )
                    } else {
                        ready(
                            lane.forward_tokens(base, part.to_vec(), mode)
                                .expect("tokens"),
                        )
                    }
                };
                let expected = pass(&control, reference.as_ref());
                let actual = pass(&exec, Some(&restored));
                same_output(&expected, &actual);
                close(&whole.hidden[start * 16..end * 16], &actual.hidden);
                reference = expected.prefix;
                cursor = actual.prefix.expect("cursor");
                assert_layout(&cursor, 171, window);
                assert_eq!(cursor.logical_length(), end as u64);
                if end > 101 {
                    assert_eq!(
                        cursor.token_history(),
                        [&ids[..33], &ids[101..end]].concat()
                    );
                    assert!(exec.prefix_tokens(&cursor).is_err());
                }
                start = end;
            }
            assert!(exec.append_known(&cursor, TokenChunk::all(&[1])).is_err());
            assert!(exec.append_argmax(cursor.clone()).is_err());
            assert_layout(&cursor, 171, window);
            drop(cursor);
            idle(&exec, 0);
        }
    }
}

fn ring_row(prefix: &Prefix, physical: u64) -> (&[f32], &[f32]) {
    let pair = page(prefix, 2, physical / PAGE_ROWS);
    let offset = usize::try_from(physical % PAGE_ROWS).expect("row") * 8;
    (
        &pair.key.buffer.as_slice()[offset..offset + 8],
        &pair.value.buffer.as_slice()[offset..offset + 8],
    )
}

#[test]
fn cow_wrapping_inside_a_page_preserves_both_live_subranges() {
    let mut exec = configured(67, 1, 160, 3, 4);
    let ids = tokens(149);
    let mut cursor = prefill(&mut exec, &ids[..67]);
    for end in [82, 98, 99, 131, 133, 135, 149] {
        let start = usize::try_from(cursor.logical_length()).expect("position");
        let next = run(&exec, Some(&cursor), &ids[start..end])
            .prefix
            .expect("cursor");
        // The current page can contain older positions above the write and
        // already-wrapped positions below it. Neither may be lost on detach.
        for pos in end - 66..start {
            let physical = (pos % 67) as u64;
            let (old_k, old_v) = ring_row(&cursor, physical);
            let (new_k, new_v) = ring_row(&next, physical);
            identical(old_k, new_k);
            identical(old_v, new_v);
        }
        for slot in 0..3 {
            let changed = (start..end).any(|pos| (pos % 67) as u64 / PAGE_ROWS == slot);
            assert_eq!(
                Rc::ptr_eq(page(&cursor, 2, slot), page(&next, 2, slot)),
                !changed
            );
        }
        cursor = next;
    }
}

#[test]
fn cow_choice_gathers_keep_selector_order_and_complete_segments_stay_isolated() {
    let mut exec = configured(33, 1, 128, 3, 4);
    let ids = tokens(97);
    let base = ready(
        exec.prefill_choice_base(TokenChunk::all(&ids[..65]))
            .expect("base"),
    );
    let bytes = exec.resource_report().expect("baseline").cache_bytes;
    let selectors = [33, 9, 0, 9, 63];
    let tail = &ids[65..];
    let expected = ready(
        exec.forward_tokens(Some(&base), tail.to_vec(), SequenceOutput::Scores)
            .expect("control"),
    )
    .scores;
    let selected: Vec<_> = selectors.iter().map(|&i| expected[i as usize]).collect();
    for _ in 0..2 {
        let fork = ready(exec.fork(&base).expect("fork"));
        let values = ready(
            exec.append_choice_logits(&fork, TokenChunk::all(tail), &selectors)
                .expect("choices"),
        );
        identical(&selected, &values);
        assert_eq!(fork.token_history(), &ids[..65]);
        idle(&exec, bytes);
    }
    let encode = |input: &[u32]| {
        ready(
            exec.encode_embeddings(embeddings(input), vec![33, 64])
                .expect("segments"),
        )
    };
    let original = encode(&ids);
    let mut changed = ids;
    changed[..33].fill(3);
    let other = encode(&changed);
    assert!(original.prefix.is_none() && other.prefix.is_none());
    identical(&original.hidden[33 * 16..], &other.hidden[33 * 16..]);
    idle(&exec, bytes);
}

#[test]
fn cow_unique_greedy_reuses_partial_pair_and_shared_greedy_detaches_once() {
    let mut exec = configured(1, 1, 35, 1, 4);
    let prefix = prefill(&mut exec, &tokens(30));
    let original = backing(page(&prefix, 1, 0));
    let next = ready(exec.append_argmax(prefix).expect("owned greedy"));
    assert_eq!(original, backing(page(&next, 1, 0)));
    let full = ready(
        exec.append_argmax_masked(next.clone(), Rc::from([1 << 6]))
            .expect("shared greedy"),
    );
    let changed = backing(page(&full, 1, 0));
    assert_ne!(original.0, changed.0);
    assert_ne!(original.1, changed.1);
    assert_eq!(exec.sampled_token(&full).expect("mask"), Some(6));
    idle(&exec, 2 * (32 * 8 * 8 + 65 * 4));
    let aligned = ready(exec.append_argmax(full.clone()).expect("next page"));
    assert!(Rc::ptr_eq(page(&full, 1, 0), page(&aligned, 1, 0)));
    assert_eq!(backing(page(&aligned, 1, 0)), changed);
    assert_eq!(page(&aligned, 1, 1).key.buffer.len(), 3 * 8);
    idle(&exec, (32 * 2 + 3) * 8 * 8 + 3 * 65 * 4);
    let private = backing(page(&aligned, 1, 1));
    let continued = ready(exec.append_argmax(aligned).expect("private tail"));
    assert_eq!(private, backing(page(&continued, 1, 1)));
    assert_eq!(backing(page(&next, 1, 0)), original);
    drop((continued, next, full));
    idle(&exec, 0);
}

// Full attention through the partial page and a complete sliding ring.
const MUTABLE: u64 = (2 * 16 + 64 + 1) * 4;
const BASE_BYTES: u64 = (128 + 67) * 2 * 8 * 4 + MUTABLE;
const TAIL_BYTES: u64 = 2 * 32 * 2 * 8 * 4 + MUTABLE;

fn assert_changed_tail(base: &Prefix, child: &Prefix) {
    assert_layout(child, 160, 67);
    for (layer, count, changed) in [(1, 4, 3), (2, 3, 0)] {
        assert_ne!(root(base, layer), root(child, layer));
        for slot in 0..count {
            let old = page(base, layer, slot);
            let new = page(child, layer, slot);
            assert_eq!(Rc::ptr_eq(old, new), slot != changed);
            assert_eq!(backing(old).0 == backing(new).0, slot != changed);
            assert_eq!(backing(old).1 == backing(new).1, slot != changed);
        }
    }
}

#[test]
fn cow_sixteen_interleaved_branches_restore_and_release_in_shuffled_order() {
    let mut exec = configured(67, 1, 160, 3, 4);
    let mut control = configured(67, 1, 160, 3, 4);
    let ids = tokens(97);
    let source = prefill(&mut exec, &ids);
    let independent = prefill(&mut control, &ids);
    let mut weak = weak_pages(&source);
    let mut saved = Vec::new();
    let mut tasks = Vec::new();
    for token in 0..16 {
        let snapshot = exec.snapshot_state(&source).expect("snapshot");
        let fork = ready(exec.fork(&snapshot).expect("fork"));
        tasks.push(
            exec.forward_tokens(Some(&fork), vec![token], SequenceOutput::ScoresAndHidden)
                .expect("child"),
        );
        saved.push(snapshot);
    }
    idle(&exec, BASE_BYTES);
    let mut children: Vec<_> = (0..16).map(|_| None).collect();
    for _ in 0..100 {
        for (slot, task) in tasks.iter_mut().enumerate() {
            if children[slot].is_none()
                && let CompletionPoll::Ready(output) = task.poll_step()
            {
                let output = output.expect("completed child");
                let token = u32::try_from(slot).expect("slot");
                let expected = ready(
                    control
                        .forward_tokens(
                            Some(&independent),
                            vec![token],
                            SequenceOutput::ScoresAndHidden,
                        )
                        .expect("control"),
                );
                same_output(&output, &expected);
                let child = output.prefix.expect("branch");
                assert_eq!(child.token_history().last(), Some(&token));
                assert_changed_tail(&source, &child);
                weak.extend(weak_pages(&child));
                children[slot] = Some(child);
            }
        }
        if children.iter().all(Option::is_some) {
            break;
        }
    }
    drop(tasks);
    assert!(children.iter().all(Option::is_some));
    idle(&exec, BASE_BYTES + 16 * TAIL_BYTES);
    let replay = |lane: &Exec, base: &Prefix| {
        ready(
            lane.forward_tokens(Some(base), vec![2, 7, 4], SequenceOutput::Scores)
                .expect("replay"),
        )
    };
    let expected = replay(&control, &independent);
    for i in 0..16 {
        let slot = i * 7 % 16;
        let counts = pages::counts();
        let restored = exec.restore_state(&saved[slot]).expect("restore");
        drop(children[slot].take());
        assert_eq!(counts, pages::counts());
        same_output(&expected, &replay(&exec, &restored));
        idle(&exec, BASE_BYTES + (15 - i as u64) * TAIL_BYTES);
    }
    drop((source, saved));
    idle(&exec, 0);
    assert!(weak.iter().all(|pair| pair.strong_count() == 0));
}

#[test]
fn cow_thousand_restore_cycles_release_only_private_deltas() {
    let mut exec = configured(67, 1, 160, 3, 4);
    let base = prefill(&mut exec, &tokens(97));
    let retained = weak_pages(&base);
    let bytes: u64 = retained
        .iter()
        .map(|pair| {
            let pair = pair.upgrade().expect("retained page");
            (pair.key.buffer.len() + pair.value.buffer.len()) as u64 * 4
        })
        .sum();
    assert_eq!(bytes + MUTABLE, BASE_BYTES);
    let tail = base.logical_length() / PAGE_ROWS;
    assert_eq!(Rc::strong_count(page(&base, 1, tail)), 1);
    for i in 0..=1000 {
        let snapshot = exec.snapshot_state(&base).expect("save");
        let child = ready(
            exec.append_known(&snapshot, TokenChunk::all(&[i % 64]))
                .expect("diverge"),
        );
        assert_changed_tail(&base, &child);
        idle(&exec, BASE_BYTES + TAIL_BYTES);
        let private = [
            Rc::downgrade(page(&child, 1, tail)),
            Rc::downgrade(page(&child, 2, 0)),
        ];
        let restored = exec.restore_state(&snapshot).expect("rollback");
        drop((snapshot, child, restored));
        idle(&exec, BASE_BYTES);
        assert!(private.iter().all(|pair| pair.strong_count() == 0));
        assert!(retained.iter().all(|pair| pair.strong_count() == 1));
    }
    drop(base);
    idle(&exec, 0);
    assert!(retained.iter().all(|pair| pair.strong_count() == 0));
}
