//! A single bounded recording scope for an exclusively owned token prefix.

use minifield_engine_api::{GreedyDecision, GreedyStep};

use super::{
    ExecutorError, InferenceOps, LayerCache, ModelContext, PrefixStorage, Result, TokenId,
    TokenIds, append_tokens, execution::finish_append, prefix_task::CausalState, scratch::Scratch,
};

pub(super) fn try_step<B: InferenceOps>(
    context: &ModelContext<B>,
    backend: &mut B,
    state: &mut PrefixStorage<B>,
    scratch: &mut Scratch<B::Buffer>,
) -> Result<GreedyDecision> {
    // Composed blocks require eager recording. Split projections and tied
    // gathers also stay eager, even after verification materialized logits.
    if context.composed
        || context.weights.has_prepared_head()
        || state.next_logits.as_ref().is_none()
    {
        return Ok(GreedyDecision::Declined);
    }
    let length = context.checked_length(state.length, 1)?;
    // Loan only slot handles. The callback mutates layer cursors, and the
    // staged prefix remains the sole owner of the range reservations.
    let mut slots = [None, None];
    for layer in &state.layers {
        match layer {
            LayerCache::Conv { .. } => {}
            LayerCache::Packed(layer) if layer.staged(state.length, length) => {
                let slot = layer.slot();
                slots[usize::from(slot.layout().circular())].get_or_insert_with(|| slot.clone());
            }
            LayerCache::Attention { .. } | LayerCache::Packed(_) | LayerCache::Delta(_) => {
                return Ok(GreedyDecision::Declined);
            }
        }
    }
    let [full, sliding] = slots;
    let token = state
        .sampled_id
        .ok_or(ExecutorError::InvalidArgument("missing greedy token"))?;
    let config = context.config();
    let packed = full.is_some() || sliding.is_some();
    let (dim, group) = if packed {
        (
            config.head_dim,
            config.attention_heads / config.key_value_heads,
        )
    } else {
        (0, 0)
    };
    let mut step = GreedyStep::new(
        &context.owner,
        context.weights.inner().config_sha256(),
        context.weights.inner().asset_sha256(),
        context.limits.max_logical_tokens,
        state.length,
        token,
        config.vocab_size,
        sliding.as_ref().and(config.sliding_window),
        full.is_some(),
        dim,
        group,
    )?;
    if packed {
        step = step.with_packed_kv(full.as_ref(), sliding.as_ref())?;
    }
    state.reserve_tokens(1)?;

    // Restore the anchor even on failure: the staged submission owns all
    // unfenced buffers through cancellation, retirement or quarantine.
    let mut anchor = state
        .sampled
        .take()
        .ok_or(ExecutorError::InvalidArgument("missing device sample"))?;
    let result = backend.try_greedy_step(step, &mut anchor.buffer, |backend, sampled| {
        record(context, backend, state, token, sampled, scratch)
    });
    state.sampled = Some(anchor);
    let decision = result?;
    if decision == GreedyDecision::Replayed {
        replay(context, state, token, length)?;
    }
    Ok(decision)
}

fn record<B: InferenceOps>(
    context: &ModelContext<B>,
    backend: &mut B,
    state: &mut PrefixStorage<B>,
    token: TokenId,
    sampled: &mut B::Buffer,
    scratch: &mut Scratch<B::Buffer>,
) -> Result<()> {
    append_tokens(
        context,
        backend,
        CausalState {
            state,
            prior: None,
            fault: None,
        },
        &[token],
        TokenIds::Device(sampled),
        super::bitplane::TokenOutput::Greedy,
        scratch,
    )?;
    let logits = state
        .next_logits
        .as_ref()
        .ok_or(ExecutorError::BackendFailure("missing greedy logits"))?;
    backend.argmax(sampled, &logits.buffer)?;
    state.sampled_id = None;
    Ok(())
}

fn replay<B: InferenceOps>(
    context: &ModelContext<B>,
    state: &mut PrefixStorage<B>,
    token: TokenId,
    length: u64,
) -> Result<()> {
    for layer in &mut state.layers {
        if let LayerCache::Packed(layer) = layer {
            layer.replay();
        }
    }
    state.sampled_id = None;
    finish_append(context, state, &[token], length, true, false)
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use crate::sequence::executor::{
        Rc, SequenceExecutor, TokenChunk, TokenExecutor,
        prefix_task::{CopyState, Submission},
        storage::{publish, validate_storage},
        tests::{conv_only, hybrid, ready, stack},
    };
    use minifield_backend_cpu::CpuBackend;
    use minifield_engine_api::KvSlot;
    use std::ptr::from_ref;

    fn packed(window: u32) -> SequenceExecutor<CpuBackend> {
        stack(
            window,
            2,
            64,
            144,
            crate::KvOptions {
                precision: crate::KvPrecision::Int8G64,
                ..crate::KvOptions::default()
            },
        )
    }

    fn slots(state: &PrefixStorage<CpuBackend>) -> [&KvSlot; 2] {
        let slot = |i: usize| match &state.layers[i] {
            LayerCache::Packed(layer) => layer.slot(),
            _ => panic!("expected packed attention"),
        };
        assert!(slot(1).same_slot(slot(4)));
        assert!(slot(2).same_slot(slot(5)));
        [slot(1), slot(2)]
    }

    #[test]
    fn greedy_graph_packed_owned_decline_matches_known_append_across_wrap() {
        for (window, rows) in [(1, 64), (5, 128)] {
            let mut exec = packed(window);
            let mut reference = packed(window);
            let ids: Vec<_> = (0..rows).map(|i| i % 61).collect();
            let mut prefix = ready(exec.prefill(TokenChunk::all(&ids)).expect("prefill"));
            let mut control = ready(reference.prefill(TokenChunk::all(&ids)).expect("prefill"));
            let original = slots(&prefix.storage).map(Clone::clone);
            for _ in 0..2 {
                let token = control.storage.sampled_id.expect("winner");
                let before = exec.inference_work();
                let logits = from_ref(prefix.storage.next_logits.as_ref().expect("scores"));
                prefix = ready(exec.append_argmax(prefix).expect("owned append"));
                control = ready(
                    reference
                        .append_known(&control, TokenChunk::all(&[token]))
                        .expect("explicit append"),
                );
                assert_eq!(prefix.logical_length(), control.logical_length());
                assert_eq!(prefix.token_history(), control.token_history());
                assert_eq!(prefix.storage.sampled_id, control.storage.sampled_id);
                assert_eq!(
                    logits,
                    from_ref(prefix.storage.next_logits.as_ref().expect("reused scores"))
                );
                for (old, current) in original.iter().zip(slots(&prefix.storage)) {
                    assert!(old.same_slot(current));
                }
                let delta = exec.inference_work().since(before);
                assert_eq!(
                    (delta.forward_passes, delta.token_positions_processed),
                    (1, 1)
                );
                assert_eq!(
                    ready(exec.next_logits(&prefix).expect("logits")),
                    ready(reference.next_logits(&control).expect("control"))
                );
            }
        }
    }

    #[test]
    fn greedy_graph_packed_replay_advances_each_reserved_layer_once() {
        let mut exec = packed(5);
        let mut reference = packed(5);
        let control = ready(
            reference
                .prefill(TokenChunk::all(&[1, 2]))
                .expect("prefill"),
        );
        let baseline = reference.inference_work();
        let _control = ready(reference.append_argmax(control).expect("eager append"));
        let prefix = ready(exec.prefill(TokenChunk::all(&[1, 2])).expect("prefill"));
        let before = exec.inference_work();
        let mut task = Submission::new(Rc::clone(&exec.context), Some(prefix));
        task.prepare(CopyState::Argmax, 1).expect("reserve");
        let state = task.staged.as_mut().expect("staged");
        let token = state.sampled_id.expect("retained sample");
        for slot in slots(state) {
            assert_eq!(slot.backed_rows(), 3);
        }
        {
            let mut backend = task.context.borrow_backend().expect("backend");
            assert_eq!(
                try_step(&task.context, &mut *backend, state, &mut task.scratch).expect("decline"),
                GreedyDecision::Declined
            );
        }
        assert_eq!(exec.inference_work(), before);
        assert_eq!(state.sampled_id, Some(token));
        assert!(state.sampled.is_some());
        // Exercise only replay's host accounting. CPU hasn't written row 2.
        replay(&task.context, state, token, 3).expect("metadata");
        assert_eq!(state.sampled_id, None);
        assert_eq!(state.history.as_slice(), &[1, 2, token]);
        assert_eq!(state.length, 3);
        for (layer, &kind) in state.layers.iter().zip(&task.context.config().layers) {
            if let LayerCache::Packed(layer) = layer {
                assert!(layer.valid(kind, 3));
            }
        }
        let delta = exec.inference_work().since(before);
        assert_eq!(delta, reference.inference_work().since(baseline));
        assert_eq!(
            (delta.forward_passes, delta.token_positions_processed),
            (1, 1)
        );
    }

    #[test]
    fn greedy_graph_packed_shared_and_compatible_siblings_keep_private_outputs() {
        let mut exec = packed(5);
        let base = ready(exec.prefill(TokenChunk::all(&[1, 2, 3])).expect("prefill"));
        let scores = ready(exec.next_logits(&base).expect("snapshot"));
        let first = ready(exec.append_argmax(base.clone()).expect("shared"));
        // The next interval is free, but the old prefix still pins both pools.
        let logits = from_ref(first.storage.next_logits.as_ref().expect("first scores"));
        let next = ready(exec.append_argmax(first).expect("compatible"));
        assert_ne!(
            logits,
            from_ref(next.storage.next_logits.as_ref().expect("private scores"))
        );
        for (old, current) in slots(&base.storage).into_iter().zip(slots(&next.storage)) {
            assert!(old.same_slot(current));
        }
        let fork = ready(exec.append_argmax(base.clone()).expect("conflicting"));
        for (old, current) in slots(&base.storage).into_iter().zip(slots(&fork.storage)) {
            assert!(!old.same_slot(current));
        }
        let fork = ready(exec.append_argmax(fork).expect("continue fork"));
        assert_eq!(fork.token_history(), next.token_history());
        assert_eq!(
            ready(exec.next_logits(&next).expect("next")),
            ready(exec.next_logits(&fork).expect("fork"))
        );
        assert_eq!(base.token_history(), &[1, 2, 3]);
        assert_eq!(ready(exec.next_logits(&base).expect("snapshot")), scores);
    }

    #[test]
    fn greedy_graph_records_one_append_in_place_and_releases_scratch() {
        let mut exec = conv_only();
        let mut reference = conv_only();
        let input = TokenChunk::all(&[1, 5, 12]);
        let prefix = ready(exec.prefill(input).expect("prefill"));
        let control = ready(
            reference
                .prefill(TokenChunk::all(&[1, 5, 12]))
                .expect("prefill"),
        );
        let control = ready(reference.append_argmax(control).expect("append"));
        let mut state = Rc::into_inner(prefix.storage).expect("exclusive prefix");
        let context = &exec.context;
        {
            let mut backend = context.borrow_backend().expect("backend");
            let mut scratch = Scratch::default();
            let before = exec.inference_work();
            assert_eq!(
                try_step(context, &mut *backend, &mut state, &mut scratch).expect("decline"),
                GreedyDecision::Declined
            );
            assert_eq!(exec.inference_work(), before);
            validate_storage(context, &state).expect("untouched prefix");
            let mut anchor = state.sampled.take().expect("device sample");
            let token = state.sampled_id.expect("winner");
            record(
                context,
                &mut *backend,
                &mut state,
                token,
                &mut anchor.buffer,
                &mut scratch,
            )
            .expect("record");
            assert_eq!(state.sampled_id, None);
            ready(backend.fence().expect("submit"));
            drop(scratch);
            let sample = ready(backend.read_f32_async(&anchor.buffer).expect("sample"));
            let expected =
                u16::try_from(control.storage.sampled_id.expect("id")).expect("small vocabulary");
            assert_eq!(sample, [f32::from(expected)]);
            state.sampled = Some(anchor);
            state.sampled_id = Some(u32::from(expected));
        }
        let next = publish(context, state).expect("valid recorded prefix");
        assert_eq!(next.token_history(), control.token_history());
        assert_eq!(exec.inference_work(), reference.inference_work());
        assert_eq!(
            ready(exec.next_logits(&next).expect("logits")),
            ready(reference.next_logits(&control).expect("logits"))
        );
        let next = ready(exec.append_argmax(next).expect("continue"));
        let control = ready(reference.append_argmax(control).expect("continue"));
        assert_eq!(
            ready(exec.next_logits(&next).expect("logits")),
            ready(reference.next_logits(&control).expect("logits"))
        );
    }

    #[test]
    fn greedy_graph_replay_advances_dense_metadata_once() {
        let mut exec = conv_only();
        let prefix = ready(exec.prefill(TokenChunk::all(&[1])).expect("prefill"));
        let mut state = Rc::into_inner(prefix.storage).expect("exclusive prefix");
        let token = state.sampled_id.expect("winner");
        let before = exec.inference_work();
        state.reserve_tokens(1).expect("reserve");
        replay(&exec.context, &mut state, token, 2).expect("replay");
        assert_eq!(state.sampled_id, None);
        assert_eq!(state.history.as_slice(), &[1, token]);
        assert_eq!(state.length, 2);
        let delta = exec.inference_work().since(before);
        assert_eq!(
            (delta.forward_passes, delta.token_positions_processed),
            (1, 1)
        );
    }

    #[test]
    fn greedy_graph_declines_paged_attention_before_mutating_the_prefix() {
        for window in [1, 3, 5] {
            let mut exec = hybrid(window);
            let prefix = ready(exec.prefill(TokenChunk::all(&[1])).expect("prefill"));
            let mut state = Rc::into_inner(prefix.storage).expect("exclusive prefix");
            for length in 2..=7 {
                let before = exec.inference_work();
                let token = state.sampled_id.expect("winner");
                let history = Rc::clone(&state.history);
                {
                    let mut backend = exec.context.borrow_backend().expect("backend");
                    let mut scratch = Scratch::default();
                    assert_eq!(
                        try_step(&exec.context, &mut *backend, &mut state, &mut scratch)
                            .expect("decline"),
                        GreedyDecision::Declined
                    );
                }
                assert_eq!(exec.inference_work(), before);
                assert!(Rc::ptr_eq(&history, &state.history));
                drop(history);
                let prefix = publish(&exec.context, state).expect("unchanged pages");
                let next = ready(exec.append_argmax(prefix).expect("eager append"));
                state = Rc::into_inner(next.storage).expect("exclusive prefix");
                assert_eq!(state.history.last(), Some(&token));
                assert_eq!(state.length, length);
                let delta = exec.inference_work().since(before);
                assert_eq!(
                    (delta.forward_passes, delta.token_positions_processed),
                    (1, 1)
                );
                validate_storage(&exec.context, &state).expect("correct live cache lengths");
            }
        }
    }
}
