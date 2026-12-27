//! A single bounded recording scope for an exclusively owned token prefix.

use minifield_engine_api::{GreedyDecision, GreedyStep};

use super::{
    ExecutorError, InferenceOps, LayerCache, ModelContext, PrefixStorage, Result, TokenId,
    TokenIds, append_tokens, execution::finish_append, scratch::Scratch,
};

pub(super) fn try_step<B: InferenceOps>(
    context: &ModelContext<B>,
    backend: &mut B,
    state: &mut PrefixStorage<B>,
    scratch: &mut Scratch<B::Buffer>,
) -> Result<GreedyDecision> {
    // A captured step binds addresses across appends. Both CoW pages and
    // packed slots can change backing even with exclusive prefix ownership.
    if !state
        .layers
        .iter()
        .all(|layer| matches!(layer, LayerCache::Conv { .. }))
        // Split projections and tied gathers don't support graph recording,
        // including after a verified commit that materialized full logits.
        || context.weights.has_prepared_head()
        || state.next_logits.as_ref().is_none()
    {
        return Ok(GreedyDecision::Declined);
    }
    let token = state
        .sampled_id
        .ok_or(ExecutorError::InvalidArgument("missing greedy token"))?;
    let length = context.checked_length(state.length, 1)?;
    let config = context.config();
    let step = GreedyStep::new(
        &context.owner,
        context.weights.inner().config_sha256(),
        context.weights.inner().asset_sha256(),
        context.limits.max_logical_tokens,
        state.length,
        token,
        config.vocab_size,
        None,
        false,
        0,
        0,
    )?;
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
        state,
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
    state.sampled_id = None;
    finish_append(context, state, &[token], length, true, false)
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use crate::sequence::executor::{
        Rc, TokenChunk, TokenExecutor,
        storage::{publish, validate_storage},
        tests::{conv_only, hybrid, ready},
    };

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
