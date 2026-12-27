//! A single bounded recording scope for an exclusively owned token prefix.

use minifield_engine_api::{GreedyDecision, GreedyStep};

use super::{
    ExecutorError, InferenceOps, LayerCache, LayerKind, ModelContext, PrefixStorage, Result,
    TokenId, TokenIds, append_tokens, execution::finish_append, scratch::Scratch,
};

pub(super) fn try_step<B: InferenceOps>(
    context: &ModelContext<B>,
    backend: &mut B,
    state: &mut PrefixStorage<B>,
    scratch: &mut Scratch<B::Buffer>,
) -> Result<GreedyDecision> {
    let token = state
        .sampled_id
        .ok_or(ExecutorError::InvalidArgument("missing greedy token"))?;
    let length = context.checked_length(state.length, 1)?;
    let config = context.config();
    let full = config.layers.contains(&LayerKind::FullAttention);
    let window = if config.layers.contains(&LayerKind::SlidingAttention) {
        config.sliding_window
    } else {
        None
    };
    let (dim, group) = if full || window.is_some() {
        (
            config.head_dim,
            config.attention_heads / config.key_value_heads,
        )
    } else {
        (0, 0)
    };
    let step = GreedyStep::new(
        &context.owner,
        context.weights.inner().config_sha256(),
        context.weights.inner().asset_sha256(),
        context.limits.max_logical_tokens,
        state.length,
        token,
        config.vocab_size,
        window,
        full,
        dim,
        group,
    )?;
    state
        .history
        .try_reserve(1)
        .map_err(|_| ExecutorError::ResourceLimit("token history allocation failed"))?;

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
        replay(context, state, token, length);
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
        true,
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
) {
    let config = context.config();
    for (layer, kind) in state.layers.iter_mut().zip(&config.layers) {
        if let LayerCache::Attention { length: active, .. } = layer {
            *active = if *kind == LayerKind::SlidingAttention {
                length.min(u64::from(
                    config.sliding_window.unwrap_or_default().saturating_sub(1),
                ))
            } else {
                length
            };
        }
    }
    state.sampled_id = None;
    finish_append(context, state, &[token], length, true);
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use crate::sequence::executor::{
        Rc, TokenChunk, TokenExecutor,
        storage::{publish, validate_storage},
        tests::{hybrid, ready},
    };

    #[test]
    fn greedy_graph_records_one_append_in_place_and_releases_scratch() {
        let mut exec = hybrid(2);
        let mut reference = hybrid(2);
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
    fn greedy_graph_replay_advances_full_and_sliding_metadata_once() {
        for window in [1, 3, 5] {
            let mut exec = hybrid(window);
            let prefix = ready(exec.prefill(TokenChunk::all(&[1])).expect("prefill"));
            let mut state = Rc::into_inner(prefix.storage).expect("exclusive prefix");
            for length in 2..=7 {
                let before = exec.inference_work();
                let token = state.sampled_id.expect("winner");
                replay(&exec.context, &mut state, token, length);
                assert_eq!(state.sampled_id, None);
                assert_eq!(state.history.last(), Some(&token));
                assert_eq!(state.length, length);
                let delta = exec.inference_work().since(before);
                assert_eq!(
                    (delta.forward_passes, delta.token_positions_processed),
                    (1, 1)
                );
                state.sampled_id = Some(token);
                validate_storage(&exec.context, &state).expect("correct live cache lengths");
            }
        }
    }
}
