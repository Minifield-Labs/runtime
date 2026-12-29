//! Opt-in schema-constrained greedy verification over the existing executor.

mod suffix;

pub use suffix::SuffixDrafter;

use std::task::{Context, Poll, Waker};

use minifield_engine_api::{
    CompletionPoll, DecodeBatchOps, DecodeConstraint, ExecutorError, InferenceCompletion,
    TokenChunk, TokenExecutor, TokenId,
};
use minifield_executor_core::{SequenceExecutor, SequencePrefix, VerifyReadout};
use minifield_text_generation::{
    Cancellation, GenerationError, StopReason, VerificationStats, VerifiedEvent, VerifiedRequest,
    VerifiedResult,
};

use crate::SchemaGrammar;

const MAX_DRAFTS: usize = 15;

fn check(cancel: &mut impl Cancellation) -> Result<(), GenerationError> {
    if cancel.is_cancelled() {
        Err(GenerationError::Cancelled)
    } else {
        Ok(())
    }
}

async fn checkpoint(cancel: &mut impl Cancellation) -> Result<(), GenerationError> {
    let mut yielded = false;
    std::future::poll_fn(|cx| {
        check(cancel)?;
        if yielded {
            return Poll::Ready(Ok(()));
        }
        yielded = true;
        cx.waker().wake_by_ref();
        Poll::Pending
    })
    .await
}

async fn complete<T: InferenceCompletion, C: Cancellation>(
    completion: &mut T,
    cancellation: &mut C,
) -> Result<T::Output, GenerationError> {
    std::future::poll_fn(|context| {
        if cancellation.is_cancelled() {
            return Poll::Ready(
                completion
                    .cancel()
                    .map_err(GenerationError::from)
                    .and(Err(GenerationError::Cancelled)),
            );
        }
        match completion.poll_step() {
            CompletionPoll::Pending => {
                context.waker().wake_by_ref();
                Poll::Pending
            }
            CompletionPoll::Ready(result) => Poll::Ready(result.map_err(GenerationError::from)),
        }
    })
    .await
}

fn ensure_context(required: usize, limit: usize) -> Result<(), GenerationError> {
    if required > limit {
        return Err(GenerationError::ContextLimit { required, limit });
    }
    Ok(())
}

fn greedy(request: &VerifiedRequest<'_>) -> bool {
    request.sampling.temperature == 0.
        && (request.sampling.rep_window == 0 || request.sampling.rep_penalty.total_cmp(&1.).is_eq())
}

fn remaining(
    request: &VerifiedRequest<'_>,
    limit: usize,
    emitted: usize,
) -> Result<usize, GenerationError> {
    let available = limit
        .checked_sub(request.prompt_ids.len())
        .and_then(|value| value.checked_sub(emitted))
        .ok_or(GenerationError::ContextLimit {
            required: limit.saturating_add(1),
            limit,
        })?;
    if available == 0 {
        return Err(GenerationError::ContextLimit {
            required: limit.saturating_add(1),
            limit,
        });
    }
    Ok(available.min(request.max_output_tokens - emitted))
}

fn validate_request<B: DecodeBatchOps>(
    executor: &SequenceExecutor<B>,
    request: &VerifiedRequest<'_>,
) -> Result<usize, GenerationError> {
    let capacity = usize::try_from(executor.limits().max_logical_tokens).unwrap_or(usize::MAX);
    let limit = request.max_context_tokens.min(capacity);
    ensure_context(request.prompt_ids.len(), limit)?;
    let vocab = executor.config().vocab_size;
    request.sampling.validate(vocab as usize, limit as u64)?;
    if request.stop_token_ids.iter().any(|&id| id >= vocab) {
        return Err(ExecutorError::InvalidArgument("stop token outside vocabulary").into());
    }
    if request.max_output_tokens > 0 {
        if request.prompt_ids.is_empty() {
            return Err(
                ExecutorError::InvalidArgument("generation requires a nonempty prompt").into(),
            );
        }
        remaining(request, limit, 0)?;
    }
    Ok(limit)
}

fn validate_schema<B: DecodeBatchOps>(
    executor: &SequenceExecutor<B>,
    request: &VerifiedRequest<'_>,
    grammar: &SchemaGrammar,
    cancel: &mut impl Cancellation,
) -> Result<usize, GenerationError> {
    check(cancel)?;
    if !greedy(request) {
        return Err(ExecutorError::Unsupported(
            "schema-constrained generation requires greedy sampling",
        )
        .into());
    }
    if grammar.vocab_size() != executor.config().vocab_size as usize {
        return Err(ExecutorError::InvalidArgument(
            "schema grammar vocabulary size differs from executor",
        )
        .into());
    }
    validate_request(executor, request)
}

async fn schema_drafter<B: DecodeBatchOps>(
    executor: &SequenceExecutor<B>,
    request: &VerifiedRequest<'_>,
    cancel: &mut impl Cancellation,
) -> Result<Option<SuffixDrafter>, GenerationError> {
    let Some(config) = request.draft else {
        return Ok(None);
    };
    if config.consensus_min_single.is_some() || config.digit_token_base.is_some() {
        return Err(ExecutorError::Unsupported(
            "schema-constrained generation requires consensus_min_single and digit_token_base unset",
        )
        .into());
    }
    if config.proposal_limit > MAX_DRAFTS {
        return Err(ExecutorError::InvalidArgument("schema proposal limit exceeds 15").into());
    }
    let vocab = executor.config().vocab_size as usize;
    if executor.supports_batched_verification() {
        let mut drafter = SuffixDrafter::new(config.history_capacity, vocab)?;
        drafter.reset_task(request.prompt_ids, cancel).await?;
        Ok(Some(drafter))
    } else {
        SuffixDrafter::validate_config(config.history_capacity, vocab)?;
        Ok(None)
    }
}

fn select_masked(
    scores: &[f32],
    mask: &[u64],
    stops: &[TokenId],
    eos: TokenId,
    exclude_stops: bool,
) -> Result<TokenId, ExecutorError> {
    if mask.len() != scores.len().div_ceil(64) {
        return Err(ExecutorError::InvalidArgument(
            "schema mask width differs from vocabulary",
        ));
    }
    let mut best: Option<(TokenId, f32)> = None;
    for (index, &score) in scores.iter().enumerate() {
        if !score.is_finite() {
            return Err(ExecutorError::BackendFailure(
                "non-finite score during schema selection",
            ));
        }
        if mask[index / 64] & (1_u64 << (index % 64)) == 0 {
            continue;
        }
        let id =
            TokenId::try_from(index).map_err(|_| ExecutorError::Overflow("schema token index"))?;
        if exclude_stops && (id == eos || stops.contains(&id)) {
            continue;
        }
        match best {
            Some((_, value)) if score <= value => {}
            _ => best = Some((id, score)),
        }
    }
    best.map(|(id, _)| id).ok_or(ExecutorError::InvalidArgument(
        "schema constraint has no allowed token",
    ))
}

fn unique_allowed(grammar: &mut SchemaGrammar) -> Option<TokenId> {
    let mask = grammar.allowed();
    let vocab = grammar.vocab_size();
    let eos = grammar.eos();
    let mut found = None;
    let mut count = 0_usize;
    for (word_index, &word) in mask.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let id = word_index * 64 + bit;
            if id >= vocab {
                continue;
            }
            let Ok(token) = TokenId::try_from(id) else {
                continue;
            };
            count += 1;
            if count > 1 {
                return None;
            }
            found = Some(token);
        }
    }
    found.filter(|&token| token != eos)
}

/// Refine suffix drafts against `grammar` without mutating its committed state.
///
/// `drafts[..proposed]` is simulated on a private cursor; the first illegal
/// draft cuts the predicted prefix. Remaining capacity up to
/// `min(drafts.len(), 15)` is then filled only when exactly one token is
/// allowed, counting EOS as a legal alternative. EOS is never added. Returns
/// the new draft count.
///
/// # Errors
/// Rejects `proposed` above the bounded capacity.
pub fn refine_drafts(
    grammar: &SchemaGrammar,
    drafts: &mut [TokenId],
    proposed: usize,
) -> Result<usize, GenerationError> {
    refine_drafts_impl(grammar, drafts, proposed, false)
}

// Masked generation uses this stricter mode: a legal proposed token at an
// ambiguous state is kept as the last draft, and neither further proposals
// nor forced fills are appended past that uncertain branch.
fn refine_for_generation(
    grammar: &SchemaGrammar,
    drafts: &mut [TokenId],
    proposed: usize,
) -> Result<usize, GenerationError> {
    refine_drafts_impl(grammar, drafts, proposed, true)
}

fn refine_drafts_impl(
    grammar: &SchemaGrammar,
    drafts: &mut [TokenId],
    proposed: usize,
    stop_at_uncertainty: bool,
) -> Result<usize, GenerationError> {
    let capacity = drafts.len().min(MAX_DRAFTS);
    if proposed > capacity {
        return Err(
            ExecutorError::InvalidArgument("proposed drafts exceed schema draft capacity").into(),
        );
    }
    if capacity == 0 {
        return Ok(0);
    }
    let mut cursor = grammar.clone();
    if cursor.finished() {
        return Ok(0);
    }
    let mut len = 0_usize;
    for &token in drafts.iter().take(proposed) {
        let unique = !stop_at_uncertainty || unique_allowed(&mut cursor).is_some();
        if !cursor.try_advance(token) {
            break;
        }
        len += 1;
        if !unique {
            return Ok(len);
        }
    }
    while len < capacity {
        let Some(token) = unique_allowed(&mut cursor) else {
            break;
        };
        if !cursor.try_advance(token) {
            break;
        }
        drafts[len] = token;
        len += 1;
    }
    Ok(len)
}

fn prepare_drafts(
    index: &SuffixDrafter,
    grammar: &SchemaGrammar,
    remaining: usize,
    stops: &[TokenId],
    drafts: &mut [TokenId],
) -> Result<usize, GenerationError> {
    let capacity = drafts.len().min(remaining);
    let drafts = &mut drafts[..capacity];
    let proposed = index.propose(drafts);
    let refined = refine_for_generation(grammar, drafts, proposed)?;
    let eos = grammar.eos();
    let mut count = 0_usize;
    for &token in &drafts[..refined] {
        if token == eos || stops.contains(&token) {
            break;
        }
        count += 1;
    }
    Ok(count)
}

#[derive(Default)]
struct Decisions {
    entries: [TokenId; 16],
    len: usize,
    error: Option<ExecutorError>,
}

async fn schema_ordinary<B: DecodeBatchOps>(
    executor: &mut SequenceExecutor<B>,
    prefix: &SequencePrefix<B>,
    request: &VerifiedRequest<'_>,
    grammar: &mut SchemaGrammar,
    cancel: &mut impl Cancellation,
) -> Result<Decisions, GenerationError> {
    let scores = complete(&mut executor.next_logits(prefix)?, cancel).await?;
    let complete = grammar.complete();
    let mask = grammar.allowed();
    let id = select_masked(
        &scores,
        &mask,
        request.stop_token_ids,
        grammar.eos(),
        !complete,
    )?;
    let mut decisions = Decisions::default();
    decisions.entries[0] = id;
    decisions.len = 1;
    Ok(decisions)
}

async fn schema_verify<B: DecodeBatchOps>(
    executor: &SequenceExecutor<B>,
    prefix: &mut SequencePrefix<B>,
    inputs: &[TokenId],
    request: &VerifiedRequest<'_>,
    grammar: &SchemaGrammar,
    cancel: &mut impl Cancellation,
) -> Result<Decisions, GenerationError> {
    let batch = complete(
        &mut executor.verify_tokens(prefix, inputs, VerifyReadout::Scores)?,
        cancel,
    )
    .await?;
    let mut decisions = Decisions::default();
    let mut cursor = grammar.clone();
    for row in 0..inputs.len() {
        check(cancel)?;
        let complete = cursor.complete();
        let mask = cursor.allowed();
        let scores = match batch.scores(row) {
            Ok(scores) => scores,
            Err(error) => {
                if row == 0 {
                    return Err(error.into());
                }
                decisions.error = Some(error);
                break;
            }
        };
        let id = match select_masked(
            scores,
            &mask,
            request.stop_token_ids,
            grammar.eos(),
            !complete,
        ) {
            Ok(id) => id,
            Err(error) => {
                if row == 0 {
                    return Err(error.into());
                }
                decisions.error = Some(error);
                break;
            }
        };
        let stop = id == grammar.eos() || request.stop_token_ids.contains(&id);
        decisions.entries[row] = id;
        decisions.len += 1;
        if stop {
            break;
        }
        cursor.advance(id);
        if cursor.finished() || inputs.get(row + 1) != Some(&id) {
            break;
        }
    }
    let keep = decisions.len;
    *prefix = complete(&mut executor.commit_verified(batch, keep)?, cancel).await?;
    Ok(decisions)
}

async fn schema_publish(
    decisions: Decisions,
    request: &VerifiedRequest<'_>,
    result: &mut VerifiedResult,
    drafter: &mut Option<SuffixDrafter>,
    grammar: &mut SchemaGrammar,
    cancel: &mut impl Cancellation,
    mut emit: impl FnMut(TokenId),
) -> Result<bool, GenerationError> {
    for &id in &decisions.entries[..decisions.len] {
        check(cancel)?;
        let eos = grammar.eos();
        if id == eos || request.stop_token_ids.contains(&id) {
            result.stop_reason = StopReason::StopToken(id);
            return Ok(true);
        }
        result
            .generated_ids
            .try_reserve(1)
            .map_err(|_| ExecutorError::InvalidShape("generation output allocation failed"))?;
        result.generated_ids.push(id);
        emit(id);
        grammar.advance(id);
        if grammar.finished() {
            result.stop_reason = StopReason::ConstraintComplete;
            return Ok(true);
        }
        if result.generated_ids.len() == request.max_output_tokens {
            if grammar.complete() {
                result.stop_reason = StopReason::MaxOutputTokens;
                return Ok(true);
            }
            return Err(ExecutorError::InvalidArgument(
                "schema document incomplete at output budget",
            )
            .into());
        }
        if decisions.len > 1 {
            checkpoint(cancel).await?;
        } else {
            check(cancel)?;
        }
        if let Some(index) = drafter {
            index.observe(id)?;
        }
    }
    if let Some(error) = decisions.error {
        return Err(error.into());
    }
    Ok(false)
}

/// Generate greedily under a schema. Each refined suffix is scored by one
/// `verify_tokens(..., VerifyReadout::Scores)` batch with a separate mask per
/// row. Without drafting or row-local verification the same masks apply to
/// single-token appends. Only emitted tokens advance the supplied grammar.
///
/// # Errors
/// Returns admission, context, sampling, cancellation or execution errors.
/// Stop IDs are eligible only at a complete root. Exhausting the token budget
/// before the document is complete is an error.
pub async fn generate_schema_verified_task<B: DecodeBatchOps>(
    executor: &mut SequenceExecutor<B>,
    request: &VerifiedRequest<'_>,
    grammar: &mut SchemaGrammar,
    cancel: &mut impl Cancellation,
    observer: &mut impl FnMut(VerifiedEvent, &SequenceExecutor<B>),
) -> Result<VerifiedResult, GenerationError> {
    let limit = validate_schema(executor, request, grammar, cancel)?;
    let mut result = VerifiedResult {
        generated_ids: Vec::new(),
        stop_reason: StopReason::MaxOutputTokens,
        stats: VerificationStats::default(),
    };
    if request.max_output_tokens == 0 {
        if !grammar.complete() {
            return Err(ExecutorError::InvalidArgument(
                "schema document incomplete at output budget",
            )
            .into());
        }
        result.stop_reason = StopReason::ConstraintComplete;
        return Ok(result);
    }
    if grammar.finished() {
        result.stop_reason = StopReason::ConstraintComplete;
        return Ok(result);
    }
    let prompt = request.prompt_ids;
    let mut drafter = schema_drafter(executor, request, cancel).await?;
    let mut prefix = complete(&mut executor.prefill(TokenChunk::all(prompt))?, cancel).await?;
    observer(VerifiedEvent::Prefilled, executor);
    check(cancel)?;
    loop {
        let emitted = result.generated_ids.len();
        let remaining = remaining(request, limit, emitted)?;
        let decisions = if emitted == 0 {
            schema_ordinary(executor, &prefix, request, grammar, cancel).await?
        } else if let Some(index) = &drafter {
            let mut inputs = [0; 16];
            inputs[0] = result.generated_ids[emitted - 1];
            let draft_limit = request
                .draft
                .map_or(0, |config| config.proposal_limit.min(MAX_DRAFTS));
            let cap = (remaining - 1).min(draft_limit);
            let count = prepare_drafts(
                index,
                grammar,
                cap,
                request.stop_token_ids,
                &mut inputs[1..],
            )?;
            let block = schema_verify(
                executor,
                &mut prefix,
                &inputs[..=count],
                request,
                grammar,
                cancel,
            )
            .await?;
            let accepted = block.len - 1;
            result.stats.proposals += 1;
            result.stats.widths[count] += 1;
            result.stats.accepted_by_width[count] += accepted;
            result.stats.accepted += accepted;
            result.stats.rejected += count - accepted;
            block
        } else {
            let pending = result.generated_ids[emitted - 1];
            let mut append = executor.append_known(&prefix, TokenChunk::all(&[pending]))?;
            prefix = complete(&mut append, cancel).await?;
            schema_ordinary(executor, &prefix, request, grammar, cancel).await?
        };
        if schema_publish(
            decisions,
            request,
            &mut result,
            &mut drafter,
            grammar,
            cancel,
            |id| observer(VerifiedEvent::Token(id), executor),
        )
        .await?
        {
            return Ok(result);
        }
    }
}

/// Run [`generate_schema_verified_task`] to completion on a synchronous host.
///
/// # Errors
/// Returns the same errors as [`generate_schema_verified_task`].
pub fn generate_schema_verified<B: DecodeBatchOps>(
    executor: &mut SequenceExecutor<B>,
    request: &VerifiedRequest<'_>,
    grammar: &mut SchemaGrammar,
    cancel: &mut impl Cancellation,
    observer: &mut impl FnMut(VerifiedEvent, &SequenceExecutor<B>),
) -> Result<VerifiedResult, GenerationError> {
    let mut task = std::pin::pin!(generate_schema_verified_task(
        executor, request, grammar, cancel, observer
    ));
    let mut context = Context::from_waker(Waker::noop());
    loop {
        match task.as_mut().poll(&mut context) {
            Poll::Pending => std::thread::yield_now(),
            Poll::Ready(result) => return result,
        }
    }
}
