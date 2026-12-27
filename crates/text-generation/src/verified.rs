//! Token generation with optional, reversible target verification.

use std::task::{Context, Poll, Waker};

use minifield_engine_api::{DecodeBatchOps, ExecutorError, TokenChunk, TokenExecutor, TokenId};
use minifield_executor_core::{SequenceExecutor, SequencePrefix, VerifyReadout, session::Sampling};

use crate::{
    Cancellation, GenerationError, ShadowTokenizer, StopReason, SuffixDraftConfig, SuffixDrafter,
    complete, ensure_context,
};

/// Raw token generation. `None` uses ordinary single-token appends, with no index.
/// Executors without row-local verification use the same ordinary path even
/// when drafting is requested. No proposal or accepted work is counted.
#[derive(Clone, Copy, Debug)]
pub struct VerifiedRequest<'a> {
    pub prompt_ids: &'a [TokenId],
    pub stop_token_ids: &'a [TokenId],
    pub max_context_tokens: usize,
    pub max_output_tokens: usize,
    pub sampling: Sampling,
    pub draft: Option<SuffixDraftConfig>,
}

/// Content-free target work, excluding prefill and ordinary appends.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct VerificationStats {
    /// Number of verification passes, including misses.
    pub proposals: usize,
    /// Draft inputs retained beyond the pending token.
    pub accepted: usize,
    /// Draft inputs discarded, including unvisited tails.
    pub rejected: usize,
    /// Number of passes at each input width, indexed by `width - 1`.
    pub widths: [usize; 16],
    /// Accepted draft tokens at each input width, indexed by `width - 1`.
    pub accepted_by_width: [usize; 16],
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VerifiedResult {
    pub generated_ids: Vec<TokenId>,
    pub stop_reason: StopReason,
    pub stats: VerificationStats,
}

/// Only completed work is visible. Stop tokens do not produce an event.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VerifiedEvent {
    Prefilled,
    Token(TokenId),
}

fn check(cancel: &mut impl Cancellation) -> Result<(), GenerationError> {
    if cancel.is_cancelled() {
        Err(GenerationError::Cancelled)
    } else {
        Ok(())
    }
}

pub(crate) async fn checkpoint(cancel: &mut impl Cancellation) -> Result<(), GenerationError> {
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

impl VerifiedRequest<'_> {
    fn validate<B: DecodeBatchOps>(
        &self,
        executor: &SequenceExecutor<B>,
    ) -> Result<usize, GenerationError> {
        let capacity = usize::try_from(executor.limits().max_logical_tokens).unwrap_or(usize::MAX);
        let limit = self.max_context_tokens.min(capacity);
        ensure_context(self.prompt_ids.len(), limit)?;
        let vocab = executor.config().vocab_size;
        self.sampling.validate(vocab as usize, limit as u64)?;
        if self.stop_token_ids.iter().any(|&id| id >= vocab) {
            return Err(ExecutorError::InvalidArgument("stop token outside vocabulary").into());
        }
        if self.max_output_tokens > 0 {
            if self.prompt_ids.is_empty() {
                return Err(ExecutorError::InvalidArgument(
                    "generation requires a nonempty prompt",
                )
                .into());
            }
            self.remaining(limit, 0)?;
        }
        Ok(limit)
    }

    fn greedy(&self) -> bool {
        self.sampling.temperature == 0.
            && (self.sampling.rep_window == 0 || self.sampling.rep_penalty.total_cmp(&1.).is_eq())
    }

    fn remaining(&self, limit: usize, emitted: usize) -> Result<usize, GenerationError> {
        let available = limit - self.prompt_ids.len() - emitted;
        if available == 0 {
            return Err(GenerationError::ContextLimit {
                required: limit.saturating_add(1),
                limit,
            });
        }
        Ok(available.min(self.max_output_tokens - emitted))
    }
}

// Decisions are private until the cache transaction succeeds. A bad later row
// must not erase earlier decisions or advance the stream past them.
#[derive(Default)]
struct Decisions {
    entries: [(TokenId, u64); 16],
    len: usize,
    error: Option<ExecutorError>,
}

impl Decisions {
    async fn publish(
        self,
        request: &VerifiedRequest<'_>,
        result: &mut VerifiedResult,
        rng: &mut u64,
        drafter: &mut Option<SuffixDrafter<'_>>,
        cancel: &mut impl Cancellation,
        mut emit: impl FnMut(TokenId),
    ) -> Result<bool, GenerationError> {
        for &(id, state) in &self.entries[..self.len] {
            check(cancel)?;
            if request.stop_token_ids.contains(&id) {
                *rng = state;
                result.stop_reason = StopReason::StopToken(id);
                return Ok(true);
            }
            result
                .generated_ids
                .try_reserve(1)
                .map_err(|_| ExecutorError::InvalidShape("generation output allocation failed"))?;
            result.generated_ids.push(id);
            *rng = state;
            emit(id);
            if result.generated_ids.len() == request.max_output_tokens {
                return Ok(true);
            }
            if self.len > 1 {
                checkpoint(cancel).await?;
            } else {
                check(cancel)?;
            }
            if let Some(index) = drafter {
                index.observe_task(id, cancel).await?;
            }
        }
        if let Some(error) = self.error {
            return Err(error.into());
        }
        Ok(false)
    }
}

async fn ordinary<B: DecodeBatchOps>(
    executor: &mut SequenceExecutor<B>,
    prefix: &SequencePrefix<B>,
    request: &VerifiedRequest<'_>,
    mut stream: u64,
    cancel: &mut impl Cancellation,
) -> Result<Decisions, GenerationError> {
    let id = if request.greedy() {
        executor
            .sampled_token(prefix)?
            .ok_or(ExecutorError::BackendFailure("prefix has no greedy sample"))?
    } else {
        let scores = complete(&mut executor.next_logits(prefix)?, cancel).await?;
        request
            .sampling
            .sample(&scores, prefix.token_history().iter().copied(), &mut stream)?
    };
    let mut decisions = Decisions::default();
    decisions.entries[0] = (id, stream);
    decisions.len = 1;
    Ok(decisions)
}

async fn verify<B: DecodeBatchOps>(
    executor: &SequenceExecutor<B>,
    prefix: &mut SequencePrefix<B>,
    inputs: &[TokenId],
    request: &VerifiedRequest<'_>,
    mut stream: u64,
    cancel: &mut impl Cancellation,
) -> Result<Decisions, GenerationError> {
    let greedy = request.greedy();
    let mode = if greedy {
        VerifyReadout::Greedy
    } else {
        VerifyReadout::Scores
    };
    let batch = complete(&mut executor.verify_tokens(prefix, inputs, mode)?, cancel).await?;
    let mut decisions = Decisions::default();
    for row in 0..inputs.len() {
        check(cancel)?;
        let choice = if greedy {
            batch.greedy(row)
        } else {
            batch.scores(row).and_then(|scores| {
                let history = prefix
                    .token_history()
                    .iter()
                    .chain(&inputs[..=row])
                    .copied();
                request.sampling.sample(scores, history, &mut stream)
            })
        };
        let id = match choice {
            Ok(id) => id,
            Err(error) if row == 0 => return Err(error.into()),
            Err(error) => {
                decisions.error = Some(error);
                break;
            }
        };
        decisions.entries[row] = (id, stream);
        decisions.len += 1;
        if request.stop_token_ids.contains(&id) || inputs.get(row + 1) != Some(&id) {
            break;
        }
    }
    // Each valid decision needs its predicting input, never its own output.
    let keep = decisions.len;
    *prefix = complete(&mut executor.commit_verified(batch, keep)?, cancel).await?;
    Ok(decisions)
}

/// Run [`generate_verified_task`] to completion on a synchronous host.
///
/// # Errors
/// Returns the same errors as [`generate_verified_task`].
pub fn generate_verified<B: DecodeBatchOps>(
    executor: &mut SequenceExecutor<B>,
    request: &VerifiedRequest<'_>,
    rng: &mut u64,
    tokenizer: Option<&dyn ShadowTokenizer>,
    cancel: &mut impl Cancellation,
    observer: &mut impl FnMut(VerifiedEvent, &SequenceExecutor<B>),
) -> Result<VerifiedResult, GenerationError> {
    let mut task = std::pin::pin!(generate_verified_task(
        executor, request, rng, tokenizer, cancel, observer
    ));
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        match task.as_mut().poll(&mut cx) {
            Poll::Pending => std::thread::yield_now(),
            Poll::Ready(result) => return result,
        }
    }
}

/// Generate from a fresh prompt, publishing the stream state for each emitted
/// token and for a sampled terminal stop. Dropping the future discards pending
/// work. Yield to the host on each pending poll.
///
/// # Errors
/// Returns admission, context, tokenizer, sampling, cancellation or execution
/// errors. Previously published tokens and their stream state remain valid.
pub async fn generate_verified_task<B: DecodeBatchOps>(
    executor: &mut SequenceExecutor<B>,
    request: &VerifiedRequest<'_>,
    rng: &mut u64,
    tokenizer: Option<&dyn ShadowTokenizer>,
    cancel: &mut impl Cancellation,
    observer: &mut impl FnMut(VerifiedEvent, &SequenceExecutor<B>),
) -> Result<VerifiedResult, GenerationError> {
    generate_verified_with_state(
        executor,
        request,
        rng,
        tokenizer,
        cancel,
        observer,
        &mut |_, _, _| {},
    )
    .await
    .map(|(result, _)| result)
}

/// Inspect committed rounds and take ownership of the final cache prefix.
/// The round observer borrows the actual target inputs, the number of accepted
/// draft tokens (excluding the leading pending token), and the resulting prefix.
/// This is cache progress, not publication: only [`VerifiedEvent::Token`] signals
/// an emitted token. Ordinary decoding has no verification rounds.
///
/// A zero budget returns no prefix. A stop returns the prefix through the last
/// emitted token. At the output limit the last emitted token is still pending;
/// append it once before requesting the next prediction.
///
/// # Errors
/// As for [`generate_verified_task`]. No final prefix is returned on failure.
pub async fn generate_verified_with_state<B: DecodeBatchOps>(
    executor: &mut SequenceExecutor<B>,
    request: &VerifiedRequest<'_>,
    rng: &mut u64,
    tokenizer: Option<&dyn ShadowTokenizer>,
    cancel: &mut impl Cancellation,
    observer: &mut impl FnMut(VerifiedEvent, &SequenceExecutor<B>),
    rounds: &mut impl FnMut(&[TokenId], usize, &SequencePrefix<B>),
) -> Result<(VerifiedResult, Option<SequencePrefix<B>>), GenerationError> {
    generate_from(
        executor,
        request,
        PromptBoundary::Complete,
        rng,
        tokenizer,
        cancel,
        (observer, rounds),
    )
    .await
}

/// Generate with the final prompt ID as the first pending input. Use this when
/// measuring every output decision after [`VerifiedEvent::Prefilled`]. Pass
/// the **entire** prompt, including the pending ID, in [`VerifiedRequest`].
///
/// A one-token prompt prefills an empty prefix. The pending token is consumed
/// by an ordinary known-token append or as the first input of a verification
/// block of at most 16 rows. It is prompt history, not an emitted output.
/// Output and context limits, cancellation, stop handling and the returned
/// prefix follow [`generate_verified_with_state`]. A zero budget does no work.
///
/// # Errors
/// As for [`generate_verified_with_state`]. Positive output requires a nonempty prompt.
pub async fn generate_verified_from_pending<B: DecodeBatchOps>(
    executor: &mut SequenceExecutor<B>,
    request: &VerifiedRequest<'_>,
    rng: &mut u64,
    tokenizer: Option<&dyn ShadowTokenizer>,
    cancel: &mut impl Cancellation,
    observer: &mut impl FnMut(VerifiedEvent, &SequenceExecutor<B>),
    rounds: &mut impl FnMut(&[TokenId], usize, &SequencePrefix<B>),
) -> Result<(VerifiedResult, Option<SequencePrefix<B>>), GenerationError> {
    generate_from(
        executor,
        request,
        PromptBoundary::LastPending,
        rng,
        tokenizer,
        cancel,
        (observer, rounds),
    )
    .await
}

enum PromptBoundary {
    Complete,
    LastPending,
}

async fn generate_from<B: DecodeBatchOps>(
    executor: &mut SequenceExecutor<B>,
    request: &VerifiedRequest<'_>,
    boundary: PromptBoundary,
    rng: &mut u64,
    tokenizer: Option<&dyn ShadowTokenizer>,
    cancel: &mut impl Cancellation,
    (observer, rounds): (
        &mut impl FnMut(VerifiedEvent, &SequenceExecutor<B>),
        &mut impl FnMut(&[TokenId], usize, &SequencePrefix<B>),
    ),
) -> Result<(VerifiedResult, Option<SequencePrefix<B>>), GenerationError> {
    check(cancel)?;
    let limit = request.validate(executor)?;
    let mut result = VerifiedResult {
        generated_ids: Vec::new(),
        stop_reason: StopReason::MaxOutputTokens,
        stats: VerificationStats::default(),
    };
    if request.max_output_tokens == 0 {
        return Ok((result, None));
    }
    // The pending ID is outside the chunk validated by executor.prefill.
    let prompt = request.prompt_ids;
    let final_id = prompt[prompt.len() - 1];
    if matches!(boundary, PromptBoundary::LastPending) && final_id >= executor.config().vocab_size {
        return Err(ExecutorError::InvalidArgument("pending token outside vocabulary").into());
    }
    let mut drafter = if let Some(config) = request.draft {
        let vocab = executor.config().vocab_size as usize;
        if executor.supports_batched_verification() {
            let mut index = SuffixDrafter::new(config, vocab, tokenizer)?;
            index.reset_task(request.prompt_ids, cancel).await?;
            Some(index)
        } else {
            SuffixDrafter::validate_config(config, vocab)?;
            None
        }
    } else {
        None
    };
    let prefill = match boundary {
        PromptBoundary::Complete => prompt,
        PromptBoundary::LastPending => &prompt[..prompt.len() - 1],
    };
    let mut prefix = complete(&mut executor.prefill(TokenChunk::all(prefill))?, cancel).await?;
    observer(VerifiedEvent::Prefilled, executor);
    check(cancel)?;
    let mut stream = request.sampling.seed.unwrap_or(*rng);
    loop {
        let emitted = result.generated_ids.len();
        let remaining = request.remaining(limit, emitted)?;
        // Pending IDs already belong to the drafter's history, not the target cache.
        let pending = result.generated_ids.last().copied().unwrap_or(final_id);
        let decisions = if emitted == 0 && matches!(boundary, PromptBoundary::Complete) {
            ordinary(executor, &prefix, request, stream, cancel).await?
        } else if let Some(index) = &drafter {
            let mut inputs = [0; 16];
            inputs[0] = pending;
            let cap = (remaining - 1).min(15);
            let count = index
                .propose_task(&mut inputs[1..=cap], cap, cancel)
                .await?;
            let inputs = &inputs[..=count];
            let block = verify(executor, &mut prefix, inputs, request, stream, cancel).await?;
            let accepted = block.len - 1;
            result.stats.proposals += 1;
            result.stats.widths[count] += 1;
            result.stats.accepted_by_width[count] += accepted;
            result.stats.accepted += accepted;
            result.stats.rejected += count - accepted;
            rounds(inputs, accepted, &prefix);
            block
        } else {
            // The final prompt ID is caller-supplied, not the prefill's argmax.
            let mut append = if emitted != 0 && request.greedy() {
                executor.append_argmax(prefix)?
            } else {
                executor.append_known(&prefix, TokenChunk::all(&[pending]))?
            };
            prefix = complete(&mut append, cancel).await?;
            ordinary(executor, &prefix, request, stream, cancel).await?
        };
        if decisions
            .publish(request, &mut result, rng, &mut drafter, cancel, |id| {
                observer(VerifiedEvent::Token(id), executor);
            })
            .await?
        {
            return Ok((result, Some(prefix)));
        }
        stream = *rng;
    }
}
