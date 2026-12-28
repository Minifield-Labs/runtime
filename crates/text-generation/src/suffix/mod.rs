//! CPU-only predictions. Only reset and observation change committed state.
mod index;
mod numeric;
mod shadow;
#[cfg(test)]
mod tests;

use crate::{Cancellation, ExecutorError, GenerationError, NeverCancel, TokenId};
use index::Index;
use numeric::Progression;
use shadow::Shadow;
pub use shadow::ShadowTokenizer;

const LIMIT: usize = 15;
type Result<T, E = GenerationError> = std::result::Result<T, E>;

fn invalid(message: &'static str) -> GenerationError {
    ExecutorError::InvalidArgument(message).into()
}

fn reserved<T>(count: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(count)
        .map_err(|_| invalid("suffix storage exceeds allocation limit"))?;
    Ok(v)
}

async fn pause(i: usize, cancel: &mut impl Cancellation) -> Result<()> {
    if i != 0 && i.is_multiple_of(1024) {
        crate::verified::checkpoint(cancel).await?;
    }
    Ok(())
}

// CPU-only tasks suspend exclusively at cooperative slice boundaries.
fn finish<T>(task: impl Future<Output = T>) -> T {
    use std::task::{Context, Poll, Waker};
    let mut task = std::pin::pin!(task);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(value) = task.as_mut().poll(&mut cx) {
            return value;
        }
    }
}

/// Bounds and independent, explicit prediction options for suffix drafting.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SuffixDraftConfig {
    /// Maximum IDs held in the rolling CPU index. Must be positive.
    pub history_capacity: usize,
    /// Maximum predicted IDs per verification, from zero through fifteen.
    pub proposal_limit: usize,
    /// Require all continuations to agree, or this many matched tokens for a sole source.
    pub consensus_min_single: Option<usize>,
    /// Contiguous token IDs for decimal zero through nine, starting at this ID.
    pub digit_token_base: Option<TokenId>,
}

impl Default for SuffixDraftConfig {
    fn default() -> Self {
        Self {
            history_capacity: 1 << 18,
            proposal_limit: LIMIT,
            consensus_min_single: None,
            digit_token_base: None,
        }
    }
}

/// Request-local, bounded token index. The original prompt is borrowed for lazy shadow construction.
pub struct SuffixDrafter<'a> {
    config: SuffixDraftConfig,
    vocab_size: usize,
    prompt: &'a [TokenId],
    offset: usize,
    ids: Vec<TokenId>,
    index: Index,
    numeric: Progression,
    shadow: Shadow<'a>,
}

impl<'a> SuffixDrafter<'a> {
    /// Create an empty drafter. A tokenizer enables lazy JSON-escaped copying.
    ///
    /// # Errors
    /// Rejects invalid bounds, an invalid decimal range or failed reservation.
    pub fn new(
        config: SuffixDraftConfig,
        vocab_size: usize,
        tokenizer: Option<&'a dyn ShadowTokenizer>,
    ) -> Result<Self> {
        Self::validate_config(config, vocab_size)?;
        // Short requests need not initialize two full default-sized tables.
        let initial = config.history_capacity.min(64);
        Ok(Self {
            config,
            vocab_size,
            prompt: &[],
            offset: 0,
            ids: reserved(initial)?,
            index: Index::new(initial)?,
            numeric: Progression::default(),
            shadow: Shadow::new(tokenizer),
        })
    }

    pub(crate) fn validate_config(config: SuffixDraftConfig, vocab_size: usize) -> Result<()> {
        let capacity = config.history_capacity;
        if capacity == 0
            || config.proposal_limit > LIMIT
            || vocab_size == 0
            || TokenId::try_from(vocab_size - 1).is_err()
        {
            return Err(invalid(
                "invalid suffix history, proposal limit or vocabulary size",
            ));
        }
        if config.digit_token_base.is_some_and(|base| {
            base.checked_add(9)
                .is_none_or(|id| id as usize >= vocab_size)
        }) {
            return Err(invalid("decimal token range exceeds vocabulary"));
        }
        if capacity > isize::MAX as usize / size_of::<usize>() {
            return Err(invalid("suffix capacity overflow"));
        }
        Ok(())
    }

    /// The absolute prompt length, independent of rollover.
    #[must_use]
    pub fn prompt_len(&self) -> usize {
        self.prompt.len()
    }

    /// Replace all prior request state with an already-tokenized prompt.
    ///
    /// # Errors
    /// Rejects prompt IDs outside the admitted vocabulary.
    pub fn reset(&mut self, prompt: &'a [TokenId]) -> Result<()> {
        finish(self.reset_task(prompt, &mut NeverCancel))
    }

    pub(crate) async fn reset_task(
        &mut self,
        prompt: &'a [TokenId],
        cancel: &mut impl Cancellation,
    ) -> Result<()> {
        for (i, &id) in prompt.iter().enumerate() {
            self.validate(id)?;
            pause(i, cancel).await?;
        }
        self.grow(prompt.len().min(self.config.history_capacity))?;
        self.prompt = prompt;
        self.shadow.reset();
        self.offset = prompt.len().saturating_sub(self.config.history_capacity);
        self.ids.clear();
        self.ids.extend_from_slice(&prompt[self.offset..]);
        // Use the same probe geometry regardless of earlier requests.
        self.index.reset(
            self.ids
                .len()
                .max(64)
                .next_power_of_two()
                .min(self.config.history_capacity),
        );
        self.rebuild(cancel).await
    }

    // Grow geometrically, rebuilding the tables from retained IDs immediately
    // afterwards. Capacity does not shrink between requests.
    fn grow(&mut self, required: usize) -> Result<()> {
        if required > self.index.capacity() {
            let size = required
                .next_power_of_two()
                .min(self.config.history_capacity);
            self.ids
                .try_reserve_exact(size - self.ids.len())
                .map_err(|_| invalid("suffix history allocation failed"))?;
            self.index.grow(size)?;
        }
        Ok(())
    }

    fn validate(&self, token: TokenId) -> Result<()> {
        if token as usize >= self.vocab_size {
            return Err(invalid("suffix token outside vocabulary"));
        }
        Ok(())
    }

    async fn rebuild(&mut self, cancel: &mut impl Cancellation) -> Result<()> {
        self.numeric = Progression::default();
        for (i, &id) in self.ids.iter().enumerate() {
            let prior = &self.ids[..i];
            self.index.insert(prior);
            if let Some(base) = self.config.digit_token_base {
                self.numeric.observe(prior, id, base, self.offset != 0);
            }
            pause(i, cancel).await?;
        }
        Ok(())
    }

    /// Add one actual reply token, never an unverified prediction.
    ///
    /// # Errors
    /// Rejects an invalid ID, position overflow or failed shadow construction.
    /// Reset before reuse after an error.
    pub fn observe(&mut self, token: TokenId) -> Result<()> {
        finish(self.observe_task(token, &mut NeverCancel))
    }

    pub(crate) async fn observe_task(
        &mut self,
        token: TokenId,
        cancel: &mut impl Cancellation,
    ) -> Result<()> {
        self.validate(token)?;
        if self.ids.len() == self.config.history_capacity {
            let drop = self.ids.len().div_ceil(2);
            let first_reply = self.prompt.len().saturating_sub(self.offset);
            if !self.prompt.is_empty() && first_reply < drop {
                self.shadow
                    .retain_evicted(&self.ids[first_reply..drop], cancel)
                    .await?;
            }
            self.offset = self
                .offset
                .checked_add(drop)
                .ok_or_else(|| invalid("suffix position overflow"))?;
            self.ids.drain(..drop);
            self.index.clear();
            self.rebuild(cancel).await?;
        } else if self.ids.len() == self.index.capacity() {
            self.grow(self.ids.len() + 1)?;
            self.rebuild(cancel).await?;
        }
        if self.config.consensus_min_single.is_none() {
            self.index.advance(&self.ids, token);
        }
        self.index.insert(&self.ids);
        if let Some(base) = self.config.digit_token_base {
            self.numeric
                .observe(&self.ids, token, base, self.offset != 0);
        }
        self.ids.push(token);
        let reply = &self.ids[self.prompt.len().saturating_sub(self.offset)..];
        self.shadow
            .observe(self.prompt, reply, self.vocab_size, cancel)
            .await
    }

    /// Write up to the configured limit, remaining token budget and caller space.
    /// Returns the number written. Does not advance the cursor or commit tokens.
    ///
    /// # Errors
    /// Propagates tokenizer and bound errors from shifted shadow continuations.
    pub fn propose(&self, out: &mut [TokenId], remaining: usize) -> Result<usize> {
        finish(self.propose_task(out, remaining, &mut NeverCancel))
    }

    pub(crate) async fn propose_task(
        &self,
        out: &mut [TokenId],
        remaining: usize,
        cancel: &mut impl Cancellation,
    ) -> Result<usize> {
        let limit = out.len().min(remaining).min(self.config.proposal_limit);
        if limit == 0 {
            return Ok(0);
        }
        let out = &mut out[..limit];
        let threshold = self.config.consensus_min_single;
        let (normal, multiple) = self
            .index
            .proposal(&self.ids, threshold, limit, cancel)
            .await?;
        let mut n = if !multiple && normal.len() < limit {
            self.shadow
                .propose(out, threshold, self.vocab_size, cancel)
                .await?
        } else {
            0
        };
        if normal.len() >= n {
            n = normal.len();
            out[..n].copy_from_slice(normal);
        }
        if let Some(base) = self.config.digit_token_base {
            let mut digits = [0; LIMIT];
            if let Some(count) = self
                .numeric
                .propose(&self.ids, base, &mut digits[..limit])
                .filter(|&count| count >= n)
            {
                out[..count].copy_from_slice(&digits[..count]);
                n = count;
            }
        }
        Ok(n)
    }
}
