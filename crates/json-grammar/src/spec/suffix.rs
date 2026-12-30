use std::collections::{HashMap, VecDeque};

use minifield_engine_api::{ExecutorError, TokenId};
use minifield_text_generation::{Cancellation, GenerationError};

use super::{MAX_DRAFTS, check, checkpoint};

const SHORT: usize = 3;
const LONG: usize = 8;

fn evict<const N: usize>(
    map: &mut HashMap<[TokenId; N], usize>,
    key: Option<[TokenId; N]>,
    base: usize,
) {
    if let Some(key) = key
        && map
            .get(&key)
            .is_some_and(|&position| position.checked_sub(N) == Some(base))
    {
        map.remove(&key);
    }
}

/// Bounded exact 3/8 suffix predictor for schema-masked generation.
pub struct SuffixDrafter {
    capacity: usize,
    vocab_size: usize,
    history: VecDeque<TokenId>,
    short: HashMap<[TokenId; SHORT], usize>,
    long: HashMap<[TokenId; LONG], usize>,
    base: usize,
    next: usize,
}

impl SuffixDrafter {
    pub(super) fn validate_config(
        history_capacity: usize,
        vocab_size: usize,
    ) -> Result<(), GenerationError> {
        if history_capacity == 0 {
            return Err(
                ExecutorError::InvalidArgument("suffix history capacity must be nonzero").into(),
            );
        }
        if vocab_size == 0 || TokenId::try_from(vocab_size - 1).is_err() {
            return Err(ExecutorError::InvalidArgument("invalid suffix vocabulary size").into());
        }
        if history_capacity > isize::MAX as usize / size_of::<usize>() {
            return Err(ExecutorError::InvalidArgument("suffix history capacity overflow").into());
        }
        Ok(())
    }

    /// Create an empty bounded predictor. History is limited to `history_capacity`.
    ///
    /// # Errors
    /// Rejects a zero or overflowing capacity, or an invalid vocabulary size.
    pub fn new(history_capacity: usize, vocab_size: usize) -> Result<Self, GenerationError> {
        Self::validate_config(history_capacity, vocab_size)?;
        Ok(Self {
            capacity: history_capacity,
            vocab_size,
            history: VecDeque::new(),
            short: HashMap::new(),
            long: HashMap::new(),
            base: 0,
            next: 0,
        })
    }

    fn validate(&self, token: TokenId) -> Result<(), GenerationError> {
        if usize::try_from(token).map_or(true, |id| id >= self.vocab_size) {
            return Err(ExecutorError::InvalidArgument("suffix token outside vocabulary").into());
        }
        Ok(())
    }

    fn window<const N: usize>(&self, start: usize) -> Option<[TokenId; N]> {
        let mut key = [0; N];
        for (offset, slot) in key.iter_mut().enumerate() {
            *slot = *self.history.get(start.checked_add(offset)?)?;
        }
        Some(key)
    }

    fn tail_key<const N: usize>(&self) -> Option<[TokenId; N]> {
        let start = self.history.len().checked_sub(N)?;
        self.window(start)
    }

    fn push(&mut self, token: TokenId) -> Result<(), GenerationError> {
        let position = self.next;
        let next = position
            .checked_add(1)
            .ok_or(ExecutorError::InvalidArgument("suffix position overflow"))?;
        let full = self.history.len() == self.capacity;
        let base = if full {
            self.base
                .checked_add(1)
                .ok_or(ExecutorError::InvalidArgument("suffix position overflow"))?
        } else {
            self.base
        };
        let short_key = if self.capacity > SHORT {
            self.tail_key::<SHORT>()
        } else {
            None
        };
        let long_key = if self.capacity > LONG {
            self.tail_key::<LONG>()
        } else {
            None
        };
        let evict_short = if full && self.capacity > SHORT {
            self.window::<SHORT>(0)
        } else {
            None
        };
        let evict_long = if full && self.capacity > LONG {
            self.window::<LONG>(0)
        } else {
            None
        };
        if !full {
            self.history
                .try_reserve(1)
                .map_err(|_| ExecutorError::InvalidArgument("suffix storage allocation failed"))?;
        }
        if short_key.is_some() {
            self.short
                .try_reserve(1)
                .map_err(|_| ExecutorError::InvalidArgument("suffix storage allocation failed"))?;
        }
        if long_key.is_some() {
            self.long
                .try_reserve(1)
                .map_err(|_| ExecutorError::InvalidArgument("suffix storage allocation failed"))?;
        }
        if full {
            evict(&mut self.short, evict_short, self.base);
            evict(&mut self.long, evict_long, self.base);
            self.history.pop_front();
            self.base = base;
        }
        self.history.push_back(token);
        self.next = next;
        if let Some(key) = short_key {
            self.short.insert(key, position);
        }
        if let Some(key) = long_key {
            self.long.insert(key, position);
        }
        Ok(())
    }

    /// Record one actual token in the bounded history.
    ///
    /// # Errors
    /// Rejects tokens outside the admitted vocabulary or exhausted positions.
    pub fn observe(&mut self, token: TokenId) -> Result<(), GenerationError> {
        self.validate(token)?;
        self.push(token)
    }

    pub(crate) async fn reset_task(
        &mut self,
        prompt: &[TokenId],
        cancel: &mut impl Cancellation,
    ) -> Result<(), GenerationError> {
        check(cancel)?;
        for (index, &token) in prompt.iter().enumerate() {
            self.validate(token)?;
            if index != 0 && index.is_multiple_of(1024) {
                checkpoint(cancel).await?;
            }
        }
        self.history.clear();
        self.short.clear();
        self.long.clear();
        let start = prompt.len().saturating_sub(self.capacity);
        self.base = start;
        self.next = start;
        for (index, &token) in prompt[start..].iter().enumerate() {
            if index != 0 && index.is_multiple_of(1024) {
                checkpoint(cancel).await?;
            }
            self.push(token)?;
        }
        Ok(())
    }

    fn matched<const N: usize>(&self, map: &HashMap<[TokenId; N], usize>) -> Option<usize> {
        let key = self.tail_key::<N>()?;
        let offset = (*map.get(&key)?).checked_sub(self.base)?;
        (offset >= N && offset < self.history.len()).then_some(offset)
    }

    /// Copy the most recent exact continuation for the current 8-gram or
    /// 3-gram tail, limited by `out.len()` and fifteen tokens.
    #[must_use]
    pub fn propose(&self, out: &mut [TokenId]) -> usize {
        let limit = out.len().min(MAX_DRAFTS);
        if limit == 0 {
            return 0;
        }
        let Some(start) = self
            .matched::<LONG>(&self.long)
            .or_else(|| self.matched::<SHORT>(&self.short))
        else {
            return 0;
        };
        let count = limit.min(self.history.len() - start);
        for (slot, &token) in out.iter_mut().zip(self.history.range(start..)).take(count) {
            *slot = token;
        }
        count
    }
}
