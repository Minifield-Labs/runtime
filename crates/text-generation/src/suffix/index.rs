use super::{Cancellation, Result, TokenId, pause, reserved};

const WAYS: usize = 8;
const NONE: usize = usize::MAX;

// Each link points at the first token *following* an exact gram. The
// current gram is absent until a real continuation arrives.
struct Table<const N: usize> {
    heads: Vec<usize>,
    occupied: Vec<usize>,
    previous: Vec<usize>,
    #[cfg(test)]
    probes: usize,
}

pub(super) fn bucket(ids: &[TokenId], size: usize) -> usize {
    let hash = ids
        .iter()
        .fold(0usize, |h, &id| h.wrapping_mul(16_777_619) ^ id as usize);
    hash % size
}

impl<const N: usize> Table<N> {
    fn new(capacity: usize) -> Result<Self> {
        let mut heads = reserved(capacity)?;
        heads.resize(capacity, NONE);
        Ok(Self {
            heads,
            occupied: reserved(capacity)?,
            previous: reserved(capacity)?,
            #[cfg(test)]
            probes: 0,
        })
    }

    fn clear(&mut self) {
        for i in self.occupied.drain(..) {
            self.heads[i] = NONE;
        }
        self.previous.clear();
        #[cfg(test)]
        {
            self.probes = 0;
        }
    }

    fn slot(&self, ids: &[TokenId]) -> Option<usize> {
        let key = &ids[ids.len() - N..];
        let start = bucket(key, self.heads.len());
        (0..WAYS.min(self.heads.len()))
            .map(|i| (start + i) % self.heads.len())
            .find(|&i| {
                let end = self.heads[i];
                end == NONE || &ids[end - N..end] == key
            })
    }

    fn insert(&mut self, ids: &[TokenId]) {
        let end = ids.len();
        if end < N {
            return;
        }
        // Never replace a key: an incomplete chain could fabricate consensus.
        let slot = self.slot(ids);
        #[cfg(test)]
        {
            self.probes += slot.map_or(WAYS, |i| {
                (i + self.heads.len() - bucket(&ids[end - N..], self.heads.len()))
                    % self.heads.len()
                    + 1
            });
        }
        let mut old = NONE;
        if let Some(i) = slot {
            old = self.heads[i];
            if old == NONE {
                self.occupied.push(i);
            }
            self.heads[i] = end;
        }
        self.previous.push(old);
    }

    fn head(&self, ids: &[TokenId]) -> Option<usize> {
        if ids.len() <= N {
            return None;
        }
        let pos = self.heads[self.slot(ids)?];
        (pos != NONE).then_some(pos)
    }

    // A short period can put the nearest continuation just before the end
    // of history. Extend that copy only with a complete, compatible source.
    fn full_copy(&self, ids: &[TokenId], preferred: usize, limit: usize) -> usize {
        let known = &ids[preferred..];
        if known.len() >= limit {
            return preferred;
        }
        let mut pos = preferred;
        for _ in 1..WAYS {
            pos = self.previous[pos - N];
            if pos == NONE {
                break;
            }
            let older = &ids[pos..];
            if older.len() >= limit && older.starts_with(known) {
                return pos;
            }
        }
        preferred
    }

    async fn consensus(
        &self,
        ids: &[TokenId],
        end: usize,
        threshold: usize,
        limit: usize,
        cancel: &mut impl Cancellation,
    ) -> Result<usize> {
        let mut next = self.previous[end - N];
        if next == NONE {
            if threshold > end {
                return Ok(0);
            }
            for i in N..threshold {
                if ids[end - 1 - i] != ids[ids.len() - 1 - i] {
                    return Ok(0);
                }
                pause(i, cancel).await?;
            }
        }
        let mut agreed = limit.min(ids.len() - end);
        let mut count = 0;
        while next != NONE && agreed > 0 {
            agreed = ids[end..end + agreed]
                .iter()
                .zip(&ids[next..])
                .take_while(|(a, b)| a == b)
                .count();
            next = self.previous[next - N];
            count += 1;
            pause(count, cancel).await?;
        }
        Ok(agreed)
    }
}

pub(super) struct Index {
    short: Table<3>,
    long: Table<6>,
    // Positions are local to the current retained tail; rebuilding clears both.
    expected: Option<usize>,
    misses: usize,
}

impl Index {
    pub(super) fn new(capacity: usize) -> Result<Self> {
        Ok(Self {
            short: Table::new(capacity)?,
            long: Table::new(capacity)?,
            expected: None,
            misses: 0,
        })
    }

    pub(super) fn capacity(&self) -> usize {
        self.short.heads.len()
    }

    pub(super) fn grow(&mut self, capacity: usize) -> Result<()> {
        let mut next = Self::new(capacity)?;
        next.expected = self.expected;
        next.misses = self.misses;
        *self = next;
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn probes(&self) -> usize {
        self.short.probes + self.long.probes
    }

    pub(super) fn reset(&mut self, capacity: usize) {
        self.clear();
        self.short.heads.truncate(capacity);
        self.long.heads.truncate(capacity);
    }

    pub(super) fn clear(&mut self) {
        self.short.clear();
        self.long.clear();
        self.expected = None;
        self.misses = 0;
    }

    pub(super) fn insert(&mut self, ids: &[TokenId]) {
        self.short.insert(ids);
        self.long.insert(ids);
    }

    fn best(&self, ids: &[TokenId], limit: usize) -> Option<usize> {
        let nearby = |width: usize| {
            let pos = self.expected?;
            if ids.len() < width {
                return None;
            }
            let valid = |&i: &usize| {
                i >= width && i < ids.len() && ids[i - width..i] == ids[ids.len() - width..]
            };
            if valid(&pos) {
                return Some(pos);
            }
            (1..=WAYS)
                .flat_map(|d| [pos.saturating_sub(d), pos + d])
                .find(valid)
        };
        if let Some(pos) = nearby(6).or_else(|| self.long.head(ids)) {
            return Some(self.long.full_copy(ids, pos, limit));
        }
        let pos = nearby(3).or_else(|| self.short.head(ids))?;
        Some(self.short.full_copy(ids, pos, limit))
    }

    pub(super) fn advance(&mut self, ids: &[TokenId], token: TokenId) {
        let candidate = self.best(ids, 1);
        if let Some(end) = candidate.filter(|&i| ids[i] == token) {
            self.expected = Some(end + 1);
            self.misses = 0;
        } else if self.misses < 6 {
            self.expected = self
                .expected
                .or(candidate)
                .filter(|&i| i < ids.len())
                .map(|i| i + 1);
            self.misses += 1;
        } else {
            self.expected = None;
            self.misses = 0;
        }
    }

    // A multi-source disagreement caps even a longer shadow copy.
    pub(super) async fn proposal<'a>(
        &self,
        ids: &'a [TokenId],
        threshold: Option<usize>,
        limit: usize,
        cancel: &mut impl Cancellation,
    ) -> Result<(&'a [TokenId], bool)> {
        let (start, len, multiple) = if let Some(min) = threshold {
            if let Some(pos) = self.long.head(ids) {
                (
                    pos,
                    self.long.consensus(ids, pos, min, limit, cancel).await?,
                    self.long.previous[pos - 6] != NONE,
                )
            } else if let Some(pos) = self.short.head(ids) {
                (
                    pos,
                    self.short.consensus(ids, pos, min, limit, cancel).await?,
                    self.short.previous[pos - 3] != NONE,
                )
            } else {
                return Ok((&[], false));
            }
        } else if let Some(pos) = self.best(ids, limit) {
            (pos, limit.min(ids.len() - pos), false)
        } else {
            return Ok((&[], false));
        };
        Ok((&ids[start..start + len], multiple))
    }
}
