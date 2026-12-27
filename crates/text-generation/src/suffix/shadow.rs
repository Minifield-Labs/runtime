//! Online longest suffix of committed reply bytes occurring in JSON-escaped prompt bytes.
use super::{Cancellation, Result, TokenId, invalid, pause, reserved};
use minifield_text_tokenizer::{EncodeOptions, Tokenizer, TokenizerError, TokenizerLimits};
use std::collections::VecDeque;

#[cfg(test)]
mod tests;

/// Exact, bounded conversion between token IDs and bytes for escaped copying.
pub trait ShadowTokenizer {
    /// Return the literal bytes of this ID, including incomplete UTF-8 sequences.
    ///
    /// # Errors
    /// Rejects unknown tokens.
    fn token_bytes(&self, id: TokenId) -> Result<&[u8], TokenizerError>;
    /// Encode ordinary text without inserting special tokens.
    ///
    /// # Errors
    /// Rejects encoding failures or more than `max_ids` tokens.
    fn encode(&self, text: &str, max_ids: usize) -> Result<Vec<TokenId>, TokenizerError>;
}

impl ShadowTokenizer for Tokenizer {
    fn token_bytes(&self, id: TokenId) -> Result<&[u8], TokenizerError> {
        self.token_bytes(id)
    }
    fn encode(&self, text: &str, max_ids: usize) -> Result<Vec<TokenId>, TokenizerError> {
        let ids = self.encode(text, EncodeOptions::default())?;
        if ids.len() > max_ids {
            return Err(TokenizerError::OutputLimit { limit: max_ids });
        }
        Ok(ids)
    }
}

pub(super) struct Shadow<'a> {
    tokenizer: Option<&'a dyn ShadowTokenizer>,
    backslash: bool,
    evicted: VecDeque<TokenId>,
    active: Option<Automaton>,
}

impl<'a> Shadow<'a> {
    pub(super) fn new(tokenizer: Option<&'a dyn ShadowTokenizer>) -> Self {
        Self {
            tokenizer,
            backslash: false,
            evicted: VecDeque::new(),
            active: None,
        }
    }

    pub(super) fn reset(&mut self) {
        *self = Self::new(self.tokenizer);
    }

    // Keep only reply IDs about to fall out of the ordinary index. Each
    // consumes at least one byte, so no longer suffix can match the shadow.
    pub(super) async fn retain_evicted(
        &mut self,
        ids: &[TokenId],
        cancel: &mut impl Cancellation,
    ) -> Result<()> {
        if self.tokenizer.is_none() || self.active.is_some() {
            return Ok(());
        }
        let limit = TokenizerLimits::default().max_input_bytes;
        let suffix = &ids[ids.len().saturating_sub(limit)..];
        let excess = (self.evicted.len() + suffix.len()).saturating_sub(limit);
        self.evicted.drain(..excess);
        self.evicted
            .try_reserve(suffix.len())
            .map_err(|_| invalid("shadow replay allocation failed"))?;
        for (i, &id) in suffix.iter().enumerate() {
            self.evicted.push_back(id);
            pause(i, cancel).await?;
        }
        Ok(())
    }

    pub(super) async fn observe(
        &mut self,
        prompt: &[TokenId],
        reply: &[TokenId],
        vocab: usize,
        cancel: &mut impl Cancellation,
    ) -> Result<()> {
        let Some(tok) = self.tokenizer else {
            return Ok(());
        };
        if prompt.is_empty() {
            return Ok(());
        }
        let Some((&id, prior)) = reply.split_last() else {
            return Ok(());
        };
        let bytes = bounded(tok, id)?;
        if let Some(active) = &mut self.active {
            return active.feed(bytes, cancel).await;
        }
        for (i, &b) in bytes.iter().enumerate() {
            if self.backslash && matches!(b, b'"' | b'n') {
                let mut sam = Automaton::build(prompt, tok, vocab, cancel).await?;
                for (j, &token) in self.evicted.iter().chain(prior).enumerate() {
                    sam.feed(bounded(tok, token)?, cancel).await?;
                    pause(j, cancel).await?;
                }
                sam.feed(bytes, cancel).await?;
                self.evicted = VecDeque::new();
                self.active = Some(sam);
                break;
            }
            self.backslash = b == b'\\';
            pause(i, cancel).await?;
        }
        Ok(())
    }

    pub(super) async fn propose(
        &self,
        out: &mut [TokenId],
        threshold: Option<usize>,
        vocab: usize,
        cancel: &mut impl Cancellation,
    ) -> Result<usize> {
        let (Some(sam), Some(tok)) = (&self.active, self.tokenizer) else {
            return Ok(0);
        };
        sam.propose(out, threshold, tok, vocab, cancel).await
    }
}

fn bounded(tok: &dyn ShadowTokenizer, id: TokenId) -> Result<&[u8]> {
    let bytes = tok.token_bytes(id)?;
    if bytes.is_empty() || bytes.len() > TokenizerLimits::default().max_piece_bytes {
        return Err(invalid("invalid shadow token byte length"));
    }
    Ok(bytes)
}

async fn escaped(
    prompt: &[TokenId],
    tok: &dyn ShadowTokenizer,
    cancel: &mut impl Cancellation,
) -> Result<String> {
    const HEX: &[u8] = b"0123456789abcdef";
    let mut out = Vec::new();
    let limit = TokenizerLimits::default().max_input_bytes;
    let mut work = 0;
    for &id in prompt {
        for &b in bounded(tok, id)? {
            work += 1;
            pause(work, cancel).await?;
            let control = [
                b'\\',
                b'u',
                b'0',
                b'0',
                HEX[usize::from(b >> 4)],
                HEX[usize::from(b & 15)],
            ];
            let bytes: &[u8] = match b {
                b'"' => b"\\\"",
                b'\\' => b"\\\\",
                b'\n' => b"\\n",
                b'\r' => b"\\r",
                b'\t' => b"\\t",
                8 => b"\\b",
                12 => b"\\f",
                0..=31 => &control,
                _ => std::slice::from_ref(&b),
            };
            if out.len() > limit - bytes.len() {
                return Err(invalid("escaped prompt exceeds byte limit"));
            }
            out.try_reserve(bytes.len())
                .map_err(|_| invalid("escaped prompt allocation failed"))?;
            out.extend_from_slice(bytes);
        }
    }
    String::from_utf8(out).map_err(|_| TokenizerError::InvalidUtf8.into())
}

async fn encode(
    text: &str,
    tok: &dyn ShadowTokenizer,
    vocab: usize,
    cancel: &mut impl Cancellation,
) -> Result<(Vec<TokenId>, Vec<usize>)> {
    // A round-tripping nonempty token consumes at least one byte.
    let limit = text.len().min(TokenizerLimits::default().max_output_ids);
    let ids = tok.encode(text, limit)?;
    if ids.len() > limit {
        return Err(invalid("shadow tokenizer exceeded ID limit"));
    }
    let mut offsets = reserved(ids.len() + 1)?;
    offsets.push(0);
    let mut offset = 0;
    for (i, &id) in ids.iter().enumerate() {
        pause(i, cancel).await?;
        if id as usize >= vocab {
            return Err(invalid("shadow token outside vocabulary"));
        }
        let bytes = bounded(tok, id)?;
        if !text.as_bytes()[offset..].starts_with(bytes) {
            return Err(invalid("shadow encoding changed bytes"));
        }
        offset += bytes.len();
        offsets.push(offset);
    }
    if offset != text.len() {
        return Err(invalid("incomplete shadow encoding"));
    }
    Ok((ids, offsets))
}

#[derive(Default)]
struct State {
    length: usize,
    link: Option<usize>,
    end: usize,
    occurrences: usize,
    edges: Vec<(u8, usize)>,
}

impl State {
    fn next(&self, b: u8) -> Option<usize> {
        self.edges.iter().find(|e| e.0 == b).map(|e| e.1)
    }
}

struct Automaton {
    text: String,
    ids: Vec<TokenId>,
    offsets: Vec<usize>,
    states: Vec<State>,
    current: usize,
    matched: usize,
    consumed: usize,
    // Starts of whole tokens still covered by the longest byte match.
    starts: VecDeque<usize>,
}

impl Automaton {
    async fn build(
        prompt: &[TokenId],
        tok: &dyn ShadowTokenizer,
        vocab: usize,
        cancel: &mut impl Cancellation,
    ) -> Result<Self> {
        let text = escaped(prompt, tok, cancel).await?;
        let (ids, offsets) = encode(&text, tok, vocab, cancel).await?;
        let mut states = reserved(
            text.len()
                .checked_mul(2)
                .ok_or_else(|| invalid("shadow state count overflow"))?,
        )?;
        states.push(State::default());
        let mut last = 0;
        let mut work = 0;
        for b in text.bytes() {
            last = extend(&mut states, last, b, &mut work, cancel).await?;
        }
        propagate(&mut states, cancel).await?;
        Ok(Self {
            text,
            ids,
            offsets,
            states,
            current: 0,
            matched: 0,
            consumed: 0,
            starts: VecDeque::new(),
        })
    }

    async fn feed(&mut self, bytes: &[u8], cancel: &mut impl Cancellation) -> Result<()> {
        self.starts
            .try_reserve(1)
            .map_err(|_| invalid("shadow match allocation failed"))?;
        self.starts.push_back(self.consumed);
        self.consumed = self
            .consumed
            .checked_add(bytes.len())
            .ok_or_else(|| invalid("shadow reply length overflow"))?;
        let mut work = 0;
        for &b in bytes {
            loop {
                work += 1;
                pause(work, cancel).await?;
                let state = &self.states[self.current];
                if let Some(next) = state.next(b) {
                    self.current = next;
                    self.matched += 1;
                    break;
                }
                let Some(link) = state.link else {
                    break;
                };
                self.current = link;
                self.matched = self.states[link].length;
            }
        }
        while self
            .starts
            .front()
            .is_some_and(|&p| p < self.consumed - self.matched)
        {
            self.starts.pop_front();
            work += 1;
            pause(work, cancel).await?;
        }
        Ok(())
    }

    async fn propose(
        &self,
        out: &mut [TokenId],
        threshold: Option<usize>,
        tok: &dyn ShadowTokenizer,
        vocab: usize,
        cancel: &mut impl Cancellation,
    ) -> Result<usize> {
        if self.matched == 0 {
            return Ok(0);
        }
        let state = &self.states[self.current];
        if state.occurrences == 1 && threshold.is_some_and(|min| self.starts.len() < min) {
            return Ok(0);
        }
        let start = state.end;
        if start == self.text.len() {
            return Ok(0);
        }
        let shifted;
        let (ids, offsets, base) = if let Ok(i) = self.offsets.binary_search(&start) {
            (&self.ids[i..], &self.offsets[i..], start)
        } else {
            if !self.text.is_char_boundary(start) {
                return Ok(0);
            }
            let mut end = self
                .text
                .len()
                .min(start + TokenizerLimits::default().max_piece_bytes);
            while !self.text.is_char_boundary(end) {
                end -= 1;
            }
            shifted = encode(&self.text[start..end], tok, vocab, cancel).await?;
            (&shifted.0[..], &shifted.1[..], 0)
        };
        let mut n = ids.len().min(out.len());
        if threshold.is_some() && state.occurrences > 1 {
            // Every end position must extend by this byte. Counts also catch
            // a shorter source ending at EOF even with one outgoing edge.
            let mut pos = self.current;
            let mut agreed = 0;
            for &b in &self.text.as_bytes()[start..start + offsets[n] - base] {
                let Some(next) = self.states[pos].next(b) else {
                    break;
                };
                if self.states[next].occurrences != state.occurrences {
                    break;
                }
                agreed += 1;
                pause(agreed, cancel).await?;
                pos = next;
            }
            n = offsets[..=n].partition_point(|&p| p <= base + agreed) - 1;
        }
        out[..n].copy_from_slice(&ids[..n]);
        Ok(n)
    }
}

// Online suffix automaton extension. A split copies at most 256 outgoing
// byte edges; only original prefix states start with an occurrence.
async fn extend(
    states: &mut Vec<State>,
    last: usize,
    b: u8,
    work: &mut usize,
    cancel: &mut impl Cancellation,
) -> Result<usize> {
    let current = states.len();
    let length = states[last].length + 1;
    states.push(State {
        length,
        end: length,
        occurrences: 1,
        link: Some(0),
        edges: Vec::new(),
    });
    let mut parent = Some(last);
    while let Some(p) = parent {
        *work += 1;
        pause(*work, cancel).await?;
        if let Some(q) = states[p].next(b) {
            let split = states[p].length + 1;
            if states[q].length == split {
                states[current].link = Some(q);
                break;
            }
            let clone = states.len();
            let mut edges = reserved(states[q].edges.len())?;
            edges.extend_from_slice(&states[q].edges);
            states.push(State {
                length: split,
                link: states[q].link,
                end: states[q].end,
                occurrences: 0,
                edges,
            });
            states[q].link = Some(clone);
            states[current].link = Some(clone);
            while let Some(i) = parent {
                *work += 1;
                pause(*work, cancel).await?;
                let Some(edge) = states[i].edges.iter_mut().find(|e| e.0 == b && e.1 == q) else {
                    break;
                };
                edge.1 = clone;
                parent = states[i].link;
            }
            break;
        }
        states[p]
            .edges
            .try_reserve(1)
            .map_err(|_| invalid("shadow transition allocation failed"))?;
        states[p].edges.push((b, current));
        parent = states[p].link;
    }
    Ok(current)
}

// Fold leaves to root in suffix-link order, including clone states.
async fn propagate(states: &mut [State], cancel: &mut impl Cancellation) -> Result<()> {
    let mut children = reserved(states.len())?;
    children.resize(states.len(), 0usize);
    for (i, state) in states.iter().enumerate() {
        pause(i, cancel).await?;
        if let Some(link) = state.link {
            children[link] += 1;
        }
    }
    let mut leaves = reserved(states.len())?;
    for (i, &count) in children.iter().enumerate() {
        if count == 0 {
            leaves.push(i);
        }
        pause(i, cancel).await?;
    }
    let mut work = 0;
    while let Some(i) = leaves.pop() {
        if let Some(link) = states[i].link {
            states[link].occurrences += states[i].occurrences;
            children[link] -= 1;
            if children[link] == 0 {
                leaves.push(link);
            }
        }
        work += 1;
        pause(work, cancel).await?;
    }
    Ok(())
}
