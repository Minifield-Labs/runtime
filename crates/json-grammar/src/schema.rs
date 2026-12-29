//! Clean-room JSON Schema to byte grammar compilation and masked decode.
//!
//! The compiler accepts a bounded JSON Schema object profile and lowers it to
//! a deterministic right-linear byte grammar. The same productions drive both
//! the vocabulary byte-trie mask and the GBNF serialization returned by
//! [`SchemaGrammar::gbnf`], which converts valid UTF-8 byte sequences into
//! scalar transitions. Supported schemas emit canonical compact JSON: no
//! whitespace, object members in declared property order, required members
//! present, optional members omitted or emitted once, and scalar enum/const
//! values in their exact schema spelling. Object schemas are closed over their
//! declared properties; `additionalProperties` must be false or omitted.
//!
//! Unsupported assertions (open objects, `$ref`, combinators, patterns,
//! formats, tuple items, numeric bounds on non-integer types and property-count
//! bounds) reject at compile time instead of being ignored. String raw bytes
//! are validated as UTF-8 across token boundaries, escapes are validated, and
//! property keys accept JSON escape spellings that decode to the declared key.
//! Duplicate schema keys, duplicate enum values and empty languages reject.

mod builder;
mod bytes;
mod compile;
mod trie;

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;

use minifield_engine_api::{DecodeConstraint, ExecutorError, Result, TokenId};

use builder::{DEAD, NfaBuilder, Production};
use trie::Trie;

const MAX_MASK_CACHE_ENTRIES: usize = 128;
const MAX_MASK_CACHE_BYTES: usize = 4 * 1024 * 1024;

#[derive(Default)]
struct MaskCache {
    map: HashMap<u32, Rc<[u64]>>,
    order: VecDeque<u32>,
}

struct SharedGrammar {
    productions: Vec<Production>,
    trie: Trie,
    vocab: Vec<Vec<u8>>,
    vocab_len: usize,
    eos: TokenId,
    gbnf: String,
    cache: RefCell<MaskCache>,
    scratch: RefCell<Vec<(u32, u32)>>,
}

/// Compiled schema grammar with its own cursor. Clones share the immutable
/// grammar, byte trie, GBNF text and mask cache while copying only the cursor.
pub struct SchemaGrammar {
    shared: Rc<SharedGrammar>,
    state: u32,
}

impl Clone for SchemaGrammar {
    fn clone(&self) -> Self {
        Self {
            shared: Rc::clone(&self.shared),
            state: self.state,
        }
    }
}

impl SchemaGrammar {
    /// Compile `schema` over raw token bytes `vocab`. `eos` must be a
    /// vocabulary ID; it is never matched through its bytes and is allowed only
    /// when the current state completes a valid document. Empty and unmapped
    /// vocabulary entries are skipped.
    ///
    /// # Errors
    /// Rejects malformed, oversized, too-deep, duplicate-key or unsupported
    /// schemas, EOS outside the vocabulary, schemas with no accepted document,
    /// and grammars whose bounded automaton, trie or cache limits are exceeded.
    pub fn compile(schema: &[u8], vocab: Vec<Vec<u8>>, eos: TokenId) -> Result<Self> {
        if vocab.is_empty() || usize::try_from(eos).map_or(true, |index| index >= vocab.len()) {
            return Err(ExecutorError::InvalidArgument(
                "schema EOS outside vocabulary",
            ));
        }
        let mut builder = NfaBuilder::new();
        let (start, accept) = compile::compile(schema, &mut builder)?;
        let productions = builder::build_dfa(&builder, start, accept)?;
        let gbnf = builder::gbnf(&productions)?;
        let trie = Trie::new(&vocab, eos)?;
        let vocab_len = vocab.len();
        Ok(Self {
            shared: Rc::new(SharedGrammar {
                productions,
                trie,
                vocab,
                vocab_len,
                eos,
                gbnf,
                cache: RefCell::new(MaskCache::default()),
                scratch: RefCell::new(Vec::new()),
            }),
            state: 0,
        })
    }

    /// Borrow the deterministic productions serialized as equivalent scalar
    /// GBNF with a `root` start rule and portable hyphenated rule names.
    #[must_use]
    pub fn gbnf(&self) -> &str {
        &self.shared.gbnf
    }

    /// True when the current state completes a valid root document.
    #[must_use]
    pub fn complete(&self) -> bool {
        self.state != DEAD && self.shared.productions[self.state as usize].accept
    }

    /// Number of token IDs described by the compiled vocabulary.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.shared.vocab_len
    }

    /// Terminal token ID reserved for completion.
    #[must_use]
    pub fn eos(&self) -> TokenId {
        self.shared.eos
    }

    /// Advance by `token` only if its bytes are legal here. On failure the
    /// cursor is unchanged. EOS and empty tokens never advance.
    pub fn try_advance(&mut self, token: TokenId) -> bool {
        if let Some(next) = self.next_state(token) {
            self.state = next;
            true
        } else {
            false
        }
    }

    fn next_state(&self, token: TokenId) -> Option<u32> {
        if token == self.shared.eos || self.state == DEAD {
            return None;
        }
        let bytes = self.shared.vocab.get(usize::try_from(token).ok()?)?;
        if bytes.is_empty() {
            return None;
        }
        let mut state = self.state;
        for &byte in bytes {
            let next = self.shared.productions[state as usize].transitions[usize::from(byte)];
            if next == DEAD {
                return None;
            }
            state = next;
        }
        Some(state)
    }
}

impl DecodeConstraint for SchemaGrammar {
    fn allowed(&mut self) -> Rc<[u64]> {
        let state = self.state;
        {
            let cache = self.shared.cache.borrow();
            if let Some(mask) = cache.map.get(&state) {
                return Rc::clone(mask);
            }
        }
        let words = self.shared.vocab_len.div_ceil(64);
        let mask_bytes = words.saturating_mul(8);
        let mask: Rc<[u64]> = if state == DEAD {
            vec![0_u64; words].into()
        } else {
            let mut stack = self.shared.scratch.borrow_mut();
            self.shared
                .trie
                .allowed_mask(
                    &self.shared.productions,
                    state,
                    self.shared.vocab_len,
                    self.shared.eos,
                    &mut stack,
                )
                .into()
        };
        if mask_bytes <= MAX_MASK_CACHE_BYTES {
            let max_entries = if mask_bytes == 0 {
                MAX_MASK_CACHE_ENTRIES
            } else {
                (MAX_MASK_CACHE_BYTES / mask_bytes).clamp(1, MAX_MASK_CACHE_ENTRIES)
            };
            let mut cache = self.shared.cache.borrow_mut();
            while cache.map.len() >= max_entries
                && let Some(oldest) = cache.order.pop_front()
            {
                cache.map.remove(&oldest);
            }
            cache.order.push_back(state);
            cache.map.insert(state, Rc::clone(&mask));
        }
        mask
    }

    fn advance(&mut self, token: TokenId) {
        if token == self.shared.eos {
            return;
        }
        if let Some(next) = self.next_state(token) {
            self.state = next;
        } else {
            self.state = DEAD;
        }
    }

    fn finished(&self) -> bool {
        self.state != DEAD && self.shared.productions[self.state as usize].is_finished()
    }
}
