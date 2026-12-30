use minifield_engine_api::{ExecutorError, Result, TokenId};

use super::builder::{DEAD, Production};

const MAX_VOCAB_TOKENS: usize = 1_000_000;
const MAX_VOCAB_BYTES: usize = 32 * 1024 * 1024;
const MAX_TRIE_NODES: usize = 2_000_000;

struct TrieNode {
    children: Vec<(u8, u32)>,
    leaf: Option<(u32, u32)>,
}

pub(crate) struct Trie {
    nodes: Vec<TrieNode>,
    ids: Vec<TokenId>,
}

impl Trie {
    pub(crate) fn new(vocab: &[Vec<u8>], eos: TokenId) -> Result<Self> {
        if vocab.len() > MAX_VOCAB_TOKENS {
            return Err(ExecutorError::ResourceLimit(
                "schema vocabulary token limit exceeded",
            ));
        }
        let mut total_bytes = 0_usize;
        for bytes in vocab {
            total_bytes =
                total_bytes
                    .checked_add(bytes.len())
                    .ok_or(ExecutorError::ResourceLimit(
                        "schema vocabulary byte limit exceeded",
                    ))?;
        }
        if total_bytes > MAX_VOCAB_BYTES {
            return Err(ExecutorError::ResourceLimit(
                "schema vocabulary byte limit exceeded",
            ));
        }
        let mut order: Vec<usize> = (0..vocab.len())
            .filter(|&id| u32::try_from(id).ok() != Some(eos) && !vocab[id].is_empty())
            .collect();
        order.sort_unstable_by(|&left, &right| {
            vocab[left]
                .cmp(&vocab[right])
                .then_with(|| left.cmp(&right))
        });
        let mut nodes = vec![TrieNode {
            children: Vec::new(),
            leaf: None,
        }];
        let mut ids = Vec::with_capacity(order.len());
        let mut index = 0_usize;
        while index < order.len() {
            let first = order[index];
            let bytes = &vocab[first];
            let mut end = index + 1;
            while end < order.len() && vocab[order[end]] == *bytes {
                end += 1;
            }
            let leaf_start = u32::try_from(ids.len())
                .map_err(|_| ExecutorError::ResourceLimit("schema trie token table limit"))?;
            for &id in &order[index..end] {
                ids.push(
                    TokenId::try_from(id)
                        .map_err(|_| ExecutorError::ResourceLimit("schema token ID limit"))?,
                );
            }
            let leaf_len = u32::try_from(end - index)
                .map_err(|_| ExecutorError::ResourceLimit("schema trie token group limit"))?;
            let mut node = 0_usize;
            for &byte in bytes {
                match nodes[node]
                    .children
                    .binary_search_by_key(&byte, |&(child_byte, _)| child_byte)
                {
                    Ok(position) => node = nodes[node].children[position].1 as usize,
                    Err(position) => {
                        if nodes.len() >= MAX_TRIE_NODES {
                            return Err(ExecutorError::ResourceLimit(
                                "schema vocabulary trie limit exceeded",
                            ));
                        }
                        let child = u32::try_from(nodes.len())
                            .map_err(|_| ExecutorError::Overflow("schema trie node index"))?;
                        nodes.push(TrieNode {
                            children: Vec::new(),
                            leaf: None,
                        });
                        nodes[node].children.insert(position, (byte, child));
                        node = child as usize;
                    }
                }
            }
            nodes[node].leaf = Some((leaf_start, leaf_len));
            index = end;
        }
        Ok(Self { nodes, ids })
    }

    pub(crate) fn allowed_mask(
        &self,
        productions: &[Production],
        start_state: u32,
        vocab_len: usize,
        eos: TokenId,
        stack: &mut Vec<(u32, u32)>,
    ) -> Vec<u64> {
        let mut mask = vec![0_u64; vocab_len.div_ceil(64)];
        if start_state == DEAD {
            return mask;
        }
        stack.clear();
        stack.push((0, start_state));
        while let Some((node_id, state)) = stack.pop() {
            let node = &self.nodes[node_id as usize];
            if let Some((start, len)) = node.leaf {
                let start = start as usize;
                let end = start + len as usize;
                for &id in &self.ids[start..end] {
                    let id = id as usize;
                    mask[id / 64] |= 1_u64 << (id % 64);
                }
            }
            let production = &productions[state as usize];
            for &(byte, child) in &node.children {
                let next = production.transitions[usize::from(byte)];
                if next != DEAD {
                    stack.push((child, next));
                }
            }
        }
        if productions[start_state as usize].accept {
            let eos_index = eos as usize;
            mask[eos_index / 64] |= 1_u64 << (eos_index % 64);
        }
        mask
    }
}
