use super::*;
use crate::{GenerationError, SuffixDraftConfig, SuffixDrafter};
use std::cell::Cell;

#[derive(Default)]
struct Bytes {
    reads: Cell<usize>,
    encodes: Cell<usize>,
}

impl ShadowTokenizer for Bytes {
    fn token_bytes(&self, id: TokenId) -> std::result::Result<&[u8], TokenizerError> {
        const BYTES: [u8; 256] = {
            let mut a = [0; 256];
            let mut i = 0u8;
            loop {
                a[i as usize] = i;
                if i == 255 {
                    break;
                }
                i += 1;
            }
            a
        };
        self.reads.set(self.reads.get() + 1);
        match id {
            0..=255 => Ok(&BYTES[id as usize..=id as usize]),
            256 => Ok(b"a\\\"b"),
            257 => Ok(b"a\\\""),
            258 => Ok(b"a\\nb"),
            259 => Ok(b"\\n"),
            _ => Err(TokenizerError::UnmappedToken(id)),
        }
    }
    fn encode(
        &self,
        text: &str,
        limit: usize,
    ) -> std::result::Result<Vec<TokenId>, TokenizerError> {
        self.encodes.set(self.encodes.get() + 1);
        if text.len() > limit {
            return Err(TokenizerError::OutputLimit { limit });
        }
        if text == "a\\\"b" {
            return Ok(vec![256]);
        }
        Ok(text.bytes().map(u32::from).collect())
    }
}

#[test]
fn first_cue_replays_reply_across_rollovers() -> Result<()> {
    let bytes = Bytes::default();
    let mut draft = SuffixDrafter::new(
        SuffixDraftConfig {
            history_capacity: 1,
            ..Default::default()
        },
        512,
        Some(&bytes),
    )?;
    for cue in [&[259][..], &[92, 110]] {
        draft.reset(&[97, 10, 88, 98, 10, 89])?;
        draft.observe(98)?;
        assert!(draft.shadow.active.is_none());
        for &id in cue {
            draft.observe(id)?;
        }
        let mut out = [0];
        assert_eq!(draft.propose(&mut out, 1)?, 1);
        assert_eq!(out, [89]);
    }
    Ok(())
}

#[test]
fn repetitive_extension_and_propagation_are_interruptible() -> Result<()> {
    use crate::suffix::finish;
    let mut states = vec![State::default()];
    let mut last = 0;
    let mut work = 0;
    for _ in 0..4096 {
        last = finish(extend(
            &mut states,
            last,
            b'a',
            &mut work,
            &mut crate::NeverCancel,
        ))?;
    }
    assert_eq!(
        finish(propagate(&mut states, &mut || true)),
        Err(GenerationError::Cancelled)
    );
    assert_eq!(
        finish(extend(&mut states, last, b'b', &mut work, &mut || true)),
        Err(GenerationError::Cancelled)
    );
    // Cancellation must interrupt the long chain before reaching its root.
    assert!(states[0].next(b'b').is_none());
    Ok(())
}

#[test]
fn lazy_reply_only_replay_and_reset() -> Result<()> {
    let bytes = Bytes::default();
    let mut d = SuffixDrafter::new(SuffixDraftConfig::default(), 512, Some(&bytes))?;
    d.reset(&[92, 110, 1, 2, 3, 259, 1, 2, 3, 92])?;
    d.observe(110)?;
    for id in 1..=3 {
        d.observe(id)?;
    }
    let mut out = [0; 1];
    assert_eq!(d.propose(&mut out, 1)?, 1);
    assert_eq!(out, [259]);
    assert_eq!((bytes.reads.get(), bytes.encodes.get()), (4, 0));
    assert!(d.shadow.active.is_none());
    d.reset(&[97, 10, 98, 99])?;
    d.observe(258)?;
    assert_eq!(d.propose(&mut out, 1)?, 1);
    assert_eq!(out, [99]);
    d.observe(259)?;
    assert_eq!(bytes.encodes.get(), 1);
    d.reset(&[])?;
    d.observe(259)?;
    assert!(d.shadow.active.is_none());
    Ok(())
}

#[test]
fn merged_prompt_split_reply_and_escaped_controls() -> Result<()> {
    let bytes = Bytes::default();
    for reply in [&[257][..], &[97, 92, 34]] {
        let mut d = SuffixDrafter::new(SuffixDraftConfig::default(), 512, Some(&bytes))?;
        d.reset(&[97, 34, 98])?;
        for &id in reply {
            d.observe(id)?;
        }
        let mut out = [0; 3];
        assert_eq!(d.propose(&mut out, 3)?, 1);
        assert_eq!(out[0], 98);
    }
    let mut d = SuffixDrafter::new(SuffixDraftConfig::default(), 512, Some(&bytes))?;
    d.reset(&[10, 195, 169, 92, 1, 8, 9, 12, 13])?;
    d.observe(92)?;
    d.observe(110)?;
    let mut out = [0; 10];
    assert_eq!(d.propose(&mut out, 10)?, 10);
    assert_eq!(
        out.as_slice(),
        "é\\\\\\u0001"
            .bytes()
            .map(u32::from)
            .collect::<Vec<_>>()
            .as_slice()
    );
    Ok(())
}

#[test]
fn consensus_and_linear_automaton_bounds() -> Result<()> {
    let bytes = Bytes::default();
    for n in [16, 32] {
        let mut ids = vec![10, 97, 98, 99];
        for _ in 0..n {
            ids.extend([10, 97, 98, 100]);
        }
        let mut d = SuffixDrafter::new(
            SuffixDraftConfig {
                consensus_min_single: Some(3),
                ..Default::default()
            },
            512,
            Some(&bytes),
        )?;
        d.reset(&ids)?;
        d.observe(259)?;
        let mut out = [0; 3];
        assert_eq!(d.propose(&mut out, 3)?, 2);
        assert_eq!(out[..2], [97, 98]);
        let sam = d
            .shadow
            .active
            .as_ref()
            .ok_or_else(|| invalid("missing shadow"))?;
        assert!(sam.states.len() <= 2 * sam.text.len());
        assert!(sam.states.iter().map(|s| s.edges.len()).sum::<usize>() <= 3 * sam.text.len());
    }
    Ok(())
}

#[test]
fn single_source_threshold_counts_whole_reply_tokens_not_bytes() -> Result<()> {
    let bytes = Bytes::default();
    let mut d = SuffixDrafter::new(
        SuffixDraftConfig {
            consensus_min_single: Some(2),
            ..Default::default()
        },
        512,
        Some(&bytes),
    )?;
    d.reset(&[10, 97, 98])?;
    d.observe(259)?;
    let mut out = [0; 2];
    assert_eq!(d.propose(&mut out, 2)?, 0);
    d.observe(97)?;
    assert_eq!(d.propose(&mut out, 2)?, 1);
    assert_eq!(out[0], 98);
    Ok(())
}

#[test]
fn disabled_errors_and_real_tokenizer() -> Result<()> {
    let bytes = Bytes::default();
    let mut d = SuffixDrafter::new(SuffixDraftConfig::default(), 512, None)?;
    d.reset(&[300])?;
    d.observe(259)?;
    assert!(d.shadow.active.is_none());
    let mut d = SuffixDrafter::new(SuffixDraftConfig::default(), 512, Some(&bytes))?;
    d.reset(&[300])?;
    assert!(matches!(
        d.observe(259),
        Err(GenerationError::Tokenizer(TokenizerError::UnmappedToken(
            300
        )))
    ));
    let tokenizer = Tokenizer::from_json_bytes(
        include_bytes!("../../../tests/compact_tokenizer.json"),
        TokenizerLimits::default(),
    )?;
    assert_eq!(ShadowTokenizer::encode(&tokenizer, "ab", 1)?, [3]);
    assert!(ShadowTokenizer::encode(&tokenizer, "ab", 0).is_err());
    assert_eq!(ShadowTokenizer::token_bytes(&tokenizer, 3)?, b"ab");
    Ok(())
}
