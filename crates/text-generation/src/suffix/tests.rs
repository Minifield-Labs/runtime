use super::*;

fn draft<'a>(config: SuffixDraftConfig) -> SuffixDrafter<'a> {
    SuffixDrafter::new(config, 512, None).unwrap_or_else(|e| panic!("{e}"))
}

fn proposed(d: &SuffixDrafter<'_>) -> Vec<TokenId> {
    let mut out = [0; 15];
    let n = d.propose(&mut out, 15).unwrap_or_else(|e| panic!("{e}"));
    out[..n].to_vec()
}

fn copy(ids: &[TokenId], consensus: Option<usize>) -> Result<Vec<TokenId>> {
    let mut d = SuffixDrafter::new(
        SuffixDraftConfig {
            consensus_min_single: consensus,
            ..Default::default()
        },
        512,
        None,
    )?;
    d.reset(ids)?;
    Ok(proposed(&d))
}

#[test]
fn only_prior_exact_grams_and_commits_count() -> Result<()> {
    for ids in [&[][..], &[1, 1], &[1, 1, 1], &[1, 2, 3, 4, 1, 2]] {
        assert!(copy(ids, None)?.is_empty());
    }
    assert_eq!(copy(&[1, 1, 1, 1], None)?, [1]);
    assert_eq!(copy(&[1, 2, 3, 4, 1, 2, 3], None)?, [4, 1, 2, 3]);
    let mut d = draft(SuffixDraftConfig::default());
    d.reset(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 4, 5, 6, 10])?;
    for id in 1..=6 {
        d.observe(id)?;
    }
    assert_eq!(proposed(&d)[..3], [7, 8, 9]);
    let mut out = [0; 2];
    assert_eq!(d.propose(&mut out, 1)?, 1);
    assert_eq!(d.propose(&mut out, 9)?, 2);
    assert_eq!(out, [7, 8]);
    d.reset(&[])?;
    for id in [2, 3, 4, 5, 2, 3, 4] {
        d.observe(id)?;
    }
    assert_eq!(proposed(&d), [5, 2, 3, 4]);
    Ok(())
}

#[test]
fn older_full_copy_extends_the_nearest_period_without_bypassing_consensus() -> Result<()> {
    let period = [0, 1, 2, 3, 4, 5];
    let mut prompt = period.repeat(4);
    prompt.push(0);
    let mut d = draft(SuffixDraftConfig::default());
    d.reset(&prompt)?;
    let continuation: Vec<_> = period.into_iter().cycle().skip(1).take(32).collect();
    for (offset, &token) in continuation[..16].iter().enumerate() {
        let mut out = [0; 15];
        for limit in 1..=15 {
            assert_eq!(d.propose(&mut out, limit)?, limit);
            assert_eq!(out[..limit], continuation[offset..offset + limit]);
        }
        d.observe(token)?;
    }
    assert_eq!(copy(&prompt, Some(3))?, continuation[..6]);
    // Two earlier matches are too short to fill fifteen tokens. Do not
    // replace the nearest copy with a longer partial one.
    assert_eq!(copy(&prompt[..19], None)?, continuation[..6]);
    // A longer source with a different first token cannot replace the lock.
    prompt[7] = 8;
    assert_eq!(copy(&prompt, None)?, continuation[..6]);
    Ok(())
}

#[test]
fn cursor_relocks_through_repeated_delimiters() -> Result<()> {
    let mut prompt = vec![90, 91, 92, 93, 94];
    for id in 100..120 {
        prompt.extend([1, 2, 3, 4, 5, 6, id]);
    }
    let mut d = SuffixDrafter::new(SuffixDraftConfig::default(), 512, None)?;
    d.reset(&prompt)?;
    for &id in &prompt[..4] {
        d.observe(id)?;
    }
    d.observe(99)?;
    for &id in &prompt[5..11] {
        d.observe(id)?;
    }
    for &id in &prompt[11..] {
        assert_eq!(proposed(&d).first(), Some(&id));
        d.observe(id)?;
    }
    Ok(())
}

#[test]
fn consensus_includes_old_dissent_and_checks_left_context() -> Result<()> {
    for stem in ["{\"field\":", "{\"tool\":{\"name\":"] {
        let mut text = format!("{stem}\"A");
        for _ in 0..10 {
            text.push_str(stem);
            text.push_str("\"B");
        }
        text.push_str(stem);
        let ids: Vec<_> = text.bytes().map(u32::from).collect();
        assert_eq!(copy(&ids, Some(3))?, [34]);
    }
    assert!(copy(&[1, 2, 3, 4, 1, 2, 3, 5, 1, 2, 3], Some(3))?.is_empty());
    let ids = [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7];
    for threshold in [6, 7, 8] {
        assert_eq!(
            copy(&ids, Some(threshold))?.first().copied(),
            (threshold <= 7).then_some(8)
        );
    }
    Ok(())
}

#[test]
fn rollover_reset_and_linear_index_work() -> Result<()> {
    let mut d = draft(SuffixDraftConfig {
        history_capacity: 32,
        ..Default::default()
    });
    d.reset(&[3; 48])?;
    assert_eq!(d.prompt_len(), 48);
    for _ in 0..70 {
        d.observe(4)?;
    }
    assert_eq!(proposed(&d), [4]);
    for n in [16, 32] {
        d.reset(&[7; 32][..n])?;
        assert!(d.index.probes() <= 16 * n);
        assert_eq!(proposed(&d), [7]);
        d.reset(&[1, 2, 3])?;
        assert!(proposed(&d).is_empty());
    }
    Ok(())
}

#[test]
fn saturated_bucket_never_invents_a_match() -> Result<()> {
    let mut ids = Vec::new();
    let keys: Vec<_> = (0..1024)
        .filter(|&k| index::bucket(&[k, 1, 2], 64) == 0)
        .take(9)
        .collect();
    assert_eq!(keys.len(), 9);
    for &k in &keys {
        ids.extend([k, 1, 2, 3]);
    }
    // Break the otherwise exact [1, 2, 3, keys[8], 1, 2] six-token
    // match so only the saturated three-token table can answer.
    ids.extend([4, keys[8], 1, 2]);
    let mut d = SuffixDrafter::new(
        SuffixDraftConfig {
            history_capacity: 64,
            ..Default::default()
        },
        1024,
        None,
    )?;
    d.reset(&ids)?;
    assert!(proposed(&d).is_empty());
    Ok(())
}

fn numeric(ids: &[TokenId], base: Option<TokenId>, limit: usize) -> Result<Vec<TokenId>> {
    let mut d = SuffixDrafter::new(
        SuffixDraftConfig {
            digit_token_base: base,
            proposal_limit: limit,
            ..Default::default()
        },
        512,
        None,
    )?;
    d.reset(ids)?;
    Ok(proposed(&d))
}

#[test]
fn numeric_fields_prefixes_padding_and_carries() -> Result<()> {
    assert!(numeric(&[8, 20, 9, 20], None, 15)?.is_empty());
    assert_eq!(numeric(&[8, 20, 9, 20], Some(0), 15)?, [1, 0]);
    assert_eq!(numeric(&[18, 30, 15, 30], Some(10), 15)?, [12]);
    assert_eq!(numeric(&[9, 8, 20, 9, 9, 20], Some(0), 15)?, [1, 0, 0]);
    assert_eq!(numeric(&[9, 8, 20, 9, 9, 20, 1], Some(0), 15)?, [0, 0]);
    assert_eq!(numeric(&[0, 7, 20, 0, 8, 20], Some(0), 15)?, [0, 9]);
    assert_eq!(numeric(&[8, 20, 9, 20], Some(0), 1)?, [1]);
    Ok(())
}

#[test]
fn numeric_rejects_invalid_or_ambiguous_runs() -> Result<()> {
    for base in [503, u32::MAX] {
        assert!(numeric(&[], Some(base), 15).is_err());
    }
    for ids in [
        &[8, 20, 9, 20, 2][..],
        &[8, 20, 9, 21],
        &[1, 20, 2, 20, 4, 20],
        &[4, 20, 4, 20],
        &[4, 20, 1, 20],
        &[4, 20, 7, 21, 20],
        &[20, 21, 22],
    ] {
        assert!(numeric(ids, Some(0), 15)?.is_empty());
    }
    let mut large = vec![9; 21];
    large.extend([20, 1, 20]);
    assert!(numeric(&large, Some(0), 15)?.is_empty());
    let mut overflow = Vec::new();
    for value in [u64::MAX - 1, u64::MAX] {
        overflow.extend(value.to_string().bytes().map(|b| u32::from(b - b'0')));
        overflow.push(20);
    }
    assert!(numeric(&overflow, Some(0), 15)?.is_empty());
    Ok(())
}

#[test]
fn numeric_padding_sets_a_minimum_not_a_fixed_width() -> Result<()> {
    let growing = [0, 9, 20, 5, 5, 20, 1, 0, 1, 20];
    assert_eq!(numeric(&growing, Some(0), 15)?, [1, 4, 7]);
    assert!(numeric(&[0, 7, 20, 8, 20], Some(0), 15)?.is_empty());
    assert!(numeric(&[0, 7, 20, 0, 0, 8, 20], Some(0), 15)?.is_empty());
    Ok(())
}

#[test]
fn numeric_wins_equal_clipped_lengths_but_not_longer_copy() -> Result<()> {
    let ids = [21, 22, 23, 8, 21, 22, 23, 9, 21, 22, 23];
    assert_eq!(numeric(&ids, Some(0), 2)?, [1, 0]);
    assert_eq!(numeric(&ids, Some(0), 3)?, [9, 21, 22]);
    assert!(numeric(&ids, Some(0), 0)?.is_empty());
    assert_eq!(numeric(&[9, 8, 20, 9, 9, 20], Some(0), 3)?, [1, 0, 0]);
    Ok(())
}
