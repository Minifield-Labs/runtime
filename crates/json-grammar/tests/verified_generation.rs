#![cfg(feature = "verification")]

#[path = "../../text-generation/tests/support/model.rs"]
#[allow(clippy::expect_used)]
mod support;

use minifield_engine_api::{DecodeConstraint, ExecutorError};
use minifield_executor_core::session::Sampling;
use minifield_json_grammar::SchemaGrammar;
use minifield_json_grammar::spec::{SuffixDrafter, generate_schema_verified, refine_drafts};
use minifield_text_generation::{
    GenerationError, NeverCancel, StopReason, SuffixDraftConfig, VerifiedEvent, VerifiedRequest,
    VerifiedResult,
};
use std::cell::Cell;
use support::{Target, load, open};

fn schema_grammar() -> SchemaGrammar {
    let vocab = vec![
        b"{".to_vec(),
        b"\"a\":".to_vec(),
        b"1".to_vec(),
        b"2".to_vec(),
        b"}".to_vec(),
        Vec::new(),
    ];
    let schema = br#"{
        "type":"object",
        "properties":{"a":{"type":"integer","minimum":0,"maximum":2}},
        "required":["a"],
        "additionalProperties":false
    }"#;
    match SchemaGrammar::compile(schema, vocab, 5) {
        Ok(grammar) => grammar,
        Err(error) => panic!("schema compile failed: {error}"),
    }
}

fn draft_config() -> SuffixDraftConfig {
    SuffixDraftConfig {
        proposal_limit: 15,
        history_capacity: 64,
        consensus_min_single: None,
        digit_token_base: None,
    }
}

fn request(prompt_ids: &[u32], draft: Option<SuffixDraftConfig>) -> VerifiedRequest<'_> {
    VerifiedRequest {
        prompt_ids,
        stop_token_ids: &[],
        max_context_tokens: 64,
        max_output_tokens: 16,
        sampling: Sampling::default(),
        draft,
    }
}

fn run_schema(
    ex: &mut Target,
    template: &SchemaGrammar,
    prompt_ids: &[u32],
    draft: Option<SuffixDraftConfig>,
    stops: &[u32],
) -> (VerifiedResult, Vec<u32>, u64) {
    let mut grammar = template.clone();
    let mut ids = Vec::new();
    let mut request = request(prompt_ids, draft);
    request.stop_token_ids = stops;
    let before = ex.inference_work();
    let result = match generate_schema_verified(
        ex,
        &request,
        &mut grammar,
        &mut NeverCancel,
        &mut |event, _| {
            if let VerifiedEvent::Token(id) = event {
                ids.push(id);
            }
        },
    ) {
        Ok(result) => result,
        Err(error) => panic!("schema generation: {error}"),
    };
    let passes = ex.inference_work().since(before).forward_passes;
    assert!(grammar.complete());
    (result, ids, passes)
}

fn short_and_refine_errors(ex: &mut Target, template: &SchemaGrammar) {
    let mut short = template.clone();
    let mut request = request(&[4], None);
    request.max_output_tokens = 2;
    let error =
        generate_schema_verified(ex, &request, &mut short, &mut NeverCancel, &mut |_, _| {});
    assert!(error.is_err());
    let mut out = [0; 16];
    assert!(refine_drafts(template, &mut out, 16).is_err());
}

fn cancel_case(ex: &mut Target, template: &SchemaGrammar, draft: SuffixDraftConfig) {
    let mut cancelled = template.clone();
    let emitted = Cell::new(0_usize);
    let mut emitted_ids = Vec::new();
    let request = request(&[4], Some(draft));
    let error = generate_schema_verified(
        ex,
        &request,
        &mut cancelled,
        &mut || emitted.get() >= 1,
        &mut |event, _| {
            if let VerifiedEvent::Token(id) = event {
                emitted.set(emitted.get() + 1);
                emitted_ids.push(id);
            }
        },
    );
    assert_eq!(error, Err(GenerationError::Cancelled));
    assert_eq!(emitted.get(), 1);
    let mut expected = template.clone();
    for &id in &emitted_ids {
        expected.advance(id);
    }
    assert_eq!(cancelled.allowed(), expected.allowed());
    assert_eq!(cancelled.complete(), expected.complete());
}

fn policy_errors(ex: &mut Target, template: &SchemaGrammar, draft: SuffixDraftConfig) {
    let mut unsupported = request(&[4], Some(draft));
    unsupported.max_output_tokens = 4;
    unsupported.sampling = Sampling {
        temperature: 1.,
        ..Sampling::default()
    };
    let error = generate_schema_verified(
        ex,
        &unsupported,
        &mut template.clone(),
        &mut NeverCancel,
        &mut |_, _| {},
    );
    assert!(matches!(
        error,
        Err(GenerationError::Executor(ExecutorError::Unsupported(_)))
    ));
    for config in [
        SuffixDraftConfig {
            consensus_min_single: Some(2),
            ..draft
        },
        SuffixDraftConfig {
            digit_token_base: Some(0),
            ..draft
        },
    ] {
        let mut request = request(&[4], Some(config));
        request.max_output_tokens = 4;
        let error = generate_schema_verified(
            ex,
            &request,
            &mut template.clone(),
            &mut NeverCancel,
            &mut |_, _| {},
        );
        assert!(matches!(
            error,
            Err(GenerationError::Executor(ExecutorError::Unsupported(_)))
        ));
    }
}

#[test]
fn schema_verified_batch_serial_parity_mismatch_and_bounds() {
    let width = 6_usize;
    let mut embedding = vec![0.0_f32; width * width];
    let mut head = vec![-0.2_f32; width * width];
    for token in 0..width {
        embedding[token * width + token] = 1.0;
    }
    for (source, target) in [(0, 1), (1, 2), (2, 4), (4, 0), (3, 4)] {
        head[target * width + source] = 0.6;
    }
    let model = load(width, &embedding, &head);
    let mut session = open(&model);
    let ex = match session.executor_mut() {
        Ok(ex) => ex,
        Err(error) => panic!("view: {error}"),
    };
    let template = schema_grammar();
    let draft = draft_config();

    let (serial, serial_ids, serial_passes) = run_schema(ex, &template, &[4], None, &[]);
    let (drafted, drafted_ids, drafted_passes) = run_schema(ex, &template, &[4], Some(draft), &[]);
    assert_eq!(serial_ids, drafted_ids);
    assert_eq!(serial.stop_reason, StopReason::ConstraintComplete);
    assert_eq!(drafted.stop_reason, StopReason::ConstraintComplete);
    assert!(
        drafted
            .stats
            .widths
            .iter()
            .enumerate()
            .any(|(index, &count)| index > 0 && count > 0)
    );
    assert!(drafted.stats.accepted > 0);
    assert!(drafted_passes < serial_passes);

    let (mismatch, mismatch_ids, _) =
        run_schema(ex, &template, &[0, 4, 0, 1, 3, 0, 4], Some(draft), &[]);
    assert_eq!(mismatch_ids, serial_ids);
    assert!(mismatch.stats.rejected > 0);
    for (index, &rounds) in mismatch.stats.widths.iter().enumerate() {
        let rejected = index * rounds - mismatch.stats.accepted_by_width[index];
        assert!(rejected <= rounds);
    }

    let stops = [2_u32];
    let (serial_stop, serial_stop_ids, _) = run_schema(ex, &template, &[4], None, &stops);
    let (drafted_stop, drafted_stop_ids, _) = run_schema(ex, &template, &[4], Some(draft), &stops);
    assert_eq!(serial_stop_ids, drafted_stop_ids);
    assert!(!serial_stop_ids.contains(&2));
    assert!(!drafted_stop_ids.contains(&2));
    assert_eq!(serial_stop.stop_reason, StopReason::ConstraintComplete);
    assert_eq!(drafted_stop.stop_reason, StopReason::ConstraintComplete);

    short_and_refine_errors(ex, &template);
    cancel_case(ex, &template, draft);
    policy_errors(ex, &template, draft);
}

#[test]
fn schema_suffix_prefers_8_gram_and_discards_stale_entries() -> Result<(), GenerationError> {
    let key8 = [10, 11, 12, 13, 14, 1, 2, 3];
    let mut drafter = SuffixDrafter::new(64, 100)?;
    for token in key8 {
        drafter.observe(token)?;
    }
    for token in [42, 43, 44] {
        drafter.observe(token)?;
    }
    for token in [1, 2, 3] {
        drafter.observe(token)?;
    }
    for token in [99, 98, 97] {
        drafter.observe(token)?;
    }
    for token in key8 {
        drafter.observe(token)?;
    }
    let mut out = [0; 15];
    let n = drafter.propose(&mut out);
    assert!(n > 0);
    assert_eq!(out[0], 42);

    let mut fallback = SuffixDrafter::new(32, 100)?;
    for token in [1, 2, 3, 99, 7, 8, 9, 1, 2, 3] {
        fallback.observe(token)?;
    }
    let n = fallback.propose(&mut out);
    assert!(n > 0);
    assert_eq!(out[0], 99);

    let mut evicted = SuffixDrafter::new(4, 100)?;
    for token in [1, 2, 3, 4, 1, 2, 3] {
        evicted.observe(token)?;
    }
    assert_eq!(evicted.propose(&mut out), 0);

    let mut retained = SuffixDrafter::new(7, 100)?;
    for token in [1, 1, 1, 1, 4, 1, 1, 1] {
        retained.observe(token)?;
    }
    let n = retained.propose(&mut out);
    assert!(n > 0);
    assert_eq!(out[0], 4);

    let mut expired = SuffixDrafter::new(9, 100)?;
    for token in key8 {
        expired.observe(token)?;
    }
    expired.observe(42)?;
    for token in key8 {
        expired.observe(token)?;
    }
    assert_eq!(expired.propose(&mut out), 0);
    Ok(())
}
