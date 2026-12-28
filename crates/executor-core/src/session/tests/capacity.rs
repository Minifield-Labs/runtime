//! Physical limits on the stepped path, including branches and nested causal sequences.

use super::{mel, params, pcm, pcm_request, peek, prefill, token};
use crate::session::{
    BundleLoadTask, InputChunk, OutputKind, ResidentModel, Sampling, SessionLimits,
    fixtures::{Fixture, finish_load, options},
};
use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{ExecutorError, ResourceLimits};
use serde_json::json;
use std::{cell::RefCell, rc::Rc};

const BUDGET: u64 = 192 << 10;

// A resident-length K or V matrix (512 x 64 or 8192 x 4 floats) is individually
// admissible at load. The pair alone would exceed the entire backend budget.
fn constrained(
    mut fixture: Fixture,
    positions: u64,
) -> (ResidentModel<CpuBackend>, Rc<RefCell<CpuBackend>>) {
    let lane = Rc::new(RefCell::new(CpuBackend::new(
        31,
        ResourceLimits {
            max_allocation_bytes: 128 << 10,
            max_total_bytes: BUDGET,
            max_pending_operations: 4096,
        },
    )));
    fixture.config["max_position_embeddings"] = json!(positions);
    let mut policy = options();
    policy.max_tokens = positions;
    let task = BundleLoadTask::new(Rc::clone(&lane), fixture.source(), policy).expect("admit");
    let model = finish_load(task).expect("load");
    assert_eq!(model.capabilities().max_tokens, positions);
    (model, lane)
}

// One attention layer, six vocabulary scores and a sampled ID.
fn prefix_budget(rows: u64, width: u64) -> u64 {
    (2 * rows * width + 6 + 1) * 4
}

#[test]
fn independent_open_limits_bound_live_and_snapshotted_kv_over_one_weight_set() {
    let (model, lane) = constrained(Fixture::wide(64), 512);
    let weights = model.resident_bytes();
    assert!(2 * weights > BUDGET);
    let report = || lane.borrow().resource_report();
    let mut short = model.open(SessionLimits { max_tokens: 4 }).expect("short");
    let mut long = model.open(SessionLimits { max_tokens: 8 }).expect("long");
    assert_eq!(report().resident_weight_bytes, weights);

    prefill(&mut short, InputChunk::Tokens(vec![1, 3]));
    let prompt = peek(&mut short);
    let live = report().cache_bytes;
    assert!((1..=prefix_budget(4, 64)).contains(&live));
    let branch = short.snapshot().expect("prompt");
    assert_eq!(report().cache_bytes, live);
    assert!(long.restore(branch).is_err());
    prefill(&mut long, InputChunk::Tokens(vec![1, 3]));
    assert_eq!(peek(&mut long), prompt);
    assert!(report().cache_bytes <= live + prefix_budget(8, 64));

    prefill(&mut short, InputChunk::Tokens(vec![5, 2]));
    assert!(report().cache_bytes <= live + prefix_budget(4, 64) + prefix_budget(8, 64));
    assert_eq!(peek(&mut long), prompt);
    prefill(&mut long, InputChunk::Tokens(vec![4]));
    let expected = token(&mut long, Sampling::default());
    let scores = peek(&mut long);
    short.restore(branch).expect("restore prompt");
    assert_eq!(peek(&mut short), prompt);
    prefill(&mut short, InputChunk::Tokens(vec![4]));
    assert_eq!(token(&mut short, Sampling::default()), expected);
    assert_eq!(peek(&mut short), scores);
    assert!(matches!(
        short.prefill(InputChunk::Tokens(vec![0])),
        Err(ExecutorError::ResourceLimit(_))
    ));
    assert!(matches!(
        short.generate(params(OutputKind::Tokens, Some(1))),
        Err(ExecutorError::ResourceLimit(_))
    ));
    prefill(&mut long, InputChunk::Tokens(vec![1, 4, 2, 3]));
    assert_eq!((short.position(), long.position()), (4, 8));
    assert_eq!(peek(&mut short), scores);
    assert_eq!(report().resident_weight_bytes, weights);
    short.close().expect("release both short branches");
    assert!(report().cache_bytes <= prefix_budget(8, 64));
    long.close().expect("release long prefix");
    assert_eq!(report().cache_bytes, 0);
    assert_eq!(report().resident_weight_bytes, weights);
}

#[test]
fn cow_full_pages_charge_only_touched_rows_and_clip_the_final_page() {
    let (model, lane) = constrained(Fixture::text(), 8192);
    let mut s = model.open(SessionLimits { max_tokens: 35 }).expect("short");
    prefill(&mut s, InputChunk::Tokens(vec![1; 32]));
    let first = lane.borrow().resource_report().cache_bytes;
    assert!((32 * 32..=prefix_budget(32, 4)).contains(&first));
    let boundary = s.snapshot().expect("full page");
    prefill(&mut s, InputChunk::Tokens(vec![2; 3]));
    let extra = lane.borrow().resource_report().cache_bytes - first;
    assert!((3 * 32..=prefix_budget(3, 4)).contains(&extra));
    s.restore(boundary).expect("release tail");
    assert_eq!(lane.borrow().resource_report().cache_bytes, first);
}

#[test]
fn cow_stepped_prefill_reduces_decode_copies_without_repacking_saved_prefixes() {
    use crate::sequence::executor::page_counts;

    let (model, lane) = constrained(Fixture::text(), 8192);
    let limits = SessionLimits { max_tokens: 548 };
    let ids: Vec<_> = (0..545).map(|i| (i * 5 + 1) % 6).collect();
    let decode = |s: &mut super::Stream| {
        let before = page_counts().1;
        let id = token(s, Sampling::default());
        let copies = page_counts().1 - before;
        (copies, id, peek(s))
    };

    let mut stepped = model.open(limits).expect("one request");
    prefill(&mut stepped, InputChunk::Tokens(ids.clone()));
    let prompt = stepped.snapshot().expect("partial tail");
    let live = lane.borrow().resource_report().cache_bytes;
    assert!(live <= prefix_budget(limits.max_tokens, 4));
    let expected = decode(&mut stepped);
    assert!(lane.borrow().resource_report().cache_bytes <= live + prefix_budget(32, 4));
    stepped.restore(prompt).expect("restore partial tail");
    assert_eq!(lane.borrow().resource_report().cache_bytes, live);
    assert_eq!(decode(&mut stepped), expected);
    let (packed, token_id, scores) = expected;
    stepped.close().expect("release prompt");

    let mut independent = model.open(limits).expect("separate requests");
    for chunk in ids.chunks(32) {
        prefill(&mut independent, InputChunk::Tokens(chunk.to_vec()));
    }
    let (separate, id, actual) = decode(&mut independent);
    assert_eq!(id, token_id);
    assert_eq!(actual, scores);
    assert!(packed < separate, "{packed} vs {separate} copies");
    independent.close().expect("release separate requests");

    let mut resumed = model.open(limits).expect("unaligned prefix");
    prefill(&mut resumed, InputChunk::Tokens(ids[..17].to_vec()));
    let saved = resumed.snapshot().expect("unaligned snapshot");
    let baseline = lane.borrow().resource_report().cache_bytes;
    prefill(&mut resumed, InputChunk::Tokens(ids[17..].to_vec()));
    let (copies, id, actual) = decode(&mut resumed);
    assert_eq!(copies, separate);
    assert_eq!(id, token_id);
    super::close_scores(&scores, &actual);
    resumed.restore(saved).expect("restore unaligned prefix");
    assert_eq!(lane.borrow().resource_report().cache_bytes, baseline);
    resumed.close().expect("release snapshot");
    assert_eq!(lane.borrow().resource_report().cache_bytes, 0);
}

#[test]
fn queued_codes_do_not_shift_the_root_prefill_slab_boundary() {
    use crate::sequence::executor::page_counts;

    let (model, _) = constrained(Fixture::text().codec(), 8192);
    let decode = |codes| {
        let mut session = model.open(SessionLimits { max_tokens: 514 }).expect("open");
        if codes {
            prefill(&mut session, InputChunk::Codes(vec![vec![1, 3]]));
        }
        prefill(&mut session, InputChunk::Tokens(vec![1; 512]));
        let before = page_counts().1;
        let id = token(&mut session, Sampling::default());
        (page_counts().1 - before, id, peek(&mut session))
    };
    assert_eq!(decode(true), decode(false));
}

#[test]
fn sliding_cache_is_bounded_by_both_open_limit_and_window() {
    let mut fixture = Fixture::text();
    fixture.config["layer_types"] = json!(["sliding_attention"]);
    fixture.config["sliding_window"] = json!(5);
    let (model, lane) = constrained(fixture, 8192);
    for max_tokens in [3, 9] {
        let mut session = model.open(SessionLimits { max_tokens }).expect("open");
        for _ in 0..max_tokens {
            prefill(&mut session, InputChunk::Embeddings(vec![vec![0.25; 4]]));
        }
        assert!(lane.borrow().resource_report().cache_bytes <= prefix_budget(max_tokens.min(5), 4));
        assert_eq!(session.position(), max_tokens);
    }
}

#[test]
fn learned_mel_edges_fit_and_restore_with_small_root_and_encoder_caches() {
    let mut fixture = Fixture::text().audio();
    fixture.config["audio"]["sequence"]["max_position_embeddings"] = json!(8192);
    let (model, lane) = constrained(fixture, 8192);
    let mut session = model.open(SessionLimits { max_tokens: 3 }).expect("open");
    prefill(&mut session, mel(0, 9));
    // Each tower keeps a stable prefix and a provisional row's branch. The
    // encoder also keeps two convolution history rows, but no vocabulary head.
    let encoder = (2 * 3 * 4 + 2 * 4) * 4;
    assert!(lane.borrow().resource_report().cache_bytes <= 2 * (prefix_budget(3, 4) + encoder));
    let edge = session.snapshot().expect("provisional edge");
    prefill(&mut session, mel(9, 17));
    let scores = peek(&mut session);
    session.restore(edge).expect("restore causal edges");
    prefill(&mut session, mel(9, 17));
    assert_eq!(session.position(), 3);
    assert_eq!(peek(&mut session), scores);
    assert_eq!(
        lane.borrow().resource_report().resident_weight_bytes,
        model.resident_bytes()
    );
}

#[test]
fn decoder_caches_fit_expanded_frame_rows_for_shared_and_separate_sequences() {
    let shared = Fixture::text().codec();
    let mut separate = shared.clone().separate_decoder();
    separate.config["codec"]["sequence"]["max_position_embeddings"] = json!(8192);
    let mut reference = None;
    for fixture in [shared, separate] {
        let (model, lane) = constrained(fixture, 8192);
        let mut session = model.open(SessionLimits { max_tokens: 3 }).expect("open");
        prefill(&mut session, InputChunk::Codes(vec![vec![1, 3]]));
        let mut samples = pcm(&mut session, pcm_request(None, false), 8000);
        // Three frames, two spectral rows per frame, one K/V pair of width four.
        assert!(lane.borrow().resource_report().cache_bytes <= 3 * 2 * 2 * 4 * 4);
        let overlap = session.snapshot().expect("decoder prefix");
        let finish = |s: &mut super::Stream| {
            prefill(s, InputChunk::Codes(vec![vec![2, 1], vec![3, 3]]));
            pcm(s, pcm_request(None, true), 8000)
        };
        let tail = finish(&mut session);
        session.restore(overlap).expect("restore decoder");
        assert_eq!(finish(&mut session), tail);
        samples.extend(tail);
        assert_eq!(samples.len(), 12);
        assert!(samples.iter().any(|&sample| sample != 0));
        assert_eq!(
            lane.borrow().resource_report().resident_weight_bytes,
            model.resident_bytes()
        );
        if let Some(expected) = reference {
            assert_eq!(samples, expected);
        }
        reference = Some(samples);
    }
}
