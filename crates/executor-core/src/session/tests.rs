//! Public stepped path against synthetic, in-memory bundles.
#![allow(clippy::expect_used)]

use super::fixtures::{Fixture, backend, load, options};
use super::{
    BundleLoadTask, GenerateParams, InputChunk, OutputChunk, OutputKind, ResidentModel, Sampling,
    Session, SessionLimits, SessionStep,
};
use crate::{
    EncoderInput, PointerQuestion, PointerQuestionKind, SequenceOutput, codec::write_wav_i16,
};
use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{
    CompletionPoll, EncoderOps, EncoderSegments, ExecutorError, InferenceCompletion, InferenceOps,
    TokenChunk,
};
use serde_json::{Value, json};
use std::rc::Rc;

mod batch;
#[path = "../../tests/model_executor/blocks.rs"]
mod blocks;
mod capacity;
mod delta_branch;
mod duplex;
mod fork;
mod kv;
mod mel_block;
mod placed;
mod prefill;
mod shared_prefix;

#[test]
fn conditioned_prefix_keeps_source_private_through_cancel_and_restore() {
    let fixture = Fixture::text().conditioned();
    let mut invalid = fixture.clone();
    invalid.config["audio"]["sequence"]["use_cache"] = json!(true);
    assert!(load(invalid.source()).is_err());

    let model = load(fixture.source()).expect("conditioned decoder");
    let prompt = || InputChunk::Tokens(vec![1, 2]);
    let a = vec![0.2, -0.3, 1.0, 0.5, 0.1, -0.8];
    let b = vec![1.0, 0.5, 0.1, -0.8, 0.2, -0.3];
    let mut stream = open(&model);
    assert!(stream.executor_mut().is_err());
    assert!(stream.prefill(prompt()).is_err());
    prefill(&mut stream, InputChunk::Mel(vec![a.clone()]));
    prefill(&mut stream, InputChunk::Mel(vec![b.clone()]));
    let source = stream.snapshot().expect("source");
    let target = stream.inference_work().forward_passes + 1;
    stream.prefill(prompt()).expect("stage memory");
    pending_until_pass(&mut stream, target);
    stream.cancel().expect("discard prepared memory");
    assert_eq!(stream.position(), 2);
    prefill(&mut stream, prompt());
    let cached = stream.snapshot().expect("cached source");
    let first = peek(&mut stream);
    assert_eq!(stream.position(), 4);
    assert!(stream.prefill(InputChunk::Mel(vec![b.clone()])).is_err());
    let sampled = token(&mut stream, Sampling::default());
    let second = peek(&mut stream);

    let mut other = open(&model);
    prefill(&mut other, InputChunk::Mel(vec![b.clone(), b.clone()]));
    prefill(&mut other, prompt());
    assert_ne!(first, peek(&mut other));
    let mut whole = open(&model);
    prefill(&mut whole, InputChunk::Mel(vec![a, b]));
    prefill(&mut whole, prompt());
    assert_eq!(first, peek(&mut whole));
    stream.restore(source).expect("restore before prompt");
    prefill(&mut stream, prompt());
    assert_eq!(first, peek(&mut stream));
    stream.restore(cached).expect("restore projected memory");
    assert_eq!(sampled, token(&mut stream, Sampling::default()));
    assert_eq!(second, peek(&mut stream));
}

#[test]
fn cow_checkpoint_last_hidden_row_views_the_owned_output() {
    let rows = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let last = rows[3..].as_ptr();
    let hidden = super::checkpoint::HiddenRow::last(rows, 3);
    assert_eq!(hidden.as_ptr(), last);
    assert_eq!(&*hidden, &[4.0, 5.0, 6.0]);
}

#[test]
fn cow_checkpoint_preserves_owned_vectors_and_detaches_only_written_fields() {
    use super::state::Transfer;
    use std::sync::Arc;
    let model = load(Fixture::text().codec().source()).expect("codec");
    let mut s = open(&model);
    let empty = s.snapshot().expect("empty");
    prefill(&mut s, InputChunk::Tokens(vec![1, 2]));
    let rows = vec![vec![1, 2]];
    let data = rows.as_ptr();
    prefill(&mut s, InputChunk::Codes(rows));
    assert_eq!(data, s.state.payload.queue.as_ptr());
    let work = s.inference_work();
    let parked: Vec<_> = (0..64)
        .map(|_| {
            s.state
                .checkpoint(&s.graph, Transfer::Save)
                .expect("freeze")
        })
        .collect();
    assert!(
        parked
            .iter()
            .all(|p| Arc::ptr_eq(&s.state.payload, &p.payload))
    );
    prefill(&mut s, InputChunk::Codes(vec![vec![0, 0]]));
    assert_eq!(s.state.payload.queue.len(), 2);
    for p in parked {
        assert_eq!(p.payload.queue.as_slice(), &[vec![1, 2]]);
        assert_eq!(data, p.payload.queue.as_ptr());
        assert!(Arc::ptr_eq(&p.payload.scores, &s.state.payload.scores));
    }
    s.restore(empty).expect("restore empty");
    assert_eq!(s.position(), 0);
    assert!(s.state.payload.queue.is_empty());
    assert_eq!(s.inference_work(), work);
}

fn repeated_restore(s: &mut Stream, id: super::SnapshotId) {
    let work = s.inference_work();
    for _ in 0..1_000 {
        s.restore(id).expect("reuse snapshot");
    }
    assert_eq!(s.inference_work(), work);
}

type Stream = Session<CpuBackend>;

fn open<B: EncoderOps>(model: &ResidentModel<B>) -> Session<B> {
    model
        .open(SessionLimits {
            max_tokens: model.capabilities().max_tokens,
        })
        .expect("open")
}

fn until_ready<T>(mut poll: impl FnMut() -> CompletionPoll<T>) -> minifield_engine_api::Result<T> {
    let start = std::time::Instant::now();
    loop {
        if let CompletionPoll::Ready(result) = poll() {
            return result;
        }
        assert!(
            start.elapsed() < std::time::Duration::from_secs(60),
            "operation stalled"
        );
        std::thread::yield_now();
    }
}

fn complete<C: InferenceCompletion>(mut task: C) -> C::Output {
    until_ready(|| task.poll_step()).expect("completion")
}

fn step<B: EncoderOps>(session: &mut Session<B>) -> SessionStep {
    until_ready(|| session.poll()).expect("session step")
}

fn pending_until_pass(s: &mut Stream, target: u64) {
    for _ in 0..10_000 {
        let before = s.inference_work().forward_passes;
        assert!(matches!(s.poll(), CompletionPoll::Pending));
        let after = s.inference_work().forward_passes;
        assert!((before..=before + 1).contains(&after));
        if after == target {
            return;
        }
    }
    panic!("no progress to the requested cancellation boundary");
}

fn prefill<B: EncoderOps>(s: &mut Session<B>, chunk: InputChunk) {
    s.prefill(chunk).expect("start prefill");
    assert!(matches!(step(s), SessionStep::Prefilled));
}

fn params(output: OutputKind, max_steps: Option<u64>) -> GenerateParams {
    GenerateParams {
        output,
        max_steps,
        sampling: Sampling::default(),
        advance: max_steps.is_some(),
        finish: false,
    }
}

fn next<B: EncoderOps>(s: &mut Session<B>, done: bool) -> OutputChunk {
    let SessionStep::Generated {
        chunk: Some(chunk),
        done: terminal,
    } = step(s)
    else {
        panic!("expected visible result");
    };
    assert_eq!(terminal, done);
    chunk
}

fn one<B: EncoderOps>(s: &mut Session<B>, request: GenerateParams) -> OutputChunk {
    s.generate(request).expect("start generation");
    next(s, true)
}

fn peek<B: EncoderOps>(s: &mut Session<B>) -> Vec<f32> {
    let request = GenerateParams {
        advance: false,
        ..params(OutputKind::Logits, Some(1))
    };
    let OutputChunk::Logits(raw) = one(s, request) else {
        panic!("raw logits")
    };
    raw
}

fn token<B: EncoderOps>(s: &mut Session<B>, sampling: Sampling) -> u32 {
    let OutputChunk::Token(id) = one(
        s,
        GenerateParams {
            sampling,
            ..params(OutputKind::Tokens, Some(1))
        },
    ) else {
        panic!("token")
    };
    id
}

fn close_scores(a: &[f32], b: &[f32]) {
    assert!(!a.is_empty());
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= 1.0e-5, "{x} vs {y}");
    }
}

#[test]
fn direct_rows_match_reference_and_split_token_or_embedding_prefills() {
    let fixture = Fixture::text().direct();
    let table = &fixture.tensors["model.embed_tokens.weight"].1;
    let ids = vec![2, 5, 1, 4];
    let embedded: Vec<_> = ids
        .iter()
        .map(|&i| table[i as usize * 4..][..4].to_vec())
        .collect();
    let model = load(fixture.source()).expect("direct");
    let mut text = open(&model);
    let mut split = open(&model);
    prefill(&mut text, InputChunk::Tokens(ids.clone()));
    prefill(&mut split, InputChunk::Tokens(ids[..2].to_vec()));
    prefill(&mut split, InputChunk::Tokens(ids[2..].to_vec()));
    let expected = peek(&mut text);
    close_scores(&expected, &peek(&mut split));
    let mut reference = open(&model);
    for rows in [
        embedded,
        vec![vec![0.2, -0.5, 1.3, 0.4], vec![2.0, 3.0, -0.8, 0.1]],
    ] {
        let task = reference
            .executor_mut()
            .expect("executor")
            .forward_embeddings(
                None,
                rows.iter().flatten().copied().collect(),
                SequenceOutput::Scores,
            )
            .expect("reference");
        let scores = complete(task).scores;
        if rows.len() == ids.len() {
            close_scores(&scores, &expected);
        }
        let mut mel = open(&model);
        let mut embeddings = open(&model);
        let mut whole = open(&model);
        prefill(&mut whole, InputChunk::Embeddings(rows.clone()));
        for row in rows {
            prefill(&mut mel, InputChunk::Mel(vec![row.clone()]));
            prefill(&mut embeddings, InputChunk::Embeddings(vec![row]));
        }
        for session in [&mut mel, &mut embeddings, &mut whole] {
            close_scores(&peek(session), &scores);
        }
    }
    assert_eq!(text.position(), 4);
    let greedy = token(&mut split, Sampling::default());
    let OutputChunk::Logits(pre_append) = one(&mut text, params(OutputKind::Logits, Some(1)))
    else {
        panic!("logits")
    };
    assert_eq!(pre_append, expected);
    assert_eq!(text.position(), 5);
    assert_eq!(
        expected[greedy as usize].to_bits(),
        expected
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max)
            .to_bits()
    );
    close_scores(&peek(&mut split), &peek(&mut text));
}

#[test]
fn cow_checkpoint_classes_and_segmented_pointers_are_raw_single_results() {
    let model = load(Fixture::text().classifier().source()).expect("classifier");
    let ids = [3, 2, 1, 4, 5, 0];
    let reference = complete(
        open(&model)
            .classifier_mut()
            .expect("classifier")
            .classify(TokenChunk::all(&ids))
            .expect("classify"),
    );
    let mut s = open(&model);
    prefill(&mut s, InputChunk::Tokens(ids.to_vec()));
    assert!(s.generate(params(OutputKind::Tokens, Some(1))).is_err());
    for _ in 0..2 {
        let OutputChunk::Classes(raw) = one(&mut s, params(OutputKind::Classes, None)) else {
            panic!("classes")
        };
        close_scores(&raw, &reference);
        assert_eq!(s.position(), 6);
    }
    let model = load(Fixture::text().pointer().source()).expect("encoder");
    let input = EncoderInput {
        token_ids: ids.to_vec(),
        segments: EncoderSegments::new(vec![1, 1, 1, 2, 2, 2]).expect("segments"),
        questions: [0, 3]
            .map(|i| PointerQuestion {
                query_index: i,
                option_indices: vec![i + 1, i + 2],
                kind: PointerQuestionKind::Choice,
            })
            .to_vec(),
    };
    let reference = complete(
        open(&model)
            .pointer_mut()
            .expect("pointer")
            .begin_predict(input.clone())
            .expect("predict"),
    );
    let mut s = open(&model);
    let request = params(OutputKind::Pointers, None);
    assert!(s.generate(request).is_err());
    prefill(&mut s, InputChunk::Pointer(input.clone()));
    let id = s.snapshot().expect("pointer snapshot");
    repeated_restore(&mut s, id);
    let mut changed = input;
    changed.token_ids.reverse();
    prefill(&mut s, InputChunk::Pointer(changed));
    s.restore(id).expect("pointer restore");
    let OutputChunk::Pointers(result) = one(&mut s, request) else {
        panic!("pointers")
    };
    assert_eq!(reference, result);
    assert_eq!(s.position(), 6);
}

#[test]
fn invalid_or_busy_operations_are_atomic_at_exact_capacity() {
    let model = load(Fixture::text().direct().source()).expect("model");
    let mut s = model.open(SessionLimits { max_tokens: 3 }).expect("open");
    let request = params(OutputKind::Tokens, Some(1));
    assert!(s.generate(request).is_err());
    for input in [
        InputChunk::Tokens(vec![]),
        InputChunk::Tokens(vec![6]),
        InputChunk::Embeddings(vec![vec![1.0; 4], vec![2.0]]),
        InputChunk::Mel(vec![vec![f32::NAN; 4]]),
        InputChunk::Mel(vec![]),
    ] {
        assert!(s.prefill(input).is_err());
        assert_eq!(s.position(), 0);
    }
    let id = s.snapshot().expect("empty snapshot");
    assert_ne!(id, 0);
    s.prefill(InputChunk::Tokens(vec![1, 3])).expect("prefill");
    assert!(s.snapshot().is_err());
    assert!(s.restore(id).is_err());
    assert!(s.generate(request).is_err());
    assert!(s.prefill(InputChunk::Tokens(vec![2])).is_err());
    assert_eq!(s.position(), 0);
    assert!(matches!(step(&mut s), SessionStep::Prefilled));
    assert_eq!(s.position(), 2);
    for invalid in [
        params(OutputKind::Tokens, Some(0)),
        params(OutputKind::Logits, None),
        GenerateParams {
            advance: false,
            ..params(OutputKind::Logits, Some(2))
        },
        GenerateParams {
            sampling: Sampling {
                temperature: f32::NAN,
                ..Sampling::default()
            },
            ..request
        },
    ] {
        assert!(s.generate(invalid).is_err());
    }
    assert!(matches!(
        s.generate(params(OutputKind::Tokens, Some(2))),
        Err(ExecutorError::ResourceLimit(_))
    ));
    s.generate(request).expect("one step left");
    assert!(s.snapshot().is_err());
    assert!(s.prefill(InputChunk::Tokens(vec![2])).is_err());
    assert!(matches!(next(&mut s, true), OutputChunk::Token(_)));
    assert!(matches!(
        s.poll(),
        CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
    ));
    let at_capacity = peek(&mut s);
    assert_eq!(s.position(), 3);
    assert!(matches!(
        s.prefill(InputChunk::Tokens(vec![4])),
        Err(ExecutorError::ResourceLimit(_))
    ));
    assert!(matches!(
        s.generate(request),
        Err(ExecutorError::ResourceLimit(_))
    ));
    assert!(
        s.restore(open(&model).snapshot().expect("foreign"))
            .is_err()
    );
    assert!(s.restore(0).is_err());
    assert_eq!(peek(&mut s), at_capacity);
    s.restore(id).expect("empty");
    assert_eq!(s.position(), 0);
    assert!(s.generate(request).is_err());
}

#[test]
fn selected_eos_is_published_with_its_append_and_ends_the_request() {
    let mut fixture = Fixture::text();
    fixture.config["eos_token_id"] = json!(0);
    fixture
        .tensors
        .get_mut("model.embed_tokens.weight")
        .expect("embedding")
        .1
        .fill(0.0);
    let model = load(fixture.source()).expect("eos model");
    let mut s = open(&model);
    prefill(&mut s, InputChunk::Tokens(vec![3]));
    let id = s.snapshot().expect("prompt");
    assert_eq!(
        one(&mut s, params(OutputKind::Tokens, Some(5))),
        OutputChunk::Token(0)
    );
    assert_eq!(s.position(), 2);
    s.restore(id).expect("prompt");
    assert_eq!(
        one(&mut s, params(OutputKind::Logits, Some(5))),
        OutputChunk::Logits(vec![0.0; 6])
    );
    assert_eq!(s.position(), 2);
    s.generate(params(OutputKind::Tokens, Some(1)))
        .expect("eos");
    assert_eq!(
        step(&mut s),
        SessionStep::Generated {
            chunk: None,
            done: true
        }
    );
    assert_eq!(s.position(), 2);
}

#[test]
fn backend_failure_ends_the_unpublished_step_but_not_its_predecessor() {
    let lane = backend();
    let model = complete(
        BundleLoadTask::new(Rc::clone(&lane), Fixture::text().source(), options()).expect("load"),
    );
    let mut s = open(&model);
    prefill(&mut s, InputChunk::Tokens(vec![2]));
    s.generate(params(OutputKind::Tokens, Some(2)))
        .expect("start");
    assert!(matches!(next(&mut s, false), OutputChunk::Token(_)));
    assert_eq!(s.position(), 2);
    assert!(matches!(s.poll(), CompletionPoll::Pending));
    lane.borrow_mut().advance_generation().expect("invalidate");
    assert!(matches!(
        s.poll(),
        CompletionPoll::Ready(Err(ExecutorError::StaleBuffer))
    ));
    assert_eq!(s.position(), 2);
    assert!(matches!(
        s.poll(),
        CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
    ));
}

fn random() -> Sampling {
    Sampling {
        temperature: 0.95,
        top_k: 3,
        rep_penalty: 1.2,
        rep_window: 3,
        seed: None,
    }
}

#[test]
fn cancellation_and_reusable_snapshots_preserve_only_emitted_steps() {
    let lane = backend();
    let model = complete(
        BundleLoadTask::new(Rc::clone(&lane), Fixture::text().source(), options()).expect("load"),
    );
    let mut control = open(&model);
    let mut s = open(&model);
    let seeded = Sampling {
        seed: Some(817),
        ..random()
    };
    for stream in [&mut s, &mut control] {
        prefill(stream, InputChunk::Tokens(vec![2, 4]));
        token(stream, seeded);
    }
    let id = s.snapshot().expect("snapshot");
    let scores = peek(&mut s);
    let before = s.inference_work();
    s.prefill(InputChunk::Tokens(vec![1; 56])).expect("prefill");
    pending_until_pass(&mut s, before.forward_passes + 1);
    assert_eq!(s.position(), 3);
    s.cancel().expect("cancel");
    assert_eq!(peek(&mut s), scores);
    let mut expected = Vec::new();
    for _ in 0..3 {
        expected.push((token(&mut control, random()), peek(&mut control)));
    }
    for _ in 0..2 {
        prefill(&mut s, InputChunk::Tokens(vec![5, 1, 3]));
        let work = s.inference_work();
        s.restore(id).expect("restore");
        assert_eq!(s.inference_work(), work);
        assert_eq!(peek(&mut s), scores);
        s.generate(GenerateParams {
            sampling: random(),
            ..params(OutputKind::Tokens, Some(3))
        })
        .expect("generate");
        let OutputChunk::Token(first) = next(&mut s, false) else {
            panic!("token")
        };
        assert_eq!(s.position(), 4);
        assert_eq!(first, expected[0].0);
        assert!(matches!(s.poll(), CompletionPoll::Pending));
        s.cancel().expect("cancel next step");
        assert_eq!(peek(&mut s), expected[0].1);
        for (id, logits) in &expected[1..] {
            assert_eq!(token(&mut s, random()), *id);
            assert_eq!(peek(&mut s), *logits);
        }
    }
    assert!(s.inference_work().forward_passes > before.forward_passes);
    control.close().expect("close control");
    s.prefill(InputChunk::Tokens(vec![1, 2]))
        .expect("last prefill");
    assert!(matches!(s.poll(), CompletionPoll::Pending));
    s.close().expect("close pending");
    lane.borrow().poll_retired_fences().expect("retire");
    let report = lane.borrow().resource_report();
    assert_eq!(report.pending_operations, 0);
    assert_eq!(report.cache_bytes, 0);
    assert_eq!(report.staged_branch_bytes, 0);
    let mut fresh = open(&model);
    assert!(fresh.restore(id).is_err());
    prefill(&mut fresh, InputChunk::Tokens(vec![1, 2]));
    let stale = fresh.snapshot().expect("live");
    prefill(&mut fresh, InputChunk::Tokens(vec![5]));
    lane.borrow_mut().advance_generation().expect("generation");
    assert!(fresh.restore(stale).is_err());
    assert_eq!(fresh.position(), 3);
}

fn mel(start: i16, end: i16) -> InputChunk {
    InputChunk::Mel(
        (start..end)
            .map(|i| {
                vec![
                    f32::from(i % 5) - 1.7,
                    f32::from(i) * 0.07,
                    f32::from(i % 3) + 0.1,
                ]
            })
            .collect(),
    )
}

fn match_fresh(s: &mut Stream, model: &ResidentModel<CpuBackend>, count: i16, position: u64) {
    let mut full = open(model);
    prefill(&mut full, mel(0, count));
    assert_eq!(s.position(), position);
    assert_eq!(full.position(), position);
    close_scores(&peek(s), &peek(&mut full));
    let boundary = s.snapshot().expect("boundary");
    repeated_restore(s, boundary);
    assert_eq!(
        token(s, Sampling::default()),
        token(&mut full, Sampling::default())
    );
    s.restore(boundary).expect("restore segment");
}

#[test]
fn cow_checkpoint_learned_mel_replaces_only_provisional_edges_and_replays_after_divergence() {
    for complete in [false, true] {
        let mut fixture = Fixture::text().audio();
        fixture.config["audio"]["sequence"]["use_cache"] = json!(!complete);
        let model = load(fixture.source()).expect("learned");
        let mut s = open(&model);
        prefill(&mut s, mel(0, 9));
        match_fresh(&mut s, &model, 9, 2);
        let nine = s.snapshot().expect("9");
        repeated_restore(&mut s, nine);
        let scores = peek(&mut s);
        s.prefill(mel(9, 16)).expect("append");
        assert!(matches!(s.poll(), CompletionPoll::Pending));
        s.cancel().expect("discard");
        assert_eq!(peek(&mut s), scores);
        prefill(&mut s, mel(9, 16));
        let at_sixteen = peek(&mut s);
        match_fresh(&mut s, &model, 16, 2);
        prefill(&mut s, mel(16, 17));
        match_fresh(&mut s, &model, 17, 3);
        prefill(&mut s, mel(17, 25));
        match_fresh(&mut s, &model, 25, 4);
        s.restore(nine).expect("first restore");
        prefill(&mut s, mel(9, 10));
        match_fresh(&mut s, &model, 10, 2);
        prefill(&mut s, mel(-5, 4));
        s.restore(nine).expect("reuse");
        prefill(&mut s, mel(9, 16));
        assert_eq!(peek(&mut s), at_sixteen);
        let mut aligned = open(&model);
        prefill(&mut aligned, mel(0, 8));
        prefill(&mut aligned, mel(8, 9));
        match_fresh(&mut aligned, &model, 9, 2);
        let mut tight = model.open(SessionLimits { max_tokens: 2 }).expect("tight");
        prefill(&mut tight, mel(0, 9));
        prefill(&mut tight, mel(9, 16));
        assert!(matches!(
            tight.prefill(mel(16, 17)),
            Err(ExecutorError::ResourceLimit(_))
        ));
        assert_eq!(peek(&mut tight), at_sixteen);
    }
}

fn pcm_request(steps: Option<u64>, finish: bool) -> GenerateParams {
    GenerateParams {
        finish,
        ..params(OutputKind::Pcm, steps)
    }
}

fn pcm(s: &mut Stream, request: GenerateParams, hz: u32) -> Vec<i16> {
    s.generate(request).expect("pcm");
    let mut samples = Vec::new();
    loop {
        let SessionStep::Generated { chunk, done } = step(s) else {
            panic!("expected pcm")
        };
        if let Some(OutputChunk::Pcm { pcm, sample_rate }) = chunk {
            assert!(!pcm.is_empty());
            assert_eq!(sample_rate, hz);
            samples.extend(pcm);
        } else {
            assert!(chunk.is_none() && done);
        }
        if done {
            return samples;
        }
    }
}

#[test]
fn cow_checkpoint_queued_rows_and_overlap_survive_rollback_and_explicit_final_drain() {
    let mut fixture = Fixture::text().codec();
    fixture.config["codec"]["frame_stack"] = json!(1);
    let model = load(fixture.source()).expect("codec");
    let rows = vec![vec![1, 3], vec![2, 1], vec![3, 3], vec![0, 1]];
    let mut full = open(&model);
    prefill(&mut full, InputChunk::Codes(rows.clone()));
    let reference = pcm(&mut full, pcm_request(None, true), 8000);
    assert_eq!(reference.len(), 8);
    assert!(reference.iter().any(|&v| v != 0));
    let mut s = model.open(SessionLimits { max_tokens: 4 }).expect("open");
    for invalid in [vec![], vec![vec![4, 0]], vec![vec![1, 2], vec![1]]] {
        assert!(s.prefill(InputChunk::Codes(invalid)).is_err());
    }
    assert!(s.generate(pcm_request(None, true)).is_err());
    let work = s.inference_work();
    prefill(&mut s, InputChunk::Codes(rows[..1].to_vec()));
    let queued = s.snapshot().expect("queued");
    repeated_restore(&mut s, queued);
    prefill(&mut s, InputChunk::Codes(vec![vec![0, 0]]));
    assert_eq!(s.inference_work(), work);
    s.restore(queued).expect("discard queue tail");
    assert!(pcm(&mut s, pcm_request(None, false), 8000).is_empty());
    let overlap = s.snapshot().expect("trimmed overlap");
    repeated_restore(&mut s, overlap);
    assert_eq!(pcm(&mut s, pcm_request(None, true), 8000).len(), 2);
    assert!(s.prefill(InputChunk::Codes(vec![vec![1, 1]])).is_err());
    assert!(s.generate(pcm_request(None, true)).is_err());
    for _ in 0..2 {
        s.restore(overlap).expect("restore overlap");
        prefill(&mut s, InputChunk::Codes(rows[1..].to_vec()));
        assert_eq!(s.position(), 4);
        assert!(matches!(
            s.prefill(InputChunk::Codes(vec![vec![1, 3]])),
            Err(ExecutorError::ResourceLimit(_))
        ));
        let mut split = pcm(&mut s, pcm_request(None, false), 8000);
        split.extend(pcm(&mut s, pcm_request(None, true), 8000));
        assert_eq!(split, reference);
    }
    s.restore(queued).expect("reuse queue");
    prefill(&mut s, InputChunk::Codes(rows[1..].to_vec()));
    let before = s.inference_work().forward_passes;
    s.generate(pcm_request(None, true)).expect("drain");
    pending_until_pass(&mut s, before + 2);
    s.cancel().expect("cancel after padding");
    assert_eq!(pcm(&mut s, pcm_request(None, true), 8000), reference);
}

fn dense(f: &mut Fixture, key: &str, shape: &[usize], scale: f32) {
    let values = (0..shape.iter().product::<usize>())
        .map(|i| {
            let value = i16::try_from((i * 11 + 5) % 17).expect("small");
            (f32::from(value) - 8.0) * scale
        })
        .collect();
    f.tensors
        .insert(format!("{key}.weight"), (shape.to_vec(), values));
}

fn constant(f: &mut Fixture, key: &str, shape: &[usize], value: f32) {
    f.tensors.insert(
        key.to_owned(),
        (shape.to_vec(), vec![value; shape.iter().product()]),
    );
}

// Independent hybrid sequence inventory. The predictor uses a single complete gated
// attention block; the other two sequences include causal convolution and sandwich norms.
fn hybrid(f: &mut Fixture, prefix: &str, width: usize, layers: &[&str]) -> Value {
    let sandwich = layers.len() > 1;
    let vocab = if prefix.is_empty() { 64 } else { 0 };
    let heads = width / 4;
    let config = json!({
        "hidden_size":width,"intermediate_size":width*2,"vocab_size":vocab,
        "num_attention_heads":heads,"num_key_value_heads":heads/2,"head_dim":4,
        "num_hidden_layers":layers.len(),"layer_types":layers,"conv_width":3,"sliding_window":12,
        "rope_theta":1_000_000.0, "rope_dim": if prefix.is_empty() { 2 } else { 4 },
        "sliding_rope_theta":1_000_000.0,"sliding_rope_dim":4,"norm_eps":1e-5,
        "max_position_embeddings":64,"use_sandwich_norm":sandwich, "use_cache":sandwich,
        "attention_gate":true,"tie_word_embeddings":vocab>0,"dtype":"float32"
    });
    constant(
        f,
        &format!("{prefix}model.embedding_norm.weight"),
        &[width],
        1.0,
    );
    for (i, kind) in layers.iter().enumerate() {
        let key = format!("{prefix}model.layers.{i}");
        for name in ["operator_norm", "ffn_norm"] {
            constant(f, &format!("{key}.{name}.weight"), &[width], 1.0);
            if sandwich {
                constant(f, &format!("{key}.post_{name}.weight"), &[width], 1.0);
            }
        }
        for name in ["w1", "w3"] {
            dense(
                f,
                &format!("{key}.feed_forward.{name}"),
                &[width * 2, width],
                0.02,
            );
        }
        dense(
            f,
            &format!("{key}.feed_forward.w2"),
            &[width, width * 2],
            0.02,
        );
        if *kind == "conv" {
            dense(f, &format!("{key}.conv.in_proj"), &[3 * width, width], 0.02);
            constant(f, &format!("{key}.conv.conv.weight"), &[width, 1, 3], 0.1);
            dense(f, &format!("{key}.conv.out_proj"), &[width, width], 0.02);
        } else {
            for (name, out) in [
                ("q_proj", width),
                ("k_proj", width / 2),
                ("v_proj", width / 2),
                ("out_proj", width),
                ("gate_proj", heads),
            ] {
                dense(f, &format!("{key}.self_attn.{name}"), &[out, width], 0.02);
            }
            for name in ["q_layernorm", "k_layernorm"] {
                constant(f, &format!("{key}.self_attn.{name}.weight"), &[4], 1.0);
            }
        }
    }
    config
}

fn polar_fixture() -> Fixture {
    let mut fixture = Fixture {
        config: Value::Null,
        tensors: std::collections::BTreeMap::new(),
    };
    fixture.config = hybrid(&mut fixture, "", 16, &["conv", "full_attention"]);
    dense(&mut fixture, "model.embed_tokens", &[64, 16], 0.05);
    let predictor = hybrid(&mut fixture, "predictor.sequence.", 8, &["full_attention"]);
    fixture.config["predictor"] = json!({"codebook_count":12,"vocab_size":2017,"eos_code":2016,
        "reveal_schedule":[4,4,4],"sequence":predictor});
    dense(&mut fixture, "predictor.proj_in", &[96, 16], 0.05);
    constant(&mut fixture, "predictor.proj_in.bias", &[96], 0.0);
    constant(&mut fixture, "predictor.mask_embd.weight", &[1, 8], 0.1);
    constant(&mut fixture, "predictor.head_norm.weight", &[12, 8], 1.0);
    for book in 0..12 {
        let mut embeddings = vec![0.0; 2017 * 8];
        embeddings[(book * 7 + 3) * 8..][..8].fill(0.5);
        fixture.tensors.insert(
            format!("predictor.codebook_embds.{book}.weight"),
            (vec![2017, 8], embeddings),
        );
        dense(
            &mut fixture,
            &format!("predictor.out_embds.{book}"),
            &[2017, 16],
            0.01,
        );
    }
    let codec = hybrid(
        &mut fixture,
        "codec.sequence.",
        8,
        &["conv", "sliding_attention"],
    );
    fixture.config["codec"] = json!({"codebook_count":12,"codebook_size":2016,"fsq_dim":4,
        "frame_stack":6,"n_fft":1280,"hop_length":320,"sample_rate":24000,
        "projection_size":256,"spectrum":"polar","sequence":codec});
    constant(&mut fixture, "codec.codebook.weight", &[2016, 4], 0.1);
    for (name, rows, cols, bias) in [
        ("quant_proj", 256, 48, 0.0),
        ("input_proj", 8, 256, 0.0),
        ("output_proj", 1282, 8, -5.0),
    ] {
        dense(&mut fixture, &format!("codec.{name}"), &[rows, cols], 0.01);
        constant(&mut fixture, &format!("codec.{name}.bias"), &[rows], bias);
    }
    fixture
}

#[test]
fn hybrid_predictor_and_polar_synthesis_replay_float_samples_bit_for_bit() {
    let fixture = polar_fixture();
    let feedback: Vec<_> = (0..12)
        .map(|i| {
            fixture.tensors[&format!("predictor.out_embds.{i}.weight")]
                .1
                .clone()
        })
        .collect();
    let model = load(fixture.source()).expect("hybrid model");
    let mut s = open(&model);
    prefill(&mut s, InputChunk::Tokens(vec![1, 2, 3]));
    let prompt = s.snapshot().expect("prompt");
    let OutputChunk::Codes(codes) = one(&mut s, params(OutputKind::Codes, Some(1))) else {
        panic!("codes")
    };
    assert_eq!(codes.len(), 12);
    assert!(codes.iter().all(|&c| c < 2016));
    assert_eq!(s.position(), 4);
    let scores = peek(&mut s);
    let mut sum = vec![0.0; 16];
    for (&id, table) in codes.iter().zip(feedback) {
        for (x, y) in sum.iter_mut().zip(&table[id as usize * 16..][..16]) {
            *x += y;
        }
    }
    let mut control = open(&model);
    prefill(&mut control, InputChunk::Tokens(vec![1, 2, 3]));
    prefill(&mut control, InputChunk::Embeddings(vec![sum]));
    close_scores(&scores, &peek(&mut control));
    let mut previous = None;
    for _ in 0..2 {
        s.restore(prompt).expect("restore prompt");
        let samples = pcm(&mut s, pcm_request(Some(1), true), 24000);
        assert_eq!(samples.len(), 1920);
        assert_eq!(s.position(), 4);
        assert_eq!(peek(&mut s), scores);
        assert_eq!(
            s.state.payload.history.as_slice(),
            std::slice::from_ref(&codes)
        );
        let wav = write_wav_i16(&samples, 24000).expect("wav");
        assert_eq!(&wav[..4], b"RIFF");
        assert_eq!(wav.len(), 44 + 1920 * 2);
        let decoder = s.state.decoder.as_ref().expect("decoded");
        assert_eq!(decoder.position(), 6);
        let bits: Vec<_> = decoder
            .samples()
            .iter()
            .copied()
            .map(f32::to_bits)
            .collect();
        assert_eq!(bits.len(), 1920);
        if let Some(old) = previous.replace((bits, samples)) {
            assert_eq!(previous.as_ref(), Some(&old));
        }
    }
}

#[test]
fn cow_checkpoint_partial_reveal_and_stochastic_continuation_with_overlap_are_transactional() {
    let model = load(Fixture::text().predictor().codec().source()).expect("predictor");
    let mut s = open(&model);
    let mut control = open(&model);
    let start = GenerateParams {
        sampling: Sampling {
            seed: Some(9),
            top_k: 2,
            ..random()
        },
        ..pcm_request(Some(1), false)
    };
    let continuation = GenerateParams {
        sampling: Sampling {
            top_k: 2,
            ..random()
        },
        ..pcm_request(Some(2), true)
    };
    for stream in [&mut s, &mut control] {
        prefill(stream, InputChunk::Tokens(vec![1, 4, 3]));
    }
    let before = s.inference_work().forward_passes;
    s.generate(start).expect("predict");
    pending_until_pass(&mut s, before + 2);
    s.cancel().expect("discard partial reveal");
    assert_eq!(s.position(), 3);
    assert_eq!(pcm(&mut s, start, 8000), pcm(&mut control, start, 8000));
    assert_eq!(s.position(), 4);
    let checkpoint = s.snapshot().expect("overlap");
    repeated_restore(&mut s, checkpoint);
    let expected = pcm(&mut control, continuation, 8000);
    assert_eq!(expected.len(), 11);
    for _ in 0..2 {
        prefill(&mut s, InputChunk::Tokens(vec![2, 2, 3]));
        pcm(&mut s, start, 8000);
        s.restore(checkpoint).expect("replay");
        assert_eq!(s.position(), 4);
        s.generate(continuation).expect("resume");
        let OutputChunk::Pcm {
            pcm: mut actual, ..
        } = next(&mut s, false)
        else {
            panic!("pcm")
        };
        assert_eq!(s.position(), 5);
        s.cancel().expect("cancel after one frame");
        actual.extend(pcm(
            &mut s,
            GenerateParams {
                max_steps: Some(1),
                ..continuation
            },
            8000,
        ));
        assert_eq!(actual, expected);
        assert_eq!(s.position(), 6);
        assert_eq!(s.state.payload.history, control.state.payload.history);
        assert_eq!(peek(&mut s), peek(&mut control));
        // The resumed final step drained the tail. New root conditioning does
        // not reopen a finished decoder; branch again from the saved overlap.
        assert!(s.generate(start).is_err());
        prefill(&mut s, InputChunk::Tokens(vec![2]));
        assert!(s.generate(start).is_err());
        s.restore(checkpoint).expect("reopen unfinished branch");
        assert_eq!(s.position(), 4);
    }
}

fn eos_fixture() -> Fixture {
    let mut f = Fixture::text().predictor().codec();
    for (key, (_, values)) in &mut f.tensors {
        if key.starts_with("predictor.") {
            values.fill(if key.contains("norm") || key.contains("mask_embd") {
                1.0
            } else {
                0.0
            });
        }
    }
    f.tensors
        .get_mut("predictor.codebook_embds.0.weight")
        .expect("table")
        .1[16..]
        .fill(1.0);
    f
}

#[test]
fn cow_checkpoint_first_frame_pcm_eos_finalizes_until_an_earlier_snapshot_is_restored() {
    let model = load(eos_fixture().source()).expect("eos");
    let mut s = open(&model);
    prefill(&mut s, InputChunk::Tokens(vec![2, 3]));
    let prompt = s.snapshot().expect("before prediction");
    let request = pcm_request(Some(1), false);
    assert!(pcm(&mut s, request, 8000).is_empty());
    let end = s.snapshot().expect("EOS");
    repeated_restore(&mut s, end);
    assert!(s.state.frame_eos);
    assert_eq!(s.position(), 2);
    let input = InputChunk::Codes(vec![vec![0, 2]]);
    assert!(matches!(
        s.prefill(input.clone()),
        Err(ExecutorError::InvalidArgument(_))
    ));
    prefill(&mut s, InputChunk::Tokens(vec![1]));
    assert!(matches!(
        s.generate(request),
        Err(ExecutorError::InvalidArgument(_))
    ));

    s.restore(prompt).expect("restore before eos");
    prefill(&mut s, input);
    assert_eq!(pcm(&mut s, pcm_request(None, true), 8000).len(), 4);
}

#[test]
fn switching_to_codes_requires_draining_partial_pcm_before_predictor_eos() {
    let mut f = eos_fixture();
    // Book zero prefers code zero, then EOS once the repeated score is penalized.
    f.tensors
        .get_mut("predictor.codebook_embds.0.weight")
        .expect("table")
        .1[..4]
        .fill(2.0);
    let model = load(f.source()).expect("predictor");
    let mut s = open(&model);
    prefill(&mut s, InputChunk::Tokens(vec![2, 3]));
    let first = pcm(&mut s, pcm_request(Some(1), false), 8000);
    assert_eq!(first.len(), 1);
    let overlap = s.snapshot().expect("pending overlap");
    let position = s.position();
    let codes = GenerateParams {
        sampling: Sampling {
            rep_penalty: 4.0,
            rep_window: 1,
            ..Sampling::default()
        },
        ..params(OutputKind::Codes, Some(1))
    };
    assert!(matches!(
        s.generate(codes),
        Err(ExecutorError::InvalidArgument(_))
    ));
    let tail = pcm(&mut s, pcm_request(None, true), 8000);
    assert_eq!(first.len() + tail.len(), 4);
    s.generate(codes).expect("codes after explicit drain");
    assert_eq!(
        step(&mut s),
        SessionStep::Generated {
            chunk: None,
            done: true
        }
    );
    assert_eq!(s.position(), position);
    assert!(s.generate(pcm_request(None, true)).is_err());

    s.restore(overlap).expect("compare with uninterrupted PCM");
    let eos = GenerateParams {
        output: OutputKind::Pcm,
        ..codes
    };
    assert_eq!(pcm(&mut s, eos, 8000), tail);
    assert_eq!(s.position(), position);
}

#[test]
fn eos_flushes_existing_overlap_without_decoding_or_feeding_a_frame() {
    let model = load(eos_fixture().source()).expect("eos");
    let mut s = open(&model);
    prefill(&mut s, InputChunk::Tokens(vec![2, 3]));
    prefill(&mut s, InputChunk::Codes(vec![vec![0, 2]]));
    pcm(&mut s, pcm_request(None, false), 8000);
    let snapshot = s.snapshot().expect("overlap");
    let tail = pcm(&mut s, pcm_request(None, true), 8000);
    s.restore(snapshot).expect("rollback");
    let position = s.position();
    let logits = peek(&mut s);
    assert_eq!(pcm(&mut s, pcm_request(Some(3), false), 8000), tail);
    assert_eq!(s.position(), position);
    assert_eq!(peek(&mut s), logits);
    assert!(s.state.payload.history.is_empty());
    assert!(s.generate(pcm_request(None, true)).is_err());
}
