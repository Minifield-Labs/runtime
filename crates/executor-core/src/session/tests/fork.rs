//! Branching must resume the committed cursor without replay or shared mutations.
use super::{
    BundleLoadTask, EncoderInput, EncoderSegments, ExecutorError, Fixture, InputChunk, OutputKind,
    PointerQuestion, PointerQuestionKind, Sampling, SessionLimits, Stream, backend, complete, json,
    load, mel, one, open, options, params, pcm, pcm_request, peek, pending_until_pass, prefill,
    random, token,
};
use crate::{KvOptions, KvPrecision, sequence::executor::page_counts, session::PrefixSharing};
use std::rc::Rc;

fn bits(s: &mut Stream) -> Vec<u32> {
    peek(s).into_iter().map(f32::to_bits).collect()
}

fn compare(s: &mut Stream, control: &mut Stream) {
    assert_eq!(s.position(), control.position());
    assert_eq!(bits(s), bits(control));
    assert_eq!(
        token(s, Sampling::default()),
        token(control, Sampling::default())
    );
    assert_eq!(bits(s), bits(control));
    assert_eq!(s.position(), control.position());
}

#[test]
fn live_saved_and_nested_branches_outlive_their_sources_without_replay() {
    for precision in [KvPrecision::F32, KvPrecision::Int8G64] {
        let mut fixture = Fixture::wide(64);
        fixture.config["audio"] = json!({"mel_bins":64});
        let kv = KvOptions {
            precision,
            ..KvOptions::default()
        };
        let model = complete(
            BundleLoadTask::new_with_kv_options(backend(), fixture.source(), options(), kv)
                .expect("load"),
        );
        for prompt in [
            InputChunk::Tokens(vec![1; 35]),
            InputChunk::Mel(vec![vec![0.25; 64]; 3]),
        ] {
            let mut parent = open(&model);
            prefill(&mut parent, prompt.clone());
            let id = parent.snapshot().expect("base");
            let advance = InputChunk::Tokens(vec![2, 3]);
            prefill(&mut parent, advance.clone());
            let work = parent.inference_work();
            let copies = page_counts().1;
            let mut live = parent.fork().expect("live");
            let mut saved = parent.fork_from_snapshot(id).expect("saved");
            let again = parent.fork_from_snapshot(id).expect("reuse");
            let mut nested = again.fork().expect("nested");
            drop(again);
            assert_eq!(parent.inference_work(), work);
            assert_eq!(nested.inference_work(), work);
            if precision == KvPrecision::F32 {
                assert_eq!(page_counts().1, copies);
            }
            prefill(&mut parent, InputChunk::Tokens(vec![4]));
            prefill(&mut live, InputChunk::Tokens(vec![5]));
            prefill(&mut saved, InputChunk::Tokens(vec![0]));
            prefill(&mut nested, InputChunk::Tokens(vec![1]));
            for (mut branch, advanced, suffix) in [
                (parent, true, 4),
                (live, true, 5),
                (saved, false, 0),
                (nested, false, 1),
            ] {
                let mut control = open(&model);
                prefill(&mut control, prompt.clone());
                if advanced {
                    prefill(&mut control, advance.clone());
                }
                prefill(&mut control, InputChunk::Tokens(vec![suffix]));
                compare(&mut branch, &mut control);
                branch.close().expect("close");
            }
        }
    }
}

#[test]
fn empty_forks_never_acquire_explicit_executor_or_classifier_views() {
    for fixture in [Fixture::text(), Fixture::text().classifier()] {
        let model = load(fixture.source()).expect("load");
        let mut parent = open(&model);
        let id = parent.snapshot().expect("empty");
        let root = parent.graph.root().expect("sequence");
        let owners = root.context_owners();
        for mut child in [
            parent.fork().expect("live"),
            parent.fork_from_snapshot(id).expect("saved"),
        ] {
            assert_eq!(root.context_owners(), owners);
            let saved = child.snapshot().expect("child");
            prefill(&mut child, InputChunk::Tokens(vec![1]));
            child.restore(saved).expect("restore empty");
            assert!(child.executor_mut().is_err());
            assert!(child.classifier().is_err());
            assert!(child.classifier_mut().is_err());
            assert_eq!(root.context_owners(), owners);
        }
    }
}

#[test]
fn ownership_limits_and_idle_checks_are_local_to_each_cursor() {
    let lane = backend();
    let model = complete(
        BundleLoadTask::new(Rc::clone(&lane), Fixture::text().source(), options()).expect("load"),
    );
    let mut explicit = open(&model);
    let mut empty = explicit.fork().expect("empty");
    assert!(empty.executor_mut().is_err());
    explicit.executor_mut().expect("parent remains unstepped");
    assert!(explicit.fork().is_err());
    let prompt = InputChunk::Tokens(vec![1, 2]);
    prefill(&mut empty, prompt.clone());
    let mut parent = model
        .open(SessionLimits { max_tokens: 3 })
        .expect("limited");
    prefill(&mut parent, prompt);
    let id = parent.snapshot().expect("parent id");
    let mut child = parent.fork_from_snapshot(id).expect("child");
    let other = child.snapshot().expect("child id");
    for (s, foreign) in [(&mut parent, other), (&mut child, id)] {
        assert!(s.restore(foreign).is_err());
        for bad in [0, foreign] {
            assert!(matches!(
                s.fork_from_snapshot(bad),
                Err(ExecutorError::InvalidArgument(_))
            ));
        }
        assert_eq!(bits(s), bits(&mut empty));
    }
    assert!(matches!(
        child.prefill(InputChunk::Tokens(vec![3, 4])),
        Err(ExecutorError::ResourceLimit(_))
    ));
    parent.prefill(InputChunk::Tokens(vec![5])).expect("append");
    child
        .generate(params(OutputKind::Tokens, Some(1)))
        .expect("generate");
    for (s, own) in [(&mut parent, id), (&mut child, other)] {
        let pass = s.inference_work().forward_passes + 1;
        pending_until_pass(s, pass);
        assert!(s.fork().is_err());
        assert!(s.fork_from_snapshot(own).is_err());
        s.cancel().expect("cancel");
        assert_eq!(s.position(), 2);
    }
    prefill(&mut child, InputChunk::Tokens(vec![4]));
    prefill(&mut parent, InputChunk::Tokens(vec![3]));
    parent.restore(id).expect("rewind parent");
    prefill(&mut empty, InputChunk::Tokens(vec![4]));
    assert_eq!(bits(&mut child), bits(&mut empty));
    child.restore(other).expect("rewind child");
    compare(&mut parent, &mut child);
    lane.borrow_mut().advance_generation().expect("invalidate");
    assert!(matches!(parent.fork(), Err(ExecutorError::StaleBuffer)));
    assert!(matches!(
        parent.fork_from_snapshot(id),
        Err(ExecutorError::StaleBuffer)
    ));
    assert_eq!(parent.position(), 3);
}

#[test]
fn only_resident_forks_reuse_matching_published_suffixes() {
    let model = load(Fixture::text().source()).expect("text");
    for policy in [PrefixSharing::Resident, PrefixSharing::Isolated] {
        let mut parent = model
            .open_with_prefix_sharing(SessionLimits { max_tokens: 48 }, policy)
            .expect("open");
        prefill(&mut parent, InputChunk::Tokens(vec![1, 2]));
        let mut child = parent.fork().expect("branch");
        let suffix = InputChunk::Tokens(vec![3, 4]);
        prefill(&mut parent, suffix.clone());
        let before = child.inference_work();
        prefill(&mut child, suffix);
        assert_eq!(
            child.inference_work() == before,
            policy == PrefixSharing::Resident
        );
        compare(&mut child, &mut parent);
    }
}

#[test]
fn conditioned_forks_keep_both_unprojected_and_projected_sources_private() {
    let model = load(Fixture::text().conditioned().source()).expect("conditioned");
    let a = vec![0.2, -0.3, 1.0, 0.5, 0.1, -0.8];
    let b = vec![1.0, 0.5, 0.1, -0.8, 0.2, -0.3];
    let prompt = InputChunk::Tokens(vec![1, 2]);
    let source = InputChunk::Mel(vec![a, b.clone()]);
    let resident = || {
        model
            .open_with_prefix_sharing(SessionLimits { max_tokens: 32 }, PrefixSharing::Resident)
            .expect("open")
    };
    let mut other = resident();
    prefill(&mut other, InputChunk::Mel(vec![b.clone(), b]));
    prefill(&mut other, prompt.clone());
    let mut parent = resident();
    prefill(&mut parent, source.clone());
    let id = parent.snapshot().expect("source");
    prefill(&mut parent, prompt.clone());
    let projected = parent.fork().expect("memory");
    let mut raw = parent.fork_from_snapshot(id).expect("source");
    parent.close().expect("close");
    prefill(&mut raw, prompt.clone());
    assert_ne!(bits(&mut raw), bits(&mut other));
    for (mut branch, suffix) in [(raw, 3), (projected, 4)] {
        let mut control = open(&model);
        prefill(&mut control, source.clone());
        prefill(&mut control, prompt.clone());
        for s in [&mut branch, &mut control] {
            prefill(s, InputChunk::Tokens(vec![suffix]));
        }
        compare(&mut branch, &mut control);
    }
}

#[test]
fn learned_boundary_and_mixed_embeddings_resume_with_sampling_history() {
    let model = load(Fixture::text().audio().source()).expect("audio");
    let mut parent = open(&model);
    let mut control = open(&model);
    for s in [&mut parent, &mut control] {
        prefill(s, mel(0, 9));
    }
    let mut child = parent.fork().expect("partial mel");
    prefill(&mut parent, mel(-5, 4));
    for s in [&mut child, &mut control] {
        prefill(s, mel(9, 17));
        prefill(s, InputChunk::Embeddings(vec![vec![0.1, -0.2, 0.3, 0.4]]));
        prefill(s, InputChunk::Tokens(vec![2, 4]));
        token(
            s,
            Sampling {
                seed: Some(817),
                ..random()
            },
        );
    }
    let mut sampled = child.fork().expect("seeded");
    drop(child);
    for _ in 0..4 {
        assert_eq!(bits(&mut sampled), bits(&mut control));
        assert_eq!(token(&mut sampled, random()), token(&mut control, random()));
    }
}

#[test]
fn code_prediction_keeps_feedback_and_history_after_parent_advances() {
    let model = load(Fixture::text().predictor().source()).expect("predictor");
    let mut parent = open(&model);
    let mut control = open(&model);
    let request = params(OutputKind::Codes, Some(1));
    for s in [&mut parent, &mut control] {
        prefill(s, InputChunk::Tokens(vec![1, 4, 3]));
        one(s, request);
    }
    let mut child = parent.fork().expect("feedback");
    prefill(&mut parent, InputChunk::Tokens(vec![5]));
    assert_eq!(one(&mut child, request), one(&mut control, request));
    compare(&mut child, &mut control);
}

#[test]
fn queued_codes_overlap_and_finish_are_independent() {
    let mut fixture = Fixture::text().codec();
    fixture.config["codec"]["frame_stack"] = json!(1);
    let model = load(fixture.source()).expect("codec");
    let mut parent = open(&model);
    prefill(&mut parent, InputChunk::Codes(vec![vec![1, 3]]));
    let mut queued = parent.fork().expect("queued");
    assert!(pcm(&mut parent, pcm_request(None, false), 8000).is_empty());
    let mut overlap = parent.fork().expect("overlap");
    let finish = pcm_request(None, true);
    assert_eq!(pcm(&mut parent, finish, 8000).len(), 2);
    assert!(parent.fork().expect("finished").generate(finish).is_err());
    let suffix = InputChunk::Codes(vec![vec![2, 1], vec![3, 3]]);
    prefill(&mut queued, suffix.clone());
    prefill(&mut overlap, suffix);
    let mut control = open(&model);
    prefill(
        &mut control,
        InputChunk::Codes(vec![vec![1, 3], vec![2, 1], vec![3, 3]]),
    );
    let expected = pcm(&mut control, finish, 8000);
    assert_eq!(pcm(&mut queued, finish, 8000), expected);
    assert_eq!(pcm(&mut overlap, finish, 8000), expected);
}

#[test]
fn nonadvancing_results_survive_parent_close() {
    let ids = vec![3, 2, 1];
    let pointer = EncoderInput {
        token_ids: ids.clone(),
        segments: EncoderSegments::new(vec![1; 3]).expect("segment"),
        questions: vec![PointerQuestion {
            query_index: 0,
            option_indices: vec![1, 2],
            kind: PointerQuestionKind::Choice,
        }],
    };
    for (fixture, input, output) in [
        (
            Fixture::text().classifier(),
            InputChunk::Tokens(ids),
            OutputKind::Classes,
        ),
        (
            Fixture::text().pointer(),
            InputChunk::Pointer(pointer),
            OutputKind::Pointers,
        ),
    ] {
        let model = load(fixture.source()).expect("head");
        let mut parent = open(&model);
        prefill(&mut parent, input);
        let request = params(output, None);
        let expected = one(&mut parent, request);
        let mut child = parent.fork().expect("result");
        parent.close().expect("close");
        assert_eq!(one(&mut child, request), expected);
        assert_eq!(child.position(), 3);
    }
}
