//! Compare committed grouped turns to independent B1 sessions on the same resident.

use super::{
    BundleLoadTask, CompletionPoll, EncoderOps, ExecutorError, Fixture, GenerateParams, InputChunk,
    OutputChunk, OutputKind, ResidentModel, Session, SessionLimits, SessionStep, backend, complete,
    load, next, one, open, options, params, pcm_request, peek, prefill, random, step, token,
    until_ready,
};
use crate::{KvOptions, KvPrecision};
use minifield_engine_api::DecodeBatchOps;
use serde_json::json;
use std::{cell::RefCell, rc::Rc};

fn sampled(output: OutputKind) -> GenerateParams {
    GenerateParams {
        sampling: random(),
        ..params(output, Some(1))
    }
}

fn prepare<B: EncoderOps>(session: &mut Session<B>, request: GenerateParams) {
    session.generate(request).expect("admit");
    until_ready(|| {
        if session.ready_for_backbone_batch() {
            return CompletionPoll::Ready(Ok(()));
        }
        assert!(matches!(session.poll(), CompletionPoll::Pending));
        CompletionPoll::Pending
    })
    .expect("private generation phases");
}

// Return on the shared append boundary, not the next publication: a wholly
// trimmed frame can already have left the group without producing a chunk.
fn dispatch<B: EncoderOps + DecodeBatchOps>(
    model: &ResidentModel<B>,
    sessions: &mut [&mut Session<B>],
) -> Vec<CompletionPoll<SessionStep>> {
    let before = model.decode_batches();
    assert!(sessions.iter().all(|s| s.ready_for_backbone_batch()));
    let results = until_ready(|| {
        let results = Session::poll_decode_batch(sessions).expect("compatible rows");
        assert_eq!(results.len(), sessions.len());
        if sessions.iter().any(|s| s.in_backbone_batch()) {
            assert!(sessions.iter().all(|s| s.in_backbone_batch()));
            assert!(results.iter().all(|r| matches!(r, CompletionPoll::Pending)));
            CompletionPoll::Pending
        } else {
            CompletionPoll::Ready(Ok(results))
        }
    })
    .expect("shared append");
    assert_eq!(model.decode_batches(), before + 1);
    results
}

fn published(result: CompletionPoll<SessionStep>) -> OutputChunk {
    let CompletionPoll::Ready(Ok(SessionStep::Generated {
        chunk: Some(chunk),
        done: true,
    })) = result
    else {
        panic!("expected one terminal chunk");
    };
    chunk
}

#[derive(Clone, Copy)]
enum Parity {
    Exact,
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    Native,
}

impl Parity {
    fn scores(self, actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        assert!(!actual.is_empty());
        for (&a, &b) in actual.iter().zip(expected) {
            assert!(a.is_finite() && b.is_finite());
            match self {
                Self::Exact => assert_eq!(a.to_bits(), b.to_bits()),
                #[cfg(any(target_os = "linux", target_os = "macos"))]
                Self::Native => assert!(
                    (a - b).abs() <= 0.000_025 + 0.000_01 * b.abs(),
                    "{a} vs {b}"
                ),
            }
        }
    }

    fn chunk(self, actual: &OutputChunk, expected: &OutputChunk) {
        if let (OutputChunk::Logits(a), OutputChunk::Logits(b)) = (actual, expected) {
            self.scores(a, b);
        } else {
            assert_eq!(actual, expected);
        }
    }

    fn continuation<B: EncoderOps>(self, actual: &mut Session<B>, reference: &mut Session<B>) {
        assert_eq!(actual.position(), reference.position());
        assert_eq!(
            actual.state.payload.history,
            reference.state.payload.history
        );
        assert_eq!(actual.state.rng, reference.state.rng);
        assert_eq!(
            actual
                .state
                .prefix
                .as_ref()
                .expect("actual prefix")
                .token_history(),
            reference
                .state
                .prefix
                .as_ref()
                .expect("B1 prefix")
                .token_history(),
        );
        let expected = peek(reference);
        self.scores(&peek(actual), &expected);
        self.scores(&peek(actual), &expected);
        assert_eq!(token(actual, random()), token(reference, random()));
        assert_eq!(actual.position(), reference.position());
        assert_eq!(actual.state.rng, reference.state.rng);
        self.scores(&peek(actual), &peek(reference));
    }
}

fn prompt<B: EncoderOps>(model: &ResidentModel<B>) -> Session<B> {
    let mut session = open(model);
    prefill(&mut session, InputChunk::Tokens(vec![1, 4, 2]));
    session
}

fn mixed<B: EncoderOps + DecodeBatchOps>(
    model: &ResidentModel<B>,
    parity: Parity,
    width: usize,
    media: OutputKind,
    reverse: bool,
) {
    let parent = prompt(model);
    let text = if media == OutputKind::Pcm {
        OutputKind::Tokens
    } else {
        OutputKind::Logits
    };
    let mut rows = Vec::new();
    let before = model.decode_batches();
    for i in 0..width {
        let mut actual = parent.fork().expect("branch");
        let mut reference = prompt(model);
        let suffix = InputChunk::Tokens(vec![[3, 0, 5, 1][i]; i + 1]);
        prefill(&mut actual, suffix.clone());
        prefill(&mut reference, suffix);
        let request = if i % 2 == 0 {
            params(media, Some(1))
        } else {
            sampled(text)
        };
        prepare(&mut actual, request);
        let expected = one(&mut reference, request);
        rows.push((actual, reference, request, expected));
    }
    if reverse {
        rows.reverse();
    }
    assert_eq!(before, model.decode_batches());
    let mut sessions: Vec<_> = rows.iter_mut().map(|row| &mut row.0).collect();
    let results = dispatch(model, &mut sessions);
    for ((mut actual, mut reference, request, expected), result) in rows.into_iter().zip(results) {
        parity.chunk(&published(result), &expected);
        assert_eq!(actual.position(), reference.position());
        assert_eq!(
            actual.state.payload.history,
            reference.state.payload.history
        );
        if request.output == media {
            assert!(actual.state.payload.scores.is_empty());
            parity.continuation(
                &mut actual.fork().expect("hidden-only continuation"),
                &mut reference.fork().expect("serial continuation"),
            );
        } else {
            parity.scores(&peek(&mut actual), &peek(&mut reference));
        }
        // The next frame depends on this row's hidden, including after a text
        // append. Finish PCM here so the comparison also covers the overlap.
        let follow = if request.output == OutputKind::Pcm {
            pcm_request(Some(1), true)
        } else {
            params(OutputKind::Codes, Some(1))
        };
        let frame = one(&mut actual, follow);
        assert_eq!(frame, one(&mut reference, follow));
        if let OutputChunk::Pcm { pcm, sample_rate } = frame {
            assert_eq!(sample_rate, 8000);
            assert!(pcm.len() > 4 && pcm.iter().any(|&s| s != 0));
        }
        parity.continuation(&mut actual, &mut reference);
    }
    assert_eq!(model.decode_batches(), before + 1);
}

fn cancel_pair<B: EncoderOps + DecodeBatchOps>(
    model: &ResidentModel<B>,
    parity: Parity,
    mut actual: [Session<B>; 2],
    mut reference: [Session<B>; 2],
    requests: [GenerateParams; 2],
    cancel: usize,
) {
    for (row, request) in actual.iter_mut().zip(requests) {
        prepare(row, request);
    }
    let before = model.decode_batches();
    let [a, b] = &mut actual;
    let pending = Session::poll_decode_batch(&mut [a, b]).expect("start group");
    assert!(pending.iter().all(|r| matches!(r, CompletionPoll::Pending)));
    assert!(actual.iter().all(Session::in_backbone_batch));
    actual[cancel].cancel().expect("detach only one");
    assert_eq!(actual[cancel].position(), reference[cancel].position());
    for i in [1 - cancel, cancel] {
        let chunk = if i == cancel {
            one(&mut actual[i], requests[i])
        } else {
            next(&mut actual[i], true)
        };
        parity.chunk(&chunk, &one(&mut reference[i], requests[i]));
        parity.continuation(&mut actual[i], &mut reference[i]);
    }
    assert_eq!(model.decode_batches(), before + 1);
}

fn media_matrix<B: EncoderOps + DecodeBatchOps>(lane: &Rc<RefCell<B>>, parity: Parity) {
    let packed = [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.out_proj.weight",
        "model.layers.0.feed_forward.w1.weight",
        "model.layers.0.feed_forward.w2.weight",
        "model.layers.0.feed_forward.w3.weight",
    ]
    .map(|name| (name, "int8-v1"));
    for schemes in [&[][..], &packed[..]] {
        for precision in [KvPrecision::F32, KvPrecision::Int8G64] {
            let fixture = Fixture::wide(128).codec().predictor_width(128);
            let model = complete(
                BundleLoadTask::new_with_kv_options(
                    Rc::clone(lane),
                    fixture.safe(schemes),
                    options(),
                    KvOptions {
                        precision,
                        ..KvOptions::default()
                    },
                )
                .expect("media model"),
            );
            for width in 2..=4 {
                for media in [OutputKind::Pcm, OutputKind::Codes] {
                    for reverse in [false, true] {
                        mixed(&model, parity, width, media, reverse);
                    }
                }
            }
            let parent = prompt(&model);
            for cancel in 0..2 {
                cancel_pair(
                    &model,
                    parity,
                    [(); 2].map(|()| parent.fork().expect("fork")),
                    [(); 2].map(|()| prompt(&model)),
                    [pcm_request(Some(1), false), sampled(OutputKind::Tokens)],
                    cancel,
                );
            }
        }
    }
}

#[test]
fn mixed_decode_cpu() {
    media_matrix(&backend(), Parity::Exact);
}

fn conditioned<B: EncoderOps + DecodeBatchOps>(lane: Rc<RefCell<B>>, parity: Parity) {
    let model = complete(
        BundleLoadTask::new(lane, Fixture::text().conditioned().source(), options())
            .expect("conditioned"),
    );
    let branch = |i: usize, fork: bool| {
        let mut session = open(&model);
        let mel = if i == 0 {
            vec![0.2, -0.3, 1.0, 0.5, 0.1, -0.8]
        } else {
            vec![1.0, 0.5, 0.1, -0.8, 0.2, -0.3]
        };
        prefill(&mut session, InputChunk::Mel(vec![mel; i + 1]));
        prefill(&mut session, InputChunk::Tokens(vec![1; i + 2]));
        if fork {
            session = session.fork().expect("projected source branch");
        }
        prefill(&mut session, InputChunk::Tokens(vec![[4, 3][i]; i + 1]));
        session
    };
    let requests = [sampled(OutputKind::Logits), sampled(OutputKind::Tokens)];
    let mut rows = [0, 1].map(|i| branch(i, true));
    let mut reference = [0, 1].map(|i| branch(i, false));
    assert_ne!(peek(&mut reference[0]), peek(&mut reference[1]));
    for (row, request) in rows.iter_mut().zip(requests) {
        prepare(row, request);
    }
    let [a, b] = &mut rows;
    let results = dispatch(&model, &mut [a, b]);
    for (i, result) in results.into_iter().enumerate() {
        parity.chunk(&published(result), &one(&mut reference[i], requests[i]));
        parity.continuation(&mut rows[i], &mut reference[i]);
    }
    cancel_pair(&model, parity, rows, reference, requests, 0);
}

#[test]
fn mixed_decode_cpu_conditioned() {
    conditioned(backend(), Parity::Exact);
}

#[test]
fn restricted_opens_and_distinct_loads_are_not_interchangeable() {
    let lane = backend();
    let load_text = || {
        complete(
            BundleLoadTask::new(Rc::clone(&lane), Fixture::text().source(), options())
                .expect("reader"),
        )
    };
    let model = load_text();
    let other = load_text();
    let request = sampled(OutputKind::Tokens);
    let mut foreign = prompt(&other);
    prepare(&mut foreign, request);
    let mut rows = [5, 6, 7, 8].map(|max_tokens| {
        let mut row = model
            .open(SessionLimits { max_tokens })
            .expect("restricted");
        let mut reference = open(&model);
        let input = InputChunk::Tokens(vec![3; usize::try_from(max_tokens - 2).expect("short")]);
        prefill(&mut row, input.clone());
        prefill(&mut reference, input);
        let request = sampled(if max_tokens % 2 == 0 {
            OutputKind::Tokens
        } else {
            OutputKind::Logits
        });
        prepare(&mut row, request);
        (row, reference, request)
    });
    let mut prefilling = open(&model);
    prefilling
        .prefill(InputChunk::Tokens(vec![4]))
        .expect("prefill");
    assert!(matches!(
        Session::poll_decode_batch(&mut [&mut rows[0].0]),
        Err(ExecutorError::InvalidArgument(_))
    ));
    assert!(matches!(
        Session::poll_decode_batch(&mut [&mut rows[0].0, &mut prefilling]),
        Err(ExecutorError::InvalidArgument(_))
    ));
    assert_eq!(step(&mut prefilling), SessionStep::Prefilled);
    assert!(matches!(
        Session::poll_decode_batch(&mut [&mut rows[0].0, &mut foreign]),
        Err(ExecutorError::InvalidArgument(_))
    ));
    assert!(foreign.ready_for_backbone_batch());
    assert_eq!(next(&mut foreign, true), one(&mut prompt(&other), request));
    assert_eq!(other.decode_batches(), 0);
    assert_eq!(model.decode_batches(), 0);
    let mut sessions: Vec<_> = rows.iter_mut().map(|row| &mut row.0).collect();
    let results = dispatch(&model, &mut sessions);
    for ((mut actual, mut reference, request), result) in rows.into_iter().zip(results) {
        assert_eq!(published(result), one(&mut reference, request));
        Parity::Exact.continuation(&mut actual, &mut reference);
        assert!(actual.generate(request).is_err());
    }
}

#[test]
fn classifier_feedback_publishes_current_classes_and_hidden() {
    let model = load(Fixture::text().classifier().predictor().source()).expect("dual classifier");
    let parent = prompt(&model);
    let mut rows = [(); 2].map(|()| parent.fork().expect("fork"));
    let mut controls = [(); 2].map(|()| prompt(&model));
    let suffix = InputChunk::Tokens(vec![3, 0]);
    prefill(&mut rows[1], suffix.clone());
    prefill(&mut controls[1], suffix);
    let classes = params(OutputKind::Classes, None);
    let codes = params(OutputKind::Codes, Some(1));
    let previous = rows.each_mut().map(|s| one(s, classes));
    for i in 0..2 {
        assert_eq!(previous[i], one(&mut controls[i], classes));
        prepare(&mut rows[i], codes);
    }
    let [a, b] = &mut rows;
    for (i, result) in dispatch(&model, &mut [a, b]).into_iter().enumerate() {
        assert_eq!(published(result), one(&mut controls[i], codes));
        let current = one(&mut rows[i], classes);
        assert_ne!(current, previous[i]);
        let (OutputChunk::Classes(actual), OutputChunk::Classes(expected)) =
            (current, one(&mut controls[i], classes))
        else {
            panic!("classes");
        };
        Parity::Exact.scores(&actual, &expected);
        assert!(rows[i].generate(sampled(OutputKind::Tokens)).is_err());
        assert_eq!(one(&mut rows[i], codes), one(&mut controls[i], codes));
        assert_eq!(one(&mut rows[i], classes), one(&mut controls[i], classes));
    }
}

#[test]
fn lazy_projection_is_transactional_across_cancel_fork_and_restore() {
    let model = load(Fixture::text().predictor().source()).expect("dual model");
    let mut media = prompt(&model);
    let mut control = prompt(&model);
    let mut text = media.fork().expect("fork");
    let mut text_control = prompt(&model);
    let codes = params(OutputKind::Codes, Some(1));
    let logits = sampled(OutputKind::Logits);
    let before = peek(&mut media);
    prepare(&mut media, codes);
    prepare(&mut text, logits);
    let mut results = dispatch(&model, &mut [&mut media, &mut text]).into_iter();
    assert_eq!(
        published(results.next().expect("media")),
        one(&mut control, codes)
    );
    assert_eq!(
        published(results.next().expect("logits")),
        one(&mut text_control, logits)
    );
    assert!(media.state.payload.scores.is_empty());
    let saved = media.snapshot().expect("hidden checkpoint");
    let mut fork = media.fork().expect("hidden fork");
    let mut invalid = logits;
    invalid.sampling.top_k = 7;
    assert!(media.generate(invalid).is_err());
    media.generate(logits).expect("deferred logits");
    assert!(!media.ready_for_backbone_batch());
    assert!(matches!(media.poll(), CompletionPoll::Pending));
    media.cancel().expect("cancel projection");
    assert_ne!(before, peek(&mut media));
    assert_eq!(media.position(), 4);
    assert!(media.state.payload.scores.is_empty());
    let mut independent = control.fork().expect("reference");
    Parity::Exact.continuation(&mut fork, &mut independent);
    for _ in 0..2 {
        media.restore(saved).expect("restore hidden");
        let mut reference = control.fork().expect("serial branch");
        prepare(&mut media, logits);
        prepare(&mut text, codes);
        let mut results = dispatch(&model, &mut [&mut text, &mut media]).into_iter();
        assert_eq!(
            published(results.next().expect("codes")),
            one(&mut text_control, codes)
        );
        assert_eq!(
            published(results.next().expect("logits")),
            one(&mut reference, logits)
        );
        Parity::Exact.continuation(&mut media, &mut reference);
        Parity::Exact.continuation(&mut text, &mut text_control);
    }
}

#[test]
fn trim_keeps_media_private_while_text_publishes_and_runs_alone() {
    let mut fixture = Fixture::text().codec().predictor();
    fixture.config["codec"]["frame_stack"] = json!(1);
    let model = load(fixture.source()).expect("trim model");
    let mut pcm = prompt(&model);
    let mut text = pcm.fork().expect("text");
    let mut control = prompt(&model);
    let mut text_control = prompt(&model);
    let mut request = pcm_request(Some(2), true);
    request.sampling = random();
    request.sampling.top_k = 2;
    let tokens = sampled(OutputKind::Tokens);
    for cancel in [true, false] {
        prepare(&mut pcm, request);
        prepare(&mut text, tokens);
        let mut results = dispatch(&model, &mut [&mut pcm, &mut text]).into_iter();
        assert!(matches!(results.next(), Some(CompletionPoll::Pending)));
        assert_eq!(
            published(results.next().expect("text")),
            one(&mut text_control, tokens)
        );
        assert_eq!(pcm.position(), 3);
        assert!(pcm.state.payload.history.is_empty());
        assert!(!pcm.ready_for_backbone_batch());
        assert!(matches!(pcm.poll(), CompletionPoll::Pending));
        assert_eq!(one(&mut text, tokens), one(&mut text_control, tokens));
        if cancel {
            pcm.cancel().expect("discard invisible frame");
            assert_eq!(peek(&mut pcm), peek(&mut control));
            assert_eq!(pcm.state.rng, control.state.rng);
        }
    }
    assert_eq!(next(&mut pcm, true), one(&mut control, request));
    assert_eq!(pcm.position(), 5);
    Parity::Exact.continuation(&mut pcm, &mut control);
    Parity::Exact.continuation(&mut text, &mut text_control);
}

#[test]
fn abandoned_group_and_buffered_rows_allow_survivors_and_smaller_reads() {
    let model = load(Fixture::text().predictor().source()).expect("dual model");
    let parent = prompt(&model);
    let request = sampled(OutputKind::Tokens);
    for abandon_all in [true, false] {
        let mut rows = [0, 1, 2, 3].map(|id| {
            let mut row = parent.fork().expect("fork");
            prefill(&mut row, InputChunk::Tokens(vec![id]));
            prepare(&mut row, request);
            row
        });
        // The synchronous CPU can complete every read on the fence poll.
        // Abandon before that poll, or let one ticket consume the shared
        // readback and discard another ticket's still-unpublished result.
        let before = model.decode_batches();
        let pending = Session::poll_decode_batch(&mut rows.each_mut()).expect("joined");
        assert!(pending.iter().all(|r| matches!(r, CompletionPoll::Pending)));
        assert!(rows.iter().all(Session::in_backbone_batch));
        assert_eq!(model.decode_batches(), before + 1);
        if abandon_all {
            drop(rows);
        } else {
            let [first, mut a, mut b, mut last] = rows;
            drop(first);
            for (id, row) in [(1, &mut a), (2, &mut b), (3, &mut last)] {
                let mut reference = prompt(&model);
                prefill(&mut reference, InputChunk::Tokens(vec![id]));
                let actual = if id == 3 {
                    row.cancel().expect("discard buffered result");
                    one(row, request)
                } else {
                    next(row, true)
                };
                assert_eq!(actual, one(&mut reference, request));
                Parity::Exact.continuation(row, &mut reference);
            }
        }
        let mut smaller = [5, 4].map(|id| {
            let mut row = parent.fork().expect("fresh branch");
            prefill(&mut row, InputChunk::Tokens(vec![id]));
            prepare(&mut row, request);
            row
        });
        let results = dispatch(&model, &mut smaller.each_mut());
        for ((mut row, id), result) in smaller.into_iter().zip([5, 4]).zip(results) {
            let mut reference = prompt(&model);
            prefill(&mut reference, InputChunk::Tokens(vec![id]));
            assert_eq!(published(result), one(&mut reference, request));
            Parity::Exact.continuation(&mut row, &mut reference);
        }
    }
}

#[test]
fn deferred_head_overflow_is_local_and_preserves_the_commit() {
    let mut fixture = Fixture::text().predictor();
    fixture.config["tie_word_embeddings"] = json!(false);
    // Prompt and normal token continuations occupy axis 1. Only predictor
    // feedback occupies axis 0, which RMS normalization amplifies above one.
    for (name, (_, data)) in &mut fixture.tensors {
        if name == "model.embed_tokens.weight" || name.starts_with("predictor.out_embds.") {
            for row in data.chunks_exact_mut(4) {
                row.fill(0.0);
                row[usize::from(name == "model.embed_tokens.weight")] = 1.0;
            }
        } else if name.starts_with("model.layers.") && !name.contains("norm") {
            data.fill(0.0);
        }
    }
    let mut head = vec![0.0; 24];
    head[0] = f32::MAX;
    fixture
        .tensors
        .insert("lm_head.weight".to_owned(), (vec![6, 4], head));
    let model = load(fixture.source()).expect("finite head");
    let mut media = prompt(&model);
    let mut sibling = media.fork().expect("sibling");
    let codes = params(OutputKind::Codes, Some(1));
    let tokens = sampled(OutputKind::Tokens);
    prepare(&mut media, codes);
    prepare(&mut sibling, tokens);
    let mut results = dispatch(&model, &mut [&mut media, &mut sibling]).into_iter();
    assert!(matches!(
        published(results.next().expect("feedback")),
        OutputChunk::Codes(_)
    ));
    let mut control = prompt(&model);
    assert_eq!(
        published(results.next().expect("token")),
        one(&mut control, tokens)
    );
    let committed = media.state.payload.history.clone();
    let rng = media.state.rng;
    for advance in [false, true] {
        media
            .generate(GenerateParams {
                advance,
                ..sampled(OutputKind::Logits)
            })
            .expect("lazy");
        sibling.generate(tokens).expect("sibling");
        assert!(matches!(
            until_ready(|| media.poll()),
            Err(ExecutorError::BackendFailure(_))
        ));
        assert_eq!(media.position(), 4);
        assert_eq!(media.state.payload.history, committed);
        assert_eq!(media.state.rng, rng);
        assert_eq!(next(&mut sibling, true), one(&mut control, tokens));
    }
    Parity::Exact.continuation(&mut sibling, &mut control);
}

#[test]
fn overflowing_append_does_not_abort_healthy_siblings() {
    let mut fixture = Fixture::text();
    fixture.config["tie_word_embeddings"] = json!(false);
    for (name, (_, data)) in &mut fixture.tensors {
        if name == "model.embed_tokens.weight" {
            // ID 1 selects token 5, whose embedding overflows only the new
            // head. Other prompts select a harmless token 0 instead.
            data.fill(0.0);
            data[2] = 1.0;
            data[5] = 1.0;
            data[10] = 1.0;
            data[20] = 1.0;
        } else if name.starts_with("model.layers.") && !name.contains("norm") {
            data.fill(0.0);
        }
    }
    let mut head = vec![0.0; 24];
    head[0] = f32::MAX;
    head[21] = 1.0;
    fixture
        .tensors
        .insert("lm_head.weight".to_owned(), (vec![6, 4], head));
    let model = load(fixture.source()).expect("finite head");
    let tokens = params(OutputKind::Tokens, Some(1));
    let mut rows = [0, 1, 2].map(|id| {
        let mut row = open(&model);
        prefill(&mut row, InputChunk::Tokens(vec![id]));
        prepare(&mut row, tokens);
        row
    });
    let results = dispatch(&model, &mut rows.each_mut());
    for ((mut row, id), result) in rows.into_iter().zip([0, 1, 2]).zip(results) {
        let mut reference = open(&model);
        prefill(&mut reference, InputChunk::Tokens(vec![id]));
        if id == 1 {
            assert!(matches!(
                result,
                CompletionPoll::Ready(Err(ExecutorError::BackendFailure(_)))
            ));
            assert_eq!(row.position(), 1);
            assert_eq!(peek(&mut row), peek(&mut reference));
        } else {
            assert_eq!(published(result), one(&mut reference, tokens));
            assert_eq!(row.position(), 2);
            assert_eq!(peek(&mut row), peek(&mut reference));
        }
    }
}

#[test]
fn token_eos_finishes_only_the_winning_row() {
    let mut fixture = Fixture::text();
    fixture.config["eos_token_id"] = json!(1);
    for (name, (_, data)) in &mut fixture.tensors {
        if name == "model.embed_tokens.weight" {
            data.fill(0.0);
            data[4] = 1.0;
            data[9] = 1.0;
        } else if name.starts_with("model.layers.") && !name.contains("norm") {
            data.fill(0.0);
        }
    }
    let model = load(fixture.source()).expect("eos");
    let [mut eos, mut survivor] = [1, 2].map(|id| {
        let mut row = open(&model);
        prefill(&mut row, InputChunk::Tokens(vec![id]));
        prepare(&mut row, params(OutputKind::Tokens, Some(2)));
        row
    });
    let mut results = dispatch(&model, &mut [&mut eos, &mut survivor]).into_iter();
    assert_eq!(
        published(results.next().expect("eos")),
        OutputChunk::Token(1)
    );
    assert!(matches!(
        results.next(),
        Some(CompletionPoll::Ready(Ok(SessionStep::Generated {
            chunk: Some(OutputChunk::Token(2)),
            done: false,
        })))
    ));
    assert_eq!(next(&mut survivor, true), OutputChunk::Token(2));
    eos.generate(params(OutputKind::Tokens, Some(1)))
        .expect("terminal");
    assert!(!eos.ready_for_backbone_batch());
    assert_eq!(
        step(&mut eos),
        SessionStep::Generated {
            chunk: None,
            done: true
        }
    );
    assert_eq!((eos.position(), survivor.position()), (2, 3));
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
mod native {
    use super::{
        Fixture, OutputKind, Parity, Rc, RefCell, complete, media_matrix, mixed, open, options,
    };
    use crate::{BitplaneHeadPolicy, session::BundleLoadTask};
    #[cfg(target_os = "linux")]
    use minifield_backend_cuda::CudaBackend as Device;
    #[cfg(target_os = "macos")]
    use minifield_backend_metal::MetalBackend as Device;
    use minifield_engine_api::ResourceLimits;
    use serde_json::json;

    fn device() -> Rc<RefCell<Device>> {
        let limits = ResourceLimits {
            max_allocation_bytes: 512 << 20,
            max_total_bytes: 2 << 30,
            max_pending_operations: 4096,
        };
        #[cfg(target_os = "macos")]
        let backend = Device::new(81, limits);
        #[cfg(target_os = "linux")]
        let backend = Device::new_on_device(81, 0, limits);
        let backend = backend.expect("native device and shader compilation required");
        eprintln!("{:?}", backend.device_info());
        Rc::new(RefCell::new(backend))
    }

    #[test]
    #[ignore = "requires native Metal 3 or CUDA sm_80+"]
    fn mixed_decode_native() {
        media_matrix(&device(), Parity::Native);
    }

    #[test]
    #[ignore = "requires native split vocabulary head"]
    fn mixed_decode_native_split_head() {
        let mut fixture = Fixture::wide(256).predictor_width(128);
        fixture.config["vocab_size"] = json!(16_384);
        let (shape, weights) = fixture
            .tensors
            .get_mut("model.embed_tokens.weight")
            .expect("table");
        shape[0] = 16_384;
        weights.resize(16_384 * 256, 0.0);
        let source = fixture.safe(&[("model.embed_tokens.weight", "int8-v1")]);
        let model = complete(
            BundleLoadTask::new_with_bitplane_head(
                device(),
                source,
                options(),
                BitplaneHeadPolicy::Auto { expected_rows: 8 },
            )
            .expect("split model"),
        );
        assert!(
            open(&model)
                .executor_mut()
                .expect("executor")
                .prepared_head()
                .expect("inspect prepared vocabulary head")
                .is_some()
        );
        mixed(&model, Parity::Native, 2, OutputKind::Codes, true);
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires native CUDA conditioned decoder"]
    fn mixed_decode_native_conditioned() {
        super::conditioned(device(), Parity::Native);
    }
}
