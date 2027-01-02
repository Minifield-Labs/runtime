//! Ordinary numeric endpoints on a tied causal pair, compared with a separate serial load.

use super::super::{
    EncoderOps, Session, eos_fixture, mel, next, pcm, pcm_request, pending_until_pass,
};
use super::{
    CompletionPoll, Delivery, ExecutorError, Fixture, InferenceCompletion, InferenceOps,
    InputChunk, LIMITS, OutputChunk, OutputKind, PlacedLoadTask, PlacementPolicy, Rc, RefCell,
    ResidentModel, Sampling, json, lanes, load, one, open, options, params, peek, policy, prefill,
    reports, retire, source, token, until_ready,
};
use minifield_engine_api::RangedWeightOps;

fn two_layers(mut f: Fixture) -> Fixture {
    f.config["num_hidden_layers"] = json!(2);
    f.config["layer_types"] = json!(["full_attention", "full_attention"]);
    let second: Vec<_> = f
        .tensors
        .iter()
        .filter_map(|(name, tensor)| {
            let role = name.strip_prefix("model.layers.0.")?;
            Some((format!("model.layers.1.{role}"), tensor.clone()))
        })
        .collect();
    f.tensors.extend(second);
    f
}

fn full(causal: bool) -> Fixture {
    let mut f = two_layers(Fixture::text())
        .audio()
        .predictor_width(8)
        .codec()
        .separate_decoder();
    f.config["audio"]["sequence"]["use_cache"] = json!(causal);
    // The first generated frame is wholly inside the waveform trim.
    f.config["codec"]["frame_stack"] = json!(1);
    f
}

fn placement() -> PlacementPolicy {
    PlacementPolicy {
        max_step_rows: 2,
        ..policy(1)
    }
}

fn paired<B: EncoderOps + RangedWeightOps>(
    devices: &[Rc<RefCell<B>>; 2],
    f: Fixture,
    policy: PlacementPolicy,
) -> minifield_engine_api::Result<ResidentModel<B>> {
    let mut task = PlacedLoadTask::new(
        devices.clone(),
        source(f.source(), Delivery::Exact),
        options(),
        policy,
    )?;
    until_ready(|| task.poll_step())
}

#[test]
fn paired_media_admits_both_exact_budgets_and_charges_only_exit_for_unit_gain() {
    let f = full(true);
    let mut weights = [0, 8 * 4];
    let mut parameters = 0;
    for (name, (_, data)) in &f.tensors {
        let elements = data.len() as u64;
        parameters += elements;
        if name == "model.embed_tokens.weight" {
            weights[0] += elements * 4;
            weights[1] += elements * 4;
        } else {
            let entry = name.starts_with("audio.") || name.starts_with("model.layers.0.");
            weights[usize::from(!entry)] += elements * 4;
        }
    }
    let mut exact = placement();
    let plan = paired(&lanes(LIMITS), f.clone(), exact).expect("plan");
    let stages = plan.placement().expect("pair").stages;
    assert_eq!(stages.map(|s| s.weight_bytes), weights);
    assert_eq!(
        plan.inventory().expect("inventory").parameter_count,
        parameters
    );
    assert_eq!(plan.resident_bytes(), weights.iter().sum::<u64>());
    for (budget, stage) in exact.budgets.iter_mut().zip(stages) {
        budget.limits.max_total_bytes = stage.accounted_peak_bytes;
    }
    let devices = lanes(LIMITS);
    for lane in 0..2 {
        let mut short = exact;
        short.budgets[lane].limits.max_total_bytes -= 1;
        assert!(matches!(
            paired(&devices, f.clone(), short),
            Err(ExecutorError::ResourceLimit(_))
        ));
        assert_eq!(
            devices
                .each_ref()
                .map(|d| d.borrow().peak_accounted_bytes()),
            [0; 2]
        );
    }
    let shared = two_layers(Fixture::text()).codec();
    assert!(matches!(
        paired(&devices, shared.clone(), placement()),
        Err(ExecutorError::Unsupported(_))
    ));
    let mut serial = open(&load(shared.source()).expect("shared root on one device"));
    prefill(&mut serial, InputChunk::Codes(vec![vec![1, 3]]));
    assert_eq!(pcm(&mut serial, pcm_request(None, true), 8000).len(), 4);
    let model = paired(&devices, f, exact).expect("exact fit");
    assert_eq!(reports(&devices).map(|r| r.resident_weight_bytes), weights);
    drop(model);
    for lane in devices {
        lane.borrow().poll_retired_fences().expect("retire");
        assert_eq!(lane.borrow().resource_report().resident_weight_bytes, 0);
    }
}

fn codes<B: EncoderOps>(s: &mut Session<B>) -> Vec<u32> {
    let OutputChunk::Codes(ids) = one(s, params(OutputKind::Codes, Some(1))) else {
        panic!("expected a predicted frame")
    };
    assert_eq!(ids.len(), 2);
    assert!(ids.iter().all(|&id| id < 4));
    ids
}

#[derive(Debug, PartialEq)]
struct Trace {
    scores: Vec<Vec<f32>>,
    codes: Vec<u32>,
    pcm: Vec<i16>,
    token: u32,
}

fn exercise<B: EncoderOps>(model: &ResidentModel<B>) -> Trace {
    let mut s = open(model);
    prefill(&mut s, InputChunk::Tokens(vec![2]));
    if model.placement().is_some() {
        // The stable edge after three rows falls inside a two-row quantum.
        prefill(&mut s, mel(0, 25));
        assert_eq!(s.position(), 5);
        let saved = s.snapshot().expect("provisional edge");
        prefill(&mut s, mel(25, 32));
        s.restore(saved).expect("restore provisional edge");
        prefill(&mut s, mel(25, 41));
        prefill(&mut s, mel(41, 48));
    } else {
        prefill(&mut s, mel(0, 48));
    }
    assert_eq!(s.position(), 7);
    let mut scores = vec![peek(&mut s)];
    prefill(&mut s, InputChunk::Tokens(vec![3, 0, 1]));
    let codes = codes(&mut s);
    scores.push(peek(&mut s));
    let prompt = s.snapshot().expect("after feedback");
    let mut branch = s.fork_from_snapshot(prompt).expect("fork predictor");
    let request = pcm_request(Some(3), true);
    s.generate(request).expect("predict waveform");
    let mut wave = Vec::new();
    for done in [false, true] {
        let OutputChunk::Pcm {
            pcm,
            sample_rate: 8000,
        } = next(&mut s, done)
        else {
            panic!("expected waveform")
        };
        wave.extend(pcm);
    }
    assert_eq!(wave.len(), 6);
    assert_eq!(s.position(), 14);
    scores.push(peek(&mut s));
    assert!(s.generate(request).is_err());
    s.restore(prompt).expect("reopen waveform");
    for stream in [&mut s, &mut branch] {
        stream.generate(request).expect("replay");
        let first = next(stream, false);
        assert_eq!(stream.position(), 13);
        stream.cancel().expect("stop at first visible samples");
        let OutputChunk::Pcm { mut pcm, .. } = first else {
            panic!("PCM")
        };
        let OutputChunk::Pcm { pcm: tail, .. } = one(stream, pcm_request(Some(1), true)) else {
            panic!("tail")
        };
        pcm.extend(tail);
        assert_eq!(pcm, wave);
        assert_eq!(peek(stream), scores[2]);
    }
    let token = token(&mut branch, Sampling::default());
    scores.push(peek(&mut branch));
    assert!(
        scores
            .iter()
            .all(|row| row.len() == 6 && row.iter().all(|x| x.is_finite()))
    );
    Trace {
        scores,
        codes,
        pcm: wave,
        token,
    }
}

#[test]
fn paired_media_revises_causal_and_complete_edges_and_replays_trimmed_feedback() {
    for causal in [true, false] {
        let devices = lanes(LIMITS);
        let f = full(causal);
        let single = load(f.clone().source()).expect("serial");
        let model = paired(&devices, f, placement()).expect("pair");
        assert_eq!(model.inventory(), single.inventory());
        for resident in [&single, &model] {
            assert_eq!(resident.mel_rows(24, 3).expect("full stride"), 3);
            assert_eq!(resident.mel_rows(25, 3).expect("partial stride"), 4);
            assert!(resident.mel_rows(0, 3).is_err());
            assert!(resident.mel_rows(25, 4).is_err());
            assert!(resident.mel_rows(u64::MAX, 3).is_err());
        }
        let baseline = reports(&devices);
        assert_eq!(exercise(&model), exercise(&single));
        retire(&devices, &model);
        assert_eq!(reports(&devices), baseline);
    }
}

#[test]
fn paired_media_cancel_before_visible_feedback_releases_both_lanes() {
    let devices = lanes(LIMITS);
    let model = paired(&devices, full(true), placement()).expect("pair");
    let mut s = open(&model);
    prefill(&mut s, mel(0, 25));
    let scores = peek(&mut s);
    let mut branch = s.fork().expect("edge");
    let reserved = || devices.each_ref().map(|d| d.borrow().lease().is_reserved());
    let baseline = reports(&devices);
    let before = s.inference_work().forward_passes;
    let request = pcm_request(Some(2), true);
    s.generate(request).expect("start");
    // Two reveals, decode, causal feedback, then the next prediction. No samples yet.
    pending_until_pass(&mut s, before + 5);
    assert_eq!(s.position(), 4);
    assert_eq!(reserved(), [true; 2]);
    branch.prefill(mel(25, 32)).expect("competing append");
    for _ in 0..8 {
        assert!(matches!(branch.poll(), CompletionPoll::Pending));
        if branch.waiting_for_stage() {
            break;
        }
    }
    assert!(branch.waiting_for_stage());
    s.cancel().expect("cancel hidden trim");
    assert_eq!(reserved(), [false; 2]);
    branch.cancel().expect("cancel waiting encoder");
    retire(&devices, &model);
    assert_eq!(reports(&devices), baseline);
    assert_eq!(peek(&mut s), scores);
    assert_eq!(pcm(&mut s, request, 8000), pcm(&mut branch, request, 8000));
    assert_eq!(peek(&mut s), peek(&mut branch));
    let position = s.position();
    s.prefill(mel(0, 9)).expect("start new segment");
    let before = s.inference_work().forward_passes;
    pending_until_pass(&mut s, before + 1);
    devices[1]
        .borrow_mut()
        .advance_generation()
        .expect("stale continuation");
    assert!(matches!(
        until_ready(|| s.poll()),
        Err(ExecutorError::StaleBuffer)
    ));
    assert_eq!(s.position(), position);
    assert_eq!(reserved(), [false; 2]);
}

#[test]
fn paired_media_direct_mel_and_predictor_only_match_explicit_feedback() {
    let f = two_layers(Fixture::text()).direct().predictor();
    let model = paired(&lanes(LIMITS), f.clone(), placement()).expect("predictor only");
    let single = load(f.clone().source()).expect("serial");
    let mut s = open(&model);
    let mut reference = open(&single);
    let rows = vec![vec![0.5, -0.75, 1., 0.]; 3];
    assert_eq!(model.mel_rows(3, 4).expect("direct mel"), 3);
    prefill(&mut s, InputChunk::Mel(rows.clone()));
    prefill(&mut reference, InputChunk::Embeddings(rows));
    assert_eq!(peek(&mut s), peek(&mut reference));
    assert!(s.generate(pcm_request(Some(1), true)).is_err());
    let mut predicted = reference.fork().expect("independent predictor");
    for _ in 0..3 {
        let actual = codes(&mut s);
        assert_eq!(actual, codes(&mut predicted));
        let mut feedback = vec![0.; 4];
        for (book, id) in actual.into_iter().enumerate() {
            let table = &f.tensors[&format!("predictor.out_embds.{book}.weight")].1;
            for (x, y) in feedback.iter_mut().zip(&table[id as usize * 4..]) {
                *x += y;
            }
        }
        prefill(&mut reference, InputChunk::Embeddings(vec![feedback]));
        assert_eq!(peek(&mut s), peek(&mut reference));
    }
    assert_eq!(
        token(&mut s, Sampling::default()),
        token(&mut reference, Sampling::default())
    );
    assert_eq!(peek(&mut s), peek(&mut reference));
}

#[test]
fn paired_media_queued_cursor_and_overlap_replay_with_explicit_drain_or_eos() {
    for eos in [false, true] {
        let f = if eos {
            eos_fixture().audio()
        } else {
            Fixture::text().codec()
        };
        let f = two_layers(f).separate_decoder();
        let model = paired(&lanes(LIMITS), f.clone(), placement()).expect("nested codec");
        let mut s = open(&model);
        let mut control = open(&load(f.source()).expect("serial"));
        let queue = InputChunk::Codes(vec![vec![1, 3], vec![2, 1], vec![3, 3]]);
        for stream in [&mut s, &mut control] {
            prefill(stream, queue.clone());
            if eos {
                prefill(stream, mel(0, 25));
            }
            prefill(stream, InputChunk::Tokens(vec![2, 3, 4]));
            assert!(stream.generate(pcm_request(Some(1), false)).is_err());
        }
        let position = if eos { 10 } else { 6 };
        assert_eq!(s.position(), position);
        let expected = pcm(&mut control, pcm_request(None, true), 8000);
        assert_eq!(expected.len(), 12);
        assert!(expected.iter().any(|&x| x != 0));
        let scores = peek(&mut control);
        let winner = token(&mut control, Sampling::default());
        let after = peek(&mut control);

        s.generate(pcm_request(None, false)).expect("drain");
        let OutputChunk::Pcm { pcm: first, .. } = next(&mut s, false) else {
            panic!("expected queued samples")
        };
        s.cancel().expect("keep first frame");
        let saved = s.snapshot().expect("partial queue");
        let mut branch = s.fork().expect("queued branch");
        prefill(&mut s, InputChunk::Codes(vec![vec![0, 1]]));
        s.restore(saved).expect("discard extra row");
        for stream in [&mut branch, &mut s] {
            let mut actual = first.clone();
            actual.extend(pcm(stream, pcm_request(None, false), 8000));
            let drain = pcm_request(eos.then_some(2), !eos);
            let overlap = stream.snapshot().expect("undrained tail");
            let tail = pcm(stream, drain, 8000);
            assert!(!tail.is_empty());
            actual.extend_from_slice(&tail);
            assert_eq!(actual, expected);
            assert!(stream.generate(pcm_request(None, true)).is_err());
            stream.restore(overlap).expect("restore overlap");
            assert_eq!(pcm(stream, drain, 8000), tail);
            assert_eq!(stream.position(), position);
            assert_eq!(peek(stream), scores);
            assert_eq!(token(stream, Sampling::default()), winner);
            assert_eq!(peek(stream), after);
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires two native CUDA devices"]
fn paired_endpoint_cuda_ordinary_media() {
    use crate::session::BundleLoadTask;
    use minifield_backend_cuda::CudaBackend;

    assert!(std::env::var_os("MINIFIELD_REQUIRE_GPU").is_some());
    let devices = [0, 1].map(|ordinal| {
        let backend = CudaBackend::new_on_device(91 + u64::from(ordinal), ordinal, LIMITS)
            .expect("native CUDA ordinal");
        Rc::new(RefCell::new(backend))
    });
    let f = full(true);
    let single = super::complete(
        BundleLoadTask::new(Rc::clone(&devices[0]), f.clone().source(), options()).expect("single"),
    );
    let expected = exercise(&single);
    drop(single);
    devices[0].borrow().reset_dispatch_counts();
    let model = paired(&devices, f, placement()).expect("pair");
    assert_eq!(
        model
            .placement()
            .expect("plan")
            .stages
            .map(|s| s.identity.ordinal),
        [0, 1]
    );
    let actual = exercise(&model);
    assert_eq!(actual.codes, expected.codes);
    assert_eq!(actual.pcm, expected.pcm);
    assert_eq!(actual.token, expected.token);
    assert_eq!(actual.scores.len(), expected.scores.len());
    for (a, b) in actual.scores.iter().zip(&expected.scores) {
        super::super::close_scores(a, b);
    }
    let [entry, exit] = devices.each_ref().map(|d| d.borrow().dispatch_counts());
    let conv = "conv2d_3x3_stride2_tiled";
    assert!(entry.get(conv).is_some_and(|&n| n > 0));
    assert!(!exit.contains_key(conv));
    // The continuation has no token lookup. Its gathers read predictor tables.
    assert!(exit.get("gather").is_some_and(|&n| n > 0));
}
