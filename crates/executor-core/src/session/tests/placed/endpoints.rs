//! One authenticated graph, with optional input and output on opposite lanes.

use super::super::{EncoderOps, GenerateParams, Session, SessionStep, step};
use super::{
    CompletionPoll, Delivery, ExecutorError, Fixture, H, InferenceCompletion, InputChunk, LIMITS,
    Lanes, OutputChunk, OutputKind, PlacedLoadTask, PlacementPolicy, Rc, RefCell, ResidentModel,
    Sampling, SessionLimits, complete, fixture, lanes, load, open, options, params, peek, policy,
    prefill, reports, source, until_ready,
};
use minifield_engine_api::RangedWeightOps;

fn bundle(input: bool, output: bool) -> Fixture {
    let (config, tensors) = fixture();
    let mut f = Fixture { config, tensors };
    if input {
        f = f.streamed();
        // Extend only the final projection of the four-wide encoder to the root width.
        for suffix in ["weight", "bias"] {
            let name = format!("audio.projector.linear2.{suffix}");
            let (shape, values) = f.tensors.get_mut(&name).expect("projector");
            *values = values.repeat(H / shape[0]);
            shape[0] = H;
        }
    }
    if output { f.synthesis() } else { f }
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
) -> ResidentModel<B> {
    complete(
        PlacedLoadTask::new(
            devices.clone(),
            source(f.source(), Delivery::Exact),
            options(),
            placement(),
        )
        .expect("paired admission"),
    )
}

fn block(position: u64, count: usize, trim_left: u64) -> InputChunk {
    InputChunk::MelBlock {
        frames: vec![vec![0.25, -0.75]; count],
        trim_left,
        trim_right: 0,
        position,
        reset: false,
    }
}

fn marked(tokens: &[u32], indices: &[u32]) -> InputChunk {
    InputChunk::ConditionedTokens {
        tokens: tokens.to_vec(),
        indices: indices.to_vec(),
    }
}

fn unit(max: u64, min_steps: u32, finish: bool) -> GenerateParams {
    GenerateParams {
        sampling: Sampling {
            seed: Some(817),
            ..Sampling::default()
        },
        finish,
        ..params(OutputKind::ConditionedPcm { min_steps }, Some(max))
    }
}

fn wave<B: EncoderOps>(s: &mut Session<B>, request: GenerateParams, count: usize) -> Vec<i16> {
    let scores = peek(s);
    let position = s.position();
    s.generate(request).expect("start unit");
    let SessionStep::Generated { chunk, done: true } = step(s) else {
        panic!("expected terminal unit");
    };
    assert_eq!(s.position(), position);
    assert_eq!(peek(s), scores);
    match chunk {
        Some(OutputChunk::Pcm { pcm, sample_rate }) => {
            assert_eq!(sample_rate, 7200);
            assert_eq!(pcm.len(), count);
            assert!(pcm.iter().any(|&sample| sample != 0));
            pcm
        }
        None if count == 0 => Vec::new(),
        other => panic!("unexpected waveform: {other:?}"),
    }
}

#[derive(Debug, PartialEq)]
struct Trace {
    scores: Vec<Vec<f32>>,
    pcm: Vec<Vec<i16>>,
}

fn exercise<B: EncoderOps>(model: &ResidentModel<B>, input: bool, output: bool) -> Trace {
    let mut s = model.open(SessionLimits { max_tokens: 16 }).expect("open");
    let mut scores = Vec::new();
    let mut pcm = Vec::new();
    if input {
        let extent = |bands, pos| model.mel_block_rows(11, bands, 1, 0, pos);
        assert_eq!(extent(2, 155).expect("exact position limit"), (160, 2));
        assert!(extent(2, 156).is_err());
        assert!(extent(1, 0).is_err());
        let before = s.inference_work();
        prefill(&mut s, block(0, 11, 1));
        // Five encoder positions, including an incomplete pool, plus two root positions.
        let work = s.inference_work().since(before);
        assert_eq!(
            (work.forward_passes, work.token_positions_processed),
            (2, 7)
        );
        assert_eq!(s.position(), 2);
        scores.push(peek(&mut s));
    }
    let before = s.inference_work();
    if model.placement().is_some() {
        let tokens = [2, 1, 0, 1, 2];
        let chunk = if output {
            marked(&tokens, &[1, 2, 4])
        } else {
            InputChunk::Tokens(tokens.to_vec())
        };
        prefill(&mut s, chunk);
    } else {
        // Select the same rows explicitly in each quantum on the single backend.
        for (tokens, index) in [(&[2, 1][..], 1), (&[0, 1], 0), (&[2], 0)] {
            let chunk = if output {
                marked(tokens, &[index])
            } else {
                InputChunk::Tokens(tokens.to_vec())
            };
            prefill(&mut s, chunk);
        }
    }
    let work = s.inference_work().since(before);
    assert_eq!(work.token_positions_processed, 5);
    if model.placement().is_some() {
        assert_eq!(work.forward_passes, 3);
        let root = model.placement_work().expect("paired root");
        assert_eq!(root.token_positions_processed, s.position());
    } else {
        assert_eq!(model.placement_work(), None);
    }
    scores.push(peek(&mut s));
    if output {
        // One discarded draw leaves only the prefix, with three marks and BOS consumed.
        let before = s.inference_work();
        let root = model.placement_work();
        assert!(s.conditioned_pcm_limit(6).is_err());
        wave(&mut s, unit(1, 0, false), 0);
        assert_eq!(model.placement_work(), root);
        assert_eq!(
            s.inference_work().since(before).token_positions_processed,
            4
        );
    }
    if input {
        assert!(s.prefill(block(4, 11, 1)).is_err());
        prefill(&mut s, block(5, 11, 1));
        assert_eq!(s.position(), 9);
        scores.push(peek(&mut s));
    }
    if output {
        prefill(&mut s, marked(&[1, 2, 0], &[0, 2]));
        let before = s.inference_work();
        pcm.push(wave(&mut s, unit(5, 5, false), 4 * 36));
        assert_eq!(
            s.inference_work().since(before).token_positions_processed,
            7
        );
        let drain = unit(0, 0, true);
        pcm.push(wave(&mut s, drain, 2 * 36 + 48));
        assert!(s.generate(drain).is_err());
        prefill(&mut s, marked(&[1], &[0]));
        let mut fresh = unit(1, 0, true);
        fresh.sampling.seed = Some(818);
        pcm.push(wave(&mut s, fresh, 2 * 36));
        scores.push(peek(&mut s));
    }
    assert!(scores.iter().flatten().all(|score| score.is_finite()));
    Trace { scores, pcm }
}

fn contention(devices: &Lanes, model: &ResidentModel<super::CpuBackend>) {
    let mut s = open(model);
    prefill(&mut s, block(0, 11, 1));
    prefill(&mut s, marked(&[2, 0, 1], &[0, 2]));
    wave(&mut s, unit(1, 0, false), 0);
    prefill(&mut s, marked(&[1], &[0]));
    let saved = s.snapshot().expect("active turn and queued mark");
    let mut branch = s.fork_from_snapshot(saved).expect("both histories");
    assert!(model.mel_block_rows(321, 2, 159, 0, 5).is_err());
    assert_eq!(
        model.mel_block_rows(320, 2, 158, 0, 5).expect("stem cap"),
        (7, 1)
    );
    assert!(branch.prefill(block(5, 321, 159)).is_err());
    branch.prefill(block(5, 320, 158)).expect("exact stem cap");
    let request = unit(5, 5, false);
    s.generate(request).expect("queue synthesis");
    let reserved = || devices.each_ref().map(|d| d.borrow().lease().is_reserved());
    assert!(matches!(branch.poll(), CompletionPoll::Pending));
    assert_eq!(reserved(), [true; 2]);
    let held = reports(devices);
    assert!(matches!(s.poll(), CompletionPoll::Pending));
    assert!(s.waiting_for_stage());
    assert_eq!(reports(devices), held);
    assert_eq!(step(&mut branch), SessionStep::Prefilled);
    assert!(matches!(s.poll(), CompletionPoll::Pending));
    assert!(!s.waiting_for_stage());
    assert_eq!(reserved(), [true; 2]);
    s.cancel().expect("discard unpublished unit");
    assert_eq!(reserved(), [false; 2]);
    let expected = wave(&mut branch, request, 4 * 36);
    assert_eq!(wave(&mut s, request, expected.len()), expected);
    s.restore(saved).expect("restore both histories");
    // Two new codes join the retained prefix without filling a flow window.
    // The bound includes both the delayed suffix and the alignment allowance.
    let mut short = s.fork().expect("short unit");
    assert_eq!(short.conditioned_pcm_limit(3).expect("unit"), 4 * 36 + 96);
    wave(&mut short, unit(3, 3, false), 0);
    assert_eq!(short.conditioned_pcm_limit(0).expect("drain"), 4 * 36 + 96);
    wave(&mut short, unit(0, 0, true), 4 * 36);
    drop(short);
    prefill(&mut s, block(5, 320, 158));
    assert_eq!(peek(&mut s), peek(&mut branch));
    assert_eq!(wave(&mut s, request, expected.len()), expected);
    devices[0].borrow_mut().advance_generation().expect("stale");
    assert!(s.generate(unit(0, 0, true)).is_err());
    assert!(matches!(s.restore(saved), Err(ExecutorError::StaleBuffer)));
}

#[test]
fn paired_endpoint_transactions() {
    for (input, output) in [(false, false), (true, false), (false, true), (true, true)] {
        let devices = lanes(LIMITS);
        let f = bundle(input, output);
        let mut weights = [0_u64; 2];
        for (name, (_, values)) in &f.tensors {
            let entry = name.starts_with("audio.")
                || name.starts_with("model.layers.0.")
                || name == "model.embed_tokens.weight";
            weights[usize::from(!entry)] += values.len() as u64 * 4;
        }
        let control = load(f.clone().source()).expect("single");
        let pair = paired(&devices, f);
        let plan = pair.placement().expect("paired");
        assert_eq!(plan.stages.map(|stage| stage.weight_bytes), weights);
        assert_eq!(pair.inventory(), control.inventory());
        assert_eq!(pair.resident_bytes(), control.resident_bytes());
        let resident = reports(&devices);
        assert_eq!(resident.map(|r| r.resident_weight_bytes), weights);
        assert_eq!(resident[0].cache_bytes, 0);
        assert_eq!(resident[1].cache_bytes > 0, output);
        assert_eq!(pair.resident_bytes() > weights.iter().sum::<u64>(), output);
        let caps = pair.capabilities();
        assert_eq!(caps.inputs.contains(&"mel_block"), input);
        assert_eq!(caps.inputs.contains(&"conditioned_tokens"), output);
        assert_eq!(caps.outputs.contains(&"conditioned_pcm"), output);
        assert_eq!(caps.sample_rate, output.then_some(7200));
        assert_eq!(caps.max_tokens, placement().max_context_tokens);
        assert_eq!(
            exercise(&pair, input, output),
            exercise(&control, input, output)
        );
        if input && output {
            contention(&devices, &pair);
        }
    }
}

#[test]
fn paired_endpoint_admission_precedes_upload() {
    let f = bundle(true, true);
    let model = paired(&lanes(LIMITS), f.clone());
    let stages = model.placement().expect("plan").stages;
    let devices = lanes(LIMITS);
    let attempt = |f: Fixture, policy| {
        PlacedLoadTask::new(
            devices.clone(),
            source(f.source(), Delivery::Exact),
            options(),
            policy,
        )
        .and_then(|mut task| until_ready(|| task.poll_step()))
    };
    for (i, stage) in stages.iter().enumerate() {
        let mut limited = placement();
        limited.budgets[i].limits.max_total_bytes = stage.accounted_peak_bytes - 1;
        assert!(matches!(
            attempt(f.clone(), limited),
            Err(ExecutorError::ResourceLimit(_))
        ));
    }
    let mut misplaced = f.clone();
    let positions = misplaced
        .tensors
        .remove("audio.position.weight")
        .expect("positions");
    misplaced
        .tensors
        .insert("flow.position.weight".into(), positions);
    assert!(attempt(misplaced, placement()).is_err());
    let mut missing = f;
    missing
        .tensors
        .remove("condition.prompt_mel")
        .expect("prompt");
    assert!(attempt(missing, placement()).is_err());
    for lane in devices {
        assert_eq!(lane.borrow().peak_accounted_bytes(), 0);
    }
}

fn page_fixture() -> Fixture {
    let mut f = super::ordinary().streamed();
    let encoder = &mut f.config["streamed_encoder"];
    encoder["mean_pool"] = 8.into();
    encoder["sequence"]["max_position_embeddings"] = 105.into();
    let (shape, values) = f.tensors.get_mut("audio.position.weight").expect("table");
    shape[0] = 105;
    values.truncate(105 * 4);
    f
}

fn reset(rows: usize) -> InputChunk {
    InputChunk::MelBlock {
        frames: vec![vec![-0.5, 0.75]; 2 * rows],
        trim_left: 0,
        trim_right: 0,
        position: 0,
        reset: true,
    }
}

fn incremental<B: EncoderOps + RangedWeightOps>(
    devices: &[Rc<RefCell<B>>; 2],
    short: bool,
) -> Vec<f32> {
    let f = page_fixture();
    let stage = paired(devices, f.clone()).placement().expect("plan").stages[0];
    // Both entry histories have one four-wide K/V head. The snapshot keeps
    // the old encoder and root alive across reset; the fork shares both tails.
    let row = 2 * 4 * 4;
    let live = (105 + 32 + 64 + 32) * row;
    // [61,105) detaches page 1, adds page 2 and the nine-row final page.
    // The two-row root step still reserves its entire 48-row worst case.
    let private = (32 + 32 + 9 + 48) * row;
    let host = stage.accounted_peak_bytes - stage.device_peak_bytes;
    let mut policy = placement();
    policy.budgets[0].limits.max_total_bytes =
        stage.weight_bytes + live + private + stage.scratch_bytes + host - u64::from(short);
    let pair = complete(
        PlacedLoadTask::new(
            devices.clone(),
            source(f.source(), Delivery::Exact),
            options(),
            policy,
        )
        .expect("bounded pair"),
    );
    let cache = || devices[0].borrow().resource_report().cache_bytes;
    let mut parent = open(&pair);
    prefill(&mut parent, block(0, 210, 0));
    let first = parent.snapshot().expect("pre-reset history");
    prefill(&mut parent, reset(61));
    assert_eq!(parent.position(), 20);
    let scores = peek(&mut parent);
    let mut child = parent.fork().expect("share partial tail");
    let saved = child.snapshot().expect("save under pressure");
    assert_eq!(cache(), live);

    let append = || block(61, 90, 1);
    for input in [Some(reset(105)), short.then(append)].into_iter().flatten() {
        let work = child.inference_work();
        child.prefill(input).expect("valid geometry");
        assert!(matches!(
            until_ready(|| child.poll()),
            Err(ExecutorError::ResourceLimit(_))
        ));
        assert_eq!(child.inference_work(), work);
        assert_eq!(child.position(), 20);
        assert_eq!(peek(&mut child), scores);
        assert_eq!(cache(), live);
    }
    if short {
        // Releasing only the old snapshot's history makes the retry fit.
        parent.restore(first).expect("old history");
        assert_eq!(parent.position(), 13);
        parent.close().expect("release old pages");
        assert_eq!(cache(), (64 + 32) * row);
        prefill(&mut child, append());
    } else {
        child.prefill(append()).expect("exact fit");
        assert!(matches!(child.poll(), CompletionPoll::Pending));
        assert!(matches!(
            parent.snapshot(),
            Err(ExecutorError::ResourceLimit(_))
        ));
        assert_eq!(step(&mut child), SessionStep::Prefilled);
        parent.snapshot().expect("save after permit release");
        assert_eq!(peek(&mut parent), scores);
        assert_eq!(cache(), live + (32 + 32 + 9 + 32) * row);
    }
    assert_eq!(child.position(), 25);
    let result = peek(&mut child);
    child.restore(saved).expect("restore shared tail");
    assert_eq!(peek(&mut child), scores);
    prefill(&mut child, append());
    assert_eq!(peek(&mut child), result);
    result
}

#[test]
fn paired_endpoint_incremental_pages() {
    let control = load(page_fixture().source()).expect("single");
    let mut serial = open(&control);
    prefill(&mut serial, block(0, 210, 0));
    prefill(&mut serial, reset(61));
    prefill(&mut serial, block(61, 90, 1));
    let expected = peek(&mut serial);
    for short in [false, true] {
        assert_eq!(incremental(&lanes(LIMITS), short), expected);
    }
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires two native CUDA devices"]
fn paired_endpoint_cuda() {
    use crate::session::BundleLoadTask;
    use minifield_backend_cuda::CudaBackend;

    assert!(std::env::var_os("MINIFIELD_REQUIRE_GPU").is_some());
    let devices = [0, 1].map(|ordinal| {
        let backend = CudaBackend::new_on_device(81 + u64::from(ordinal), ordinal, LIMITS)
            .expect("native CUDA ordinal");
        Rc::new(RefCell::new(backend))
    });
    let f = bundle(true, true);
    let single = complete(
        BundleLoadTask::new(Rc::clone(&devices[0]), f.clone().source(), options()).expect("single"),
    );
    let expected = exercise(&single, true, true);
    drop(single);
    devices[0].borrow().reset_dispatch_counts();
    let pair = paired(&devices, f);
    let stages = pair.placement().expect("placed").stages;
    assert_eq!(stages.map(|stage| stage.identity.ordinal), [0, 1]);
    let actual = exercise(&pair, true, true);
    assert_eq!(actual.pcm, expected.pcm);
    assert_eq!(actual.scores.len(), expected.scores.len());
    for (a, b) in actual.scores.iter().zip(&expected.scores) {
        super::super::close_scores(a, b);
    }
    let [entry, exit] = devices.each_ref().map(|d| d.borrow().dispatch_counts());
    assert!(entry.get("mean_pool_rows").is_some_and(|&n| n > 0));
    assert!(!exit.contains_key("mean_pool_rows"));
    for name in ["harmonic_source", "centered_waveform"] {
        assert!(exit.get(name).is_some_and(|&n| n > 0), "{name}");
        assert!(!entry.contains_key(name));
    }
    drop(pair);
    devices[0].borrow().reset_dispatch_counts();
    let scores = incremental(&devices, false);
    super::super::close_scores(&scores, &incremental(&lanes(LIMITS), false));
    let entry = devices[0].borrow().dispatch_counts();
    assert_eq!(entry.get("mean_pool_rows"), Some(&4));
}
