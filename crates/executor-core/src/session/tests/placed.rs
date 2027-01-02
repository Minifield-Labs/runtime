use super::{
    CompletionPoll, CpuBackend, ExecutorError, Fixture, InferenceCompletion, InferenceOps,
    InputChunk, OutputChunk, OutputKind, Rc, ResidentModel, Sampling, SequenceOutput,
    blocks::{H, Tensors, fixture},
    complete, json, load, one, open, options, params, peek, prefill, token, until_ready,
};
use crate::session::{
    BundleSource, PlacedLoadTask, PlacedSource, PlacementPolicy, PrefixSharing, SessionLimits,
    StageBudget,
};
use minifield_engine_api::{AssetProvider, CallbackAssetProvider, ResourceLimits, ResourceReport};
use sha2::{Digest, Sha256};
use std::cell::RefCell;

mod endpoints;
mod grouped;
mod media;
mod pipeline;
mod tied;

type Lanes = [Rc<RefCell<CpuBackend>>; 2];
const LIMITS: ResourceLimits = ResourceLimits {
    max_allocation_bytes: 32 << 20,
    max_total_bytes: 128 << 20,
    max_pending_operations: 4096,
};

fn lanes(limits: ResourceLimits) -> Lanes {
    [41, 42].map(|owner| Rc::new(RefCell::new(CpuBackend::new(owner, limits))))
}

fn policy(cut: usize) -> PlacementPolicy {
    PlacementPolicy {
        budgets: [StageBudget::new(LIMITS); 2],
        max_context_tokens: 48,
        max_step_rows: 32,
        cut: Some(cut),
    }
}

fn reports(lanes: &Lanes) -> [ResourceReport; 2] {
    lanes.each_ref().map(|lane| lane.borrow().resource_report())
}

fn retire(lanes: &Lanes, model: &ResidentModel<CpuBackend>) {
    for lane in lanes {
        lane.borrow().poll_retired_fences().expect("retire lane");
    }
    model.release_retired().expect("release prefixes");
}

// Put the recurrent block between two attention blocks so either stage can own it.
fn composed(sandwich: bool) -> Fixture {
    let (mut config, tensors) = fixture();
    config["num_hidden_layers"] = json!(3);
    config["layer_types"] = json!(["full_attention", "gated_delta", "full_attention"]);
    let mut f = Fixture {
        config,
        tensors: Tensors::new(),
    };
    for (name, tensor) in tensors {
        if let Some(role) = name.strip_prefix("model.layers.1.") {
            f.tensors
                .insert(format!("model.layers.0.{role}"), tensor.clone());
            f.tensors.insert(format!("model.layers.2.{role}"), tensor);
        } else {
            f.tensors
                .insert(name.replace("layers.0.", "layers.1."), tensor);
        }
    }
    if sandwich {
        f.config["norm_style"] = json!("sandwich_norm");
        for layer in 0..3 {
            for norm in ["post_operator_norm", "post_ffn_norm"] {
                f.tensors.insert(
                    format!("model.layers.{layer}.{norm}.weight"),
                    (vec![H], vec![0.625; H]),
                );
            }
        }
    }
    f
}

fn ordinary() -> Fixture {
    let mut f = Fixture::text();
    f.config["tie_word_embeddings"] = json!(false);
    f.config["num_hidden_layers"] = json!(2);
    f.config["layer_types"] = json!(["full_attention", "full_attention"]);
    let mut head = f.tensors["model.embed_tokens.weight"].clone();
    head.1.reverse();
    f.tensors.insert("lm_head.weight".into(), head);
    for (name, tensor) in f.tensors.clone() {
        if let Some(role) = name.strip_prefix("model.layers.0.") {
            f.tensors.insert(format!("model.layers.1.{role}"), tensor);
        }
    }
    f
}

#[derive(Clone, Copy)]
enum Delivery {
    Exact,
    Short,
    Changed,
}

fn source(bundle: BundleSource, delivery: Delivery) -> PlacedSource<impl AssetProvider> {
    let BundleSource::Safetensors { config, weights } = bundle else {
        unreachable!()
    };
    let asset_bytes = weights.len() as u64;
    let expected_asset_sha256 = Sha256::digest(&weights).into();
    let window_bytes = 16 << 10;
    let mut offset = 0;
    let provider = CallbackAssetProvider::new(asset_bytes, window_bytes, move |range, dst| {
        assert_eq!(range.offset, offset);
        offset = range.end()?;
        let end = usize::try_from(offset).expect("fixture extent");
        dst.copy_from_slice(&weights[end - dst.len()..end]);
        if offset == asset_bytes {
            match delivery {
                Delivery::Short => return Err(ExecutorError::BackendFailure("short final read")),
                Delivery::Changed => *dst.last_mut().expect("last byte") ^= 1,
                Delivery::Exact => {}
            }
        }
        Ok(())
    });
    PlacedSource {
        config,
        provider,
        asset_bytes,
        expected_asset_sha256,
        window_bytes,
    }
}

fn placed(lanes: &Lanes, bundle: BundleSource, cut: usize) -> ResidentModel<CpuBackend> {
    complete(
        PlacedLoadTask::new(
            lanes.clone(),
            source(bundle, Delivery::Exact),
            options(),
            policy(cut),
        )
        .expect("begin paired load"),
    )
}

#[test]
fn stage_boundary_preserves_all_rows_and_checks_each_routed_submission_once() {
    for (cut, sandwich) in [(1, false), (2, true)] {
        let f = composed(sandwich);
        let packed = [
            ("model.embed_tokens.weight", "int8-v1"),
            ("model.layers.1.delta.qkv.weight", "int8-v1"),
            ("lm_head.weight", "int8-v1"),
        ];
        let control = load(f.clone().safe(&packed)).expect("single lane");
        // Neither backend could own even the weights of the whole graph.
        let cap = control.resident_bytes() - 4;
        let limits = ResourceLimits {
            max_total_bytes: cap,
            max_allocation_bytes: cap,
            ..LIMITS
        };
        let lanes = lanes(limits);
        let request = PlacementPolicy {
            budgets: [StageBudget::new(limits); 2],
            max_context_tokens: 8,
            max_step_rows: 3,
            ..policy(cut)
        };
        let pair = complete(
            PlacedLoadTask::new(
                lanes.clone(),
                source(f.safe(&packed), Delivery::Exact),
                options(),
                request,
            )
            .expect("begin"),
        );
        assert_eq!(pair.placement().expect("placed").cut, cut);
        assert_eq!(pair.inventory(), control.inventory());
        assert_eq!(pair.config_hash(), control.config_hash());
        assert_eq!(pair.weights_hash(), control.weights_hash());
        let mut view = open(&control);
        let single = view.executor_mut().expect("single executor");
        let split = pair.graph.paired().expect("paired executor");
        let mode = SequenceOutput::ScoresAndHidden;
        let ids = vec![2, 1, 0];
        let expected = complete(
            single
                .forward_tokens(None, ids.clone(), mode)
                .expect("prefill"),
        );
        let mut task = split.forward_tokens(None, ids, mode).expect("prefill");
        let mut checks = [0; 2];
        let actual = until_ready(|| {
            let poll = task.poll_step();
            for (count, report) in checks.iter_mut().zip(reports(&lanes)) {
                if report.pending_operation_bytes == 4 {
                    assert!(matches!(poll, CompletionPoll::Pending));
                    *count += 1;
                }
            }
            poll
        })
        .expect("joint completion");
        assert_eq!(checks, [1, 1]);
        assert_eq!(actual.hidden.len(), 3 * H);
        assert_eq!(actual.hidden, expected.hidden);
        assert_eq!(actual.scores, expected.scores);
        assert!(
            split
                .forward_embeddings(Some(&actual.prefix), vec![0.; H - 1], mode)
                .is_err()
        );
        let rows = [0.125, -0.25, 0.75, 0.5].repeat(H / 2);
        let next = complete(
            single
                .forward_embeddings(expected.prefix.as_ref(), rows.clone(), mode)
                .expect("single append"),
        );
        let resumed = complete(
            split
                .forward_embeddings(Some(&actual.prefix), rows, mode)
                .expect("placed append"),
        );
        assert_eq!(resumed.hidden, next.hidden);
        assert_eq!(resumed.scores, next.scores);
        assert_eq!(resumed.prefix.position(), 5);
    }
}

#[test]
fn stage_continuation_reserves_actual_lanes_across_residents_until_cancel() {
    let shared = lanes(LIMITS);
    let first = placed(&shared, ordinary().source(), 1);
    let second = placed(&shared, ordinary().source(), 1);
    // These lanes repeat both numeric identities, but own separate allocators.
    let independent = placed(&lanes(LIMITS), ordinary().source(), 1);
    let mut holder = open(&first);
    let mut waiting = open(&second);
    let mut control = open(&independent);
    for stream in [&mut holder, &mut waiting, &mut control] {
        stream
            .prefill(InputChunk::Tokens(vec![1, 4]))
            .expect("queue");
    }

    // Pause with an entry readback but no terminal allocations yet.
    let baseline = reports(&shared);
    for _ in 0..32 {
        assert!(matches!(holder.poll(), CompletionPoll::Pending));
        if reports(&shared)[0].pending_operation_bytes > 0 {
            break;
        }
    }
    let held = reports(&shared);
    let reserved = || {
        shared
            .each_ref()
            .map(|lane| lane.borrow().lease().is_reserved())
    };
    assert_eq!(reserved(), [true; 2]);
    assert!(held[0].pending_operation_bytes > 0);
    assert_eq!(held[1], baseline[1]);
    assert!(!holder.waiting_for_stage());
    assert!(matches!(waiting.poll(), CompletionPoll::Pending));
    assert!(!waiting.waiting_for_stage()); // Created the task, not yet polled.
    for _ in 0..32 {
        assert!(matches!(waiting.poll(), CompletionPoll::Pending));
        assert!(waiting.waiting_for_stage());
        assert_eq!(reports(&shared), held);
        if let CompletionPoll::Ready(result) = control.poll() {
            assert_eq!(
                result.expect("independent lanes"),
                super::SessionStep::Prefilled
            );
            break;
        }
    }
    assert_eq!(control.position(), 2);
    assert_eq!(waiting.position(), 0);
    holder.cancel().expect("release lanes");
    assert_eq!(reserved(), [false; 2]);
    retire(&shared, &first);
    assert_eq!(reports(&shared), baseline);
    assert!(matches!(waiting.poll(), CompletionPoll::Pending));
    assert!(!waiting.waiting_for_stage());
    assert_eq!(super::step(&mut waiting), super::SessionStep::Prefilled);
    assert_eq!(peek(&mut waiting), peek(&mut control));

    // Between the entry readback and the next submission both queues can be
    // empty. Only the permit owner can advance the pair in this interval.
    prefill(&mut holder, InputChunk::Tokens(vec![1, 4]));
    for stream in [&mut holder, &mut waiting] {
        stream
            .generate(params(OutputKind::Tokens, Some(1)))
            .expect("generate");
    }
    let mut reading = false;
    for _ in 0..32 {
        assert!(matches!(holder.poll(), CompletionPoll::Pending));
        let live = reports(&shared);
        reading |= live[0].pending_operation_bytes > 0;
        if reading && live.iter().all(|report| report.pending_operations == 0) {
            break;
        }
    }
    assert!(reading);
    assert!(!holder.waiting_for_stage());
    assert!(matches!(waiting.poll(), CompletionPoll::Pending));
    assert!(!waiting.waiting_for_stage());
    assert!(matches!(waiting.poll(), CompletionPoll::Pending));
    assert!(waiting.waiting_for_stage());
    assert!(reports(&shared).iter().all(|r| r.pending_operations == 0));
    assert_eq!(reserved(), [true; 2]);
    let expected = super::step(&mut holder);
    assert_eq!(reserved(), [false; 2]);
    assert!(matches!(waiting.poll(), CompletionPoll::Pending));
    assert!(!waiting.waiting_for_stage());
    assert_eq!(super::step(&mut waiting), expected);
}

#[test]
fn stage_continuation_cancels_in_transit_and_replays_independent_branches() {
    let lanes = lanes(LIMITS);
    let f = composed(false);
    let embedded = f.tensors["model.embed_tokens.weight"].1[H..2 * H].to_vec();
    let control = load(f.clone().source()).expect("single lane");
    let pair = placed(&lanes, f.source(), 2);
    let mut stream = open(&pair);
    let mut single = open(&control);
    prefill(&mut stream, InputChunk::Tokens(vec![0]));
    prefill(&mut stream, InputChunk::Embeddings(vec![embedded]));
    prefill(&mut single, InputChunk::Tokens(vec![0, 1]));
    let before = peek(&mut single);
    assert_eq!(peek(&mut stream), before);
    let saved = stream.snapshot().expect("save");
    let baseline = reports(&lanes);
    for (lane, bytes, rows) in [(0, 2 * H as u64 * 4, 2), (1, 4, 33)] {
        stream
            .prefill(InputChunk::Tokens(vec![2; rows]))
            .expect("start");
        // Stop on the bridge, then on the suffix status of a second quantum.
        let mut remaining = rows.div_ceil(32);
        for _ in 0..64 {
            assert!(matches!(stream.poll(), CompletionPoll::Pending));
            assert_eq!(stream.position(), 2);
            if reports(&lanes)[lane].pending_operation_bytes == bytes {
                remaining -= 1;
                if remaining == 0 {
                    break;
                }
            }
        }
        assert_eq!(remaining, 0);
        stream.cancel().expect("cancel");
        retire(&lanes, &pair);
        assert_eq!(reports(&lanes), baseline);
        assert_eq!(peek(&mut stream), before);
    }
    let mut branch = stream.fork_from_snapshot(saved).expect("fork");
    let mut other = single.fork().expect("control fork");
    for (s, reference, suffix) in [(&mut stream, &mut single, 2), (&mut branch, &mut other, 0)] {
        prefill(s, InputChunk::Tokens(vec![suffix]));
        prefill(reference, InputChunk::Tokens(vec![suffix]));
        assert_eq!(peek(s), peek(reference));
        assert_eq!(
            token(s, Sampling::default()),
            token(reference, Sampling::default())
        );
        assert_eq!(peek(s), peek(reference));
    }
    stream.restore(saved).expect("restore");
    prefill(&mut stream, InputChunk::Tokens(vec![2]));
    let scores = peek(&mut stream);
    assert_eq!(
        one(&mut stream, params(OutputKind::Logits, Some(1))),
        OutputChunk::Logits(scores)
    );
    assert_eq!(peek(&mut stream), peek(&mut single));
    assert_eq!(peek(&mut branch), peek(&mut other));
    stream
        .generate(params(OutputKind::Tokens, Some(1)))
        .expect("start");
    assert!(matches!(stream.poll(), CompletionPoll::Pending));
    lanes[1]
        .borrow_mut()
        .advance_generation()
        .expect("invalidate");
    assert!(until_ready(|| stream.poll()).is_err());
    assert_eq!(stream.position(), 4);
    assert!(stream.restore(saved).is_err());
    assert!(branch.fork().is_err());
}

#[test]
fn stage_continuation_route_fault_on_either_lane_keeps_the_joint_prefix() {
    for layer in [0, 1] {
        let lanes = lanes(LIMITS);
        let mut f = composed(false);
        // Only the fourth embedding has a nonzero final coordinate. The next
        // row is valid, so a last-row-only check would miss the overflow.
        let name = format!("model.layers.{layer}.feed_forward.router.weight");
        f.tensors.get_mut(&name).expect("router").1[H - 1] = f32::MAX;
        let model = placed(&lanes, f.source(), 1);
        let mut stream = open(&model);
        prefill(&mut stream, InputChunk::Tokens(vec![1]));
        let before = peek(&mut stream);
        let mut reference = open(&model);
        prefill(&mut reference, InputChunk::Tokens(vec![1]));
        let baseline = reports(&lanes);
        stream
            .prefill(InputChunk::Tokens(vec![3, 0]))
            .expect("queue");
        assert!(matches!(
            until_ready(|| stream.poll()),
            Err(ExecutorError::BackendFailure(_))
        ));
        retire(&lanes, &model);
        assert_eq!(reports(&lanes), baseline);
        assert_eq!(stream.position(), 1);
        assert_eq!(peek(&mut stream), before);
        for s in [&mut stream, &mut reference] {
            prefill(s, InputChunk::Tokens(vec![2]));
        }
        assert_eq!(peek(&mut stream), peek(&mut reference));
    }
}

#[test]
fn stage_boundary_rejects_invalid_placement_before_upload_and_stale_leases_after() {
    let lanes = lanes(LIMITS);
    let start = |handles, policy| {
        PlacedLoadTask::new(
            handles,
            source(ordinary().source(), Delivery::Exact),
            options(),
            policy,
        )
    };
    assert!(matches!(
        start([Rc::clone(&lanes[0]), Rc::clone(&lanes[0])], policy(1)),
        Err(ExecutorError::WrongBackend)
    ));
    let mut limited = policy(1);
    limited.budgets[1] = StageBudget::new(ResourceLimits {
        max_allocation_bytes: 64,
        max_total_bytes: 64,
        ..LIMITS
    });
    let try_load = |request| {
        start(lanes.clone(), request).and_then(|mut task| until_ready(|| task.poll_step()))
    };
    assert!(matches!(
        try_load(limited),
        Err(ExecutorError::ResourceLimit(_))
    ));
    assert!(try_load(policy(2)).is_err());
    for lane in &lanes {
        assert_eq!(lane.borrow().peak_accounted_bytes(), 0);
    }

    // With every weight uploaded, wait for the two publication fences in
    // order. Invalidate only the suffix while the first publication is held.
    let total = load(ordinary().source()).expect("control").resident_bytes();
    let mut task = start(lanes.clone(), policy(1)).expect("admit");
    for lane in 0..2 {
        let mut fenced = false;
        for _ in 0..512 {
            assert!(matches!(task.poll_step(), CompletionPoll::Pending));
            let live = reports(&lanes);
            if live[0].resident_weight_bytes + live[1].resident_weight_bytes == total
                && live[lane].pending_operations > 0
            {
                fenced = true;
                break;
            }
        }
        assert!(fenced, "missing publication fence on lane {lane}");
    }
    lanes[1]
        .borrow_mut()
        .advance_generation()
        .expect("invalidate");
    assert!(matches!(
        until_ready(|| task.poll_step()),
        Err(ExecutorError::StaleBuffer)
    ));
    drop(task);
    for lane in &lanes {
        lane.borrow().poll_retired_fences().expect("retire");
    }
    assert_eq!(reports(&lanes), [ResourceReport::default(); 2]);
}

#[test]
fn placed_load_late_failures_release_both_candidates_without_disturbing_residency() {
    let lanes = lanes(LIMITS);
    let model = placed(&lanes, ordinary().source(), 1);
    let control = load(ordinary().source()).expect("single lane");
    let plan = model.placement().expect("plan");
    let weights = reports(&lanes).map(|report| report.resident_weight_bytes);
    assert!(weights.iter().all(|&bytes| bytes > 0));
    assert_eq!(weights.iter().sum::<u64>(), control.resident_bytes());
    assert_eq!(model.resident_bytes(), control.resident_bytes());
    for (i, stage) in plan.stages.iter().enumerate() {
        assert_eq!(stage.identity, lanes[i].borrow().identity());
        assert_eq!(stage.weight_bytes, weights[i]);
    }
    let limits = SessionLimits { max_tokens: 48 };
    assert_eq!(model.capabilities().max_tokens, limits.max_tokens);
    assert!(
        model
            .open_with_prefix_sharing(limits, PrefixSharing::Resident)
            .is_err()
    );
    assert!(open(&model).executor_mut().is_err());
    let mut stream = open(&model);
    let mut single = open(&control);
    for s in [&mut stream, &mut single] {
        prefill(s, InputChunk::Tokens(vec![1, 4, 2]));
    }
    let baseline = reports(&lanes);
    for fault in [Delivery::Short, Delivery::Changed] {
        let mut task = PlacedLoadTask::new(
            lanes.clone(),
            source(ordinary().source(), fault),
            options(),
            policy(1),
        )
        .expect("begin");
        let mut both = false;
        let result = until_ready(|| {
            let poll = task.poll_step();
            both |= reports(&lanes)
                .iter()
                .zip(weights)
                .all(|(now, old)| now.resident_weight_bytes > old);
            poll
        });
        assert!(both && result.is_err());
        drop(task);
        retire(&lanes, &model);
        assert_eq!(reports(&lanes), baseline);
        assert_eq!(peek(&mut stream), peek(&mut single));
    }
}

#[test]
fn placed_load_distinguishes_reservation_contention_from_upload_progress() {
    let lanes = lanes(LIMITS);
    let start = || {
        PlacedLoadTask::new(
            lanes.clone(),
            source(ordinary().source(), Delivery::Exact),
            options(),
            policy(1),
        )
        .expect("begin")
    };
    let mut owner = start();
    let mut waiter = start();
    for _ in 0..32 {
        assert!(matches!(owner.poll_step(), CompletionPoll::Pending));
        assert!(!owner.waiting_for_stage());
        if reports(&lanes).iter().any(|r| r.resident_weight_bytes > 0) {
            break;
        }
    }
    let held = reports(&lanes);
    assert!(held.iter().any(|r| r.resident_weight_bytes > 0));
    assert!(matches!(waiter.poll_step(), CompletionPoll::Pending));
    assert!(!waiter.waiting_for_stage(), "header reads need no permit");
    for _ in 0..16 {
        assert!(matches!(waiter.poll_step(), CompletionPoll::Pending));
        if waiter.waiting_for_stage() {
            break;
        }
    }
    assert!(waiter.waiting_for_stage());
    assert_eq!(reports(&lanes), held);
    owner.cancel().expect("release both lanes");
    assert!(matches!(waiter.poll_step(), CompletionPoll::Pending));
    assert!(!waiter.waiting_for_stage());
    let model = complete(waiter);
    assert_eq!(
        model.resident_bytes(),
        load(ordinary().source()).expect("control").resident_bytes()
    );
}
