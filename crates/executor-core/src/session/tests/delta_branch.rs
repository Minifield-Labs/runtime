use super::{
    BundleLoadTask, CompletionPoll, CpuBackend, EncoderOps, ExecutorError, Fixture,
    InferenceCompletion, InferenceOps, InputChunk, OutputChunk, OutputKind, Rc, SequenceOutput,
    backend,
    blocks::{H, fixture},
    close_scores, complete, json, next, open, options, params, peek, pending_until_pass, prefill,
    until_ready,
};
use minifield_engine_api::{AllocationClass, DecodeBatchOps, ResourceLimits, Shape};
use std::cell::RefCell;

fn branches<B: EncoderOps + DecodeBatchOps>(lane: &Rc<RefCell<B>>) {
    let (config, mut tensors) = fixture();
    let table = &mut tensors
        .get_mut("model.embed_tokens.weight")
        .expect("table")
        .1;
    let embedding = table[H..2 * H].to_vec();
    // The invalid row can be injected only as an embedding, not sampled.
    let bad = table[3 * H..].to_vec();
    table[3 * H..].fill(0.);
    tensors
        .get_mut("model.layers.0.feed_forward.router.weight")
        .expect("router")
        .1[H - 1] = f32::MAX;
    let source = Fixture { config, tensors }.source();
    let model = complete(BundleLoadTask::new(Rc::clone(lane), source, options()).expect("load"));
    let mut parent = open(&model);
    prefill(&mut parent, InputChunk::Tokens(vec![0]));
    prefill(&mut parent, InputChunk::Embeddings(vec![embedding]));
    let original = peek(&mut parent);
    let saved = parent.snapshot().expect("snapshot");
    parent
        .prefill(InputChunk::Embeddings(vec![bad, vec![0.; H]]))
        .expect("queue");
    assert!(matches!(
        until_ready(|| parent.poll()),
        Err(ExecutorError::BackendFailure(_))
    ));
    assert_eq!(parent.position(), 2);
    assert_eq!(peek(&mut parent), original);
    parent.restore(saved).expect("restore after failure");
    let cache = || lane.borrow().resource_report().cache_bytes;
    let bytes = cache();
    let work = parent.inference_work();
    let mut left = parent.fork().expect("live fork");
    let mut right = parent.fork_from_snapshot(saved).expect("saved fork");
    assert_eq!(cache(), bytes);
    assert_eq!(parent.inference_work(), work);
    prefill(&mut parent, InputChunk::Tokens(vec![2]));
    let expected = peek(&mut parent);
    parent.restore(saved).expect("rewind");
    prefill(&mut parent, InputChunk::Tokens(vec![2]));
    assert_eq!(peek(&mut parent), expected);
    parent.close().expect("parent close");
    prefill(&mut left, InputChunk::Tokens(vec![2]));
    prefill(&mut right, InputChunk::Tokens(vec![0]));
    assert_eq!(peek(&mut left), expected);
    assert_ne!(peek(&mut right), expected);
    for (branch, suffix) in [(&mut left, 2), (&mut right, 0)] {
        let mut control = open(&model);
        prefill(&mut control, InputChunk::Tokens(vec![0, 1, suffix, 1]));
        prefill(branch, InputChunk::Tokens(vec![1]));
        close_scores(&peek(branch), &peek(&mut control));
        assert_eq!(branch.position(), 4);
        branch
            .generate(params(OutputKind::Tokens, Some(1)))
            .expect("eager step");
        assert!(!branch.ready_for_backbone_batch());
        assert!(matches!(next(branch, true), OutputChunk::Token(_)));
        assert_eq!(branch.position(), 5);
    }
}

#[test]
fn composed_delta_branch() {
    branches(&backend());
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires native CUDA"]
fn composed_delta_branch_cuda() {
    let device = minifield_backend_cuda::CudaBackend::new(
        77,
        ResourceLimits {
            max_allocation_bytes: 128 << 20,
            max_total_bytes: 512 << 20,
            max_pending_operations: 4096,
        },
    )
    .expect("native device");
    branches(&Rc::new(RefCell::new(device)));
}

// Isolate one recurrent layer. Make a generation larger than all scratch
// so the third history allocation, not a transient projection, hits the cap.
const TAPS: usize = 16_385;
const STATE: u64 = 4 * ((TAPS as u64 - 1) * 10 + 2 * 2 * 3);

fn large_history() -> Fixture {
    let (mut config, mut tensors) = fixture();
    config["num_hidden_layers"] = json!(1);
    config["layer_types"] = json!(["gated_delta"]);
    config["gated_delta"]["kernel_size"] = json!(TAPS);
    config
        .as_object_mut()
        .expect("config")
        .remove("attention_output");
    tensors.retain(|name, _| !name.starts_with("model.layers.1."));
    let mut taps = vec![0.; TAPS];
    taps[TAPS - 3..].copy_from_slice(&[0.25, -0.5, 1.]);
    tensors.insert(
        "model.layers.0.delta.conv.weight".into(),
        (vec![10, 1, TAPS], taps.repeat(10)),
    );
    Fixture { config, tensors }
}

#[test]
fn composed_delta_branch_two_quantum_budget() {
    const BUDGET: u64 = 8 << 20;
    const SCORED: u64 = 4 * (4 + 1); // logits and greedy sample
    let lane = Rc::new(RefCell::new(CpuBackend::new(
        31,
        ResourceLimits {
            max_allocation_bytes: BUDGET,
            max_total_bytes: BUDGET,
            max_pending_operations: 4096,
        },
    )));
    let source = large_history().source();
    let model = complete(BundleLoadTask::new(Rc::clone(&lane), source, options()).expect("load"));
    let mut stream = open(&model);
    prefill(&mut stream, InputChunk::Tokens(vec![0]));
    let original = peek(&mut stream);
    let report = || lane.borrow().resource_report();
    let live = report();
    assert_eq!(live.cache_bytes, STATE + SCORED);
    let room = BUDGET - live.total_owned_bytes().expect("accounted") - STATE - (384 << 10);
    let reserve = |bytes: u64| {
        lane.borrow_mut()
            .allocate_f32_classified(
                Shape::new(&[1, bytes / 4]).expect("shape"),
                AllocationClass::Scratch,
            )
            .expect("pressure")
    };
    let fixed = reserve(room - STATE);
    let third = reserve(STATE);
    let append = || InputChunk::Tokens(vec![1; 33]);
    stream.prefill(append()).expect("admit");
    assert!(matches!(
        until_ready(|| stream.poll()),
        Err(ExecutorError::ResourceLimit(_))
    ));
    let retire = || {
        lane.borrow().poll_retired_fences().expect("retire");
        model.release_retired().expect("release");
        assert_eq!(report().cache_bytes, live.cache_bytes);
        assert_eq!(report().pending_operations, 0);
    };
    retire();
    assert_eq!(stream.position(), 1);
    assert_eq!(peek(&mut stream), original);
    drop(third);
    stream.prefill(append()).expect("retry");
    let target = stream.inference_work().forward_passes + 2;
    pending_until_pass(&mut stream, target);
    assert_eq!(report().cache_bytes, 3 * STATE + 2 * SCORED);
    stream.cancel().expect("discard second quantum");
    retire();
    assert_eq!(stream.position(), 1);
    assert_eq!(peek(&mut stream), original);
    prefill(&mut stream, append());
    assert_eq!(stream.position(), 34);
    drop(fixed);
    // Abandon a submitted generation without polling its completion. Its
    // charge moves to pending operations until the lane retires the fence.
    let mut view = open(&model);
    let mut task = view
        .executor_mut()
        .expect("executor")
        .forward_tokens(None, vec![2], SequenceOutput::Hidden)
        .expect("forward");
    assert!(matches!(task.poll_step(), CompletionPoll::Pending));
    drop(task);
    assert!(report().pending_operation_bytes >= STATE);
    retire();
    let mut control = open(&model);
    prefill(&mut control, InputChunk::Tokens(vec![0]));
    prefill(&mut control, InputChunk::Tokens(vec![1; 32]));
    prefill(&mut control, InputChunk::Tokens(vec![1]));
    assert_eq!(peek(&mut stream), peek(&mut control));
}
