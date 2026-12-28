//! Packed prefix lifetime through the public resident and session APIs.

use super::{
    Fixture, InputChunk, SessionLimits, backend, close_scores, complete, open, options, peek,
    pending_until_pass, prefill,
};
use crate::{
    KvOptions, KvPrecision,
    session::{BundleLoadTask, fixtures::finish_load},
};
use minifield_engine_api::TokenChunk;
use serde_json::json;
use std::rc::Rc;

fn packed() -> KvOptions {
    KvOptions {
        precision: KvPrecision::Int8G64,
        ..KvOptions::default()
    }
}

#[test]
fn kv_lane_releases_abandoned_submission_after_its_session_closes() {
    use minifield_engine_api::{CompletionPoll, InferenceCompletion, InferenceOps, TokenExecutor};

    let lane = backend();
    let load = || {
        complete(
            BundleLoadTask::new_with_kv_options(
                Rc::clone(&lane),
                Fixture::wide(64).source(),
                options(),
                packed(),
            )
            .expect("reader"),
        )
    };
    let models = [load(), load()];
    let mut idle = open(&models[0]);
    let mut active = open(&models[1]);
    prefill(&mut active, InputChunk::Tokens(vec![3]));
    let live = lane.borrow().resource_report().cache_bytes;
    let mut task = idle
        .executor_mut()
        .expect("executor")
        .prefill(TokenChunk::all(&[1, 2]))
        .expect("prefill");
    // Abandon after recording but before observing the fence, even on the
    // synchronous CPU backend where explicit cancellation would succeed.
    for _ in 0..2 {
        assert!(matches!(task.poll_step(), CompletionPoll::Pending));
    }
    drop(task);
    drop(idle);
    assert!(lane.borrow().resource_report().cache_bytes > live);
    lane.borrow().poll_retired_fences().expect("advance lane");
    for model in &models {
        model.release_retired().expect("release retired prefixes");
    }
    assert_eq!(lane.borrow().resource_report().cache_bytes, live);
    prefill(&mut active, InputChunk::Tokens(vec![4]));
    assert_eq!(active.position(), 2);
}

#[test]
fn kv_shared_prefill_survives_conflicting_tails_and_publisher_close() {
    use crate::session::PrefixSharing;

    let lane = backend();
    let model = complete(
        BundleLoadTask::new_with_kv_options(
            Rc::clone(&lane),
            Fixture::wide(64).source(),
            options(),
            packed(),
        )
        .expect("load"),
    );
    let shared = || {
        model
            .open_with_prefix_sharing(SessionLimits { max_tokens: 48 }, PrefixSharing::Resident)
            .expect("shared")
    };
    let cache = || lane.borrow().resource_report().cache_bytes;
    let mut publisher = shared();
    let mut peer = shared();
    prefill(&mut publisher, InputChunk::Tokens(vec![2; 35]));
    let bytes = cache();
    let work = publisher.inference_work();
    prefill(&mut peer, InputChunk::Tokens(vec![2; 35]));
    let saved = peer.snapshot().expect("save");
    assert_eq!(peer.inference_work(), work);
    assert_eq!(cache(), bytes);
    prefill(&mut publisher, InputChunk::Tokens(vec![1, 3]));
    prefill(&mut peer, InputChunk::Tokens(vec![4, 5]));
    let divergent = peek(&mut peer);
    publisher.close().expect("close publisher");
    let work = peer.inference_work();
    peer.restore(saved).expect("restore after publisher close");
    assert_eq!(peer.inference_work(), work);
    assert_eq!(cache(), bytes);
    prefill(&mut peer, InputChunk::Tokens(vec![4, 5]));
    close_scores(&divergent, &peek(&mut peer));
    let mut control = open(&model);
    prefill(&mut control, InputChunk::Tokens(vec![2; 35]));
    prefill(&mut control, InputChunk::Tokens(vec![4, 5]));
    close_scores(&peek(&mut control), &divergent);
    drop((peer, control));
    assert_eq!(cache(), 0);
}

#[test]
fn kv_branch_divergence_shares_full_pages_and_survives_source_restore() {
    use super::{Sampling, Stream, token};

    let lane = backend();
    let mut fixture = Fixture::wide(64);
    fixture.config["max_position_embeddings"] = json!(256);
    let mut policy = options();
    policy.max_tokens = 256;
    let model = complete(
        BundleLoadTask::new_with_kv_options(Rc::clone(&lane), fixture.source(), policy, packed())
            .expect("load"),
    );
    let cache = || lane.borrow().resource_report().cache_bytes;
    let replay = |long: bool, suffix: Vec<u32>| {
        let mut fresh = open(&model);
        prefill(&mut fresh, InputChunk::Tokens(vec![1; 31]));
        if long {
            prefill(&mut fresh, InputChunk::Tokens(vec![2; 99]));
        }
        prefill(&mut fresh, InputChunk::Tokens(suffix));
        fresh
    };
    let compare = |branch: &mut Stream, mut fresh: Stream| {
        assert_eq!(peek(branch), peek(&mut fresh));
        assert_eq!(
            token(branch, Sampling::default()),
            token(&mut fresh, Sampling::default())
        );
        assert_eq!(peek(branch), peek(&mut fresh));
    };
    let mut source = open(&model);
    prefill(&mut source, InputChunk::Tokens(vec![1; 31]));
    let saved = source.snapshot().expect("save");
    prefill(&mut source, InputChunk::Tokens(vec![2; 99]));
    let base = cache();
    let mut child = source.fork().expect("branch");
    assert_eq!(cache(), base);
    prefill(&mut source, InputChunk::Tokens(vec![3, 4]));
    let first = cache();
    prefill(&mut child, InputChunk::Tokens(vec![5, 0]));
    let delta = cache() - first;
    // One packed page plus any saved output, not another three pages.
    assert!((8448..8704).contains(&delta));
    compare(&mut source, replay(true, vec![3, 4]));
    source.restore(saved).expect("restore before shared page");
    prefill(&mut source, InputChunk::Tokens(vec![0, 5]));
    compare(&mut source, replay(false, vec![0, 5]));
    source.close().expect("close source");
    compare(&mut child, replay(true, vec![5, 0]));
    drop(child);
    assert_eq!(cache(), 0);
}

#[test]
fn kv_snapshot_rollback_releases_tail_without_replaying() {
    let lane = backend();
    let mut fixture = Fixture::wide(64);
    fixture.config["max_position_embeddings"] = json!(192);
    let mut policy = options();
    policy.max_tokens = 192;
    let model = complete(
        BundleLoadTask::new_with_kv_options(Rc::clone(&lane), fixture.source(), policy, packed())
            .expect("load"),
    );
    let cache = || lane.borrow().resource_report().cache_bytes;
    let mut short = model.open(SessionLimits { max_tokens: 1 }).expect("short");
    let mut session = open(&model);
    assert_eq!(cache(), 0);
    assert!(short.prefill(InputChunk::Tokens(vec![2, 3])).is_err());
    prefill(&mut session, InputChunk::Tokens(vec![2; 64]));
    let prompt = peek(&mut session);
    let id = session.snapshot().expect("checkpoint");
    let first = cache();
    assert!((8448..8704).contains(&first));
    let pass = session.inference_work().forward_passes;
    session.prefill(InputChunk::Tokens(vec![4])).expect("queue");
    pending_until_pass(&mut session, pass + 1);
    session.cancel().expect("cancel");
    close_scores(&prompt, &peek(&mut session));
    prefill(&mut session, InputChunk::Embeddings(vec![vec![0.125; 64]]));
    assert!(cache() >= first + 8448);
    let work = session.inference_work();
    session.restore(id).expect("restore");
    assert_eq!(work, session.inference_work());
    assert_eq!(cache(), first);
    prefill(&mut session, InputChunk::Tokens(vec![5]));
    let mut fresh = open(&model);
    let mut ids = vec![2; 64];
    ids.push(5);
    prefill(&mut fresh, InputChunk::Tokens(ids));
    close_scores(&peek(&mut fresh), &peek(&mut session));
    drop((fresh, session));
    assert_eq!(cache(), 0);
}

#[test]
fn kv_precision_is_independent_of_projection_and_dense_storage() {
    let mixed = [
        ("model.layers.0.self_attn.q_proj.weight", "ternary-v1"),
        ("model.layers.0.self_attn.k_proj.weight", "nf4-v1"),
        ("model.layers.0.self_attn.v_proj.weight", "int8-v1"),
    ];
    for (dtype, schemes) in [
        ("float16", &[][..]),
        ("bfloat16", &[][..]),
        ("float32", &mixed[..]),
    ] {
        let mut fixture = Fixture::wide(128);
        fixture.config["dtype"] = json!(dtype);
        let model = complete(
            BundleLoadTask::new_with_kv_options(
                backend(),
                fixture.safe(schemes),
                options(),
                packed(),
            )
            .expect("load"),
        );
        let mut split = open(&model);
        let mut whole = open(&model);
        prefill(&mut split, InputChunk::Tokens(vec![1, 2]));
        prefill(&mut split, InputChunk::Tokens(vec![4]));
        prefill(&mut whole, InputChunk::Tokens(vec![1, 2, 4]));
        close_scores(&peek(&mut split), &peek(&mut whole));
    }
}

#[test]
fn kv_growth_rejection_preserves_the_previous_page_for_retry() {
    use minifield_backend_cpu::CpuBackend;
    use minifield_engine_api::{
        AllocationClass, CompletionPoll, ExecutorError, ResourceLimits, Shape,
    };
    use std::cell::RefCell;

    let budget = 1 << 20;
    let lane = Rc::new(RefCell::new(CpuBackend::new(
        31,
        ResourceLimits {
            max_total_bytes: budget,
            max_allocation_bytes: budget,
            max_pending_operations: 4096,
        },
    )));
    let mut fixture = Fixture::wide(64);
    fixture.config["max_position_embeddings"] = json!(128);
    let mut policy = options();
    policy.max_tokens = 128;
    let model = complete(
        BundleLoadTask::new_with_kv_options(Rc::clone(&lane), fixture.source(), policy, packed())
            .expect("load"),
    );
    let mut stream = open(&model);
    prefill(&mut stream, InputChunk::Tokens(vec![2; 64]));
    let prior = peek(&mut stream);
    let report = lane.borrow().resource_report();
    let remaining = budget - report.total_owned_bytes().expect("owned");
    let pressure = lane
        .borrow_mut()
        .allocate_f32_classified(
            Shape::new(&[1, (remaining - 4096) / 4]).expect("shape"),
            AllocationClass::Scratch,
        )
        .expect("pressure");
    stream.prefill(InputChunk::Tokens(vec![3])).expect("queue");
    let mut result = stream.poll();
    for _ in 0..16 {
        if !matches!(result, CompletionPoll::Pending) {
            break;
        }
        result = stream.poll();
    }
    assert!(matches!(
        result,
        CompletionPoll::Ready(Err(ExecutorError::ResourceLimit(_)))
    ));
    assert_eq!(stream.position(), 64);
    drop(pressure);
    assert_eq!(
        lane.borrow().resource_report().cache_bytes,
        report.cache_bytes
    );
    close_scores(&peek(&mut stream), &prior);
    prefill(&mut stream, InputChunk::Tokens(vec![3]));
    let mut fresh = open(&model);
    let mut ids = vec![2; 64];
    ids.push(3);
    prefill(&mut fresh, InputChunk::Tokens(ids));
    close_scores(&peek(&mut stream), &peek(&mut fresh));
}

#[test]
fn kv_classifier_reuses_unscored_prefix_and_rejects_incompatible_heads() {
    let bad = BundleLoadTask::new_with_kv_options(
        backend(),
        Fixture::text().source(),
        options(),
        packed(),
    )
    .expect("reader");
    assert!(finish_load(bad).is_err());
    let mut fixture = Fixture::wide(64).classifier();
    fixture.config["max_position_embeddings"] = json!(128);
    let mut policy = options();
    policy.max_tokens = 128;
    let model = complete(
        BundleLoadTask::new_with_kv_options(backend(), fixture.source(), policy, packed())
            .expect("classifier"),
    );
    let mut session = open(&model);
    let classifier = session.classifier_mut().expect("classifier");
    let mut ids = vec![1; 64];
    let base = complete(
        classifier
            .prefill_base(TokenChunk::all(&ids))
            .expect("base"),
    );
    let initial = classifier.resource_report().expect("report").cache_bytes;
    drop(
        classifier
            .classify_tail(&base, TokenChunk::all(&[4]))
            .expect("abandon"),
    );
    classifier.executor().poll_retired().expect("retire");
    assert_eq!(
        classifier.resource_report().expect("report").cache_bytes,
        initial
    );
    let mut cancelled = classifier
        .classify_tail(&base, TokenChunk::all(&[3]))
        .expect("cancelled tail");
    minifield_engine_api::InferenceCompletion::cancel(&mut cancelled).expect("cancel");
    assert_eq!(
        classifier.resource_report().expect("report").cache_bytes,
        initial
    );
    for id in [2, 5] {
        ids.truncate(64);
        ids.push(id);
        let full = complete(classifier.classify(TokenChunk::all(&ids)).expect("full"));
        let cached = complete(
            classifier
                .classify_tail(&base, TokenChunk::all(&[id]))
                .expect("tail"),
        );
        close_scores(&full, &cached);
    }
}
