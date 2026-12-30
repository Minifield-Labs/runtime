//! Executor scalar probability regressions.

use super::scoring::{candidate_score_transport, token_log_probability};
use super::{
    CompletionPoll, ForwardOutput, InferenceCompletion, LayerCache, Rc, SequenceExecutionLimits,
    SequenceExecutionOptions, SequenceExecutor, SequenceOutput, SequencePrefix, TokenChunk,
    TokenExecutor, WeightFormat,
};
use crate::{
    LoaderLimits, LoaderPoll, ModelLoadRequest, ModelWeightLoadTask, ModelWeightPlan,
    parse_sequence_config,
};
use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{MemoryAssetProvider, ResourceLimits};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

mod block_attention;
mod cow;
mod decode_rows;

#[test]
fn token_log_probability_keeps_normalization_when_equal_finite_logits_are_large() {
    let large = f32::from_bits(0x62b5_02e8);
    let logits = [large, large, large, large];
    let expected = -(4.0_f64).ln();
    let actual = match token_log_probability(&logits, 0) {
        Ok(value) => value,
        Err(error) => panic!("finite logits unexpectedly failed: {error:?}"),
    };
    assert!((actual - expected).abs() <= f64::EPSILON);
    let normal = match token_log_probability(&[0.0, 1.0], 1) {
        Ok(value) => value,
        Err(error) => panic!("normal logits unexpectedly failed: {error:?}"),
    };
    assert!((normal - (1.0_f64 - (1.0_f64.exp() + 1.0).ln())).abs() <= f64::EPSILON);
}

#[test]
fn candidate_score_transport_rejects_nonfinite_or_unrepresentable_f64() {
    match candidate_score_transport(-1.25) {
        Ok(value) => assert!((value + 1.25).abs() <= f32::EPSILON),
        Err(error) => panic!("finite transport unexpectedly failed: {error:?}"),
    }
    assert!(candidate_score_transport(f64::INFINITY).is_err());
    assert!(candidate_score_transport(f64::NEG_INFINITY).is_err());
    assert!(candidate_score_transport(f64::MAX).is_err());
    assert!(candidate_score_transport(-f64::MAX).is_err());
}

#[allow(clippy::cast_precision_loss)]
fn matrix(i: usize, scale: f32) -> f32 {
    (((i * 7 + 3) % 13) as f32 - 6.0) * scale
}

fn embeddings(ids: &[u32]) -> Vec<f32> {
    ids.iter()
        .flat_map(|&id| (0..16).map(move |j| matrix(id as usize * 16 + j, 0.1)))
        .collect()
}

// Same three-layer hybrid and numerical operands for both token and continuous passes.
pub(super) fn hybrid(window: u32) -> SequenceExecutor<CpuBackend> {
    with_stack(window, 1)
}

fn with_stack(window: u32, repeats: usize) -> SequenceExecutor<CpuBackend> {
    configured(window, repeats, 64, 3, 4)
}

fn configured(
    window: u32,
    repeats: usize,
    capacity: u64,
    conv_width: u32,
    heads: u32,
) -> SequenceExecutor<CpuBackend> {
    configured_with_limits(window, repeats, capacity, conv_width, heads, RESOURCES)
}

const RESOURCES: ResourceLimits = ResourceLimits {
    max_allocation_bytes: 16 << 20,
    max_total_bytes: 64 << 20,
    max_pending_operations: 16,
};

fn configured_with_limits(
    window: u32,
    repeats: usize,
    capacity: u64,
    conv_width: u32,
    heads: u32,
    resources: ResourceLimits,
) -> SequenceExecutor<CpuBackend> {
    build_stack(
        window,
        3 * repeats,
        capacity,
        (conv_width, heads, 4),
        resources,
        crate::KvOptions::default(),
    )
}

pub(super) fn stack(
    window: u32,
    repeats: usize,
    dim: u32,
    capacity: u64,
    kv: crate::KvOptions,
) -> SequenceExecutor<CpuBackend> {
    build_stack(window, 3 * repeats, capacity, (3, 4, dim), RESOURCES, kv)
}

pub(super) fn conv_only() -> SequenceExecutor<CpuBackend> {
    build_stack(3, 1, 64, (3, 4, 4), RESOURCES, crate::KvOptions::default())
}

fn build_stack(
    window: u32,
    layers: usize,
    capacity: u64,
    (conv_width, heads, dim): (u32, u32, u32),
    resources: ResourceLimits,
    kv: crate::KvOptions,
) -> SequenceExecutor<CpuBackend> {
    let kinds: Vec<_> = ["short_conv", "full_attention", "sliding_attention"]
        .into_iter()
        .cycle()
        .take(layers)
        .collect();
    let config = serde_json::to_vec(&serde_json::json!({
        "hidden_size":16, "intermediate_size":32, "block_auto_adjust_ff_dim":false,
        "vocab_size":64, "tie_word_embeddings":true, "num_attention_heads":heads,
        "num_key_value_heads":2, "head_dim":dim, "conv_width":conv_width,
        "sliding_window":window, "rope_theta":1_000_000.0, "rope_dim":2,
        "sliding_rope_theta":10000.0, "sliding_rope_dim":4, "norm_eps":0.00001,
        "norm_style":"sandwich_norm", "attention_gate":true, "qk_norm":true,
        "num_hidden_layers":kinds.len(), "layer_types":kinds,
        "max_position_embeddings":capacity, "dtype":"float32"
    }))
    .expect("configuration");
    load_stack(
        CpuBackend::new(1, resources),
        config,
        capacity,
        kv,
        Asset::Dense,
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Asset {
    Dense,
    Signed,
    Overflow,
}

fn load_stack<B: minifield_engine_api::InferenceOps>(
    mut backend: B,
    config: Vec<u8>,
    capacity: u64,
    kv: crate::KvOptions,
    asset: Asset,
) -> SequenceExecutor<B> {
    let plan = ModelWeightPlan::from_config_with_quantization(
        parse_sequence_config(&config).expect("hybrid"),
        if asset == Asset::Signed {
            WeightFormat::Int8V1
        } else {
            WeightFormat::Dense
        },
        &HashMap::new(),
    )
    .expect("plan");
    let bytes = stack_asset(&plan, asset);
    let size = bytes.len() as u64;
    let limits = LoaderLimits {
        max_asset_bytes: size,
        max_header_bytes: size,
        max_source_tensor_bytes: size,
        max_retained_host_bytes: size * 8,
        max_tensor_name_bytes: 1024,
        max_tensors: 256,
        max_rank: 4,
    };
    let hash = Sha256::digest(&config).into();
    let request = ModelLoadRequest::discover(
        config,
        hash,
        &bytes,
        Sha256::digest(&bytes).into(),
        limits,
        None,
    )
    .expect("request");
    let mut loader = ModelWeightLoadTask::begin(request).expect("begin");
    let mut source = MemoryAssetProvider::new(bytes, size);
    let start = std::time::Instant::now();
    while start.elapsed() < std::time::Duration::from_secs(60) {
        if let LoaderPoll::Ready(result) = loader.poll_step(&mut source, &mut backend) {
            return SequenceExecutor::new_with_kv_options(
                backend,
                result.expect("loaded"),
                SequenceExecutionLimits {
                    max_logical_tokens: capacity,
                },
                SequenceExecutionOptions::default(),
                kv,
            )
            .expect("executor");
        }
    }
    panic!("loader did not complete")
}

#[test]
fn kv_unit_window_keeps_the_current_row_through_wrap_and_restore() {
    let options = crate::KvOptions {
        precision: crate::KvPrecision::Int8G64,
        ..crate::KvOptions::default()
    };
    let exec = stack(1, 1, 64, 144, options);
    let ids: Vec<_> = (0..130).map(|i| i % 17).collect();
    let first = run(&exec, None, &ids[..64]).prefix.expect("checkpoint");
    let other = stack(1, 1, 64, 144, options);
    assert!(other.restore_state(&first).is_err());
    let tail = run(&exec, Some(&first), &ids[64..]);
    close(&tail.hidden, &run(&exec, None, &ids).hidden[64 * 16..]);
    let restored = exec.restore_state(&first).expect("restore at wrap");
    let divergent = run(&exec, Some(&restored), &[9]);
    let mut alternate = ids[..64].to_vec();
    alternate.push(9);
    close(
        &divergent.hidden,
        &run(&exec, None, &alternate).hidden[64 * 16..],
    );
}

#[test]
fn kv_hybrid_wrap_fork_and_masked_decode_are_independent() {
    use crate::{KvOptions, KvPrecision};
    let mut exec = stack(
        5,
        2,
        64,
        192,
        KvOptions {
            precision: KvPrecision::Int8G64,
            ..KvOptions::default()
        },
    );
    let ids: Vec<_> = (0..143).map(|i| i % 61).collect();
    let base = ready(exec.prefill(TokenChunk::all(&ids[..63])).expect("base"));
    let shared = exec.resource_report().expect("base memory").cache_bytes;
    let fork = ready(exec.fork(&base).expect("fork"));
    let before = exec.resource_report().expect("fork memory").cache_bytes;
    assert_eq!(before, shared);
    let first = ready(
        exec.append_known_masked(&base, TokenChunk::all(&[3]), Rc::from([1 << 5]))
            .expect("append"),
    );
    assert_eq!(exec.sampled_token(&first).expect("sample"), Some(5));
    assert!(exec.resource_report().expect("memory").cache_bytes < before + 8192);
    let next = ready(exec.append_argmax(first).expect("greedy"));
    assert_eq!(&next.token_history()[63..], &[3, 5]);
    let branched = run(&exec, Some(&base), &ids[63..]);
    let fresh = run(&exec, None, &ids);
    close(&fresh.hidden[63 * 16..], &branched.hidden);
    let independent = run(&exec, Some(&fork), &ids[63..]);
    close(&branched.hidden, &independent.hidden);
    for polls in [1, 2] {
        let mut task = exec
            .append_known(&base, TokenChunk::all(&[7]))
            .expect("pending");
        for _ in 0..polls {
            assert!(matches!(task.poll_step(), CompletionPoll::Pending));
        }
        task.cancel().expect("cancel");
        exec.poll_retired().expect("retire");
        let restored = exec.restore_state(&base).expect("restore");
        close(
            &run(&exec, Some(&restored), &[3]).hidden,
            &run(&exec, Some(&fork), &[3]).hidden,
        );
    }
    exec.advance_backend_generation().expect("reload");
    assert!(exec.restore_state(&base).is_err());
}

fn stack_asset(plan: &ModelWeightPlan, asset: Asset) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    if asset == Asset::Signed {
        header.insert(
            "__metadata__".into(),
            serde_json::json!({"format":"minifield.int8.v1"}),
        );
    }
    let mut data = Vec::new();
    for item in &plan.generic_plan().requirements {
        if item.tied_to_role.is_some() {
            continue;
        }
        let shape = item.source_shape;
        let dimensions: Vec<_> = (0..shape.rank())
            .map(|axis| shape.dim(usize::from(axis)).expect("dimension"))
            .collect();
        let begin = data.len();
        let count = usize::try_from(shape.element_count().expect("elements")).expect("count");
        let stream = item.role.rsplit_once('.').map(|(_, suffix)| suffix);
        let dtype = if stream == Some("codes") {
            for i in 0..count {
                let code = i8::try_from((i * 7 + 3) % 13).expect("small code") - 6;
                data.extend(code.to_le_bytes());
            }
            "U8"
        } else if stream == Some("scales") {
            for i in 0..count {
                data.extend([0x2000_u16, 0x2400, 0x2600][i % 3].to_le_bytes());
            }
            "F16"
        } else {
            for i in 0..count {
                let value = if item.tensor_name.contains("norm") {
                    1.0
                } else if asset == Asset::Overflow {
                    decode_rows::overflow_value(&item.tensor_name, i)
                } else if item.tensor_name.ends_with("conv.conv.weight") {
                    0.2
                } else {
                    matrix(
                        i,
                        if item.role == "token_embedding" {
                            0.1
                        } else {
                            0.05
                        },
                    )
                };
                data.extend(value.to_le_bytes());
            }
            "F32"
        };
        header.insert(
            item.tensor_name.clone(),
            serde_json::json!({
                "dtype":dtype,"shape":dimensions,"data_offsets":[begin,data.len()]
            }),
        );
    }
    let header = serde_json::to_vec(&header).expect("header");
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(data);
    bytes
}

pub(super) fn ready<C: InferenceCompletion>(mut task: C) -> C::Output {
    for _ in 0..100 {
        if let CompletionPoll::Ready(result) = task.poll_step() {
            assert!(matches!(
                task.poll_step(),
                CompletionPoll::Ready(Err(minifield_engine_api::ExecutorError::CompletionConsumed))
            ));
            return result.expect("completion");
        }
    }
    panic!("task did not complete")
}

fn close(want: &[f32], got: &[f32]) {
    assert_eq!(want.len(), got.len());
    for (i, (&a, &b)) in want.iter().zip(got).enumerate() {
        assert!((a - b).abs() <= 1e-5, "row mismatch at {i}: {a} vs {b}");
    }
}

fn run(
    exec: &SequenceExecutor<CpuBackend>,
    prefix: Option<&SequencePrefix<CpuBackend>>,
    ids: &[u32],
) -> ForwardOutput<CpuBackend> {
    ready(
        exec.forward_tokens(prefix, ids.to_vec(), SequenceOutput::Hidden)
            .expect("forward"),
    )
}

#[test]
fn scored_forward_prefixes_resume_the_same_greedy_decode_as_prefill() {
    // Embeddings repeat every 13 IDs, so the score maximum also tests tie breaking.
    let mut exec = hybrid(2);
    let ids = [1, 5, 12, 3];
    let hidden = run(&exec, None, &ids).prefix.expect("hidden prefix");
    assert_eq!(exec.sampled_token(&hidden).expect("no sample"), None);
    let base = ready(exec.prefill(TokenChunk::all(&ids)).expect("prefill"));
    let winner = exec.sampled_token(&base).expect("sample").expect("winner");
    let expected = ready(exec.append_argmax(base).expect("greedy append"));
    let logits = ready(exec.next_logits(&expected).expect("continued logits"));
    for mode in [SequenceOutput::Scores, SequenceOutput::ScoresAndHidden] {
        let output = ready(
            exec.forward_tokens(None, ids.to_vec(), mode)
                .expect("forward"),
        );
        let prefix = output.prefix.expect("scored prefix");
        assert_eq!(exec.sampled_token(&prefix).expect("sample"), Some(winner));
        let next = ready(exec.append_argmax(prefix).expect("resume greedy append"));
        assert_eq!(next.token_history(), expected.token_history());
        close(&logits, &ready(exec.next_logits(&next).expect("logits")));
    }
}

#[test]
fn hybrid_cached_matches_stateless_forward_and_snapshot_rollback() {
    let exec = hybrid(2);
    let branch = exec.fork_view();
    let want = run(&exec, None, &[1, 5, 12, 3]);
    assert!(want.scores.is_empty());
    assert_eq!(want.hidden.len(), 64);
    let work = exec.inference_work();
    assert_eq!(work.forward_passes, 1);
    // T=4, gate width 4. Full attention sees 1+2+3+4 keys and sliding
    // attention sees 1+2+2+2. Hidden-only requests execute three full FFNs.
    assert_eq!(
        work.estimated_flops,
        8 * 4 * 16 * 16
            + 2 * 4 * 16 * 3
            + 2 * (4 * 4 * 16 * (16 + 8) + 2 * 4 * 16 * 4)
            + 4 * 16 * (10 + 7)
            + 3 * 6 * 4 * 16 * 32
    );
    let first = run(&branch, None, &[1, 5]);
    let snap = exec
        .snapshot_state(first.prefix.as_ref().expect("prefix"))
        .expect("snapshot");
    let second = run(&branch, Some(&snap), &[12]);
    let last = run(&branch, second.prefix.as_ref(), &[3]);
    let mut got = first.hidden;
    got.extend(second.hidden);
    got.extend(last.hidden);
    close(&want.hidden, &got);
    let diverged = run(&exec, Some(&snap), &[9, 10, 11]);
    assert_eq!(
        diverged.prefix.expect("divergent prefix").logical_length(),
        5
    );
    for _ in 0..2 {
        let restored = exec.restore_state(&snap).expect("restore");
        assert_eq!(restored.logical_length(), 2);
        assert!(Rc::ptr_eq(&snap.storage, &restored.storage));
        let replay = ready(
            exec.forward_embeddings(
                Some(&restored),
                embeddings(&[12, 3]),
                SequenceOutput::ScoresAndHidden,
            )
            .expect("tail"),
        );
        close(&want.hidden[32..], &replay.hidden);
        assert_eq!(replay.scores.len(), 64);
        let scores = ready(
            branch
                .forward_tokens(Some(&snap), vec![12, 3], SequenceOutput::Scores)
                .expect("scores"),
        );
        assert!(scores.hidden.is_empty());
        close(&scores.scores, &replay.scores);
        let mixed = replay.prefix.expect("mixed");
        assert_eq!(mixed.logical_length(), 4);
        assert_eq!(mixed.token_history(), &[1, 5]);
        assert!(exec.prefix_tokens(&mixed).is_err());
        let mut view = branch.fork_view();
        let fork = ready(view.fork(&mixed).expect("fork"));
        assert!(Rc::ptr_eq(&mixed.storage, &fork.storage));
        let tail = run(&view, Some(&fork), &[5]);
        close(
            &run(&exec, None, &[1, 5, 12, 3, 5]).hidden[64..],
            &tail.hidden,
        );
        assert_eq!(tail.prefix.expect("mixed").token_history(), &[1, 5, 5]);
    }
}

#[test]
fn rolling_cache_keeps_only_active_rows_and_absolute_positions() {
    let ids: Vec<u32> = (1..=19).collect();
    for window in [1, 2, 3] {
        let exec = hybrid(window);
        let want = run(&exec, None, &ids);
        for chunk in [1, 2, 7] {
            let mut prefix = None;
            let mut got = Vec::new();
            for part in ids.chunks(chunk) {
                let output = run(&exec, prefix.as_ref(), part);
                got.extend(output.hidden);
                let state = output.prefix.expect("causal");
                let length = state.logical_length();
                assert_eq!(length, (got.len() / 16) as u64);
                cow::assert_layout(&state, 64, window);
                prefix = Some(state);
            }
            close(&want.hidden, &got);
        }
    }
}

#[test]
fn complete_segments_are_bidirectional_and_isolated() {
    let exec = hybrid(2);
    let encode = |ids: &[u32], segments| {
        let result = ready(
            exec.encode_embeddings(embeddings(ids), segments)
                .expect("encode"),
        );
        assert!(result.prefix.is_none() && result.scores.is_empty());
        result.hidden
    };
    let packed = encode(&[1, 5, 12, 3, 9], vec![3, 2]);
    close(&packed[..48], &encode(&[1, 5, 12], vec![3]));
    close(&packed[48..], &encode(&[3, 9], vec![2]));
    let changed = encode(&[1, 7, 12, 3, 9], vec![3, 2]);
    close(&packed[48..], &changed[48..]);
    assert!(
        packed[..16]
            .iter()
            .zip(&changed)
            .any(|(a, b)| (a - b).abs() > 1e-5)
    );
    for segments in [vec![0, 2], vec![1], vec![1, 2]] {
        assert!(
            exec.encode_embeddings(embeddings(&[1, 2]), segments)
                .is_err()
        );
    }
}

#[test]
fn forward_abandonment_and_foreign_or_stale_state_never_publish() {
    let mut exec = hybrid(2);
    let source = run(&exec, None, &[1, 5]).prefix.expect("source");
    assert!(hybrid(2).restore_state(&source).is_err());
    let restricted = exec.limited_view(2).expect("restricted view");
    assert!(restricted.restore_state(&source).is_err());
    let small = run(&restricted, None, &[1, 5])
        .prefix
        .expect("restricted source");
    assert!(
        restricted
            .forward_tokens(Some(&small), vec![12], SequenceOutput::Hidden)
            .is_err()
    );
    assert!(exec.restore_state(&small).is_err());
    let start = || {
        exec.forward_tokens(Some(&source), vec![12, 3], SequenceOutput::ScoresAndHidden)
            .expect("forward")
    };
    let want = ready(start());
    for polls in 0..=3 {
        let mut cancelled = start();
        for _ in 0..polls {
            assert!(matches!(cancelled.poll_step(), CompletionPoll::Pending));
        }
        cancelled.cancel().expect("cancel");
        assert!(matches!(
            cancelled.poll_step(),
            CompletionPoll::Ready(Err(_))
        ));
        let mut dropped = start();
        for _ in 0..polls {
            assert!(matches!(dropped.poll_step(), CompletionPoll::Pending));
        }
        drop(dropped);
        exec.poll_retired().expect("retire");
        let replay = ready(start());
        close(&want.hidden, &replay.hidden);
        close(&want.scores, &replay.scores);
        assert_eq!(source.logical_length(), 2);
    }
    let mut stale = start();
    assert!(matches!(stale.poll_step(), CompletionPoll::Pending));
    exec.advance_backend_generation().expect("advance");
    assert!(exec.snapshot_state(&source).is_err());
    assert!(exec.restore_state(&source).is_err());
    assert!(matches!(stale.poll_step(), CompletionPoll::Ready(Err(_))));
}

#[test]
fn sliced_forward_is_atomic_and_counts_one_pass_at_the_last_slice() {
    let exec = with_stack(3, 2);
    let first = run(&exec, None, &[1, 5]).prefix.expect("source");
    let expected = run(&exec, None, &[1, 5, 12, 3]);
    let before = exec.inference_work();
    let mut task = exec
        .forward_embeddings(Some(&first), embeddings(&[12, 3]), SequenceOutput::Hidden)
        .expect("append");
    assert!(matches!(task.poll_step(), CompletionPoll::Pending));
    assert_eq!(
        exec.resource_report()
            .expect("first slice")
            .pending_operations,
        1
    );
    task.cancel().expect("cancel");
    assert_eq!(first.logical_length(), 2);
    assert_eq!(
        exec.resource_report()
            .expect("cancelled")
            .pending_operations,
        0
    );
    let replay = run(&exec, Some(&first), &[12, 3]);
    close(&expected.hidden[32..], &replay.hidden);
    assert_eq!(exec.inference_work().since(before).forward_passes, 1);
}
