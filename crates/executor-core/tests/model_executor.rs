#![allow(clippy::expect_used)]

use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    rc::Rc,
};

use minifield_backend_cpu::{CpuBackend, CpuBuffer, CpuCompletion};
use minifield_engine_api::{
    BackendCapabilities, BackendIdentity, BackendLease, CompletionPoll, ExecutorError,
    FenceRetirement, GatedShortConvSpec, GqaSpec, InferenceCompletion, InferenceOps,
    MemoryAssetProvider, MemoryAssetRead, OperationKind, OperationSet, PackedHeadSpec, RectCopy2d,
    ResourceLimits, ResourceReport, Result, RetirementRejection, RotarySpec, Shape,
    TokenChoiceExecutor, TokenChunk, TokenExecutor, TokenId, TokenIds,
};
use minifield_executor_core::{
    LayerWeightRole, LoaderLimits, LoaderPoll, ModelLoadRequest, ModelTypedWeights,
    ModelWeightLoadTask, ModelWeightPlan, ModelWeightRole, SequenceExecutionLimits,
    SequenceExecutionOptions, SequenceExecutor, SequenceLut2Mode, SequenceOutput, StorageDType,
    WeightFormat, parse_sequence_config,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

#[path = "model_executor/blocks.rs"]
mod blocks;
#[path = "model_executor/composed.rs"]
mod composed;
#[path = "model_executor/verification.rs"]
mod verification;

const CONFIG: &[u8] = include_bytes!("fixtures/synthetic-hybrid-001-config.json");
const WEIGHTS: &[u8] = include_bytes!("fixtures/synthetic-hybrid-001-weights.safetensors");
const BASE: [u32; 8] = [1, 3, 7, 11, 6, 14, 2, 5];

fn digest(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn loader_limits(bytes: usize) -> LoaderLimits {
    let bytes = u64::try_from(bytes).expect("asset size");
    LoaderLimits {
        max_asset_bytes: bytes,
        max_header_bytes: 1 << 20,
        max_source_tensor_bytes: bytes,
        max_retained_host_bytes: bytes.checked_mul(2).expect("host limit"),
        max_tensor_name_bytes: 1024,
        max_tensors: 1024,
        max_rank: 4,
    }
}

fn backend() -> CpuBackend {
    CpuBackend::new(
        0xE0_2C,
        ResourceLimits {
            max_allocation_bytes: 128 * 1024 * 1024,
            max_total_bytes: 512 * 1024 * 1024,
            max_pending_operations: 256,
        },
    )
}

fn load_with_backend<B: InferenceOps<Buffer = CpuBuffer>>(
    config: &[u8],
    weights: Vec<u8>,
    backend: B,
    limits: SequenceExecutionLimits,
) -> SequenceExecutor<B> {
    let (backend, weights) = load_weights(config, weights, backend);
    if weights.classes().is_some() {
        return SequenceExecutor::new_shared(
            Rc::new(RefCell::new(backend)),
            weights,
            limits,
            SequenceExecutionOptions::default(),
        )
        .expect("classifier view");
    }
    SequenceExecutor::new(backend, weights, limits).expect("executor")
}

fn load_weights<B: InferenceOps<Buffer = CpuBuffer>>(
    config: &[u8],
    weights: Vec<u8>,
    mut backend: B,
) -> (B, ModelTypedWeights<CpuBuffer>) {
    let config_hash = digest(config);
    let asset_hash = digest(&weights);
    let request = ModelLoadRequest::discover(
        config.to_vec(),
        config_hash,
        &weights,
        asset_hash,
        loader_limits(weights.len()),
        None,
    )
    .expect("checked request");
    let mut task: ModelWeightLoadTask<MemoryAssetRead, B::Fence, CpuBuffer> =
        ModelWeightLoadTask::begin(request).expect("load task");
    let mut provider = MemoryAssetProvider::new(weights, 128 * 1024 * 1024);
    let weights = loop {
        match task.poll_step(&mut provider, &mut backend) {
            LoaderPoll::Pending => {}
            LoaderPoll::Ready(Ok(weights)) => break weights,
            LoaderPoll::Ready(Err(error)) => panic!("loader error: {error:?}"),
        }
    };
    assert_eq!(weights.inner().config_sha256(), config_hash);
    assert_eq!(weights.inner().asset_sha256(), asset_hash);
    (backend, weights)
}

fn load(config: &[u8], weights: Vec<u8>) -> SequenceExecutor<CpuBackend> {
    load_with_backend(
        config,
        weights,
        backend(),
        SequenceExecutionLimits {
            max_logical_tokens: 64,
        },
    )
}

#[test]
fn discovered_headers_preserve_identity_inventory_and_upload_admission() {
    use minifield_executor_core::LoaderStage;
    let config = CONFIG;
    let original = WEIGHTS;
    for (change_header, discover_changed, expected_stage) in [
        (true, false, LoaderStage::Inventory),
        (true, true, LoaderStage::Inventory),
        (false, false, LoaderStage::Identity),
    ] {
        let mut supplied = original.to_vec();
        if change_header {
            supplied[10] = b'X'; // Rename the first tensor, preserving header length and layout.
        } else {
            let last_value = supplied.len() - 4;
            supplied[last_value] ^= 1; // Change one finite f32 without changing the header.
        }
        let admitted = if discover_changed {
            supplied.as_slice()
        } else {
            original
        };
        let request = ModelLoadRequest::discover(
            config.to_vec(),
            digest(config),
            admitted,
            digest(admitted),
            loader_limits(admitted.len()),
            None,
        )
        .expect("discovery");
        let mut task = ModelWeightLoadTask::begin(request).expect("load task");
        let mut provider = MemoryAssetProvider::new(supplied, original.len() as u64);
        let mut cpu = backend();
        let error = (0..1000)
            .find_map(|_| match task.poll_step(&mut provider, &mut cpu) {
                LoaderPoll::Pending => None,
                LoaderPoll::Ready(result) => Some(result.expect_err("changed bytes must reject")),
            })
            .expect("bounded loader completion");
        assert_eq!(error.stage, expected_stage);
        if change_header && !discover_changed {
            assert_eq!(
                error.cause,
                ExecutorError::InvalidArgument(
                    "asset header differs from discovered representation"
                )
            );
        }
        assert_eq!(cpu.resource_report().resident_weight_bytes, 0);
    }
    let request = ModelLoadRequest::discover(
        config.to_vec(),
        [0; 32],
        original,
        digest(original),
        loader_limits(original.len()),
        None,
    )
    .expect("discovery");
    let result =
        ModelWeightLoadTask::<MemoryAssetRead, CpuCompletion<()>, CpuBuffer>::begin(request);
    assert!(matches!(result, Err(error) if error.stage == LoaderStage::Identity));
}

#[test]
fn discovery_uses_bounded_header_validation_before_metadata_routing() {
    let config = CONFIG;
    for header in [
        r#"{"__metadata__":{"format":"pt","format":"minifield.nf4.v1"}}"#,
        r#"{"__metadata__":{"format":3}}"#,
        r#"{"__metadata__":{"format":"minifield.unknown.v1"}}"#,
        r#"{"__metadata__":{"tensor_quantization":"[]"}}"#,
        r#"{"a":{"dtype":"F32","shape":[0],"data_offsets":[0,0]},"a":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}}"#,
    ] {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        let mut limits = loader_limits(bytes.len());
        limits.max_retained_host_bytes = 1 << 20;
        assert!(
            ModelLoadRequest::discover(
                config.to_vec(),
                digest(config),
                &bytes,
                digest(&bytes),
                limits,
                None
            )
            .is_err(),
            "{header}"
        );
    }
    let bytes = WEIGHTS;
    let mut limits = loader_limits(bytes.len());
    limits.max_header_bytes = 1;
    assert!(matches!(
        ModelLoadRequest::discover(
            config.to_vec(),
            digest(config),
            bytes,
            digest(bytes),
            limits,
            None
        ),
        Err(ExecutorError::ResourceLimit(_))
    ));
}

fn ready<T, C: InferenceCompletion<Output = T>>(completion: &mut C) -> T {
    for _ in 0..10_000 {
        match completion.poll_step() {
            CompletionPoll::Pending => {}
            CompletionPoll::Ready(Ok(value)) => return value,
            CompletionPoll::Ready(Err(error)) => panic!("completion error: {error:?}"),
        }
    }
    panic!("completion did not become ready")
}

fn assert_identical(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(a.is_finite() && b.is_finite(), "non-finite row at {index}");
        assert_eq!(a.to_bits(), b.to_bits(), "index {index}: {a} != {b}");
    }
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let tolerance = 2.0e-6_f32 + 3.0e-5_f32 * expected.abs();
        assert!(
            (actual - expected).abs() <= tolerance,
            "index {index}: {actual} != {expected}"
        );
    }
}

// Scalar reference for the two tiny fixtures below. Decode the actual F32 payload and
// evaluate rows directly, without the model planner, cache or backend primitives.
type Dense = HashMap<String, Vec<f32>>;

fn dense_weights(bytes: &[u8]) -> Dense {
    let length = u64::from_le_bytes(bytes[..8].try_into().expect("length"));
    let (header, payload) = bytes[8..].split_at(usize::try_from(length).expect("header size"));
    let tensors: serde_json::Map<String, Value> = serde_json::from_slice(header).expect("header");
    tensors
        .into_iter()
        .filter(|(name, _)| name != "__metadata__")
        .map(|(name, tensor)| {
            assert_eq!(tensor["dtype"], "F32");
            let offset = |index: usize| {
                usize::try_from(tensor["data_offsets"][index].as_u64().expect("offset"))
                    .expect("offset")
            };
            let values = payload[offset(0)..offset(1)]
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().expect("F32")))
                .collect();
            (name, values)
        })
        .collect()
}

fn embeddings(weights: &Dense, ids: &[u32], width: usize) -> Vec<f32> {
    let table = &weights["model.embed_tokens.weight"];
    ids.iter()
        .flat_map(|&id| {
            let start = usize::try_from(id).expect("index") * width;
            table[start..start + width].iter().copied()
        })
        .collect()
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn project(matrix: &[f32], input: &[f32]) -> Vec<f32> {
    matrix
        .chunks_exact(input.len())
        .map(|row| dot(row, input))
        .collect()
}

fn normalize(x: &[f32], scale: &[f32], epsilon: f32) -> Vec<f32> {
    assert_eq!(scale.len(), x.len());
    let width = f32::from(u16::try_from(x.len()).expect("tiny row"));
    let factor = (dot(x, x) / width + epsilon).sqrt().recip();
    x.iter().zip(scale).map(|(v, w)| v * factor * w).collect()
}

fn residual(x: &[f32], branch: Vec<f32>, post: Option<&[f32]>, epsilon: f32) -> Vec<f32> {
    let branch = match post {
        Some(scale) => normalize(&branch, scale, epsilon),
        None => branch,
    };
    assert_eq!(x.len(), branch.len());
    x.iter().zip(branch).map(|(a, b)| a + b).collect()
}

fn feed_forward(weights: &Dense, layer: usize, x: &[f32], epsilon: f32) -> Vec<f32> {
    let prefix = format!("model.layers.{layer}");
    let input = normalize(x, &weights[&format!("{prefix}.ffn_norm.weight")], epsilon);
    let matrix = |index| &weights[&format!("{prefix}.feed_forward.w{index}.weight")];
    let gate = project(matrix(1), &input);
    let up = project(matrix(3), &input);
    let product: Vec<_> = gate
        .into_iter()
        .zip(up)
        .map(|(g, u)| g * (1.0 + (-g).exp()).recip() * u)
        .collect();
    let post = weights
        .get(&format!("{prefix}.post_ffn_norm.weight"))
        .map(Vec::as_slice);
    let mut branch = project(matrix(2), &product);
    if weights.contains_key(&format!("{prefix}.feed_forward.router.weight")) {
        composed::routed(&input, &mut branch);
    }
    residual(x, branch, post, epsilon)
}

fn rotate_heads(
    row: &mut [f32],
    dim: usize,
    position: usize,
    (frequencies, stride): (&[f32], usize),
    scale: Option<&[f32]>,
    epsilon: f32,
) {
    let time = f32::from(u16::try_from(position).expect("tiny position"));
    for head in row.chunks_exact_mut(dim) {
        if let Some(scale) = scale {
            let normalized = normalize(head, scale, epsilon);
            head.copy_from_slice(&normalized);
        }
        for (i, frequency) in frequencies.iter().enumerate() {
            let (sin, cos) = (time * frequency).sin_cos();
            let (left, right) = (head[i], head[i + stride]);
            head[i] = left * cos - right * sin;
            head[i + stride] = right * cos + left * sin;
        }
    }
}

fn attention_rows(
    weights: &Dense,
    layer: usize,
    input: &[Vec<f32>],
    dim: usize,
    frequencies: (&[f32], usize),
    window: usize,
    epsilon: f32,
) -> Vec<f32> {
    let prefix = format!("model.layers.{layer}");
    let name = |role: &str| format!("{prefix}.self_attn.{role}.weight");
    let mut keys = Vec::new();
    let mut values = Vec::new();
    let mut hidden = Vec::new();
    let scale = f32::from(u16::try_from(dim).expect("head dimension"))
        .sqrt()
        .recip();
    let operator = &weights[&format!("{prefix}.operator_norm.weight")];
    let post = weights
        .get(&format!("{prefix}.post_operator_norm.weight"))
        .map(Vec::as_slice);
    let query_scale = weights.get(&name("q_layernorm")).map(Vec::as_slice);
    let key_scale = weights.get(&name("k_layernorm")).map(Vec::as_slice);
    let queries = &weights[&name("q_proj")];
    let key_matrix = &weights[&name("k_proj")];
    let value_matrix = &weights[&name("v_proj")];
    let gate_matrix = weights.get(&name("gate_proj"));
    let output = &weights[&name("out_proj")];
    for (time, x) in input.iter().enumerate() {
        let normalized = normalize(x, operator, epsilon);
        let mut query = project(queries, &normalized);
        let mut key = project(key_matrix, &normalized);
        rotate_heads(&mut query, dim, time, frequencies, query_scale, epsilon);
        rotate_heads(&mut key, dim, time, frequencies, key_scale, epsilon);
        let group = query.len() / key.len();
        keys.push(key);
        values.push(project(value_matrix, &normalized));
        let gates = gate_matrix.map(|matrix| project(matrix, &normalized));
        let mut joined = Vec::with_capacity(query.len());
        let first = (time + 1).saturating_sub(window);
        for (head, q) in query.chunks_exact(dim).enumerate() {
            let start = (head / group) * dim;
            let scores: Vec<_> = keys[first..]
                .iter()
                .map(|k| dot(q, &k[start..start + dim]) * scale)
                .collect();
            let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exp: Vec<_> = scores.into_iter().map(|v| (v - peak).exp()).collect();
            let sum: f32 = exp.iter().sum();
            for column in start..start + dim {
                let gate = gates.as_ref().map_or(1.0, |g| {
                    let i = if g.len() == query.len() {
                        joined.len()
                    } else {
                        head
                    };
                    (1.0 + (-g[i]).exp()).recip()
                });
                let mixed: f32 = values[first..]
                    .iter()
                    .zip(&exp)
                    .map(|(v, p)| v[column] * (p / sum))
                    .sum();
                joined.push(mixed * gate);
            }
        }
        let branch = project(output, &joined);
        let x = residual(x, branch, post, epsilon);
        let x = feed_forward(weights, layer, &x, epsilon);
        hidden.extend(normalize(
            &x,
            &weights["model.embedding_norm.weight"],
            0.000_01,
        ));
    }
    hidden
}

fn hybrid_reference(weights: &Dense, ids: &[u32]) -> Vec<f32> {
    const EPS: f32 = 0.000_01;
    let mut conv_rows = Vec::new();
    let mut activations = vec![[0.0_f32; 16]; 2];
    for (time, x) in embeddings(weights, ids, 16).chunks_exact(16).enumerate() {
        let u = normalize(x, &weights["model.layers.0.operator_norm.weight"], EPS);
        let bcv = project(&weights["model.layers.0.conv.in_proj.weight"], &u);
        activations.push(std::array::from_fn(|i| bcv[i] * bcv[32 + i]));
        let kernel = &weights["model.layers.0.conv.conv.weight"];
        let convolved: [f32; 16] = std::array::from_fn(|i| {
            let filtered: f32 = (0..3)
                .map(|tap| kernel[3 * i + tap] * activations[time + tap][i])
                .sum();
            bcv[16 + i] * filtered
        });
        let branch = project(&weights["model.layers.0.conv.out_proj.weight"], &convolved);
        conv_rows.push(feed_forward(
            weights,
            0,
            &residual(x, branch, None, EPS),
            EPS,
        ));
    }
    // Full split-half rotation, D=4 and theta=1e6.
    attention_rows(
        weights,
        1,
        &conv_rows,
        4,
        (&[1.0, 0.001], 2),
        ids.len(),
        EPS,
    )
}

fn sliding_weights(tied: bool) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (index, (role, shape)) in [
        ("model.embed_tokens", vec![13_usize, 12]),
        ("model.embedding_norm", vec![12]),
        ("model.layers.0.operator_norm", vec![12]),
        ("model.layers.0.post_operator_norm", vec![12]),
        ("model.layers.0.ffn_norm", vec![12]),
        ("model.layers.0.post_ffn_norm", vec![12]),
        ("model.layers.0.self_attn.q_proj", vec![16, 12]),
        ("model.layers.0.self_attn.k_proj", vec![8, 12]),
        ("model.layers.0.self_attn.v_proj", vec![8, 12]),
        ("model.layers.0.self_attn.gate_proj", vec![2, 12]),
        ("model.layers.0.self_attn.out_proj", vec![12, 16]),
        ("model.layers.0.feed_forward.w1", vec![20, 12]),
        ("model.layers.0.feed_forward.w2", vec![12, 20]),
        ("model.layers.0.feed_forward.w3", vec![20, 12]),
    ]
    .into_iter()
    .chain((!tied).then(|| ("lm_head", vec![13, 12])))
    .enumerate()
    {
        let start = payload.len();
        for i in 0..shape.iter().product::<usize>() {
            let raw = (i * i + (37 + index) * i + 17 * index) % 127;
            let value = (f32::from(u8::try_from(raw).expect("bounded")) - 63.0) / 192.0;
            let value = if shape.len() == 1 { 1.0 + value } else { value };
            payload.extend(value.to_le_bytes());
        }
        header.insert(
            format!("{role}.weight"),
            json!({
                "dtype": "F32", "shape": shape, "data_offsets": [start, payload.len()]
            }),
        );
    }
    let header = serde_json::to_vec(&header).expect("header");
    let mut bytes = u64::try_from(header.len())
        .expect("size")
        .to_le_bytes()
        .to_vec();
    bytes.extend(header);
    bytes.extend(payload);
    bytes
}

#[test]
fn gated_sandwich_sliding_attention_matches_scalar_rows_and_work() {
    check_sliding_projection(true);
}

#[test]
fn independent_vocabulary_projection_matches_scalar_and_cached_choice_scores() {
    check_sliding_projection(false);
}

fn check_sliding_projection(tied: bool) {
    let config = serde_json::to_vec(&json!({
        "hidden_size": 12, "intermediate_size": 20, "head_dim": 8,
        "num_attention_heads": 2, "num_key_value_heads": 1,
        "num_hidden_layers": 1, "layer_types": ["sliding_attention"], "sliding_window": 3,
        "rope_theta": 1024.0, "rope_dim": 8, "sliding_rope_theta": 16.0, "sliding_rope_dim": 4,
        "norm_style": "sandwich_norm", "norm_eps": 0.00001, "block_norm_eps": 0.02,
        "attention_gate": true, "qk_norm": false, "tie_word_embeddings": tied, "vocab_size": 13
    }))
    .expect("config");
    let bytes = sliding_weights(tied);
    let weights = dense_weights(&bytes);
    let mut executor = load(&config, bytes);
    let ids = [1, 5, 12, 3, 8, 10, 4];
    let input: Vec<_> = embeddings(&weights, &ids, 12)
        .chunks_exact(12)
        .map(<[f32]>::to_vec)
        .collect();
    // Only pairs (0,4) and (1,5) rotate. The second frequency is 16^(-2/8), not 16^(-2/4).
    let hidden = attention_rows(&weights, 0, &input, 8, (&[1.0, 0.5], 4), 3, 0.02);
    let head = if tied {
        "model.embed_tokens.weight"
    } else {
        "lm_head.weight"
    };
    let expected = project(&weights[head], &hidden[6 * 12..]);
    if !tied {
        assert_ne!(
            expected,
            project(&weights["model.embed_tokens.weight"], &hidden[6 * 12..])
        );
    }
    let output = ready(
        &mut executor
            .forward_tokens(None, ids.to_vec(), SequenceOutput::ScoresAndHidden)
            .expect("forward"),
    );
    assert_close(&output.hidden, &hidden);
    assert_close(&output.scores, &expected);
    let work = executor.inference_work();
    assert_eq!(work.forward_passes, 1);
    assert_eq!(work.token_positions_processed, 7);
    // QKV/out + gate + 18 visible query/key pairs + FFN on all rows + last LM head.
    assert_eq!(work.estimated_flops, 8064 + 336 + 1152 + 10_080 + 312);
    let first = ready(
        &mut executor
            .forward_tokens(None, ids[..4].to_vec(), SequenceOutput::Hidden)
            .expect("base"),
    );
    assert_close(&first.hidden, &hidden[..4 * 12]);
    assert!(first.scores.is_empty());
    let tail = ready(
        &mut executor
            .forward_tokens(
                first.prefix.as_ref(),
                ids[4..].to_vec(),
                SequenceOutput::ScoresAndHidden,
            )
            .expect("tail"),
    );
    assert_close(&tail.hidden, &hidden[4 * 12..]);
    assert_close(&tail.scores, &expected);
    assert_eq!(tail.prefix.expect("published prefix").logical_length(), 7);

    let base = prefix_for(&mut executor, &ids[..4]);
    let base_scores = project(&weights[head], &hidden[3 * 12..4 * 12]);
    assert_close(&logits_for(&mut executor, &base), &base_scores);
    let selected = ready(
        &mut executor
            .append_choice_logits(&base, TokenChunk::all(&ids[4..]), &[12, 1])
            .expect("branch"),
    );
    assert_close(&selected, &[expected[12], expected[1]]);
    let appended = ready(
        &mut executor
            .append_known(&base, TokenChunk::all(&ids[4..]))
            .expect("append"),
    );
    assert_close(&logits_for(&mut executor, &appended), &expected);
    assert_close(&logits_for(&mut executor, &base), &base_scores);
}

fn prefix_for<B: InferenceOps>(
    executor: &mut SequenceExecutor<B>,
    ids: &[u32],
) -> minifield_executor_core::SequencePrefix<B> {
    let mut task = executor.prefill(TokenChunk::all(ids)).expect("prefill");
    ready(&mut task)
}

fn logits_for<B: InferenceOps>(
    executor: &mut SequenceExecutor<B>,
    prefix: &minifield_executor_core::SequencePrefix<B>,
) -> Vec<f32> {
    let mut task = executor.next_logits(prefix).expect("next logits");
    ready(&mut task)
}

#[allow(clippy::cast_possible_truncation)]
fn assert_score(actual: f32, expected: f64) {
    // CandidateScore's transport field is deliberately F32 after F64 normalization.
    let expected = expected as f32;
    let tolerance = 1.0e-5_f32 + 3.0e-5_f32 * expected.abs();
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} != {expected}"
    );
}

#[derive(Debug, Default)]
struct DeferredState {
    gathers: Cell<usize>,
    projections: RefCell<Vec<Shape>>,
    mixers: Cell<usize>,
    fail_allocation: Cell<bool>,
    poison: Cell<Option<usize>>,
    fence_polls: Cell<u8>,
    readback_polls: Cell<u8>,
    readback_count: Cell<usize>,
    fail_fence: Cell<bool>,
    fail_cancel: Cell<bool>,
    cancel_unsupported: Cell<bool>,
    reject_retirement: Cell<bool>,
    fail_after_n_copies: Cell<Option<u32>>,
    reject_cache: Cell<Option<Shape>>,
    dropped_pending_fences: Cell<u32>,
    dropped_pending_readbacks: Cell<u32>,
    lut2_supported: Cell<bool>,
    prefer_short_ffn: Cell<bool>,
    activated_pairs: Cell<usize>,
    repack_calls: Cell<usize>,
    repack_limit: Cell<Option<usize>>,
    repack_error: RefCell<Option<ExecutorError>>,
    missing_operation: Cell<Option<OperationKind>>,
}

impl DeferredState {
    /// Counts down an armed copy failure: after the configured number of copy
    /// calls succeed, the next one reports a backend failure.
    fn inject_copy_failure(&self) -> bool {
        match self.fail_after_n_copies.get() {
            Some(0) => true,
            Some(remaining) => {
                self.fail_after_n_copies.set(Some(remaining - 1));
                false
            }
            None => false,
        }
    }
}

#[derive(Debug)]
struct DeferredFence {
    pending: u8,
    fail_cancel: bool,
    state: Rc<DeferredState>,
}

impl Drop for DeferredFence {
    fn drop(&mut self) {
        if self.pending != 0 {
            self.state
                .dropped_pending_fences
                .set(self.state.dropped_pending_fences.get().saturating_add(1));
        }
    }
}

impl InferenceCompletion for DeferredFence {
    type Output = ();

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        if self.pending != 0 {
            self.pending -= 1;
            CompletionPoll::Pending
        } else {
            CompletionPoll::Ready(Ok(()))
        }
    }

    fn cancel(&mut self) -> Result<()> {
        if self.state.cancel_unsupported.get() {
            return Err(ExecutorError::Unsupported("submitted fence"));
        }
        if self.fail_cancel {
            Err(ExecutorError::BackendFailure(
                "deferred fence cancellation was not confirmed",
            ))
        } else {
            self.pending = 0;
            Ok(())
        }
    }
}

#[derive(Debug)]
struct DeferredReadback {
    inner: CpuCompletion<Vec<f32>>,
    pending: u8,
    state: Rc<DeferredState>,
}

impl Drop for DeferredReadback {
    fn drop(&mut self) {
        if self.pending != 0 {
            self.state
                .dropped_pending_readbacks
                .set(self.state.dropped_pending_readbacks.get().saturating_add(1));
        }
    }
}

impl InferenceCompletion for DeferredReadback {
    type Output = Vec<f32>;

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        if self.pending != 0 {
            self.pending -= 1;
            CompletionPoll::Pending
        } else {
            let mut result = self.inner.poll_step();
            if let CompletionPoll::Ready(Ok(values)) = &mut result
                && let Some(index) = self.state.poison.take()
            {
                values[index] = f32::NAN;
            }
            result
        }
    }

    fn cancel(&mut self) -> Result<()> {
        if self.state.cancel_unsupported.get() {
            return Err(ExecutorError::Unsupported("submitted readback"));
        }
        self.pending = 0;
        self.inner.cancel()
    }
}

#[derive(Debug)]
struct RetiredDeferredFence {
    fence: DeferredFence,
    _retained: Vec<CpuBuffer>,
}

#[derive(Debug, Default)]
struct DeferredFenceRetirement {
    retired: RefCell<Vec<RetiredDeferredFence>>,
}

impl FenceRetirement<DeferredFence, CpuBuffer> for DeferredFenceRetirement {
    fn retire(
        &self,
        fence: DeferredFence,
        retained: Vec<CpuBuffer>,
    ) -> core::result::Result<(), RetirementRejection<DeferredFence, CpuBuffer>> {
        if fence.state.reject_retirement.get() {
            return Err(RetirementRejection::new(
                ExecutorError::WrongBackend,
                fence,
                retained,
            ));
        }
        self.retired.borrow_mut().push(RetiredDeferredFence {
            fence,
            _retained: retained,
        });
        Ok(())
    }

    fn quarantine_rejected(&self, rejected: RetirementRejection<DeferredFence, CpuBuffer>) {
        let (_, fence, retained) = rejected.into_parts();
        self.retired.borrow_mut().push(RetiredDeferredFence {
            fence,
            _retained: retained,
        });
    }

    fn poll_retired(&self) {
        let mut retired = core::mem::take(&mut *self.retired.borrow_mut());
        let mut pending = Vec::new();
        for mut entry in retired.drain(..) {
            match entry.fence.poll_step() {
                CompletionPoll::Pending => pending.push(entry),
                CompletionPoll::Ready(_) => drop(entry),
            }
        }
        self.retired.borrow_mut().extend(pending);
    }

    fn has_unresolved(&self) -> bool {
        !self.retired.borrow().is_empty()
    }
}

/// Test-only queued adapter. Its numerical work delegates to the owned scalar CPU backend, while
/// its independent fence/readback completions make shared executor lifetime behavior observable.
struct DeferredBackend {
    cpu: CpuBackend,
    state: Rc<DeferredState>,
    retirement: Rc<DeferredFenceRetirement>,
}

impl DeferredBackend {
    fn new(state: Rc<DeferredState>) -> Self {
        Self {
            cpu: backend(),
            state,
            retirement: Rc::new(DeferredFenceRetirement::default()),
        }
    }
}

#[allow(clippy::too_many_lines)]
impl InferenceOps for DeferredBackend {
    type Buffer = CpuBuffer;
    type Fence = DeferredFence;
    type Readback = DeferredReadback;
    type FenceRetirement = DeferredFenceRetirement;

    fn identity(&self) -> BackendIdentity {
        self.cpu.identity()
    }

    fn lease(&self) -> BackendLease {
        self.cpu.lease()
    }

    fn fence_retirement(&self) -> Rc<Self::FenceRetirement> {
        Rc::clone(&self.retirement)
    }

    fn poll_retired_fences(&self) -> Result<()> {
        self.retirement.poll_retired();
        Ok(())
    }

    fn capabilities(&self) -> BackendCapabilities {
        let mut capabilities = self.cpu.capabilities();
        if let Some(missing) = self.state.missing_operation.get() {
            capabilities.operations = [
                OperationKind::Copy,
                OperationKind::RectCopy2d,
                OperationKind::GatherRows,
                OperationKind::GatherColumns,
                OperationKind::Add,
                OperationKind::Multiply,
                OperationKind::Linear,
                OperationKind::RowRmsNorm,
                OperationKind::Embedding,
                OperationKind::Rotary,
                OperationKind::GroupedQueryAttention,
                OperationKind::GatedShortConvolution,
                OperationKind::SwiGlu,
                OperationKind::LmProjection,
                OperationKind::PackedGatherRows,
                OperationKind::PackedLinear,
                OperationKind::AddRowRmsNorm,
                OperationKind::PackedLinearPair,
                OperationKind::PackedSwigluLinear,
                OperationKind::PackedSwigluPair,
                OperationKind::QkNormRope,
                OperationKind::Argmax,
            ]
            .into_iter()
            .filter(|operation| *operation != missing)
            .fold(OperationSet::empty(), OperationSet::with);
        }
        capabilities
    }

    fn resource_report(&self) -> ResourceReport {
        self.cpu.resource_report()
    }

    fn advance_generation(&mut self) -> Result<()> {
        self.cpu.advance_generation()
    }

    fn allocate_f32_classified(
        &mut self,
        shape: Shape,
        class: minifield_engine_api::AllocationClass,
    ) -> Result<Self::Buffer> {
        if class == minifield_engine_api::AllocationClass::Cache
            && self.state.reject_cache.get() == Some(shape)
        {
            return Err(ExecutorError::ResourceLimit(
                "injected page allocation failure",
            ));
        }
        if self.state.fail_allocation.get() {
            return Err(ExecutorError::ResourceLimit("injected allocation failure"));
        }
        self.cpu.allocate_f32_classified(shape, class)
    }

    fn upload_f32_classified(
        &mut self,
        shape: Shape,
        values: &[f32],
        class: minifield_engine_api::AllocationClass,
    ) -> Result<Self::Buffer> {
        self.cpu.upload_f32_classified(shape, values, class)
    }

    fn upload_u8_classified(
        &mut self,
        shape: Shape,
        bytes: &[u8],
        class: minifield_engine_api::AllocationClass,
    ) -> Result<Self::Buffer> {
        self.cpu.upload_u8_classified(shape, bytes, class)
    }

    fn fence(&self) -> Result<Self::Fence> {
        if self.state.fail_fence.get() {
            return Err(ExecutorError::BackendFailure(
                "injected failure while submitting deferred fence",
            ));
        }
        Ok(DeferredFence {
            pending: self.state.fence_polls.get(),
            fail_cancel: self.state.fail_cancel.get(),
            state: Rc::clone(&self.state),
        })
    }

    fn read_f32_async(&self, buffer: &Self::Buffer) -> Result<Self::Readback> {
        self.state
            .readback_count
            .set(self.state.readback_count.get() + 1);
        Ok(DeferredReadback {
            inner: self.cpu.read_f32_async(buffer)?,
            pending: self.state.readback_polls.get(),
            state: Rc::clone(&self.state),
        })
    }

    fn copy(&self, output: &mut Self::Buffer, input: &Self::Buffer) -> Result<()> {
        if self.state.inject_copy_failure() {
            return Err(ExecutorError::BackendFailure(
                "injected failure while recording a deferred copy",
            ));
        }
        self.cpu.copy(output, input)
    }

    fn copy_rect_2d(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        rectangle: RectCopy2d,
    ) -> Result<()> {
        if self.state.inject_copy_failure() {
            return Err(ExecutorError::BackendFailure(
                "injected failure while recording a deferred copy",
            ));
        }
        self.cpu.copy_rect_2d(output, input, rectangle)
    }

    fn gather_rows(
        &self,
        output: &mut Self::Buffer,
        table: &Self::Buffer,
        ids: TokenIds<'_, Self>,
    ) -> Result<()> {
        self.state.gathers.set(self.state.gathers.get() + 1);
        self.cpu.gather_rows(
            output,
            table,
            match ids {
                TokenIds::Host(ids) => TokenIds::Host(ids),
                TokenIds::Device(buffer) => TokenIds::Device(buffer),
            },
        )
    }

    fn gather_columns(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        columns: &[TokenId],
    ) -> Result<()> {
        self.cpu.gather_columns(output, input, columns)
    }

    fn argmax_masked(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        mask: &[u64],
    ) -> Result<()> {
        self.cpu.argmax_masked(output, input, mask)
    }

    fn supports_ternary_lut2(&self) -> bool {
        self.state.lut2_supported.get()
    }

    fn repack_ternary_lut2(&mut self, codes: &Self::Buffer) -> Result<Self::Buffer> {
        let index = self.state.repack_calls.get();
        self.state.repack_calls.set(index + 1);
        if let Some(error) = self.state.repack_error.borrow().as_ref() {
            return Err(error.clone());
        }
        if self
            .state
            .repack_limit
            .get()
            .is_some_and(|limit| index >= limit)
        {
            return Err(ExecutorError::ResourceLimit(
                "synthetic repack allocation limit",
            ));
        }
        // The adapter copies raw codes so it can qualify policy and ownership with CPU math.
        self.cpu.upload_u8_classified(
            codes.descriptor().layout.shape(),
            codes.as_bytes(),
            minifield_engine_api::AllocationClass::Weight,
        )
    }

    fn argmax(&self, output: &mut Self::Buffer, input: &Self::Buffer) -> Result<()> {
        self.cpu.argmax(output, input)
    }

    fn add(
        &self,
        output: &mut Self::Buffer,
        left: &Self::Buffer,
        right: &Self::Buffer,
    ) -> Result<()> {
        self.cpu.add(output, left, right)
    }

    fn multiply(
        &self,
        output: &mut Self::Buffer,
        left: &Self::Buffer,
        right: &Self::Buffer,
    ) -> Result<()> {
        self.cpu.multiply(output, left, right)
    }

    fn linear(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        weight: &Self::Buffer,
    ) -> Result<()> {
        self.cpu.linear(output, input, weight)
    }

    fn packed_linear(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        codes: &Self::Buffer,
        scales: &Self::Buffer,
    ) -> Result<()> {
        self.cpu.packed_linear(output, input, codes, scales)
    }

    fn packed_gather_rows(
        &self,
        output: &mut Self::Buffer,
        codes: &Self::Buffer,
        scales: &Self::Buffer,
        ids: TokenIds<'_, Self>,
    ) -> Result<()> {
        self.cpu.packed_gather_rows(
            output,
            codes,
            scales,
            match ids {
                TokenIds::Host(ids) => TokenIds::Host(ids),
                TokenIds::Device(buffer) => TokenIds::Device(buffer),
            },
        )
    }

    fn row_rms_norm(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        epsilon: f32,
    ) -> Result<()> {
        self.cpu.row_rms_norm(output, input, weight, epsilon)
    }

    fn head_rms_norm(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        heads: PackedHeadSpec,
        epsilon: f32,
    ) -> Result<()> {
        self.cpu
            .head_rms_norm(output, input, weight, heads, epsilon)
    }

    fn split_half_rotary(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        positions: &[u64],
        spec: RotarySpec,
    ) -> Result<()> {
        self.cpu.split_half_rotary(output, input, positions, spec)
    }

    fn causal_gqa(
        &self,
        output: &mut Self::Buffer,
        query: &Self::Buffer,
        key: &Self::Buffer,
        value: &Self::Buffer,
        key_cache: &mut Self::Buffer,
        value_cache: &mut Self::Buffer,
        cache_len: &mut u64,
        spec: GqaSpec,
    ) -> Result<()> {
        self.cpu.causal_gqa(
            output,
            query,
            key,
            value,
            key_cache,
            value_cache,
            cache_len,
            spec,
        )
    }

    fn gated_short_convolution(
        &self,
        output: &mut Self::Buffer,
        projection: &Self::Buffer,
        kernel: &Self::Buffer,
        history: &mut Self::Buffer,
        spec: GatedShortConvSpec,
    ) -> Result<()> {
        self.cpu
            .gated_short_convolution(output, projection, kernel, history, spec)
    }

    fn swiglu(
        &self,
        output: &mut Self::Buffer,
        gate: &Self::Buffer,
        up: &Self::Buffer,
    ) -> Result<()> {
        self.cpu.swiglu(output, gate, up)
    }

    fn packed_linear_pair(
        &self,
        out_a: &mut Self::Buffer,
        out_b: &mut Self::Buffer,
        input: &Self::Buffer,
        codes_a: &Self::Buffer,
        scales_a: &Self::Buffer,
        codes_b: &Self::Buffer,
        scales_b: &Self::Buffer,
    ) -> Result<()> {
        self.cpu
            .packed_linear_pair(out_a, out_b, input, codes_a, scales_a, codes_b, scales_b)
    }

    fn packed_swiglu_linear(
        &self,
        output: &mut Self::Buffer,
        gate: &Self::Buffer,
        up: &Self::Buffer,
        codes: &Self::Buffer,
        scales: &Self::Buffer,
    ) -> Result<()> {
        self.cpu
            .packed_swiglu_linear(output, gate, up, codes, scales)
    }

    fn prefers_short_int8_ffn(&self) -> bool {
        self.state.prefer_short_ffn.get()
    }

    fn packed_swiglu_pair(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        codes_a: &Self::Buffer,
        scales_a: &Self::Buffer,
        codes_b: &Self::Buffer,
        scales_b: &Self::Buffer,
    ) -> Result<()> {
        let pairs = &self.state.activated_pairs;
        pairs.set(pairs.get() + 1);
        self.cpu
            .packed_swiglu_pair(output, input, codes_a, scales_a, codes_b, scales_b)
    }

    fn add_row_rms_norm(
        &self,
        sum: &mut Self::Buffer,
        normed: &mut Self::Buffer,
        left: &Self::Buffer,
        right: &Self::Buffer,
        weight: &Self::Buffer,
        epsilon: f32,
    ) -> Result<()> {
        self.cpu
            .add_row_rms_norm(sum, normed, left, right, weight, epsilon)
    }

    fn qk_norm_rope(
        &self,
        query_out: &mut Self::Buffer,
        key_out: &mut Self::Buffer,
        query: &Self::Buffer,
        key: &Self::Buffer,
        query_weight: &Self::Buffer,
        key_weight: &Self::Buffer,
        positions: &[u64],
        rope: RotarySpec,
        key_value_heads: PackedHeadSpec,
        epsilon: f32,
    ) -> Result<()> {
        self.cpu.qk_norm_rope(
            query_out,
            key_out,
            query,
            key,
            query_weight,
            key_weight,
            positions,
            rope,
            key_value_heads,
            epsilon,
        )
    }
}

#[test]
fn metadata_changes_identity_bytes_but_not_logits_or_predictions() {
    let mut config: Value = serde_json::from_slice(CONFIG).expect("fixture config");
    config.as_object_mut().expect("object").remove("model_type");
    let mut baseline = load(CONFIG, WEIGHTS.to_vec());
    let prefix = prefix_for(&mut baseline, &BASE);
    let logits = logits_for(&mut baseline, &prefix);
    let winner = baseline
        .sampled_token(&prefix)
        .expect("sample")
        .expect("winner");
    for (metadata, expected) in [
        (json!({}), None),
        (json!({"model_type": "arbitrary"}), Some("arbitrary")),
        (json!({"architectures": ["unrelated"]}), Some("unrelated")),
        (
            json!({"architecture": "opaque", "model_type": "another"}),
            Some("opaque"),
        ),
    ] {
        let mut variant = config.clone();
        variant
            .as_object_mut()
            .expect("config")
            .extend(metadata.as_object().expect("metadata").clone());
        let bytes = serde_json::to_vec(&variant).expect("config bytes");
        assert_ne!(digest(&bytes), digest(CONFIG));
        let mut executor = load(&bytes, WEIGHTS.to_vec());
        assert_eq!(executor.config().architecture.as_deref(), expected);
        let prefix = prefix_for(&mut executor, &BASE);
        assert_identical(&logits_for(&mut executor, &prefix), &logits);
        assert_eq!(
            executor.sampled_token(&prefix).expect("sample"),
            Some(winner)
        );
    }
}

#[test]
fn hybrid_token_lookup_and_continuous_rows_match_the_independent_scalar_reference() {
    let weights = dense_weights(WEIGHTS);
    let expected = hybrid_reference(&weights, &BASE);
    let mut executor = load(CONFIG, WEIGHTS.to_vec());
    let tokens = ready(
        &mut executor
            .forward_tokens(None, BASE.to_vec(), SequenceOutput::ScoresAndHidden)
            .expect("tokens"),
    );
    let continuous = ready(
        &mut executor
            .forward_embeddings(
                None,
                embeddings(&weights, &BASE, 16),
                SequenceOutput::ScoresAndHidden,
            )
            .expect("embeddings"),
    );
    assert_close(&tokens.hidden, &expected);
    assert_identical(&continuous.hidden, &tokens.hidden);
    assert_identical(&continuous.scores, &tokens.scores);
    assert_eq!(
        executor
            .prefix_tokens(tokens.prefix.as_ref().expect("prefix"))
            .expect("history"),
        BASE
    );
    let prefix = continuous.prefix.expect("continuous prefix");
    assert_eq!(prefix.logical_length(), 8);
    assert!(executor.prefix_tokens(&prefix).is_err());

    let mut serial = prefix_for(&mut executor, &[]);
    for (&token, hidden) in BASE.iter().zip(expected.chunks_exact(16)) {
        serial = ready(
            &mut executor
                .append_known(&serial, TokenChunk::all(&[token]))
                .expect("append"),
        );
        let reference = project(&weights["model.embed_tokens.weight"], hidden);
        assert_close(&logits_for(&mut executor, &serial), &reference);
    }
    assert_eq!(serial.token_history(), BASE);
    assert_eq!(serial.logical_length(), 8);
    assert_identical(&logits_for(&mut executor, &serial), &tokens.scores);
    for widths in [&[8_usize][..], &[2, 3, 3], &[4, 4], &[1, 2, 1, 4]] {
        let mut prefix = prefix_for(&mut executor, &[]);
        let mut offset = 0;
        for &width in widths {
            let next = &BASE[offset..offset + width];
            prefix = ready(
                &mut executor
                    .append_known(&prefix, TokenChunk::all(next))
                    .expect("partition"),
            );
            offset += width;
        }
        assert_eq!(prefix.token_history(), BASE);
        assert_identical(&logits_for(&mut executor, &prefix), &tokens.scores);
    }

    let mixed = ready(
        &mut executor
            .forward_tokens(Some(&prefix), vec![9], SequenceOutput::Scores)
            .expect("mixed tail"),
    );
    assert!(mixed.hidden.is_empty());
    let next = ready(
        &mut executor
            .append_known(&serial, TokenChunk::all(&[9]))
            .expect("token tail"),
    );
    assert_identical(&mixed.scores, &logits_for(&mut executor, &next));
    let mixed = mixed.prefix.expect("mixed prefix");
    assert_eq!(mixed.logical_length(), 9);
    assert_eq!(mixed.token_history(), &[9]);
    assert!(executor.prefix_tokens(&mixed).is_err());
}

#[test]
fn forks_masked_padding_and_candidate_probabilities_preserve_the_parent() {
    let weights = dense_weights(WEIGHTS);
    let reference = |ids: &[u32]| {
        let hidden = hybrid_reference(&weights, ids);
        project(
            &weights["model.embed_tokens.weight"],
            &hidden[hidden.len() - 16..],
        )
    };
    let mut executor = load(CONFIG, WEIGHTS.to_vec());
    let parent = prefix_for(&mut executor, &BASE[..4]);
    let expected = reference(&BASE[..4]);
    let a = ready(&mut executor.fork(&parent).expect("fork A"));
    let b = ready(&mut executor.fork(&parent).expect("fork B"));
    let a = ready(
        &mut executor
            .append_known(&a, TokenChunk::all(&[9, 7, 12]))
            .expect("A"),
    );
    let b = ready(
        &mut executor
            .append_known(&b, TokenChunk::all(&[10, 4]))
            .expect("B"),
    );
    assert_close(
        &logits_for(&mut executor, &a),
        &reference(&[1, 3, 7, 11, 9, 7, 12]),
    );
    let b_expected = reference(&[1, 3, 7, 11, 10, 4]);
    assert_close(&logits_for(&mut executor, &b), &b_expected);
    let a2 = ready(
        &mut executor
            .append_known(&a, TokenChunk::all(&[6]))
            .expect("A again"),
    );
    assert_close(
        &logits_for(&mut executor, &a2),
        &reference(&[1, 3, 7, 11, 9, 7, 12, 6]),
    );
    assert_close(&logits_for(&mut executor, &b), &b_expected);
    assert_close(&logits_for(&mut executor, &parent), &expected);

    let empty = prefix_for(&mut executor, &[]);
    let physical = [1, u32::MAX, 3, 7, 11, 98];
    let valid = [true, false, true, true, true, false];
    let masked = ready(
        &mut executor
            .append_known(&empty, TokenChunk::masked(&physical, &valid))
            .expect("masked"),
    );
    assert_eq!(masked.token_history(), &BASE[..4]);
    assert_close(&logits_for(&mut executor, &masked), &expected);
    let padded = ready(
        &mut executor
            .append_known(&masked, TokenChunk::masked(&[99, 98], &[false, false]))
            .expect("padding"),
    );
    assert_eq!(padded.token_history(), masked.token_history());
    assert_close(&logits_for(&mut executor, &padded), &expected);

    let candidates: [&[u32]; 5] = [&[9, 7, 12], &[10, 4], &[], &[9], &[9, 7, 12]];
    let scores = ready(
        &mut executor
            .score_candidates(&parent, &candidates)
            .expect("score"),
    );
    assert_eq!(scores.len(), candidates.len());
    for (index, (score, candidate)) in scores.iter().zip(candidates).enumerate() {
        assert_eq!(score.candidate_index, index);
        assert_eq!(score.token_count, candidate.len());
        let mut ids = BASE[..4].to_vec();
        let mut log_probability = 0.0;
        for &token in candidate {
            let logits = reference(&ids);
            let target = f64::from(logits[usize::try_from(token).expect("token")]);
            log_probability -= logits
                .into_iter()
                .map(|v| (f64::from(v) - target).exp())
                .sum::<f64>()
                .ln();
            ids.push(token);
        }
        assert_score(score.log_probability, log_probability);
    }
    assert_close(&logits_for(&mut executor, &parent), &expected);
}

#[test]
fn forward_cancellation_abandons_irrevocable_work_but_reports_retirement_failure() {
    let state = Rc::new(DeferredState::default());
    let mut executor = load_with_backend(
        CONFIG,
        WEIGHTS.to_vec(),
        DeferredBackend::new(Rc::clone(&state)),
        SequenceExecutionLimits {
            max_logical_tokens: 8,
        },
    );
    let base = prefix_for(&mut executor, &BASE[..4]);
    let baseline = executor.resource_report().expect("baseline").cache_bytes;
    state.cancel_unsupported.set(true);
    state.fence_polls.set(2);
    for reject in [false, true] {
        state.reject_retirement.set(reject);
        let mut task = executor
            .forward_tokens(Some(&base), vec![9], SequenceOutput::Hidden)
            .expect("forward");
        assert!(matches!(task.poll_step(), CompletionPoll::Pending));
        if reject {
            assert_eq!(task.cancel(), Err(ExecutorError::WrongBackend));
        } else {
            task.cancel().expect("retired submitted fence");
        }
        assert!(matches!(
            task.poll_step(),
            CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
        ));
        assert_eq!(state.dropped_pending_fences.get(), 0);
        assert!(executor.resource_report().expect("retained").cache_bytes > baseline);
        for _ in 0..3 {
            executor.poll_retired().expect("retire");
        }
        assert_eq!(
            executor.resource_report().expect("retired").cache_bytes,
            baseline
        );
    }

    state.reject_retirement.set(false);
    state.fence_polls.set(0);
    state.readback_polls.set(2);
    let mut task = executor
        .forward_tokens(Some(&base), vec![9], SequenceOutput::Scores)
        .expect("forward");
    assert!(matches!(task.poll_step(), CompletionPoll::Pending));
    assert!(matches!(task.poll_step(), CompletionPoll::Pending));
    task.cancel().expect("abandoned readback");
    assert_eq!(state.dropped_pending_readbacks.get(), 1);
    assert!(matches!(
        task.poll_step(),
        CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
    ));
    let replay = ready(
        &mut executor
            .forward_tokens(Some(&base), BASE[4..].to_vec(), SequenceOutput::Scores)
            .expect("replay"),
    );
    assert_eq!(
        replay.prefix.expect("continued prefix").token_history(),
        BASE
    );
}

#[test]
fn rejected_rows_and_snapshots_and_cancelled_readback_leave_valid_branch_replayable() {
    let state = Rc::new(DeferredState::default());
    let mut executor = load_with_backend(
        CONFIG,
        WEIGHTS.to_vec(),
        DeferredBackend::new(Rc::clone(&state)),
        SequenceExecutionLimits {
            max_logical_tokens: 8,
        },
    );
    let branch = prefix_for(&mut executor, &BASE[..4]);
    let snapshot = executor.snapshot_state(&branch).expect("snapshot");
    let mut other = load_with_backend(
        CONFIG,
        WEIGHTS.to_vec(),
        DeferredBackend::new(Rc::new(DeferredState::default())),
        SequenceExecutionLimits {
            max_logical_tokens: 8,
        },
    );
    let foreign = prefix_for(&mut other, &BASE[..4]);
    let before = executor.inference_work();
    assert!(matches!(
        executor.restore_state(&foreign),
        Err(ExecutorError::WrongBackend)
    ));
    assert!(matches!(
        executor.snapshot_state(&foreign),
        Err(ExecutorError::WrongBackend)
    ));
    other
        .advance_backend_generation()
        .expect("invalidate other generation");
    assert!(matches!(
        other.restore_state(&foreign),
        Err(ExecutorError::StaleBuffer)
    ));
    assert!(matches!(
        other.snapshot_state(&foreign),
        Err(ExecutorError::StaleBuffer)
    ));
    for rows in [
        vec![],
        vec![0.0; 15],
        vec![0.0; 17],
        vec![f32::NAN; 16],
        vec![f32::INFINITY; 16],
        vec![0.0; 80],
    ] {
        assert!(
            executor
                .forward_embeddings(Some(&branch), rows, SequenceOutput::Scores)
                .is_err()
        );
    }
    assert!(
        executor
            .forward_tokens(Some(&branch), vec![32], SequenceOutput::Hidden)
            .is_err()
    );
    assert_eq!(executor.inference_work(), before);
    let mut reference = load(CONFIG, WEIGHTS.to_vec());
    let full = prefix_for(&mut reference, &BASE);
    let expected = logits_for(&mut reference, &full);

    state.readback_polls.set(3);
    let reads = state.readback_count.get();
    let mut cancelled = executor
        .forward_tokens(Some(&branch), vec![9, 10], SequenceOutput::ScoresAndHidden)
        .expect("branch");
    for _ in 0..100 {
        assert!(matches!(cancelled.poll_step(), CompletionPoll::Pending));
        if state.readback_count.get() > reads {
            break;
        }
    }
    assert!(
        state.readback_count.get() > reads,
        "cancel while a readback is live"
    );
    cancelled.cancel().expect("cancel");
    assert!(matches!(
        cancelled.poll_step(),
        CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
    ));
    drop(cancelled);
    for _ in 0..2 {
        let restored = executor.restore_state(&snapshot).expect("restore");
        let replay = ready(
            &mut executor
                .forward_tokens(Some(&restored), BASE[4..].to_vec(), SequenceOutput::Scores)
                .expect("replay"),
        );
        assert_identical(&replay.scores, &expected);
        assert_eq!(replay.prefix.expect("replay prefix").token_history(), BASE);
        assert_eq!(branch.token_history(), &BASE[..4]);
    }
}

#[test]
fn malformed_segments_are_rejected_without_affecting_a_published_prefix() {
    let mut executor = load(CONFIG, WEIGHTS.to_vec());
    let prefix = prefix_for(&mut executor, &BASE);
    let expected = logits_for(&mut executor, &prefix);
    let before = executor.inference_work();
    for (rows, segments) in [
        (vec![0.0; 31], vec![2]),
        (vec![0.0; 32], vec![1, 0, 1]),
        (vec![0.0; 32], vec![1]),
        (vec![0.0; 32], vec![3]),
    ] {
        assert!(executor.encode_embeddings(rows, segments).is_err());
    }
    assert_eq!(executor.inference_work(), before);
    assert_identical(&logits_for(&mut executor, &prefix), &expected);
}

#[test]
fn capacity_masks_invalid_ids_and_foreign_instance_are_rejected_prepublication() {
    let mut limited = load_with_backend(
        CONFIG,
        WEIGHTS.to_vec(),
        backend(),
        SequenceExecutionLimits {
            max_logical_tokens: 1,
        },
    );
    assert!(matches!(
        limited.prefill(TokenChunk::all(&[1, 3])),
        Err(ExecutorError::OutOfBounds(_))
    ));
    let prefix = prefix_for(&mut limited, &[1]);
    let before = logits_for(&mut limited, &prefix);
    assert!(matches!(
        limited.append_known(&prefix, TokenChunk::all(&[3])),
        Err(ExecutorError::OutOfBounds(_))
    ));
    assert!(matches!(
        limited.score_candidates(&prefix, &[&[3]]),
        Err(ExecutorError::OutOfBounds(_))
    ));
    let mut empty_scores = limited
        .score_candidates(&prefix, &[&[]])
        .expect("empty candidate at capacity");
    let empty_scores = ready(&mut empty_scores);
    assert_eq!(empty_scores.len(), 1);
    assert_eq!(empty_scores[0].token_count, 0);
    assert!(empty_scores[0].log_probability.abs() <= f32::EPSILON);

    assert!(matches!(
        limited.append_known(&prefix, TokenChunk::all(&[3, u32::MAX])),
        Err(ExecutorError::OutOfBounds(_))
    ));
    assert!(matches!(
        limited.append_known(&prefix, TokenChunk::masked(&[3], &[])),
        Err(ExecutorError::InvalidArgument(_))
    ));
    let mut all_masked = limited
        .append_known(&prefix, TokenChunk::masked(&[u32::MAX], &[false]))
        .expect("invalid masked token is not gathered");
    let all_masked = ready(&mut all_masked);
    assert_eq!(all_masked.token_history(), prefix.token_history());
    assert_close(&logits_for(&mut limited, &all_masked), &before);
    assert_close(&logits_for(&mut limited, &prefix), &before);

    let mut first = load(CONFIG, WEIGHTS.to_vec());
    let mut second = load(CONFIG, WEIGHTS.to_vec());
    let first_prefix = prefix_for(&mut first, &[1]);
    assert!(matches!(
        second.append_known(&first_prefix, TokenChunk::all(&[3])),
        Err(ExecutorError::WrongBackend)
    ));
    assert!(matches!(
        second.next_logits(&first_prefix),
        Err(ExecutorError::WrongBackend)
    ));
}

#[test]
#[allow(clippy::too_many_lines)]
fn deferred_model_tasks_retain_sources_reject_stale_readback_and_quarantine_fence_failure() {
    let (config, weights) = (CONFIG, WEIGHTS.to_vec());
    let state = Rc::new(DeferredState::default());
    let mut executor = load_with_backend(
        config,
        weights,
        DeferredBackend::new(Rc::clone(&state)),
        SequenceExecutionLimits {
            max_logical_tokens: 8,
        },
    );

    let prefix = prefix_for(&mut executor, &[1, 3]);
    let sibling = prefix.clone();
    state.fence_polls.set(3);
    state.fail_cancel.set(true);
    let mut pending = executor
        .append_known(&prefix, TokenChunk::all(&[7]))
        .expect("append task");
    assert!(matches!(pending.poll_step(), CompletionPoll::Pending));
    assert!(matches!(pending.poll_step(), CompletionPoll::Pending));
    drop(prefix);
    drop(sibling);
    assert!(matches!(
        pending.cancel(),
        Err(ExecutorError::BackendFailure(_))
    ));
    assert!(matches!(
        pending.poll_step(),
        CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
    ));
    assert!(
        executor
            .resource_report()
            .expect("live deferred executor")
            .cache_bytes
            > 0,
        "the unresolved fence retains staged cache buffers"
    );
    drop(pending);
    assert_eq!(
        state.dropped_pending_fences.get(),
        0,
        "the task transferred the fence to retirement instead of dropping it"
    );
    for _ in 0..4 {
        executor.poll_retired().expect("retirement poll");
    }
    let retired = executor.resource_report().expect("report after retirement");
    assert_eq!(retired.pending_operation_bytes, 0);
    assert_eq!(retired.cache_bytes, 0);

    state.fail_cancel.set(false);
    state.fence_polls.set(3);
    let parent = prefix_for(&mut executor, &[1, 3]);
    let sibling = parent.clone();
    let mut dropped = executor
        .append_known(&parent, TokenChunk::all(&[7]))
        .expect("drop task");
    assert!(matches!(dropped.poll_step(), CompletionPoll::Pending));
    assert!(matches!(dropped.poll_step(), CompletionPoll::Pending));
    drop(parent);
    drop(sibling);
    drop(dropped);
    assert!(
        executor
            .resource_report()
            .expect("report before retired drop")
            .cache_bytes
            > 0
    );
    for _ in 0..4 {
        executor.poll_retired().expect("drop retirement poll");
    }
    assert_eq!(
        executor
            .resource_report()
            .expect("report after dropped task retirement")
            .cache_bytes,
        0
    );
    assert_eq!(state.dropped_pending_fences.get(), 0);

    state.fence_polls.set(0);
    state.readback_polls.set(0);
    let readback_prefix = prefix_for(&mut executor, &[1]);
    state.readback_polls.set(3);
    let mut dropped_readback = executor
        .next_logits(&readback_prefix)
        .expect("pending readback");
    assert!(matches!(
        dropped_readback.poll_step(),
        CompletionPoll::Pending
    ));
    drop(dropped_readback);
    assert_eq!(
        state.dropped_pending_readbacks.get(),
        1,
        "dropping a pending readback does not publish a host result"
    );
    state.readback_polls.set(2);
    let prefix = prefix_for(&mut executor, &[1]);
    let mut logits = executor.next_logits(&prefix).expect("deferred readback");
    assert!(matches!(logits.poll_step(), CompletionPoll::Pending));
    executor
        .advance_backend_generation()
        .expect("invalidate backend generation");
    assert!(matches!(logits.poll_step(), CompletionPoll::Pending));
    assert!(matches!(logits.poll_step(), CompletionPoll::Pending));
    assert!(matches!(
        logits.poll_step(),
        CompletionPoll::Ready(Err(ExecutorError::StaleBuffer))
    ));
    drop(logits);
    assert!(matches!(
        executor.next_logits(&prefix),
        Err(ExecutorError::StaleBuffer)
    ));
}

#[test]
fn dropping_executor_handle_during_deferred_prefill_keeps_task_context_alive() {
    let (config, weights) = (CONFIG, WEIGHTS.to_vec());
    let state = Rc::new(DeferredState::default());
    state.fence_polls.set(2);
    let mut executor = load_with_backend(
        config,
        weights,
        DeferredBackend::new(Rc::clone(&state)),
        SequenceExecutionLimits {
            max_logical_tokens: 8,
        },
    );
    let mut task = executor.prefill(TokenChunk::all(&[1])).expect("prefill");
    assert!(matches!(task.poll_step(), CompletionPoll::Pending));
    drop(executor);
    let prefix = ready(&mut task);
    assert_eq!(prefix.logical_length(), 1);
    assert_eq!(state.dropped_pending_fences.get(), 0);
}

#[test]
fn deferred_fence_submission_failure_after_model_ops_quarantines_executor_without_publication() {
    let (config, weights) = (CONFIG, WEIGHTS.to_vec());
    let state = Rc::new(DeferredState::default());
    let mut executor = load_with_backend(
        config,
        weights,
        DeferredBackend::new(Rc::clone(&state)),
        SequenceExecutionLimits {
            max_logical_tokens: 8,
        },
    );
    state.fail_fence.set(true);
    let mut task = executor
        .prefill(TokenChunk::all(&[1]))
        .expect("prefill task is constructed before backend work");
    assert!(matches!(task.poll_step(), CompletionPoll::Pending));
    assert!(matches!(
        task.poll_step(),
        CompletionPoll::Ready(Err(ExecutorError::BackendFailure(_)))
    ));
    assert!(matches!(
        executor.resource_report(),
        Err(ExecutorError::BackendFailure(_))
    ));
    let mut rejected = executor
        .prefill(TokenChunk::all(&[3]))
        .expect("token validation does not publish work");
    assert!(matches!(
        rejected.poll_step(),
        CompletionPoll::Ready(Err(ExecutorError::BackendFailure(_)))
    ));
}

#[test]
fn cow_checkpoint_fork_does_not_submit_a_fence_copy_or_readback() {
    let state = Rc::new(DeferredState::default());
    let mut executor = load_with_backend(
        CONFIG,
        WEIGHTS.to_vec(),
        DeferredBackend::new(Rc::clone(&state)),
        SequenceExecutionLimits {
            max_logical_tokens: 96,
        },
    );
    let ids: Vec<_> = BASE.into_iter().cycle().take(65).collect();
    let source = prefix_for(&mut executor, &ids);
    let before = state.readback_count.get();
    state.fail_after_n_copies.set(Some(0));
    state.fail_fence.set(true);
    let saved = executor.snapshot_state(&source).expect("snapshot");
    let fork = ready(&mut executor.fork(&saved).expect("fork"));
    let restored = executor.restore_state(&fork).expect("restore");
    assert_eq!(state.readback_count.get(), before);
    assert_eq!(restored.token_history(), ids);
    assert_eq!(
        executor.sampled_token(&source).expect("original"),
        executor.sampled_token(&restored).expect("restored")
    );
    state.fail_after_n_copies.set(None);
    state.fail_fence.set(false);
    assert_identical(
        &logits_for(&mut executor, &source),
        &logits_for(&mut executor, &restored),
    );
}

#[test]
fn cow_unconfirmed_writes_remain_charged_after_all_callers_drop_their_prefixes() {
    for fail_copy in [false, true] {
        let state = Rc::new(DeferredState::default());
        let (device, weights) = load_weights(
            CONFIG,
            WEIGHTS.to_vec(),
            DeferredBackend::new(Rc::clone(&state)),
        );
        let backend = Rc::new(RefCell::new(device));
        let mut executor = SequenceExecutor::new_shared(
            Rc::clone(&backend),
            weights,
            SequenceExecutionLimits {
                max_logical_tokens: 96,
            },
            SequenceExecutionOptions::default(),
        )
        .expect("executor");
        let ids: Vec<_> = BASE.into_iter().cycle().take(65).collect();
        let base = prefix_for(&mut executor, &ids);
        let retained = backend.borrow().resource_report().cache_bytes;
        if fail_copy {
            state.fail_after_n_copies.set(Some(1));
            assert!(matches!(
                executor.append_choice_logits(&base, TokenChunk::all(&[1]), &[2, 1]),
                Err(ExecutorError::BackendFailure(_))
            ));
        } else {
            state.fail_fence.set(true);
            let mut child = executor
                .forward_tokens(Some(&base), vec![1], SequenceOutput::Scores)
                .expect("child");
            assert!(matches!(
                child.poll_step(),
                CompletionPoll::Ready(Err(ExecutorError::BackendFailure(_)))
            ));
        }
        assert!(executor.restore_state(&base).is_err());
        drop(base);
        assert!(executor.resource_report().is_err());
        let report = backend.borrow().resource_report();
        assert!(report.cache_bytes >= retained);
        assert!(report.scratch_bytes > 0);
        if !fail_copy {
            assert!(report.cache_bytes > retained);
        }
    }
}

#[test]
fn cow_page_allocation_failure_and_abandonment_preserve_the_only_owner() {
    let state = Rc::new(DeferredState::default());
    let mut executor = load_with_backend(
        CONFIG,
        WEIGHTS.to_vec(),
        DeferredBackend::new(Rc::clone(&state)),
        SequenceExecutionLimits {
            max_logical_tokens: 96,
        },
    );
    let ids: Vec<_> = BASE.into_iter().cycle().take(65).collect();
    let base = prefix_for(&mut executor, &ids);
    let baseline = executor.resource_report().expect("base").cache_bytes;
    let expected = logits_for(&mut executor, &base);
    state
        .reject_cache
        .set(Some(Shape::new(&[32, 8]).expect("KV page")));
    let mut failed = executor
        .append_known(&base, TokenChunk::all(&[7]))
        .expect("admit");
    let mut result = failed.poll_step();
    for _ in 0..8 {
        if !matches!(result, CompletionPoll::Pending) {
            break;
        }
        result = failed.poll_step();
    }
    assert!(matches!(
        result,
        CompletionPoll::Ready(Err(ExecutorError::ResourceLimit(
            "injected page allocation failure"
        )))
    ));
    drop(failed);
    state.reject_cache.set(None);
    executor
        .poll_retired()
        .expect("confirm recorded operations");
    assert_eq!(
        executor.resource_report().expect("rollback").cache_bytes,
        baseline
    );
    assert_identical(&logits_for(&mut executor, &base), &expected);

    let mut before = executor
        .append_known(&base, TokenChunk::all(&[1]))
        .expect("before");
    before.cancel().expect("cancel before staging");
    drop(before);
    assert_eq!(
        executor.resource_report().expect("unstaged").cache_bytes,
        baseline
    );
    state.fence_polls.set(3);
    state.cancel_unsupported.set(true);
    state.reject_retirement.set(true);
    let mut pending = executor
        .forward_tokens(Some(&base), vec![3], SequenceOutput::Scores)
        .expect("branch");
    assert!(matches!(pending.poll_step(), CompletionPoll::Pending));
    drop(base);
    assert_eq!(pending.cancel(), Err(ExecutorError::WrongBackend));
    drop(pending);
    assert!(executor.resource_report().expect("unconfirmed").cache_bytes > baseline);
    assert_eq!(state.dropped_pending_fences.get(), 0);
    for _ in 0..4 {
        executor.poll_retired().expect("retire");
    }
    let report = executor.resource_report().expect("released");
    assert_eq!(report.cache_bytes, 0);
    assert_eq!(report.staged_branch_bytes, 0);
    assert_eq!(report.pending_operations, 0);
    assert_eq!(report.pending_operation_bytes, 0);
}

#[test]
fn cow_candidate_scores_and_masked_padding_replay_across_page_boundary() {
    let mut executor = load(CONFIG, WEIGHTS.to_vec());
    let ids: Vec<_> = BASE.into_iter().cycle().take(31).collect();
    let base = prefix_for(&mut executor, &ids);
    let retained = executor.resource_report().expect("base").cache_bytes;
    let saved = executor.snapshot_state(&base).expect("snapshot");
    let candidates: [&[u32]; 4] = [&[7, 8, 9], &[1, 4], &[], &[7, 8, 9]];
    let expected = ready(
        &mut executor
            .score_candidates(&base, &candidates)
            .expect("control"),
    );
    let branch = ready(
        &mut executor
            .append_known(
                &base,
                TokenChunk::masked(&[7, u32::MAX, 8, 9], &[true, false, true, true]),
            )
            .expect("masked branch"),
    );
    let mut unpadded = ids.clone();
    unpadded.extend([7, 8, 9]);
    assert_eq!(branch.token_history(), unpadded);
    let reference = prefix_for(&mut executor, &unpadded);
    assert_close(
        &logits_for(&mut executor, &branch),
        &logits_for(&mut executor, &reference),
    );
    drop((branch, reference));
    let restored = executor.restore_state(&saved).expect("restore");
    let actual = ready(
        &mut executor
            .score_candidates(&restored, &candidates)
            .expect("replay"),
    );
    assert_eq!(actual.len(), candidates.len());
    for (index, (a, b)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(a.candidate_index, index);
        assert_eq!(a.token_count, candidates[index].len());
        assert_eq!(a.log_probability.to_bits(), b.log_probability.to_bits());
    }
    assert_eq!(
        actual[0].log_probability.to_bits(),
        actual[3].log_probability.to_bits()
    );
    assert_eq!(
        executor.resource_report().expect("after").cache_bytes,
        retained
    );
}

#[test]
fn deferred_branch_copy_failure_quarantines_recorded_work_and_retains_base() {
    let (config, weights) = (CONFIG, WEIGHTS.to_vec());
    let state = Rc::new(DeferredState::default());
    let mut executor = load_with_backend(
        config,
        weights,
        DeferredBackend::new(Rc::clone(&state)),
        SequenceExecutionLimits {
            max_logical_tokens: 8,
        },
    );
    let mut base_task = executor
        .prefill_choice_base(TokenChunk::all(&[1, 3]))
        .expect("choice base prefill");
    let base = ready(&mut base_task);
    // A partial gather with no completion boundary must retain both sides.
    state.fail_after_n_copies.set(Some(1));
    assert!(matches!(
        executor.append_choice_logits(&base, TokenChunk::all(&[7]), &[2, 5]),
        Err(ExecutorError::BackendFailure(_))
    ));
    assert!(
        matches!(
            executor.resource_report(),
            Err(ExecutorError::BackendFailure(_))
        ),
        "recorded branch copies without a fence must quarantine the executor"
    );
    drop(base);
}

#[test]
fn predictable_capacity_and_mask_rejections_leave_deferred_executor_usable() {
    let config = CONFIG;
    let weights = WEIGHTS.to_vec();
    let state = Rc::new(DeferredState::default());
    let mut executor = load_with_backend(
        config,
        weights,
        DeferredBackend::new(state),
        SequenceExecutionLimits {
            max_logical_tokens: 2,
        },
    );
    let prefix = prefix_for(&mut executor, &[1, 3]);
    let before = executor.resource_report().expect("report");
    assert!(matches!(
        executor.append_argmax(prefix.clone()),
        Err(ExecutorError::OutOfBounds(_))
    ));
    assert!(matches!(
        executor.append_argmax_masked(prefix.clone(), Rc::from([u64::MAX])),
        Err(ExecutorError::OutOfBounds(_))
    ));
    assert!(matches!(
        executor.prefill_masked(TokenChunk::all(&[1]), Rc::from([])),
        Err(ExecutorError::InvalidArgument(_))
    ));
    assert_eq!(executor.resource_report().expect("usable report"), before);
    let short = prefix_for(&mut executor, &[1]);
    assert!(matches!(
        executor.append_argmax_masked(short.clone(), Rc::from([])),
        Err(ExecutorError::InvalidArgument(_))
    ));
    let mut valid = executor
        .append_argmax_masked(short, Rc::from([u64::MAX]))
        .expect("valid greedy append after rejected masks");
    let next = ready(&mut valid);
    assert_eq!(next.logical_length(), 2);
    assert_eq!(logits_for(&mut executor, &next).len(), 32);
    assert_eq!(prefix_for(&mut executor, &[3]).logical_length(), 1);
}

#[test]
fn masked_known_continuation_matches_full_prefill_and_resamples_empty_tails() {
    let config = CONFIG;
    let weights = WEIGHTS.to_vec();
    let mut executor = load(config, weights);
    let input = [1, 3, 4];
    let unmasked = prefix_for(&mut executor, &input);
    let winner = executor
        .sampled_token(&unmasked)
        .expect("sample")
        .expect("id");
    let allowed = (winner + 1) % 32;
    let mask: Rc<[u64]> = Rc::from([1_u64 << allowed]);
    let mut full = executor
        .prefill_masked(TokenChunk::all(&input), mask.clone())
        .expect("masked full");
    let full = ready(&mut full);
    let base = prefix_for(&mut executor, &input[..1]);
    let base_sample = executor.sampled_token(&base).expect("base sample");
    let mut tail = executor
        .append_known_masked(&base, TokenChunk::all(&input[1..]), mask.clone())
        .expect("masked tail");
    let tail = ready(&mut tail);
    assert_eq!(
        executor.sampled_token(&tail).expect("sample"),
        Some(allowed)
    );
    assert_eq!(
        executor.sampled_token(&full).expect("sample"),
        Some(allowed)
    );
    assert_eq!(tail.token_history(), input);
    assert_close(
        &logits_for(&mut executor, &tail),
        &logits_for(&mut executor, &full),
    );
    assert_eq!(base.token_history(), &input[..1]);
    assert_eq!(
        executor.sampled_token(&base).expect("source sample"),
        base_sample
    );

    let before = executor.inference_work();
    assert!(
        executor
            .append_known_masked(&unmasked, TokenChunk::all(&[]), Rc::from([]))
            .is_err()
    );
    let mut resample = executor
        .append_known_masked(&unmasked, TokenChunk::all(&[]), mask)
        .expect("empty tail");
    let resampled = ready(&mut resample);
    assert_eq!(executor.inference_work(), before);
    assert_eq!(resampled.token_history(), input);
    assert_eq!(
        executor.sampled_token(&resampled).expect("resample"),
        Some(allowed)
    );
    assert_eq!(
        executor.sampled_token(&unmasked).expect("original sample"),
        Some(winner)
    );
}

fn packed_policy_fixture(
    layers: &[&str],
    format: WeightFormat,
    overrides: &HashMap<String, WeightFormat>,
) -> (Vec<u8>, Vec<u8>) {
    let mut config: Value = serde_json::from_slice(CONFIG).expect("config");
    config["hidden_size"] = serde_json::json!(128);
    config["intermediate_size"] = serde_json::json!(128);
    config["vocab_size"] = serde_json::json!(128);
    config["num_attention_heads"] = serde_json::json!(2);
    config["num_key_value_heads"] = serde_json::json!(1);
    config["num_hidden_layers"] = json!(layers.len());
    config["layer_types"] = json!(layers);
    let config = serde_json::to_vec(&config).expect("config bytes");
    let plan = ModelWeightPlan::from_config_with_quantization(
        parse_sequence_config(&config).expect("config"),
        format,
        overrides,
    )
    .expect("plan");
    let mut header = serde_json::Map::new();
    if format == WeightFormat::MixedV1 {
        let schemes: HashMap<_, _> = overrides.keys().map(|key| (key, "int8-v1")).collect();
        header.insert(
            "__metadata__".into(),
            json!({"format":"minifield.mixed.v1","tensor_quantization":serde_json::to_string(&schemes).expect("schemes")}),
        );
    }
    let mut payload = Vec::new();
    for requirement in &plan.generic_plan().requirements {
        if requirement.tied_to_role.is_some() {
            continue;
        }
        let count = usize::try_from(requirement.source_shape.element_count().expect("count"))
            .expect("count usize");
        let (dtype, bytes) = match requirement.storage_dtype {
            StorageDType::U8 if format != WeightFormat::TernaryV1 => (
                "U8",
                (0..count)
                    .map(|i| {
                        let code = i8::try_from((i * 7 + i / 128) % 23).expect("small code") - 11;
                        code.to_ne_bytes()[0]
                    })
                    .collect(),
            ),
            StorageDType::U8 => ("U8", vec![0x55; count]),
            StorageDType::F16 => (
                "F16",
                vec![0x3C00_u16; count]
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
                    .collect(),
            ),
            StorageDType::F32 => (
                "F32",
                vec![1.0_f32; count]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            ),
            StorageDType::BF16 => panic!("fixture has no BF16"),
        };
        let shape: Vec<_> = (0..requirement.source_shape.rank())
            .map(|index| {
                requirement
                    .source_shape
                    .dim(usize::from(index))
                    .expect("dimension")
            })
            .collect();
        let start = payload.len();
        payload.extend(bytes);
        header.insert(
            requirement.tensor_name.clone(),
            serde_json::json!({"dtype":dtype, "shape":shape, "data_offsets":[start,payload.len()]}),
        );
    }
    let header = serde_json::to_vec(&header).expect("header");
    let mut bytes = u64::try_from(header.len())
        .expect("header length")
        .to_le_bytes()
        .to_vec();
    bytes.extend(header);
    bytes.extend(payload);
    (config, bytes)
}

fn load_lut2_policy_weights(
    state: Rc<DeferredState>,
) -> (DeferredBackend, ModelTypedWeights<CpuBuffer>) {
    load_packed_layers(state, &["conv"], WeightFormat::TernaryV1)
}

fn load_packed_layers(
    state: Rc<DeferredState>,
    layers: &[&str],
    format: WeightFormat,
) -> (DeferredBackend, ModelTypedWeights<CpuBuffer>) {
    let mut overrides = HashMap::new();
    if format == WeightFormat::MixedV1 {
        for role in ["w1", "w3"] {
            overrides.insert(
                format!("model.layers.0.feed_forward.{role}.weight"),
                WeightFormat::Int8V1,
            );
        }
    }
    let (config, bytes) = packed_policy_fixture(layers, format, &overrides);
    let request = ModelLoadRequest::new_with_quantization(
        config.clone(),
        digest(&config),
        u64::try_from(bytes.len()).expect("length"),
        digest(&bytes),
        loader_limits(bytes.len()),
        format,
        &overrides,
    )
    .expect("request");
    let mut backend = DeferredBackend::new(state);
    let mut task = ModelWeightLoadTask::begin(request).expect("task");
    let mut provider = MemoryAssetProvider::new(bytes, 1 << 24);
    loop {
        match task.poll_step(&mut provider, &mut backend) {
            LoaderPoll::Pending => {}
            LoaderPoll::Ready(Ok(weights)) => return (backend, weights),
            LoaderPoll::Ready(Err(error)) => panic!("load failed: {error:?}"),
        }
    }
}

#[test]
fn short_int8_ffn_preserves_hidden_rows_and_optional_capabilities() {
    let load = |format, prefer, missing| {
        let state = Rc::new(DeferredState::default());
        state.prefer_short_ffn.set(prefer);
        state.missing_operation.set(missing);
        let (backend, weights) = load_packed_layers(Rc::clone(&state), &["conv"], format);
        let limits = SequenceExecutionLimits {
            max_logical_tokens: 95,
        };
        let exec = SequenceExecutor::new(backend, weights, limits).expect("short context");
        (state, exec)
    };
    let run = |exec: &SequenceExecutor<DeferredBackend>, rows, output| {
        ready(
            &mut exec
                .forward_tokens(None, vec![1; rows], output)
                .expect("pass"),
        )
    };
    let (state, exec) = load(WeightFormat::Int8V1, true, None);
    let (ordinary, reference) = load(WeightFormat::Int8V1, false, None);
    for rows in [31, 32, 33, 63, 64, 65] {
        let expected = run(&reference, rows, SequenceOutput::Hidden);
        let actual = run(&exec, rows, SequenceOutput::Hidden);
        assert_eq!(actual.hidden, expected.hidden);
        assert_eq!(
            state.activated_pairs.replace(0),
            usize::from(matches!(rows, 32 | 64))
        );
        assert_eq!(ordinary.activated_pairs.get(), 0);
    }
    let scored = run(&exec, 32, SequenceOutput::Scores);
    let serial = run(&reference, 32, SequenceOutput::Scores);
    assert_eq!(scored.scores, serial.scores);
    let base = scored.prefix.expect("prefix");
    let task = exec.verify_tokens(
        &base,
        &[2; 16],
        minifield_executor_core::VerifyReadout::Scores,
    );
    let verified = ready(&mut task.expect("verification"));
    let mut tail = reference
        .forward_tokens(serial.prefix.as_ref(), vec![2; 16], SequenceOutput::Scores)
        .expect("ordinary tail");
    assert_eq!(
        verified.scores(15).expect("last row"),
        ready(&mut tail).scores
    );
    assert_eq!(state.activated_pairs.get(), 0);
    for (format, missing) in [
        (WeightFormat::Int8V1, Some(OperationKind::PackedSwigluPair)),
        (WeightFormat::MixedV1, None),
        (WeightFormat::TernaryV1, None),
    ] {
        let (state, exec) = load(format, true, missing);
        let output = run(&exec, 32, SequenceOutput::Hidden);
        assert_eq!(output.hidden.len(), 32 * 128);
        assert_eq!(state.activated_pairs.get(), 0);
    }
}

#[test]
fn typed_lut2_policy_controls_load_repacking_and_exposes_skipped_roles() {
    for (mode, budget, calls, loaded) in [
        (SequenceLut2Mode::Off, 64 << 20, 0, 0),
        (SequenceLut2Mode::DownOnly, 64 << 20, 1, 1),
        (SequenceLut2Mode::Auto, 64 << 20, 3, 3),
        (SequenceLut2Mode::Auto, 4096, 1, 1),
        (SequenceLut2Mode::Auto, 0, 0, 0),
    ] {
        let state = Rc::new(DeferredState::default());
        state.lut2_supported.set(true);
        let (backend, weights) = load_lut2_policy_weights(Rc::clone(&state));
        let mut executor = SequenceExecutor::new_with_options(
            backend,
            weights,
            SequenceExecutionLimits {
                max_logical_tokens: 8,
            },
            SequenceExecutionOptions {
                lut2_mode: mode,
                max_lut2_bytes: budget,
            },
        )
        .expect("executor");
        assert_eq!(executor.lut2_mode(), mode);
        assert_eq!(state.repack_calls.get(), calls);
        assert_eq!(executor.skipped_lut2_roles().len(), 3 - loaded);
        let role = |role| ModelWeightRole::Layer { index: 0, role };
        if mode == SequenceLut2Mode::DownOnly || budget == 4096 {
            assert!(executor.has_lut2_codes(role(LayerWeightRole::FfnW2)));
            assert!(!executor.has_lut2_codes(role(LayerWeightRole::FfnW1)));
            assert!(!executor.has_lut2_codes(role(LayerWeightRole::FfnW3)));
        }
        executor.set_lut2_mode(SequenceLut2Mode::Auto);
        assert_eq!(
            state.repack_calls.get(),
            calls,
            "dispatch setter must not allocate"
        );
        assert_eq!(prefix_for(&mut executor, &[1]).logical_length(), 1);
    }
}

#[test]
fn lut2_resource_rejection_keeps_raw_model_usable_and_fatal_errors_propagate() {
    let state = Rc::new(DeferredState::default());
    state.lut2_supported.set(true);
    state.repack_limit.set(Some(2));
    let (backend, weights) = load_lut2_policy_weights(Rc::clone(&state));
    let mut executor = SequenceExecutor::new(
        backend,
        weights,
        SequenceExecutionLimits {
            max_logical_tokens: 8,
        },
    )
    .expect("optional memory fallback");
    assert_eq!(state.repack_calls.get(), 3);
    assert_eq!(executor.skipped_lut2_roles().len(), 2);
    assert!(!executor.has_lut2_codes(ModelWeightRole::Layer {
        index: 0,
        role: LayerWeightRole::FfnW1
    }));
    assert!(!executor.has_lut2_codes(ModelWeightRole::Layer {
        index: 0,
        role: LayerWeightRole::FfnW3
    }));
    assert!(executor.has_lut2_codes(ModelWeightRole::Layer {
        index: 0,
        role: LayerWeightRole::FfnW2
    }));
    assert_eq!(prefix_for(&mut executor, &[1]).logical_length(), 1);
    let state = Rc::new(DeferredState::default());
    state.lut2_supported.set(true);
    let (backend, weights) = load_lut2_policy_weights(Rc::clone(&state));
    *state.repack_error.borrow_mut() = Some(ExecutorError::BackendFailure("fatal repack"));
    assert!(matches!(
        SequenceExecutor::new(
            backend,
            weights,
            SequenceExecutionLimits {
                max_logical_tokens: 8
            }
        ),
        Err(ExecutorError::BackendFailure("fatal repack"))
    ));
}

#[test]
fn lut2_capability_and_lease_failures_are_rejected_before_repacking() {
    for operation in [
        OperationKind::Argmax,
        OperationKind::AddRowRmsNorm,
        OperationKind::QkNormRope,
        OperationKind::PackedSwigluPair,
    ] {
        let state = Rc::new(DeferredState::default());
        state.lut2_supported.set(true);
        // Both QK normalization and a long packed FFN pass are reachable on this graph.
        let (backend, weights) = load_packed_layers(
            Rc::clone(&state),
            &["conv", "full_attention"],
            WeightFormat::TernaryV1,
        );
        state.missing_operation.set(Some(operation));
        assert!(matches!(
            SequenceExecutor::new(
                backend,
                weights,
                SequenceExecutionLimits {
                    max_logical_tokens: 128
                }
            ),
            Err(ExecutorError::Unsupported(_))
        ));
        assert_eq!(state.repack_calls.get(), 0);
    }
    let state = Rc::new(DeferredState::default());
    state.lut2_supported.set(true);
    let (mut backend, weights) = load_lut2_policy_weights(Rc::clone(&state));
    backend.advance_generation().expect("advance");
    assert!(matches!(
        SequenceExecutor::new(
            backend,
            weights,
            SequenceExecutionLimits {
                max_logical_tokens: 8
            }
        ),
        Err(ExecutorError::WrongBackend)
    ));
    assert_eq!(state.repack_calls.get(), 0);
}

#[test]
fn synthetic_recorded_copy_failure_still_quarantines_executor() {
    let config = CONFIG;
    let weights = WEIGHTS.to_vec();
    let state = Rc::new(DeferredState::default());
    let mut executor = load_with_backend(
        config,
        weights,
        DeferredBackend::new(Rc::clone(&state)),
        SequenceExecutionLimits {
            max_logical_tokens: 8,
        },
    );
    let base = ready(
        &mut executor
            .prefill_choice_base(TokenChunk::all(&[1, 3]))
            .expect("base"),
    );
    state.fail_after_n_copies.set(Some(1));
    assert!(matches!(
        executor.append_choice_logits(&base, TokenChunk::all(&[5]), &[2]),
        Err(ExecutorError::BackendFailure(
            "injected failure while recording a deferred copy"
        ))
    ));
    assert!(matches!(
        executor.resource_report(),
        Err(ExecutorError::BackendFailure(
            "sequence executor is quarantined after an unconfirmed fence submission failure"
        ))
    ));
}

#[test]
fn rejected_optional_repack_still_submits_a_nonblocking_retirement_fence() {
    let state = Rc::new(DeferredState::default());
    state.lut2_supported.set(true);
    state.repack_limit.set(Some(0));
    let (backend, weights) = load_lut2_policy_weights(Rc::clone(&state));
    state.fence_polls.set(2);
    let executor = SequenceExecutor::new_with_options(
        backend,
        weights,
        SequenceExecutionLimits {
            max_logical_tokens: 8,
        },
        SequenceExecutionOptions {
            lut2_mode: SequenceLut2Mode::DownOnly,
            max_lut2_bytes: 64 << 20,
        },
    )
    .expect("raw fallback executor");
    assert_eq!(state.repack_calls.get(), 1);
    assert_eq!(executor.skipped_lut2_roles().len(), 3);
    assert!(
        executor
            .inspect_backend(|backend| backend.retirement.has_unresolved())
            .expect("inspect")
    );
    for _ in 0..3 {
        executor.poll_retired().expect("poll retirement");
    }
    assert!(
        !executor
            .inspect_backend(|backend| backend.retirement.has_unresolved())
            .expect("inspect")
    );
}
