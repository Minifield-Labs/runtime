//! Real mixed-storage token models, exercised through both public loading surfaces.
#![allow(clippy::unwrap_used)]

use super::{Device, counts, device, with_limits};
use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{
    CompletionPoll, InferenceCompletion, InferenceOps, MemoryAssetProvider, Result, Shape,
    TokenChoiceExecutor, TokenChunk, TokenExecutor,
};
use minifield_engine_api::{ExecutorError, ResourceLimits};
use minifield_executor_core::{
    BitplaneHeadPolicy as Policy, LoaderLimits, LoaderPoll, ModelLoadRequest, ModelWeightLoadTask,
    ModelWeightRole, SequenceExecutionLimits, SequenceExecutor, SequenceOutput,
    session::{BundleLoadTask, BundleOptions, BundleSource, SessionLimits},
};
use minifield_executor_core::{
    InferenceWork, KvOptions, KvPrecision, ModelTypedWeights, SequenceExecutionOptions,
    VerifyReadout,
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    rc::Rc,
    time::{Duration, Instant},
};

const V: usize = 16_384;
const K: usize = 256;
const LIMIT: u64 = 128 << 20;
const WIDE_AUTO: Policy = Policy::Auto { expected_rows: 8 };
const DENSE: &[(&str, &str, &[usize])] = &[
    ("model.embedding_norm", "output_norm", &[K]),
    ("model.layers.0.operator_norm", "blk.0.attn_norm", &[K]),
    ("model.layers.0.ffn_norm", "blk.0.ffn_norm", &[K]),
    ("model.layers.0.feed_forward.w1", "blk.0.ffn_gate", &[K, K]),
    ("model.layers.0.feed_forward.w2", "blk.0.ffn_down", &[K, K]),
    ("model.layers.0.feed_forward.w3", "blk.0.ffn_up", &[K, K]),
    (
        "model.layers.0.conv.conv",
        "blk.0.shortconv.conv",
        &[K, 1, 3],
    ),
    (
        "model.layers.0.conv.in_proj",
        "blk.0.shortconv.in_proj",
        &[3 * K, K],
    ),
    (
        "model.layers.0.conv.out_proj",
        "blk.0.shortconv.out_proj",
        &[K, K],
    ),
];

fn limits() -> LoaderLimits {
    LoaderLimits {
        max_asset_bytes: LIMIT,
        max_header_bytes: 1 << 20,
        max_source_tensor_bytes: LIMIT,
        max_retained_host_bytes: LIMIT,
        max_tensor_name_bytes: 128,
        max_tensors: 128,
        max_rank: 4,
    }
}

fn code(row: usize) -> u8 {
    match row {
        0 => 156, // -100
        1 => 13,
        2 => 243,
        16_383 => 100,
        _ => 3,
    }
}

fn dense(data: &mut Vec<u8>, shape: &[usize]) {
    let n = shape.iter().product::<usize>();
    if shape == [V, K] {
        // Untied inputs deliberately reverse the sign of the LM table.
        for row in 0..V {
            let value = -f32::from(i8::from_le_bytes([code(row)]));
            data.extend(std::iter::repeat_n(value.to_le_bytes(), K).flatten());
        }
    } else if shape.len() == 1 {
        data.extend(std::iter::repeat_n(1_f32.to_le_bytes(), n).flatten());
    } else {
        data.resize(data.len() + 4 * n, 0);
    }
}

#[derive(Clone, Copy)]
enum Fixture {
    Tied,
    Untied,
    NearTie,
}

fn safe(tied: bool, scales_first: bool) -> (Vec<u8>, Vec<u8>) {
    let fixture = if tied { Fixture::Tied } else { Fixture::Untied };
    safe_fixture(fixture, scales_first)
}

fn safe_fixture(fixture: Fixture, scales_first: bool) -> (Vec<u8>, Vec<u8>) {
    let tied = matches!(fixture, Fixture::Tied);
    let config = serde_json::to_vec(&json!({"hidden_size":K,"intermediate_size":K,"block_auto_adjust_ff_dim":false,"vocab_size":V,"num_hidden_layers":1,"layer_types":["conv"],"conv_width":3,"tie_word_embeddings":tied,"dtype":"float32","norm_eps":1e-5,"max_position_embeddings":32})).unwrap();
    let head = if tied {
        "model.embed_tokens.weight"
    } else {
        "lm_head.weight"
    };
    let mut header = json!({"__metadata__":{"format":"minifield.mixed.v1","tensor_quantization":json!({(head):"int8-v1"}).to_string()}});
    let mut data = Vec::new();
    for first in [true, false] {
        let start = data.len();
        if first == scales_first {
            data.extend(std::iter::repeat_n(0x2000_u16.to_le_bytes(), V * K / 128).flatten());
            header[format!("{head}.scales")] =
                json!({"dtype":"F16","shape":[V,K/128],"data_offsets":[start,data.len()]});
        } else {
            if matches!(fixture, Fixture::NearTie) {
                // Only rows 0 and 1 score, each selecting one activation.
                data.resize(start + V * K, 0);
                data[start] = 1;
                data[start + K + 1] = 1;
            } else {
                for row in 0..V {
                    data.extend(std::iter::repeat_n(code(row), K));
                }
            }
            header[format!("{head}.codes")] =
                json!({"dtype":"U8","shape":[V,K],"data_offsets":[start,data.len()]});
        }
        if first {
            for &(name, _, shape) in DENSE {
                let start = data.len();
                dense(&mut data, shape);
                header[format!("{name}.weight")] =
                    json!({"dtype":"F32","shape":shape,"data_offsets":[start,data.len()]});
            }
        }
    }
    if !tied {
        let start = data.len();
        if matches!(fixture, Fixture::NearTie) {
            // Absmax 127 makes the first two coordinates quantize to the
            // same code, even after RMS normalization. Odd tokens need ID 1.
            for token in 0..V {
                let mut row = [0.999_f32, 1., 127.];
                if token % 2 == 0 {
                    row.swap(0, 1);
                }
                data.extend(row.into_iter().flat_map(f32::to_le_bytes));
                data.resize(data.len() + 4 * (K - 3), 0);
            }
        } else {
            dense(&mut data, &[V, K]);
        }
        header["model.embed_tokens.weight"] =
            json!({"dtype":"F32","shape":[V,K],"data_offsets":[start,data.len()]});
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(data);
    (config, bytes)
}

fn string(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

fn gguf(tied: bool) -> BundleSource {
    let fields = [
        ("block_count", 1_u32),
        ("embedding_length", 256),
        ("feed_forward_length", 256),
        ("context_length", 32),
        ("vocab_size", 16384),
        ("shortconv.l_cache", 3),
    ];
    let mut header = b"GGUF".to_vec();
    header.extend(3_u32.to_le_bytes());
    header.extend((DENSE.len() as u64 + 1 + u64::from(!tied)).to_le_bytes());
    header.extend((fields.len() as u64 + 1).to_le_bytes());
    for (name, value) in fields {
        string(&mut header, &format!("sequence.{name}"));
        header.extend(4_u32.to_le_bytes());
        header.extend(value.to_le_bytes());
    }
    string(&mut header, "sequence.attention.layer_norm_rms_epsilon");
    header.extend(6_u32.to_le_bytes());
    header.extend(1e-5_f32.to_le_bytes());
    let mut data = Vec::new();
    let mut add = |name: &str, shape: &[usize], packed: bool| {
        string(&mut header, &format!("{name}.weight"));
        header.extend(u32::try_from(shape.len()).unwrap().to_le_bytes());
        for &dim in shape.iter().rev() {
            header.extend((dim as u64).to_le_bytes());
        }
        header.extend(if packed { 8_u32 } else { 0 }.to_le_bytes());
        data.resize(data.len().next_multiple_of(32), 0);
        header.extend((data.len() as u64).to_le_bytes());
        if packed {
            // Non-power-of-two absmax/127 forces the original F32 scale path.
            for row in 0..V {
                for _ in 0..K / 32 {
                    data.extend(0x2000_u16.to_le_bytes());
                    data.extend([code(row); 32]);
                }
            }
        } else {
            dense(&mut data, shape);
        }
    };
    for &(_, name, shape) in DENSE {
        add(name, shape, false);
    }
    add("token_embd", &[V, K], tied);
    if !tied {
        add("output", &[V, K], true);
    }
    header.resize(header.len().next_multiple_of(32), 0);
    header.extend(data);
    BundleSource::Gguf {
        bytes: header,
        repack_int8: true,
    }
}

fn finish<T: InferenceCompletion>(mut task: T) -> Result<T::Output> {
    let start = Instant::now();
    loop {
        if let CompletionPoll::Ready(result) = task.poll_step() {
            return result;
        }
        assert!(start.elapsed() < Duration::from_secs(60));
        std::thread::yield_now();
    }
}

type Exec = SequenceExecutor<Device>;
type Counts = BTreeMap<String, u64>;
fn delta(before: &Counts, after: &Counts, name: &str) -> u64 {
    after
        .iter()
        .filter(|(k, _)| k.starts_with(name))
        .map(|(k, n)| n - before.get(k).copied().unwrap_or_default())
        .sum()
}

fn greedy(before: &Counts, exec: &Exec, tied: bool, split: bool, passes: u64) {
    let after = exec.inspect_backend(counts).unwrap();
    // Greedy sequences project only the last position, even after prefill.
    assert_eq!(delta(before, &after, "bitplane_linear"), u64::from(split));
    assert_eq!(
        delta(before, &after, "packed_linear_gemv"),
        passes * u64::from(!split)
    );
    assert_eq!(delta(before, &after, "argmax_blocks_"), 1);
    assert_eq!(delta(before, &after, "argmax_final_"), 1);
    assert_eq!(
        delta(before, &after, "bitplane_"),
        u64::from(split) + passes * u64::from(split && tied)
    );
    assert_eq!(
        delta(before, &after, "bitplane_gather"),
        passes * u64::from(split && tied)
    );
    if !tied {
        assert_eq!(
            delta(before, &after, "gather") + delta(before, &after, "dense_gather_one"),
            passes
        );
    }
}

const HEAD_FLOPS: u128 = (2 * K * V) as u128;

fn projection_work(exec: &Exec, before: InferenceWork, deferred: bool) {
    assert_eq!(
        exec.inference_work().since(before),
        InferenceWork {
            estimated_flops: if deferred { HEAD_FLOPS } else { 0 },
            ..InferenceWork::default()
        }
    );
}

#[allow(clippy::too_many_lines)]
fn exercise(exec: &mut Exec, tied: bool, split: bool) -> Result<Vec<u32>> {
    let mut evidence = Vec::new();
    let before = exec.inspect_backend(counts)?;
    let prefix = finish(exec.prefill(TokenChunk::all(&[2, 1]))?)?;
    greedy(&before, exec, tied, split, 1);
    let winner = exec.sampled_token(&prefix)?.unwrap();
    assert_eq!(winner, if tied { 16383 } else { 0 });
    evidence.push(winner);
    let snapshot = exec.snapshot_state(&prefix)?;
    let mut mask = vec![0; V / 64];
    mask[0] = 1 << 2;
    let mask: Rc<[u64]> = mask.into();
    let work = exec.inference_work();
    let before = exec.inspect_backend(counts)?;
    let branch = finish(exec.append_argmax_masked(prefix, Rc::clone(&mask))?)?;
    greedy(&before, exec, tied, split, 1);
    // One convolution step (width 3), three FFN matrices and one head.
    assert_eq!(
        exec.inference_work().since(work),
        InferenceWork {
            forward_passes: 1,
            token_positions_processed: 1,
            estimated_flops: ((14 * K + 6) * K) as u128 + HEAD_FLOPS,
        }
    );
    assert_eq!(exec.sampled_token(&branch)?, Some(2));
    assert_eq!(branch.token_history(), [2, 1, winner]);
    let work = exec.inference_work();
    let before = exec.inspect_backend(counts)?;
    let scores = finish(exec.next_logits(&branch)?)?;
    projection_work(exec, work, split);
    assert_eq!(
        delta(&before, &exec.inspect_backend(counts)?, "bitplane_linear"),
        u64::from(split)
    );
    let ids = [1, 0, 1, 16383];
    let work = exec.inference_work();
    let selected = finish(exec.choice_logits(&branch, &ids)?)?;
    projection_work(exec, work, split);
    assert_eq!(selected, ids.map(|i| scores[i as usize]));
    let work = exec.inference_work();
    assert_eq!(finish(exec.next_logits(&branch)?)?, scores);
    projection_work(exec, work, split);
    evidence.extend(scores.into_iter().map(f32::to_bits));
    let before = exec.inspect_backend(counts)?;
    let masked_known =
        finish(exec.append_known_masked(&branch, TokenChunk::all(&[1]), Rc::clone(&mask))?)?;
    greedy(&before, exec, tied, split, 1);
    assert_eq!(exec.sampled_token(&masked_known)?, Some(2));
    let restored = exec.restore_state(&snapshot)?;
    let fork = finish(exec.fork(&restored)?)?;
    let work = exec.inference_work();
    let resampled =
        finish(exec.append_known_masked(&fork, TokenChunk::all(&[]), Rc::clone(&mask))?)?;
    projection_work(exec, work, split);
    assert_eq!(exec.sampled_token(&resampled)?, Some(2));
    assert_eq!(exec.sampled_token(&restored)?, Some(winner));
    let appended = finish(exec.append_argmax(resampled)?)?;
    evidence.push(exec.sampled_token(&appended)?.unwrap());
    let masked = finish(exec.prefill_masked(TokenChunk::all(&[1]), Rc::clone(&mask))?)?;
    assert_eq!(exec.sampled_token(&masked)?, Some(2));
    let before = exec.inspect_backend(counts)?;
    let known = finish(exec.append_known(&masked, TokenChunk::all(&[1, 2, 1]))?)?;
    greedy(&before, exec, tied, split, 3);
    evidence.push(exec.sampled_token(&known)?.unwrap());
    let candidates = finish(exec.score_candidates(&fork, &[&[1, 2], &[0], &[]])?)?;
    evidence.extend(candidates.iter().map(|s| s.log_probability.to_bits()));
    evidence.extend(
        finish(exec.append_choice_logits(&fork, TokenChunk::all(&[2]), &ids)?)?
            .into_iter()
            .map(f32::to_bits),
    );
    let explicit =
        finish(exec.forward_tokens(None, vec![2, 1], SequenceOutput::ScoresAndHidden)?)?;
    assert_eq!(explicit.scores, finish(exec.next_logits(&fork)?)?);
    let scores_only = finish(exec.forward_tokens(None, vec![2, 1], SequenceOutput::Scores)?)?;
    assert_eq!(scores_only.scores, explicit.scores);
    assert!(scores_only.hidden.is_empty());
    let before = exec.inspect_backend(counts)?;
    let hidden = finish(exec.forward_tokens(None, vec![2, 1], SequenceOutput::Hidden)?)?;
    assert!(hidden.scores.is_empty());
    assert_eq!(
        delta(&before, &exec.inspect_backend(counts)?, "bitplane_linear"),
        0
    );
    assert_eq!(explicit.hidden, hidden.hidden);
    evidence.extend(explicit.hidden.into_iter().map(f32::to_bits));
    let before = exec.inspect_backend(counts)?;
    let real = explicit.prefix.unwrap();
    let work = exec.inference_work();
    assert_eq!(finish(exec.next_logits(&real)?)?, explicit.scores);
    assert_eq!(
        finish(exec.choice_logits(&real, &ids)?)?,
        ids.map(|i| explicit.scores[i as usize])
    );
    let again = finish(exec.append_known_masked(&real, TokenChunk::all(&[]), mask)?)?;
    assert_eq!(exec.inference_work(), work);
    assert_eq!(exec.sampled_token(&again)?, Some(2));
    assert_eq!(
        delta(&before, &exec.inspect_backend(counts)?, "bitplane_screen"),
        0
    );
    assert!(
        finish(exec.append_known_masked(&fork, TokenChunk::all(&[]), vec![0; V / 64].into())?)
            .is_err()
    );
    let mut cancelled = exec.append_known(&fork, TokenChunk::all(&[2]))?;
    assert!(matches!(cancelled.poll_step(), CompletionPoll::Pending));
    cancelled.cancel()?;
    assert_eq!(exec.sampled_token(&fork)?, Some(winner));
    Ok(evidence)
}

fn typed<B: InferenceOps>(
    backend: &mut B,
    config: Vec<u8>,
    bytes: Vec<u8>,
    loader: LoaderLimits,
    policy: Policy,
) -> Result<ModelTypedWeights<B::Buffer>> {
    let digest = Sha256::digest(&config).into();
    let hash = Sha256::digest(&bytes).into();
    let request = ModelLoadRequest::discover(config, digest, &bytes, hash, loader, None)?;
    let mut task =
        ModelWeightLoadTask::begin_with_bitplane_head(request, policy).map_err(|e| e.cause)?;
    let mut provider = MemoryAssetProvider::new(bytes, LIMIT);
    let start = Instant::now();
    let mut retained_peak = 0;
    let mut waited_across_read = false;
    let result = loop {
        if let LoaderPoll::Ready(result) = task.poll_step(&mut provider, backend) {
            break result;
        }
        assert!(start.elapsed() < Duration::from_secs(60));
        let report = task.resource_report();
        if report.pending_requested_bytes > 0 && report.retained_source_bytes > 0 {
            waited_across_read = true;
            assert!(
                report.retained_source_bytes == (V * K) as u64
                    || report.retained_source_bytes == (V * K / 64) as u64
            );
        }
        let total = report.total_loader_bytes()?;
        retained_peak = retained_peak.max(total);
        assert!(total <= loader.max_retained_host_bytes);
    };
    assert_eq!(task.resource_report().total_loader_bytes()?, 0);
    let weights = result.map_err(|error| error.cause)?;
    if policy == WIDE_AUTO && backend.bitplane_head_layout().is_some() {
        assert!(retained_peak >= (V * (2 * K + 32 + 6 * K / 128)) as u64);
        assert!(waited_across_read);
    }
    assert_eq!(weights.inner().asset_sha256(), hash);
    Ok(weights)
}

fn options() -> BundleOptions {
    BundleOptions {
        loader: limits(),
        max_tokens: 32,
        tokenizer_hash: [0; 32],
        execution: SequenceExecutionOptions::default(),
    }
}

#[test]
fn bitplane_sequence_unsupported_device_and_foreign_lease() -> Result<()> {
    let cpu = || {
        CpuBackend::new(
            7,
            ResourceLimits {
                max_allocation_bytes: LIMIT,
                max_total_bytes: LIMIT,
                max_pending_operations: 32,
            },
        )
    };
    let mut backend = cpu();
    let (config, bytes) = safe(true, true);
    let weights = typed(&mut backend, config, bytes, limits(), WIDE_AUTO)?;
    assert!(weights.resolve(ModelWeightRole::TiedLmHead).is_ok());
    assert!(std::ptr::eq(
        weights.inner().buffer_for_role("token_embedding.codes")?,
        weights.inner().buffer_for_role("tied_lm_head.codes")?
    ));
    let bytes = weights.inner().owned_uploaded_bytes();
    assert!(matches!(
        SequenceExecutor::new(
            cpu(),
            weights,
            SequenceExecutionLimits {
                max_logical_tokens: 32
            }
        ),
        Err(ExecutorError::WrongBackend)
    ));
    assert_eq!(backend.resource_report().resident_weight_bytes, 0);
    let lane = Rc::new(RefCell::new(backend));
    let (config, weights) = safe(true, false);
    let model = finish(BundleLoadTask::new(
        Rc::clone(&lane),
        BundleSource::Safetensors { config, weights },
        options(),
    )?)?;
    assert_eq!(model.resident_bytes(), bytes);
    drop(model);
    let model = finish(BundleLoadTask::new_with_bitplane_head(
        lane,
        gguf(true),
        options(),
        WIDE_AUTO,
    )?)?;
    assert_eq!(model.resident_bytes(), bytes);
    Ok(())
}

#[test]
#[ignore = "requires native bitplane kernels"]
fn bitplane_sequence_rejects_incomplete_staging() -> Result<()> {
    let mut backend = device();
    for scales_first in [false, true] {
        let (config, mut bytes) = safe(true, scales_first);
        let end = bytes.len();
        if scales_first {
            bytes[end - 1] = 128;
        } else {
            bytes[end - 2..].copy_from_slice(&0x7c00_u16.to_le_bytes());
        }
        assert!(typed(&mut backend, config, bytes, limits(), WIDE_AUTO).is_err());
        assert_eq!(backend.resource_report().resident_weight_bytes, 0);
    }
    let (config, bytes) = safe(true, false);
    let peak = config.len() as u64 + (V * (2 * K + 32 + 6 * K / 128)) as u64;
    let short = LoaderLimits {
        max_retained_host_bytes: peak - 1,
        ..limits()
    };
    assert!(matches!(
        typed(&mut backend, config, bytes, short, WIDE_AUTO),
        Err(ExecutorError::ResourceLimit(_))
    ));
    assert_eq!(backend.resource_report().resident_weight_bytes, 0);
    let (config, bytes) = safe(true, true);
    let weights = typed(
        &mut backend,
        config,
        bytes,
        LoaderLimits {
            max_retained_host_bytes: peak,
            ..limits()
        },
        WIDE_AUTO,
    )?;
    let resident = weights.inner().owned_uploaded_bytes();
    drop(weights);
    let mut short_device = with_limits(ResourceLimits {
        max_allocation_bytes: resident - 1,
        max_total_bytes: resident - 1,
        max_pending_operations: 64,
    });
    let (config, bytes) = safe(true, true);
    assert!(matches!(
        typed(&mut short_device, config, bytes, limits(), WIDE_AUTO),
        Err(ExecutorError::ResourceLimit(_))
    ));
    assert_eq!(short_device.resource_report().resident_weight_bytes, 0);
    for during_upload in [false, true] {
        let (config, bytes) = safe(true, false);
        let digest = Sha256::digest(&config).into();
        let request = ModelLoadRequest::discover(
            config,
            digest,
            &bytes,
            Sha256::digest(&bytes).into(),
            limits(),
            None,
        )?;
        let mut task = ModelWeightLoadTask::begin_with_bitplane_head(request, WIDE_AUTO).unwrap();
        let mut provider = MemoryAssetProvider::new(bytes, LIMIT);
        let start = Instant::now();
        loop {
            assert!(matches!(
                task.poll_step(&mut provider, &mut backend),
                LoaderPoll::Pending
            ));
            let report = task.resource_report();
            if (during_upload && backend.resource_report().resident_weight_bytes == resident)
                || (!during_upload && report.decoded_f32_bytes > 0)
            {
                break;
            }
            assert!(start.elapsed() < Duration::from_secs(60));
        }
        if during_upload {
            // Enter publishing, submit the final fence, then abandon before polling it.
            for _ in 0..2 {
                assert!(matches!(
                    task.poll_step(&mut provider, &mut backend),
                    LoaderPoll::Pending
                ));
            }
        }
        if let Err(error) = task.cancel() {
            assert!(matches!(error.cause, ExecutorError::Unsupported(_)));
        }
        drop(task);
        finish(backend.fence()?)?;
        backend.poll_retired_fences()?;
        assert_eq!(backend.resource_report().resident_weight_bytes, 0);
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Via {
    Standalone,
    Bundle,
    Gguf,
}

fn wide_batch(exec: &Exec, lane: &RefCell<Device>, split: bool) -> Result<()> {
    let head = exec.prepared_head()?;
    assert_eq!(head.is_some(), split);
    let Some(head) = head else {
        return Ok(());
    };
    let mut gpu = lane.borrow_mut();
    let input = gpu.upload_f32(Shape::new(&[8, K as u64])?, &[1.; 8 * K])?;
    let mut ids = gpu.allocate_f32(Shape::new(&[8])?)?;
    let before = counts(&gpu);
    gpu.bitplane_argmax(&mut ids, &input, head, 8, None, None)?;
    assert_eq!(finish(gpu.read_f32_async(&ids)?)?, [16383.; 8]);
    let after = counts(&gpu);
    assert_eq!(delta(&before, &after, "bitplane_screen"), 1);
    assert_eq!(delta(&before, &after, "bitplane_final"), 1);
    assert_eq!(delta(&before, &after, "bitplane_linear"), 0);
    Ok(())
}

fn run(via: Via, tied: bool, policy: Policy) -> Result<(Vec<u32>, u64)> {
    let split = policy == WIDE_AUTO;
    if matches!(via, Via::Standalone) {
        let mut backend = device();
        let (config, bytes) = safe(tied, tied);
        let weights = typed(&mut backend, config, bytes, limits(), policy)?;
        let role = if tied {
            ModelWeightRole::TiedLmHead
        } else {
            ModelWeightRole::UntiedLmHead
        };
        assert_eq!(weights.resolve(role).is_err(), split);
        let bytes = weights.inner().owned_uploaded_bytes();
        assert_eq!(backend.resource_report().resident_weight_bytes, bytes);
        let mut exec = SequenceExecutor::new(
            backend,
            weights,
            SequenceExecutionLimits {
                max_logical_tokens: 32,
            },
        )?;
        assert_eq!(exec.prepared_head()?.is_some(), split);
        return Ok((exercise(&mut exec, tied, split)?, bytes));
    }
    let lane = Rc::new(RefCell::new(device()));
    let source = match via {
        Via::Bundle => {
            let (config, weights) = safe(tied, !tied);
            BundleSource::Safetensors { config, weights }
        }
        Via::Gguf => gguf(tied),
        Via::Standalone => unreachable!(),
    };
    let model = finish(BundleLoadTask::new_with_bitplane_head(
        Rc::clone(&lane),
        source,
        options(),
        policy,
    )?)?;
    let bytes = model.resident_bytes();
    assert_eq!(lane.borrow().resource_report().resident_weight_bytes, bytes);
    let mut session = model.open(SessionLimits { max_tokens: 32 })?;
    wide_batch(session.executor_mut()?, &lane, split)?;
    let evidence = exercise(session.executor_mut()?, tied, split)?;
    drop(session);
    drop(model);
    let fence = lane.borrow().fence()?;
    finish(fence)?;
    lane.borrow().poll_retired_fences()?;
    assert_eq!(lane.borrow().resource_report().resident_weight_bytes, 0);
    Ok((evidence, bytes))
}

fn verification_evidence(fixture: Fixture, policy: Policy) -> Result<Vec<u32>> {
    #[cfg(target_os = "linux")]
    let backend = Device::new_with_options(
        82,
        ResourceLimits {
            max_allocation_bytes: LIMIT,
            max_total_bytes: LIMIT,
            max_pending_operations: 64,
        },
        minifield_backend_cuda::CudaOptions {
            decode_graph: true,
            int8_decode: true,
            ..minifield_backend_cuda::CudaOptions::default()
        },
    )?;
    #[cfg(target_os = "macos")]
    let backend = device();
    let split = policy == WIDE_AUTO;
    let lane = Rc::new(RefCell::new(backend));
    let (config, weights) = safe_fixture(fixture, !matches!(fixture, Fixture::Tied));
    let model = finish(BundleLoadTask::new_with_kv_and_bitplane_head(
        Rc::clone(&lane),
        BundleSource::Safetensors { config, weights },
        options(),
        KvOptions {
            precision: KvPrecision::Int8G64,
            ..KvOptions::default()
        },
        policy,
    )?)?;
    let mut session = model.open(SessionLimits { max_tokens: 32 })?;
    let exec = session.executor_mut()?;
    assert_eq!(exec.prepared_head()?.is_some(), split);
    // No packed attention: convolution still admits a verified batch.
    assert!(exec.supports_batched_verification());
    let base = finish(exec.prefill(TokenChunk::all(&[2, 1]))?)?;
    let anchor = finish(exec.next_logits(&base)?)?;
    let winner = exec.sampled_token(&base)?.unwrap();
    if matches!(fixture, Fixture::NearTie) {
        assert!(anchor[1] > anchor[0]);
        assert_eq!(winner, 1);
    }
    let mut evidence = Vec::with_capacity(11 * (V + 1));
    evidence.push(winner);
    evidence.extend(anchor.iter().map(|score| score.to_bits()));
    let ids = [1, 2, 1, 2, 1, 2, 1, 2];
    let before = counts(&lane.borrow());
    let scores = finish(exec.verify_tokens(&base, &ids, VerifyReadout::Scores)?)?;
    let greedy = finish(exec.verify_tokens(&base, &ids, VerifyReadout::Greedy)?)?;
    let after = counts(&lane.borrow());
    assert_eq!(
        delta(&before, &after, "bitplane_linear"),
        16 * u64::from(split)
    );
    assert_eq!(
        delta(&before, &after, "packed_linear_gemv"),
        2 * u64::from(!split)
    );
    let mut serial = finish(exec.fork(&base)?)?;
    for (row, token) in ids.iter().enumerate() {
        serial = finish(exec.append_known(&serial, TokenChunk::all(&[*token]))?)?;
        let expected = finish(exec.next_logits(&serial)?)?;
        assert_eq!(scores.scores(row)?, expected);
        let id = greedy.greedy(row)?;
        assert_eq!(Some(id), exec.sampled_token(&serial)?);
        if matches!(fixture, Fixture::NearTie) {
            assert_eq!(id, token % 2);
        }
        evidence.push(id);
        evidence.extend(expected.into_iter().map(f32::to_bits));
    }
    // Keep an interior row, not the final draft. The first owned append starts
    // from full scores; the second has a deferred boundary on the split arm.
    let mut committed = finish(exec.commit_verified(greedy, 3)?)?;
    assert_eq!(committed.token_history(), [2, 1, 1, 2, 1]);
    let work = exec.inference_work();
    assert_eq!(finish(exec.next_logits(&committed)?)?, scores.scores(2)?);
    assert_eq!(exec.inference_work(), work);
    for _ in 0..2 {
        let token = exec.sampled_token(&committed)?.unwrap();
        let expected = finish(exec.append_known(&committed, TokenChunk::all(&[token]))?)?;
        committed = finish(exec.append_argmax(committed)?)?;
        assert_eq!(committed.token_history(), expected.token_history());
        let resumed = finish(exec.next_logits(&committed)?)?;
        assert_eq!(resumed, finish(exec.next_logits(&expected)?)?);
        evidence.push(exec.sampled_token(&committed)?.unwrap());
        evidence.extend(resumed.into_iter().map(f32::to_bits));
    }
    assert_eq!(finish(exec.next_logits(&base)?)?, anchor);
    let launches = counts(&lane.borrow());
    for name in ["int8_quantize", "int8_linear_dp4a"] {
        assert_eq!(launches.get(name).copied().unwrap_or_default(), 0);
    }
    #[cfg(target_os = "linux")]
    if split {
        assert_eq!(lane.borrow().graph_stats().captures, 0);
    }
    Ok(evidence)
}

#[test]
#[ignore = "requires native bitplane kernels"]
fn split_verification_matches_serial_decode_and_resumes_without_capture() -> Result<()> {
    for fixture in [Fixture::Tied, Fixture::Untied, Fixture::NearTie] {
        let canonical = verification_evidence(fixture, Policy::Disabled)?;
        let split = verification_evidence(fixture, WIDE_AUTO)?;
        assert_eq!(canonical, split);
    }
    Ok(())
}

#[test]
#[ignore = "requires native bitplane kernels"]
fn bitplane_sequence() -> Result<()> {
    for via in [Via::Standalone, Via::Bundle, Via::Gguf] {
        for tied in [false, true] {
            let (canonical, baseline) = run(via, tied, Policy::Disabled)?;
            let (narrow, bytes) = run(via, tied, Policy::Auto { expected_rows: 1 })?;
            assert_eq!(canonical, narrow);
            assert_eq!(baseline, bytes);
            let (split, assigned) = run(via, tied, WIDE_AUTO)?;
            assert_eq!(canonical, split);
            let saving = if matches!(via, Via::Gguf) {
                0
            } else {
                K / 128 * 2
            };
            assert_eq!(assigned, baseline + (V * (32 - saving)) as u64);
        }
    }
    Ok(())
}
