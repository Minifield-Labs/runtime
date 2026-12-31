//! Compare cached appends with an uncached, block-masked dense forward.

use super::super::{BatchInput, BatchReadout, BatchSlot, DecodeBatch, pages::PAGE_ROWS};
use super::{
    CompletionPoll, CpuBackend, Digest, HashMap, InferenceCompletion, LayerCache, LoaderLimits,
    LoaderPoll, MemoryAssetProvider, ModelWeightPlan, RESOURCES, SequenceExecutionLimits,
    SequenceExecutionOptions, SequenceExecutor, SequenceOutput, SequencePrefix, Sha256,
    WeightFormat, close,
};
use crate::sequence::{config::parse_append_object, weights::Branches};
use crate::{InferenceWork, KvOptions, KvPrecision, LoadRequest, WeightLoadTask};
use minifield_engine_api::{InferenceOps, Result};
use serde_json::json;
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

const H: usize = 6;
const F: usize = 9;
const D: usize = 4;
const Q: usize = 2 * D;
const LAYERS: usize = 5;
const EPS: f32 = 1e-5;

type Tensors = BTreeMap<String, (Vec<usize>, Vec<f32>)>;

fn values(mut seed: u16, count: usize, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|_| {
            seed = seed.wrapping_mul(25_173).wrapping_add(13_849);
            (f32::from(seed >> 8) - 127.5) * scale
        })
        .collect()
}

fn tensors() -> Tensors {
    let mut tensors = Tensors::new();
    let mut add = |name: String, shape: Vec<usize>| {
        let seed = u16::try_from(tensors.len() + 1).expect("small inventory");
        let mut data = values(seed, shape.iter().product(), 0.002);
        if name.ends_with("norm.weight") {
            for x in &mut data {
                *x += 1.0;
            }
        }
        tensors.insert(name, (shape, data));
    };
    for suffix in ["weight", "bias"] {
        add(format!("embedding_norm.{suffix}"), vec![H]);
    }
    for i in 0..LAYERS {
        for (role, rows, cols) in [
            ("operator_norm", H, 0),
            ("ffn_norm", H, 0),
            ("self_attn.q_proj", Q, H),
            ("self_attn.k_proj", D, H),
            ("self_attn.v_proj", D, H),
            ("self_attn.out_proj", H, Q),
            ("feed_forward.w1", F, H),
            ("feed_forward.w2", H, F),
        ] {
            let name = format!("layers.{i}.{role}");
            let shape = if cols == 0 {
                vec![rows]
            } else {
                vec![rows, cols]
            };
            add(format!("{name}.weight"), shape);
            if role != "self_attn.k_proj" {
                add(format!("{name}.bias"), vec![rows]);
            }
        }
    }
    tensors
}

fn load<B: InferenceOps>(
    mut backend: B,
    tensors: &Tensors,
    kv: KvOptions,
) -> Result<SequenceExecutor<B>> {
    let config = json!({
        "hidden_size":H, "intermediate_size":F, "block_auto_adjust_ff_dim":false,
        "num_attention_heads":2, "num_key_value_heads":1, "head_dim":D,
        "num_hidden_layers":LAYERS, "layer_types":vec!["full_attention"; LAYERS],
        "max_position_embeddings":80, "dtype":"float32", "use_cache":true,
        "norm_eps":EPS, "block_norm_eps":EPS, "norm_style":"pre_norm", "qk_norm":false,
        "attention_visibility":"append", "position_embedding":"absolute",
        "normalization":"layer_norm", "attention_bias":["q","v","out"],
        "feed_forward_activation":"gelu", "feed_forward_bias":true
    });
    let plan = ModelWeightPlan::build(
        parse_append_object(config.as_object().expect("sequence"))?,
        "audio.sequence.",
        WeightFormat::Dense,
        &HashMap::new(),
        true,
        Branches::Append,
    )?;
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, (shape, values)) in tensors {
        let begin = data.len();
        data.extend(values.iter().flat_map(|x| x.to_le_bytes()));
        header.insert(
            format!("audio.sequence.model.{name}"),
            json!({"dtype":"F32", "shape":shape, "data_offsets":[begin,data.len()]}),
        );
    }
    let header = serde_json::to_vec(&header).expect("header");
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(data);
    let size = bytes.len() as u64;
    let config_bytes = serde_json::to_vec(&config).expect("config");
    let mut task = WeightLoadTask::begin(LoadRequest {
        config_name: plan.generic_plan().config_name.clone(),
        expected_config_sha256: Sha256::digest(&config_bytes).into(),
        config_bytes,
        expected_asset_sha256: Sha256::digest(&bytes).into(),
        declared_asset_bytes: size,
        plan: plan.generic_plan().clone(),
        limits: LoaderLimits {
            max_asset_bytes: size,
            max_header_bytes: size,
            max_source_tensor_bytes: size,
            max_retained_host_bytes: size * 8,
            max_tensor_name_bytes: 256,
            max_tensors: 128,
            max_rank: 2,
        },
    })
    .map_err(|error| error.cause)?;
    let mut source = MemoryAssetProvider::new(bytes, size);
    let start = Instant::now();
    loop {
        if let LoaderPoll::Ready(result) = task.poll_step(&mut source, &mut backend) {
            return SequenceExecutor::new_with_kv_options(
                backend,
                plan.bind(result.map_err(|error| error.cause)?)?,
                SequenceExecutionLimits {
                    max_logical_tokens: 80,
                },
                SequenceExecutionOptions::default(),
                kv,
            );
        }
        assert!(start.elapsed() < Duration::from_secs(60));
    }
}

fn norm(x: &[f32], w: &Tensors, name: &str) -> Vec<f32> {
    let gain = &w[&format!("{name}.weight")].1;
    let bias = &w[&format!("{name}.bias")].1;
    let width = f32::from(u16::try_from(H).expect("small width"));
    let mean = x.iter().sum::<f32>() / width;
    let variance = x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / width;
    (0..H)
        .map(|j| (x[j] - mean) / (variance + EPS).sqrt() * gain[j] + bias[j])
        .collect()
}

fn dot(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

// Integrate the normal density using its positive-term series on these small inputs.
fn gelu(x: f32) -> f32 {
    let mut term = x;
    let mut sum = x;
    for n in 1..=16_u16 {
        term *= x * x / f32::from(2 * n + 1);
        sum += term;
    }
    x * (0.5 + sum * (-0.5 * x * x).exp() / std::f32::consts::TAU.sqrt())
}

fn attend(query: &[f32], keys: &[f32], values: &[f32]) -> Vec<f32> {
    let mut output = Vec::with_capacity(Q);
    let width = f32::from(u16::try_from(D).expect("small head"));
    for head in query.chunks_exact(D) {
        let scaled = std::array::from_fn::<_, D, _>(|j| head[j] / width.sqrt());
        let mut scores: Vec<_> = keys.chunks_exact(D).map(|k| dot(&scaled, k)).collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for score in &mut scores {
            *score = (*score - max).exp();
        }
        let total = scores.iter().sum::<f32>();
        for j in 0..D {
            output.push(
                scores
                    .iter()
                    .enumerate()
                    .map(|(i, p)| p / total * values[i * D + j])
                    .sum(),
            );
        }
    }
    output
}

fn finish<C: InferenceCompletion>(mut task: C) -> C::Output {
    let start = Instant::now();
    loop {
        if let CompletionPoll::Ready(result) = task.poll_step() {
            return result.expect("completion");
        }
        assert!(start.elapsed() < Duration::from_secs(60));
    }
}

fn check_cache<B: InferenceOps>(
    exec: &SequenceExecutor<B>,
    layer: &LayerCache<B>,
    keys: &[f32],
    values: &[f32],
) {
    let LayerCache::Attention { pages, length } = layer else {
        panic!("expected dense pages")
    };
    assert_eq!(*length, (keys.len() / D) as u64);
    assert_eq!(pages.end, *length);
    let chunk = usize::try_from(PAGE_ROWS).expect("page") * D;
    for (index, (k, v)) in keys.chunks(chunk).zip(values.chunks(chunk)).enumerate() {
        let page = pages.page(index as u64).expect("retained page");
        for (expected, tensor) in [(k, &page.key), (v, &page.value)] {
            let read = exec
                .inspect_backend(|b| b.read_f32_async(&tensor.buffer))
                .expect("backend")
                .expect("read");
            close(expected, &finish(read)[..expected.len()]);
        }
    }
}

fn compare<B: InferenceOps>(
    exec: &SequenceExecutor<B>,
    w: &Tensors,
    blocks: &[&[f32]],
    prefix: &SequencePrefix<B>,
    hidden: &[f32],
) {
    let mut rows: Vec<_> = blocks
        .iter()
        .flat_map(|block| block.chunks_exact(H).map(<[f32]>::to_vec))
        .collect();
    let mut end = 0;
    let mut visible = Vec::new();
    for block in blocks {
        end += block.len() / H;
        visible.resize(end, end * D);
    }
    assert_eq!(prefix.logical_length(), end as u64);
    assert!(prefix.token_history().is_empty());
    for i in 0..LAYERS {
        let linear = |role: &str, x: &[f32]| -> Vec<f32> {
            let name = format!("layers.{i}.{role}");
            let bias = w.get(&format!("{name}.bias"));
            w[&format!("{name}.weight")]
                .1
                .chunks_exact(x.len())
                .enumerate()
                .map(|(j, row)| dot(x, row) + bias.map_or(0.0, |b| b.1[j]))
                .collect()
        };
        let normalized: Vec<_> = rows
            .iter()
            .map(|x| norm(x, w, &format!("layers.{i}.operator_norm")))
            .collect();
        let project = |role| {
            normalized
                .iter()
                .flat_map(|x| linear(role, x))
                .collect::<Vec<_>>()
        };
        let keys = project("self_attn.k_proj");
        let values = project("self_attn.v_proj");
        check_cache(exec, &prefix.storage.layers[i], &keys, &values);
        for ((row, input), &limit) in rows.iter_mut().zip(normalized).zip(&visible) {
            let query = linear("self_attn.q_proj", &input);
            let context = attend(&query, &keys[..limit], &values[..limit]);
            for (v, update) in row.iter_mut().zip(linear("self_attn.out_proj", &context)) {
                *v += update;
            }
            let normalized = norm(row, w, &format!("layers.{i}.ffn_norm"));
            let mut expanded = linear("feed_forward.w1", &normalized);
            for v in &mut expanded {
                *v = gelu(*v);
            }
            for (v, update) in row.iter_mut().zip(linear("feed_forward.w2", &expanded)) {
                *v += update;
            }
        }
    }
    let start = end - blocks.last().expect("block").len() / H;
    let expected: Vec<_> = rows[start..]
        .iter()
        .flat_map(|x| norm(x, w, "embedding_norm"))
        .collect();
    close(&expected, hidden);
}

fn exercise<B: InferenceOps>(exec: &SequenceExecutor<B>, w: &Tensors) {
    let append = |prefix: Option<&SequencePrefix<B>>, blocks: &[&[f32]]| {
        let block = blocks.last().expect("block");
        let before = exec.inference_work();
        let mut task = exec
            .forward_embeddings(prefix, block.to_vec(), SequenceOutput::Hidden)
            .expect("append");
        assert!(matches!(task.poll_step(), CompletionPoll::Pending));
        assert_eq!(exec.inference_work(), before, "must yield between layers");
        let result = finish(task);
        let state = result.prefix.expect("cache");
        let rows = block.len() / H;
        let total = usize::try_from(state.logical_length()).expect("length");
        let flops = 4 * LAYERS * rows * (H * (Q + D + F) + Q * total);
        assert_eq!(
            exec.inference_work().since(before),
            InferenceWork {
                forward_passes: 1,
                token_positions_processed: rows as u64,
                estimated_flops: flops as u128,
            }
        );
        compare(exec, w, blocks, &state, &result.hidden);
        (state, result.hidden)
    };
    let first = values(111, 31 * H, 0.01);
    let second = values(222, 35 * H, 0.01);
    let last = values(333, H, 0.01);
    let (base, original) = append(None, &[&first]);
    let saved = exec.snapshot_state(&base).expect("snapshot");
    let mut cancelled = exec
        .forward_embeddings(Some(&base), second.clone(), SequenceOutput::Hidden)
        .expect("staged");
    assert!(matches!(cancelled.poll_step(), CompletionPoll::Pending));
    cancelled.cancel().expect("cancel");
    let (left, a) = append(Some(&base), &[&first, &second]);
    let mut other = second.clone();
    *other.last_mut().expect("last") += 3.0;
    let restored = exec.restore_state(&saved).expect("restore");
    let (right, b) = append(Some(&restored), &[&first, &other]);
    assert_ne!(a[..H], b[..H]);
    append(Some(&left), &[&first, &second, &last]);
    append(Some(&right), &[&first, &other, &last]);
    compare(exec, w, &[&first], &saved, &original);
    let mut changed = first;
    *changed.last_mut().expect("last") -= 3.0;
    let (new_base, new_rows) = append(None, &[&changed]);
    assert_ne!(original[..H], new_rows[..H]);
    let (_, continuation) = append(Some(&new_base), &[&changed, &second]);
    assert_ne!(a[..H], continuation[..H]);
}

#[test]
fn masked_dense_and_restored_branches() {
    let cpu = || CpuBackend::new(1, RESOURCES);
    let mut w = tensors();
    let exec = load(cpu(), &w, KvOptions::default()).expect("encoder");
    assert!(exec.encode_embeddings(vec![1.0; H], vec![1]).is_err());
    let slot = || BatchSlot {
        executor: &exec,
        prefix: None,
        input: BatchInput::Embedding(vec![1.0; H]),
        readout: BatchReadout::Hidden,
    };
    assert!(DecodeBatch::start(vec![slot(), slot()]).is_err());
    assert!(
        load(
            cpu(),
            &w,
            KvOptions {
                precision: KvPrecision::Int8G64,
                ..KvOptions::default()
            }
        )
        .is_err()
    );
    exercise(&exec, &w);
    for name in [
        "embedding_norm.bias",
        "layers.0.operator_norm.bias",
        "layers.0.ffn_norm.bias",
    ] {
        let removed = w.remove(name).expect("bias");
        assert!(load(cpu(), &w, KvOptions::default()).is_err());
        w.insert(name.into(), removed);
    }
    for (name, shape) in [
        ("layers.0.self_attn.k_proj.bias", vec![D]),
        ("layers.0.feed_forward.w3.weight", vec![F, H]),
    ] {
        let values = vec![0.0; shape.iter().product()];
        w.insert(name.into(), (shape, values));
        assert!(load(cpu(), &w, KvOptions::default()).is_err());
        w.remove(name);
    }
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires native CUDA"]
fn cuda_masked_dense_and_restored_branches() {
    use minifield_backend_cuda::CudaBackend;
    assert!(std::env::var_os("MINIFIELD_REQUIRE_GPU").is_some());
    let w = tensors();
    let backend = CudaBackend::new(1, RESOURCES).expect("CUDA");
    let exec = load(backend, &w, KvOptions::default()).expect("encoder");
    exercise(&exec, &w);
    let counts = exec
        .inspect_backend(CudaBackend::dispatch_counts)
        .expect("dispatches");
    assert!(counts["attention"] > 0 && counts["layer_norm"] > 0 && counts["gelu"] > 0);
}
