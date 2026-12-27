#![allow(clippy::expect_used)]

use super::{AudioEncoder, AudioRows};
use crate::{
    LoadRequest, LoaderLimits, LoaderPoll, SequenceExecutionLimits, SequenceExecutionOptions,
    SequenceExecutor, WeightLoadTask,
    loaders::safetensors::inspect,
    session::{media::MediaWeights, schema::BundlePlan},
};
use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{
    CompletionPoll, ExecutorError, InferenceCompletion, InferenceOps, MemoryAssetProvider,
    ResourceLimits, Shape,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{cell::RefCell, rc::Rc};

const KERNELS: [[f32; 18]; 3] = [
    [
        0.08, -0.11, 0.19, 0.2, 0.72, 0.33, 0.05, 0.12, 0.17, -0.16, 0.13, 0.14, 0.1, -0.51, 0.16,
        0.02, -0.08, -0.24,
    ],
    [
        0.01, 0.18, 0.17, 0.1, 0.85, 0.23, -0.07, 0.11, 0.15, 0.07, 0.09, -0.12, 0.15, 0.56, -0.13,
        0.14, 0.09, 0.23,
    ],
    [
        -0.08, 0.12, 0.22, 0.19, 0.73, 0.17, 0.12, -0.09, 0.02, 0.04, -0.07, 0.14, -0.21, 0.69,
        0.23, 0.05, 0.07, -0.08,
    ],
];
const CONV_BIAS: [[f32; 2]; 3] = [[0.14, -0.32], [-0.12, 0.19], [0.23, 0.18]];
const MIX: [[f32; 4]; 2] = [[0.71, -0.21, 0.42, 0.69], [0.28, 0.82, 0.72, -0.19]];
const MIX_BIAS: [[f32; 2]; 2] = [[0.39, -0.18], [0.14, 0.23]];
const OUT: [f32; 16] = [
    0.42, -0.13, 0.21, 0.39, 0.27, 0.17, 0.08, -0.17, -0.22, 0.41, -0.51, 0.03, 0.21, 0.32, 0.71,
    0.12,
];
const OUT_BIAS: [f32; 4] = [0.17, -0.23, -0.12, 0.37];
const SCALE: [f32; 4] = [1.8, -0.29, 1.35, 0.54];
const SHIFT: [f32; 4] = [-0.27, 0.81, 0.29, -0.24];
const EPSILON: f32 = 0.035;
const FIRST: [f32; 12] = [
    0.32, 0.72, -0.18, 0.19, -0.41, 0.25, 0.71, -0.38, 0.21, -0.62, 0.41, 0.18,
];
const FIRST_BIAS: [f32; 3] = [0.25, -0.36, 0.45];
const SECOND: [f32; 12] = [
    -0.39, 0.26, 0.11, 0.32, -0.51, 0.29, 0.61, 0.33, 0.18, -0.73, 0.41, 0.57,
];
const SECOND_BIAS: [f32; 4] = [0.23, -0.43, 0.38, -0.19];

struct Asset {
    header: Value,
    data: Vec<u8>,
}

impl Asset {
    fn add(&mut self, name: &str, dtype: &str, dims: &[usize], bytes: &[u8]) {
        let start = self.data.len();
        self.data.extend_from_slice(bytes);
        self.header[name] =
            json!({"dtype":dtype,"shape":dims,"data_offsets":[start,self.data.len()]});
    }

    fn dense(&mut self, name: &str, dims: &[usize], values: &[f32]) {
        assert_eq!(dims.iter().product::<usize>(), values.len());
        let data: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.add(name, "F32", dims, &data);
    }

    fn biased(&mut self, name: &str, dims: &[usize], values: &[f32], bias: &[f32]) {
        self.dense(&format!("{name}.weight"), dims, values);
        self.dense(&format!("{name}.bias"), &[bias.len()], bias);
    }

    fn sequence(&mut self, prefix: &str) {
        let root = prefix.is_empty();
        if root {
            self.dense("model.embed_tokens.weight", &[3, 4], &FIRST);
        }
        self.dense(
            &format!("{prefix}model.embedding_norm.weight"),
            &[4],
            &SCALE,
        );
        for index in 0..if root { 1 } else { 2 } {
            let layer = format!("{prefix}model.layers.{index}");
            for norm in ["operator_norm", "ffn_norm"] {
                self.dense(&format!("{layer}.{norm}.weight"), &[4], &SCALE);
            }
            for role in ["w1", "w2", "w3"] {
                self.dense(
                    &format!("{layer}.feed_forward.{role}.weight"),
                    &[4, 4],
                    &OUT,
                );
            }
            if index == 0 {
                self.dense(
                    &format!("{layer}.conv.in_proj.weight"),
                    &[12, 4],
                    &OUT.repeat(3),
                );
                self.dense(&format!("{layer}.conv.conv.weight"), &[4, 1, 3], &SECOND);
                self.dense(&format!("{layer}.conv.out_proj.weight"), &[4, 4], &OUT);
            } else {
                for role in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                    self.dense(&format!("{layer}.self_attn.{role}.weight"), &[4, 4], &OUT);
                }
                for role in ["q_layernorm", "k_layernorm"] {
                    self.dense(&format!("{layer}.self_attn.{role}.weight"), &[4], &SCALE);
                }
            }
        }
    }

    fn stem(&mut self) {
        for (index, name) in ["conv_in", "conv_mid", "conv_end"].into_iter().enumerate() {
            self.biased(
                &format!("audio.downsampler.{name}"),
                &[2, 1, 3, 3],
                &KERNELS[index],
                &CONV_BIAS[index],
            );
        }
        for (index, name) in ["lin_mid", "lin_end"].into_iter().enumerate() {
            self.biased(
                &format!("audio.downsampler.{name}"),
                &[2, 2],
                &MIX[index],
                &MIX_BIAS[index],
            );
        }
        self.biased("audio.downsampler.lin_out", &[4, 4], &OUT, &OUT_BIAS);
    }

    fn finish(self) -> Vec<u8> {
        let header = serde_json::to_vec(&self.header).expect("header");
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(self.data);
        bytes
    }
}

fn geometry() -> Value {
    json!({"hidden_size":4,"intermediate_size":4,"num_attention_heads":1,"num_key_value_heads":1,
           "vocab_size":3,"num_hidden_layers":1,"layer_types":["conv"],"conv_width":3,
           "block_auto_adjust_ff_dim":false,"dtype":"float32","tie_word_embeddings":true,
           "norm_eps":0.00001,"block_norm_eps":0.00001,"rope_theta":10000.0,
           "max_position_embeddings":32})
}

enum Path {
    Stem,
    Projected,
    Nested { causal: bool },
    Packed(Vec<u8>),
}

fn fixture(path: Path) -> (AudioEncoder<CpuBackend>, Rc<RefCell<CpuBackend>>) {
    let mut asset = Asset {
        header: json!({}),
        data: Vec::new(),
    };
    let mut root = geometry();
    asset.sequence("");
    if !matches!(path, Path::Packed(_)) {
        root["audio"] = json!({"mel_bins":11,"downsampler":{"stem_channels":2,"output_size":4}});
        asset.stem();
    }
    if matches!(path, Path::Projected | Path::Packed(_)) {
        if let Path::Packed(codes) = path {
            root["audio"] = json!({"mel_bins":128});
            asset.header["__metadata__"] = json!({"format":"minifield.mixed.v1",
                "tensor_quantization":json!({"audio.projector.linear1.weight":"int8-v1"}).to_string()});
            asset.biased("audio.projector.norm", &[128], &[1.3; 128], &[0.4; 128]);
            asset.add(
                "audio.projector.linear1.weight.codes",
                "U8",
                &[3, 128],
                &codes,
            );
            asset.add(
                "audio.projector.linear1.weight.scales",
                "F16",
                &[3, 1],
                &[0, 0x30, 0, 0x34, 0, 0x38],
            );
            asset.dense("audio.projector.linear1.bias", &[3], &FIRST_BIAS);
        } else {
            asset.biased("audio.projector.norm", &[4], &SCALE, &SHIFT);
            asset.biased("audio.projector.linear1", &[3, 4], &FIRST, &FIRST_BIAS);
        }
        root["audio"]["projector"] = json!({"hidden_size":3,"norm_eps":EPSILON});
        asset.biased("audio.projector.linear2", &[4, 3], &SECOND, &SECOND_BIAS);
    } else if let Path::Nested { causal } = path {
        let mut nested = geometry();
        nested["vocab_size"] = json!(0);
        nested["tie_word_embeddings"] = json!(false);
        nested["layer_types"] = json!(["conv", "full_attention"]);
        nested["num_hidden_layers"] = json!(2);
        nested["use_cache"] = json!(causal);
        root["audio"]["sequence"] = nested;
        asset.sequence("audio.sequence.");
    }
    load(serde_json::to_vec(&root).expect("config"), asset.finish())
}

fn load(config: Vec<u8>, bytes: Vec<u8>) -> (AudioEncoder<CpuBackend>, Rc<RefCell<CpuBackend>>) {
    let limits = LoaderLimits {
        max_asset_bytes: 1 << 20,
        max_header_bytes: 1 << 16,
        max_source_tensor_bytes: 1 << 16,
        max_retained_host_bytes: 1 << 20,
        max_tensor_name_bytes: 256,
        max_tensors: 128,
        max_rank: 4,
    };
    let stored = inspect(config.len(), &bytes, limits).expect("inspect");
    let bundle = BundlePlan::safetensors(
        &config,
        &stored.header.parsed,
        stored.format,
        stored.quantization,
        limits,
    )
    .expect("schema");
    let request = LoadRequest {
        config_name: "sequence".into(),
        expected_config_sha256: Sha256::digest(&config).into(),
        config_bytes: config,
        declared_asset_bytes: bytes.len() as u64,
        expected_asset_sha256: Sha256::digest(&bytes).into(),
        plan: bundle.merged().expect("plan"),
        limits,
    };
    let mut reader = MemoryAssetProvider::new(bytes, 1 << 20);
    let mut backend = CpuBackend::new(
        71,
        ResourceLimits {
            max_allocation_bytes: 1 << 20,
            max_total_bytes: 8 << 20,
            max_pending_operations: 16,
        },
    );
    let mut task = WeightLoadTask::begin_checked(request, Some(stored.header)).expect("begin");
    let mut typed = (0..512)
        .find_map(|_| match task.poll_step(&mut reader, &mut backend) {
            LoaderPoll::Pending => None,
            LoaderPoll::Ready(result) => Some(result.expect("typed weights")),
        })
        .expect("bounded load");
    let backend = Rc::new(RefCell::new(backend));
    let mut config = bundle.audio.expect("audio config");
    let sequence = config.sequence.take().map(|plan| {
        let inner = typed.take_plan(plan.generic_plan()).expect("tower");
        SequenceExecutor::new_shared(
            Rc::clone(&backend),
            plan.bind(inner).expect("bind"),
            SequenceExecutionLimits {
                max_logical_tokens: 32,
            },
            SequenceExecutionOptions::default(),
        )
        .expect("executor")
    });
    let inner = typed.take_plan(bundle.media.generic_plan()).expect("media");
    let weights = MediaWeights::bind(bundle.media, inner, Rc::clone(&backend)).expect("bindings");
    (
        AudioEncoder::new(config, sequence, Rc::new(weights)).expect("encoder"),
        backend,
    )
}

fn frames(count: u16) -> Vec<Vec<f32>> {
    (0..count)
        .map(|t| {
            (0..11_u16)
                .map(|m| 0.13 * f32::from(t) - 0.09 * f32::from(m) + 0.04 * f32::from((t * m) % 7))
                .collect()
        })
        .collect()
}

fn finish<C: InferenceCompletion>(mut task: C) -> C::Output {
    (0..256)
        .find_map(|_| match task.poll_step() {
            CompletionPoll::Pending => None,
            CompletionPoll::Ready(result) => Some(result.expect("completion")),
        })
        .expect("bounded progress")
}

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && (a - b).abs() < 1e-5,
            "element {index}: {a} != {b}"
        );
    }
}

fn affine(input: &[f32], weights: &[f32], bias: &[f32]) -> Vec<f32> {
    weights
        .chunks_exact(input.len())
        .zip(bias)
        .map(|(row, b)| row.iter().zip(input).map(|(w, x)| w * x).sum::<f32>() + b)
        .collect()
}

// The reference keeps [time][frequency][channel] throughout, with no NCHW transposes.
fn reference_stem(input: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let mut grid: Vec<Vec<Vec<f32>>> = input
        .iter()
        .map(|row| row.iter().map(|&x| vec![x]).collect())
        .collect();
    for stage in 0..3 {
        let mut next = Vec::new();
        for t in (0..grid.len()).step_by(2) {
            let mut row = Vec::new();
            for m in (0..grid[0].len()).step_by(2) {
                let mut channels = CONV_BIAS[stage];
                for (c, sum) in channels.iter_mut().enumerate() {
                    for (dt, frame) in grid
                        .iter()
                        .enumerate()
                        .take(t + 2)
                        .skip(t.saturating_sub(1))
                    {
                        for (dm, bins) in frame
                            .iter()
                            .enumerate()
                            .take(m + 2)
                            .skip(m.saturating_sub(1))
                        {
                            let tap = 3 * (dm + 1 - m) + (dt + 1 - t);
                            *sum +=
                                bins[if stage == 0 { 0 } else { c }] * KERNELS[stage][9 * c + tap];
                        }
                    }
                }
                let mixed = if stage == 0 {
                    channels.to_vec()
                } else {
                    affine(&channels, &MIX[stage - 1], &MIX_BIAS[stage - 1])
                };
                row.push(mixed.into_iter().map(|x| x / (1.0 + (-x).exp())).collect());
            }
            next.push(row);
        }
        grid = next;
    }
    grid.iter()
        .map(|row| {
            let flat = [row[0][0], row[1][0], row[0][1], row[1][1]];
            affine(&flat, &OUT, &OUT_BIAS)
        })
        .collect()
}

fn reference_project(input: &[f32]) -> Vec<f32> {
    let mean = input.iter().sum::<f32>() / 4.0;
    let variance = input.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / 4.0;
    let norm: Vec<_> = input
        .iter()
        .enumerate()
        .map(|(i, x)| (x - mean) / (variance + EPSILON).sqrt() * SCALE[i] + SHIFT[i])
        .collect();
    let mut hidden = affine(&norm, &FIRST, &FIRST_BIAS);
    for value in &mut hidden {
        // Independent normal CDF by midpoint quadrature, not a tanh approximation.
        let step = f64::from(*value) / 1024.0;
        let area = (0..1024)
            .map(|i| (-0.5 * ((f64::from(i) + 0.5) * step).powi(2)).exp())
            .sum::<f64>()
            * step;
        #[allow(clippy::cast_possible_truncation)]
        let cdf = (0.5 + area / std::f64::consts::TAU.sqrt()) as f32;
        *value *= cdf;
    }
    affine(&hidden, &SECOND, &SECOND_BIAS)
}

#[test]
fn odd_time_and_bins_preserve_channel_order_and_project_every_row() {
    let input = frames(19);
    let stem = reference_stem(&input);
    let projected: Vec<_> = stem.iter().flat_map(|row| reference_project(row)).collect();
    for (path, expected) in [(Path::Stem, stem.concat()), (Path::Projected, projected)] {
        let (audio, _) = fixture(path);
        let result = finish(audio.begin(None, input.clone(), 0).expect("begin"));
        assert_eq!(result.stable_rows, 2);
        assert!(result.pre_edge.is_none() && result.prefix.is_none());
        close(&result.rows, &expected);
    }
}

#[test]
fn rejects_bad_frames_before_dispatch_and_retires_an_abandoned_stage() {
    let (audio, backend) = fixture(Path::Projected);
    let before = backend.borrow().resource_report();
    for input in [
        vec![],
        vec![vec![1.0; 10]],
        vec![vec![0.0; 11], vec![f32::NAN; 11]],
        vec![vec![f32::INFINITY; 11]],
    ] {
        assert!(audio.begin(None, input, 0).is_err());
    }
    assert_eq!(backend.borrow().resource_report(), before);
    let mut pending = audio.begin(None, frames(9), 0).expect("begin");
    assert!(matches!(pending.poll_step(), CompletionPoll::Pending));
    drop(pending);
    backend.borrow().poll_retired_fences().expect("retirement");
    assert_eq!(backend.borrow().resource_report(), before);
    let mut stale = audio.begin(None, frames(9), 0).expect("begin");
    backend
        .borrow_mut()
        .advance_generation()
        .expect("generation");
    assert!(matches!(
        stale.poll_step(),
        CompletionPoll::Ready(Err(ExecutorError::StaleBuffer))
    ));
}

#[test]
fn cancelling_fenced_or_reading_audio_discards_the_stage_and_allows_retry() {
    let (audio, backend) = fixture(Path::Stem);
    let before = backend.borrow().resource_report();
    for polls in [1, 2] {
        let mut task = audio.begin(None, frames(9), 0).expect("begin");
        for _ in 0..polls {
            assert!(matches!(task.poll_step(), CompletionPoll::Pending));
        }
        let active = backend.borrow().resource_report();
        assert_eq!(active.pending_operations, 1);
        assert_eq!(active.pending_operation_bytes > 0, polls == 2);
        task.cancel().expect("cancel submitted audio");
        assert_eq!(backend.borrow().resource_report(), before);
        assert!(matches!(
            task.poll_step(),
            CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
        ));
    }
    let input = frames(9);
    let expected = reference_stem(&input).concat();
    let retry = finish(audio.begin(None, input, 0).expect("retry"));
    close(&retry.rows, &expected);
}

#[test]
fn mixed_signed_projection_and_gather_match_independently_decoded_weights() {
    let codes: Vec<u8> = (0..384)
        .map(|i| i8::try_from((i * 7) % 23 - 11).expect("code").to_ne_bytes()[0])
        .collect();
    let decoded: Vec<f32> = codes
        .iter()
        .enumerate()
        .map(|(i, &code)| f32::from(i8::from_ne_bytes([code])) * [0.125, 0.25, 0.5][i / 128])
        .collect();
    let (audio, _) = fixture(Path::Packed(codes));
    let weights = &audio.weights;
    let name = "audio.projector.linear1.weight";
    let input: Vec<f32> = (0..256_u16)
        .map(|i| f32::from(i % 13) / 16.0 - 0.25)
        .collect();
    let task = weights
        .record(6, |backend, scratch| {
            scratch.push(backend.upload_f32(Shape::new(&[2, 128])?, &input)?);
            weights.linear(backend, name, &scratch[0], 2)
        })
        .expect("packed projection");
    let expected: Vec<_> = input
        .chunks_exact(128)
        .flat_map(|row| affine(row, &decoded, &FIRST_BIAS))
        .collect();
    close(&finish(task), &expected);
    let task = weights
        .record(256, |backend, _| weights.gather(backend, name, &[2, 0]))
        .expect("gather");
    close(&finish(task), &[&decoded[256..], &decoded[..128]].concat());
}

fn positions(rows: &AudioRows<CpuBackend>) -> (u64, u64) {
    (
        rows.pre_edge
            .as_ref()
            .map_or(0, crate::SequencePrefix::logical_length),
        rows.prefix
            .as_ref()
            .map_or(0, crate::SequencePrefix::logical_length),
    )
}

#[test]
fn narrower_audio_views_preserve_checkpoints_without_sharing_owners() {
    let (audio, _) = fixture(Path::Nested { causal: true });
    let narrow = audio.limited_view(2).expect("two encoded rows");
    let partial = finish(narrow.begin(None, frames(9), 0).expect("partial"));
    let source = partial.pre_edge.as_ref();
    let other = narrow
        .limited_view(5)
        .expect("keep the smaller component cap");
    assert!(matches!(
        other.begin(None, frames(17), 0),
        Err(ExecutorError::OutOfBounds(_))
    ));
    assert!(matches!(
        other.begin(source, frames(16), 1),
        Err(ExecutorError::WrongBackend)
    ));
    let appended = finish(narrow.begin(source, frames(16), 1).expect("own checkpoint"));
    let full = finish(audio.begin(None, frames(16), 0).expect("resident"));
    close(&appended.rows, &full.rows[4..]);
}

#[test]
fn nested_causal_cache_excludes_halo_and_replaces_provisional_row() {
    let (audio, _) = fixture(Path::Nested { causal: true });
    let partial = finish(audio.begin(None, frames(9), 0).expect("partial"));
    assert_eq!(partial.rows.len(), 8);
    assert_eq!(partial.stable_rows, 1);
    assert_eq!(positions(&partial), (1, 2));
    let source = partial.pre_edge.as_ref();
    let provisional = finish(audio.begin(source, frames(10), 1).expect("provisional"));
    assert_eq!(positions(&provisional), (1, 2));
    assert_eq!(provisional.stable_rows, 0);
    let appended = finish(audio.begin(source, frames(16), 1).expect("append"));
    let full = finish(audio.begin(None, frames(16), 0).expect("fresh"));
    assert_eq!(appended.stable_rows, 1);
    assert_eq!(positions(&appended), (2, 2));
    close(&partial.rows[..4], &full.rows[..4]);
    close(&appended.rows, &full.rows[4..]);
    assert!(
        appended
            .rows
            .iter()
            .zip(&partial.rows[4..])
            .any(|(a, b)| (a - b).abs() > 1e-4)
    );
    assert_eq!(positions(&partial), (1, 2));
}

#[test]
fn complete_mode_reencodes_the_whole_segment_without_a_checkpoint() {
    let (audio, _) = fixture(Path::Nested { causal: false });
    assert!(audio.begin(None, frames(16), 1).is_err());
    let short = finish(audio.begin(None, frames(9), 0).expect("short"));
    let long = finish(audio.begin(None, frames(16), 0).expect("long"));
    assert_eq!(long.stable_rows, 0);
    assert!(long.pre_edge.is_none() && long.prefix.is_none());
    assert_eq!(long.rows.len(), 8);
    assert!(
        short.rows[..4]
            .iter()
            .zip(&long.rows[..4])
            .any(|(a, b)| (a - b).abs() > 1e-5)
    );
}
