use super::{HiddenRow, PredictTask, Stage};
use crate::session::{BundleLoadTask, BundleOptions, BundleSource, Sampling};
use crate::{LoaderLimits, SequenceExecutionOptions};
use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{
    CompletionPoll, ExecutorError, InferenceCompletion, InferenceOps, ResourceLimits, Result,
};
use serde_json::{Value, json};
use std::{cell::RefCell, rc::Rc, sync::Arc};

const TABLES: [[[i8; 2]; 4]; 3] = [
    [[2, -8], [0, 0], [-1, 0], [0, -1]],
    [[0, 1], [-6, 0], [0, -1], [1, -1]],
    [[0, -2], [0, 1], [1, 0], [-1, -1]],
];
const HEAD: [[f32; 2]; 3] = [[1., 1.], [1., 2.], [0.5, 1.]];

struct Asset {
    header: Value,
    data: Vec<u8>,
}

impl Asset {
    fn push(
        &mut self,
        name: &str,
        shape: &[usize],
        dtype: &str,
        bytes: impl IntoIterator<Item = u8>,
    ) {
        let start = self.data.len();
        self.data.extend(bytes);
        self.header[name] =
            json!({"dtype":dtype,"shape":shape,"data_offsets":[start,self.data.len()]});
    }

    fn dense(&mut self, name: &str, shape: &[usize], values: &[f32]) {
        assert_eq!(values.len(), shape.iter().product::<usize>());
        self.push(
            name,
            shape,
            "F32",
            values.iter().copied().flat_map(f32::to_le_bytes),
        );
    }

    fn sequence(&mut self, prefix: &str, width: usize, operator_scale: f32) -> Value {
        let layer = format!("{prefix}model.layers.0");
        let mut norm = vec![1.; width];
        norm[..2].copy_from_slice(&[1.5, 0.75]);
        self.dense(
            &format!("{prefix}model.embedding_norm.weight"),
            &[width],
            &norm,
        );
        self.dense(
            &format!("{layer}.operator_norm.weight"),
            &[width],
            &vec![operator_scale; width],
        );
        self.dense(
            &format!("{layer}.ffn_norm.weight"),
            &[width],
            &vec![1.; width],
        );
        for role in [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "feed_forward.w1",
            "feed_forward.w3",
        ] {
            self.dense(
                &format!("{layer}.{role}.weight"),
                &[2, width],
                &vec![0.; 2 * width],
            );
        }
        self.dense(
            &format!("{layer}.feed_forward.w2.weight"),
            &[width, 2],
            &vec![0.; 2 * width],
        );
        // Zero Q and K give uniform attention. Pass just the first two V lanes through.
        let mut value = vec![0.; 2 * width];
        value[0] = 1.;
        value[width + 1] = 1.;
        self.dense(
            &format!("{layer}.self_attn.v_proj.weight"),
            &[2, width],
            &value,
        );
        value[width + 1] = 0.;
        value[3] = 1.;
        self.dense(
            &format!("{layer}.self_attn.out_proj.weight"),
            &[width, 2],
            &value,
        );
        json!({
            "hidden_size":width, "intermediate_size":2, "block_auto_adjust_ff_dim":false,
            "num_attention_heads":1, "num_key_value_heads":1, "head_dim":2, "qk_norm":false,
            "num_hidden_layers":1, "layer_types":["full_attention"], "rope_theta":10000.,
            "max_position_embeddings":16, "norm_eps":0.25, "block_norm_eps":0.125,
            "vocab_size":0, "tie_word_embeddings":false, "dtype":"float32"
        })
    }

    fn table(&mut self, name: &str, rows: [[i8; 2]; 4], width: usize, packed: bool) {
        let mut data = vec![0_i8; 4 * width];
        for (row, pair) in data.chunks_exact_mut(width).zip(rows) {
            row[..2].copy_from_slice(&pair);
        }
        if packed {
            self.push(
                &format!("{name}.codes"),
                &[4, width],
                "U8",
                data.into_iter().flat_map(i8::to_le_bytes),
            );
            self.push(
                &format!("{name}.scales"),
                &[4, 1],
                "F16",
                [0, 0x3c].repeat(4),
            );
        } else {
            self.dense(
                name,
                &[4, width],
                &data.into_iter().map(f32::from).collect::<Vec<_>>(),
            );
        }
    }

    fn finish(self) -> Vec<u8> {
        let header = self.header.to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend(self.data);
        bytes
    }
}

fn fixture(packed: bool, eos: u32) -> (BundleSource, HiddenRow) {
    let (root, width) = if packed { (128, 128) } else { (4, 2) };
    let mut asset = Asset {
        header: json!({}),
        data: Vec::new(),
    };
    let mut config = asset.sequence("", root, 1.);
    let mut sequence = asset.sequence(
        "predictor.sequence.",
        width,
        if packed { 0.0625 } else { 1. },
    );
    sequence["use_cache"] = json!(false);
    config["predictor"] = json!({
        "codebook_count":3, "vocab_size":4, "eos_code":eos, "reveal_schedule":[1,2], "sequence":sequence
    });
    let mut projection = vec![0.; 3 * width * root];
    let mut bias = vec![0.; 3 * width];
    let mut scales = vec![1.; 3 * width];
    for (i, factor) in [1., -1., 1.].into_iter().enumerate() {
        let offset = i * width * root;
        projection[offset] = factor;
        projection[offset + root + 1] = factor;
        scales[i * width..i * width + 2].copy_from_slice(&HEAD[i]);
    }
    bias[1] = 1.;
    bias[width] = 1.;
    bias[2 * width] = -1.;
    asset.dense("predictor.proj_in.weight", &[3 * width, root], &projection);
    asset.dense("predictor.proj_in.bias", &[3 * width], &bias);
    asset.dense("predictor.head_norm.weight", &[3, width], &scales);
    let mut mask = vec![0.; width];
    mask[..2].copy_from_slice(&[0.25, 0.5]);
    asset.dense("predictor.mask_embd.weight", &[1, width], &mask);
    for (i, table) in TABLES.into_iter().enumerate() {
        asset.table(
            &format!("predictor.codebook_embds.{i}.weight"),
            table,
            width,
            packed && i == 0,
        );
        let mut feedback = [[-7, -9]; 4];
        feedback[i] = [[-1, 2], [3, -4], [5, 6]][i];
        asset.table(
            &format!("predictor.out_embds.{i}.weight"),
            feedback,
            root,
            packed && i == 1,
        );
    }
    if packed {
        asset.header["__metadata__"] = json!({
            "format":"minifield.mixed.v1", "tensor_quantization":json!({
                "predictor.codebook_embds.0.weight":"int8-v1", "predictor.out_embds.1.weight":"int8-v1"
            }).to_string()
        });
    }
    let mut hidden = vec![0.; root];
    hidden[..2].copy_from_slice(&[2., -1.]);
    (
        BundleSource::Safetensors {
            config: config.to_string().into_bytes(),
            weights: asset.finish(),
        },
        HiddenRow::last(hidden, root),
    )
}

fn complete<C: InferenceCompletion>(mut task: C) -> Result<C::Output> {
    for _ in 0..2048 {
        if let CompletionPoll::Ready(result) = task.poll_step() {
            return result;
        }
    }
    panic!("tiny CPU task did not complete");
}

fn backend() -> Rc<RefCell<CpuBackend>> {
    Rc::new(RefCell::new(CpuBackend::new(
        17,
        ResourceLimits {
            max_allocation_bytes: 1 << 20,
            max_total_bytes: 8 << 20,
            max_pending_operations: 128,
        },
    )))
}

fn load(lane: Rc<RefCell<CpuBackend>>, source: BundleSource) -> Result<BundleLoadTask<CpuBackend>> {
    BundleLoadTask::new(
        lane,
        source,
        BundleOptions {
            loader: LoaderLimits {
                max_asset_bytes: 1 << 20,
                max_header_bytes: 1 << 16,
                max_source_tensor_bytes: 1 << 20,
                max_retained_host_bytes: 4 << 20,
                max_tensor_name_bytes: 128,
                max_tensors: 128,
                max_rank: 4,
            },
            max_tokens: 16,
            tokenizer_hash: [0; 32],
            execution: SequenceExecutionOptions::default(),
        },
    )
}

fn begin(
    packed: bool,
    eos: u32,
    sampling: Sampling,
    rng: u64,
    history: Vec<Vec<u32>>,
) -> Result<PredictTask<CpuBackend>> {
    let (source, hidden) = fixture(packed, eos);
    let model = complete(load(backend(), source)?)?;
    let predictor = model
        .graph
        .predictor
        .as_ref()
        .ok_or(ExecutorError::MissingRequiredTensor)?;
    predictor.begin(hidden, Arc::new(history), sampling, rng)
}

#[test]
fn cow_checkpoint_project_retains_the_original_conditioning_and_history() -> Result<()> {
    let (source, hidden) = fixture(false, 3);
    let model = complete(load(backend(), source)?)?;
    let predictor = model
        .graph
        .predictor
        .as_ref()
        .ok_or(ExecutorError::MissingRequiredTensor)?;
    let history = Arc::new(vec![vec![1, 2, 0]]);
    let task = predictor.begin(hidden.clone(), Arc::clone(&history), Sampling::default(), 0)?;
    assert!(Arc::ptr_eq(&history, &task.history));
    assert!(matches!(&task.stage, Stage::Project(row) if row.as_ptr() == hidden.as_ptr()));
    Ok(())
}

#[test]
fn predictor_gain_is_resident_across_frames_and_cancelled_scoring() -> Result<()> {
    let lane = backend();
    let (source, hidden) = fixture(false, 3);
    let model = complete(load(Rc::clone(&lane), source)?)?;
    let predictor = model
        .graph
        .predictor
        .as_ref()
        .ok_or(ExecutorError::MissingRequiredTensor)?;
    let parameters = model
        .inventory()
        .ok_or(ExecutorError::MissingRequiredTensor)?
        .parameter_count;
    let width = u64::from(predictor.executor().config().hidden_size);
    let resident = 4 * (parameters + width);
    assert_eq!(model.resident_bytes(), resident);
    assert_eq!(
        lane.borrow().resource_report().total_owned_bytes()?,
        resident
    );

    for cancel in [false, true, false] {
        let mut task = predictor.begin(hidden.clone(), Arc::default(), Sampling::default(), 0)?;
        for _ in 0..256 {
            if matches!(task.stage, Stage::Logits(_)) {
                break;
            }
            if matches!(task.stage, Stage::Score(_)) {
                // Between passes only the projected and masked rows need frame storage.
                let report = lane.borrow().resource_report();
                assert_eq!(report.resident_weight_bytes, resident);
                assert!(report.scratch_bytes <= 2 * TABLES.len() as u64 * width * 4);
            }
            assert!(matches!(task.poll_step(), CompletionPoll::Pending));
        }
        assert!(matches!(task.stage, Stage::Logits(_)));
        if cancel {
            task.cancel()?;
            assert!(matches!(complete(task), Err(ExecutorError::Cancelled)));
            lane.borrow().poll_retired_fences()?;
        } else {
            let frame = complete(task)?;
            assert_eq!(frame.codes, [0, 1, 2]);
            assert_eq!(frame.feedback.as_deref(), Some([7., 4., 0., 0.].as_slice()));
        }
        assert_eq!(
            lane.borrow().resource_report().total_owned_bytes()?,
            resident
        );
    }
    drop(model);
    assert_eq!(lane.borrow().resource_report().total_owned_bytes()?, 0);
    Ok(())
}

#[test]
fn abandoned_predictor_load_retires_the_gain_with_its_weights() -> Result<()> {
    let lane = backend();
    let mut task = load(Rc::clone(&lane), fixture(false, 3).0)?;
    for _ in 0..2048 {
        assert!(matches!(task.poll_step(), CompletionPoll::Pending));
        if lane.borrow().resource_report().pending_operations != 0 {
            break;
        }
    }
    let staged = lane.borrow().resource_report();
    assert!(staged.pending_operations > 0);
    drop(task);
    lane.borrow().poll_retired_fences()?;
    assert_eq!(lane.borrow().resource_report().total_owned_bytes()?, 0);
    let model = complete(load(Rc::clone(&lane), fixture(false, 3).0)?)?;
    assert_eq!(staged.resident_weight_bytes, model.resident_bytes());
    Ok(())
}

// Scalar two-live-lane reference: biased projection + mask, uniform complete attention,
// learned final normalization, then the second normalization and a different tied head per row.
fn reference(packed: bool, known_zero: bool) -> Vec<f32> {
    let (width, scale) = if packed { (128., 0.0625) } else { (2., 1.) };
    let rms = |a: f32, b: f32, epsilon: f32| ((a * a + b * b) / width + epsilon).sqrt();
    let mut rows = [[2.25, 0.5], [-0.75, 1.5], [1.25, -0.5]];
    if known_zero {
        rows[0] = [4., -8.];
    }
    let mut mean = [0.; 2];
    for [a, b] in rows {
        let denominator = 3. * rms(a, b, 0.125);
        mean[0] += scale * a / denominator;
        mean[1] += scale * b / denominator;
    }
    let mut logits = Vec::new();
    for (i, [a, b]) in rows.into_iter().enumerate() {
        let (x, y) = (a + mean[0], b + mean[1]);
        let first = rms(x, y, 0.25);
        let (x, y) = (1.5 * x / first, 0.75 * y / first);
        let second = rms(x, y, 0.25);
        for [u, v] in TABLES[i] {
            logits.push((f32::from(u) * HEAD[i][0] * x + f32::from(v) * HEAD[i][1] * y) / second);
        }
    }
    logits
}

#[test]
fn nonuniform_reveals_use_complete_passes_tied_tables_and_ordered_feedback() -> Result<()> {
    for packed in [false, true] {
        let mut task = begin(packed, 3, Sampling::default(), 91, Vec::new())?;
        let mut expected = [reference(packed, false), reference(packed, true)].into_iter();
        let frame = (0..256)
            .find_map(|_| {
                if let Stage::Reveal(actual) = &task.stage {
                    let Some(want) = expected.next() else {
                        panic!("extra reveal pass");
                    };
                    assert_eq!(actual.len(), want.len());
                    for (&got, want) in actual.iter().zip(want) {
                        assert!((got - want).abs() < 1e-5, "{got} != {want}");
                    }
                }
                match task.poll_step() {
                    CompletionPoll::Pending => None,
                    CompletionPoll::Ready(frame) => Some(frame),
                }
            })
            .ok_or(ExecutorError::BackendFailure("prediction did not finish"))??;
        assert!(expected.next().is_none());
        // With the dense fixture, selecting all at once gives book 1 = 0; rerunning
        // between the final two picks gives book 2 = 0. The [1,2] schedule gives neither.
        assert_eq!(frame.codes, [0, 1, 2]);
        assert!(!frame.eos);
        assert_eq!(frame.rng, 91);
        let mut feedback = vec![0_f32; if packed { 128 } else { 4 }];
        feedback[..2].copy_from_slice(&[7., 4.]);
        assert_eq!(frame.feedback, Some(feedback));
    }
    Ok(())
}

#[test]
fn eos_in_any_book_ends_the_frame_without_feedback() -> Result<()> {
    for eos in 0..3 {
        let frame = complete(begin(false, eos, Sampling::default(), 55, Vec::new())?)?;
        assert!(frame.eos);
        assert!(frame.feedback.is_none());
    }
    Ok(())
}

#[test]
fn stochastic_reveal_uses_the_staged_stream_not_a_per_frame_seed() -> Result<()> {
    let sampling = Sampling {
        temperature: 0.01,
        top_k: 2,
        seed: Some(37),
        ..Sampling::default()
    };
    let first = complete(begin(false, 3, sampling, 0, Vec::new())?)?;
    let replay = complete(begin(false, 3, sampling, 0, Vec::new())?)?;
    assert!(!first.eos);
    // Seed zero shuffles [0,1,2] to [2,0,1], so book one sees book two rather than zero.
    assert_eq!(first.codes, [0, 0, 2]);
    assert_eq!(first.codes, replay.codes);
    assert_eq!(first.feedback, replay.feedback);
    // Two descending Fisher-Yates draws, then one categorical draw per book.
    assert_eq!(first.rng, 0x9e37_79b9_7f4a_7c15_u64.wrapping_mul(5));
    assert_eq!(replay.rng, first.rng);
    Ok(())
}

#[test]
fn repetition_history_is_scoped_to_the_same_book() -> Result<()> {
    let sampling = Sampling {
        rep_penalty: 1.35,
        rep_window: 2,
        ..Sampling::default()
    };
    // The margin in book one survives one penalty, but not two. Book two's smaller
    // margin should flip to zero, which was seen in book zero but not in book two.
    let history = vec![vec![0, 1, 2]; 2];
    let frame = complete(begin(false, 3, sampling, 0, history)?)?;
    assert_eq!(frame.codes, [0, 1, 0]);
    Ok(())
}

#[test]
fn sampling_breaks_ties_by_index_and_penalizes_distinct_recent_ids_once() -> Result<()> {
    let mut rng = 19;
    let sampling = Sampling {
        rep_penalty: 2.,
        rep_window: 2,
        ..Sampling::default()
    };
    assert_eq!(
        sampling.sample(&[-0., 0., -1.], [].into_iter(), &mut rng)?,
        0
    );
    assert_eq!(sampling.sample(&[8., 3.], [0, 0].into_iter(), &mut rng)?, 0);
    assert_eq!(sampling.sample(&[-2., -3.], [0].into_iter(), &mut rng)?, 1);
    assert_eq!(
        sampling.sample(&[-3., -1.], [1, 1].into_iter(), &mut rng)?,
        1
    );
    assert_eq!(
        sampling.sample(&[4., 6.], [0, 1, 1].into_iter(), &mut rng)?,
        0
    );
    assert_eq!(rng, 19);
    Ok(())
}

#[test]
fn top_k_has_exact_tie_cutoff_and_zero_draw_skips_zero_mass() -> Result<()> {
    let mut sampling = Sampling {
        temperature: 1.,
        top_k: 2,
        ..Sampling::default()
    };
    let mut rng = 0;
    // The first two SplitMix64 uniforms from seed zero are above, then below, 1/2.
    for expected in [2, 1] {
        assert_eq!(
            sampling.sample(&[0., 1., 1., 1.], [].into_iter(), &mut rng)?,
            expected
        );
    }
    sampling.temperature = f32::from_bits(1);
    rng = 0_u64.wrapping_sub(0x9e37_79b9_7f4a_7c15);
    assert_eq!(sampling.sample(&[-1., 0.], [].into_iter(), &mut rng)?, 1);
    Ok(())
}

#[test]
fn invalid_controls_and_nonfinite_scores_do_not_draw() {
    let default = Sampling::default();
    for temperature in [-1., f32::NAN, f32::INFINITY] {
        assert!(
            Sampling {
                temperature,
                ..default
            }
            .validate(4, 3)
            .is_err()
        );
    }
    for rep_penalty in [-1., 0., f32::NAN, f32::INFINITY] {
        assert!(
            Sampling {
                rep_penalty,
                ..default
            }
            .validate(4, 3)
            .is_err()
        );
    }
    assert!(
        Sampling {
            top_k: 5,
            ..default
        }
        .validate(4, 3)
        .is_err()
    );
    assert!(
        Sampling {
            rep_window: 4,
            ..default
        }
        .validate(4, 3)
        .is_err()
    );
    assert!(
        Sampling {
            top_k: 4,
            rep_window: 3,
            ..default
        }
        .validate(4, 3)
        .is_ok()
    );
    let sampling = Sampling {
        temperature: 1.,
        ..default
    };
    let mut rng = 9;
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(
            sampling
                .sample(&[0., invalid], [].into_iter(), &mut rng)
                .is_err()
        );
    }
    assert_eq!(rng, 9);
}
