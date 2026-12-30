//! Compare projected blocks and mixed prefills with scalar math and a token-only root.

use super::{
    BundleLoadTask, CpuBackend, EncoderOps, ExecutorError, Fixture, InferenceOps, InputChunk, Rc,
    ResidentModel, Sampling, SessionLimits, backend, close_scores, complete, load, open, options,
    peek, pending_until_pass, prefill, token, until_ready,
};
use crate::session::PrefixSharing::{Isolated, Resident};
use minifield_engine_api::ResourceLimits;
use std::cell::RefCell;

fn frames(count: u16, phase: u16) -> Vec<Vec<f32>> {
    (phase..phase + count)
        .map(|i| vec![f32::from(i % 7) * 0.4 - 1., 1.2 - f32::from(i % 5) * 0.6])
        .collect()
}

fn block(frames: Vec<Vec<f32>>, left: u64, right: u64, position: u64, reset: bool) -> InputChunk {
    InputChunk::MelBlock {
        frames,
        trim_left: left,
        trim_right: right,
        position,
        reset,
    }
}

fn gelu(x: f32) -> f32 {
    // Normal CDF via its positive-term series for these small activations.
    let mut term = x;
    let mut sum = x;
    for n in 1..=16_u16 {
        term *= x * x / f32::from(2 * n + 1);
        sum += term;
    }
    x * (0.5 + sum * (-0.5 * x * x).exp() / std::f32::consts::TAU.sqrt())
}

fn reference(
    fixture: &Fixture,
    mut rows: Vec<Vec<f32>>,
    left: usize,
    right: usize,
    history: &mut Vec<Vec<f32>>,
) -> Vec<Vec<f32>> {
    let data = |name: &str| &fixture.tensors[&format!("audio.{name}")].1;
    let linear = |name: &str, x: &[f32]| -> Vec<f32> {
        data(&format!("{name}.weight"))
            .chunks_exact(x.len())
            .zip(data(&format!("{name}.bias")))
            .map(|(w, b)| w.iter().zip(x).map(|(a, b)| a * b).sum::<f32>() + b)
            .collect()
    };
    for (stage, stride) in [(0, 1), (1, 2)] {
        let zero = vec![0.; rows[0].len()];
        rows.insert(0, zero.clone());
        rows.push(zero);
        rows = rows
            .windows(3)
            .step_by(stride)
            .map(|window| {
                linear(&format!("temporal_stem.{stage}"), &window.concat())
                    .into_iter()
                    .map(gelu)
                    .collect()
            })
            .collect();
    }
    let end = rows.len() - right;
    let rows = &mut rows[left..end];
    let layer = "sequence.model.layers.0";
    let norm = |role: &str, x: &[f32], epsilon: f32| -> Vec<f32> {
        let mean = x.iter().sum::<f32>() / 4.;
        let variance = x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 4.;
        let gain = data(&format!("{role}.weight"));
        let bias = data(&format!("{role}.bias"));
        (0..4)
            .map(|j| (x[j] - mean) / (variance + epsilon).sqrt() * gain[j] + bias[j])
            .collect()
    };
    for row in rows.iter_mut() {
        for (j, x) in row.iter_mut().enumerate() {
            *x += data("position.weight")[4 * history.len() + j];
        }
        let input = norm(&format!("{layer}.operator_norm"), row, 0.003);
        history.push(linear(&format!("{layer}.self_attn.v_proj"), &input));
    }
    // All keys are zero. Every row sees the same mean, including the unpooled tail.
    let count = f32::from(u16::try_from(history.len()).expect("short history"));
    let mean: [f32; 4] = std::array::from_fn(|j| history.iter().map(|v| v[j]).sum::<f32>() / count);
    let attention = linear(&format!("{layer}.self_attn.out_proj"), &mean);
    for row in rows.iter_mut() {
        for (x, a) in row.iter_mut().zip(&attention) {
            *x += a;
        }
        let input = norm(&format!("{layer}.ffn_norm"), row, 0.003);
        let mut hidden = linear(&format!("{layer}.feed_forward.w1"), &input);
        for x in &mut hidden {
            *x = gelu(*x);
        }
        let residual = linear(&format!("{layer}.feed_forward.w2"), &hidden);
        for (x, delta) in row.iter_mut().zip(residual) {
            *x += delta;
        }
        let output = norm("sequence.model.embedding_norm", row, 0.002);
        let mut projected = linear("projector.linear1", &output);
        for x in &mut projected {
            *x = x.max(0.);
        }
        *row = linear("projector.linear2", &projected);
    }
    rows.chunks_exact(2)
        .map(|pair| (0..4).map(|j| (pair[0][j] + pair[1][j]) * 0.5).collect())
        .collect()
}

fn resident<B: EncoderOps>(lane: &Rc<RefCell<B>>) -> ResidentModel<B> {
    let mut policy = options();
    policy.max_tokens = 160;
    let source = Fixture::text().streamed().source();
    complete(BundleLoadTask::new(Rc::clone(lane), source, policy).expect("load"))
}

fn parity<B: EncoderOps>(model: &ResidentModel<B>) {
    let fixture = Fixture::text().streamed();
    let encoder = model.graph.audio.as_ref().expect("encoder");
    let root = load(Fixture::text().source()).expect("reference root");
    assert!(model.capabilities().inputs.contains(&"mel_block"));
    assert!(!model.capabilities().inputs.contains(&"mel"));
    let mut previous = None;
    for phase in [0, 3] {
        let first = || frames(71, phase);
        let second = || frames(13, 1);
        let mut history = Vec::new();
        let a = reference(&fixture, first(), 0, 1, &mut history);
        let b = reference(&fixture, second(), 2, 0, &mut history);
        let initial = complete(encoder.begin_block(None, first(), 0, 1, 0).expect("first"));
        close_scores(&initial.rows, &a.concat());
        let next = complete(
            encoder
                .begin_block(initial.prefix.as_ref(), second(), 2, 0, 35)
                .expect("continuation"),
        );
        close_scores(&next.rows, &b.concat());
        if let Some(prior) = previous {
            assert_ne!(prior, next.rows);
        }
        previous = Some(next.rows);
        for policy in [Isolated, Resident] {
            let client = || {
                model
                    .open_with_prefix_sharing(SessionLimits { max_tokens: 64 }, policy)
                    .expect("open")
            };
            let mut actual = client();
            let mut peer = client();
            let mut expected = open(&root);
            let prompt = InputChunk::Tokens(vec![2, 4]);
            prefill(&mut actual, prompt.clone());
            prefill(&mut peer, prompt.clone());
            prefill(&mut expected, prompt);
            prefill(&mut peer, block(frames(71, 5), 0, 1, 0, false));
            prefill(&mut peer, InputChunk::Tokens(vec![3]));
            prefill(&mut actual, block(first(), 0, 1, 0, false));
            prefill(&mut expected, InputChunk::Embeddings(a.clone()));
            close_scores(&peek(&mut actual), &peek(&mut expected));
            prefill(&mut actual, InputChunk::Tokens(vec![3]));
            prefill(&mut expected, InputChunk::Tokens(vec![3]));
            close_scores(&peek(&mut actual), &peek(&mut expected));
            assert_ne!(peek(&mut actual), peek(&mut peer));
            assert_eq!(
                token(&mut actual, Sampling::default()),
                token(&mut expected, Sampling::default())
            );
            let mut reset = expected.fork().expect("reference reset");
            let saved = actual.snapshot().expect("mixed snapshot");
            let mut branch = actual.fork().expect("fork");
            let append = || block(second(), 2, 0, 35, false);
            prefill(&mut expected, InputChunk::Embeddings(b.clone()));
            prefill(&mut branch, append());
            assert_eq!(branch.position(), 23);
            let scores = peek(&mut branch);
            close_scores(&scores, &peek(&mut expected));
            prefill(&mut actual, block(first(), 0, 1, 0, true));
            prefill(&mut reset, InputChunk::Embeddings(a.clone()));
            close_scores(&peek(&mut actual), &peek(&mut reset));
            actual.restore(saved).expect("rewind reset");
            prefill(&mut actual, append());
            assert_eq!(peek(&mut actual), scores);
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires native CUDA"]
fn temporal_audio_cuda() {
    let device = minifield_backend_cuda::CudaBackend::new(
        77,
        ResourceLimits {
            max_allocation_bytes: 128 << 20,
            max_total_bytes: 512 << 20,
            max_pending_operations: 4096,
        },
    )
    .expect("native CUDA");
    let lane = Rc::new(RefCell::new(device));
    parity(&resident(&lane));
    let counts = lane.borrow().dispatch_counts();
    for name in ["temporal_windows", "relu", "mean_pool_rows"] {
        assert!(counts.get(name).is_some_and(|&n| n > 0), "{name}");
    }
}

#[test]
fn temporal_audio_mixed_prefills() {
    parity(&resident(&backend()));
}

#[test]
fn handoff_rejects_partial_reset_and_releases_retired_pages() {
    let lane = backend();
    let model = resident(&lane);
    let mut active = open(&model);
    let serial_lane = backend();
    let control = resident(&serial_lane);
    let mut serial = open(&control);
    let report = || lane.borrow().resource_report();
    let retire = || {
        lane.borrow().poll_retired_fences().expect("retire");
        model.release_retired().expect("release");
        assert_eq!(report().pending_operations, 0);
    };
    for i in 0..66_u16 {
        let mut child = active.fork().expect("new candidate");
        let unit = || block(frames(3, i), 0, 0, 2 * u64::from(i), false);
        prefill(&mut child, unit());
        if i == 7 {
            let original = peek(&mut child);
            let work = child.inference_work();
            for invalid in [
                InputChunk::Mel(frames(3, 0)),
                block(vec![], 0, 0, 0, true),
                block(vec![vec![0.; 2], vec![1.], vec![2.; 2]], 0, 0, 0, true),
                block(vec![vec![f32::NAN, 0.]; 3], 0, 0, 0, true),
                block(frames(3, 0), 0, 0, 14, false),
                block(frames(3, 0), 0, 0, 16, true),
                block(frames(3, 0), 1, 1, 16, false),
                block(frames(3, 0), 0, 1, 16, false),
                block(frames(3, 0), u64::MAX, 1, 16, false),
                block(frames(289, 0), 0, 0, 16, false),
            ] {
                assert!(child.prefill(invalid).is_err());
            }
            assert_eq!(child.inference_work(), work);
            let live = report().cache_bytes;
            // One encoder pass, then 33 projected rows in two root quanta.
            child
                .prefill(block(frames(131, 2), 0, 0, 0, true))
                .expect("admit reset");
            pending_until_pass(&mut child, work.forward_passes + 3);
            child.cancel().expect("discard second quantum");
            retire();
            assert_eq!(report().cache_bytes, live);
            assert_eq!(child.position(), 8);
            assert_eq!(peek(&mut child), original);
        }
        if i == 8 {
            assert!(child.prefill(block(frames(321, 0), 0, 0, 0, true)).is_err());
            child.close().expect("reject candidate");
            child = active.fork().expect("unchanged parent");
            prefill(&mut child, unit());
        }
        active.close().expect("release predecessor");
        active = child;
        prefill(&mut serial, unit());
        assert_eq!(peek(&mut active), peek(&mut serial));
        retire();
        assert_eq!(
            report().cache_bytes,
            serial_lane.borrow().resource_report().cache_bytes
        );
    }
    active.close().expect("close");
    retire();
    assert_eq!(report().cache_bytes, 0);
    let mut tight = model.open(SessionLimits { max_tokens: 2 }).expect("tight");
    prefill(&mut tight, InputChunk::Tokens(vec![1, 2]));
    assert!(tight.prefill(block(frames(3, 0), 0, 0, 0, true)).is_err());
    assert_eq!(tight.position(), 2);
}

#[test]
fn one_byte_short_does_not_replace_history() {
    let setup = |lane: &Rc<RefCell<CpuBackend>>| {
        let mut stream = open(&resident(lane));
        prefill(&mut stream, block(frames(3, 0), 0, 0, 0, false));
        stream
    };
    let reset = || block(frames(319, 2), 0, 0, 0, true);
    let lane = backend();
    let mut reference = setup(&lane);
    let initial = reference.snapshot().expect("snapshot");
    prefill(&mut reference, reset());
    let budget = lane.borrow().peak_accounted_bytes() - 1;
    let limited = Rc::new(RefCell::new(CpuBackend::new(
        32,
        ResourceLimits {
            max_allocation_bytes: budget,
            max_total_bytes: budget,
            max_pending_operations: 4096,
        },
    )));
    let mut stream = setup(&limited);
    let _saved = stream.snapshot().expect("same ownership as reference");
    stream.prefill(reset()).expect("admit reset");
    assert!(matches!(
        until_ready(|| stream.poll()),
        Err(ExecutorError::ResourceLimit(_))
    ));
    assert_eq!(stream.position(), 1);
    reference.restore(initial).expect("original history");
    let append = || block(frames(3, 1), 0, 0, 2, false);
    prefill(&mut stream, append());
    prefill(&mut reference, append());
    assert_eq!(peek(&mut stream), peek(&mut reference));
}
