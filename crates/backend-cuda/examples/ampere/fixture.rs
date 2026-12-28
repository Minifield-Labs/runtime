//! Shared deterministic data and independent scalar oracle for CUDA qualification.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::similar_names
)]
use minifield_backend_cuda::CudaOptions;
use minifield_engine_api::{
    AllocationClass, CompletionPoll, EncoderOps, InferenceCompletion, InferenceOps, Shape,
    TokenChunk, TokenExecutor,
};
use minifield_executor_core::session::{ResidentModel, SessionLimits};
use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

#[path = "assets.rs"]
mod assets;
pub use assets::{Assets, finish};

impl Assets {
    pub const WINDOW: usize = 32;

    pub fn packed() -> Self {
        let config = serde_json::json!({
            "hidden_size":128,"intermediate_size":256,"num_attention_heads":32,
            "num_key_value_heads":16,"head_dim":64,"conv_L_cache":3,"vocab_size":128,
            "num_hidden_layers":3,"layer_types":["conv","full_attention","sliding_attention"],
            "sliding_window":Self::WINDOW,"rope_theta":10000.,"norm_eps":1e-5,
            "block_norm_eps":1e-5,"dtype":"float32","tie_word_embeddings":false,
            "max_position_embeddings":4096
        });
        Self::build(
            128,
            config.to_string().into_bytes(),
            minifield_executor_core::WeightFormat::Int8V1,
            None,
        )
    }
}

pub fn first(row: &[f32]) -> usize {
    assert!(!row.is_empty() && row.iter().all(|x| x.is_finite()));
    (1..row.len()).fold(0, |a, b| if row[b] > row[a] { b } else { a })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Linear,
    Pair,
    InputGate,
    OutputGate,
}
pub const OPS: [Op; 4] = [Op::Linear, Op::Pair, Op::InputGate, Op::OutputGate];
impl Op {
    pub fn paired(self) -> bool {
        matches!(self, Self::Pair | Self::OutputGate)
    }
}

pub struct Projection {
    pub t: usize,
    pub n: usize,
    pub k: usize,
    x: Vec<f32>,
    up: Vec<f32>,
    codes: [Vec<u8>; 2],
    scales: [Vec<f32>; 2],
}
pub struct Bound<B: InferenceOps> {
    pub(super) x: B::Buffer,
    up: B::Buffer,
    pub(super) codes: [B::Buffer; 2],
    pub(super) scales: [B::Buffer; 2],
    pub a: B::Buffer,
    pub b: B::Buffer,
}
impl<B: InferenceOps> Bound<B> {
    pub fn run(&mut self, b: &B, op: Op) {
        let [ca, cb] = &self.codes;
        let [sa, sb] = &self.scales;
        match op {
            Op::Linear => b.packed_linear(&mut self.a, &self.x, ca, sa),
            Op::Pair => b.packed_linear_pair(&mut self.a, &mut self.b, &self.x, ca, sa, cb, sb),
            Op::InputGate => b.packed_swiglu_linear(&mut self.a, &self.x, &self.up, ca, sa),
            Op::OutputGate => b.packed_swiglu_pair(&mut self.a, &self.x, ca, sa, cb, sb),
        }
        .expect("projection");
    }
}
fn gate(x: f32, up: f32) -> f32 {
    x / (1. + (-x).exp()) * up
}
impl Projection {
    pub fn new(t: usize, n: usize, k: usize) -> Self {
        let x = (0..t * k)
            .map(|i| ((i * 31 + i / 13) % 113) as f32 / 113. - 0.31)
            .collect();
        let up = (0..t * k)
            .map(|i| 0.4 + ((i * 17 + i / 7) % 41) as f32 / 89.)
            .collect();
        let codes = [0, 1].map(|s| {
            (0..n * k)
                .map(|i| {
                    let code = if i / k == s % n {
                        22 + (i % 9) as i8
                    } else if i / k == 0 && s == 1 {
                        14 + (i % 7) as i8
                    } else {
                        ((i * 17 + i / 7 + s * 11) % 23) as i8 - 11
                    };
                    code.to_ne_bytes()[0]
                })
                .collect()
        });
        let scales = [0, 1].map(|s| {
            (0..n * k / 128)
                .map(|i| (1. + ((i * 3 + s) % 5) as f32 / 8.) / (k as f32 * 4.))
                .collect()
        });
        Self {
            t,
            n,
            k,
            x,
            up,
            codes,
            scales,
        }
    }
    pub fn bind<B: InferenceOps>(&self, b: &mut B, div: [usize; 2]) -> Bound<B> {
        let shape = |a: usize, b: usize| Shape::new(&[a as u64, b as u64]).expect("shape");
        let x = b.upload_f32(shape(self.t, self.k), &self.x).expect("x");
        let up = b.upload_f32(shape(self.t, self.k), &self.up).expect("up");
        let codes = [0, 1].map(|i| {
            b.upload_u8_classified(
                shape(self.n, self.k / div[i]),
                &self.codes[i][..self.n * self.k / div[i]],
                AllocationClass::Weight,
            )
            .expect("codes")
        });
        let scales = self.scales.each_ref().map(|s| {
            b.upload_f32_classified(shape(self.n, self.k / 128), s, AllocationClass::Weight)
                .expect("scales")
        });
        let mut out = || b.allocate_f32(shape(self.t, self.n)).expect("output");
        Bound {
            x,
            up,
            codes,
            scales,
            a: out(),
            b: out(),
        }
    }
    pub fn oracle(&self, op: Op) -> Vec<f32> {
        let mut quantized = Vec::new();
        let mut scales = Vec::new();
        for (i, group) in self.x.chunks_exact(128).enumerate() {
            let values = std::array::from_fn::<_, 128, _>(|j| {
                if op == Op::InputGate {
                    gate(group[j], self.up[i * 128 + j])
                } else {
                    group[j]
                }
            });
            let peak = values.iter().fold(0_f32, |a, x| a.max(x.abs()));
            let scale = if peak == 0. {
                1.
            } else {
                (peak / 127.).max(f32::from_bits(1))
            };
            scales.push(scale);
            quantized
                .extend(values.map(|v| (v / scale).round_ties_even().clamp(-127., 127.) as i32));
        }
        let dot = |t: usize, n: usize, s: usize| {
            let mut total = 0.;
            for g in 0..self.k / 128 {
                let a = t * self.k / 128 + g;
                let w = n * self.k / 128 + g;
                let activations = &quantized[a * 128..][..128];
                let weights = &self.codes[s][w * 128..][..128];
                let sum: i32 = activations
                    .iter()
                    .zip(weights)
                    .map(|(&value, &code)| value * i32::from(i8::from_ne_bytes([code])))
                    .sum();
                total += sum as f32 * (scales[a] * self.scales[s][w]);
            }
            total
        };
        let mut result = Vec::new();
        for s in 0..=usize::from(op == Op::Pair) {
            for t in 0..self.t {
                for n in 0..self.n {
                    let a = dot(t, n, s);
                    result.push(if op == Op::OutputGate {
                        gate(a, dot(t, n, 1))
                    } else {
                        a
                    });
                }
            }
        }
        result
    }
    pub fn launches(&self, op: Op, options: CudaOptions) -> BTreeMap<&'static str, u64> {
        if self.t == 0 || self.n == 0 {
            return BTreeMap::new();
        }
        if options.int8_prefill && self.t >= 16 {
            let name = if op.paired() {
                "int8_pair_mma"
            } else {
                "int8_linear_mma"
            };
            return BTreeMap::from([("int8_quantize", 1), (name, 1)]);
        }
        if options.int8_decode && self.t <= 4 {
            return BTreeMap::from([
                ("int8_quantize", 1),
                (
                    if op.paired() {
                        "int8_pair_dp4a"
                    } else {
                        "int8_linear_dp4a"
                    },
                    1,
                ),
            ]);
        }
        let pair = op.paired();
        let name = if self.t >= 8 {
            if pair {
                "packed_pair_mma"
            } else {
                "packed_linear_mma"
            }
        } else if self.t <= 4 && self.n <= 2048 && self.k >= 1024 {
            if pair {
                "packed_pair_gemv_k4"
            } else {
                "packed_linear_gemv_k4"
            }
        } else if pair {
            "packed_pair_gemv"
        } else {
            "packed_linear_gemv"
        };
        BTreeMap::from([(name, 1)])
    }
}

pub struct Run {
    pub logits: Vec<Vec<f32>>,
    pub history: Vec<u32>,
    pub prompt: Duration,
    pub decode: Duration,
    pub enqueue: Vec<Duration>,
    pub completed: Vec<Duration>,
}
pub fn play<B: EncoderOps + 'static>(
    model: &ResidentModel<B>,
    ids: &[u32],
    steps: usize,
    inspect: bool,
    mut boundary: impl FnMut(),
) -> Run {
    play_observed(model, ids, steps, inspect, |step| {
        if step == 0 || step == steps {
            boundary();
        }
    })
}

pub fn play_observed<B: EncoderOps + 'static>(
    model: &ResidentModel<B>,
    ids: &[u32],
    steps: usize,
    inspect: bool,
    mut observe: impl FnMut(usize),
) -> Run {
    let mut session = model
        .open(SessionLimits {
            max_tokens: model.capabilities().max_tokens,
        })
        .expect("session");
    let exec = session.executor_mut().expect("sequence");
    let mut logits = Vec::new();
    let mut enqueue = Vec::with_capacity(steps);
    let mut completed = Vec::with_capacity(steps);
    let start = Instant::now();
    let mut prefix = finish(exec.prefill(TokenChunk::all(ids)).expect("prefill"));
    let prompt = start.elapsed();
    observe(0);
    assert_eq!(prefix.token_history(), ids);
    let start = Instant::now();
    for i in 0..steps {
        if inspect {
            logits.push(finish(exec.next_logits(&prefix).expect("scores")));
        }
        let step = Instant::now();
        let mut task = exec.append_argmax(prefix).expect("append");
        assert!(matches!(task.poll_step(), CompletionPoll::Pending));
        // The first poll stages ownership. Only the second records and submits work.
        let begin = Instant::now();
        let recorded = task.poll_step();
        enqueue.push(begin.elapsed());
        assert!(matches!(recorded, CompletionPoll::Pending));
        prefix = finish(task);
        completed.push(step.elapsed());
        assert_eq!(prefix.token_history().len(), ids.len() + i + 1);
        if inspect {
            assert_eq!(
                prefix.token_history()[ids.len() + i] as usize,
                first(&logits[i])
            );
            if i + 1 < steps {
                observe(i + 1);
            }
        }
    }
    let decode = start.elapsed();
    observe(steps);
    if inspect {
        logits.push(finish(exec.next_logits(&prefix).expect("final scores")));
    }
    let history = prefix.token_history().to_vec();
    assert!(
        history[ids.len()..].windows(2).any(|w| w[0] != w[1]),
        "static decode"
    );
    Run {
        logits,
        history,
        prompt,
        decode,
        enqueue,
        completed,
    }
}
