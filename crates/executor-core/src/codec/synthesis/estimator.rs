//! One solver step and guidance lane. Only completed layers enter the private
//! replacement state; the caller receives it together with the velocity.

use std::rc::Rc;

use minifield_engine_api::{
    AllocationClass::{self, Cache, Scratch},
    CompletionPoll, EncoderOps, ExecutorError, GqaSpec, InferenceCompletion, Result, RowModulation,
    SignalActivation, TemporalWindowSpec,
};

use super::{
    Inputs,
    history::{self, History},
};
use crate::session::{
    media::{Device, DeviceTask, Tensor},
    schema::synthesis::SynthesisPlan,
};

mod time;
use time::{Adaptive, Branch};
pub(crate) use time::{Modulation, project_time};

type Tail<B> = Option<(Tensor<B>, u64)>;

struct Layer<B: EncoderOps> {
    key: History<B>,
    value: History<B>,
    input: Tail<B>,
    output: Tail<B>,
}

impl<B: EncoderOps> Default for Layer<B> {
    fn default() -> Self {
        Self {
            key: History::default(),
            value: History::default(),
            input: None,
            output: None,
        }
    }
}

pub(crate) struct EstimatorState<B: EncoderOps> {
    layers: Vec<Layer<B>>,
}

impl<B: EncoderOps> Default for EstimatorState<B> {
    fn default() -> Self {
        Self { layers: Vec::new() }
    }
}

impl<B: EncoderOps> EstimatorState<B> {
    pub(crate) fn rows(&self) -> u64 {
        self.layers.first().map_or(0, |layer| layer.key.rows())
    }
}

// Separate projection fences bound the lifetime of the packed head copies.
struct Projection<B: EncoderOps> {
    skip: Tensor<B>,
    normalized: Tensor<B>,
    query: Tensor<B>,
}

enum Stage<B: EncoderOps> {
    Hidden(Tensor<B>),
    Query(Projection<B>),
    Key(Projection<B>, Tensor<B>),
    Attention(Tensor<B>, Layer<B>),
    Middle(Tensor<B>, Tensor<B>, Layer<B>),
    Convolution(Tensor<B>, Layer<B>),
    Inner(Tensor<B>, Tensor<B>, Layer<B>),
    Velocity(Tensor<B>),
}

pub(crate) struct EstimatorTask<B: EncoderOps> {
    input: Rc<Inputs<B>>,
    prior: Rc<EstimatorState<B>>,
    params: Rc<Modulation<B>>,
    frames: u64,
    next: EstimatorState<B>,
    pending: Option<DeviceTask<B, Stage<B>>>,
}

impl<B: EncoderOps> EstimatorTask<B> {
    pub(crate) fn begin(
        input: Rc<Inputs<B>>,
        prior: Rc<EstimatorState<B>>,
        params: Rc<Modulation<B>>,
        features: Tensor<B>,
        frames: u64,
    ) -> Result<Self> {
        let pending = input.weights.submit(move |d| {
            d.linear("flow.estimator.input.weight", &features, frames)
                .map(Stage::Hidden)
        })?;
        let next = EstimatorState {
            layers: Vec::with_capacity(params.layers.len()),
        };
        Ok(Self {
            input,
            prior,
            params,
            frames,
            next,
            pending: Some(pending),
        })
    }

    fn submit(&mut self, stage: Stage<B>) -> Result<DeviceTask<B, Stage<B>>> {
        let index = self.next.layers.len();
        let block = Block {
            plan: &self.input.plan,
            rows: self.frames,
            width: self.input.plan.flow.estimator.hidden_size.into(),
            index,
        };
        self.input.weights.submit(|d| {
            if index == self.params.layers.len() {
                let Stage::Hidden(hidden) = stage else {
                    return Err(ExecutorError::CompletionConsumed);
                };
                let x = block.normalize(d, &hidden, &self.params.output)?;
                return d
                    .linear("flow.estimator.output.weight", &x, self.frames)
                    .map(Stage::Velocity);
            }
            let params = &self.params.layers[index];
            let empty = Layer::default();
            let old = self.prior.layers.get(index).unwrap_or(&empty);
            match stage {
                Stage::Hidden(skip) => {
                    let normalized = block.normalize(d, &skip, &params.attention.norm)?;
                    let query = block.heads(d, &normalized, "q", Scratch)?;
                    Ok(Stage::Query(Projection {
                        skip,
                        normalized,
                        query,
                    }))
                }
                Stage::Query(q) => {
                    let key = block.heads(d, &q.normalized, "k", Cache)?;
                    Ok(Stage::Key(q, key))
                }
                Stage::Key(q, key) => block.attention(d, old, &params.attention, &q, &key),
                Stage::Attention(skip, mut layer) => {
                    let x = block.normalize(d, &skip, &params.convolution.norm)?;
                    let x = block.convolve(d, "input", old.input.as_ref(), &mut layer.input, x)?;
                    let stem = format!("flow.estimator.layers.{index}.convolution.norm");
                    let eps = block.plan.flow.estimator.conv_norm_eps;
                    let x = d.norm(&stem, &x, block.rows, block.width, eps)?;
                    let x = d.signal(&x, block.rows, block.width, SignalActivation::Mish)?;
                    Ok(Stage::Middle(skip, x, layer))
                }
                Stage::Middle(skip, x, mut layer) => {
                    let x =
                        block.convolve(d, "output", old.output.as_ref(), &mut layer.output, x)?;
                    let x = block.residual(d, &skip, &x, &params.convolution)?;
                    Ok(Stage::Convolution(x, layer))
                }
                Stage::Convolution(skip, layer) => {
                    let x = block.normalize(d, &skip, &params.feed_forward.norm)?;
                    let name = format!("flow.estimator.layers.{index}.feed_forward.input.weight");
                    let inner = d.linear(&name, &x, self.frames)?;
                    Ok(Stage::Inner(skip, inner, layer))
                }
                Stage::Inner(skip, inner, layer) => {
                    let width = block.plan.flow.estimator.intermediate_size.into();
                    let x = d.signal(&inner, self.frames, width, SignalActivation::GeluTanh)?;
                    let name = format!("flow.estimator.layers.{index}.feed_forward.output.weight");
                    let x = d.linear(&name, &x, self.frames)?;
                    let hidden = block.residual(d, &skip, &x, &params.feed_forward)?;
                    self.next.layers.push(layer);
                    Ok(Stage::Hidden(hidden))
                }
                Stage::Velocity(_) => Err(ExecutorError::CompletionConsumed),
            }
        })
    }
}

impl<B: EncoderOps> InferenceCompletion for EstimatorTask<B> {
    type Output = (Rc<EstimatorState<B>>, Tensor<B>);

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        let Some(mut task) = self.pending.take() else {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        };
        let stage = match task.poll_step() {
            CompletionPoll::Pending => {
                self.pending = Some(task);
                return CompletionPoll::Pending;
            }
            CompletionPoll::Ready(Err(e)) => return CompletionPoll::Ready(Err(e)),
            CompletionPoll::Ready(Ok(Stage::Velocity(value))) => {
                let state = Rc::new(std::mem::take(&mut self.next));
                return CompletionPoll::Ready(Ok((state, value)));
            }
            CompletionPoll::Ready(Ok(stage)) => stage,
        };
        match self.submit(stage) {
            Ok(next) => {
                self.pending = Some(next);
                CompletionPoll::Pending
            }
            Err(e) => CompletionPoll::Ready(Err(e)),
        }
    }

    fn cancel(&mut self) -> Result<()> {
        self.next.layers.clear();
        self.pending
            .take()
            .ok_or(ExecutorError::CompletionConsumed)?
            .cancel()
    }
}

struct Block<'a> {
    plan: &'a SynthesisPlan,
    rows: u64,
    width: u64,
    index: usize,
}

impl Block<'_> {
    fn normalize<B: EncoderOps>(
        &self,
        d: &mut Device<'_, B>,
        input: &B::Buffer,
        params: &Adaptive<B>,
    ) -> Result<Tensor<B>> {
        let mode = params.normalize(self.plan.flow.estimator.adaptive_norm_eps);
        d.make(&[self.rows, self.width], Scratch, |b, out| {
            b.modulate_rows(out, input, mode)
        })
    }

    fn residual<B: EncoderOps>(
        &self,
        d: &mut Device<'_, B>,
        skip: &B::Buffer,
        input: &B::Buffer,
        branch: &Branch<B>,
    ) -> Result<Tensor<B>> {
        let mode = RowModulation::Residual {
            skip,
            gate: branch.gate.as_ref(),
        };
        d.make(&[self.rows, self.width], Scratch, |b, out| {
            b.modulate_rows(out, input, mode)
        })
    }

    fn heads<B: EncoderOps>(
        &self,
        d: &mut Device<'_, B>,
        input: &B::Buffer,
        role: &str,
        class: AllocationClass,
    ) -> Result<Tensor<B>> {
        let e = &self.plan.flow.estimator;
        let stem = format!("flow.estimator.layers.{}.attention.{role}", self.index);
        let packed = d.linear(&format!("{stem}_proj.weight"), input, self.rows)?;
        let count = self.rows * u64::from(e.num_attention_heads);
        let dim = u64::from(e.head_dim);
        let heads = d.span(&packed, 0, &[count, dim], Scratch)?;
        let heads = d.norm(&format!("{stem}_norm"), &heads, count, dim, e.qk_norm_eps)?;
        d.span(&heads, 0, &[self.rows, self.width], class)
    }

    fn attention<B: EncoderOps>(
        &self,
        d: &mut Device<'_, B>,
        old: &Layer<B>,
        params: &Branch<B>,
        q: &Projection<B>,
        key: &Tensor<B>,
    ) -> Result<Stage<B>> {
        let stem = format!("flow.estimator.layers.{}.attention", self.index);
        let e = &self.plan.flow.estimator;
        let heads = e.num_attention_heads;
        let spec = GqaSpec::new(heads, heads, e.head_dim)?;
        let value = d.linear_cache(&format!("{stem}.v_proj.weight"), &q.normalized, self.rows)?;
        let keys = old.key.with_fresh(d, key, self.rows, self.width, true)?;
        let values = old
            .value
            .with_fresh(d, &value, self.rows, self.width, true)?;
        let attended = d.make(&[self.rows, self.width], Scratch, |b, out| {
            b.cross_gqa(out, &q.query, &keys, &values, spec)
        })?;
        let x = d.linear(&format!("{stem}.out_proj.weight"), &attended, self.rows)?;
        let hidden = self.residual(d, &q.skip, &x, params)?;
        // Trim only after attending over [fresh, previous]. The preserved
        // suffix may be older than every row retained in the prefix.
        let prefix = u64::from(self.plan.condition.prompt_frames);
        let recent = u64::from(e.history_frames);
        let layer = Layer {
            key: old
                .key
                .push_front(d, key, self.rows, self.width, prefix, recent)?,
            value: old
                .value
                .push_front(d, &value, self.rows, self.width, prefix, recent)?,
            input: None,
            output: None,
        };
        Ok(Stage::Attention(hidden, layer))
    }

    fn convolve<B: EncoderOps>(
        &self,
        d: &mut Device<'_, B>,
        name: &str,
        old: Option<&(Tensor<B>, u64)>,
        next: &mut Tail<B>,
        fresh: Tensor<B>,
    ) -> Result<Tensor<B>> {
        let kernel = u64::from(self.plan.flow.estimator.conv_kernel);
        let cap = kernel - 1;
        let (prior, rows) = old.map_or((None, 0), |(x, n)| (Some(x.as_ref()), *n));
        if cap != 0 {
            *next = Some(history::tail(
                d, prior, rows, &fresh, self.rows, self.width, cap,
            )?);
        }
        let input = if let Some(x) = prior {
            history::join(
                d,
                self.width,
                &[(x, 0, rows), (&fresh, 0, self.rows)],
                Scratch,
            )?
        } else {
            fresh
        };
        let spec = TemporalWindowSpec {
            kernel,
            stride: 1,
            dilation: 1,
            repeat: 1,
            pad_left: cap - rows,
            pad_right: 0,
        };
        let stem = format!("flow.estimator.layers.{}.convolution.{name}", self.index);
        d.temporal(&stem, &input, rows + self.rows, self.width, spec)
    }
}
