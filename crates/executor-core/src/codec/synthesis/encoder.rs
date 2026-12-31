//! Append-visible relative attention, first over codes and then over feature frames.

use std::rc::Rc;

use minifield_engine_api::{
    AllocationClass::{Cache, Scratch},
    CompletionPoll, EncoderOps, ExecutorError, InferenceCompletion, RelativeAttention, Result,
};

use super::{Inputs, history::History};
use crate::session::{
    media::{Device, DeviceTask, Tensor},
    schema::synthesis::SynthesisPlan,
};

mod temporal;

struct Layer<B: EncoderOps> {
    key: History<B>,
    value: History<B>,
}

struct Stack<B: EncoderOps> {
    tail: Option<(Tensor<B>, u64)>,
    layers: Vec<Layer<B>>,
}

impl<B: EncoderOps> Default for Stack<B> {
    fn default() -> Self {
        Self {
            tail: None,
            layers: Vec::new(),
        }
    }
}

pub(crate) struct EncoderState<B: EncoderOps> {
    positions: Option<Tensor<B>>,
    code: Stack<B>,
    frame: Stack<B>,
}

impl<B: EncoderOps> Default for EncoderState<B> {
    fn default() -> Self {
        Self {
            positions: None,
            code: Stack::default(),
            frame: Stack::default(),
        }
    }
}

#[derive(Clone, Copy)]
enum Rate {
    Code,
    Frame,
}

impl Rate {
    fn name(self) -> &'static str {
        match self {
            Self::Code => "code",
            Self::Frame => "frame",
        }
    }
}

// A block holds just the current rate's centered slice across its layers.
struct Block<B: EncoderOps> {
    rate: Rate,
    rows: u64,
    memory: u64,
    positions: Tensor<B>,
    hidden: Tensor<B>,
}

enum Stage<B: EncoderOps> {
    Embed(Vec<u32>),
    Right(Tensor<B>, u64),
    Left(Tensor<B>, Tensor<B>),
    Attention(Block<B>),
    FeedForward(Block<B>),
    Upsample(Tensor<B>),
    FrameInput(Tensor<B>),
    Output(Tensor<B>),
    Done(Tensor<B>),
}

pub(crate) struct EncoderTask<B: EncoderOps> {
    input: Rc<Inputs<B>>,
    prior: Rc<EncoderState<B>>,
    next: EncoderState<B>,
    codes: u64,
    pending: Option<DeviceTask<B, Stage<B>>>,
}

fn positions<B: EncoderOps>(d: &mut Device<'_, B>, plan: &SynthesisPlan) -> Result<Tensor<B>> {
    let encoder = &plan.flow.encoder;
    let width = u64::from(encoder.hidden_size);
    let center = plan.position_capacity()? - 1;
    let rows = 2 * center + 1;
    let count = usize::try_from(rows * width)
        .map_err(|_| ExecutorError::Overflow("relative position table"))?;
    let mut values = vec![0.0; count];
    let stride = encoder.hidden_size as usize;
    let middle = count / stride / 2;
    #[expect(
        clippy::cast_precision_loss,
        reason = "position frequencies use F32 arithmetic"
    )]
    let exponent = -encoder.position_base.ln() / width as f32;
    for channel in (0..stride).step_by(2) {
        #[expect(clippy::cast_precision_loss, reason = "frequency indices round to F32")]
        let frequency = (channel as f32 * exponent).exp();
        for offset in 0..=middle {
            #[expect(
                clippy::cast_precision_loss,
                reason = "positions round before multiplication"
            )]
            let (sin, cos) = (offset as f32 * frequency).sin_cos();
            let positive = (middle - offset) * stride + channel;
            values[positive] = sin;
            values[positive + 1] = cos;
            if offset != 0 {
                let negative = (middle + offset) * stride + channel;
                values[negative] = -sin;
                values[negative + 1] = cos;
            }
        }
    }
    d.upload(&[rows, width], &values, Cache)
}

impl<B: EncoderOps> EncoderTask<B> {
    pub(crate) fn begin(
        input: Rc<Inputs<B>>,
        prior: Rc<EncoderState<B>>,
        codes: Vec<u32>,
        finish: bool,
    ) -> Result<Self> {
        let plan = &input.plan;
        let lookahead = u64::from(plan.flow.lookahead);
        let count = codes.len() as u64;
        let fresh = if finish {
            count
        } else {
            count.saturating_sub(lookahead)
        };
        let limit = if prior.positions.is_none() {
            u64::from(plan.condition.prompt_codes)
        } else {
            u64::from(plan.stream.chunk_codes) + lookahead - 1
        };
        if fresh == 0 || fresh > limit || codes.iter().any(|&id| id >= plan.flow.vocab_size) {
            return Err(ExecutorError::InvalidArgument("invalid encoder code block"));
        }
        let mut next = EncoderState::default();
        let pending = input.weights.submit(|d| {
            if let Some(table) = &prior.positions {
                next.positions = Some(table.clone());
                temporal::embed(d, plan, &codes)
            } else {
                next.positions = Some(positions(d, plan)?);
                Ok(Stage::Embed(codes))
            }
        })?;
        Ok(Self {
            input,
            prior,
            next,
            codes: fresh,
            pending: Some(pending),
        })
    }

    fn start_stack(
        &self,
        d: &mut Device<'_, B>,
        rate: Rate,
        hidden: Tensor<B>,
    ) -> Result<Stage<B>> {
        let plan = &self.input.plan;
        let (old, rows) = match rate {
            Rate::Code => (&self.prior.code, self.codes),
            Rate::Frame => (
                &self.prior.frame,
                self.codes * u64::from(plan.flow.frames_per_code),
            ),
        };
        let width = u64::from(plan.flow.encoder.hidden_size);
        let memory = old.layers.first().map_or(0, |layer| layer.key.rows()) + rows;
        let table = self
            .next
            .positions
            .as_ref()
            .ok_or(ExecutorError::CompletionConsumed)?;
        let positions = d.span(
            table,
            (plan.position_capacity()? - memory) * width,
            &[2 * memory - 1, width],
            Scratch,
        )?;
        Ok(Stage::Attention(Block {
            rate,
            rows,
            memory,
            positions,
            hidden,
        }))
    }

    fn record(&mut self, d: &mut Device<'_, B>, stage: Stage<B>) -> Result<Stage<B>> {
        let plan = &self.input.plan;
        let flow = &plan.flow;
        let encoder = &flow.encoder;
        let width = u64::from(encoder.hidden_size);
        let frames = self.codes * u64::from(flow.frames_per_code);
        match stage {
            Stage::Embed(ids) => temporal::embed(d, plan, &ids),
            Stage::Right(input, rows) => temporal::right(d, flow, input, rows, self.codes),
            Stage::Left(skip, input) => {
                let left = temporal::left(
                    d,
                    flow,
                    &self.prior.code,
                    &mut self.next.code,
                    input,
                    self.codes,
                    Rate::Code,
                )?;
                let hidden = d.make(&[self.codes, width], Scratch, |b, out| {
                    b.add(out, &skip, &left)
                })?;
                self.start_stack(d, Rate::Code, hidden)
            }
            Stage::Attention(mut block) => {
                let (old, next, rate) = match block.rate {
                    Rate::Code => (&self.prior.code, &mut self.next.code, 1),
                    Rate::Frame => (
                        &self.prior.frame,
                        &mut self.next.frame,
                        u64::from(flow.frames_per_code),
                    ),
                };
                let index = next.layers.len();
                let prefix = u64::from(plan.condition.prompt_codes) * rate;
                let recent = u64::from(encoder.history_codes) * rate;
                let layer = block.attend(d, plan, index, old.layers.get(index), prefix, recent)?;
                next.layers.push(layer);
                Ok(Stage::FeedForward(block))
            }
            Stage::FeedForward(mut block) => {
                let (next, depth) = match block.rate {
                    Rate::Code => (&self.next.code, encoder.code_layers),
                    Rate::Frame => (&self.next.frame, encoder.frame_layers),
                };
                let completed = next.layers.len();
                block.feed_forward(d, plan, completed - 1)?;
                Ok(if completed < depth as usize {
                    Stage::Attention(block)
                } else {
                    match block.rate {
                        Rate::Code => Stage::Upsample(block.hidden),
                        Rate::Frame => Stage::Output(block.hidden),
                    }
                })
            }
            Stage::Upsample(input) => {
                let repeated = temporal::repeat(d, flow, input, frames)?;
                let hidden = temporal::left(
                    d,
                    flow,
                    &self.prior.frame,
                    &mut self.next.frame,
                    repeated,
                    frames,
                    Rate::Frame,
                )?;
                Ok(Stage::FrameInput(hidden))
            }
            Stage::FrameInput(input) => {
                let hidden = temporal::project(d, flow, &input, frames, Rate::Frame)?;
                self.start_stack(d, Rate::Frame, hidden)
            }
            Stage::Output(input) => {
                let normalized = d.norm(
                    "flow.encoder.output_norm",
                    &input,
                    frames,
                    width,
                    encoder.norm_eps,
                )?;
                Ok(Stage::Done(d.linear(
                    "flow.encoder.output.weight",
                    &normalized,
                    frames,
                )?))
            }
            Stage::Done(_) => Err(ExecutorError::CompletionConsumed),
        }
    }
}

impl<B: EncoderOps> Block<B> {
    fn attend(
        &mut self,
        d: &mut Device<'_, B>,
        plan: &SynthesisPlan,
        index: usize,
        old: Option<&Layer<B>>,
        prefix: u64,
        recent: u64,
    ) -> Result<Layer<B>> {
        let cfg = &plan.flow.encoder;
        let width = u64::from(cfg.hidden_size);
        let rows = self.rows;
        let layer = format!("flow.encoder.{}.layers.{index}", self.rate.name());
        let norm = d.norm(
            &format!("{layer}.attention_norm"),
            &self.hidden,
            rows,
            width,
            cfg.block_norm_eps,
        )?;
        let stem = format!("{layer}.attention");
        let query = d.linear(&format!("{stem}.q_proj.weight"), &norm, rows)?;
        let key = d.linear_cache(&format!("{stem}.k_proj.weight"), &norm, rows)?;
        let value = d.linear_cache(&format!("{stem}.v_proj.weight"), &norm, rows)?;
        let empty = History::default();
        let (keys, values) = old.map_or((&empty, &empty), |layer| (&layer.key, &layer.value));
        let visible_keys = keys.with_fresh(d, &key, rows, width, false)?;
        let visible_values = values.with_fresh(d, &value, rows, width, false)?;
        let positions = d.linear(
            &format!("{stem}.position_proj.weight"),
            &self.positions,
            2 * self.memory - 1,
        )?;
        let weights = d.weights;
        let attended = d.make(&[rows, width], Scratch, |b, out| {
            b.relative_attention(
                out,
                RelativeAttention {
                    query: &query,
                    key: &visible_keys,
                    value: &visible_values,
                    positions: &positions,
                    content_bias: weights.dense(&format!("{stem}.content_bias"))?,
                    position_bias: weights.dense(&format!("{stem}.position_bias"))?,
                },
            )
        })?;
        let output = d.linear(&format!("{stem}.out_proj.weight"), &attended, rows)?;
        self.hidden = d.make(&[rows, width], Scratch, |b, out| {
            b.add(out, &self.hidden, &output)
        })?;
        Ok(Layer {
            key: keys.push(&key, rows, false, prefix, recent)?,
            value: values.push(&value, rows, false, prefix, recent)?,
        })
    }

    fn feed_forward(
        &mut self,
        d: &mut Device<'_, B>,
        plan: &SynthesisPlan,
        index: usize,
    ) -> Result<()> {
        let cfg = &plan.flow.encoder;
        let width = u64::from(cfg.hidden_size);
        let rows = self.rows;
        let layer = format!("flow.encoder.{}.layers.{index}", self.rate.name());
        let norm = d.norm(
            &format!("{layer}.ffn_norm"),
            &self.hidden,
            rows,
            width,
            cfg.block_norm_eps,
        )?;
        let up = d.linear(&format!("{layer}.feed_forward.input.weight"), &norm, rows)?;
        let active = d.make(&[rows, cfg.intermediate_size.into()], Scratch, |b, out| {
            b.silu(out, &up)
        })?;
        let down = d.linear(
            &format!("{layer}.feed_forward.output.weight"),
            &active,
            rows,
        )?;
        self.hidden = d.make(&[rows, width], Scratch, |b, out| {
            b.add(out, &self.hidden, &down)
        })?;
        Ok(())
    }
}

impl<B: EncoderOps> InferenceCompletion for EncoderTask<B> {
    type Output = (Rc<EncoderState<B>>, Tensor<B>);

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        let Some(task) = &mut self.pending else {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        };
        let CompletionPoll::Ready(result) = task.poll_step() else {
            return CompletionPoll::Pending;
        };
        self.pending = None;
        let result = result.and_then(|stage| {
            if let Stage::Done(mean) = stage {
                let state = Rc::new(std::mem::take(&mut self.next));
                return Ok(Some((state, mean)));
            }
            let weights = self.input.weights.clone();
            self.pending = Some(weights.submit(|d| self.record(d, stage))?);
            Ok(None)
        });
        match result {
            Ok(None) => CompletionPoll::Pending,
            Ok(Some(output)) => CompletionPoll::Ready(Ok(output)),
            Err(error) => {
                self.next = EncoderState::default();
                CompletionPoll::Ready(Err(error))
            }
        }
    }

    fn cancel(&mut self) -> Result<()> {
        let mut task = self
            .pending
            .take()
            .ok_or(ExecutorError::CompletionConsumed)?;
        let result = task.cancel();
        self.next = EncoderState::default();
        result
    }
}

#[cfg(test)]
mod tests;
