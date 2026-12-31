//! One two-rate append and a serial pair of velocity predictions per Euler step.

use std::rc::Rc;

use minifield_engine_api::{
    AllocationClass::Scratch, CompletionPoll, EncoderOps, ExecutorError, InferenceCompletion,
    RectCopy2d, Result, TemporalWindowSpec,
};

use super::{
    Inputs,
    encoder::{EncoderState, EncoderTask},
    estimator::{EstimatorState, EstimatorTask, Modulation},
};
use crate::session::media::{Device, DeviceTask, Tensor};

mod prime;
#[cfg(test)]
mod tests;

pub(crate) use prime::PrimeTask;

pub(super) fn index_f32(index: u32) -> f32 {
    let [a, b, c, d] = index.to_le_bytes();
    f32::from(u16::from_le_bytes([c, d])) * 65_536.0 + f32::from(u16::from_le_bytes([a, b]))
}

struct Step<B: EncoderOps> {
    modulation: Rc<Modulation<B>>,
    dt: f32,
}

struct Parameters<B: EncoderOps> {
    speaker: Tensor<B>,
    steps: Vec<Step<B>>,
}

pub(crate) struct FlowBase<B: EncoderOps> {
    params: Rc<Parameters<B>>,
    initial: Rc<FlowState<B>>,
}

impl<B: EncoderOps> FlowBase<B> {
    pub(crate) fn state(&self) -> Rc<FlowState<B>> {
        Rc::clone(&self.initial)
    }
}

pub(crate) struct FlowState<B: EncoderOps> {
    encoder: Rc<EncoderState<B>>,
    // Step-major, conditioned then plain. Every lane has the same logical length.
    lanes: Vec<Rc<EstimatorState<B>>>,
}

struct Batch<B: EncoderOps> {
    next: FlowState<B>,
    mean: Tensor<B>,
    speaker: Tensor<B>,
    zero: Tensor<B>,
    x: Tensor<B>,
    conditioned: Option<Tensor<B>>,
}

impl<B: EncoderOps> Batch<B> {
    fn pack(&self, d: &mut Device<'_, B>, shape: [u64; 2], prompt: bool) -> Result<Tensor<B>> {
        let [rows, width] = shape;
        let zero = self.zero.as_ref();
        let channels = if self.conditioned.is_some() {
            [self.x.as_ref(), zero, zero, zero]
        } else {
            let condition = if prompt {
                d.weights.dense("condition.prompt_mel")?
            } else {
                zero
            };
            [
                self.x.as_ref(),
                self.mean.as_ref(),
                self.speaker.as_ref(),
                condition,
            ]
        };
        d.make(&[rows, 4 * width], Scratch, |backend, out| {
            for (column, source) in channels.into_iter().enumerate() {
                let rect = RectCopy2d::new(0, 0, 0, column as u64 * width, rows, width);
                backend.copy_rect_2d(out, source, rect)?;
            }
            Ok(())
        })
    }

    fn advance(
        &self,
        d: &mut Device<'_, B>,
        shape: [u64; 2],
        conditioned: &B::Buffer,
        plain: &B::Buffer,
        guidance: f32,
        dt: f32,
    ) -> Result<Tensor<B>> {
        let weighted = d.make(&shape, Scratch, |b, out| {
            b.scaled_add(out, &self.zero, conditioned, 1.0 + guidance)
        })?;
        let velocity = d.make(&shape, Scratch, |b, out| {
            b.scaled_add(out, &weighted, plain, -guidance)
        })?;
        d.make(&shape, Scratch, |b, out| {
            b.scaled_add(out, &self.x, &velocity, dt)
        })
    }
}

enum Phase<B: EncoderOps> {
    Encode(Box<EncoderTask<B>>),
    Initialize(DeviceTask<B, Batch<B>>),
    Pack(DeviceTask<B, Tensor<B>>),
    Predict(Box<EstimatorTask<B>>),
    Update(DeviceTask<B, Tensor<B>>),
}

struct Work<B: EncoderOps> {
    input: Rc<Inputs<B>>,
    params: Rc<Parameters<B>>,
    prior: Option<Rc<FlowState<B>>>,
    shape: [u64; 2],
    batch: Option<Batch<B>>,
    phase: Phase<B>,
}

pub(crate) struct FlowTask<B: EncoderOps> {
    work: Option<Work<B>>,
}

impl<B: EncoderOps> FlowTask<B> {
    pub(crate) fn begin(
        input: Rc<Inputs<B>>,
        base: Rc<FlowBase<B>>,
        prior: Rc<FlowState<B>>,
        codes: Vec<u32>,
        finish: bool,
    ) -> Result<Self> {
        let params = Rc::clone(&base.params);
        drop(base);
        Self::start(input, params, Some(prior), codes, finish)
    }

    fn start(
        input: Rc<Inputs<B>>,
        params: Rc<Parameters<B>>,
        prior: Option<Rc<FlowState<B>>>,
        codes: Vec<u32>,
        finish: bool,
    ) -> Result<Self> {
        let cfg = &input.plan.flow;
        let right = if finish { 0 } else { cfg.lookahead as usize };
        let count = codes.len().saturating_sub(right) as u64;
        let encoder = prior.as_ref().map_or_else(
            || Rc::new(EncoderState::default()),
            |state| Rc::clone(&state.encoder),
        );
        let task = EncoderTask::begin(Rc::clone(&input), encoder, codes, finish)?;
        // The encoder admitted a nonempty append bounded by the checked plan.
        let shape = [
            count * u64::from(cfg.frames_per_code),
            cfg.feature_size.into(),
        ];
        Ok(Self {
            work: Some(Work {
                input,
                params,
                prior,
                shape,
                batch: None,
                phase: Phase::Encode(Box::new(task)),
            }),
        })
    }
}

fn ready<T: InferenceCompletion>(task: &mut T) -> Result<Option<T::Output>> {
    match task.poll_step() {
        CompletionPoll::Ready(result) => result.map(Some),
        CompletionPoll::Pending => Ok(None),
    }
}

impl<B: EncoderOps> Work<B> {
    fn initialize(&self, encoder: Rc<EncoderState<B>>, mean: Tensor<B>) -> Result<Phase<B>> {
        let [frames, width] = self.shape;
        let offset = self.prior.as_ref().map_or(0, |state| state.lanes[0].rows());
        let scale = self.input.plan.flow.solver.noise_scale;
        let task = self.input.weights.submit(|d| {
            let table = d.weights.dense("condition.flow_noise")?;
            let noise = d.span(table, offset * width, &self.shape, Scratch)?;
            let zero = d.zeros(&self.shape, Scratch)?;
            let x = if scale.to_bits() == 1.0_f32.to_bits() {
                noise
            } else {
                d.make(&self.shape, Scratch, |b, out| {
                    b.scaled_add(out, &zero, &noise, scale)
                })?
            };
            let repeat = TemporalWindowSpec {
                kernel: 1,
                stride: 1,
                dilation: 1,
                repeat: frames,
                pad_left: 0,
                pad_right: 0,
            };
            let speaker = d.make(&self.shape, Scratch, |b, out| {
                b.temporal_windows(out, &self.params.speaker, repeat, 0)
            })?;
            Ok(Batch {
                next: FlowState {
                    encoder,
                    lanes: Vec::with_capacity(2 * self.params.steps.len()),
                },
                mean,
                speaker,
                zero,
                x,
                conditioned: None,
            })
        })?;
        Ok(Phase::Initialize(task))
    }

    fn step(&mut self) -> Result<Option<Batch<B>>> {
        let weights = &self.input.weights;
        match &mut self.phase {
            Phase::Encode(task) => {
                let Some((encoder, mean)) = ready(task.as_mut())? else {
                    return Ok(None);
                };
                self.phase = self.initialize(encoder, mean)?;
                return Ok(None);
            }
            Phase::Initialize(task) => {
                let Some(batch) = ready(task)? else {
                    return Ok(None);
                };
                self.batch = Some(batch);
            }
            Phase::Pack(task) => {
                let Some(features) = ready(task)? else {
                    return Ok(None);
                };
                let batch = self
                    .batch
                    .as_ref()
                    .ok_or(ExecutorError::CompletionConsumed)?;
                let lane = batch.next.lanes.len();
                let prior = self.prior.as_ref().map_or_else(
                    || Rc::new(EstimatorState::default()),
                    |state| Rc::clone(&state.lanes[lane]),
                );
                self.phase = Phase::Predict(Box::new(EstimatorTask::begin(
                    Rc::clone(&self.input),
                    prior,
                    Rc::clone(&self.params.steps[lane / 2].modulation),
                    features,
                    self.shape[0],
                )?));
                return Ok(None);
            }
            Phase::Predict(task) => {
                let Some((state, velocity)) = ready(task.as_mut())? else {
                    return Ok(None);
                };
                let batch = self
                    .batch
                    .as_mut()
                    .ok_or(ExecutorError::CompletionConsumed)?;
                let step = &self.params.steps[batch.next.lanes.len() / 2];
                batch.next.lanes.push(state);
                if let Some(conditioned) = batch.conditioned.take() {
                    let guidance = self.input.plan.flow.solver.guidance;
                    self.phase = Phase::Update(weights.submit(|d| {
                        batch.advance(d, self.shape, &conditioned, &velocity, guidance, step.dt)
                    })?);
                    return Ok(None);
                }
                batch.conditioned = Some(velocity);
            }
            Phase::Update(task) => {
                let Some(x) = ready(task)? else {
                    return Ok(None);
                };
                let batch = self
                    .batch
                    .as_mut()
                    .ok_or(ExecutorError::CompletionConsumed)?;
                batch.x = x;
                if batch.next.lanes.len() == 2 * self.params.steps.len() {
                    return Ok(self.batch.take());
                }
            }
        }
        let batch = self
            .batch
            .as_ref()
            .ok_or(ExecutorError::CompletionConsumed)?;
        self.phase =
            Phase::Pack(weights.submit(|d| batch.pack(d, self.shape, self.prior.is_none()))?);
        Ok(None)
    }
}

impl<B: EncoderOps> InferenceCompletion for FlowTask<B> {
    type Output = (Rc<FlowState<B>>, Tensor<B>, u64);

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        let Some(mut work) = self.work.take() else {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        };
        match work.step() {
            Ok(None) => {
                self.work = Some(work);
                CompletionPoll::Pending
            }
            Ok(Some(batch)) => {
                CompletionPoll::Ready(Ok((Rc::new(batch.next), batch.x, work.shape[0])))
            }
            Err(error) => CompletionPoll::Ready(Err(error)),
        }
    }

    fn cancel(&mut self) -> Result<()> {
        let mut work = self.work.take().ok_or(ExecutorError::CompletionConsumed)?;
        match &mut work.phase {
            Phase::Encode(task) => task.cancel(),
            Phase::Initialize(task) => task.cancel(),
            Phase::Predict(task) => task.cancel(),
            Phase::Pack(task) | Phase::Update(task) => task.cancel(),
        }
    }
}
