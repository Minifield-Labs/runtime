//! Build the shared voice projection, time modulation and initial histories once.

use std::{mem, rc::Rc};

use minifield_engine_api::{
    AllocationClass::Scratch, CompletionPoll, EncoderOps, ExecutorError, InferenceCompletion,
    Result,
};

use super::{
    super::estimator::project_time, FlowBase, FlowTask, Inputs, Modulation, Parameters, Step,
    index_f32, ready,
};
use crate::session::media::{Device, DeviceTask, MediaTask, Tensor};

fn code(value: f32, vocab: u32) -> Result<u32> {
    if !value.is_finite() || value < 0.0 || value >= index_f32(vocab) || value.fract() != 0.0 {
        return Err(ExecutorError::InvalidArgument("invalid prompt code"));
    }
    if value == 0.0 {
        return Ok(0);
    }
    // Positive integer below 2^24: recover the significand with its implicit one,
    // then shift the binary point by the number of unused fraction bits.
    let bits = value.to_bits();
    let unit = 1 << (f32::MANTISSA_DIGITS - 1);
    let exponent = (bits >> (f32::MANTISSA_DIGITS - 1)) - 127;
    Ok((unit | (bits & (unit - 1))) >> (f32::MANTISSA_DIGITS - 1 - exponent))
}

fn endpoint(index: u32, steps: u32) -> f32 {
    // Evaluate linspace from the nearer endpoint before the cosine transform.
    let stride = index_f32(steps).recip();
    let fraction = if index < steps.midpoint(1) {
        index_f32(index) * stride
    } else {
        (-index_f32(steps - index)).mul_add(stride, 1.0)
    };
    1.0 - (fraction * 0.5 * std::f32::consts::PI).cos()
}

fn marker<B: EncoderOps>(d: &mut Device<'_, B>, mel: &B::Buffer, frames: u64) -> Result<Tensor<B>> {
    // A nonfinite member poisons its row's index, then the single readback.
    let rows = d.make(&[frames], Scratch, |b, out| b.argmax(out, mel))?;
    let row = d.span(&rows, 0, &[1, frames], Scratch)?;
    d.make(&[1], Scratch, |b, out| b.argmax(out, &row))
}

enum Phase<B: EncoderOps> {
    Codes(MediaTask<B>),
    Speaker(DeviceTask<B, Tensor<B>>),
    Project(Tensor<B>, DeviceTask<B, Modulation<B>>),
    Solve(Rc<Parameters<B>>, Box<FlowTask<B>>),
    Reduce(Rc<FlowBase<B>>, DeviceTask<B, Tensor<B>>),
    Validate(Rc<FlowBase<B>>, MediaTask<B>),
}

struct Prime<B: EncoderOps> {
    input: Rc<Inputs<B>>,
    phase: Phase<B>,
    codes: Vec<u32>,
    time: f32,
    steps: Vec<Step<B>>,
}

pub(crate) struct PrimeTask<B: EncoderOps> {
    work: Option<Prime<B>>,
}

impl<B: EncoderOps> PrimeTask<B> {
    pub(crate) fn begin(input: Rc<Inputs<B>>) -> Result<Self> {
        let count = input.plan.condition.prompt_codes as usize;
        let read = input.weights.read_dense("condition.prompt_codes", count)?;
        Ok(Self {
            work: Some(Prime {
                input,
                phase: Phase::Codes(read),
                codes: Vec::new(),
                time: 0.0,
                steps: Vec::new(),
            }),
        })
    }
}

impl<B: EncoderOps> Prime<B> {
    fn step(&mut self) -> Result<Option<Rc<FlowBase<B>>>> {
        let cfg = &self.input.plan.flow;
        let weights = &self.input.weights;
        let speaker = match &mut self.phase {
            Phase::Codes(task) => {
                let Some(values) = ready(task)? else {
                    return Ok(None);
                };
                self.codes
                    .reserve_exact(values.len() + cfg.lookahead as usize);
                for value in values {
                    self.codes.push(code(value, cfg.vocab_size)?);
                }
                self.codes.extend_from_within(..cfg.lookahead as usize);
                self.phase = Phase::Speaker(weights.submit(|d| {
                    let shape = [1, u64::from(cfg.speaker_size)];
                    let vector = d.weights.dense("condition.speaker")?;
                    let row = d.span(vector, 0, &shape, Scratch)?;
                    let normalized = d.make(&shape, Scratch, |b, out| {
                        b.normalize_rows(out, &row, cfg.speaker_l2_eps)
                    })?;
                    d.linear_cache("flow.speaker.weight", &normalized, 1)
                })?);
                return Ok(None);
            }
            Phase::Speaker(task) => {
                let Some(speaker) = ready(task)? else {
                    return Ok(None);
                };
                speaker
            }
            Phase::Project(speaker, task) => {
                let Some(modulation) = ready(task)? else {
                    return Ok(None);
                };
                let index = u32::try_from(self.steps.len() + 1)
                    .map_err(|_| ExecutorError::Overflow("flow step index"))?;
                let dt = endpoint(index, cfg.solver.steps) - self.time;
                self.steps.push(Step {
                    modulation: Rc::new(modulation),
                    dt,
                });
                self.time += dt;
                Rc::clone(speaker)
            }
            Phase::Solve(params, task) => {
                let Some((initial, mel, frames)) = ready(task.as_mut())? else {
                    return Ok(None);
                };
                let check = weights.submit(|d| marker(d, &mel, frames))?;
                let base = FlowBase {
                    params: Rc::clone(params),
                    initial,
                };
                self.phase = Phase::Reduce(Rc::new(base), check);
                return Ok(None);
            }
            Phase::Reduce(base, task) => {
                let Some(check) = ready(task)? else {
                    return Ok(None);
                };
                self.phase = Phase::Validate(Rc::clone(base), weights.read(check, 1)?);
                return Ok(None);
            }
            Phase::Validate(base, task) => {
                return Ok(ready(task)?.map(|_| Rc::clone(base)));
            }
        };
        self.phase = if self.steps.len() < cfg.solver.steps as usize {
            let project = weights.submit(|d| project_time(d, cfg, self.time))?;
            Phase::Project(speaker, project)
        } else {
            let params = Rc::new(Parameters {
                speaker,
                steps: mem::take(&mut self.steps),
            });
            let task = FlowTask::start(
                Rc::clone(&self.input),
                Rc::clone(&params),
                None,
                mem::take(&mut self.codes),
                false,
            )?;
            Phase::Solve(params, Box::new(task))
        };
        Ok(None)
    }
}

impl<B: EncoderOps> InferenceCompletion for PrimeTask<B> {
    type Output = Rc<FlowBase<B>>;

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        let Some(mut work) = self.work.take() else {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        };
        match work.step() {
            Ok(None) => {
                self.work = Some(work);
                CompletionPoll::Pending
            }
            Ok(Some(base)) => CompletionPoll::Ready(Ok(base)),
            Err(error) => CompletionPoll::Ready(Err(error)),
        }
    }

    fn cancel(&mut self) -> Result<()> {
        let mut work = self.work.take().ok_or(ExecutorError::CompletionConsumed)?;
        match &mut work.phase {
            Phase::Codes(task) | Phase::Validate(_, task) => task.cancel(),
            Phase::Speaker(task) | Phase::Reduce(_, task) => task.cancel(),
            Phase::Project(_, task) => task.cancel(),
            Phase::Solve(_, task) => task.cancel(),
        }
    }
}
