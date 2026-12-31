//! One unpublished unit, including all feature chunks it makes available.

use std::{mem, rc::Rc};

use minifield_engine_api::{
    CompletionPoll, EncoderOps, ExecutorError, InferenceCompletion, Result,
};

use super::{
    FlowBase, Inputs, Mark, Synthesis, SynthesisPlan, Tensor,
    causal::{UnitState, UnitTask},
    flow::{FlowState, FlowTask},
    wave::{WaveState, WaveTask},
};

pub(crate) struct Turn<B: EncoderOps> {
    seed: u64,
    unit: Rc<UnitState<B>>,
    queue: Vec<u32>,
    flow: Rc<FlowState<B>>,
    wave: Rc<WaveState<B>>,
}

impl<B: EncoderOps> Turn<B> {
    pub(crate) fn position(&self) -> u64 {
        self.unit.position()
    }
}

enum Phase<B: EncoderOps> {
    Unit(Box<UnitTask<B>>),
    Queue,
    Flow { task: Box<FlowTask<B>>, last: bool },
    Wave(Box<WaveTask<B>>),
}

struct Work<B: EncoderOps> {
    input: Rc<Inputs<B>>,
    base: Rc<FlowBase<B>>,
    spectrum: Tensor<B>,
    turn: Turn<B>,
    phase: Phase<B>,
    finish: bool,
    consumed: usize,
    pcm: Vec<i16>,
    sample_limit: usize,
}

pub(crate) struct SynthesisTask<B: EncoderOps> {
    work: Option<Work<B>>,
}

impl<B: EncoderOps> Synthesis<B> {
    fn queue_capacity(&self, prior: Option<&Turn<B>>, max_steps: u32) -> Result<usize> {
        let plan = self.plan();
        if max_steps > plan.sampling.max_draws {
            return Err(ExecutorError::InvalidArgument("invalid synthesis unit"));
        }
        // The committed queue includes any retained lookahead. The final
        // draw is discarded, and a drain makes no new draws.
        let count = prior.map_or(plan.stream.prefix_codes as usize, |turn| turn.queue.len());
        count
            .checked_add(max_steps.saturating_sub(1) as usize)
            .ok_or(ExecutorError::Overflow("synthesis queue"))
    }

    pub(crate) fn pcm_limit(&self, prior: Option<&Turn<B>>, max_steps: u32) -> Result<usize> {
        sample_limit(self.plan(), self.queue_capacity(prior, max_steps)?)
    }

    pub(crate) fn begin(
        self: &Rc<Self>,
        prior: Option<Rc<Turn<B>>>,
        marks: Vec<Rc<Mark<B>>>,
        max_steps: u32,
        min_steps: u32,
        seed: u64,
        finish: bool,
    ) -> Result<SynthesisTask<B>> {
        let base = self
            .base
            .get()
            .ok_or(ExecutorError::InvalidArgument("synthesis is not prepared"))?;
        let plan = self.plan();
        let drain = finish && prior.is_some() && marks.is_empty();
        let minimum = if prior.is_none() || finish {
            0
        } else {
            max_steps
        };
        let capacity = self.queue_capacity(prior.as_deref(), max_steps)?;
        if (!drain && (marks.is_empty() || max_steps == 0)) || min_steps != minimum {
            return Err(ExecutorError::InvalidArgument("invalid synthesis unit"));
        }
        if prior.as_ref().is_some_and(|turn| turn.seed != seed) {
            return Err(ExecutorError::InvalidArgument("changed synthesis seed"));
        }
        self.input.weights.validate_live()?;
        self.sequence().validate_live()?;
        let stream = plan.stream;
        let mut queue = Vec::new();
        queue
            .try_reserve_exact(capacity)
            .map_err(|_| ExecutorError::ResourceLimit("synthesis queue"))?;
        let (unit, flow, wave) = if let Some(state) = prior {
            queue.extend_from_slice(&state.queue);
            (
                Rc::clone(&state.unit),
                Rc::clone(&state.flow),
                Rc::clone(&state.wave),
            )
        } else {
            queue.resize(stream.prefix_codes as usize, stream.silence_code);
            (
                Rc::new(UnitState::new(seed)),
                base.flow.state(),
                Rc::new(WaveState::default()),
            )
        };
        let initial_limit = sample_limit(plan, queue.len())?;
        let phase = if max_steps == 0 {
            Phase::Queue
        } else {
            Phase::Unit(Box::new(UnitTask::begin(
                Rc::clone(&self.input),
                Rc::clone(&unit),
                marks,
                max_steps,
                min_steps,
                finish,
            )?))
        };
        Ok(SynthesisTask {
            work: Some(Work {
                input: Rc::clone(&self.input),
                base: Rc::clone(&base.flow),
                spectrum: Rc::clone(&base.spectrum),
                turn: Turn {
                    seed,
                    unit,
                    queue,
                    flow,
                    wave,
                },
                phase,
                finish,
                consumed: 0,
                pcm: Vec::new(),
                sample_limit: initial_limit,
            }),
        })
    }
}

// The unit can release a previous delayed suffix and the one-time alignment pad.
fn sample_limit(plan: &SynthesisPlan, codes: usize) -> Result<usize> {
    let delay = plan.harmonic.delay as usize;
    codes
        .checked_mul(plan.flow.frames_per_code as usize)
        .and_then(|frames| frames.checked_add(delay))
        .and_then(|frames| frames.checked_add(delay))
        .and_then(|frames| frames.checked_mul(plan.harmonic.frame_hop as usize))
        .ok_or(ExecutorError::Overflow("synthesis sample count"))
}

impl<B: EncoderOps> Work<B> {
    /// Even on finish, all full windows are nonfinal. Positive lookahead
    /// guarantees a nonempty final residue whenever any mel has been produced.
    fn dispatch(&mut self) -> Result<bool> {
        let plan = &self.input.plan;
        let chunk = plan.stream.chunk_codes as usize;
        let threshold = chunk + plan.flow.lookahead as usize;
        let queue = &mut self.turn.queue;
        let remaining = &queue[self.consumed..];
        let last = remaining.len() < threshold;
        if last && (!self.finish || remaining.is_empty()) {
            queue.drain(..self.consumed);
            return Ok(true);
        }
        // Move a single result directly. If another call is needed, grow the
        // first result once, before the next waveform buffer is allocated.
        if !self.pcm.is_empty() && self.pcm.capacity() < self.sample_limit {
            self.pcm
                .try_reserve_exact(self.sample_limit - self.pcm.len())
                .map_err(|_| ExecutorError::ResourceLimit("synthesis samples"))?;
        }
        let codes = if last {
            queue.drain(..self.consumed);
            self.consumed = 0;
            mem::take(queue)
        } else {
            self.consumed += chunk;
            remaining[..threshold].to_vec()
        };
        let task = FlowTask::begin(
            Rc::clone(&self.input),
            Rc::clone(&self.base),
            Rc::clone(&self.turn.flow),
            codes,
            last,
        )?;
        self.phase = Phase::Flow {
            task: Box::new(task),
            last,
        };
        Ok(false)
    }

    fn append(&mut self, samples: Vec<i16>) -> Result<()> {
        if samples.len() > self.sample_limit - self.pcm.len() {
            return Err(ExecutorError::InvalidShape("synthesis sample overrun"));
        }
        if self.pcm.is_empty() {
            self.pcm = samples;
        } else {
            self.pcm.extend_from_slice(&samples);
        }
        Ok(())
    }

    fn step(&mut self) -> Result<bool> {
        match &mut self.phase {
            Phase::Unit(task) => {
                let CompletionPoll::Ready(result) = task.poll_step() else {
                    return Ok(false);
                };
                let (unit, codes) = result?;
                self.turn.unit = unit;
                self.turn.queue.extend(codes);
                self.sample_limit = sample_limit(&self.input.plan, self.turn.queue.len())?;
                self.phase = Phase::Queue;
            }
            Phase::Queue => return self.dispatch(),
            Phase::Flow { task, last } => {
                let CompletionPoll::Ready(result) = task.poll_step() else {
                    return Ok(false);
                };
                let (flow, mel, frames) = result?;
                self.turn.flow = flow;
                self.phase = Phase::Wave(Box::new(WaveTask::begin(
                    Rc::clone(&self.input),
                    Rc::clone(&self.spectrum),
                    Rc::clone(&self.turn.wave),
                    mel,
                    frames,
                    *last,
                )?));
            }
            Phase::Wave(task) => {
                let CompletionPoll::Ready(result) = task.poll_step() else {
                    return Ok(false);
                };
                let (wave, samples) = result?;
                self.turn.wave = wave;
                self.append(samples)?;
                self.phase = Phase::Queue;
            }
        }
        Ok(false)
    }
}

impl<B: EncoderOps> InferenceCompletion for SynthesisTask<B> {
    type Output = (Option<Rc<Turn<B>>>, Vec<i16>);

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        let Some(work) = &mut self.work else {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        };
        match work.step() {
            Ok(false) => return CompletionPoll::Pending,
            Err(error) => {
                self.work = None;
                return CompletionPoll::Ready(Err(error));
            }
            Ok(true) => {}
        }
        CompletionPoll::Ready(
            self.work
                .take()
                .ok_or(ExecutorError::CompletionConsumed)
                .and_then(|work| {
                    work.input.weights.validate_live()?;
                    let turn = (!work.finish).then(|| Rc::new(work.turn));
                    Ok((turn, work.pcm))
                }),
        )
    }

    fn cancel(&mut self) -> Result<()> {
        let mut work = self.work.take().ok_or(ExecutorError::CompletionConsumed)?;
        match &mut work.phase {
            Phase::Unit(task) => task.cancel(),
            Phase::Queue => Ok(()),
            Phase::Flow { task, .. } => task.cancel(),
            Phase::Wave(task) => task.cancel(),
        }
    }
}
