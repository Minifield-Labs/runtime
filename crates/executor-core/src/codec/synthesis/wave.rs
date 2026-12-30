//! A flow call is one transaction. Only its bounded pitch and synthesis windows
//! revisit history; each oscillator frame and each output sample advances once.

mod clock;
#[cfg(test)]
mod tests;

use self::clock::{Clock, Timing};
use super::{Inputs, decode::DecodeTask, history, source::SourceTask};
use crate::session::media::{Device, DeviceTask, Tensor};
use minifield_engine_api::{
    AllocationClass,
    AllocationClass::{Cache, Scratch},
    CompletionPoll, EncoderOps, ExecutorError, InferenceCompletion, Result,
};
use std::{ops::Range, rc::Rc};

pub(crate) struct WaveState<B: EncoderOps> {
    clock: Clock,
    mel: Option<Tensor<B>>,
    source: Option<Tensor<B>>,
    phase: Option<Tensor<B>>,
}

impl<B: EncoderOps> Default for WaveState<B> {
    fn default() -> Self {
        Self {
            clock: Clock::default(),
            mel: None,
            source: None,
            phase: None,
        }
    }
}

// Two adjacent device matrices indexed by absolute row. The second matrix
// can contain the entire flow call, even when only one block is requested.
struct Window<'a, B: EncoderOps> {
    old: Option<&'a B::Buffer>,
    start: u64,
    split: u64,
    fresh: &'a Tensor<B>,
    end: u64,
    width: u64,
}

impl<B: EncoderOps> Window<'_, B> {
    fn rows(
        &self,
        device: &mut Device<'_, B>,
        range: Range<u64>,
        class: AllocationClass,
    ) -> Result<Tensor<B>> {
        let count = range.end - range.start;
        if range.start >= self.split {
            if class == Scratch && range.start == self.split && range.end == self.end {
                return Ok(Rc::clone(self.fresh));
            }
            return device.span(
                self.fresh,
                (range.start - self.split) * self.width,
                &[count, self.width],
                class,
            );
        }
        let old = self
            .old
            .ok_or(ExecutorError::InvalidShape("wave history"))?;
        let offset = range.start - self.start;
        if range.end <= self.split {
            return device.span(old, offset * self.width, &[count, self.width], class);
        }
        history::join(
            device,
            self.width,
            &[
                (old, offset, self.split - range.start),
                (self.fresh, 0, range.end - self.split),
            ],
            class,
        )
    }
}

struct Prepared<B: EncoderOps> {
    source: Option<Tensor<B>>,
    mel: Option<Tensor<B>>,
    decode: Option<(Tensor<B>, Tensor<B>)>,
}

enum Stage<B: EncoderOps> {
    Floor(DeviceTask<B, Tensor<B>>),
    Block,
    Pitch(DeviceTask<B, Tensor<B>>),
    Source(SourceTask<B>),
    Assemble(DeviceTask<B, Prepared<B>>),
    Decode(Box<DecodeTask<B>>, u64),
}

struct Run<B: EncoderOps> {
    input: Rc<Inputs<B>>,
    plan: Tensor<B>,
    timing: Timing,
    fresh: Tensor<B>,
    origin: Clock,
    end: u64,
    finish: bool,
    state: WaveState<B>,
    stage: Stage<B>,
    pcm: Vec<i16>,
}

pub(crate) struct WaveTask<B: EncoderOps> {
    active: Option<Run<B>>,
}

impl<B: EncoderOps> WaveTask<B> {
    pub(crate) fn begin(
        input: Rc<Inputs<B>>,
        plan: Tensor<B>,
        prior: Rc<WaveState<B>>,
        mel: Tensor<B>,
        frames: u64,
        finish: bool,
    ) -> Result<Self> {
        let flow = &input.plan.flow;
        let max_codes = input.plan.stream.chunk_codes + flow.lookahead - 1;
        let limit = u64::from(max_codes) * u64::from(flow.frames_per_code);
        if prior.clock.drained || frames == 0 || frames > limit {
            return Err(ExecutorError::InvalidArgument("invalid waveform append"));
        }
        let timing = Timing::new(&input.plan);
        let start = prior.clock.received;
        let end = start
            .checked_add(frames)
            .ok_or(ExecutorError::Overflow("waveform frame clock"))?;
        let pcm = timing.output(prior.clock, end, finish)?;
        // Take the minima over the original whole chunk, before any block split.
        let budget = u64::from(input.plan.stream.floor_frames).saturating_sub(start);
        let first = if budget == 0 {
            Stage::Block
        } else {
            let width = u64::from(input.plan.harmonic.input_size);
            Stage::Floor(input.weights.submit(|device| {
                device.make(&[frames, width], Scratch, |backend, out| {
                    backend.prefix_min_rows(out, &mel, budget.min(frames))
                })
            })?)
        };
        let state = Rc::try_unwrap(prior).unwrap_or_else(|prior| WaveState {
            clock: prior.clock,
            mel: prior.mel.clone(),
            source: prior.source.clone(),
            phase: prior.phase.clone(),
        });
        Ok(Self {
            active: Some(Run {
                input,
                plan,
                timing,
                fresh: mel,
                origin: state.clock,
                end,
                finish,
                state,
                stage: first,
                pcm,
            }),
        })
    }
}

impl<B: EncoderOps> Run<B> {
    fn decode_start(&self, clock: Clock) -> u64 {
        clock
            .emitted
            .saturating_sub(self.input.plan.harmonic.history.into())
    }

    fn pitch_start(&self, clock: Clock) -> u64 {
        clock
            .source
            .saturating_sub(self.input.plan.harmonic.pitch_left.into())
    }

    fn mel_start(&self, clock: Clock) -> u64 {
        self.decode_start(clock).min(self.pitch_start(clock))
    }

    fn mel(&self) -> Window<'_, B> {
        Window {
            old: self.state.mel.as_deref(),
            start: self.mel_start(self.origin),
            split: self.origin.received,
            fresh: &self.fresh,
            end: self.end,
            width: self.input.plan.harmonic.input_size.into(),
        }
    }

    fn source(&self, mel: Tensor<B>, next: Clock) -> Result<Stage<B>> {
        let old = self.state.clock;
        let first = self.pitch_start(old);
        Ok(Stage::Source(SourceTask::begin(
            Rc::clone(&self.input),
            mel,
            next.received - first,
            old.source - first,
            old.source * self.timing.hop,
            self.state.phase.clone(),
            next.drained,
        )?))
    }

    fn assemble(&self, next: Clock, fresh: Option<&Tensor<B>>) -> Result<Stage<B>> {
        let old = self.state.clock;
        let hop = self.timing.hop;
        let first = self.decode_start(old);
        let keep = self.decode_start(next);
        let emit = next.emitted > old.emitted;
        let task = self.input.weights.submit(|device| {
            let mel = if next.drained {
                None
            } else if !self.finish && next.received == self.end {
                let range = self.mel_start(next)..self.end;
                Some(self.mel().rows(device, range, Cache)?)
            } else {
                self.state.mel.clone()
            };
            let (source, signal) = if let Some(fresh) = fresh {
                let window = Window {
                    old: self.state.source.as_deref(),
                    start: first * hop,
                    split: old.source * hop,
                    fresh,
                    end: next.source * hop,
                    width: 1,
                };
                let tail = if next.drained {
                    None
                } else {
                    Some(window.rows(device, keep * hop..next.source * hop, Cache)?)
                };
                let signal = if !emit {
                    None
                } else if keep == first && !next.drained {
                    tail.clone()
                } else {
                    Some(window.rows(device, first * hop..next.source * hop, Scratch)?)
                };
                (tail, signal)
            } else {
                // Either pitch is still waiting, or all its rows preceded the drain.
                (None, self.state.source.clone())
            };
            let decode = if emit {
                let signal = signal.ok_or(ExecutorError::InvalidShape("missing source"))?;
                Some((
                    self.mel().rows(device, first..next.source, Scratch)?,
                    signal,
                ))
            } else {
                None
            };
            Ok(Prepared {
                source,
                mel,
                decode,
            })
        })?;
        Ok(Stage::Assemble(task))
    }

    fn advance(&mut self) -> Result<bool> {
        let old = self.state.clock;
        let next = self.timing.next(old, self.end);
        self.stage = match &mut self.stage {
            Stage::Floor(task) => {
                let CompletionPoll::Ready(result) = task.poll_step() else {
                    return Ok(false);
                };
                self.fresh = result?;
                Stage::Block
            }
            Stage::Block => {
                if old.drained || old.received == self.end && !self.finish {
                    self.input.weights.validate_live()?;
                    return Ok(true);
                }
                if next.source > old.source {
                    let range = self.pitch_start(old)..next.received;
                    if range.start == self.origin.received && range.end == self.end {
                        self.source(Rc::clone(&self.fresh), next)?
                    } else {
                        let task = self
                            .input
                            .weights
                            .submit(|d| self.mel().rows(d, range, Scratch))?;
                        Stage::Pitch(task)
                    }
                } else if next.drained || !self.finish && next.received == self.end {
                    self.assemble(next, None)?
                } else {
                    self.state.clock = next;
                    Stage::Block
                }
            }
            Stage::Pitch(task) => {
                let CompletionPoll::Ready(result) = task.poll_step() else {
                    return Ok(false);
                };
                self.source(result?, next)?
            }
            Stage::Source(task) => {
                let CompletionPoll::Ready(result) = task.poll_step() else {
                    return Ok(false);
                };
                let (source, phase) = result?;
                self.state.phase = Some(phase);
                self.assemble(next, Some(&source))?
            }
            Stage::Assemble(task) => {
                let CompletionPoll::Ready(result) = task.poll_step() else {
                    return Ok(false);
                };
                let prepared = result?;
                self.state.clock = next;
                if next.drained {
                    self.state.phase = None;
                }
                self.state.mel = prepared.mel;
                self.state.source = prepared.source;
                if let Some((mel, source)) = prepared.decode {
                    let first = self.decode_start(old);
                    let task = DecodeTask::begin(
                        Rc::clone(&self.input),
                        mel,
                        source,
                        Rc::clone(&self.plan),
                        next.source - first,
                        old.emitted - first,
                        next.drained,
                    )?;
                    Stage::Decode(Box::new(task), old.emitted)
                } else {
                    Stage::Block
                }
            }
            Stage::Decode(task, from) => {
                let CompletionPoll::Ready(result) = task.poll_step() else {
                    return Ok(false);
                };
                self.timing
                    .append(&mut self.pcm, *from, old.emitted, &result?)?;
                Stage::Block
            }
        };
        Ok(false)
    }
}

impl<B: EncoderOps> InferenceCompletion for WaveTask<B> {
    type Output = (Rc<WaveState<B>>, Vec<i16>);

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        let Some(run) = self.active.as_mut() else {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        };
        match run.advance() {
            Ok(false) => CompletionPoll::Pending,
            Ok(true) => CompletionPoll::Ready(
                self.active
                    .take()
                    .map(|run| (Rc::new(run.state), run.pcm))
                    .ok_or(ExecutorError::CompletionConsumed),
            ),
            Err(error) => {
                self.active = None;
                CompletionPoll::Ready(Err(error))
            }
        }
    }

    fn cancel(&mut self) -> Result<()> {
        let mut run = self
            .active
            .take()
            .ok_or(ExecutorError::CompletionConsumed)?;
        match &mut run.stage {
            Stage::Floor(task) | Stage::Pitch(task) => task.cancel(),
            Stage::Source(task) => task.cancel(),
            Stage::Assemble(task) => task.cancel(),
            Stage::Decode(task, _) => task.cancel(),
            Stage::Block => Ok(()),
        }
    }
}
