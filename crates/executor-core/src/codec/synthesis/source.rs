//! Only the newly available pitch rows advance the oscillator. Its prior phase
//! remains immutable until the caller commits the new phase and sample clock.

use super::Inputs;
use crate::session::{
    media::{Device, DeviceTask, Tensor},
    schema::synthesis::HarmonicConfig,
};
use minifield_engine_api::{
    AllocationClass, CompletionPoll, EncoderOps, ExecutorError, HarmonicSource, HarmonicSpec,
    InferenceCompletion, PreciseMode, PreciseTemporal, Result, Shape, SignalActivation,
    TemporalWindowSpec,
};
use std::rc::Rc;

enum Stage<B: EncoderOps> {
    Hidden {
        value: Tensor<B>,
        rows: u64,
        layer: usize,
        padding: u64,
    },
    Pitch(Tensor<B>),
    Mixed(Tensor<B>, Tensor<B>),
    Complete(Tensor<B>, Tensor<B>),
}

pub(crate) struct SourceTask<B: EncoderOps> {
    input: Rc<Inputs<B>>,
    prior: Option<Tensor<B>>,
    frame_offset: u64,
    samples: u64,
    pending: Option<DeviceTask<B, Stage<B>>>,
}

impl<B: EncoderOps> SourceTask<B> {
    pub(crate) fn begin(
        input: Rc<Inputs<B>>,
        mel: Tensor<B>,
        rows: u64,
        skip: u64,
        offset: u64,
        phase: Option<Tensor<B>>,
        finish: bool,
    ) -> Result<Self> {
        let cfg = &input.plan.harmonic;
        let hop = u64::from(cfg.frame_hop);
        let right = u64::from(cfg.pitch_right);
        let window = TemporalWindowSpec {
            kernel: cfg.pitch.right_kernel.into(),
            stride: 1,
            dilation: 1,
            repeat: 1,
            pad_left: 0,
            pad_right: if finish { right } else { 0 },
        };
        let available = window.output_rows(rows)?;
        let padding = u64::from(cfg.pitch_left)
            .checked_sub(skip)
            .ok_or(ExecutorError::InvalidShape("excess pitch history"))?;
        let limit = right.max(cfg.block_frames.into());
        if !offset.is_multiple_of(hop) || available <= skip || available - skip > limit {
            return Err(ExecutorError::InvalidShape("invalid source advance"));
        }
        let samples = (available - skip)
            .checked_mul(hop)
            .ok_or(ExecutorError::Overflow("source samples"))?;
        let pending = input
            .weights
            .submit(move |d| hidden(d, cfg, &mel, 0, window, available, padding))?;
        Ok(Self {
            input,
            prior: phase,
            frame_offset: offset / hop,
            samples,
            pending: Some(pending),
        })
    }

    fn advance(&self, d: &mut Device<'_, B>, stage: Stage<B>) -> Result<Stage<B>> {
        let cfg = &self.input.plan.harmonic;
        match stage {
            Stage::Hidden {
                value,
                rows,
                layer,
                padding,
            } => {
                let Some(&kernel) = cfg.pitch.left_kernels.get(layer) else {
                    let weights = d.weights;
                    let step = PreciseTemporal {
                        input: value.as_ref(),
                        weight: weights.dense("harmonic.pitch.output.weight")?,
                        bias: weights.dense("harmonic.pitch.output.bias")?,
                        mode: PreciseMode::Absolute,
                    };
                    let pitch = d.make(&[rows, 1], AllocationClass::Scratch, |backend, out| {
                        backend.precise_temporal(out, step)
                    })?;
                    return Ok(Stage::Pitch(pitch));
                };
                // Spend missing left context at the earliest layers first.
                // Every omitted pad drops one old output, so the last layer
                // produces just the fresh suffix without slicing opaque lanes.
                let pad_left = padding.min(u64::from(kernel - 1));
                let window = TemporalWindowSpec {
                    kernel: kernel.into(),
                    stride: 1,
                    dilation: 1,
                    repeat: 1,
                    pad_left,
                    pad_right: 0,
                };
                hidden(
                    d,
                    cfg,
                    &value,
                    layer + 1,
                    window,
                    window.output_rows(rows)?,
                    padding - pad_left,
                )
            }
            Stage::Pitch(pitch) => self.mix(d, &pitch),
            Stage::Mixed(value, phase) => {
                // Retire the partials and both affine destinations before tanh.
                let source = d.signal(&value, self.samples, 1, SignalActivation::Tanh)?;
                Ok(Stage::Complete(source, phase))
            }
            Stage::Complete(..) => Err(ExecutorError::CompletionConsumed),
        }
    }

    fn mix(&self, d: &mut Device<'_, B>, pitch: &B::Buffer) -> Result<Stage<B>> {
        let cfg = &self.input.plan.harmonic;
        let oscillator = &cfg.oscillator;
        let partials = u64::from(oscillator.partials);
        let spec = HarmonicSpec {
            sample_rate: cfg.sample_rate,
            hop: cfg.frame_hop,
            voiced_threshold: oscillator.voiced_threshold,
            amplitude: oscillator.amplitude,
            voiced_noise: oscillator.voiced_noise,
            unvoiced_divisor: oscillator.unvoiced_divisor,
        };
        let weights = d.weights;
        let noise = weights.dense("condition.source_noise")?;
        let mut phase = d
            .backend
            .allocate_u8_classified(Shape::new(&[1, 8 * partials])?, AllocationClass::Cache)?;
        let source = HarmonicSource {
            pitch,
            noise,
            prior: self.prior.as_deref(),
            next: &mut phase,
            frame_offset: self.frame_offset,
        };
        let mixed = d
            .make(
                &[self.samples, partials],
                AllocationClass::Scratch,
                |backend, out| backend.harmonic_source(out, source, spec),
            )
            .and_then(|value| d.linear("harmonic.mix.weight", &value, self.samples));
        // Both destinations must retire if the recording fails partway.
        let phase = weights.written(phase, mixed.as_ref().map(|_| ()).map_err(Clone::clone))?;
        Ok(Stage::Mixed(mixed?, Rc::new(phase)))
    }
}

fn hidden<B: EncoderOps>(
    d: &mut Device<'_, B>,
    cfg: &HarmonicConfig,
    input: &B::Buffer,
    layer: usize,
    window: TemporalWindowSpec,
    rows: u64,
    padding: u64,
) -> Result<Stage<B>> {
    let stem = format!("harmonic.pitch.layers.{layer}");
    let projection = PreciseTemporal {
        input,
        weight: d.weights.dense(&format!("{stem}.direction"))?,
        bias: d.weights.dense(&format!("{stem}.bias"))?,
        mode: PreciseMode::NormalizedElu {
            gain: d.weights.dense(&format!("{stem}.gain"))?,
            window,
        },
    };
    let shape = Shape::new(&[rows, 8 * u64::from(cfg.pitch.width)])?;
    let mut output = d
        .backend
        .allocate_u8_classified(shape, AllocationClass::Scratch)?;
    let result = d.backend.precise_temporal(&mut output, projection);
    Ok(Stage::Hidden {
        value: Rc::new(d.weights.written(output, result)?),
        rows,
        layer,
        padding,
    })
}

impl<B: EncoderOps> InferenceCompletion for SourceTask<B> {
    type Output = (Tensor<B>, Tensor<B>);

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        let Some(task) = self.pending.as_mut() else {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        };
        let CompletionPoll::Ready(result) = task.poll_step() else {
            return CompletionPoll::Pending;
        };
        self.pending = None;
        let stage = match result {
            Ok(Stage::Complete(value, phase)) => return CompletionPoll::Ready(Ok((value, phase))),
            Ok(stage) => stage,
            Err(error) => return CompletionPoll::Ready(Err(error)),
        };
        match self.input.weights.submit(|d| self.advance(d, stage)) {
            Ok(next) => {
                self.pending = Some(next);
                CompletionPoll::Pending
            }
            Err(error) => CompletionPoll::Ready(Err(error)),
        }
    }

    fn cancel(&mut self) -> Result<()> {
        self.pending.take().map_or(Ok(()), |mut task| task.cancel())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::synthesis_fixture;

    fn complete<T: InferenceCompletion>(mut task: T) -> Result<T::Output> {
        for _ in 0..64 {
            if let CompletionPoll::Ready(result) = task.poll_step() {
                return result;
            }
        }
        panic!("source did not complete")
    }

    #[test]
    fn harmonic_stream_withholds_then_replays_the_terminal_phase() -> Result<()> {
        let input = Rc::clone(&synthesis_fixture().input);
        let weights = &input.weights;
        let mel = complete(weights.submit(|d| {
            d.upload(
                &[3, 3],
                &[1.0, -2.0, 0.5, 0.0, 3.0, 0.75, -1.0, 4.0, 2.0],
                AllocationClass::Scratch,
            )
        })?)?;
        let run = |skip, offset, phase, finish| {
            SourceTask::begin(
                Rc::clone(&input),
                Rc::clone(&mel),
                3,
                skip,
                offset,
                phase,
                finish,
            )
        };
        let (whole, _) = complete(run(0, 0, None, true)?)?;
        let expected = complete(weights.read(whole, 36)?)?;
        let (head, prior) = complete(run(0, 0, None, false)?)?;
        assert_eq!(complete(weights.read(head, 24)?)?, expected[..24]);

        // The first two rows are retained pitch context, not a second
        // oscillator advance. A fork must still see the original phase.
        for _ in 0..2 {
            let (tail, _) = complete(run(2, 24, Some(Rc::clone(&prior)), true)?)?;
            assert_eq!(complete(weights.read(tail, 12)?)?, expected[24..]);
        }
        Ok(())
    }
}
