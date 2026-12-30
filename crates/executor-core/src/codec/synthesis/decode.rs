//! Centered source analysis and multirate, left-context waveform synthesis.

use std::rc::Rc;

use minifield_engine_api::{
    AllocationClass::Scratch, CenteredSpectrumSpec, CompletionPoll, EncoderOps, ExecutorError,
    InferenceCompletion, Result, SignalActivation, TemporalWindowSpec,
};

use super::{Inputs, history};
use crate::session::media::{DeviceTask, MediaTask, TemporalTask, Tensor};

mod bank;
use bank::{Bank, Side};

struct Window {
    frames: u64,
    offset: u64,
    samples: u64,
}

impl Window {
    // Right-looking input taps consume frames before upsampling. The drain
    // instead participates in overlap-add and is removed only afterwards.
    fn new(rows: u64, skip: u64, right: u32, drain: u32, hop: u32, finish: bool) -> Result<Self> {
        let withheld = if finish { 0 } else { u64::from(right) };
        let available = rows
            .checked_sub(withheld)
            .filter(|&end| end > skip)
            .ok_or(ExecutorError::InvalidShape("empty waveform suffix"))?;
        Ok(Self {
            frames: available + if finish { 0 } else { u64::from(drain) },
            offset: skip * u64::from(hop),
            samples: (available - skip) * u64::from(hop),
        })
    }
}

fn left(kernel: u32, dilation: u32) -> TemporalWindowSpec {
    TemporalWindowSpec {
        kernel: kernel.into(),
        dilation: dilation.into(),
        stride: 1,
        repeat: 1,
        pad_left: u64::from(kernel - 1) * u64::from(dilation),
        pad_right: 0,
    }
}

enum Next<B: EncoderOps> {
    Input { mel: Tensor<B>, rows: u64 },
    Activate,
    Project,
    Align,
    Down,
    Snake(Bank<B>),
    Filter(Bank<B>, Side<B>, String),
    Second(Bank<B>, Tensor<B>),
    Residual(Bank<B>, Tensor<B>),
    Advance(Bank<B>),
    Branch,
    Accumulate(Tensor<B>, usize),
    Invert,
    Read,
}

enum Work<B: EncoderOps> {
    Device(DeviceTask<B, Tensor<B>>, Next<B>),
    Layer(TemporalTask<B>, Next<B>),
    Read(MediaTask<B>),
    Done,
}

pub(crate) struct DecodeTask<B: EncoderOps> {
    input: Rc<Inputs<B>>,
    plan: Tensor<B>,
    spec: CenteredSpectrumSpec,
    window: Window,
    spectrum: Option<Tensor<B>>,
    stage: usize,
    rows: u64,
    width: u64,
    work: Work<B>,
}

impl<B: EncoderOps> DecodeTask<B> {
    pub(crate) fn begin(
        input: Rc<Inputs<B>>,
        mel: Tensor<B>,
        source: Tensor<B>,
        plan: Tensor<B>,
        rows: u64,
        skip: u64,
        finish: bool,
    ) -> Result<Self> {
        let cfg = &input.plan.harmonic;
        let window = Window::new(
            rows,
            skip,
            cfg.decoder_right,
            cfg.drain_frames,
            cfg.frame_hop,
            finish,
        )?;
        let spec = CenteredSpectrumSpec {
            fft_size: cfg.spectral.fft_size,
            hop: cfg.spectral.hop,
        };
        let shape = spec.spectrum_shape(rows * u64::from(cfg.frame_hop))?;
        let columns = window.frames * u64::from(cfg.spectral_rate) + 1;
        let coefficients = &plan;
        let analysis = input.weights.submit(move |d| {
            // Reflect the entire suffix, including right context, before trimming.
            let spectrum = d.make(&shape, Scratch, |b, out| {
                b.centered_spectrum(out, &source, coefficients, spec)
            })?;
            if columns == shape[0] {
                Ok(spectrum)
            } else {
                d.span(&spectrum, 0, &[columns, shape[1]], Scratch)
            }
        })?;
        Ok(Self {
            rows: window.frames,
            width: cfg.width.into(),
            input,
            plan,
            spec,
            window,
            spectrum: None,
            stage: 0,
            work: Work::Device(analysis, Next::Input { mel, rows }),
        })
    }

    fn advance(&mut self, next: Next<B>, value: Tensor<B>) -> Result<Work<B>> {
        let weights = &self.input.weights;
        let cfg = &self.input.plan.harmonic;
        match next {
            Next::Input { mel, rows } => {
                self.spectrum = Some(value);
                let spec = TemporalWindowSpec {
                    pad_left: 0,
                    pad_right: self.rows + u64::from(cfg.input_right_kernel - 1) - rows,
                    ..left(cfg.input_right_kernel, 1)
                };
                Ok(Work::Layer(
                    weights.temporal("harmonic.input", mel, rows, cfg.input_size.into(), spec)?,
                    Next::Activate,
                ))
            }
            Next::Activate => self.activate(&value),
            Next::Project => self.project(value),
            Next::Align => {
                let width = self.width;
                let rows = self.rows;
                // Restore the extra centered column after the last up projection.
                self.rows += 1;
                Ok(Work::Device(
                    weights.submit(|d| {
                        history::join(d, width, &[(&value, 1, 1), (&value, 0, rows)], Scratch)
                    })?,
                    Next::Down,
                ))
            }
            Next::Down => self.down(value),
            Next::Invert => self.invert(&value),
            Next::Read => {
                let count = usize::try_from(self.window.samples)
                    .map_err(|_| ExecutorError::Overflow("waveform readback length"))?;
                Ok(Work::Read(weights.read(value, count)?))
            }
            Next::Snake(bank) => self.snake(bank, Side::First(Rc::clone(&value)), &value),
            Next::Filter(bank, side, stem) => self.filter(bank, side, &stem, value),
            Next::Second(bank, skip) => self.snake(bank, Side::Second(skip), &value),
            Next::Residual(bank, skip) => self.add(&skip, &value, Next::Advance(bank)),
            Next::Advance(bank) => self.advance_pair(bank, value),
            Next::Branch => self.branch(value, 0, None),
            Next::Accumulate(base, next) => self.accumulate(base, next, value),
        }
    }

    fn activate(&self, value: &B::Buffer) -> Result<Work<B>> {
        let cfg = &self.input.plan.harmonic;
        let negative_slope = if self.stage == cfg.stages.len() {
            cfg.output_slope
        } else {
            cfg.stage_slope
        };
        let mode = SignalActivation::LeakyRelu { negative_slope };
        Ok(Work::Device(
            self.input
                .weights
                .submit(|d| d.signal(value, self.rows, self.width, mode))?,
            Next::Project,
        ))
    }

    fn project(&mut self, value: Tensor<B>) -> Result<Work<B>> {
        let cfg = &self.input.plan.harmonic;
        let weights = &self.input.weights;
        let Some(stage) = cfg.stages.get(self.stage) else {
            let spec = left(cfg.output_left_kernel, 1);
            return Ok(Work::Layer(
                weights.temporal("harmonic.output", value, self.rows, self.width, spec)?,
                Next::Invert,
            ));
        };
        let spec = TemporalWindowSpec {
            repeat: stage.repeat.into(),
            ..left(stage.up_kernel, 1)
        };
        let stem = format!("harmonic.stages.{}.up", self.stage);
        let layer = weights.temporal(&stem, value, self.rows, self.width, spec)?;
        self.rows = spec.output_rows(self.rows)?;
        self.width = stage.width.into();
        let next = if stage.reflect_left == 0 {
            Next::Down
        } else {
            Next::Align
        };
        Ok(Work::Layer(layer, next))
    }

    fn down(&mut self, up: Tensor<B>) -> Result<Work<B>> {
        let cfg = &self.input.plan.harmonic;
        let stage = &cfg.stages[self.stage];
        let spec = TemporalWindowSpec {
            stride: stage.source_stride.into(),
            pad_left: stage.source_left.into(),
            ..left(stage.source_kernel, 1)
        };
        let rows = self.window.frames * u64::from(cfg.spectral_rate) + 1;
        let width = u64::from(self.spec.fft_size) + 2;
        let stem = format!("harmonic.stages.{}.down", self.stage);
        let spectrum = self
            .spectrum
            .as_ref()
            .ok_or(ExecutorError::CompletionConsumed)?;
        let layer = self
            .input
            .weights
            .temporal(&stem, Rc::clone(spectrum), rows, width, spec)?;
        if self.stage + 1 == cfg.stages.len() {
            self.spectrum = None;
        }
        Ok(Work::Layer(layer, Next::Snake(Bank::source(up))))
    }

    fn invert(&self, value: &B::Buffer) -> Result<Work<B>> {
        let limit = self.input.plan.harmonic.spectral.magnitude_limit;
        let shape = self.spec.waveform_shape(self.rows, limit)?;
        let task = self.input.weights.submit(|d| {
            let audio = d.make(&shape, Scratch, |b, out| {
                b.centered_waveform(out, value, &self.plan, self.spec, limit)
            })?;
            if shape[0] == self.window.samples {
                Ok(audio)
            } else {
                d.span(
                    &audio,
                    self.window.offset,
                    &[self.window.samples, 1],
                    Scratch,
                )
            }
        })?;
        Ok(Work::Device(task, Next::Read))
    }
}

impl<B: EncoderOps> InferenceCompletion for DecodeTask<B> {
    type Output = Vec<f32>;

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        let result = match &mut self.work {
            Work::Device(task, _) => task.poll_step(),
            Work::Layer(task, _) => task.poll_step(),
            Work::Read(task) => {
                let CompletionPoll::Ready(result) = task.poll_step() else {
                    return CompletionPoll::Pending;
                };
                self.work = Work::Done;
                let limit = self.input.plan.harmonic.output_limit;
                return CompletionPoll::Ready(result.map(|mut samples| {
                    for x in &mut samples {
                        *x = x.clamp(-limit, limit);
                    }
                    samples
                }));
            }
            Work::Done => return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed)),
        };
        let CompletionPoll::Ready(result) = result else {
            return CompletionPoll::Pending;
        };
        let (Work::Device(_, next) | Work::Layer(_, next)) =
            std::mem::replace(&mut self.work, Work::Done)
        else {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        };
        match result.and_then(|value| self.advance(next, value)) {
            Ok(work) => {
                self.work = work;
                CompletionPoll::Pending
            }
            Err(error) => {
                self.spectrum = None;
                CompletionPoll::Ready(Err(error))
            }
        }
    }

    fn cancel(&mut self) -> Result<()> {
        self.spectrum = None;
        match std::mem::replace(&mut self.work, Work::Done) {
            Work::Device(mut task, _) => task.cancel(),
            Work::Layer(mut task, _) => task.cancel(),
            Work::Read(mut task) => task.cancel(),
            Work::Done => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Window;
    use minifield_engine_api::Result;

    #[test]
    fn harmonic_stream_keeps_drain_through_inverse_only() -> Result<()> {
        let live = Window::new(9, 4, 3, 1, 12, false)?;
        assert_eq!((live.frames, live.offset, live.samples), (7, 48, 24));
        let tail = Window::new(9, 6, 3, 1, 12, true)?;
        assert_eq!((tail.frames, tail.offset, tail.samples), (9, 72, 36));
        assert!(Window::new(9, 6, 3, 1, 12, false).is_err());
        Ok(())
    }
}
