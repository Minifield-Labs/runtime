//! Three centered stride-two convolutions, with host layout changes only at readback boundaries.

use super::{elements, host_buffer};
use crate::session::{
    media::{MediaTask, MediaWeights},
    schema::DownsamplerConfig,
};
use minifield_engine_api::{
    AllocationClass, CompletionPoll, Conv2dStride2Spec, EncoderOps, ExecutorError,
    InferenceCompletion, Result, Shape,
};
use std::rc::Rc;

enum Next {
    MixMid,
    ConvEnd,
    MixEnd,
    Flatten,
    Finish,
}

enum State<B: EncoderOps> {
    Mel(Vec<f32>),
    Reading(Next, MediaTask<B>),
    Terminal,
}

pub(super) struct Conv2dDownsampler<B: EncoderOps> {
    weights: Rc<MediaWeights<B>>,
    first: Conv2dStride2Spec,
    mid: Conv2dStride2Spec,
    end: Conv2dStride2Spec,
    output_size: u32,
    skip: usize,
    state: State<B>,
}

impl<B: EncoderOps> Conv2dDownsampler<B> {
    pub(super) fn new(
        weights: Rc<MediaWeights<B>>,
        config: DownsamplerConfig,
        bins: u32,
        frames: &[Vec<f32>],
        skip: usize,
    ) -> Result<Self> {
        let time = u32::try_from(frames.len())
            .map_err(|_| ExecutorError::Overflow("audio frame count"))?;
        let channels = config.stem_channels;
        let first = Conv2dStride2Spec::new(1, channels, bins, time, false, true)?;
        let depthwise = |input: Conv2dStride2Spec| {
            Conv2dStride2Spec::new(
                channels,
                channels,
                input.out_height(),
                input.out_width(),
                true,
                false,
            )
        };
        let mid = depthwise(first)?;
        let end = depthwise(mid)?;
        let mut mel = host_buffer(elements(first.input_shape()?)?)?;
        for bin in 0..bins as usize {
            mel.extend(frames.iter().map(|frame| frame[bin]));
        }
        Ok(Self {
            weights,
            first,
            mid,
            end,
            output_size: config.output_size,
            skip,
            state: State::Mel(mel),
        })
    }

    // The first two convolutions share one submission; no transpose is needed between them.
    fn start(&self, mel: &[f32]) -> Result<MediaTask<B>> {
        let expected = elements(self.mid.output_shape()?)?;
        self.weights.record(expected, |backend, scratch| {
            scratch.push(backend.upload_f32(self.first.input_shape()?, mel)?);
            let first = self.convolve(
                backend,
                &scratch[0],
                self.first,
                "audio.downsampler.conv_in.weight",
                "audio.downsampler.conv_in.bias",
            )?;
            scratch.push(first);
            self.convolve(
                backend,
                &scratch[1],
                self.mid,
                "audio.downsampler.conv_mid.weight",
                "audio.downsampler.conv_mid.bias",
            )
        })
    }

    fn convolve(
        &self,
        backend: &mut B,
        input: &B::Buffer,
        spec: Conv2dStride2Spec,
        weight: &str,
        bias: &str,
    ) -> Result<B::Buffer> {
        let mut output =
            backend.allocate_f32_uninit(spec.output_shape()?, AllocationClass::Scratch)?;
        backend.conv2d_3x3_stride2(
            &mut output,
            input,
            self.weights.dense(weight)?,
            self.weights.dense(bias)?,
            spec,
        )?;
        Ok(output)
    }

    fn pointwise(&self, nchw: &[f32], spec: Conv2dStride2Spec, name: &str) -> Result<MediaTask<B>> {
        let channels = u64::from(spec.out_channels());
        let positions = u64::from(spec.out_height()) * u64::from(spec.out_width());
        let shape = Shape::new(&[positions, channels])?;
        let input = transpose(nchw, nchw.len() / spec.out_channels() as usize)?;
        self.weights.record(nchw.len(), |backend, scratch| {
            scratch.push(backend.upload_f32(shape, &input)?);
            scratch.push(self.weights.linear(backend, name, &scratch[0], positions)?);
            let mut activated = backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
            backend.silu(&mut activated, &scratch[1])?;
            Ok(activated)
        })
    }

    fn last_conv(&self, positions: &[f32]) -> Result<MediaTask<B>> {
        let nchw = transpose(positions, self.end.in_channels() as usize)?;
        self.weights
            .record(elements(self.end.output_shape()?)?, |backend, scratch| {
                scratch.push(backend.upload_f32(self.end.input_shape()?, &nchw)?);
                self.convolve(
                    backend,
                    &scratch[0],
                    self.end,
                    "audio.downsampler.conv_end.weight",
                    "audio.downsampler.conv_end.bias",
                )
            })
    }

    fn flatten(&self, positions: &[f32]) -> Result<MediaTask<B>> {
        let time = self.end.out_width() as usize;
        let bins = self.end.out_height() as usize;
        let channels = self.end.out_channels() as usize;
        let rows = u64::try_from(time - self.skip)
            .map_err(|_| ExecutorError::Overflow("audio output rows"))?;
        let width = u64::from(self.end.out_channels()) * u64::from(self.end.out_height());
        let shape = Shape::new(&[rows, width])?;
        let mut flat = host_buffer(elements(shape)?)?;
        // Each column reads channels first, then frequency within each channel. The aligned
        // halo was needed for the last convolution, but must never enter the sequence cache.
        for t in self.skip..time {
            for c in 0..channels {
                for f in 0..bins {
                    flat.push(positions[(f * time + t) * channels + c]);
                }
            }
        }
        let expected = elements(Shape::new(&[rows, u64::from(self.output_size)])?)?;
        self.weights.record(expected, |backend, scratch| {
            scratch.push(backend.upload_f32(shape, &flat)?);
            self.weights.linear(
                backend,
                "audio.downsampler.lin_out.weight",
                &scratch[0],
                rows,
            )
        })
    }

    fn advance(&mut self) -> Result<Option<Vec<f32>>> {
        self.state = match std::mem::replace(&mut self.state, State::Terminal) {
            State::Mel(mel) => State::Reading(Next::MixMid, self.start(&mel)?),
            State::Reading(next, mut task) => match task.poll_step() {
                CompletionPoll::Pending => State::Reading(next, task),
                CompletionPoll::Ready(result) => {
                    let rows = result?;
                    match next {
                        Next::MixMid => State::Reading(
                            Next::ConvEnd,
                            self.pointwise(&rows, self.mid, "audio.downsampler.lin_mid.weight")?,
                        ),
                        Next::ConvEnd => State::Reading(Next::MixEnd, self.last_conv(&rows)?),
                        Next::MixEnd => State::Reading(
                            Next::Flatten,
                            self.pointwise(&rows, self.end, "audio.downsampler.lin_end.weight")?,
                        ),
                        Next::Flatten => State::Reading(Next::Finish, self.flatten(&rows)?),
                        Next::Finish => return Ok(Some(rows)),
                    }
                }
            },
            State::Terminal => return Err(ExecutorError::CompletionConsumed),
        };
        Ok(None)
    }
}

impl<B: EncoderOps> InferenceCompletion for Conv2dDownsampler<B> {
    type Output = Vec<f32>;

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        match self.advance() {
            Ok(None) => CompletionPoll::Pending,
            Ok(Some(rows)) => CompletionPoll::Ready(Ok(rows)),
            Err(error) => CompletionPoll::Ready(Err(error)),
        }
    }

    fn cancel(&mut self) -> Result<()> {
        match std::mem::replace(&mut self.state, State::Terminal) {
            State::Mel(_) => Ok(()),
            State::Reading(_, mut task) => task.cancel(),
            State::Terminal => Err(ExecutorError::CompletionConsumed),
        }
    }
}

fn transpose(input: &[f32], columns: usize) -> Result<Vec<f32>> {
    let mut output = host_buffer(input.len())?;
    for col in 0..columns {
        output.extend(input[col..].iter().step_by(columns).copied());
    }
    Ok(output)
}
