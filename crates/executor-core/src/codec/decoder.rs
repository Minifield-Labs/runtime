//! One code frame becomes independently cached causal rows and then spectral hops.

use std::{cell::RefCell, rc::Rc};

use minifield_engine_api::{
    AllocationClass, CompletionPoll, EncoderOps, ExecutorError, InferenceCompletion, RectCopy2d,
    Result, Shape,
};

use super::istft::{IstftPlan, Samples, StreamingIstft};
use crate::sequence::{ForwardTask, SequenceExecutor, SequenceOutput, SequencePrefix};
use crate::session::{
    media::{MediaTask, MediaWeights},
    schema::CodecConfig,
};

#[allow(clippy::cast_possible_truncation)]
fn coordinates(codes: &[u32], levels: &[u32]) -> Vec<f32> {
    // Admission checks each radix >= 2, their product, and the flattened size.
    let mut row = Vec::with_capacity(codes.len() * levels.len());
    for &code in codes {
        let mut rest = code;
        for &level in levels {
            let digit = rest % level;
            rest /= level;
            let center = f64::from(level / 2);
            row.push(((f64::from(digit) - center) / center) as f32);
        }
    }
    row
}

pub(crate) struct DecoderState<B: EncoderOps> {
    pub(crate) prefix: Option<SequencePrefix<B>>,
    stream: StreamingIstft,
    #[cfg(test)]
    samples: Rc<Vec<f32>>,
}

impl<B: EncoderOps> Clone for DecoderState<B> {
    fn clone(&self) -> Self {
        Self {
            prefix: self.prefix.clone(),
            stream: self.stream.clone(),
            #[cfg(test)]
            samples: Rc::clone(&self.samples),
        }
    }
}

impl<B: EncoderOps> DecoderState<B> {
    pub(crate) fn position(&self) -> u64 {
        self.stream.rows
    }

    pub(crate) fn is_finished(&self) -> bool {
        self.stream.finished
    }

    pub(crate) fn finish(&mut self) -> Result<Vec<i16>> {
        let tail = self.stream.finish()?;
        #[cfg(test)]
        if !tail.floats.is_empty() {
            Rc::make_mut(&mut self.samples).extend(tail.floats);
        }
        Ok(tail.pcm)
    }

    #[cfg(test)]
    pub(crate) fn samples(&self) -> &[f32] {
        &self.samples
    }
}

struct Decoder<B: EncoderOps> {
    config: CodecConfig,
    weights: Rc<MediaWeights<B>>,
    // Each scheduler turn borrows this for at most one transform, never across a poll.
    transform: RefCell<IstftPlan>,
    spectral_width: usize,
}

pub(crate) struct FsqWaveformDecoder<B: EncoderOps> {
    shared: Rc<Decoder<B>>,
    sequence: SequenceExecutor<B>,
}

impl<B: EncoderOps> FsqWaveformDecoder<B> {
    pub(crate) fn new(
        config: CodecConfig,
        sequence: SequenceExecutor<B>,
        weights: Rc<MediaWeights<B>>,
    ) -> Result<Self> {
        if config.hidden_size != sequence.config().hidden_size {
            return Err(ExecutorError::InvalidShape("codec sequence width mismatch"));
        }
        if u64::from(config.frame_stack) > sequence.session_info().4 {
            return Err(ExecutorError::ResourceLimit(
                "one codec frame exceeds sequence capacity",
            ));
        }
        let transform = RefCell::new(IstftPlan::new(config.n_fft, config.hop_length)?);
        let spectral_width = 2 * (config.n_fft as usize / 2 + 1);
        Ok(Self {
            sequence,
            shared: Rc::new(Decoder {
                config,
                weights,
                transform,
                spectral_width,
            }),
        })
    }

    /// Only the causal cache domain changes; projections and the transform stay shared.
    pub(crate) fn limited_view(&self, max_rows: u64) -> Result<Self> {
        let rows = max_rows.min(self.sequence.limits().max_logical_tokens);
        Ok(Self {
            shared: Rc::clone(&self.shared),
            sequence: self.sequence.limited_view(rows)?,
        })
    }

    pub(crate) fn executor(&self) -> &SequenceExecutor<B> {
        &self.sequence
    }

    pub(crate) fn config(&self) -> &CodecConfig {
        &self.shared.config
    }

    pub(crate) fn initial_state(&self) -> DecoderState<B> {
        DecoderState {
            prefix: None,
            stream: self.shared.transform.borrow().start(),
            #[cfg(test)]
            samples: Rc::default(),
        }
    }

    pub(crate) fn begin(&self, state: &DecoderState<B>, codes: &[u32]) -> Result<DecodeTask<B>> {
        let config = self.config();
        if state.is_finished() {
            return Err(ExecutorError::InvalidArgument(
                "cannot append to a finished decoder",
            ));
        }
        if codes.len() != config.codebook_count as usize {
            return Err(ExecutorError::InvalidShape("wrong number of codec indices"));
        }
        if codes.iter().any(|&index| index >= config.codebook_size) {
            return Err(ExecutorError::OutOfBounds("codec index exceeds codebook"));
        }
        let end = state
            .position()
            .checked_add(u64::from(config.frame_stack))
            .ok_or(ExecutorError::Overflow("codec position exceeds u64"))?;
        if end > self.executor().session_info().4 {
            return Err(ExecutorError::ResourceLimit(
                "codec sequence capacity exhausted",
            ));
        }
        end.checked_mul(u64::from(config.hop_length))
            .ok_or(ExecutorError::Overflow("decoded sample count exceeds u64"))?;
        self.executor().validate_live()?;
        let input = self.shared.input(codes)?;
        Ok(DecodeTask {
            active: Some(Staged {
                decoder: Rc::clone(&self.shared),
                sequence: self.sequence.fork_view(),
                state: state.clone(),
                stage: Stage::Input(input),
            }),
        })
    }
}

impl<B: EncoderOps> Decoder<B> {
    fn code_row(
        &self,
        backend: &mut B,
        scratch: &mut Vec<B::Buffer>,
        codes: &[u32],
    ) -> Result<B::Buffer> {
        let books = u64::from(self.config.codebook_count);
        let width = u64::from(self.config.fsq_dim);
        let shape = Shape::new(&[1, books * width])?;
        if let Some(levels) = &self.config.levels {
            return backend.upload_f32(shape, &coordinates(codes, levels));
        }

        // Gather in book order, then concatenate the selected rows on-device.
        let gathered = self
            .weights
            .gather(backend, "codec.codebook.weight", codes)?;
        if books == 1 {
            return Ok(gathered);
        }
        let source = scratch.len();
        scratch.push(gathered);
        let mut flat = backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
        for book in 0..books {
            let region = RectCopy2d::new(book, 0, 0, book * width, 1, width);
            if let Err(error) = backend.copy_rect_2d(&mut flat, &scratch[source], region) {
                scratch.push(flat);
                return Err(error);
            }
        }
        Ok(flat)
    }

    fn input(&self, codes: &[u32]) -> Result<MediaTask<B>> {
        self.weights
            .record(self.config.hidden_size as usize, |backend, scratch| {
                let mut row = self.code_row(backend, scratch, codes)?;
                if self.config.projection_size.is_some() {
                    let quant = self
                        .weights
                        .linear(backend, "codec.quant_proj.weight", &row, 1);
                    scratch.push(row);
                    row = quant?;
                }
                let input = self
                    .weights
                    .linear(backend, "codec.input_proj.weight", &row, 1);
                scratch.push(row);
                input
            })
    }

    fn output(&self, hidden: &[f32]) -> Result<MediaTask<B>> {
        let rows = self.config.frame_stack as usize;
        if hidden.len() != rows * self.config.hidden_size as usize
            || !hidden.iter().all(|x| x.is_finite())
        {
            return Err(ExecutorError::BackendFailure("invalid codec sequence rows"));
        }
        self.weights
            .record(rows * self.spectral_width, |backend, scratch| {
                let rows = u64::from(self.config.frame_stack);
                let shape = Shape::new(&[rows, u64::from(self.config.hidden_size)])?;
                let input = backend.upload_f32(shape, hidden)?;
                let spectrum =
                    self.weights
                        .linear(backend, "codec.output_proj.weight", &input, rows);
                scratch.push(input);
                spectrum
            })
    }
}

enum Stage<B: EncoderOps> {
    Input(MediaTask<B>),
    Sequence(Box<ForwardTask<B>>),
    Output(MediaTask<B>),
    Synthesis {
        spectra: Vec<f32>,
        offset: usize,
        samples: Samples,
    },
}

struct Staged<B: EncoderOps> {
    decoder: Rc<Decoder<B>>,
    sequence: SequenceExecutor<B>,
    state: DecoderState<B>,
    stage: Stage<B>,
}

impl<B: EncoderOps> Staged<B> {
    fn advance(&mut self) -> Result<Option<Vec<i16>>> {
        let decoder = &self.decoder;
        let config = &decoder.config;
        self.stage = match &mut self.stage {
            Stage::Input(task) => {
                let CompletionPoll::Ready(result) = task.poll_step() else {
                    return Ok(None);
                };
                let mut rows = result?;
                let width = rows.len();
                let additional = width * (config.frame_stack as usize - 1);
                rows.try_reserve_exact(additional)
                    .map_err(|_| ExecutorError::ResourceLimit("codec frame expansion failed"))?;
                for _ in 1..config.frame_stack {
                    rows.extend_from_within(..width);
                }
                let forward = self.sequence.forward_embeddings(
                    self.state.prefix.as_ref(),
                    rows,
                    SequenceOutput::Hidden,
                )?;
                Stage::Sequence(Box::new(forward))
            }
            Stage::Sequence(task) => {
                let CompletionPoll::Ready(result) = task.poll_step() else {
                    return Ok(None);
                };
                let output = result?;
                let prefix = output.prefix.ok_or(ExecutorError::BackendFailure(
                    "codec sequence returned no prefix",
                ))?;
                if prefix.logical_length() != self.state.position() + u64::from(config.frame_stack)
                {
                    return Err(ExecutorError::BackendFailure(
                        "codec prefix advanced by the wrong extent",
                    ));
                }
                self.state.prefix = Some(prefix);
                Stage::Output(decoder.output(&output.hidden)?)
            }
            Stage::Output(task) => {
                let CompletionPoll::Ready(result) = task.poll_step() else {
                    return Ok(None);
                };
                Stage::Synthesis {
                    spectra: result?,
                    offset: 0,
                    samples: Samples::new(config.frame_stack as usize * config.hop_length as usize),
                }
            }
            Stage::Synthesis {
                spectra,
                offset,
                samples,
            } => {
                let end = *offset + decoder.spectral_width;
                decoder.transform.borrow_mut().process(
                    &mut self.state.stream,
                    config.spectrum,
                    &spectra[*offset..end],
                    samples,
                )?;
                *offset = end;
                if end != spectra.len() {
                    return Ok(None);
                }
                self.sequence.validate_live()?;
                decoder.weights.validate_live()?;
                #[cfg(test)]
                {
                    self.state.samples = Rc::new(std::mem::take(&mut samples.floats));
                }
                return Ok(Some(std::mem::take(&mut samples.pcm)));
            }
        };
        Ok(None)
    }
}

/// The source prefix and overlap remain usable until the entire frame succeeds.
pub(crate) struct DecodeTask<B: EncoderOps> {
    active: Option<Staged<B>>,
}

impl<B: EncoderOps> InferenceCompletion for DecodeTask<B> {
    type Output = (DecoderState<B>, Vec<i16>);

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        let Some(staged) = self.active.as_mut() else {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        };
        match staged.advance() {
            Ok(None) => CompletionPoll::Pending,
            Ok(Some(pcm)) => CompletionPoll::Ready(
                self.active
                    .take()
                    .map(|completed| (completed.state, pcm))
                    .ok_or(ExecutorError::CompletionConsumed),
            ),
            Err(error) => {
                self.active = None;
                CompletionPoll::Ready(Err(error))
            }
        }
    }

    fn cancel(&mut self) -> Result<()> {
        let mut staged = self
            .active
            .take()
            .ok_or(ExecutorError::CompletionConsumed)?;
        match &mut staged.stage {
            Stage::Input(task) | Stage::Output(task) => task.cancel(),
            Stage::Sequence(task) => task.cancel(),
            Stage::Synthesis { .. } => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::coordinates;

    #[test]
    fn mixed_radix_coordinates_are_book_major_with_low_digit_first() {
        let values = coordinates(&[0, 1, 7, 12, 23], &[3, 4, 2]);
        let expected: [f32; 15] = [
            -1.0, -1.0, -1.0, 0.0, -1.0, -1.0, 0.0, 0.0, -1.0, -1.0, -1.0, 0.0, 1.0, 0.5, 0.0,
        ];
        assert!(
            values
                .into_iter()
                .map(f32::to_bits)
                .eq(expected.map(f32::to_bits))
        );
    }
}
