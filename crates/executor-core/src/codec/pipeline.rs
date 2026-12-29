//! One unpublished prediction, optional waveform frame and causal feedback append.

use super::{DecodeTask, DecoderState, FsqWaveformDecoder, PredictTask, PredictedFrame};
use crate::{ForwardOutput, ForwardTask, SequenceExecutor, SequenceOutput, SequencePrefix};
use minifield_engine_api::{
    CompletionPoll, EncoderOps, ExecutorError, InferenceCompletion, Result,
};

const MISSING: ExecutorError = ExecutorError::BackendFailure("incomplete prediction frame");

pub(crate) struct Frame<B: EncoderOps> {
    pub prediction: PredictedFrame,
    pub decoded: Option<(DecoderState<B>, Vec<i16>)>,
    pub root: Option<ForwardOutput<B>>,
}

enum Phase<B: EncoderOps> {
    Predict(PredictTask<B>),
    Predicted,
    Decode(DecodeTask<B>),
    Decoded,
}

pub(crate) struct AudioGenerationPipeline<B: EncoderOps> {
    phase: Phase<B>,
    frame: Option<Frame<B>>,
    // Reserve the root append in the request's existing allocation. It is
    // larger than either media child and is always the final task of a frame.
    feedback: Option<ForwardTask<B>>,
}

impl<B: EncoderOps> AudioGenerationPipeline<B> {
    pub fn new(task: PredictTask<B>) -> Self {
        Self {
            phase: Phase::Predict(task),
            frame: None,
            feedback: None,
        }
    }

    pub fn cancel(&mut self) -> Result<()> {
        if let Some(task) = &mut self.feedback {
            return task.cancel();
        }
        match &mut self.phase {
            Phase::Predict(task) => task.cancel(),
            Phase::Predicted | Phase::Decoded => Ok(()),
            Phase::Decode(task) => task.cancel(),
        }
    }

    pub fn feedback_ready(&self, pcm: bool) -> bool {
        matches!(
            (&self.phase, pcm),
            (Phase::Predicted, false) | (Phase::Decoded, true)
        ) && self.feedback.is_none()
            && self
                .frame
                .as_ref()
                .is_some_and(|frame| !frame.prediction.eos && frame.prediction.feedback.is_some())
    }

    pub fn take_feedback(&mut self) -> Result<Vec<f32>> {
        self.frame
            .as_mut()
            .and_then(|frame| frame.prediction.feedback.take())
            .ok_or(MISSING)
    }

    pub fn start_feedback(&mut self, task: ForwardTask<B>) {
        self.feedback = Some(task);
    }

    pub fn finish_feedback(&mut self, result: ForwardOutput<B>) -> Result<Frame<B>> {
        let mut frame = self.frame.take().ok_or(MISSING)?;
        frame.root = Some(result);
        Ok(frame)
    }

    /// Poll exactly one child. Even a last non-EOS frame must feed the root before
    /// either its codes or its decoded samples can be published.
    pub fn step(
        &mut self,
        root: &SequenceExecutor<B>,
        prefix: Option<&SequencePrefix<B>>,
        output: SequenceOutput,
        decoder: Option<&FsqWaveformDecoder<B>>,
        state: Option<&DecoderState<B>>,
    ) -> Result<Option<Frame<B>>> {
        if let Some(task) = &mut self.feedback {
            let CompletionPoll::Ready(result) = task.poll_step() else {
                return Ok(None);
            };
            return self.finish_feedback(result?).map(Some);
        }
        match &mut self.phase {
            Phase::Predict(task) => {
                let CompletionPoll::Ready(result) = task.poll_step() else {
                    return Ok(None);
                };
                let prediction = result?;
                let frame = Frame {
                    prediction,
                    decoded: None,
                    root: None,
                };
                if frame.prediction.eos {
                    return Ok(Some(frame));
                }
                self.frame = Some(frame);
                self.phase = Phase::Predicted;
                return Ok(None);
            }
            Phase::Predicted => {
                if let Some(decoder) = decoder {
                    let codes = &self.frame.as_ref().ok_or(MISSING)?.prediction.codes;
                    let task = match state {
                        Some(source) => decoder.begin(source, codes),
                        None => decoder.begin(&decoder.initial_state(), codes),
                    }?;
                    self.phase = Phase::Decode(task);
                    return Ok(None);
                }
            }
            Phase::Decode(task) => {
                let CompletionPoll::Ready(result) = task.poll_step() else {
                    return Ok(None);
                };
                self.frame.as_mut().ok_or(MISSING)?.decoded = Some(result?);
                self.phase = Phase::Decoded;
                return Ok(None);
            }
            Phase::Decoded => {}
        }
        let feedback = self.take_feedback()?;
        self.start_feedback(root.forward_embeddings(prefix, feedback, output)?);
        Ok(None)
    }
}
