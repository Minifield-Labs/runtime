//! One unpublished prediction and optional waveform frame. The session owns
//! the causal feedback append and publishes the frame only after it succeeds.

use super::{DecodeTask, DecoderState, FsqWaveformDecoder, PredictTask, PredictedFrame};
use minifield_engine_api::{
    CompletionPoll, EncoderOps, ExecutorError, InferenceCompletion, Result,
};

pub(crate) struct Frame<B: EncoderOps> {
    pub prediction: PredictedFrame,
    pub decoded: Option<(DecoderState<B>, Vec<i16>)>,
}

enum Phase<B: EncoderOps> {
    Predict(PredictTask<B>),
    Predicted,
    Decode(DecodeTask<B>),
}

pub(crate) struct AudioGenerationPipeline<B: EncoderOps> {
    phase: Phase<B>,
    prediction: Option<PredictedFrame>,
}

impl<B: EncoderOps> AudioGenerationPipeline<B> {
    pub fn new(task: PredictTask<B>) -> Self {
        Self {
            phase: Phase::Predict(task),
            prediction: None,
        }
    }

    pub fn cancel(&mut self) -> Result<()> {
        match &mut self.phase {
            Phase::Predict(task) => task.cancel(),
            Phase::Predicted => Ok(()),
            Phase::Decode(task) => task.cancel(),
        }
    }

    /// Poll exactly one child. EOS never enters the waveform decoder.
    pub fn step(
        &mut self,
        decoder: Option<&FsqWaveformDecoder<B>>,
        state: Option<&DecoderState<B>>,
    ) -> Result<Option<Frame<B>>> {
        const MISSING: ExecutorError = ExecutorError::BackendFailure("incomplete prediction frame");
        match &mut self.phase {
            Phase::Predict(task) => {
                let CompletionPoll::Ready(result) = task.poll_step() else {
                    return Ok(None);
                };
                let prediction = result?;
                if prediction.eos || decoder.is_none() {
                    return Ok(Some(Frame {
                        prediction,
                        decoded: None,
                    }));
                }
                self.prediction = Some(prediction);
                self.phase = Phase::Predicted;
                Ok(None)
            }
            Phase::Predicted => {
                let decoder = decoder.ok_or(MISSING)?;
                let codes = &self.prediction.as_ref().ok_or(MISSING)?.codes;
                let task = match state {
                    Some(source) => decoder.begin(source, codes),
                    None => decoder.begin(&decoder.initial_state(), codes),
                }?;
                self.phase = Phase::Decode(task);
                Ok(None)
            }
            Phase::Decode(task) => {
                let CompletionPoll::Ready(result) = task.poll_step() else {
                    return Ok(None);
                };
                Ok(Some(Frame {
                    prediction: self.prediction.take().ok_or(MISSING)?,
                    decoded: Some(result?),
                }))
            }
        }
    }
}
