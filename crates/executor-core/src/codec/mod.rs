//! Cooperative frame prediction, waveform synthesis, and mono PCM serialization.

mod decoder;
mod istft;
pub(crate) mod pipeline;
mod predictor;
mod sampling;
mod wav;

pub(crate) use decoder::{DecodeTask, DecoderState, FsqWaveformDecoder};
pub(crate) use predictor::{MaskedCodePredictor, PredictTask, PredictedFrame};
pub use sampling::Sampling;
pub use wav::write_wav_i16;
