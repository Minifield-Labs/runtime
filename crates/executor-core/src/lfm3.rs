//! LFM3 voice backbone, audio encoder, projector, and Detector E turn-detection executor.
//!
//! Generic over [`minifield_engine_api::InferenceOps`] so the exact same execution path
//! runs on CPU, CUDA, Metal, and WebGPU without external tensor engines or filesystem I/O.

mod audio_gen;
mod config;
mod detector_loader;
mod executor;
mod gguf_loader;
mod weights;

pub use audio_gen::{
    AUDIO_VOCAB, CODEC_FRAME_STACK, CODEC_HOP_LENGTH, CODEC_N_BINS, CODEC_N_FFT, CODEC_SAMPLE_RATE,
    DepthformerExecutor, DepthformerFrameOutput, DepthformerWeights, EOS_CODE,
    Lfm3AudioTtsExecutor, Lfm3AudioTtsSnapshot, LiquidCodecExecutor, LiquidCodecSnapshot,
    LiquidCodecWeights, MASKGIT_SCHEDULE, MaskGitConfig, N_CODEBOOKS, SpeechFrameRecord,
    SpeechFrameTimings, StreamingIstft, TtsGenerationOutput, write_wav_i16,
};
pub use config::{AudioEncoderConfig, AudioProjectorConfig, Lfm3BackboneConfig, Lfm3LayerKind};
pub use detector_loader::{RawSafetensor, load_turn_detector_weights, parse_safetensors_shard};
pub use executor::{
    AudioEncoderExecutor, Lfm3BackboneExecutor, Lfm3BackboneSnapshot, TurnDetectorExecutor,
    TurnStepOutput, TurnStepTimings,
};
pub use gguf_loader::{
    GgufFile, GgufQuantMode, GgufTensorMeta, f16_to_f32, load_depthformer_gguf,
    load_lfm3_backbone_gguf, load_liquid_codec_gguf, parse_gguf,
};
pub use weights::{
    AudioDownsamplerWeights, AudioEncoderWeights, AudioProjectorWeights, Lfm3AttnWeights,
    Lfm3BackboneWeights, Lfm3ConvWeights, Lfm3FfnWeights, Lfm3LayerOpWeights, Lfm3LayerWeights,
    LinearWeight, TurnDetectorWeights, bf16_bytes_to_f32,
};
