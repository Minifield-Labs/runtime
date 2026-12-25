//! LFM3 voice backbone, audio encoder, projector, and Detector E turn-detection executor.
//!
//! Generic over [`minifield_engine_api::InferenceOps`] so the exact same execution path
//! runs on CPU, CUDA, Metal, and WebGPU without external tensor engines or filesystem I/O.

mod config;
mod detector_loader;
mod executor;
mod weights;

pub use config::{AudioEncoderConfig, AudioProjectorConfig, Lfm3BackboneConfig, Lfm3LayerKind};
pub use detector_loader::{RawSafetensor, load_turn_detector_weights, parse_safetensors_shard};
pub use executor::{
    AudioEncoderExecutor, Lfm3BackboneExecutor, TurnDetectorExecutor, TurnStepOutput,
    TurnStepTimings,
};
pub use weights::{
    AudioDownsamplerWeights, AudioEncoderWeights, AudioProjectorWeights, Lfm3AttnWeights,
    Lfm3BackboneWeights, Lfm3ConvWeights, Lfm3FfnWeights, Lfm3LayerOpWeights, Lfm3LayerWeights,
    LinearWeight, TurnDetectorWeights, bf16_bytes_to_f32,
};
