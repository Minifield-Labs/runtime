//! Checked configuration, cooperative weight loading and portable sequence inference.
//!
//! Hosts supply bounded model assets and a backend. Sequence and media components share
//! that backend and expose their state through pollable sessions.

#![forbid(unsafe_code)]
#![allow(clippy::missing_errors_doc)]

pub mod audio;
mod bitplane;
pub mod codec;
pub mod loaders;
pub mod sequence;
pub mod session;

pub use minifield_engine_api::{KvOptions, KvPrecision};

pub use bitplane::{BitplaneHeadPolicy, PreparedInt8Head};
pub use loaders::{
    LoadRequest, LoaderError, LoaderLimits, LoaderPoll, LoaderResourceReport, LoaderStage,
    ParsedAsset, ParsedTensor, StorageDType, TypedWeights, WeightLayout, WeightLoadTask,
    WeightPlan, WeightRequirement, parse_safetensors_header,
};
pub use sequence::{
    AppendChoiceTask, BlockSpec, CachedClassifyTask, ChoiceLogitsTask, ClassifierCacheStats,
    EncoderConfig, EncoderInput, EncoderLimits, EncoderLoadRequest, EncoderTypedWeights,
    EncoderWeightLoadTask, EncoderWeightPlan, FLOPS_ESTIMATOR_VERSION, FeedForward, ForwardOutput,
    ForwardTask, Gate, InferenceWork, LayerKind, LayerWeightRole, LogitsTask, Mixer,
    ModelLoadRequest, ModelTypedWeights, ModelWeightLoadTask, ModelWeightPlan, ModelWeightRole,
    NormStyle, NumericalMode, PointerAnswer, PointerOutput, PointerQuestion, PointerQuestionKind,
    PointerTask, PointerWeightRole, PrefillChoiceTask, PrefixTask, ResolvedWeight, RotaryBasis,
    ScoreTask, SequenceClassifier, SequenceExecutionLimits, SequenceExecutionOptions,
    SequenceExecutor, SequenceLut2Mode, SequenceModelConfig, SequenceOutput,
    SequencePointerEncoder, SequencePrefix, SequenceStorageDType, VerifiedBatch, VerifyCommit,
    VerifyReadout, VerifyTask, WeightFormat, decode_pointer, detect_weight_format,
    parse_encoder_config, parse_sequence_config, parse_tensor_quantization,
};
