//! Sequence geometry, weight bindings, execution and work accounting.

pub mod config;
pub mod encoder;
pub mod executor;
pub(crate) mod stage;
pub mod weights;
pub mod work;
pub use work::{FLOPS_ESTIMATOR_VERSION, InferenceWork};

pub use config::{
    BlockSpec, FeedForward, Gate, LayerKind, Mixer, NormStyle, NumericalMode, RotaryBasis,
    SequenceModelConfig, SequenceStorageDType, parse_sequence_config,
};
pub use encoder::{
    EncoderConfig, EncoderInput, EncoderLimits, EncoderLoadRequest, EncoderTypedWeights,
    EncoderWeightLoadTask, EncoderWeightPlan, PointerAnswer, PointerOutput, PointerQuestion,
    PointerQuestionKind, PointerTask, PointerWeightRole, SequencePointerEncoder, decode_pointer,
    parse_encoder_config,
};
pub use executor::{
    AppendChoiceTask, CachedClassifyTask, ChoiceLogitsTask, ClassifierCacheStats, ForwardOutput,
    ForwardTask, LogitsTask, PrefillChoiceTask, PrefixTask, ScoreTask, SequenceClassifier,
    SequenceExecutionLimits, SequenceExecutionOptions, SequenceExecutor, SequenceLut2Mode,
    SequenceOutput, SequencePrefix, VerifiedBatch, VerifyCommit, VerifyReadout, VerifyTask,
};
pub use weights::{
    LayerWeightRole, ModelLoadRequest, ModelTypedWeights, ModelWeightLoadTask, ModelWeightPlan,
    ModelWeightRole, ResolvedWeight, WeightFormat, detect_weight_format, parse_tensor_quantization,
};
pub(crate) use weights::{push, push_matmul};
