//! Portable, backend-neutral contracts for the Minifield inference executor.
//!
//! This crate owns descriptors, bounded asset access, lifecycle/completion semantics,
//! and token-level interfaces. It deliberately has no tensor engine, model equation,
//! filesystem, thread, network, or GPU dependency.

#![forbid(unsafe_code)]
// CR01 uses compact checked descriptors whose Result errors are documented by the public
// ExecutorError taxonomy. Model-specific APIs add operation-level error details later.
#![allow(clippy::missing_errors_doc)]

mod assets;
mod backend;
mod bitplane;
mod encoder;
mod error;
mod greedy;
mod inference;
mod kernel_cache;
mod kv;
mod precise;
mod resources;
mod spectrum;
mod tensor;
mod tokens;
mod verification;

pub use assets::{
    AssetBytes, AssetLimits, AssetManifest, AssetProvider, CallbackAssetProvider,
    MAX_TENSOR_REQUIREMENTS, MemoryAssetProvider, MemoryAssetRead, TensorBinding, TensorRecord,
    TensorRequirement, validate_asset_manifest,
};
pub use backend::{
    BackendCapabilities, BackendIdentity, BackendKind, BackendLease, BackendReservation,
    Conv2dStride2Spec, DeltaSpec, GatedShortConvSpec, GqaSpec, OperationKind, OperationSet,
    PackedHeadSpec, PrecisionPolicy, RectCopy2d, RotarySpec, RouterSpec, TemporalWindowSpec,
};
pub use bitplane::{BitplaneHeadRef, BitplaneLayout, BitplaneScale, BitplaneSpec};
pub use encoder::{EncoderOps, EncoderSegments};
pub use error::{ExecutorError, Result};
pub use greedy::{GreedyDecision, GreedyStep};
pub use inference::{
    BankRef, DeltaStep, FilterStep, IndexedRows, InferenceOps, RangedWeightOps, RelativeAttention,
    RelativeAttentionSpec, Routes, RoutesMut, RowModulation, SignalActivation, TokenIds,
    WEIGHT_CHUNK_BYTES, WeightChunk, WeightPiece, WeightUpload,
};
pub use kernel_cache::KernelCacheConfig;
pub use kv::{
    KV_GROUP_SIZE, KV_PAGE_ROWS, KvBacking, KvLayout, KvOffsets, KvOps, KvOptions, KvPrecision,
    KvRead, KvSharePin, KvSlot, KvStats, KvWrite,
};
pub use precise::{
    HarmonicGeometry, HarmonicSource, HarmonicSpec, PreciseGeometry, PreciseMode, PreciseTemporal,
};
pub use resources::{
    AllocationClass, CompletionPoll, FenceRetirement, InferenceCompletion, ReadyCompletion,
    ResourceLimits, ResourceReport, RetirementRejection,
};
pub use spectrum::CenteredSpectrumSpec;
pub use tensor::{
    BufferAccess, BufferDescriptor, ByteRange, DType, DTypeSet, MAX_RANK, Shape, TensorLayout,
    validate_f32_span,
};
pub use tokens::{
    CandidateScore, DecodeConstraint, TokenChoiceExecutor, TokenChunk, TokenExecutor, TokenId,
};
pub use verification::{
    DecodeAttentionOps, DecodeBatchOps, DecodeConvOps, DecodeDenseOps, DecodePackedOps,
    VerificationStatus,
};
