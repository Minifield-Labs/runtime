//! Portable sequence execution. Only confirmed cache updates and requested
//! readbacks can cross the immutable prefix publication boundary.

use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    rc::Rc,
};

use minifield_engine_api::{
    AllocationClass, BackendLease, CandidateScore, CompletionPoll, ExecutorError, FenceRetirement,
    InferenceCompletion, InferenceOps, RectCopy2d, Result, Shape, TokenChoiceExecutor, TokenChunk,
    TokenExecutor, TokenId, TokenIds,
};

use super::{
    LayerKind, LayerWeightRole, ModelTypedWeights, ModelWeightRole, NormStyle, NumericalMode,
    ResolvedWeight, SequenceModelConfig, WeightFormat,
};

pub(crate) const PREFILL_QUANTUM: usize = 32;

/// Which packed FFN ops consume LUT2-repacked ternary code streams when the
/// backend produced them at load. The raw streams always stay resident, so
/// every mode is semantically identical; this only picks the kernel path.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SequenceLut2Mode {
    /// Pair+SwiGLU and the down projection both take LUT2 streams.
    #[default]
    Auto,
    /// Only the down projection takes a LUT2 stream; the pair+SwiGLU
    /// producer keeps the raw fused kernel.
    DownOnly,
    /// Raw ternary kernels everywhere even when LUT2 buffers were loaded.
    Off,
}

/// Construction policy for optional ternary LUT2 storage.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SequenceExecutionOptions {
    pub lut2_mode: SequenceLut2Mode,
    /// Maximum logical bytes reserved for duplicate LUT2 code streams.
    /// Backend admission still enforces its physical allocation limits.
    pub max_lut2_bytes: u64,
}

impl Default for SequenceExecutionOptions {
    fn default() -> Self {
        Self {
            lut2_mode: SequenceLut2Mode::Auto,
            max_lut2_bytes: 64 * 1024 * 1024,
        }
    }
}

/// Caller-selected logical cache capacity for one loaded model.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SequenceExecutionLimits {
    pub max_logical_tokens: u64,
}

impl SequenceExecutionLimits {
    fn validate(self, config: &SequenceModelConfig) -> Result<()> {
        if self.max_logical_tokens == 0 {
            return Err(ExecutorError::InvalidArgument(
                "sequence logical token capacity must be nonzero",
            ));
        }
        if let Some(maximum) = config.max_position_embeddings
            && self.max_logical_tokens > maximum
        {
            return Err(ExecutorError::OutOfBounds(
                "requested sequence cache capacity exceeds configured positions",
            ));
        }
        Ok(())
    }
}

pub(super) type SessionInfo<'a> = (
    &'a SequenceModelConfig,
    WeightFormat,
    [u8; 32],
    [u8; 32],
    u64,
    u64,
);

struct ModelContext<B: InferenceOps> {
    model: Rc<SharedModel<B>>,
    owner: Rc<()>,
    limits: SequenceExecutionLimits,
}

impl<B: InferenceOps> std::ops::Deref for ModelContext<B> {
    type Target = SharedModel<B>;
    fn deref(&self) -> &Self::Target {
        &self.model
    }
}

struct SharedModel<B: InferenceOps> {
    kv: crate::KvOptions,
    composed: bool,
    routed: bool,
    short_int8_ffn: bool,
    retired_kv: RefCell<Vec<Rc<kv::Pin<B>>>>,
    trims: kv::Trims<B>,
    work: Cell<super::InferenceWork>,
    decode_batches: Cell<u64>,
    backend: Rc<RefCell<B>>,
    retirement: Rc<B::FenceRetirement>,
    weights: ModelTypedWeights<B::Buffer>,
    lease: BackendLease,
    // A fence submission error after enqueued backend work is terminal for this executor
    // instance. Retain the affected source snapshots and allocations locally rather than
    // publishing or dropping them with an unknown device completion.
    quarantined: Cell<bool>,
    unfenced_buffers: RefCell<Vec<B::Buffer>>,
    unfenced_prefixes: RefCell<Vec<SequencePrefix<B>>>,
    // Source cache snapshots retained after an abandoned fenced task. They are released only
    // after the backend retirement queue reports no unresolved fence.
    abandoned_prefixes: RefCell<Vec<SequencePrefix<B>>>,
    abandoned_shared: RefCell<pages::Retained<B>>,
    unfenced_shared: RefCell<pages::Retained<B>>,
    // LUT2-repacked ternary code buffers for the FFN roles, present only on
    // backends that opted in at load. Raw codes remain the source of truth.
    lut2_codes: HashMap<ModelWeightRole, B::Buffer>,
    lut2_mode: Cell<SequenceLut2Mode>,
    // Shared by full and limited views. Identity distinguishes even a mode
    // change followed by a return to the original mode between two polls.
    policy_epoch: RefCell<Rc<()>>,
    skipped_lut2_roles: Vec<ModelWeightRole>,
    weight_bytes: u64,
}

impl<B: InferenceOps> ModelContext<B> {
    fn borrow_backend(&self) -> Result<std::cell::RefMut<'_, B>> {
        self.backend.try_borrow_mut().map_err(|_| {
            ExecutorError::BackendFailure("backend is busy with another portable task")
        })
    }

    fn validate_backend(&self) -> Result<()> {
        if self.quarantined.get() {
            return Err(ExecutorError::BackendFailure(
                "sequence executor is quarantined after an unconfirmed fence submission failure",
            ));
        }
        let backend = self.backend.try_borrow().map_err(|_| {
            ExecutorError::BackendFailure("backend is busy with another portable task")
        })?;
        let observed = backend.lease();
        if !self.lease.same_actual_instance(&observed) {
            return Err(ExecutorError::WrongBackend);
        }
        if self.lease.identity() != observed.identity() {
            return Err(ExecutorError::StaleBuffer);
        }
        if !self.weights.inner().matches_backend_lease(&observed) {
            return Err(ExecutorError::WrongBackend);
        }
        Ok(())
    }

    fn validate_prefix(&self, prefix: &SequencePrefix<B>) -> Result<()> {
        if !Rc::ptr_eq(&self.owner, &prefix.owner)
            || !self.lease.same_actual_instance(&prefix.lease)
        {
            return Err(ExecutorError::WrongBackend);
        }
        if self.lease.identity() != prefix.lease.identity() {
            return Err(ExecutorError::StaleBuffer);
        }
        if prefix.config_sha256 != self.weights.inner().config_sha256()
            || prefix.asset_sha256 != self.weights.inner().asset_sha256()
            || prefix.numerical_mode != self.weights.config().numerical_mode
        {
            return Err(ExecutorError::InvalidArgument(
                "prefix model identity differs from executor model",
            ));
        }
        self.validate_backend()?;
        storage::validate_storage(self, &prefix.storage)
    }

    fn require_generation(&self) -> Result<()> {
        if self.weights.classes().is_some() || self.config().vocab_size == 0 {
            return Err(ExecutorError::InvalidArgument(
                "token generation requires a vocabulary head",
            ));
        }
        Ok(())
    }

    fn config(&self) -> &SequenceModelConfig {
        self.weights.config()
    }

    fn checked_length(&self, base: u64, additional: u64) -> Result<u64> {
        let length = base.checked_add(additional).ok_or(ExecutorError::Overflow(
            "prefix logical length overflows u64",
        ))?;
        if length > self.limits.max_logical_tokens {
            return Err(ExecutorError::OutOfBounds(
                "append exceeds configured logical prefix capacity",
            ));
        }
        Ok(length)
    }

    fn validate_sample_mask(&self, mask: &[u64]) -> Result<()> {
        let words = u64::from(self.weights.output_width()).div_ceil(64);
        if u64::try_from(mask.len())
            .map_err(|_| ExecutorError::Overflow("sample mask word count exceeds u64"))?
            != words
        {
            return Err(ExecutorError::InvalidArgument(
                "masked argmax mask length must be ceil(width / 64)",
            ));
        }
        Ok(())
    }

    fn quarantine_unfenced(&self, buffers: Vec<B::Buffer>, prefixes: Vec<SequencePrefix<B>>) {
        self.quarantined.set(true);
        self.unfenced_buffers.borrow_mut().extend(buffers);
        self.unfenced_prefixes.borrow_mut().extend(prefixes);
    }

    fn poll_retired(&self) -> Result<()> {
        self.borrow_backend()?.poll_retired_fences()?;
        self.release_retired()
    }

    fn release_retired(&self) -> Result<()> {
        if !self.retirement.has_unresolved() && !self.quarantined.get() {
            self.abandoned_prefixes.borrow_mut().clear();
            self.abandoned_shared.borrow_mut().clear();
            self.retired_kv.borrow_mut().clear();
        }
        kv::flush(self)?;
        Ok(())
    }
}

struct Tensor<B: InferenceOps> {
    buffer: B::Buffer,
    shape: Shape,
}

struct DeltaCache<B: InferenceOps> {
    history: Tensor<B>,
    matrix: Tensor<B>,
}

enum LayerCache<B: InferenceOps> {
    Conv { history: Rc<Tensor<B>> },
    Delta(Rc<DeltaCache<B>>),
    Attention { pages: pages::Pages<B>, length: u64 },
    Packed(kv::Layer<B>),
}

type MemoryLayer<B> = [Rc<Tensor<B>>; 2];

struct PrefixStorage<B: InferenceOps> {
    // Immutable projected source rows. They never advance the decoder position.
    memory: Vec<MemoryLayer<B>>,
    length: u64,
    history: Rc<Vec<TokenId>>,
    continuous: bool,
    layers: Vec<LayerCache<B>>,
    next_logits: bitplane::ScoreBoundary<B>,
    /// Device-resident greedy selection, shape `[1]`. Feeding it
    /// to an embedding gather keeps token selection off the host. `sampled_id`
    /// is the same value resolved on the host during the publish readback.
    sampled: Option<Tensor<B>>,
    sampled_id: Option<TokenId>,
}

impl<B: InferenceOps> PrefixStorage<B> {
    fn source_length(&self) -> Result<u64> {
        self.memory
            .first()
            .map_or(Ok(0), |pair| pair[0].shape.dim(0))
    }

    fn into_buffers(
        self,
        context: &ModelContext<B>,
        shared: &mut pages::Retained<B>,
    ) -> Vec<B::Buffer> {
        let mut values = Vec::new();
        for [key, value] in self.memory {
            shared.retire_tensor(key, &mut values);
            shared.retire_tensor(value, &mut values);
        }
        for layer in self.layers {
            match layer {
                LayerCache::Conv { history } => shared.retire_tensor(history, &mut values),
                LayerCache::Delta(delta) => shared.retire_delta(delta, &mut values),
                LayerCache::Attention { pages, .. } => pages.retire(shared, &mut values),
                LayerCache::Packed(layer) => layer.retain(context),
            }
        }
        if let Some(logits) = self.next_logits.into_tensor() {
            shared.retire_tensor(logits, &mut values);
        }
        if let Some(sampled) = self.sampled {
            values.push(sampled.buffer);
        }
        values
    }
}

/// Opaque immutable causal prefix, including all cache and identity state.
pub struct SequencePrefix<B: InferenceOps> {
    owner: Rc<()>,
    lease: BackendLease,
    config_sha256: [u8; 32],
    asset_sha256: [u8; 32],
    numerical_mode: NumericalMode,
    storage: Rc<PrefixStorage<B>>,
}

impl<B: InferenceOps> Clone for SequencePrefix<B> {
    fn clone(&self) -> Self {
        Self {
            owner: Rc::clone(&self.owner),
            lease: self.lease.clone(),
            config_sha256: self.config_sha256,
            asset_sha256: self.asset_sha256,
            numerical_mode: self.numerical_mode,
            storage: Rc::clone(&self.storage),
        }
    }
}

impl<B: InferenceOps> SequencePrefix<B> {
    #[must_use]
    pub fn logical_length(&self) -> u64 {
        self.storage.length
    }
    #[must_use]
    /// Real token IDs only. Continuous rows advance the logical position but
    /// never contribute a synthetic ID. Use `TokenExecutor::prefix_tokens` when
    /// the consumer requires a purely token-based prefix.
    pub fn token_history(&self) -> &[TokenId] {
        &self.storage.history
    }
}

/// Lease-bound view of an immutable model on the caller's backend lane.
pub struct SequenceExecutor<B: InferenceOps> {
    context: Rc<ModelContext<B>>,
}

mod batch;
pub use batch::{BatchInput, BatchReadout, BatchSlot, DecodeBatch, MAX_DECODE_BATCH};
mod bitplane;
mod classifier_cache;
mod construction;
mod dispatch;
pub(super) mod execution;
mod forward;
mod greedy;
mod kv;
mod paged_attention;
mod pages;
mod prefix_task;
mod readback;
mod scoring;
pub(super) mod scratch;
pub(super) mod stage;
mod storage;
mod verification;
pub use verification::{VerifiedBatch, VerifyCommit, VerifyReadout, VerifyTask};

pub use classifier_cache::{CachedClassifyTask, ClassifierCacheStats};
pub use construction::SequenceClassifier;
pub(super) use construction::validate_backbone;
pub(crate) use execution::LAYERS_PER_STEP;
pub use forward::{ForwardOutput, ForwardTask, SequenceOutput};
pub(crate) use pages::PAGE_ROWS;
#[cfg(test)]
pub(crate) use pages::counts as page_counts;
pub use prefix_task::PrefixTask;
pub use readback::{AppendChoiceTask, ChoiceLogitsTask, LogitsTask, PrefillChoiceTask};
pub use scoring::ScoreTask;

use execution::{append_tokens, sample_epilogue};
use storage::{allocate, allocate_branch_storage, allocate_empty, copy_convolution, publish};

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;

fn layer_role(index: usize, role: LayerWeightRole) -> ModelWeightRole {
    ModelWeightRole::Layer { index, role }
}
fn shape(rows: u64, columns: u64) -> Result<Shape> {
    Shape::new(&[rows, columns])
}
