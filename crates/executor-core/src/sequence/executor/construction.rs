//! Validated construction and optional packed execution policy.

use super::{
    AppendChoiceTask, Cell, ExecutorError, FenceRetirement, HashMap, InferenceOps, LayerWeightRole,
    ModelContext, ModelTypedWeights, ModelWeightRole, NormStyle, PrefillChoiceTask, PrefixTask, Rc,
    RefCell, ResolvedWeight, Result, SequenceExecutionLimits, SequenceExecutionOptions,
    SequenceExecutor, SequenceLut2Mode, SequenceModelConfig, SequencePrefix, TokenChoiceExecutor,
    TokenChunk, TokenId, WeightFormat, layer_role,
};
use crate::sequence::{
    BlockSpec, FeedForward, Gate, Mixer, ModelWeightPlan, RotaryBasis, weights::Branches,
};
use minifield_engine_api::{BackendCapabilities, DType, DeltaSpec, OperationKind as Op};

impl<B: minifield_engine_api::DecodeBatchOps> SequenceExecutor<B> {
    /// Whether verification can report numerical errors at the first failing
    /// row. Full-block visibility, packed KV and composed blocks lack row-local verification.
    #[must_use]
    pub fn supports_batched_verification(&self) -> bool {
        !self.is_composed()
            && !self.uses_source_memory()
            && self.context.weights.branches != Branches::Append
            && (self.context.kv.precision == crate::KvPrecision::F32
                || !self.config().has_attention())
    }
}

impl<B: InferenceOps> SequenceExecutor<B> {
    pub(crate) fn is_composed(&self) -> bool {
        self.context.composed
    }

    pub(crate) fn uses_source_memory(&self) -> bool {
        matches!(self.context.weights.branches, Branches::Cross { .. })
    }

    fn supports_merged_prefill(&self) -> bool {
        let ctx = &self.context;
        ctx.kv.precision == crate::KvPrecision::F32
            && signed_mixers(self.config(), |role| ctx.weights.role_quant(role))
    }

    pub(super) fn qualifies_stage_prefill(&self) -> Result<bool> {
        let ctx = &self.context;
        Ok(!ctx.composed
            && self.inspect_backend(|backend| short_int8_ffn(backend, &ctx.weights))?
            && self.supports_merged_prefill())
    }

    pub(crate) fn merged_prefill_bytes(&self, end: u64) -> Result<Option<u64>> {
        let ctx = &self.context;
        if !ctx.short_int8_ffn || !self.supports_merged_prefill() {
            return Ok(None);
        }
        // Round the last private page up, without charging unrelated unused
        // context. Overflow in the larger optional shape keeps the old schedule.
        let context = end
            .saturating_add(super::pages::PAGE_ROWS - 1)
            .min(ctx.limits.max_logical_tokens);
        match crate::sequence::stage::placement::merged_prefill_bytes(
            self.config(),
            context,
            (2 * super::PREFILL_QUANTUM) as u64,
            ctx.borrow_backend()?.capabilities(),
        ) {
            Err(ExecutorError::Overflow(_) | ExecutorError::ResourceLimit(_)) => Ok(None),
            result => result,
        }
    }

    pub(crate) fn can_merge_prefill(&self, bytes: u64) -> Result<bool> {
        Ok(self
            .context
            .borrow_backend()?
            .merged_prefill_budget()?
            .is_some_and(|available| bytes <= available))
    }

    pub fn new(
        backend: B,
        weights: ModelTypedWeights<B::Buffer>,
        limits: SequenceExecutionLimits,
    ) -> Result<Self> {
        Self::new_with_options(
            backend,
            weights,
            limits,
            SequenceExecutionOptions::default(),
        )
    }

    pub fn new_with_options(
        backend: B,
        weights: ModelTypedWeights<B::Buffer>,
        limits: SequenceExecutionLimits,
        options: SequenceExecutionOptions,
    ) -> Result<Self> {
        Self::new_with_kv_options(
            backend,
            weights,
            limits,
            options,
            crate::KvOptions::default(),
        )
    }

    /// Select causal cache precision independently of the weight format.
    pub fn new_with_kv_options(
        backend: B,
        weights: ModelTypedWeights<B::Buffer>,
        limits: SequenceExecutionLimits,
        options: SequenceExecutionOptions,
        kv: crate::KvOptions,
    ) -> Result<Self> {
        if weights.classes().is_some() {
            return Err(ExecutorError::InvalidArgument(
                "use SequenceClassifier for classification weights",
            ));
        }
        Self::shared_with_kv(Rc::new(RefCell::new(backend)), weights, limits, options, kv)
    }

    /// Admit a language, classification or hidden-only component on a shared device lane.
    pub fn new_shared(
        backend: Rc<RefCell<B>>,
        weights: ModelTypedWeights<B::Buffer>,
        limits: SequenceExecutionLimits,
        options: SequenceExecutionOptions,
    ) -> Result<Self> {
        Self::shared_with_kv(
            backend,
            weights,
            limits,
            options,
            crate::KvOptions::default(),
        )
    }

    pub(crate) fn shared_with_kv(
        backend: Rc<RefCell<B>>,
        weights: ModelTypedWeights<B::Buffer>,
        limits: SequenceExecutionLimits,
        options: SequenceExecutionOptions,
        kv: crate::KvOptions,
    ) -> Result<Self> {
        weights
            .branches
            .validate(weights.config(), weights.format())?;
        limits.validate(weights.config())?;
        let mut device = backend
            .try_borrow_mut()
            .map_err(|_| ExecutorError::BackendFailure("sequence backend is busy"))?;
        let lease = device.lease();
        if !weights.inner().matches_backend_lease(&lease) {
            return Err(ExecutorError::WrongBackend);
        }
        let packed = kv.precision == crate::KvPrecision::Int8G64;
        if packed {
            if weights.branches == Branches::Append {
                return Err(ExecutorError::Unsupported(
                    "full-block attention requires F32 caches",
                ));
            }
            super::kv::validate(&*device, weights.config(), limits.max_logical_tokens)?;
        }
        let routed = validate_kernels(&*device, &weights, Some(limits.max_logical_tokens), packed)?;
        let composed = weights.config().is_composed();
        let short_int8_ffn = !composed
            && weights.stage_start() == 0
            && weights.is_terminal()
            && short_int8_ffn(&*device, &weights);
        device.poll_retired_fences()?;
        let retirement = device.fence_retirement();
        let lut2 = repack_lut2(&mut *device, &weights, &*retirement, options)?;
        drop(device);
        let weight_bytes = weights
            .inner()
            .owned_uploaded_bytes()
            .checked_add(lut2.bytes)
            .ok_or(ExecutorError::Overflow(
                "uploaded sequence storage overflows u64",
            ))?;
        Ok(Self {
            context: Rc::new(ModelContext {
                owner: Rc::new(()),
                limits,
                model: Rc::new(super::SharedModel {
                    kv,
                    composed,
                    routed,
                    short_int8_ffn,
                    trims: RefCell::default(),
                    retired_kv: RefCell::new(Vec::new()),
                    work: Cell::new(crate::InferenceWork::default()),
                    decode_batches: Cell::new(0),
                    backend,
                    weight_bytes,
                    retirement,
                    weights,
                    lease,
                    quarantined: Cell::new(false),
                    unfenced_buffers: RefCell::new(Vec::new()),
                    unfenced_prefixes: RefCell::new(Vec::new()),
                    abandoned_prefixes: RefCell::new(Vec::new()),
                    abandoned_shared: RefCell::default(),
                    unfenced_shared: RefCell::default(),
                    lut2_codes: lut2.codes,
                    lut2_mode: Cell::new(options.lut2_mode),
                    policy_epoch: RefCell::default(),
                    skipped_lut2_roles: lut2.skipped_roles,
                }),
            }),
        })
    }

    #[must_use]
    pub fn limits(&self) -> SequenceExecutionLimits {
        self.context.limits
    }

    #[must_use]
    pub fn config(&self) -> &SequenceModelConfig {
        self.context.config()
    }

    #[cfg(test)]
    pub(crate) fn context_owners(&self) -> usize {
        Rc::strong_count(&self.context)
    }

    pub(crate) fn fork_view(&self) -> Self {
        Self {
            context: Rc::clone(&self.context),
        }
    }

    /// Independent cache domain for a component sharing weights with an expanded
    /// decoder sequence. A view cannot widen its parent's admitted capacity.
    pub(crate) fn limited_view(&self, max_logical_tokens: u64) -> Result<Self> {
        self.validate_live()?;
        let limits = SequenceExecutionLimits { max_logical_tokens };
        limits.validate(self.config())?;
        self.context.checked_length(0, max_logical_tokens)?;
        Ok(Self {
            context: Rc::new(ModelContext {
                model: Rc::clone(&self.context.model),
                owner: Rc::new(()),
                limits,
            }),
        })
    }

    pub(crate) fn backend_handle(&self) -> Rc<RefCell<B>> {
        Rc::clone(&self.context.backend)
    }

    pub(crate) fn validate_live(&self) -> Result<()> {
        self.context.validate_backend()?;
        self.poll_retired()
    }

    pub(crate) fn session_info(&self) -> super::SessionInfo<'_> {
        let weights = &self.context.weights;
        let inner = weights.inner();
        (
            weights.config(),
            weights.format(),
            inner.config_sha256(),
            inner.asset_sha256(),
            self.context.limits.max_logical_tokens,
            self.context.weight_bytes,
        )
    }

    /// Share the immutable checkpoint without copying its device storage.
    pub fn snapshot_state(&self, prefix: &SequencePrefix<B>) -> Result<SequencePrefix<B>> {
        self.context.validate_prefix(prefix)?;
        Ok(prefix.clone())
    }

    /// Revalidate the checkpoint before reusing it as a branch source.
    pub fn restore_state(&self, prefix: &SequencePrefix<B>) -> Result<SequencePrefix<B>> {
        self.snapshot_state(prefix)
    }

    /// Content-free counters for all recorded forward passes on this model instance.
    #[must_use]
    pub fn inference_work(&self) -> crate::InferenceWork {
        self.context.work.get()
    }
    pub fn poll_retired(&self) -> Result<()> {
        self.context.poll_retired()
    }

    pub(crate) fn release_retired(&self) -> Result<()> {
        self.context.validate_backend()?;
        self.context.release_retired()
    }

    /// Return current backend resource classifications without forcing synchronization.
    pub fn resource_report(&self) -> Result<minifield_engine_api::ResourceReport> {
        self.context.validate_backend()?;
        super::kv::flush(&self.context)?;
        Ok(self.context.borrow_backend()?.resource_report())
    }

    /// Borrow the split vocabulary for batched [`InferenceOps::bitplane_argmax`]
    /// on this model's backend. Canonical and non-LM heads return `None`.
    pub fn prepared_head(
        &self,
    ) -> Result<Option<minifield_engine_api::BitplaneHeadRef<'_, B::Buffer>>> {
        self.context.validate_backend()?;
        let weights = &self.context.weights;
        if !weights.has_prepared_head() {
            return Ok(None);
        }
        weights.prepared_head(&*self.context.borrow_backend()?, weights.output_role())
    }

    /// Inspect the current backend through a checked shared borrow.
    pub fn inspect_backend<T>(&self, inspect: impl FnOnce(&B) -> T) -> Result<T> {
        self.context.validate_backend()?;
        let backend = self.context.backend.try_borrow().map_err(|_| {
            ExecutorError::BackendFailure("backend is busy with another portable task")
        })?;
        Ok(inspect(&*backend))
    }

    /// Invalidate this loaded executor after its backend has been reloaded or quarantined.
    ///
    /// Loaded weights and every prefix remain bound to the old generation, so callers must
    /// construct a new executor from a freshly loaded model before submitting more work.
    pub fn advance_backend_generation(&mut self) -> Result<()> {
        self.context.borrow_backend()?.advance_generation()
    }

    /// Select which FFN ops consume LUT2-repacked codes (see [`SequenceLut2Mode`]).
    /// This selects among streams admitted by the construction policy; it never repacks.
    /// Unavailable streams keep using the raw kernels.
    pub fn set_lut2_mode(&self, mode: SequenceLut2Mode) {
        if self.context.lut2_mode.replace(mode) != mode {
            self.context.policy_epoch.replace(Rc::new(()));
        }
    }

    pub(crate) fn policy_epoch(&self) -> Rc<()> {
        Rc::clone(&self.context.policy_epoch.borrow())
    }

    /// The active LUT2 dispatch mode.
    #[must_use]
    pub fn lut2_mode(&self) -> SequenceLut2Mode {
        self.context.lut2_mode.get()
    }

    /// Whether construction admitted a LUT2 stream for this validated weight role.
    #[must_use]
    pub fn has_lut2_codes(&self, role: ModelWeightRole) -> bool {
        self.context.lut2_codes.contains_key(&role)
    }

    /// Eligible ternary FFN roles kept on raw codes by policy, capability, or resource limits.
    #[must_use]
    pub fn skipped_lut2_roles(&self) -> &[ModelWeightRole] {
        &self.context.skipped_lut2_roles
    }

    pub(super) fn prefill_selected(
        &mut self,
        input: TokenChunk<'_>,
        token_ids: &[TokenId],
    ) -> Result<PrefillChoiceTask<B>> {
        let tokens = self.accepted_tokens(input, 0)?;
        if tokens.is_empty() {
            return Err(ExecutorError::InvalidArgument(
                "choice prefill requires a nonempty prompt",
            ));
        }
        if token_ids.is_empty() {
            return Err(ExecutorError::InvalidArgument(
                "choice selector list is empty",
            ));
        }
        for token in token_ids {
            if *token >= self.context.weights.output_width() {
                return Err(ExecutorError::OutOfBounds(
                    "choice token ID exceeds loaded model vocabulary",
                ));
            }
        }
        self.context.validate_backend()?;
        self.context
            .validate_rows(tokens.len() as u64, Some(0), false)?;
        PrefillChoiceTask::record(Rc::clone(&self.context), None, &tokens, token_ids)
    }

    pub(super) fn accepted_tokens(&self, input: TokenChunk<'_>, base: u64) -> Result<Vec<TokenId>> {
        input.validate()?;
        let mut tokens = Vec::new();
        tokens
            .try_reserve_exact(input.ids.len())
            .map_err(|_| ExecutorError::ResourceLimit("token chunk host allocation failed"))?;
        for (index, token) in input.ids.iter().copied().enumerate() {
            if input.is_valid(index)? {
                if token >= self.context.config().vocab_size {
                    return Err(ExecutorError::OutOfBounds(
                        "valid token ID exceeds loaded model vocabulary",
                    ));
                }
                tokens.push(token);
            }
        }
        self.context.checked_length(
            base,
            u64::try_from(tokens.len())
                .map_err(|_| ExecutorError::Overflow("token chunk logical length exceeds u64"))?,
        )?;
        Ok(tokens)
    }
}

/// Last-valid-token classifier sharing the sequence backbone and finite backend ops.
/// Every call starts with empty attention and convolution state.
pub struct SequenceClassifier<B: InferenceOps> {
    pub(super) executor: SequenceExecutor<B>,
    selectors: Vec<TokenId>,
    pub(super) cache: super::classifier_cache::ClassifierCache<B>,
}

impl<B: InferenceOps> SequenceClassifier<B> {
    /// Includes shared-base creation, full classification, and cached-tail passes.
    #[must_use]
    pub fn inference_work(&self) -> crate::InferenceWork {
        self.executor.inference_work()
    }

    pub fn new(
        backend: B,
        weights: ModelTypedWeights<B::Buffer>,
        limits: SequenceExecutionLimits,
    ) -> Result<Self> {
        Self::new_with_options(
            backend,
            weights,
            limits,
            SequenceExecutionOptions::default(),
        )
    }

    pub fn new_with_options(
        backend: B,
        weights: ModelTypedWeights<B::Buffer>,
        limits: SequenceExecutionLimits,
        options: SequenceExecutionOptions,
    ) -> Result<Self> {
        Self::new_with_kv_options(
            backend,
            weights,
            limits,
            options,
            crate::KvOptions::default(),
        )
    }

    /// Select cache precision for full and shared-base classification.
    pub fn new_with_kv_options(
        backend: B,
        weights: ModelTypedWeights<B::Buffer>,
        limits: SequenceExecutionLimits,
        options: SequenceExecutionOptions,
        kv: crate::KvOptions,
    ) -> Result<Self> {
        if weights.classes().is_none() {
            return Err(ExecutorError::InvalidArgument(
                "classification head required",
            ));
        }
        Self::from_executor(SequenceExecutor::shared_with_kv(
            Rc::new(RefCell::new(backend)),
            weights,
            limits,
            options,
            kv,
        )?)
    }

    /// Start a fresh classifier cache over an existing model view.
    pub fn from_executor(executor: SequenceExecutor<B>) -> Result<Self> {
        let classes = executor
            .context
            .weights
            .classes()
            .ok_or(ExecutorError::InvalidArgument(
                "classification head required",
            ))?;
        executor.validate_live()?;
        Ok(Self {
            executor,
            selectors: (0..classes).collect(),
            cache: super::classifier_cache::ClassifierCache::default(),
        })
    }

    #[must_use]
    pub fn executor(&self) -> &SequenceExecutor<B> {
        &self.executor
    }

    #[must_use]
    pub fn into_executor(self) -> SequenceExecutor<B> {
        self.executor
    }

    /// Return raw class logits. The caller owns any action mask and sampling policy.
    pub fn classify(&mut self, input: TokenChunk<'_>) -> Result<PrefillChoiceTask<B>> {
        self.executor.prefill_selected(input, &self.selectors)
    }

    /// Select which FFN ops consume LUT2-repacked codes; forwards to the
    /// inner executor (see [`SequenceExecutor::set_lut2_mode`]).
    pub fn set_lut2_mode(&self, mode: SequenceLut2Mode) {
        self.executor.set_lut2_mode(mode);
    }

    #[must_use]
    pub fn lut2_mode(&self) -> SequenceLut2Mode {
        self.executor.lut2_mode()
    }

    #[must_use]
    pub fn has_lut2_codes(&self, role: ModelWeightRole) -> bool {
        self.executor.has_lut2_codes(role)
    }

    #[must_use]
    pub fn skipped_lut2_roles(&self) -> &[ModelWeightRole] {
        self.executor.skipped_lut2_roles()
    }

    pub fn resource_report(&self) -> Result<minifield_engine_api::ResourceReport> {
        self.executor.resource_report()
    }

    /// Inspect the current backend through a checked shared borrow.
    pub fn inspect_backend<T>(&self, inspect: impl FnOnce(&B) -> T) -> Result<T> {
        self.executor.inspect_backend(inspect)
    }

    /// Prefill the shared prompt head once; the returned prefix is a reusable
    /// source for [`Self::classify_tail`] calls that append each decision's
    /// varying suffix instead of re-prefilling the whole prompt.
    pub fn prefill_base(&mut self, input: TokenChunk<'_>) -> Result<PrefixTask<B>> {
        self.executor.prefill_choice_base(input)
    }

    /// Classify a prompt that continues from `prefix`, returning the class
    /// logits gathered from the appended tail's final position.
    pub fn classify_tail(
        &mut self,
        prefix: &SequencePrefix<B>,
        tail: TokenChunk<'_>,
    ) -> Result<AppendChoiceTask<B>> {
        self.executor
            .append_choice_logits(prefix, tail, &self.selectors)
    }
}

/// Check the selected kernels before any optional repack. Complete pointers
/// need neither a vocabulary projection nor any causal cache storage.
pub(in crate::sequence) fn validate_backbone<B: InferenceOps>(
    backend: &B,
    weights: &ModelTypedWeights<B::Buffer>,
    causal_capacity: Option<u64>,
) -> Result<()> {
    validate_kernels(backend, weights, causal_capacity, false).map(|_| ())
}

// A different row count can change the reduction selected by a dense GEMM.
// Stage plans rebase both layers and their roles to local indices.
fn signed_mixers(
    config: &SequenceModelConfig,
    format: impl Fn(ModelWeightRole) -> WeightFormat,
) -> bool {
    config.layers.iter().enumerate().all(|(index, kind)| {
        use LayerWeightRole as Role;
        let signed = |role| format(layer_role(index, role)) == WeightFormat::Int8V1;
        if kind.is_conv() {
            signed(Role::ConvInProjection) && signed(Role::ConvOutProjection)
        } else {
            signed(Role::QueryProjection)
                && signed(Role::KeyProjection)
                && signed(Role::ValueProjection)
                && signed(Role::OutputProjection)
                && (!config.attention_gate || signed(Role::AttentionGate))
        }
    })
}

#[cfg(test)]
#[test]
fn staged_mixer_check_includes_rebased_attention_gate() -> Result<()> {
    let config = crate::parse_sequence_config(
        br#"{
            "hidden_size":128,"intermediate_size":128,"block_auto_adjust_ff_dim":false,
            "num_hidden_layers":2,"layer_types":["full_attention","full_attention"],
            "num_attention_heads":2,"num_key_value_heads":2,"head_dim":64,
            "rope_theta":10000.0,"rope_dim":64,"attention_gate":true,
            "vocab_size":7,"tie_word_embeddings":true,"norm_eps":1e-5,"dtype":"f32"
        }"#,
    )?;
    let overrides = [(
        "model.layers.1.self_attn.gate_proj.weight".to_owned(),
        WeightFormat::Dense,
    )]
    .into();
    let plan =
        ModelWeightPlan::from_config_with_quantization(config, WeightFormat::Int8V1, &overrides)?;
    let [entry, exit] = plan.stages(1)?;
    assert!(signed_mixers(entry.config(), |role| entry.role_quant(role)));
    assert!(!signed_mixers(exit.config(), |role| exit.role_quant(role)));
    Ok(())
}

// Below the general tiled crossover the fused pair is optional. Never make
// short contexts require a new operation just because the backend prefers it.
fn short_int8_ffn<B: InferenceOps>(backend: &B, weights: &ModelTypedWeights<B::Buffer>) -> bool {
    if !backend.prefers_short_int8_ffn()
        || weights.branches != Branches::Standard
        || weights.classes().is_some()
    {
        return false;
    }
    let ops = backend.capabilities().operations;
    ops.contains(Op::PackedSwigluPair)
        && ops.contains(Op::PackedLinear)
        && (0..weights.config().layers.len()).all(|index| {
            use LayerWeightRole::{FfnW1, FfnW2, FfnW3};
            [FfnW1, FfnW3, FfnW2]
                .into_iter()
                .all(|role| weights.role_quant(layer_role(index, role)) == WeightFormat::Int8V1)
        })
}

fn validate_kernels<B: InferenceOps>(
    backend: &B,
    weights: &ModelTypedWeights<B::Buffer>,
    causal_capacity: Option<u64>,
    packed: bool,
) -> Result<bool> {
    let kernels = Requirements {
        packed,
        caps: backend.capabilities(),
        config: weights.config(),
        operand: |role| weights.operand_format(role),
    };
    check_kernels(
        &kernels,
        weights.branches,
        weights.stage_start() == 0,
        weights.is_terminal().then(|| weights.output_role()),
        causal_capacity,
        |role| Ok(weights.prepared_head(backend, role)?.is_some()),
    )
}

impl ModelWeightPlan {
    /// Check the same canonical operands and operations before starting either upload.
    pub(crate) fn validate_stage_kernels<B: InferenceOps>(
        &self,
        backend: &B,
        capacity: u64,
    ) -> Result<()> {
        let range = self.stage_range();
        let kernels = Requirements {
            packed: false,
            caps: backend.capabilities(),
            config: self.config(),
            operand: |role| self.operand_format(role),
        };
        check_kernels(
            &kernels,
            self.branches,
            range.start == 0,
            (range.end == self.global_layers()).then_some(if self.config().tie_embedding {
                ModelWeightRole::TiedLmHead
            } else {
                ModelWeightRole::UntiedLmHead
            }),
            Some(capacity),
            |_| Ok(false),
        )?;
        Ok(())
    }
}

fn check_kernels(
    kernels: &Requirements<'_, impl Fn(ModelWeightRole) -> Result<WeightFormat>>,
    branches: Branches,
    entry: bool,
    output: Option<ModelWeightRole>,
    causal_capacity: Option<u64>,
    prepared: impl Fn(ModelWeightRole) -> Result<bool>,
) -> Result<bool> {
    let config = kernels.config;
    if config.is_composed()
        && (causal_capacity.is_none() || !matches!(branches, Branches::Standard))
    {
        return Err(ExecutorError::Unsupported(
            "composed blocks require standard causal execution",
        ));
    }
    if !kernels.caps.supports_nonblocking_completion {
        return Err(ExecutorError::Unsupported(
            "sequence execution needs nonblocking completion",
        ));
    }
    match branches {
        Branches::Append => {
            kernels.append(causal_capacity)?;
            return Ok(false);
        }
        Branches::Standard => {}
        Branches::Cross { kv_heads, .. } => {
            kernels.require(Op::CrossAttention)?;
            kernels.project(ModelWeightRole::MemoryProjection)?;
            if let Some(rows) = causal_capacity {
                kernels.cache(
                    Op::CrossAttention,
                    rows,
                    u64::from(kv_heads) * u64::from(config.head_dim),
                )?;
            }
            if kernels.packed {
                return Err(ExecutorError::Unsupported(
                    "cross attention requires F32 caches",
                ));
            }
        }
        Branches::Expanded { .. } => {
            for op in [Op::ScaledAdd, Op::CenteredGluConvolution, Op::AddBias] {
                kernels.require(op)?;
            }
        }
    }
    kernels.require(Op::RowRmsNorm)?;
    if output.is_some() {
        kernels.dense(ModelWeightRole::EmbeddingNorm)?;
    } else if config.norm_style == NormStyle::PreNorm {
        kernels.require(Op::Add)?;
    }
    if entry && config.vocab_size > 0 && !prepared(ModelWeightRole::TokenEmbedding)? {
        let format = (kernels.operand)(ModelWeightRole::TokenEmbedding)?;
        kernels.require(if format.is_packed() {
            Op::PackedGatherRows
        } else {
            Op::GatherRows
        })?;
    }
    if causal_capacity.is_none() {
        for op in [Op::Multiply, Op::GatherRows, Op::Linear, Op::RectCopy2d] {
            kernels.require(op)?;
        }
    } else if let Some(role) = output
        && config.num_labels.unwrap_or(config.vocab_size) > 0
    {
        kernels.require(Op::Copy)?;
        kernels.require(Op::RectCopy2d)?;
        if config.vocab_size > 0 {
            kernels.require(Op::GatherColumns)?;
        }
        if config.num_labels.is_none() {
            if config.vocab_size > 1 << 24 {
                return Err(ExecutorError::Unsupported(
                    "vocabulary exceeds exact device argmax range",
                ));
            }
            kernels.require(Op::Argmax)?;
        }
        if !prepared(role)? {
            kernels.project(role)?;
        }
    }
    let mut routed = false;
    for (index, block) in config.blocks().enumerate() {
        kernels.layer(index, block, causal_capacity)?;
        routed |= matches!(block.ffn, FeedForward::RoutedShared(_));
    }
    Ok(routed)
}

struct Requirements<'a, F> {
    packed: bool,
    caps: BackendCapabilities,
    config: &'a SequenceModelConfig,
    operand: F,
}

impl<F: Fn(ModelWeightRole) -> Result<WeightFormat>> Requirements<'_, F> {
    fn dense(&self, role: ModelWeightRole) -> Result<()> {
        if (self.operand)(role)? != WeightFormat::Dense {
            return Err(ExecutorError::InvalidLayout(
                "dense buffer requested for a packed role",
            ));
        }
        Ok(())
    }

    fn require(&self, op: Op) -> Result<()> {
        self.caps.validate(DType::F32, op, 2, 0, 0)
    }

    fn cache(&self, op: Op, rows: u64, width: u64) -> Result<()> {
        let elements = rows
            .checked_mul(width)
            .ok_or(ExecutorError::Overflow("cache element count overflows u64"))?;
        let bytes = elements
            .checked_mul(4)
            .ok_or(ExecutorError::Overflow("cache size overflows u64"))?;
        self.caps.validate(DType::F32, op, 2, elements, bytes)
    }

    fn project(&self, role: ModelWeightRole) -> Result<()> {
        self.projection((self.operand)(role)?)
    }

    fn projection(&self, format: WeightFormat) -> Result<()> {
        self.require(if format.is_packed() {
            Op::PackedLinear
        } else {
            Op::Linear
        })
    }

    fn pair(&self, left: ModelWeightRole, right: ModelWeightRole) -> Result<bool> {
        let left = (self.operand)(left)?;
        let right = (self.operand)(right)?;
        if left.is_packed() && left == right {
            self.require(Op::PackedLinearPair)?;
            Ok(true)
        } else {
            self.projection(left)?;
            self.projection(right)?;
            Ok(false)
        }
    }

    fn append(&self, capacity: Option<u64>) -> Result<()> {
        let rows = capacity.ok_or(ExecutorError::Unsupported(
            "full-block attention requires cached execution",
        ))?;
        // The validated inventory binds only dense operands for this branch.
        for op in [
            Op::LayerNorm,
            Op::Linear,
            Op::AddBias,
            Op::Add,
            Op::Gelu,
            Op::CrossAttention,
        ] {
            self.require(op)?;
        }
        self.cache(
            Op::RectCopy2d,
            rows,
            u64::from(self.config.key_value_heads) * u64::from(self.config.head_dim),
        )
    }

    fn delta(&self, index: usize, spec: DeltaSpec) -> Result<()> {
        use LayerWeightRole as Role;
        let role = |role| layer_role(index, role);
        let [history, matrix] = super::storage::delta_shapes(spec)?;
        self.cache(Op::CausalDepthwiseSilu, history.dim(0)?, history.dim(1)?)?;
        self.cache(Op::GatedDelta, matrix.dim(0)?, matrix.dim(1)?)?;
        self.require(Op::SwiGlu)?;
        for control in [
            Role::DeltaConv,
            Role::DeltaNorm,
            Role::DeltaLogRate,
            Role::DeltaStepBias,
        ] {
            self.dense(role(control))?;
        }
        self.project(role(Role::DeltaQkv))?;
        self.project(role(Role::DeltaGate))?;
        self.pair(role(Role::DeltaStep), role(Role::DeltaMix))?;
        self.project(role(Role::DeltaOut))
    }

    fn routed(&self, index: usize) -> Result<()> {
        use LayerWeightRole as Role;
        for op in [
            Op::Linear,
            Op::SoftmaxTopk,
            Op::IndexedLinear,
            Op::WeightedRows,
            Op::SwiGlu,
            Op::SigmoidGateHeads,
            Op::Add,
        ] {
            self.require(op)?;
        }
        for control in [Role::Router, Role::SharedGate] {
            self.dense(layer_role(index, control))?;
        }
        for bank in [Role::ExpertsW1, Role::ExpertsW3, Role::ExpertsW2] {
            let role = layer_role(index, bank);
            if !matches!(
                (self.operand)(role)?,
                WeightFormat::Dense | WeightFormat::Nf4V1
            ) {
                return Err(ExecutorError::Unsupported(
                    "unsupported indexed bank format",
                ));
            }
        }
        Ok(())
    }

    fn layer(&self, index: usize, block: BlockSpec, capacity: Option<u64>) -> Result<()> {
        use LayerWeightRole as Role;
        let role = |role| layer_role(index, role);
        let config = self.config;
        self.dense(role(Role::OperatorNorm))?;
        self.dense(role(Role::FfnNorm))?;
        match config.norm_style {
            NormStyle::PreNorm => self.require(Op::AddRowRmsNorm)?,
            NormStyle::SandwichNorm => {
                self.require(Op::RmsNormAdd)?;
                self.dense(role(Role::PostOperatorNorm))?;
                self.dense(role(Role::PostFfnNorm))?;
            }
        }
        match block.mixer {
            Mixer::GatedDelta(spec) => self.delta(index, spec)?,
            Mixer::ShortConv => {
                self.require(Op::GatedShortConvolution)?;
                self.dense(role(Role::ConvKernel))?;
                self.project(role(Role::ConvInProjection))?;
                self.project(role(Role::ConvOutProjection))?;
                if capacity.is_some() {
                    self.cache(
                        Op::Copy,
                        u64::from(config.conv_width.unwrap_or_default().saturating_sub(1)),
                        u64::from(config.hidden_size),
                    )?;
                }
            }
            Mixer::Full { gate, basis } | Mixer::Sliding { gate, basis } => {
                if !self.packed {
                    self.require(Op::GroupedQueryAttention)?;
                }
                if let Some(cap) = capacity
                    && !self.packed
                {
                    let rows = if block.mixer.is_sliding() {
                        cap.min(u64::from(config.sliding_window.unwrap_or_default()))
                    } else {
                        cap
                    };
                    self.cache(
                        Op::RectCopy2d,
                        rows,
                        u64::from(config.key_value_heads) * u64::from(config.head_dim),
                    )?;
                }
                self.require(match basis {
                    RotaryBasis::Prefix => Op::PrefixRotary,
                    RotaryBasis::Head if config.qk_norm => Op::QkNormRope,
                    RotaryBasis::Head => Op::Rotary,
                })?;
                if config.qk_norm {
                    self.dense(role(Role::QueryNorm))?;
                    self.dense(role(Role::KeyNorm))?;
                }
                if gate != Gate::None {
                    self.require(Op::SigmoidGateHeads)?;
                    self.project(role(Role::AttentionGate))?;
                }
                self.project(role(Role::QueryProjection))?;
                self.pair(role(Role::KeyProjection), role(Role::ValueProjection))?;
                self.project(role(Role::OutputProjection))?;
            }
        }
        if matches!(block.ffn, FeedForward::RoutedShared(_)) {
            self.routed(index)?;
        }
        let packed_pair = self.pair(role(Role::FfnW1), role(Role::FfnW3))?;
        if (self.operand)(role(Role::FfnW2))? == WeightFormat::Dense {
            self.require(Op::SwiGlu)?;
            self.require(Op::Linear)?;
        } else {
            self.require(Op::PackedSwigluLinear)?;
            if packed_pair
                && capacity.is_none_or(|rows| rows >= super::execution::PACKED_PREFILL_ROWS)
            {
                self.require(Op::PackedSwigluPair)?;
                self.require(Op::PackedLinear)?;
            }
        }
        Ok(())
    }
}

struct Lut2Storage<Buffer> {
    bytes: u64,
    codes: HashMap<ModelWeightRole, Buffer>,
    skipped_roles: Vec<ModelWeightRole>,
}

/// Only optional admission pressure may fall back to canonical streams.
fn try_repack<B: InferenceOps>(
    backend: &mut B,
    weights: &ModelTypedWeights<B::Buffer>,
    role: ModelWeightRole,
) -> Result<Option<B::Buffer>> {
    let ResolvedWeight::Packed { codes, .. } = weights.resolve(role)? else {
        return Err(ExecutorError::InvalidDType(
            "ternary LUT2 role requires packed streams",
        ));
    };
    match backend.repack_ternary_lut2(codes) {
        Ok(repacked) => Ok(Some(repacked)),
        Err(ExecutorError::ResourceLimit(_)) => Ok(None),
        Err(error) => Err(error),
    }
}

fn repack_lut2<B: InferenceOps>(
    backend: &mut B,
    weights: &ModelTypedWeights<B::Buffer>,
    retirement: &B::FenceRetirement,
    options: SequenceExecutionOptions,
) -> Result<Lut2Storage<B::Buffer>> {
    // Every validated FFN matrix has hidden * intermediate weights, four ternary codes per byte.
    let code_bytes = u64::from(weights.config().hidden_size)
        .checked_mul(u64::from(weights.config().effective_intermediate_size))
        .ok_or(ExecutorError::Overflow("LUT2 code extent overflows u64"))?
        / 4;
    let pair_bytes = code_bytes
        .checked_mul(2)
        .ok_or(ExecutorError::Overflow("LUT2 pair extent overflows u64"))?;
    let supported = backend.supports_ternary_lut2();
    let mut remaining = options.max_lut2_bytes;
    let mut codes = HashMap::new();
    let mut skipped_roles = Vec::new();
    let mut attempted = false;
    let mut discarded = Vec::new();
    let result = (|| -> Result<()> {
        for index in 0..weights.config().layers.len() {
            // A limited budget can fund a useful down projection before the two-stream producer.
            let down_role = layer_role(index, LayerWeightRole::FfnW2);
            if weights.role_quant(down_role) == WeightFormat::TernaryV1 {
                if supported
                    && options.lut2_mode != SequenceLut2Mode::Off
                    && code_bytes <= remaining
                {
                    attempted = true;
                    if let Some(repacked) = try_repack(backend, weights, down_role)? {
                        remaining -= code_bytes;
                        codes.insert(down_role, repacked);
                    } else {
                        skipped_roles.push(down_role);
                    }
                } else {
                    skipped_roles.push(down_role);
                }
            }
        }
        for index in 0..weights.config().layers.len() {
            let gate_role = layer_role(index, LayerWeightRole::FfnW1);
            let up_role = layer_role(index, LayerWeightRole::FfnW3);
            let gate_ternary = weights.role_quant(gate_role) == WeightFormat::TernaryV1;
            let up_ternary = weights.role_quant(up_role) == WeightFormat::TernaryV1;
            if !supported
                || options.lut2_mode != SequenceLut2Mode::Auto
                || !gate_ternary
                || !up_ternary
                || pair_bytes > remaining
            {
                if gate_ternary {
                    skipped_roles.push(gate_role);
                }
                if up_ternary {
                    skipped_roles.push(up_role);
                }
                continue;
            }
            attempted = true;
            let Some(gate) = try_repack(backend, weights, gate_role)? else {
                skipped_roles.extend([gate_role, up_role]);
                continue;
            };
            match try_repack(backend, weights, up_role) {
                Ok(Some(up)) => {
                    remaining -= pair_bytes;
                    codes.insert(gate_role, gate);
                    codes.insert(up_role, up);
                }
                Ok(None) => {
                    // A single producer has no consumer; retire it with the attempted repack.
                    discarded.push(gate);
                    skipped_roles.extend([gate_role, up_role]);
                }
                Err(error) => {
                    discarded.push(gate);
                    return Err(error);
                }
            }
        }
        Ok(())
    })();
    if attempted {
        if result.is_err() {
            discarded.extend(codes.drain().map(|(_, buffer)| buffer));
        }
        // Fence every attempted repack, including an optional allocation that was rejected.
        // The backend owns queued inputs; retirement advances completion without blocking the host.
        let fence = backend.fence()?;
        if let Err(rejected) = retirement.retire(fence, discarded) {
            let cause = rejected.cause().clone();
            retirement.quarantine_rejected(rejected);
            return Err(cause);
        }
    }
    result?;
    Ok(Lut2Storage {
        bytes: options.max_lut2_bytes - remaining,
        codes,
        skipped_roles,
    })
}
