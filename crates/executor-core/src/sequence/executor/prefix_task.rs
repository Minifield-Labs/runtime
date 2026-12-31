//! Shared staged submission and causal prefix publication.

use crate::sequence::Mixer;
use minifield_engine_api::{AllocationClass, GreedyDecision, Shape};

use super::{
    CompletionPoll, DeltaCache, ExecutorError, FenceRetirement, InferenceCompletion, InferenceOps,
    LayerCache, ModelContext, PrefixStorage, Rc, Result, SequencePrefix, Tensor, TokenId, TokenIds,
    allocate_branch_storage, allocate_empty, append_tokens, bitplane::TokenOutput,
    copy_convolution, publish, scratch::Scratch,
};

pub(super) const INVALID_SAMPLE: ExecutorError =
    ExecutorError::BackendFailure("invalid greedy sample or non-finite logits");

enum Phase<B: InferenceOps> {
    New,
    Staged,
    Recording,
    Fence(B::Fence),
    Readback(B::Readback),
    Terminal,
}

pub(super) enum Boundary {
    Start,
    Record,
    Fenced,
    Data(Vec<f32>),
    Pending,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CopyState {
    Cache,
    Argmax,
    Resample,
}

pub(super) enum Prior<'a, B: InferenceOps> {
    Prefix(&'a PrefixStorage<B>),
    Previous(&'a [Option<Rc<DeltaCache<B>>>]),
}

impl<B: InferenceOps> Copy for Prior<'_, B> {}

impl<B: InferenceOps> Clone for Prior<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, B: InferenceOps> Prior<'a, B> {
    pub(super) fn delta(self, index: usize) -> Result<&'a DeltaCache<B>> {
        match self {
            Self::Prefix(storage) => match storage.layers.get(index) {
                Some(LayerCache::Delta(cache)) => Some(cache.as_ref()),
                _ => None,
            },
            Self::Previous(layers) => layers.get(index).and_then(Option::as_deref),
        }
        .ok_or(ExecutorError::InvalidShape("missing prior delta state"))
    }
}

pub(super) struct CausalState<'a, B: InferenceOps> {
    pub(super) state: &'a mut PrefixStorage<B>,
    pub(super) prior: Option<Prior<'a, B>>,
    pub(super) fault: Option<&'a mut B::Buffer>,
}

impl<'a, B: InferenceOps> CausalState<'a, B> {
    pub(super) fn new(
        state: &'a mut PrefixStorage<B>,
        source: Option<&'a SequencePrefix<B>>,
        composition: Option<&'a mut Composition<B>>,
    ) -> Self {
        let mut prior = source.map(|prefix| Prior::Prefix(&prefix.storage));
        let mut fault = None;
        if let Some(composition) = composition {
            if !composition.previous.is_empty() {
                prior = Some(Prior::Previous(&composition.previous));
            }
            if let RouteCheck::Recording(buffer) = &mut composition.routes {
                fault = Some(buffer);
            }
        }
        Self {
            state,
            prior,
            fault,
        }
    }
}

enum RouteCheck<B: InferenceOps> {
    NotNeeded,
    Recording(B::Buffer),
    Reading {
        readback: B::Readback,
        _fault: B::Buffer,
    },
    Verified,
    Failed,
}

pub(super) struct Composition<B: InferenceOps> {
    epoch: Rc<()>,
    routes: RouteCheck<B>,
    previous: Vec<Option<Rc<DeltaCache<B>>>>,
}

impl<B: InferenceOps> Composition<B> {
    fn validate_epoch(&self, context: &ModelContext<B>) -> Result<()> {
        if !Rc::ptr_eq(&self.epoch, &context.policy_epoch.borrow()) {
            return Err(ExecutorError::InvalidArgument(
                "sequence policy changed during submission",
            ));
        }
        Ok(())
    }

    // Known-token appends record one row per poll. Alternate two private
    // destinations in stream order; the published source is never writable.
    fn rotate(
        &mut self,
        context: &ModelContext<B>,
        backend: &mut B,
        state: &mut PrefixStorage<B>,
    ) -> Result<()> {
        if self.previous.is_empty() {
            if !state
                .layers
                .iter()
                .any(|layer| matches!(layer, LayerCache::Delta(_)))
            {
                return Ok(());
            }
            self.previous
                .try_reserve_exact(state.layers.len())
                .map_err(|_| ExecutorError::ResourceLimit("delta staging allocation failed"))?;
            for block in context.config().blocks() {
                self.previous.push(match block.mixer {
                    Mixer::GatedDelta(spec) => Some(super::storage::allocate_delta(backend, spec)?),
                    _ => None,
                });
            }
        }
        for (layer, prior) in state.layers.iter_mut().zip(&mut self.previous) {
            if let (LayerCache::Delta(next), Some(previous)) = (layer, prior) {
                std::mem::swap(next, previous);
            }
        }
        Ok(())
    }
}

/// The same ownership boundary serves token, continuous and segmented passes.
/// Source and destination are installed before the first queued copy. Recording
/// errors, cancellation and drop all go through the same retirement machinery.
pub(super) struct Submission<B: InferenceOps> {
    pub(super) context: Rc<ModelContext<B>>,
    phase: Phase<B>,
    pub(super) source: Option<SequencePrefix<B>>,
    pub(super) staged: Option<PrefixStorage<B>>,
    pub(super) scratch: Scratch<B::Buffer>,
    pub(super) composition: Option<Box<Composition<B>>>,
    consumed_sample: Option<Tensor<B>>,
    // Batch members have no independent fence. The lead owns all retirement.
    pub(super) members: Vec<Self>,
}

impl<B: InferenceOps> Submission<B> {
    pub(super) fn new(context: Rc<ModelContext<B>>, source: Option<SequencePrefix<B>>) -> Self {
        Self {
            context,
            source,
            phase: Phase::New,
            staged: None,
            scratch: Scratch::default(),
            composition: None,
            consumed_sample: None,
            members: Vec::new(),
        }
    }

    pub(super) fn prepare(&mut self, copy: CopyState, rows: u64) -> Result<()> {
        self.reserve(copy, rows)?;
        if copy != CopyState::Resample && self.needs_copy() {
            self.recording();
            self.copy_cache()?;
        }
        Ok(())
    }

    pub(super) fn reserve(&mut self, copy: CopyState, rows: u64) -> Result<()> {
        self.context.validate_backend()?;
        if self.context.retirement.has_unresolved()
            || !self.context.abandoned_prefixes.borrow().is_empty()
            || !self.context.abandoned_shared.borrow().is_empty()
            || !self.context.retired_kv.borrow().is_empty()
            || !self.context.trims.borrow().is_empty()
        {
            self.context.poll_retired()?;
        }
        self.phase = Phase::Staged;
        if self.context.composed && rows != 0 {
            let routes = if self.context.routed {
                RouteCheck::Recording(
                    self.context
                        .borrow_backend()?
                        .allocate_f32_classified(Shape::new(&[1])?, AllocationClass::Scratch)?,
                )
            } else {
                RouteCheck::NotNeeded
            };
            self.composition = Some(Box::new(Composition {
                epoch: Rc::clone(&self.context.policy_epoch.borrow()),
                routes,
                previous: Vec::new(),
            }));
        }
        let Some(mut source) = self.source.take() else {
            self.staged = Some(allocate_empty(
                &self.context,
                &mut *self.context.borrow_backend()?,
                rows,
            )?);
            return Ok(());
        };
        self.context.validate_prefix(&source)?;
        if copy == CopyState::Argmax
            && rows == 1
            && source.storage.layers.iter().all(|layer| match layer {
                LayerCache::Conv { history } => Rc::strong_count(history) == 1,
                LayerCache::Delta(_) => false,
                LayerCache::Attention { .. } => true,
                LayerCache::Packed(layer) => layer.exclusive_append(),
            })
        {
            // The owned greedy path alone may reuse storage, and only if no
            // snapshot, sibling task or other view can observe those writes.
            match Rc::try_unwrap(source.storage) {
                Ok(mut state) => {
                    if self.context.kv.precision == crate::KvPrecision::Int8G64 {
                        let backend = self.context.borrow_backend()?;
                        let mut groups = super::kv::Groups::new();
                        for (layer, &kind) in
                            state.layers.iter_mut().zip(&self.context.config().layers)
                        {
                            if let LayerCache::Packed(prior) = layer {
                                *prior = groups.stage_exclusive(
                                    &self.context,
                                    &*backend,
                                    kind,
                                    prior,
                                )?;
                            }
                        }
                    }
                    state.next_logits.discard_shared();
                    self.staged = Some(state);
                    return Ok(());
                }
                Err(shared) => source.storage = shared,
            }
        }
        let mut backend = self.context.borrow_backend()?;
        let staged = allocate_branch_storage(
            &self.context,
            &mut *backend,
            &source.storage,
            rows,
            copy == CopyState::Resample,
        )?;
        self.source = Some(source);
        self.staged = Some(staged);
        Ok(())
    }

    fn needs_copy(&self) -> bool {
        self.source.is_some()
            && (self.context.kv.precision == crate::KvPrecision::Int8G64
                || self
                    .context
                    .config()
                    .conv_width
                    .is_some_and(|width| width > 1))
    }

    pub(super) fn copy_cache(&mut self) -> Result<()> {
        if self.needs_copy() {
            let original = self
                .source
                .as_ref()
                .ok_or(ExecutorError::CompletionConsumed)?;
            let destination = self
                .staged
                .as_mut()
                .ok_or(ExecutorError::CompletionConsumed)?;
            copy_convolution(
                &*self.context.borrow_backend()?,
                &original.storage,
                destination,
            )?;
        }
        Ok(())
    }

    pub(super) fn recording(&mut self) {
        self.phase = Phase::Recording;
    }

    pub(super) fn choice_completed(&mut self) {
        self.phase = Phase::Staged;
    }

    pub(super) fn quarantine_recording(&mut self) {
        if matches!(self.phase, Phase::Recording) {
            self.quarantine();
        }
    }

    // The final fence must release its completion slot before the sticky
    // flag is read. Hold back Fenced until normal readout can use that slot.
    fn final_boundary(&mut self) -> Result<Boundary> {
        let Some(composition) = &mut self.composition else {
            // An empty masked append only resamples a confirmed boundary.
            return Ok(Boundary::Fenced);
        };
        let RouteCheck::Recording(buffer) =
            std::mem::replace(&mut composition.routes, RouteCheck::Failed)
        else {
            return Err(ExecutorError::BackendFailure("missing routing status"));
        };
        let readback = self.context.borrow_backend()?.read_f32_async(&buffer)?;
        composition.routes = RouteCheck::Reading {
            readback,
            _fault: buffer,
        };
        Ok(Boundary::Pending)
    }

    pub(super) fn submit(&mut self) -> Result<()> {
        let result = self
            .context
            .validate_backend()
            .and_then(|()| self.context.borrow_backend()?.fence());
        match result {
            Ok(fence) => {
                self.phase = Phase::Fence(fence);
                Ok(())
            }
            Err(error) => {
                self.quarantine();
                Err(error)
            }
        }
    }

    pub(super) fn reading(&self) -> bool {
        matches!(self.phase, Phase::Readback(_))
    }

    pub(super) fn read(&mut self, readback: B::Readback) {
        self.phase = Phase::Readback(readback);
    }

    pub(super) fn poll(&mut self) -> Result<Boundary> {
        self.poll_slice(true)
    }

    pub(super) fn poll_slice(&mut self, last: bool) -> Result<Boundary> {
        if let Some(composition) = &mut self.composition {
            composition.validate_epoch(&self.context)?;
            if let RouteCheck::Reading { readback, .. } = &mut composition.routes {
                let CompletionPoll::Ready(result) = readback.poll_step() else {
                    return Ok(Boundary::Pending);
                };
                composition.routes = RouteCheck::Failed;
                if !matches!(result?.as_slice(), [0.0]) {
                    return Err(ExecutorError::BackendFailure("invalid expert routing"));
                }
                self.context.validate_backend()?;
                composition.routes = RouteCheck::Verified;
                return Ok(Boundary::Fenced);
            }
        }
        match &mut self.phase {
            Phase::New => Ok(Boundary::Start),
            Phase::Staged | Phase::Recording => Ok(Boundary::Record),
            Phase::Fence(fence) => match fence.poll_step() {
                CompletionPoll::Pending => Ok(Boundary::Pending),
                CompletionPoll::Ready(result) => {
                    // A terminal completion (including a device error) confirms
                    // retirement. Never submit another fence until this point.
                    self.phase = Phase::Staged;
                    result?;
                    self.context.validate_backend()?;
                    if last && self.context.routed {
                        self.final_boundary()
                    } else {
                        Ok(Boundary::Fenced)
                    }
                }
            },
            Phase::Readback(readback) => match readback.poll_step() {
                CompletionPoll::Pending => Ok(Boundary::Pending),
                CompletionPoll::Ready(result) => {
                    self.phase = Phase::Staged;
                    let values = result?;
                    self.context.validate_backend()?;
                    Ok(Boundary::Data(values))
                }
            },
            Phase::Terminal => Err(ExecutorError::CompletionConsumed),
        }
    }

    pub(super) fn validate_output(&self) -> Result<()> {
        if let Some(composition) = &self.composition {
            composition.validate_epoch(&self.context)?;
            if !matches!(
                composition.routes,
                RouteCheck::NotNeeded | RouteCheck::Verified
            ) {
                return Err(ExecutorError::BackendFailure("unverified expert routing"));
            }
        }
        Ok(())
    }

    pub(super) fn publish(&mut self) -> Result<SequencePrefix<B>> {
        self.validate_output()?;
        let staged = self
            .staged
            .take()
            .ok_or(ExecutorError::CompletionConsumed)?;
        publish(&self.context, staged)
    }

    fn buffers(&mut self, fenced: bool) -> Vec<B::Buffer> {
        let mut buffers = std::mem::take(&mut self.scratch).into_buffers();
        for member in &mut self.members {
            buffers.extend(member.buffers(fenced));
        }
        if let Some(staged) = self.staged.take() {
            let retained = if fenced {
                &self.context.abandoned_shared
            } else {
                &self.context.unfenced_shared
            };
            let mut retained = retained.borrow_mut();
            buffers.extend(staged.into_buffers(&self.context, &mut retained));
            if let Some(composition) = self.composition.take() {
                for cache in composition.previous.into_iter().flatten() {
                    retained.retire_delta(cache, &mut buffers);
                }
                if let RouteCheck::Recording(buffer) = composition.routes {
                    buffers.push(buffer);
                }
            }
        }
        if let Some(sample) = self.consumed_sample.take() {
            buffers.push(sample.buffer);
        }
        buffers
    }

    fn sources(&mut self) -> Vec<SequencePrefix<B>> {
        self.source
            .take()
            .into_iter()
            .chain(
                self.members
                    .iter_mut()
                    .filter_map(|member| member.source.take()),
            )
            .collect()
    }

    fn quarantine(&mut self) {
        let buffers = self.buffers(false);
        let sources = self.sources();
        self.context.quarantine_unfenced(buffers, sources);
        self.phase = Phase::Terminal;
    }

    fn retire(&mut self, fence: B::Fence) -> Result<()> {
        let buffers = self.buffers(true);
        let sources = self.sources();
        self.context.retire(fence, buffers, sources)
    }

    fn discard(&mut self) {
        if matches!(self.phase, Phase::Recording) {
            // Failed submission quarantines the entire unconfirmed payload.
            let _ = self.submit();
        }
        if let Phase::Fence(fence) = std::mem::replace(&mut self.phase, Phase::Terminal) {
            let _ = self.retire(fence);
        }
        // Readbacks retain their own source and staging storage. The encoder
        // work that produced those sources was already confirmed by a fence.
        self.staged = None;
        self.source = None;
        self.consumed_sample = None;
        self.composition = None;
        self.scratch.clear();
        self.members.clear();
    }

    pub(super) fn finish<T>(&mut self, result: Result<T>) -> CompletionPoll<T> {
        self.discard();
        CompletionPoll::Ready(result)
    }

    pub(super) fn cancel(&mut self) -> Result<()> {
        if matches!(self.phase, Phase::Recording) {
            self.submit()?;
        }
        let result = match std::mem::replace(&mut self.phase, Phase::Terminal) {
            Phase::New | Phase::Staged => {
                if let Some(composition) = &mut self.composition
                    && let RouteCheck::Reading { readback, .. } = &mut composition.routes
                {
                    match readback.cancel() {
                        Err(ExecutorError::Unsupported(_)) => Ok(()),
                        result => result,
                    }
                } else {
                    Ok(())
                }
            }
            // Irrevocable work need not stop to abandon its unpublished result.
            // Fences need explicit retirement; readbacks retain their own storage.
            Phase::Fence(mut fence) => match fence.cancel() {
                Ok(()) => Ok(()),
                Err(ExecutorError::Unsupported(_)) => self.retire(fence),
                Err(error) => self.retire(fence).and(Err(error)),
            },
            Phase::Readback(mut readback) => match readback.cancel() {
                Err(ExecutorError::Unsupported(_)) => Ok(()),
                result => result,
            },
            Phase::Recording | Phase::Terminal => Err(ExecutorError::CompletionConsumed),
        };
        self.discard();
        result
    }
}

impl<B: InferenceOps> ModelContext<B> {
    pub(super) fn retire(
        &self,
        fence: B::Fence,
        buffers: Vec<B::Buffer>,
        sources: Vec<SequencePrefix<B>>,
    ) -> Result<()> {
        self.abandoned_prefixes.borrow_mut().extend(sources);
        if let Err(rejected) = self.retirement.retire(fence, buffers) {
            let cause = rejected.cause().clone();
            self.retirement.quarantine_rejected(rejected);
            return Err(cause);
        }
        Ok(())
    }
}

impl<B: InferenceOps> Drop for Submission<B> {
    fn drop(&mut self) {
        self.discard();
    }
}

enum Action {
    Prefill(Vec<TokenId>),
    Base(Vec<TokenId>),
    Append(Vec<TokenId>),
    Argmax,
    Fork,
    Finished,
}

/// Nonblocking bulk prefill, one-model-token-per-step append, or immutable fork.
pub struct PrefixTask<B: InferenceOps> {
    submission: Submission<B>,
    action: Action,
    mask: Option<Rc<[u64]>>,
    next_token: usize,
}

impl<B: InferenceOps> PrefixTask<B> {
    fn new(
        context: Rc<ModelContext<B>>,
        source: Option<SequencePrefix<B>>,
        action: Action,
    ) -> Self {
        Self {
            submission: Submission::new(context, source),
            action,
            mask: None,
            next_token: 0,
        }
    }

    pub(super) fn prefill(context: Rc<ModelContext<B>>, tokens: Vec<TokenId>) -> Self {
        Self::new(context, None, Action::Prefill(tokens))
    }
    pub(super) fn prefill_masked(
        context: Rc<ModelContext<B>>,
        tokens: Vec<TokenId>,
        mask: Rc<[u64]>,
    ) -> Self {
        Self {
            mask: Some(mask),
            ..Self::prefill(context, tokens)
        }
    }
    pub(super) fn base_prefill(context: Rc<ModelContext<B>>, tokens: Vec<TokenId>) -> Self {
        Self::new(context, None, Action::Base(tokens))
    }
    pub(super) fn append(
        context: Rc<ModelContext<B>>,
        source: SequencePrefix<B>,
        tokens: Vec<TokenId>,
    ) -> Self {
        Self::new(context, Some(source), Action::Append(tokens))
    }
    pub(super) fn append_masked(
        context: Rc<ModelContext<B>>,
        source: SequencePrefix<B>,
        tokens: Vec<TokenId>,
        mask: Rc<[u64]>,
    ) -> Self {
        Self {
            mask: Some(mask),
            ..Self::append(context, source, tokens)
        }
    }
    pub(super) fn append_argmax(context: Rc<ModelContext<B>>, source: SequencePrefix<B>) -> Self {
        Self::new(context, Some(source), Action::Argmax)
    }
    pub(super) fn append_argmax_masked(
        context: Rc<ModelContext<B>>,
        source: SequencePrefix<B>,
        mask: Rc<[u64]>,
    ) -> Self {
        Self {
            mask: Some(mask),
            ..Self::append_argmax(context, source)
        }
    }
    pub(super) fn fork(context: Rc<ModelContext<B>>, source: SequencePrefix<B>) -> Self {
        Self::new(context, Some(source), Action::Fork)
    }

    fn start(&mut self) -> Result<Option<SequencePrefix<B>>> {
        let task = &mut self.submission;
        if matches!(self.action, Action::Fork)
            || matches!(&self.action, Action::Append(tokens) if tokens.is_empty() && self.mask.is_none())
        {
            let prefix = task
                .source
                .take()
                .ok_or(ExecutorError::CompletionConsumed)?;
            task.context.validate_prefix(&prefix)?;
            return Ok(Some(prefix));
        }
        let copy = match &self.action {
            Action::Finished => return Err(ExecutorError::CompletionConsumed),
            Action::Argmax => CopyState::Argmax,
            Action::Append(tokens) if tokens.is_empty() => CopyState::Resample,
            _ => CopyState::Cache,
        };
        match &self.action {
            Action::Prefill(tokens) | Action::Base(tokens) if !tokens.is_empty() => {
                task.context
                    .validate_rows(tokens.len() as u64, Some(0), false)?;
            }
            Action::Append(tokens) if tokens.is_empty() => {}
            Action::Append(_) | Action::Argmax => {
                let source = task
                    .source
                    .as_ref()
                    .ok_or(ExecutorError::CompletionConsumed)?;
                let offset = if let Action::Append(tokens) = &self.action {
                    tokens.len() as u64 - 1
                } else {
                    0
                };
                let base = task
                    .context
                    .checked_length(source.logical_length(), offset)?;
                task.context.validate_rows(1, Some(base), false)?;
                let end = task.context.checked_length(base, 1)?;
                task.scratch.attention_rows = task.context.attention_rows(end, 1);
            }
            _ => {}
        }
        let rows = match &self.action {
            Action::Append(tokens) | Action::Prefill(tokens) | Action::Base(tokens) => {
                tokens.len() as u64
            }
            Action::Argmax => 1,
            Action::Fork | Action::Finished => 0,
        };
        task.prepare(copy, rows)?;
        if matches!(&self.action, Action::Prefill(tokens) if tokens.is_empty()) {
            return task.publish().map(Some);
        }
        Ok(None)
    }

    fn record(&mut self) -> Result<()> {
        let task = &mut self.submission;
        task.context.validate_backend()?;
        task.recording();
        let mut backend = task.context.borrow_backend()?;
        let state = task
            .staged
            .as_mut()
            .ok_or(ExecutorError::CompletionConsumed)?;
        if self.next_token != 0
            && let Some(composition) = &mut task.composition
        {
            composition.rotate(&task.context, &mut *backend, state)?;
        }
        let mut last = true;
        let scored = !matches!(self.action, Action::Base(_));
        let greedy;
        let (tokens, ids) = match &self.action {
            Action::Prefill(tokens) | Action::Base(tokens) => {
                (tokens.as_slice(), TokenIds::Host(tokens))
            }
            Action::Append(tokens) => {
                let end = tokens.len().min(self.next_token + 1);
                let one = &tokens[self.next_token..end];
                self.next_token = end;
                last = self.next_token == tokens.len();
                (one, TokenIds::Host(one))
            }
            Action::Argmax => {
                if task.source.is_none() && self.mask.is_none() && !state.continuous {
                    match super::greedy::try_step(
                        &task.context,
                        &mut *backend,
                        state,
                        &mut task.scratch,
                    )? {
                        GreedyDecision::Rejected(error) => {
                            // Exclusive prepare didn't copy anything and the
                            // backend never enqueued work. A retirement fence
                            // could itself fail the same admission limit.
                            task.phase = Phase::Staged;
                            return Err(error);
                        }
                        GreedyDecision::Declined => {}
                        GreedyDecision::Recorded | GreedyDecision::Replayed => {
                            drop(backend);
                            return task.submit();
                        }
                    }
                }
                let (token, sample) = if let Some(source) = &task.source {
                    (source.storage.sampled_id, source.storage.sampled.as_ref())
                } else {
                    task.consumed_sample = state.sampled.take();
                    (state.sampled_id.take(), task.consumed_sample.as_ref())
                };
                greedy = token.ok_or(ExecutorError::InvalidArgument("missing greedy token"))?;
                let sample =
                    sample.ok_or(ExecutorError::InvalidArgument("missing device sample"))?;
                (
                    std::slice::from_ref(&greedy),
                    TokenIds::Device(&sample.buffer),
                )
            }
            Action::Fork | Action::Finished => return Err(ExecutorError::CompletionConsumed),
        };
        if !tokens.is_empty() {
            let output = if !scored || (!last && task.context.weights.has_prepared_head()) {
                TokenOutput::Cache
            } else {
                TokenOutput::Greedy
            };
            append_tokens(
                &task.context,
                &mut *backend,
                CausalState::new(state, task.source.as_ref(), task.composition.as_deref_mut()),
                tokens,
                ids,
                output,
                &mut task.scratch,
            )?;
        }
        if last && scored {
            task.context
                .sample(&mut *backend, state, self.mask.as_deref())?;
        }
        drop(backend);
        if last {
            task.submit()?;
        }
        Ok(())
    }

    fn advance(&mut self) -> Result<Option<SequencePrefix<B>>> {
        match self.submission.poll()? {
            Boundary::Start => return self.start(),
            Boundary::Record => self.record()?,
            Boundary::Fenced => {
                let task = &mut self.submission;
                if matches!(self.action, Action::Base(_)) {
                    return task.publish().map(Some);
                }
                let sampled = task
                    .staged
                    .as_ref()
                    .and_then(|s| s.sampled.as_ref())
                    .ok_or(ExecutorError::BackendFailure("missing greedy sample"))?;
                let readback = task
                    .context
                    .borrow_backend()?
                    .read_f32_async(&sampled.buffer)?;
                task.read(readback);
            }
            Boundary::Data(values) => {
                let [sample] = values.as_slice() else {
                    return Err(ExecutorError::BackendFailure(
                        "greedy-sample readback returned the wrong value count",
                    ));
                };
                if !sample.is_finite() || *sample < 0.0 || sample.fract() != 0.0 {
                    return Err(INVALID_SAMPLE);
                }
                let state = self
                    .submission
                    .staged
                    .as_mut()
                    .ok_or(ExecutorError::CompletionConsumed)?;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                {
                    state.sampled_id = Some(*sample as u32);
                }
                return self.submission.publish().map(Some);
            }
            Boundary::Pending => {}
        }
        Ok(None)
    }
}

impl<B: InferenceOps> InferenceCompletion for PrefixTask<B> {
    type Output = SequencePrefix<B>;

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        let result = match self.advance() {
            Ok(None) => return CompletionPoll::Pending,
            Ok(Some(prefix)) => Ok(prefix),
            Err(error) => Err(error),
        };
        self.action = Action::Finished;
        self.mask = None;
        self.submission.finish(result)
    }

    fn cancel(&mut self) -> Result<()> {
        self.action = Action::Finished;
        self.mask = None;
        self.submission.cancel()
    }
}
