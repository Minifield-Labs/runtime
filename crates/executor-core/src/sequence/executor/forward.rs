//! Pollable causal and complete forward requests. Each slice, fence and requested
//! readback has its own scheduling boundary; only the final poll returns state.

use super::{
    CompletionPoll, ExecutorError, InferenceCompletion, InferenceOps, ModelContext, PrefixStorage,
    Rc, Result, SequenceExecutor, SequencePrefix, TokenId, TokenIds,
    execution::{CompleteOps, Input, LAYERS_PER_STEP, LayerCursor, Recorder, positions, score},
    prefix_task::{Boundary, CausalState, CopyState, Submission},
    sample_epilogue, shape,
    storage::overwrite_cache,
};
use crate::sequence::{FeedForward, Mixer, weights::Branches, work::Pass};
use minifield_engine_api::{DType, EncoderOps, EncoderSegments, OperationKind};

/// Requested normalized hidden rows and/or raw last-row head scores.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SequenceOutput {
    Scores,
    Hidden,
    ScoresAndHidden,
}

impl SequenceOutput {
    fn hidden(self) -> bool {
        self != Self::Scores
    }
    fn scores(self) -> bool {
        self != Self::Hidden
    }
}

/// A confirmed sequence result. Complete sequences produce no causal prefix.
pub struct ForwardOutput<B: InferenceOps> {
    /// Scored vocabulary prefixes include the greedy sample for `append_argmax`.
    /// Classifier and hidden-only prefixes carry no sample.
    pub prefix: Option<SequencePrefix<B>>,
    /// Time-major `[rows, hidden]`, empty when not requested.
    pub hidden: Vec<f32>,
    /// Raw last-row vocabulary or classifier scores, empty when not requested.
    pub scores: Vec<f32>,
}

enum Source<B: InferenceOps> {
    Tokens(Vec<TokenId>),
    Embeddings(Vec<f32>),
    Device(Rc<B::Buffer>),
}

impl<B: InferenceOps> Source<B> {
    fn input(&self) -> Input<'_, B> {
        match self {
            Self::Tokens(ids) => Input::Tokens(TokenIds::Host(ids)),
            Self::Embeddings(rows) => Input::Embeddings(rows),
            Self::Device(rows) => Input::Device(rows.as_ref()),
        }
    }

    fn append_history(&mut self, state: &mut PrefixStorage<B>) -> Result<()> {
        match self {
            Self::Tokens(ids) if state.history.is_empty() => {
                state.history = Rc::new(std::mem::take(ids));
            }
            Self::Tokens(ids) => state.tokens_mut()?.append(ids),
            Self::Embeddings(_) | Self::Device(_) => state.continuous = true,
        }
        Ok(())
    }
}

enum Mixing<B: InferenceOps> {
    Causal {
        positions: Vec<u64>,
        source_rows: Option<std::sync::Arc<Vec<f32>>>,
    },
    Complete {
        segments: EncoderSegments,
        ops: CompleteOps<B>,
    },
}

impl<B: InferenceOps> Mixing<B> {
    fn take_memory(&mut self) -> Option<std::sync::Arc<Vec<f32>>> {
        match self {
            Self::Causal { source_rows, .. } => source_rows.take(),
            Self::Complete { .. } => None,
        }
    }
}

struct Request<B: InferenceOps> {
    source: Source<B>,
    mixing: Mixing<B>,
}

enum Hidden<Buffer> {
    Host(Vec<f32>),
    Select(Vec<u32>),
    Captured(Rc<Buffer>),
    Confirmed(Option<Rc<Buffer>>),
}

impl<Buffer> Hidden<Buffer> {
    fn capture<B: InferenceOps<Buffer = Buffer>>(
        backend: &mut B,
        normalized: &Buffer,
        width: u32,
        indices: &[u32],
    ) -> Result<Self> {
        let extent = shape(indices.len() as u64, u64::from(width))?;
        let mut selected = overwrite_cache(backend, extent)?;
        backend.gather_rows(&mut selected.buffer, normalized, TokenIds::Host(indices))?;
        Ok(Self::Captured(Rc::new(selected.buffer)))
    }
}

/// A staged forward request. Dropping or cancelling it cannot mutate its source.
pub struct ForwardTask<B: InferenceOps> {
    submission: Submission<B>,
    request: Option<Request<B>>,
    // Intermediate continuous chunks need only a confirmed causal prefix.
    requested: Option<SequenceOutput>,
    rows: u64,
    cursor: Option<LayerCursor>,
    // The entry stage returns the raw residual; terminal passes return normalized rows.
    output_slot: Option<usize>,
    hidden: Hidden<B::Buffer>,
}

impl<B: InferenceOps> ModelContext<B> {
    // All causal layers use the same packed KV width. Size one scratch pair
    // for the largest visible extent in this submission, never the session cap.
    pub(super) fn attention_rows(&self, end: u64, rows: u64) -> u64 {
        let config = self.config();
        if config.blocks().any(|block| block.mixer.is_full()) {
            end
        } else {
            let history = u64::from(config.sliding_window.unwrap_or_default().saturating_sub(1));
            (end - rows).min(history) + rows
        }
    }

    // The packed filter includes both keys and queries plus every value
    // channel. Routed expansion and contraction each have one row per choice.
    fn composed_width(&self) -> u64 {
        let config = self.config();
        let mut width = 0;
        for block in config.blocks() {
            if let Mixer::GatedDelta(spec) = block.mixer {
                width = width.max(spec.channels());
            }
            if let FeedForward::RoutedShared(spec) = block.ffn {
                let route_width = spec.width().max(config.hidden_size);
                width = width
                    .max(u64::from(spec.experts()))
                    .max(u64::from(spec.selected()) * u64::from(route_width));
            }
        }
        width
    }

    // Reject predictable per-buffer overflows before recording gathers or copies.
    // Aggregate/pool admission remains with the backend allocator.
    pub(super) fn validate_rows(&self, rows: u64, base: Option<u64>, all_rows: bool) -> Result<()> {
        let config = self.config();
        let hidden = u64::from(config.hidden_size);
        let attention = config.has_attention();
        let conv = config.layers.iter().any(|kind| kind.is_conv());
        let mut width = if conv { hidden * 3 } else { hidden };
        if matches!(self.weights.branches, Branches::Expanded { .. }) {
            width = width.max(2 * hidden);
        }
        if attention {
            width = width.max(u64::from(config.attention_heads) * u64::from(config.head_dim));
        }
        if self.composed {
            if base.is_none() {
                return Err(ExecutorError::Unsupported(
                    "composed blocks require causal execution",
                ));
            }
            width = width.max(self.composed_width());
        }
        let mut elements = rows
            .checked_mul(width)
            .ok_or(ExecutorError::Overflow("activation extent overflows u64"))?;
        let ffn_rows = if all_rows || self.routed || config.layers.len() > 1 {
            rows
        } else {
            1
        };
        let ffn = ffn_rows
            .checked_mul(u64::from(config.effective_intermediate_size))
            .ok_or(ExecutorError::Overflow("feed-forward extent overflows u64"))?;
        elements = elements.max(ffn);
        if self.composed {
            u32::try_from(elements)
                .map_err(|_| ExecutorError::Overflow("composed activation extent exceeds u32"))?;
        }
        if let Some(base) = base
            && attention
            && self.kv.precision == crate::KvPrecision::F32
        {
            let end = self.checked_length(base, rows)?;
            let kv = u64::from(config.key_value_heads) * u64::from(config.head_dim);
            let working =
                self.attention_rows(end, rows)
                    .checked_mul(kv)
                    .ok_or(ExecutorError::Overflow(
                        "attention working extent overflows u64",
                    ))?;
            elements = elements.max(working);
        }
        let bytes = elements
            .checked_mul(4)
            .ok_or(ExecutorError::Overflow("activation bytes overflow u64"))?;
        usize::try_from(bytes)
            .map_err(|_| ExecutorError::Overflow("activation bytes exceed usize"))?;
        self.borrow_backend()?.capabilities().validate(
            DType::F32,
            if self.weights.branches == Branches::Append {
                OperationKind::LayerNorm
            } else {
                OperationKind::RowRmsNorm
            },
            2,
            elements,
            bytes,
        )
    }
}

impl<B: InferenceOps> SequenceExecutor<B> {
    /// Append host token IDs. Every submitted ID is a logical position.
    pub fn forward_tokens(
        &self,
        source: Option<&SequencePrefix<B>>,
        ids: Vec<TokenId>,
        output: SequenceOutput,
    ) -> Result<ForwardTask<B>> {
        if ids.is_empty() {
            return Err(ExecutorError::InvalidArgument(
                "a forward pass requires at least one token",
            ));
        }
        let vocab = self.config().vocab_size;
        if vocab == 0 {
            return Err(ExecutorError::InvalidArgument(
                "component has no token embedding",
            ));
        }
        if ids.iter().any(|&id| id >= vocab) {
            return Err(ExecutorError::OutOfBounds("token ID exceeds vocabulary"));
        }
        self.causal_task(source, ids.len() as u64, Source::Tokens(ids), Some(output))
    }

    /// Append unpadded, time-major continuous rows without fabricating token IDs.
    /// With full-block visibility, each call defines one indivisible attention block.
    pub fn forward_embeddings(
        &self,
        source: Option<&SequencePrefix<B>>,
        rows: Vec<f32>,
        output: SequenceOutput,
    ) -> Result<ForwardTask<B>> {
        let count = self.embedding_rows(&rows)?;
        self.causal_task(source, count, Source::Embeddings(rows), Some(output))
    }

    pub(crate) fn forward_device_embeddings(
        &self,
        source: Option<&SequencePrefix<B>>,
        rows: Rc<B::Buffer>,
        count: u64,
        output: SequenceOutput,
    ) -> Result<ForwardTask<B>> {
        self.causal_task(source, count, Source::Device(rows), Some(output))
    }

    pub(crate) fn forward_device_prefix(
        &self,
        source: Option<&SequencePrefix<B>>,
        rows: Rc<B::Buffer>,
        count: u64,
    ) -> Result<ForwardTask<B>> {
        self.causal_task(source, count, Source::Device(rows), None)
    }

    fn embedding_rows(&self, rows: &[f32]) -> Result<u64> {
        let hidden = self.config().hidden_size as usize;
        if rows.is_empty() || !rows.len().is_multiple_of(hidden) {
            return Err(ExecutorError::InvalidShape(
                "embeddings must be nonempty whole hidden rows",
            ));
        }
        if rows.iter().any(|value| !value.is_finite()) {
            return Err(ExecutorError::InvalidArgument("non-finite embedding"));
        }
        Ok((rows.len() / hidden) as u64)
    }

    pub(super) fn validate_causal(
        &self,
        prefix: Option<&SequencePrefix<B>>,
        rows: u64,
        requested: impl Into<Option<SequenceOutput>>,
    ) -> Result<u64> {
        self.validate_live()?;
        let requested = requested.into();
        if rows == 0 {
            return Err(ExecutorError::InvalidShape("empty forward span"));
        }
        if requested.is_some_and(SequenceOutput::scores) && self.context.weights.output_width() == 0
        {
            return Err(ExecutorError::InvalidArgument(
                "component has no output head",
            ));
        }
        if let Some(prefix) = prefix {
            self.context.validate_prefix(prefix)?;
        }
        let base = prefix.map_or(0, SequencePrefix::logical_length);
        self.context.checked_length(base, rows)?;
        self.context.validate_rows(
            rows,
            Some(base),
            requested.is_some_and(SequenceOutput::hidden),
        )?;
        Ok(base)
    }

    fn causal_task(
        &self,
        prefix: Option<&SequencePrefix<B>>,
        rows: u64,
        source: Source<B>,
        requested: Option<SequenceOutput>,
    ) -> Result<ForwardTask<B>> {
        let base = self.validate_causal(prefix, rows, requested)?;
        Ok(ForwardTask {
            submission: Submission::new(Rc::clone(&self.context), prefix.cloned()),
            request: Some(Request {
                source,
                mixing: Mixing::Causal {
                    positions: if self.context.weights.branches == Branches::Append {
                        Vec::new()
                    } else {
                        positions(self.config(), base, rows)?
                    },
                    source_rows: None,
                },
            }),
            requested,
            rows,
            cursor: None,
            output_slot: None,
            hidden: Hidden::Host(Vec::new()),
        })
    }

    /// Encode isolated bidirectional segments. Positions restart at each boundary.
    pub fn encode_embeddings(
        &self,
        rows: Vec<f32>,
        segment_lengths: Vec<u32>,
    ) -> Result<ForwardTask<B>>
    where
        B: EncoderOps,
    {
        self.validate_live()?;
        if self.context.weights.branches == Branches::Append {
            return Err(ExecutorError::Unsupported(
                "full-block attention requires cached execution",
            ));
        }
        let count = self.embedding_rows(&rows)?;
        self.context.checked_length(0, count)?;
        self.context.validate_rows(count, None, true)?;
        let total = segment_lengths.iter().try_fold(0_u64, |sum, &len| {
            if len == 0 {
                return Err(ExecutorError::InvalidArgument("empty complete segment"));
            }
            sum.checked_add(u64::from(len))
                .ok_or(ExecutorError::Overflow("segment lengths overflow u64"))
        })?;
        if total != count {
            return Err(ExecutorError::InvalidShape(
                "segment lengths must sum to embedding row count",
            ));
        }
        let mut labels = Vec::new();
        labels
            .try_reserve_exact(
                usize::try_from(total)
                    .map_err(|_| ExecutorError::Overflow("segment row count exceeds usize"))?,
            )
            .map_err(|_| ExecutorError::ResourceLimit("segment label allocation failed"))?;
        for (index, length) in segment_lengths.into_iter().enumerate() {
            let label = u32::try_from(index + 1)
                .map_err(|_| ExecutorError::Overflow("too many segments"))?;
            labels.extend(std::iter::repeat_n(label, length as usize));
        }
        Ok(ForwardTask {
            submission: Submission::new(Rc::clone(&self.context), None),
            request: Some(Request {
                source: Source::Embeddings(rows),
                mixing: Mixing::Complete {
                    segments: EncoderSegments::new(labels)?,
                    ops: CompleteOps::new(),
                },
            }),
            requested: Some(SequenceOutput::Hidden),
            rows: count,
            cursor: None,
            output_slot: None,
            hidden: Hidden::Host(Vec::new()),
        })
    }
}

impl<B: InferenceOps> ForwardTask<B> {
    // The root has checked the selection against this chunk before submission.
    pub(crate) fn select_hidden(&mut self, indices: Vec<u32>) {
        self.hidden = Hidden::Select(indices);
    }

    pub(crate) fn take_marked(&mut self) -> Option<Rc<B::Buffer>> {
        match &mut self.hidden {
            Hidden::Confirmed(rows) => rows.take(),
            _ => None,
        }
    }

    fn read_hidden(&self) -> bool {
        self.requested.is_some_and(SequenceOutput::hidden)
            && matches!(&self.hidden, Hidden::Host(rows) if rows.is_empty())
    }

    /// Condition the first prompt on the output of a complete encoder.
    pub(crate) fn condition(&mut self, rows: std::sync::Arc<Vec<f32>>) -> Result<()> {
        let Some(Request {
            mixing: Mixing::Causal { source_rows, .. },
            ..
        }) = self.request.as_mut()
        else {
            return Err(ExecutorError::InvalidArgument("expected causal decoder"));
        };
        *source_rows = Some(rows);
        Ok(())
    }

    /// Only rows from this unpublished token prefill may be repacked together.
    pub(crate) fn set_prefill_start(&mut self, start: u64) {
        self.submission.scratch.prefill_start = Some(start);
    }

    // Bound row-layers on both sides of a handoff without granting a
    // stage the single-device prefill_start permission to repack pages.
    fn layers_per_step(&self) -> usize {
        let task = &self.submission;
        if self.rows == (2 * super::PREFILL_QUANTUM) as u64
            && (task.scratch.prefill_start.is_some()
                || task.context.weights.global_layers() != task.context.config().layers.len())
        {
            LAYERS_PER_STEP / 2
        } else {
            LAYERS_PER_STEP
        }
    }

    fn record(&mut self) -> Result<()> {
        let layers = self.layers_per_step();
        let task = &mut self.submission;
        task.context.validate_backend()?;
        task.recording();
        let mut backend = task.context.borrow_backend()?;
        let Some(request) = self.request.as_mut() else {
            return Err(ExecutorError::CompletionConsumed);
        };
        let memory = request.mixing.take_memory();
        let mut recorder = match &request.mixing {
            Mixing::Causal { positions, .. } => Recorder::causal(
                &task.context,
                &mut *backend,
                &mut task.scratch,
                CausalState::new(
                    task.staged
                        .as_mut()
                        .ok_or(ExecutorError::CompletionConsumed)?,
                    task.source.as_ref(),
                    task.composition.as_deref_mut(),
                ),
                positions,
                self.rows,
            ),
            Mixing::Complete { segments, ops } => Recorder::complete(
                &task.context,
                &mut *backend,
                &mut task.scratch,
                segments,
                ops,
            ),
        };
        if let Some(rows) = memory {
            recorder.prepare_memory(&rows)?;
        }
        let all_rows = self.requested.is_some_and(SequenceOutput::hidden);
        let scores = self.requested.is_some_and(SequenceOutput::scores);
        let output =
            recorder.advance(&mut self.cursor, request.source.input(), all_rows, layers)?;
        if !matches!(request.source, Source::Tokens(_)) {
            request.source = Source::Embeddings(Vec::new());
        }
        if let Some(slot) = output {
            self.output_slot = Some(slot);
            let pass = match &request.mixing {
                Mixing::Causal { .. } => {
                    let state = task
                        .staged
                        .as_mut()
                        .ok_or(ExecutorError::CompletionConsumed)?;
                    let base = state.length;
                    if let Hidden::Select(indices) = &self.hidden {
                        self.hidden = Hidden::capture(
                            &mut *backend,
                            task.scratch.buffer(slot)?,
                            task.context.config().hidden_size,
                            indices,
                        )?;
                    }
                    if scores {
                        let last_rows = if all_rows { self.rows } else { 1 };
                        score(
                            &task.context,
                            &mut *backend,
                            state,
                            &mut task.scratch,
                            slot,
                            last_rows,
                        )?;
                        if task.context.weights.classes().is_none() {
                            sample_epilogue(&mut *backend, state, None)?;
                        }
                    }
                    request.source.append_history(state)?;
                    state.length = task.context.checked_length(base, self.rows)?;
                    Pass::Causal {
                        base,
                        source_rows: state.source_length()?,
                        all_rows,
                        scores: scores.then(|| task.context.weights.output_width()),
                    }
                }
                Mixing::Complete { segments, .. } => Pass::Complete {
                    segments,
                    pointer: None,
                },
            };
            let mut work = task.context.work.get();
            work.record(&task.context.weights, self.rows, pass);
            task.context.work.set(work);
            self.request = None;
        }
        drop(backend);
        task.submit()
    }

    fn read(&mut self, hidden: bool) -> Result<()> {
        let task = &mut self.submission;
        let buffer = if hidden {
            task.scratch
                .buffer(self.output_slot.ok_or(ExecutorError::CompletionConsumed)?)?
        } else {
            &task
                .staged
                .as_ref()
                .and_then(|s| s.next_logits.as_ref())
                .ok_or(ExecutorError::BackendFailure("score buffer unavailable"))?
                .buffer
        };
        let readback = task.context.borrow_backend()?.read_f32_async(buffer)?;
        task.read(readback);
        Ok(())
    }

    fn receive(&mut self, values: Vec<f32>) -> Result<Option<ForwardOutput<B>>> {
        const INVALID: ExecutorError =
            ExecutorError::BackendFailure("invalid sequence readback length or non-finite values");
        let hidden = self.read_hidden();
        let context = &self.submission.context;
        let expected = if hidden {
            self.rows
                .checked_mul(u64::from(context.config().hidden_size))
                .ok_or(ExecutorError::Overflow("hidden extent overflows u64"))?
        } else {
            u64::from(context.weights.output_width())
        };
        if values.len() as u64 != expected {
            return Err(INVALID);
        }
        if !hidden
            && let Some(state) = &mut self.submission.staged
            && state.sampled.is_some()
        {
            // The requested scores are already on the host. Resolve the same first
            // strict maximum as InferenceOps::argmax without another GPU readback.
            let mut best = (0, f32::NEG_INFINITY);
            for (id, &value) in (0_u32..).zip(&values) {
                if !value.is_finite() {
                    return Err(INVALID);
                }
                if value > best.1 {
                    best = (id, value);
                }
            }
            state.sampled_id = Some(best.0);
        } else if values.iter().any(|x| !x.is_finite()) {
            return Err(INVALID);
        }
        let scores = if hidden {
            self.hidden = Hidden::Host(values);
            if self.requested.is_some_and(SequenceOutput::scores) {
                self.read(false)?;
                return Ok(None);
            }
            Vec::new()
        } else {
            values
        };
        self.complete(scores).map(Some)
    }

    fn complete(&mut self, scores: Vec<f32>) -> Result<ForwardOutput<B>> {
        let prefix = self
            .submission
            .staged
            .is_some()
            .then(|| self.submission.publish())
            .transpose()?;
        let hidden = match std::mem::replace(&mut self.hidden, Hidden::Host(Vec::new())) {
            Hidden::Host(rows) => rows,
            Hidden::Captured(rows) => {
                self.hidden = Hidden::Confirmed(Some(rows));
                Vec::new()
            }
            _ => return Err(ExecutorError::BackendFailure("missing hidden capture")),
        };
        Ok(ForwardOutput {
            prefix,
            hidden,
            scores,
        })
    }

    fn advance(&mut self) -> Result<Option<ForwardOutput<B>>> {
        match self.submission.poll_slice(self.output_slot.is_some())? {
            Boundary::Start => {
                let request = self
                    .request
                    .as_ref()
                    .ok_or(ExecutorError::CompletionConsumed)?;
                if matches!(request.mixing, Mixing::Causal { .. }) {
                    self.submission.prepare(CopyState::Cache, self.rows)?;
                    if let Source::Tokens(ids) = &request.source
                        && let Some(state) = &mut self.submission.staged
                        && !state.history.is_empty()
                    {
                        state.reserve_tokens(ids.len())?;
                    }
                }
                self.record()?;
            }
            Boundary::Fenced if self.output_slot.is_none() => self.record()?,
            Boundary::Fenced if self.requested.is_none() => {
                return self.complete(Vec::new()).map(Some);
            }
            Boundary::Fenced => self.read(self.read_hidden())?,
            Boundary::Data(values) => return self.receive(values),
            Boundary::Pending => {}
            Boundary::Record => {
                return Err(ExecutorError::BackendFailure(
                    "forward slice lacks a completion boundary",
                ));
            }
        }
        Ok(None)
    }
}

impl<B: InferenceOps> InferenceCompletion for ForwardTask<B> {
    type Output = ForwardOutput<B>;

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        let result = match self.advance() {
            Ok(None) => return CompletionPoll::Pending,
            Ok(Some(output)) => Ok(output),
            Err(error) => Err(error),
        };
        if result.is_err() {
            self.hidden = Hidden::Host(Vec::new());
        }
        self.request = None;
        self.submission.finish(result)
    }

    fn cancel(&mut self) -> Result<()> {
        self.hidden = Hidden::Host(Vec::new());
        self.request = None;
        self.submission.cancel()
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{hybrid, ready};
    use super::{
        CompletionPoll, ExecutorError, ForwardOutput, ForwardTask, InferenceCompletion, Rc, Result,
        SequenceOutput,
    };
    use minifield_backend_cpu::CpuBackend;

    fn finish(task: &mut ForwardTask<CpuBackend>) -> Result<ForwardOutput<CpuBackend>> {
        for _ in 0..100 {
            if let CompletionPoll::Ready(result) = task.poll_step() {
                return result;
            }
        }
        panic!("forward did not complete")
    }

    #[test]
    fn forward_marked_rows_match_host_and_continue_device_prefix() -> Result<()> {
        let exec = hybrid(3);
        let output = SequenceOutput::ScoresAndHidden;
        let start = || exec.forward_tokens(None, vec![2, 5, 9], output);
        let reference = ready(start()?);
        let mut task = start()?;
        task.select_hidden(vec![0, 2]);
        let result = finish(&mut task)?;
        assert!(result.hidden.is_empty());
        assert_eq!(result.scores, reference.scores);
        let rows = task
            .take_marked()
            .ok_or(ExecutorError::CompletionConsumed)?;
        assert!(task.take_marked().is_none());
        let width = exec.config().hidden_size as usize;
        let host = [&reference.hidden[..width], &reference.hidden[2 * width..]].concat();
        let readback = exec.context.borrow_backend()?.read_f32_async(&rows)?;
        assert_eq!(ready(readback), host);

        let base = result.prefix.as_ref();
        let first = ready(exec.forward_device_prefix(base, Rc::clone(&rows), 2)?);
        assert!(first.scores.is_empty() && first.hidden.is_empty());
        let next = ready(exec.forward_device_embeddings(first.prefix.as_ref(), rows, 2, output)?);
        let one = ready(exec.forward_embeddings(base, host.clone(), output)?);
        let expected = ready(exec.forward_embeddings(one.prefix.as_ref(), host, output)?);
        assert_eq!(next.scores, expected.scores);
        assert_eq!(next.hidden, expected.hidden);
        let prefix = next.prefix.ok_or(ExecutorError::CompletionConsumed)?;
        assert_eq!(prefix.logical_length(), 7);
        assert_eq!(prefix.token_history(), &[2, 5, 9]);
        Ok(())
    }

    #[test]
    fn forward_marked_rejects_unconfirmed_and_foreign_rows() -> Result<()> {
        let exec = hybrid(3);
        let start = || exec.forward_tokens(None, vec![1, 3], SequenceOutput::ScoresAndHidden);
        let mut ordinary = start()?;
        finish(&mut ordinary)?;
        assert!(ordinary.take_marked().is_none());

        let mut cancelled = start()?;
        cancelled.select_hidden(vec![1]);
        assert!(matches!(cancelled.poll_step(), CompletionPoll::Pending));
        assert!(cancelled.take_marked().is_none());
        cancelled.cancel()?;
        assert!(cancelled.take_marked().is_none());

        let mut task = start()?;
        task.select_hidden(vec![1]);
        finish(&mut task)?;
        let rows = task
            .take_marked()
            .ok_or(ExecutorError::CompletionConsumed)?;
        let mut wrong_size = exec.forward_device_prefix(None, Rc::clone(&rows), 2)?;
        assert!(matches!(
            finish(&mut wrong_size),
            Err(ExecutorError::InvalidShape(_))
        ));
        let mut foreign = hybrid(3).forward_device_prefix(None, rows, 1)?;
        assert!(matches!(
            finish(&mut foreign),
            Err(ExecutorError::WrongBackend)
        ));
        Ok(())
    }
}
