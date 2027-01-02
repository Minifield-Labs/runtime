//! A local sequence view that never lends its buffers to a different lane.

use super::{
    BackendLease, ExecutorError, ForwardTask, InferenceOps, ModelTypedWeights, Rc, RefCell, Result,
    SequenceExecutionLimits, SequenceExecutionOptions, SequenceExecutor, SequenceLut2Mode,
    SequenceOutput, SequencePrefix, SessionInfo, TokenId,
};
use std::ops::Range;

pub(in crate::sequence) const PAGE_ROWS: u64 = super::pages::PAGE_ROWS;
pub(in crate::sequence) const SLAB_ROWS: u64 = super::pages::SLAB_ROWS;

/// Only the joint continuation owns these views. Ordinary forward tasks keep
/// their own journals and enforce the fence and route checks before readback.
pub(crate) struct StageWeights<B: InferenceOps>(SequenceExecutor<B>);

impl<B: InferenceOps> StageWeights<B> {
    pub(crate) fn pair(
        backends: &[Rc<RefCell<B>>; 2],
        [entry, terminal]: [ModelTypedWeights<B::Buffer>; 2],
        limits: SequenceExecutionLimits,
        max_step_rows: u64,
    ) -> Result<[Self; 2]> {
        let mut stages = [
            Self::new(Rc::clone(&backends[0]), entry, limits)?,
            Self::new(Rc::clone(&backends[1]), terminal, limits)?,
        ];
        // Only the unpublished pair can opt in. Limited views share the
        // decision, while a partial executor constructed alone never does.
        if max_step_rows >= (2 * super::PREFILL_QUANTUM) as u64
            && stages[0].0.qualifies_stage_prefill()?
            && stages[1].0.qualifies_stage_prefill()?
        {
            for stage in &mut stages {
                let model = Rc::get_mut(&mut stage.0.context)
                    .and_then(|ctx| Rc::get_mut(&mut ctx.model))
                    .ok_or(ExecutorError::BackendFailure("shared unpublished stage"))?;
                model.short_int8_ffn = true;
            }
        }
        Ok(stages)
    }

    pub(in crate::sequence) fn joins_token_prefill(&self) -> bool {
        self.0.context.short_int8_ffn
    }

    fn new(
        backend: Rc<RefCell<B>>,
        weights: ModelTypedWeights<B::Buffer>,
        limits: SequenceExecutionLimits,
    ) -> Result<Self> {
        let range = weights.stage_range();
        if range.is_empty()
            || range.end > weights.global_layers()
            || (range.start == 0) == weights.is_terminal()
        {
            return Err(ExecutorError::InvalidArgument(
                "invalid sequence stage range",
            ));
        }
        let options = SequenceExecutionOptions {
            lut2_mode: SequenceLut2Mode::Off,
            max_lut2_bytes: 0,
        };
        SequenceExecutor::new_shared(backend, weights, limits, options).map(Self)
    }

    pub(in crate::sequence) fn limited(&self, max_tokens: u64) -> Result<Self> {
        self.0.limited_view(max_tokens).map(Self)
    }

    pub(in crate::sequence) fn range(&self) -> Range<usize> {
        self.0.context.weights.stage_range()
    }

    pub(in crate::sequence) fn global_layers(&self) -> usize {
        self.0.context.weights.global_layers()
    }

    pub(in crate::sequence) fn session_info(&self) -> SessionInfo<'_> {
        self.0.session_info()
    }

    pub(in crate::sequence) fn inference_work(&self) -> crate::InferenceWork {
        self.0.inference_work()
    }

    pub(in crate::sequence) fn lease(&self) -> &BackendLease {
        &self.0.context.lease
    }

    pub(in crate::sequence) fn backend_handle(&self) -> Rc<RefCell<B>> {
        self.0.backend_handle()
    }

    pub(in crate::sequence) fn validate_live(&self) -> Result<()> {
        self.0.validate_live()
    }

    pub(in crate::sequence) fn validate_prefix(&self, prefix: &SequencePrefix<B>) -> Result<()> {
        self.0.context.validate_prefix(prefix)
    }

    pub(in crate::sequence) fn release_retired(&self) -> Result<()> {
        self.0.release_retired()
    }

    fn require_entry(&self) -> Result<()> {
        if self.0.context.weights.is_terminal() {
            return Err(ExecutorError::InvalidArgument(
                "terminal stage requires a residual span",
            ));
        }
        Ok(())
    }

    pub(in crate::sequence) fn forward_tokens(
        &self,
        prefix: Option<&SequencePrefix<B>>,
        ids: Vec<TokenId>,
    ) -> Result<ForwardTask<B>> {
        self.require_entry()?;
        self.0.forward_tokens(prefix, ids, SequenceOutput::Hidden)
    }

    pub(in crate::sequence) fn forward_embeddings(
        &self,
        prefix: Option<&SequencePrefix<B>>,
        rows: Vec<f32>,
    ) -> Result<ForwardTask<B>> {
        self.require_entry()?;
        self.0
            .forward_embeddings(prefix, rows, SequenceOutput::Hidden)
    }

    fn check_span(&self, prefix: Option<&SequencePrefix<B>>, start: u64, rows: u64) -> Result<()> {
        if !self.0.context.weights.is_terminal()
            || rows == 0
            || start != prefix.map_or(0, SequencePrefix::logical_length)
        {
            return Err(ExecutorError::InvalidArgument(
                "residual span does not continue the terminal stage",
            ));
        }
        Ok(())
    }

    // Preflight the receiving lane before the entry lane records any work.
    pub(in crate::sequence) fn validate_span(
        &self,
        prefix: Option<&SequencePrefix<B>>,
        start: u64,
        rows: u64,
        output: SequenceOutput,
    ) -> Result<()> {
        self.check_span(prefix, start, rows)?;
        self.0.validate_causal(prefix, rows, output).map(|_| ())
    }

    pub(in crate::sequence) fn resume(
        &self,
        prefix: Option<&SequencePrefix<B>>,
        start: u64,
        rows: u64,
        residual: Vec<f32>,
        output: SequenceOutput,
    ) -> Result<ForwardTask<B>> {
        self.check_span(prefix, start, rows)?;
        if rows.checked_mul(u64::from(self.0.config().hidden_size)) != Some(residual.len() as u64) {
            return Err(ExecutorError::InvalidShape("residual span extent mismatch"));
        }
        // The ordinary continuous-input path validates finite F32 rows and
        // uploads them once into this submission's own scratch allocation.
        self.0.forward_embeddings(prefix, residual, output)
    }
}
