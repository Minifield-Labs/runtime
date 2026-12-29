//! A greedy prefix retains the normalized row, not the temporary scores
//! used by single-row native selection. Score readers project it on demand.

use super::execution::head_linear;
use super::{
    AllocationClass, ExecutorError, InferenceOps, ModelContext, PrefixStorage, Rc, Result,
    SequencePrefix, Shape, Tensor, TokenId, allocate, sample_epilogue, shape,
    storage::overwrite_cache,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TokenOutput {
    Cache,
    Scores,
    Greedy,
}

pub(super) enum ScoreBoundary<B: InferenceOps> {
    Empty,
    Logits(Rc<Tensor<B>>),
    Deferred(Rc<Tensor<B>>),
}

impl<B: InferenceOps> ScoreBoundary<B> {
    /// Only explicit score paths can directly borrow a vector of logits.
    pub(super) fn as_ref(&self) -> Option<&Tensor<B>> {
        match self {
            Self::Logits(t) => Some(t),
            _ => None,
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    pub(super) fn validate(&self, context: &ModelContext<B>) -> Result<()> {
        let (row, width) = match self {
            Self::Empty => return Ok(()),
            Self::Logits(row) => (row, context.weights.output_width()),
            Self::Deferred(row) => {
                context.require_generation()?;
                (row, context.config().hidden_size)
            }
        };
        if row.shape != shape(1, u64::from(width))? {
            return Err(ExecutorError::InvalidShape(
                "prefix score boundary has wrong width",
            ));
        }
        Ok(())
    }

    pub(super) fn shared(&self) -> Self {
        match self {
            Self::Empty => Self::Empty,
            Self::Logits(row) => Self::Logits(Rc::clone(row)),
            Self::Deferred(row) => Self::Deferred(Rc::clone(row)),
        }
    }

    pub(super) fn discard_shared(&mut self) {
        if let Self::Logits(row) | Self::Deferred(row) = self
            && Rc::strong_count(row) > 1
        {
            *self = Self::Empty;
        }
    }

    pub(super) fn into_tensor(self) -> Option<Rc<Tensor<B>>> {
        match self {
            Self::Empty => None,
            Self::Deferred(t) | Self::Logits(t) => Some(t),
        }
    }

    pub(super) fn logits_mut(&mut self, backend: &mut B, width: u64) -> Result<&mut Tensor<B>> {
        if !matches!(self, Self::Logits(_)) {
            *self = Self::Logits(Rc::new(overwrite_cache(backend, shape(1, width)?)?));
        }
        let Self::Logits(row) = self else {
            unreachable!()
        };
        Rc::get_mut(row).ok_or(ExecutorError::BackendFailure("shared score destination"))
    }

    pub(super) fn defer(
        &mut self,
        backend: &mut B,
        normalized: &B::Buffer,
        width: u64,
    ) -> Result<()> {
        let row = self.deferred_mut(backend, width)?;
        backend.copy(&mut row.buffer, normalized)
    }

    pub(super) fn deferred_mut(&mut self, backend: &mut B, width: u64) -> Result<&mut Tensor<B>> {
        if !matches!(self, Self::Deferred(_)) {
            *self = Self::Deferred(Rc::new(overwrite_cache(backend, shape(1, width)?)?));
        }
        let Self::Deferred(row) = self else {
            unreachable!()
        };
        Rc::get_mut(row).ok_or(ExecutorError::BackendFailure(
            "shared deferred score destination",
        ))
    }
}

impl<B: InferenceOps> ModelContext<B> {
    fn record_projection(&self) {
        let mut work = self.work.get();
        work.record_vocabulary_projection(self.config());
        self.work.set(work);
    }

    fn project_boundary(&self, backend: &B, output: &mut B::Buffer, row: &B::Buffer) -> Result<()> {
        let role = self.weights.output_role();
        if let Some(head) = self.weights.prepared_head(backend, role)? {
            backend.bitplane_linear(output, row, head)?;
        } else {
            head_linear(
                backend,
                output,
                row,
                &self.weights.resolve(role)?,
                &mut None,
            )?;
        }
        self.record_projection();
        Ok(())
    }

    pub(super) fn sample(
        &self,
        backend: &mut B,
        state: &mut PrefixStorage<B>,
        mask: Option<&[u64]>,
    ) -> Result<()> {
        let ScoreBoundary::Deferred(row) = &state.next_logits else {
            return sample_epilogue(backend, state, mask);
        };
        let Some(head) = self
            .weights
            .prepared_head(backend, self.weights.output_role())?
        else {
            // Resampling holds the immutable source in the submission.
            let source = Rc::clone(row);
            let logits = state
                .next_logits
                .logits_mut(backend, u64::from(self.weights.output_width()))?;
            self.project_boundary(backend, &mut logits.buffer, &source.buffer)?;
            return sample_epilogue(backend, state, mask);
        };
        let sample = state
            .sampled
            .insert(overwrite_cache(backend, Shape::new(&[1])?)?);
        backend.bitplane_argmax(&mut sample.buffer, &row.buffer, head, 1, mask, None)?;
        self.record_projection();
        state.sampled_id = None;
        Ok(())
    }

    /// The readback submits the projection and optional gather on the same lane.
    /// Install all destinations before recording so partial failures can quarantine them.
    pub(super) fn read_scores(
        &self,
        prefix: &SequencePrefix<B>,
        columns: Option<&[TokenId]>,
        projected: &mut Option<Tensor<B>>,
        gathered: &mut Option<Tensor<B>>,
    ) -> Result<B::Readback> {
        let mut backend = self.borrow_backend()?;
        if let Some(ids) = columns {
            let count = u64::try_from(ids.len())
                .map_err(|_| ExecutorError::Overflow("choice token count exceeds u64"))?;
            *gathered = Some(allocate(
                &mut *backend,
                shape(1, count)?,
                AllocationClass::Scratch,
            )?);
        }
        if matches!(prefix.storage.next_logits, ScoreBoundary::Deferred(_)) {
            *projected = Some(allocate(
                &mut *backend,
                shape(1, u64::from(self.weights.output_width()))?,
                AllocationClass::Scratch,
            )?);
        }
        let recorded = (|| {
            let logits = match &prefix.storage.next_logits {
                ScoreBoundary::Empty => {
                    return Err(ExecutorError::InvalidArgument(
                        "empty prefix has no next-token logits",
                    ));
                }
                ScoreBoundary::Logits(row) => &row.buffer,
                ScoreBoundary::Deferred(row) => {
                    let output = projected
                        .as_mut()
                        .ok_or(ExecutorError::MissingRequiredTensor)?;
                    self.project_boundary(&*backend, &mut output.buffer, &row.buffer)?;
                    &output.buffer
                }
            };
            if let (Some(ids), Some(output)) = (columns, gathered.as_mut()) {
                backend.gather_columns(&mut output.buffer, logits, ids)?;
                backend.read_f32_async(&output.buffer)
            } else {
                backend.read_f32_async(logits)
            }
        })();
        if recorded.is_err() && (projected.is_some() || gathered.is_some()) {
            let buffers = projected
                .take()
                .into_iter()
                .chain(gathered.take())
                .map(|tensor| tensor.buffer)
                .collect();
            match backend.fence() {
                Ok(fence) => self.retire(fence, buffers, vec![prefix.clone()])?,
                Err(error) => {
                    self.quarantine_unfenced(buffers, vec![prefix.clone()]);
                    return Err(error);
                }
            }
        }
        recorded
    }
}
