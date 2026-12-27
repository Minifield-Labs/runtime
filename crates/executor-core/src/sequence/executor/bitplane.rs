//! Exactly one representation of a published score boundary. Only an explicit
//! score consumer materializes the projection of a deferred normalized row.

use super::{
    AllocationClass, ExecutorError, InferenceOps, ModelContext, PrefixStorage, Result,
    SequencePrefix, Shape, Tensor, TokenId, allocate, sample_epilogue, shape,
    storage::overwrite_cache,
};
use minifield_engine_api::BitplaneHeadRef;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TokenOutput {
    Cache,
    Scores,
    Greedy,
}

pub(super) enum ScoreBoundary<B: InferenceOps> {
    Empty,
    Logits(Tensor<B>),
    Deferred(Tensor<B>),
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
                if !context.weights.has_prepared_head() {
                    return Err(ExecutorError::InvalidLayout(
                        "deferred row on canonical vocabulary",
                    ));
                }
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

    pub(super) fn allocate_like(&self, backend: &mut B) -> Result<Self> {
        Ok(match self {
            Self::Empty => Self::Empty,
            Self::Logits(t) => Self::Logits(overwrite_cache(backend, t.shape)?),
            Self::Deferred(t) => Self::Deferred(overwrite_cache(backend, t.shape)?),
        })
    }

    pub(super) fn copy_from(&mut self, backend: &B, source: &Self) -> Result<()> {
        match (self, source) {
            (Self::Empty, _) => Ok(()),
            (Self::Logits(dst), Self::Logits(src)) | (Self::Deferred(dst), Self::Deferred(src)) => {
                backend.copy(&mut dst.buffer, &src.buffer)
            }
            _ => Err(ExecutorError::InvalidLayout(
                "prefix score representation changed during copy",
            )),
        }
    }

    pub(super) fn into_buffer(self) -> Option<B::Buffer> {
        match self {
            Self::Empty => None,
            Self::Deferred(t) | Self::Logits(t) => Some(t.buffer),
        }
    }

    pub(super) fn defer(
        &mut self,
        backend: &mut B,
        normalized: &B::Buffer,
        width: u64,
    ) -> Result<()> {
        if !matches!(self, Self::Deferred(_)) {
            *self = Self::Deferred(overwrite_cache(backend, shape(1, width)?)?);
        }
        let Self::Deferred(row) = self else {
            unreachable!()
        };
        backend.copy(&mut row.buffer, normalized)
    }
}

impl<B: InferenceOps> ModelContext<B> {
    fn split_head(&self, backend: &B) -> Result<BitplaneHeadRef<'_, B::Buffer>> {
        self.weights
            .prepared_head(backend, self.weights.output_role())?
            .ok_or(ExecutorError::InvalidLayout(
                "deferred logits require prepared vocabulary weights",
            ))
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
        let head = self.split_head(backend)?;
        let sample = state
            .sampled
            .insert(overwrite_cache(backend, Shape::new(&[1])?)?);
        backend.bitplane_argmax(&mut sample.buffer, &row.buffer, head, 1, mask, None)?;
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
                    let head = self.split_head(&*backend)?;
                    let output = projected
                        .as_mut()
                        .ok_or(ExecutorError::MissingRequiredTensor)?;
                    backend.bitplane_linear(&mut output.buffer, &row.buffer, head)?;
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
            self.quarantine_unfenced(buffers, vec![prefix.clone()]);
        }
        recorded
    }
}
