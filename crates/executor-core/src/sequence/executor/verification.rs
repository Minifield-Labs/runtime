//! Unpublished causal blocks. Both phases own the same submission, so that
//! cancellation, failure and drop use the ordinary retirement path.

mod journal;

use super::{
    CompletionPoll, ExecutorError, InferenceCompletion, InferenceOps, Rc, RectCopy2d, Result,
    SequenceExecutor, SequencePrefix, Shape, TokenChunk, TokenId,
    execution::{LAYERS_PER_STEP, LayerCursor, Recorder, positions},
    prefix_task::{Boundary, CopyState, INVALID_SAMPLE, Submission},
    sample_epilogue,
    scratch::compute,
    shape,
    storage::overwrite_cache,
};
use crate::sequence::work::Pass;
use minifield_engine_api::{DType, DecodeBatchOps, OperationKind, VerificationStatus};
use std::cell::Cell;

/// Choose a single device readback for a verification pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VerifyReadout {
    /// Unpenalized strict first maximum, one ID per input.
    Greedy,
    /// Unmodified vocabulary logits for each input.
    Scores,
}

#[derive(Clone, Copy)]
pub(super) enum Saved {
    None,
    Conv(usize),
    Sliding(usize, usize),
}

struct Branch<B: InferenceOps> {
    submission: Submission<B>,
    ids: Vec<TokenId>,
    saved: Vec<Saved>,
    status: VerificationStatus,
    readout: VerifyReadout,
    logits: Option<usize>,
    read_slot: Option<usize>,
}

/// One pollable target pass, with no prefix publication.
pub struct VerifyTask<B: InferenceOps> {
    branch: Option<Branch<B>>,
    positions: Vec<u64>,
    cursor: Option<LayerCursor>,
}

/// An immutable set of next-token decisions and its private target cache.
/// Dropping it discards the entire speculative suffix.
pub struct VerifiedBatch<B: InferenceOps> {
    branch: Branch<B>,
    data: Vec<f32>,
    checked: Cell<usize>,
}

/// Fenced, cache-only publication of a nonempty verified prefix.
pub struct VerifyCommit<B: InferenceOps> {
    branch: Branch<B>,
    keep: usize,
    sampled: TokenId,
    layer: usize,
}

fn readback_count(rows: usize, width: usize) -> Result<usize> {
    let count = rows
        .checked_mul(width)
        .ok_or(ExecutorError::Overflow("verification element count"))?;
    if count > (isize::MAX as usize) / size_of::<f32>() {
        return Err(ExecutorError::Overflow("verification readback size"));
    }
    Ok(count)
}

impl<B: DecodeBatchOps> SequenceExecutor<B> {
    /// Score one to sixteen token inputs in one causal traversal, in decode order.
    /// Packed causal attention cannot isolate numerical errors by row. Use
    /// ordinary appends when [`Self::supports_batched_verification`] is false.
    pub fn verify_tokens(
        &self,
        prefix: &SequencePrefix<B>,
        ids: &[TokenId],
        readout: VerifyReadout,
    ) -> Result<VerifyTask<B>> {
        let context = &self.context;
        context.require_generation()?;
        if !self.supports_batched_verification() {
            return Err(ExecutorError::Unsupported(
                "packed KV lacks row-local verification errors",
            ));
        }
        let source = self.snapshot_state(prefix)?;
        if source.storage.continuous || !(1..=16).contains(&ids.len()) {
            return Err(ExecutorError::InvalidArgument(
                "verification needs a token prefix and 1..=16 inputs",
            ));
        }
        let base = source.logical_length();
        let ids = self.accepted_tokens(TokenChunk::all(ids), base)?;
        let rows = ids.len() as u64;
        context.validate_rows(rows, Some(base), true)?;
        let elements = readback_count(ids.len(), context.config().vocab_size as usize)? as u64;
        context.borrow_backend()?.capabilities().validate(
            DType::F32,
            OperationKind::Linear,
            2,
            elements,
            elements * 4,
        )?;
        let mut saved = Vec::new();
        let layers = context.config().layers.len();
        saved
            .try_reserve_exact(layers)
            .map_err(|_| ExecutorError::ResourceLimit("verification journal allocation failed"))?;
        saved.resize(layers, Saved::None);
        Ok(VerifyTask {
            positions: positions(context.config(), base, rows)?,
            cursor: None,
            branch: Some(Branch {
                submission: Submission::new(Rc::clone(context), Some(source)),
                ids,
                saved,
                status: VerificationStatus::default(),
                readout,
                logits: None,
                read_slot: None,
            }),
        })
    }

    /// Keep exactly the first `keep` inputs, without replaying any model work.
    pub fn commit_verified(&self, batch: VerifiedBatch<B>, keep: usize) -> Result<VerifyCommit<B>> {
        let source = batch
            .branch
            .submission
            .source
            .as_ref()
            .ok_or(ExecutorError::CompletionConsumed)?;
        self.context.validate_prefix(source)?;
        if !(1..=batch.rows()).contains(&keep) {
            return Err(ExecutorError::OutOfBounds(
                "invalid verification keep length",
            ));
        }
        let sampled = match batch.branch.readout {
            VerifyReadout::Greedy => batch.greedy(keep - 1)?,
            VerifyReadout::Scores => {
                let scores = batch.scores(keep - 1)?;
                let mut best = 0;
                for i in 1..scores.len() {
                    if scores[i] > scores[best] {
                        best = i;
                    }
                }
                TokenId::try_from(best)
                    .map_err(|_| ExecutorError::Overflow("verification sample ID"))?
            }
        };
        Ok(VerifyCommit {
            branch: batch.branch,
            keep,
            sampled,
            layer: 0,
        })
    }
}

impl<B: InferenceOps> Branch<B> {
    fn width(&self) -> usize {
        match self.readout {
            VerifyReadout::Greedy => 1,
            VerifyReadout::Scores => self.submission.context.config().vocab_size as usize,
        }
    }
}

impl<B: DecodeBatchOps> Branch<B> {
    fn advance(
        &mut self,
        cursor: &mut Option<LayerCursor>,
        positions: &[u64],
    ) -> Result<Option<Vec<f32>>> {
        let task = &mut self.submission;
        match task.poll()? {
            Boundary::Start => task.prepare(CopyState::Cache, self.ids.len() as u64)?,
            Boundary::Record => {
                task.recording();
                let context = &task.context;
                context.validate_backend()?;
                let mut backend = context.borrow_backend()?;
                let state = task
                    .staged
                    .as_mut()
                    .ok_or(ExecutorError::CompletionConsumed)?;
                let rows = self.ids.len() as u64;
                let base = state.length;
                let Some(logits) = Recorder::causal(
                    context,
                    &mut *backend,
                    &mut task.scratch,
                    state,
                    positions,
                    rows,
                )
                .verify(cursor, &self.ids, &mut self.status, &mut self.saved)?
                else {
                    return Ok(None);
                };
                let mut work = context.work.get();
                work.record(context.config(), rows, Pass::Verification { base });
                context.work.set(work);
                self.logits = Some(logits);
                self.read_slot = Some(match self.readout {
                    VerifyReadout::Scores => logits,
                    VerifyReadout::Greedy => compute(
                        &mut *backend,
                        &mut task.scratch,
                        Shape::new(&[rows])?,
                        |b, out, s| b.argmax(out, s.buffer(logits)?),
                    )?,
                });
                drop(backend);
                task.submit()?;
            }
            Boundary::Fenced => {
                let slot = self.read_slot.ok_or(ExecutorError::CompletionConsumed)?;
                let read = task
                    .context
                    .borrow_backend()?
                    .read_f32_async(task.scratch.buffer(slot)?)?;
                task.read(read);
            }
            Boundary::Data(data) => {
                if data.len() != readback_count(self.ids.len(), self.width())? {
                    return Err(ExecutorError::BackendFailure(
                        "wrong verification readback length",
                    ));
                }
                return Ok(Some(data));
            }
            Boundary::Pending => {}
        }
        Ok(None)
    }
}

impl<B: DecodeBatchOps> InferenceCompletion for VerifyTask<B> {
    type Output = VerifiedBatch<B>;

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        let Some(mut branch) = self.branch.take() else {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        };
        match branch.advance(&mut self.cursor, &self.positions) {
            Ok(None) => {
                self.branch = Some(branch);
                CompletionPoll::Pending
            }
            Ok(Some(data)) => CompletionPoll::Ready(Ok(VerifiedBatch {
                branch,
                data,
                checked: Cell::new(0),
            })),
            Err(error) => branch.submission.finish(Err(error)),
        }
    }

    fn cancel(&mut self) -> Result<()> {
        self.branch
            .take()
            .ok_or(ExecutorError::CompletionConsumed)?
            .submission
            .cancel()
    }
}

impl<B: InferenceOps> VerifiedBatch<B> {
    #[must_use]
    pub fn rows(&self) -> usize {
        self.branch.ids.len()
    }

    // Validate in causal order, including skipped rows on direct commit. A
    // failed later access must not prevent reuse of an earlier valid prefix.
    fn row(&self, row: usize, mode: VerifyReadout) -> Result<&[f32]> {
        if mode != self.branch.readout {
            return Err(ExecutorError::InvalidArgument("wrong verification readout"));
        }
        if row >= self.rows() {
            return Err(ExecutorError::OutOfBounds("verification row"));
        }
        self.branch.submission.context.validate_backend()?;
        let width = self.branch.width();
        for index in self.checked.get()..=row {
            self.branch.status.check(index)?;
            let values = &self.data[index * width..(index + 1) * width];
            match mode {
                VerifyReadout::Scores if values.iter().any(|v| !v.is_finite()) => {
                    return Err(INVALID_SAMPLE);
                }
                VerifyReadout::Greedy => {
                    self.sample_id(values[0])?;
                }
                VerifyReadout::Scores => {}
            }
            self.checked.set(index + 1);
        }
        Ok(&self.data[row * width..(row + 1) * width])
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn sample_id(&self, value: f32) -> Result<TokenId> {
        let id = value as TokenId;
        if !value.is_finite()
            || value < 0.0
            || value.fract() != 0.0
            || id >= self.branch.submission.context.config().vocab_size
        {
            return Err(INVALID_SAMPLE);
        }
        Ok(id)
    }

    /// Greedy decision following input `row` (zero based).
    pub fn greedy(&self, row: usize) -> Result<TokenId> {
        self.sample_id(self.row(row, VerifyReadout::Greedy)?[0])
    }

    /// Borrow the unmodified logits following input `row` (zero based).
    pub fn scores(&self, row: usize) -> Result<&[f32]> {
        self.row(row, VerifyReadout::Scores)
    }
}

impl<B: InferenceOps> VerifyCommit<B> {
    fn advance(&mut self) -> Result<Option<SequencePrefix<B>>> {
        let task = &mut self.branch.submission;
        match task.poll()? {
            Boundary::Record => {
                task.context.validate_backend()?;
                task.recording();
                let mut backend = task.context.borrow_backend()?;
                let state = task
                    .staged
                    .as_mut()
                    .ok_or(ExecutorError::CompletionConsumed)?;
                let keep = self.keep as u64;
                if self.keep < self.branch.ids.len() {
                    let source = task
                        .source
                        .as_ref()
                        .ok_or(ExecutorError::CompletionConsumed)?;
                    let end = (self.layer + LAYERS_PER_STEP).min(state.layers.len());
                    for index in self.layer..end {
                        journal::restore(
                            &mut *backend,
                            &mut task.scratch,
                            &source.storage.layers[index],
                            &mut state.layers[index],
                            self.branch.saved[index],
                            keep,
                        )?;
                    }
                    self.layer = end;
                    if end < state.layers.len() {
                        return Ok(None);
                    }
                }
                state.length = task.context.checked_length(state.length, keep)?;
                state.reserve_tokens(self.keep)?;
                state
                    .tokens_mut()?
                    .extend_from_slice(&self.branch.ids[..self.keep]);
                let width = u64::from(task.context.config().vocab_size);
                let dest = state
                    .next_logits
                    .insert(Rc::new(overwrite_cache(&mut *backend, shape(1, width)?)?));
                let dest = Rc::get_mut(dest).ok_or(ExecutorError::BackendFailure(
                    "shared verification logits destination",
                ))?;
                let logits = self
                    .branch
                    .logits
                    .ok_or(ExecutorError::CompletionConsumed)?;
                backend.copy_rect_2d(
                    &mut dest.buffer,
                    task.scratch.buffer(logits)?,
                    RectCopy2d::new(keep - 1, 0, 0, 0, 1, width),
                )?;
                sample_epilogue(&mut *backend, state, None)?;
                state.sampled_id = Some(self.sampled);
                drop(backend);
                task.submit()?;
            }
            Boundary::Fenced => return task.publish().map(Some),
            Boundary::Pending => {}
            _ => return Err(ExecutorError::CompletionConsumed),
        }
        Ok(None)
    }
}

impl<B: InferenceOps> InferenceCompletion for VerifyCommit<B> {
    type Output = SequencePrefix<B>;
    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        let result = match self.advance() {
            Ok(None) => return CompletionPoll::Pending,
            Ok(Some(prefix)) => Ok(prefix),
            Err(error) => Err(error),
        };
        self.branch.submission.finish(result)
    }
    fn cancel(&mut self) -> Result<()> {
        self.branch.submission.cancel()
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn rejects_unaddressable_score_blocks() {
        assert!(super::readback_count(16, usize::MAX).is_err());
        assert!(super::readback_count(1, isize::MAX as usize).is_err());
    }
}
