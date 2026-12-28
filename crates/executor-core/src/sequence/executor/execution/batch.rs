//! Independent one-position causal rows. Only the stateful middle of each
//! branch needs to leave the shared activation matrix.

use super::super::batch::{BatchInput, MAX_DECODE_BATCH, Row};
use super::{
    DecodeBatchOps, DecodeOps, ExecutorError, InferenceOps, Mode, ModelContext, PrefixStorage,
    Recorder, RectCopy2d, Result, Scratch, Shape, Submission, TokenIds, VerificationStatus,
    compute, head_linear, shape,
};

pub(super) fn slice<B: InferenceOps>(
    backend: &mut B,
    scratch: &mut Scratch<B::Buffer>,
    matrix: usize,
    row: u64,
    width: u64,
) -> Result<usize> {
    compute(backend, scratch, shape(1, width)?, |b, out, s| {
        b.copy_rect_2d(
            out,
            s.buffer(matrix)?,
            RectCopy2d::new(row, 0, 0, 0, 1, width),
        )
    })
}

impl<'a, B: InferenceOps> Recorder<'a, B> {
    pub(in crate::sequence::executor) fn batched(
        context: &'a ModelContext<B>,
        backend: &'a mut B,
        scratch: &'a mut Scratch<B::Buffer>,
        members: &'a mut [Submission<B>],
        positions: &'a [u64],
        status: &'a mut VerificationStatus,
    ) -> Self
    where
        B: DecodeBatchOps,
    {
        Self {
            backend,
            weights: &context.weights,
            context: Some(context),
            scratch,
            mode: Mode::BatchedCausal { members, positions },
            verification: Some(DecodeOps::new(status, None)),
            rows: positions.len() as u64,
        }
    }

    pub(super) fn mixed(&mut self, rows: &[Row<B>], extent: Shape) -> Result<usize> {
        let mut ids = [0; MAX_DECODE_BATCH];
        let mut count = 0;
        for row in rows {
            if let BatchInput::Token(id) = row.input {
                ids[count] = id;
                count += 1;
            }
        }
        let width = extent.dim(1)?;
        let tokens = (count != 0)
            .then(|| self.gather(TokenIds::Host(&ids[..count]), shape(count as u64, width)?))
            .transpose()?;
        if let Some(input) = tokens
            && count == rows.len()
        {
            return Ok(input);
        }
        if let [
            Row {
                input: BatchInput::Embedding(values),
                ..
            },
        ] = rows
        {
            return self.scratch.upload(self.backend, extent, values);
        }
        let (matrix, ()) = self.scratch.record(self.backend, extent, |b, out, s| {
            let mut next = 0;
            for (index, row) in rows.iter().enumerate() {
                let (input, source) = match &row.input {
                    BatchInput::Token(_) => {
                        let source = next;
                        next += 1;
                        (tokens.ok_or(ExecutorError::MissingRequiredTensor)?, source)
                    }
                    BatchInput::Embedding(values) => (s.upload(b, shape(1, width)?, values)?, 0),
                };
                b.copy_rect_2d(
                    out,
                    s.buffer(input)?,
                    RectCopy2d::new(source, 0, index as u64, 0, 1, width),
                )?;
                if Some(input) != tokens {
                    s.release(input)?;
                }
            }
            Ok(())
        })?;
        if let Some(input) = tokens {
            self.scratch.release(input)?;
        }
        Ok(matrix)
    }

    pub(super) fn mix_rows(
        &mut self,
        width: u64,
        mut apply: impl FnMut(
            &mut B,
            &mut Scratch<B::Buffer>,
            &mut PrefixStorage<B>,
            u64,
            DecodeOps<'_, B>,
        ) -> Result<usize>,
    ) -> Result<usize> {
        let Mode::BatchedCausal { members, .. } = &mut self.mode else {
            unreachable!()
        };
        let ops = self
            .verification
            .as_mut()
            .ok_or(ExecutorError::CompletionConsumed)?;
        let (matrix, ()) =
            self.scratch
                .record(self.backend, shape(self.rows, width)?, |b, out, s| {
                    let mut zero = None;
                    for (i, member) in members.iter_mut().enumerate() {
                        let row = i as u64;
                        let result = if ops.status.check(i).is_err() {
                            // Failed rows cannot advance any more private state, but shared
                            // projections still require fully initialized finite inputs.
                            if let Some(slot) = zero {
                                slot
                            } else {
                                let len = usize::try_from(width)
                                    .map_err(|_| ExecutorError::Overflow("mix width"))?;
                                *zero.insert(s.upload(b, shape(1, width)?, &vec![0.; len])?)
                            }
                        } else {
                            let state = member
                                .staged
                                .as_mut()
                                .ok_or(ExecutorError::CompletionConsumed)?;
                            let mut local = VerificationStatus::default();
                            let slot = apply(b, s, state, row, ops.local(&mut local))?;
                            if let Err(error) = local.check(0) {
                                ops.status.record(i, error)?;
                            }
                            slot
                        };
                        b.copy_rect_2d(
                            out,
                            s.buffer(result)?,
                            RectCopy2d::new(0, 0, row, 0, 1, width),
                        )?;
                        if Some(result) != zero {
                            s.release(result)?;
                        }
                    }
                    if let Some(slot) = zero {
                        s.release(slot)?;
                    }
                    Ok(())
                })?;
        Ok(matrix)
    }

    // A one-row destination was already admitted for each prefix. Use it
    // directly if there is no room for an additional compact score matrix.
    fn individual_scores(&mut self, normalized: usize, recipients: &[usize]) -> Result<()> {
        let Mode::BatchedCausal { members, .. } = &mut self.mode else {
            unreachable!()
        };
        let ops = self
            .verification
            .as_mut()
            .ok_or(ExecutorError::CompletionConsumed)?;
        let role = self.weights.output_role();
        let width = u64::from(self.weights.output_width());
        let hidden = u64::from(self.weights.config().hidden_size);
        for (to, &i) in recipients.iter().enumerate() {
            let state = members[i]
                .staged
                .as_mut()
                .ok_or(ExecutorError::CompletionConsumed)?;
            let out = &mut state.next_logits.logits_mut(self.backend, width)?.buffer;
            let input = if self.rows == 1 {
                normalized
            } else {
                slice(self.backend, self.scratch, normalized, i as u64, hidden)?
            };
            let row = self.scratch.buffer(input)?;
            if let Some(head) = self.weights.prepared_head(self.backend, role)? {
                self.backend.bitplane_linear(out, row, head)?;
            } else {
                let mut local = VerificationStatus::default();
                head_linear(
                    self.backend,
                    out,
                    row,
                    &self.weights.resolve(role)?,
                    &mut Some(ops.local(&mut local)),
                )?;
                if let Err(error) = local.check(0) {
                    ops.status.record(to, error)?;
                }
            }
            if input != normalized {
                self.scratch.release(input)?;
            }
        }
        Ok(())
    }

    /// Score the compact recipient list. The status of this recorder is indexed
    /// by recipient, not by backbone position.
    pub(in crate::sequence::executor) fn batch_scores(
        mut self,
        normalized: usize,
        recipients: &[usize],
    ) -> Result<Option<usize>> {
        if recipients.is_empty() {
            return Ok(None);
        }
        let hidden = u64::from(self.weights.config().hidden_size);
        let width = u64::from(self.weights.output_width());
        let n = recipients.len() as u64;
        if n == 1 {
            self.individual_scores(normalized, recipients)?;
            return Ok(None);
        }
        let reserved = match self.scratch.reserve_output(self.backend, shape(n, width)?) {
            Ok(slot) => slot,
            Err(ExecutorError::ResourceLimit(_)) => {
                self.individual_scores(normalized, recipients)?;
                return Ok(None);
            }
            Err(error) => return Err(error),
        };
        let input = if self.rows == n {
            normalized
        } else {
            compute(
                self.backend,
                self.scratch,
                shape(n, hidden)?,
                |b, out, s| {
                    for (to, &from) in recipients.iter().enumerate() {
                        b.copy_rect_2d(
                            out,
                            s.buffer(normalized)?,
                            RectCopy2d::new(from as u64, 0, to as u64, 0, 1, hidden),
                        )?;
                    }
                    Ok(())
                },
            )?
        };
        self.rows = n;
        self.scratch.release(reserved)?;
        let scores = self.project_scores(input)?;
        let Mode::BatchedCausal { members, .. } = self.mode else {
            unreachable!()
        };
        for (from, &i) in recipients.iter().enumerate() {
            let state = members[i]
                .staged
                .as_mut()
                .ok_or(ExecutorError::CompletionConsumed)?;
            let out = state.next_logits.logits_mut(self.backend, width)?;
            self.backend.copy_rect_2d(
                &mut out.buffer,
                self.scratch.buffer(scores)?,
                RectCopy2d::new(from as u64, 0, 0, 0, 1, width),
            )?;
        }
        Ok(Some(scores))
    }
}
