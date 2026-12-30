//! Immutable time-major slices. Only the current attention layer needs a packed copy.

use crate::session::media::{Device, Tensor};
use minifield_engine_api::{AllocationClass, EncoderOps, ExecutorError, RectCopy2d, Result};
use std::rc::Rc;

fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .ok_or(ExecutorError::Overflow("history rows"))
}

// The destination extent is the checked sum of the slices. InferenceOps pins
// both operands of each queued rectangle until the submission retires, even
// if a later rectangle fails or the candidate history is dropped.
fn copy_rows<'a, B: EncoderOps>(
    backend: &B,
    output: &mut B::Buffer,
    width: u64,
    pieces: impl Iterator<Item = (&'a B::Buffer, u64, u64)>,
) -> Result<()>
where
    B::Buffer: 'a,
{
    let mut dest = 0;
    for (input, start, rows) in pieces {
        if rows != 0 {
            backend.copy_rect_2d(
                output,
                input,
                RectCopy2d::new(start, 0, dest, 0, rows, width),
            )?;
            dest += rows;
        }
    }
    Ok(())
}

pub(crate) fn join<B: EncoderOps>(
    d: &mut Device<'_, B>,
    width: u64,
    pieces: &[(&B::Buffer, u64, u64)],
    class: AllocationClass,
) -> Result<Tensor<B>> {
    let rows = pieces.iter().try_fold(0, |n, piece| add(n, piece.2))?;
    if rows == 0 || width == 0 {
        return Err(ExecutorError::InvalidArgument("empty row join"));
    }
    d.make(&[rows, width], class, |backend, out| {
        copy_rows(backend, out, width, pieces.iter().copied())
    })
}

/// Pack only the visible causal suffix. Missing left context is implicit padding.
pub(crate) fn tail<B: EncoderOps>(
    d: &mut Device<'_, B>,
    old: Option<&B::Buffer>,
    old_rows: u64,
    fresh: &B::Buffer,
    fresh_rows: u64,
    width: u64,
    cap: u64,
) -> Result<(Tensor<B>, u64)> {
    let right = fresh_rows.min(cap);
    let left = old_rows.min(cap - right);
    let last = (fresh, fresh_rows - right, right);
    let class = AllocationClass::Cache;
    let result = if left == 0 {
        join(d, width, &[last], class)?
    } else {
        let old = old.ok_or(ExecutorError::InvalidArgument("missing causal history"))?;
        join(d, width, &[(old, old_rows - left, left), last], class)?
    };
    Ok((result, left + right))
}

pub(crate) struct History<B: EncoderOps> {
    spans: Vec<(Tensor<B>, u64, u64)>,
    rows: u64,
}

impl<B: EncoderOps> Default for History<B> {
    fn default() -> Self {
        Self {
            spans: Vec::new(),
            rows: 0,
        }
    }
}

impl<B: EncoderOps> Clone for History<B> {
    fn clone(&self) -> Self {
        Self {
            spans: self.spans.clone(),
            rows: self.rows,
        }
    }
}

impl<B: EncoderOps> History<B> {
    pub(crate) fn rows(&self) -> u64 {
        self.rows
    }

    fn ordered<'a>(
        &'a self,
        fresh: &'a Tensor<B>,
        rows: u64,
        fresh_first: bool,
    ) -> impl Iterator<Item = (&'a Tensor<B>, u64, u64)> {
        let new = (fresh, 0, rows);
        let old = self
            .spans
            .iter()
            .map(|(tensor, start, n)| (tensor, *start, *n));
        fresh_first
            .then_some(new)
            .into_iter()
            .chain(old)
            .chain((!fresh_first).then_some(new))
    }

    pub(crate) fn with_fresh(
        &self,
        d: &mut Device<'_, B>,
        fresh: &Tensor<B>,
        rows: u64,
        width: u64,
        fresh_first: bool,
    ) -> Result<Tensor<B>> {
        if self.rows == 0 {
            return Ok(Rc::clone(fresh));
        }
        let shape = [add(self.rows, rows)?, width];
        d.make(&shape, AllocationClass::Scratch, |backend, out| {
            let pieces = self
                .ordered(fresh, rows, fresh_first)
                .map(|(tensor, start, n)| (tensor.as_ref(), start, n));
            copy_rows(backend, out, width, pieces)
        })
    }

    /// Keep the first `prefix` and last `recent` rows in attention order,
    /// not necessarily chronological order. Only the middle can be removed.
    pub(crate) fn push(
        &self,
        fresh: &Tensor<B>,
        rows: u64,
        fresh_first: bool,
        prefix: u64,
        recent: u64,
    ) -> Result<Self> {
        let total = add(self.rows, rows)?;
        let kept = total.min(add(prefix, recent)?);
        let mut spans = Vec::with_capacity(self.spans.len() + 1);
        let mut offset = 0;
        let head_end = if kept == total { total } else { prefix };
        let tail_start = head_end + (total - kept);
        for (tensor, start, n) in self.ordered(fresh, rows, fresh_first) {
            let head = head_end.saturating_sub(offset).min(n);
            if head != 0 {
                spans.push((Rc::clone(tensor), start, head));
            }
            let skip = tail_start.saturating_sub(offset);
            if skip < n {
                spans.push((Rc::clone(tensor), start + skip, n - skip));
            }
            offset += n;
        }
        Ok(Self { spans, rows: kept })
    }

    /// A prepend freezes the back of the history. If that suffix extends
    /// beyond the shared prompt, split the one incoming chunk that crosses
    /// its boundary. Only the moving front can then pin a partial allocation.
    pub(crate) fn push_front(
        &self,
        d: &mut Device<'_, B>,
        fresh: &Tensor<B>,
        rows: u64,
        width: u64,
        prefix: u64,
        recent: u64,
    ) -> Result<Self> {
        let missing = recent.saturating_sub(self.rows);
        if self.rows == 0 || missing == 0 || missing >= rows {
            return self.push(fresh, rows, true, prefix, recent);
        }
        let boundary = rows - missing;
        let front = prefix.min(boundary);
        let class = AllocationClass::Cache;
        let back = join(d, width, &[(fresh.as_ref(), boundary, missing)], class)?;
        let mut next = self.push(&back, missing, true, prefix, recent)?;
        if front != 0 {
            let head = join(d, width, &[(fresh.as_ref(), 0, front)], class)?;
            next.spans.insert(0, (head, 0, front));
            next.rows = add(next.rows, front)?;
        }
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use minifield_backend_cpu::CpuBackend;
    use minifield_engine_api::{ResourceLimits, Shape};

    #[test]
    fn synthesis_history_trims_in_attention_order_and_releases_evicted_rows() -> Result<()> {
        let mut backend = CpuBackend::new(
            1,
            ResourceLimits {
                max_allocation_bytes: 256,
                max_total_bytes: 4096,
                max_pending_operations: 8,
            },
        );
        let shape = Shape::new(&[2, 1])?;
        let mut pair = |a| {
            backend
                .upload_f32_classified(shape, &[a, a + 1.0], AllocationClass::Cache)
                .map(Rc::new)
        };
        let base = History::<CpuBackend>::default().push(&pair(0.0)?, 2, false, 2, 1)?;
        let mut appended = base.clone();
        let mut prepended = base.clone();
        let mut weak = None;
        for a in [2.0, 4.0, 6.0, 8.0] {
            let fresh = pair(a)?;
            weak.get_or_insert_with(|| Rc::downgrade(&fresh));
            appended = appended.push(&fresh, 2, false, 2, 1)?;
            prepended = prepended.push(&fresh, 2, true, 2, 1)?;
        }
        assert!(weak.and_then(|old| old.upgrade()).is_none());
        let fresh = pair(10.0)?;
        let no_tail = prepended.push(&fresh, 2, true, 1, 0)?;
        for (history, first, expected) in [
            (base, false, &[0., 1., 10., 11.][..]),
            (appended, false, &[0., 1., 9., 10., 11.]),
            (prepended, true, &[10., 11., 8., 9., 1.]),
            (no_tail, false, &[10., 10., 11.]),
        ] {
            let mut out = backend.allocate_f32(Shape::new(&[history.rows() + 2, 1])?)?;
            let pieces = history
                .ordered(&fresh, 2, first)
                .map(|(tensor, start, n)| (tensor.as_ref(), start, n));
            copy_rows(&backend, &mut out, 1, pieces)?;
            assert_eq!(out.as_slice(), expected);
        }
        Ok(())
    }
}
