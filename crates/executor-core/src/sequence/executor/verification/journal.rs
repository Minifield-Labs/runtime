//! Restore only the overwritten history needed by a shorter branch. Saved
//! indices are live scratch slots owned by the original submission.

use super::super::{
    ExecutorError, InferenceOps, LayerCache, RectCopy2d, Result, Tensor,
    scratch::{Scratch, compute, compute_pair},
    shape,
};
use super::Saved;

pub(super) fn restore<B: InferenceOps>(
    backend: &mut B,
    scratch: &mut Scratch<B::Buffer>,
    source: &LayerCache<B>,
    target: &mut LayerCache<B>,
    saved: Saved,
    keep: u64,
) -> Result<()> {
    match (source, target, saved) {
        (
            LayerCache::Attention { length: old, .. },
            LayerCache::Attention { key, value, length },
            slots,
        ) => {
            let end = old
                .checked_add(keep)
                .ok_or(ExecutorError::Overflow("verification attention length"))?;
            // The complete branch's active length is already capped at W-1.
            // No saved slots means a full/in-place cache or a zero-length tail.
            *length = end.min(*length);
            if let Saved::Sliding(k, v) = slots {
                let tail = RectCopy2d::new(end - *length, 0, 0, 0, *length, key.shape.dim(1)?);
                backend.copy_rect_2d(&mut key.buffer, scratch.buffer(k)?, tail)?;
                backend.copy_rect_2d(&mut value.buffer, scratch.buffer(v)?, tail)?;
            }
            Ok(())
        }
        (LayerCache::Conv { history: base }, LayerCache::Conv { history }, Saved::Conv(slot)) => {
            convolution(backend, scratch, base, history, slot, keep)
        }
        (LayerCache::Conv { .. }, LayerCache::Conv { history }, Saved::None)
            if history.shape.dim(0)? == 0 =>
        {
            Ok(())
        }
        _ => Err(ExecutorError::BackendFailure(
            "inconsistent verification journal",
        )),
    }
}

fn convolution<B: InferenceOps>(
    backend: &mut B,
    scratch: &mut Scratch<B::Buffer>,
    base: &Tensor<B>,
    history: &mut Tensor<B>,
    projection: usize,
    keep: u64,
) -> Result<()> {
    let rows = history.shape.dim(0)?;
    let hidden = history.shape.dim(1)?;
    let new = keep.min(rows);
    let old = rows - new;
    if old != 0 {
        backend.copy_rect_2d(
            &mut history.buffer,
            &base.buffer,
            RectCopy2d::new(new, 0, 0, 0, old, hidden),
        )?;
    }
    let extent = shape(new, hidden)?;
    let (b, v) = compute_pair(backend, scratch, [extent; 2], |backend, b, v, s| {
        let input = s.buffer(projection)?;
        backend.copy_rect_2d(b, input, RectCopy2d::new(keep - new, 0, 0, 0, new, hidden))?;
        backend.copy_rect_2d(
            v,
            input,
            RectCopy2d::new(keep - new, 2 * hidden, 0, 0, new, hidden),
        )
    })?;
    if old == 0 {
        backend.multiply(&mut history.buffer, scratch.buffer(b)?, scratch.buffer(v)?)?;
    } else {
        let u = compute(backend, scratch, extent, |backend, out, s| {
            backend.multiply(out, s.buffer(b)?, s.buffer(v)?)
        })?;
        backend.copy_rect_2d(
            &mut history.buffer,
            scratch.buffer(u)?,
            RectCopy2d::new(0, 0, old, 0, new, hidden),
        )?;
        scratch.release(u)?;
    }
    scratch.release(b)?;
    scratch.release(v)
}
