//! Restore only the overwritten history needed by a shorter branch. Saved
//! indices are live scratch slots owned by the original submission.

use super::super::{
    ExecutorError, InferenceOps, LayerCache, Rc, RectCopy2d, Result, Tensor, paged_attention,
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
            LayerCache::Attention {
                pages: base,
                length: old,
            },
            LayerCache::Attention { pages, length },
            slots,
        ) => {
            let end = base
                .end
                .checked_add(keep)
                .ok_or(ExecutorError::Overflow("verification attention length"))?;
            // The first fence has completed: release rejected pages and write
            // only the accepted suffix onto the immutable original table.
            *pages = base.branch();
            *length = (*old + keep).min(*length);
            if let Saved::Sliding(k, v) = slots {
                paged_attention::scatter(
                    backend,
                    pages,
                    base.end,
                    end - *length..end,
                    [scratch.buffer(k)?, scratch.buffer(v)?],
                    // The journal contains only new rows, never a full slab.
                    None,
                )?;
            }
            pages.end = end;
            Ok(())
        }
        (LayerCache::Conv { history: base }, LayerCache::Conv { history }, Saved::Conv(slot)) => {
            let history = Rc::get_mut(history).ok_or(ExecutorError::BackendFailure(
                "shared convolution destination",
            ))?;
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
