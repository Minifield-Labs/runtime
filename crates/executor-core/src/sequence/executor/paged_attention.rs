//! Adapt the chronological contiguous GQA contract to circular, shared pages.
//! Only the attention operation uses a flat working pair. `RoPE` positions remain
//! absolute; GQA sees the old active rows followed by the entire new chunk.

use super::{
    ExecutorError, InferenceOps, LayerCache, RectCopy2d, Result, Shape,
    execution::{DecodeOps, dispatch},
    pages::{PAGE_ROWS, Page, Pages, SLAB_ROWS},
    scratch::{Scratch, compute, compute_pair},
    shape,
    verification::Saved,
};
use minifield_engine_api::GqaSpec;
use std::ops::Range;

#[cfg(test)]
mod tests;

fn copy<B: InferenceOps>(
    backend: &B,
    destination: [&mut B::Buffer; 2],
    source: [&B::Buffer; 2],
    rect: RectCopy2d,
) -> Result<()> {
    for (out, input) in destination.into_iter().zip(source) {
        backend.copy_rect_2d(out, input, rect)?;
        #[cfg(test)]
        super::pages::copied();
    }
    Ok(())
}

// Each call stops at both the page boundary and the physical end of the ring.
fn span(row: u64, end: u64, capacity: u64) -> (u64, u64, u64) {
    let physical = row % capacity;
    let offset = physical % PAGE_ROWS;
    let rows = (end - row).min(PAGE_ROWS - offset).min(capacity - physical);
    (physical / PAGE_ROWS, offset, rows)
}

fn gather<B: InferenceOps>(
    backend: &B,
    pages: &Pages<B>,
    start: u64,
    key: &mut B::Buffer,
    value: &mut B::Buffer,
) -> Result<()> {
    let next = |row: &mut u64| -> Result<_> {
        let physical = *row % pages.capacity;
        let page = pages
            .page(physical / PAGE_ROWS)
            .ok_or(ExecutorError::InvalidArgument(
                "missing live attention page",
            ))?;
        let extent = page.key.shape.dim(0)?;
        let offset = physical % extent.max(PAGE_ROWS);
        let rows = (pages.end - *row).min(extent - offset);
        let rect = RectCopy2d::new(offset, 0, *row - start, 0, rows, pages.width);
        *row += rows;
        Ok(([&page.key.buffer, &page.value.buffer], rect))
    };

    let mut row = start;
    while row < pages.end {
        let mut pairs = [next(&mut row)?; 3];
        let mut count = 1;
        while count < pairs.len() && row < pages.end {
            pairs[count] = next(&mut row)?;
            count += 1;
        }
        backend.copy_rect_pairs([key, value], &pairs[..count])?;
        #[cfg(test)]
        for _ in 0..2 * count {
            super::pages::copied();
        }
    }
    Ok(())
}

// A shared page can contain survivors on either side of a wrapped write. Only
// intersect the two physical intervals with this page, not the whole table.
fn preserve<B: InferenceOps>(
    backend: &B,
    target: &mut Page<B>,
    source: &Page<B>,
    old: Range<u64>,
    index: u64,
    capacity: u64,
) -> Result<()> {
    let first = old.start % capacity;
    let count = old.end - old.start;
    let before_wrap = count.min(capacity - first);
    let base = index * PAGE_ROWS;
    let limit = base + target.key.shape.dim(0)?;
    for range in [first..first + before_wrap, 0..count - before_wrap] {
        let start = base.max(range.start);
        let end = limit.min(range.end);
        if start < end {
            let offset = start - base;
            copy(
                backend,
                [&mut target.key.buffer, &mut target.value.buffer],
                [&source.key.buffer, &source.value.buffer],
                RectCopy2d::new(offset, 0, offset, 0, end - start, target.key.shape.dim(1)?),
            )?;
        }
    }
    Ok(())
}

pub(super) fn scatter<B: InferenceOps>(
    backend: &mut B,
    pages: &mut Pages<B>,
    working_start: u64,
    live: Range<u64>,
    pair: [&B::Buffer; 2],
    prefill_start: Option<u64>,
) -> Result<()> {
    let (capacity, width, previous) = (pages.capacity, pages.width, pages.end);
    let mut row = previous.max(live.start);
    while row < live.end {
        // Full attention already gathered every row into the working pair.
        // Seal each completed leaf once, never repacking a published prefix.
        let base = row - row % SLAB_ROWS;
        if prefill_start.is_some_and(|start| start <= base) && live.end - base >= SLAB_ROWS {
            let slab = pages.seal(backend, base)?;
            copy(
                backend,
                [&mut slab.key.buffer, &mut slab.value.buffer],
                pair,
                RectCopy2d::new(base - working_start, 0, 0, 0, SLAB_ROWS, width),
            )?;
            row = base + SLAB_ROWS;
            continue;
        }
        let (index, offset, rows) = span(row, live.end, capacity);
        let (page, displaced) = pages.writable(backend, index)?;
        if live.start < previous
            && let Some(source) = displaced
        {
            preserve(backend, page, source, live.start..previous, index, capacity)?;
        }
        copy(
            backend,
            [&mut page.key.buffer, &mut page.value.buffer],
            pair,
            RectCopy2d::new(row - working_start, 0, offset, 0, rows, width),
        )?;
        row += rows;
    }
    Ok(())
}

fn working_range(previous: u64, active: u64, rows: u64) -> Result<Range<u64>> {
    let start = previous
        .checked_sub(active)
        .ok_or(ExecutorError::InvalidArgument("invalid attention origin"))?;
    let end = previous.checked_add(rows).ok_or(ExecutorError::Overflow(
        "attention working extent overflows u64",
    ))?;
    Ok(start..end)
}

// Every query sees the same memory. Unlike causal GQA, cross GQA reads
// the entire supplied extent, so never round the working pair up to capacity.
pub(super) fn append_attention<B: InferenceOps>(
    backend: &mut B,
    scratch: &mut Scratch<B::Buffer>,
    layer: &mut LayerCache<B>,
    [query, key, value]: [usize; 3],
    extent: Shape,
    spec: GqaSpec,
) -> Result<usize> {
    let LayerCache::Attention { pages, length } = layer else {
        return Err(ExecutorError::InvalidArgument(
            "expected F32 attention cache",
        ));
    };
    let rows = extent.dim(0)?;
    let Range { start, end } = working_range(pages.end, *length, rows)?;
    if start != 0 || end > pages.capacity {
        return Err(ExecutorError::OutOfBounds("invalid full attention extent"));
    }
    let (k, v) = if pages.end == 0 {
        (key, value)
    } else {
        let memory = shape(end, pages.width)?;
        compute_pair(backend, scratch, [memory; 2], |b, k, v, s| {
            gather(b, pages, 0, k, v)?;
            copy(
                b,
                [k, v],
                [s.buffer(key)?, s.buffer(value)?],
                RectCopy2d::new(0, 0, pages.end, 0, rows, pages.width),
            )
        })?
    };
    let output = compute(backend, scratch, extent, |b, out, s| {
        b.cross_gqa(out, s.buffer(query)?, s.buffer(k)?, s.buffer(v)?, spec)
    })?;
    let previous = pages.end;
    if previous != 0 {
        scratch.release(k)?;
        scratch.release(v)?;
    }
    scatter(
        backend,
        pages,
        previous,
        0..end,
        [scratch.buffer(key)?, scratch.buffer(value)?],
        Some(previous),
    )?;
    pages.end = end;
    *length = end;
    Ok(output)
}

pub(super) fn causal_attention<B: InferenceOps>(
    backend: &mut B,
    scratch: &mut Scratch<B::Buffer>,
    layer: &mut LayerCache<B>,
    (verification, index): (&mut Option<DecodeOps<'_, B>>, usize),
    [query, key, value]: [usize; 3],
    extent: Shape,
    spec: GqaSpec,
) -> Result<usize> {
    if let LayerCache::Packed(cache) = layer {
        return compute(backend, scratch, extent, |b, out, s| {
            cache.attend(
                b,
                out,
                [s.buffer(query)?, s.buffer(key)?, s.buffer(value)?],
                extent.dim(0)?,
                spec,
                verification
                    .as_mut()
                    .filter(|ops| ops.saved.is_none())
                    .map(|ops| &mut *ops.status),
            )
        });
    }
    let LayerCache::Attention { pages, length } = layer else {
        return Err(ExecutorError::InvalidArgument("expected attention cache"));
    };
    let rows = extent.dim(0)?;
    let Range { start, end } = working_range(pages.end, *length, rows)?;
    let total = end - start;
    let retained = spec
        .window_size()
        .map_or(total, |window| total.min(u64::from(window - 1)));
    if let Some(saved) = verification
        .as_mut()
        .and_then(|ops| ops.saved.as_deref_mut())
        && rows > 1
        && retained != 0
    {
        // Keep just the projected suffix, not the entire gathered history.
        saved[index] = Saved::Sliding(key, value);
    }
    let capacity = pages.capacity;
    if !scratch.discard_cache && start == 0 && retained == total && total <= PAGE_ROWS.min(capacity)
    {
        let (page, displaced) = pages.writable(backend, 0)?;
        if let Some(source) = displaced {
            preserve(backend, page, source, 0..*length, 0, capacity)?;
        }
        let output = compute(backend, scratch, extent, |b, out, s| {
            dispatch!(
                verification,
                b,
                causal_gqa,
                out,
                s.buffer(query)?,
                s.buffer(key)?,
                s.buffer(value)?,
                &mut page.key.buffer,
                &mut page.value.buffer,
                length,
                spec,
            )
        })?;
        pages.end = end;
        return Ok(output);
    }

    // A known-token append records one query per poll. Reserve the largest
    // required extent once, rather than parking a new pair at each length.
    let bound = scratch.attention_rows;
    let cache_shape = shape(total.max(bound), pages.width)?;
    let (output, (k, v)) = scratch.record(backend, extent, |backend, out, scratch| {
        if bound > total {
            scratch.reserve_initialized_pair(backend, cache_shape)?;
        }
        compute_pair(backend, scratch, [cache_shape; 2], |b, k, v, s| {
            gather(b, pages, start, k, v)?;
            let mut local = *length;
            dispatch!(
                verification,
                b,
                causal_gqa,
                out,
                s.buffer(query)?,
                s.buffer(key)?,
                s.buffer(value)?,
                k,
                v,
                &mut local,
                spec,
            )
        })
    })?;
    if !scratch.discard_cache {
        let prefill_start = spec
            .window_size()
            .is_none()
            .then_some(scratch.prefill_start.unwrap_or(pages.end));
        scatter(
            backend,
            pages,
            start,
            end - retained..end,
            [scratch.buffer(k)?, scratch.buffer(v)?],
            prefill_start,
        )?;
        pages.end = end;
        *length = retained;
    }
    scratch.release(k)?;
    scratch.release(v)?;
    Ok(output)
}
