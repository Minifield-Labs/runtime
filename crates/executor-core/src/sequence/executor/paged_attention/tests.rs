//! Exercise the cache transfers without paying for quadratic prompt attention.

use super::super::pages::{PAGE_ROWS, Pages, counts};
use super::{
    ExecutorError, GqaSpec, LayerCache, Result, Scratch, append_attention, causal_attention,
    gather, scatter, shape,
};
use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::ResourceLimits;

fn backend() -> CpuBackend {
    CpuBackend::new(
        1,
        ResourceLimits {
            max_allocation_bytes: 1 << 20,
            max_total_bytes: 2 << 20,
            max_pending_operations: 16,
        },
    )
}

#[test]
fn block_attention_sees_the_current_tail_and_preserves_shared_history() -> Result<()> {
    let mut backend = backend();
    let spec = GqaSpec::new(1, 1, 1)?;
    // Zero scores make each result the mean over exactly the visible rows.
    let mut first = |cache: &mut LayerCache<CpuBackend>, values: &[f32], causal| -> Result<f32> {
        let mut scratch = Scratch::default();
        let extent = shape(values.len() as u64, 1)?;
        let zero = scratch.zeroed(&mut backend, extent)?;
        let value = scratch.upload(&mut backend, extent, values)?;
        let projections = [zero, zero, value];
        let output = if causal {
            causal_attention(
                &mut backend,
                &mut scratch,
                cache,
                (&mut None, 0),
                projections,
                extent,
                spec,
            )?
        } else {
            append_attention(&mut backend, &mut scratch, cache, projections, extent, spec)?
        };
        Ok(scratch.buffer(output)?.as_slice()[0])
    };
    let empty = || LayerCache::Attention {
        pages: Pages::new(PAGE_ROWS + 2, 1),
        length: 0,
    };
    let rows = u16::try_from(PAGE_ROWS).map_err(|_| ExecutorError::Overflow("test page size"))?;
    let mut prefix = vec![0.0; usize::from(rows) - 2];
    prefix.push(1.0);
    let mut base = empty();
    assert!(first(&mut empty(), &prefix, true)?.abs() < f32::EPSILON);
    let page = f32::from(rows);
    assert!((first(&mut base, &prefix, false)? - 1.0 / (page - 1.0)).abs() < 1e-6);
    let LayerCache::Attention { pages, length } = base else {
        return Err(ExecutorError::InvalidArgument("expected attention cache"));
    };
    let fork = || LayerCache::Attention {
        pages: pages.branch(),
        length,
    };
    let mut branches = [(fork(), 2.0), (fork(), -4.0)];
    for (branch, tail) in &mut branches {
        let mean = first(branch, &[*tail, 2.0], false)?;
        assert!((mean - (3.0 + *tail) / (page + 1.0)).abs() < 1e-6);
    }
    for (mut branch, tail) in branches {
        let sum = 3.0 + tail;
        assert!(matches!(
            first(&mut branch, &[8.0, 9.0], false),
            Err(ExecutorError::OutOfBounds(_))
        ));
        assert!((first(&mut branch, &[0.0], false)? - sum / (page + 2.0)).abs() < 1e-6);
    }
    Ok(())
}

#[test]
fn gather_wraps_across_a_short_final_page_in_chronological_order() -> Result<()> {
    let mut backend = backend();
    let mut pages = Pages::new(PAGE_ROWS + 3, 1);
    let start = PAGE_ROWS - 2;
    let end = start + 7;
    let extent = shape(end - start, 1)?;
    let keys = backend.upload_f32(extent, &[1., 2., 3., 4., 5., 6., 7.])?;
    let values = backend.upload_f32(extent, &[-1., -2., -3., -4., -5., -6., -7.])?;
    scatter(
        &mut backend,
        &mut pages,
        start,
        start..end,
        [&keys, &values],
        None,
    )?;
    pages.end = end;

    let mut k = backend.allocate_f32(extent)?;
    let mut v = backend.allocate_f32(extent)?;
    gather(&backend, &pages, start, &mut k, &mut v)?;
    assert_eq!(k.as_slice(), keys.as_slice());
    assert_eq!(v.as_slice(), values.as_slice());
    Ok(())
}

#[test]
#[allow(clippy::expect_used)]
fn stepped_prefill_reduces_gather_copies_through_sequential_decode() {
    const QUANTUM: u16 = 32;
    const PROMPT: u64 = 4096;
    const CAPACITY: u64 = PROMPT + PAGE_ROWS + 3;
    let mut backend = backend();
    let extent = shape(CAPACITY, 1).expect("extent");
    let keys: Vec<_> = (1..=CAPACITY)
        .map(|i| f32::from(u16::try_from(i).expect("row")))
        .collect();
    let values: Vec<_> = keys.iter().map(|x| -x).collect();
    let key = backend.upload_f32(extent, &keys).expect("keys");
    let value = backend.upload_f32(extent, &values).expect("values");
    let mut stepped = Pages::new(CAPACITY, 1);
    let mut independent = Pages::new(CAPACITY, 1);
    let append = |backend: &mut CpuBackend, pages: &mut Pages<CpuBackend>, start, end| {
        let mut next = pages.branch();
        scatter(backend, &mut next, 0, 0..end, [&key, &value], Some(start)).expect("scatter");
        next.end = end;
        next.confirmed();
        *pages = next;
    };
    // Same quanta, either one request or independently published prefixes.
    for start in (0..PROMPT).step_by(usize::from(QUANTUM)) {
        let end = start + u64::from(QUANTUM);
        append(&mut backend, &mut stepped, 0, end);
        append(&mut backend, &mut independent, start, end);
    }
    for end in PROMPT..CAPACITY {
        let mut measure = |pages: &Pages<CpuBackend>| {
            let mut k = backend.allocate_f32(extent).expect("working keys");
            let mut v = backend.allocate_f32(extent).expect("working values");
            let before = counts().1;
            gather(&backend, pages, 0, &mut k, &mut v).expect("gather");
            let copies = counts().1 - before;
            let n = usize::try_from(end).expect("position");
            assert_eq!(&k.as_slice()[..n], &keys[..n]);
            assert_eq!(&v.as_slice()[..n], &values[..n]);
            copies
        };
        let packed = measure(&stepped);
        let separate = measure(&independent);
        assert!(packed < separate, "row {end}: {packed} vs {separate}");
        append(&mut backend, &mut stepped, end, end + 1);
        append(&mut backend, &mut independent, end, end + 1);
    }
}
