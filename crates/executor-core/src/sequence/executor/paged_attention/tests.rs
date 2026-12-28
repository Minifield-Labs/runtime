//! Exercise the cache transfers without paying for quadratic prompt attention.

use super::super::pages::{PAGE_ROWS, Pages, counts};
use super::{gather, scatter, shape};
use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::ResourceLimits;

#[test]
#[allow(clippy::expect_used)]
fn stepped_prefill_reduces_gather_copies_through_sequential_decode() {
    const QUANTUM: u16 = 32;
    const PROMPT: u64 = 4096;
    const CAPACITY: u64 = PROMPT + PAGE_ROWS + 3;
    let mut backend = CpuBackend::new(
        1,
        ResourceLimits {
            max_allocation_bytes: 1 << 20,
            max_total_bytes: 2 << 20,
            max_pending_operations: 16,
        },
    );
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
