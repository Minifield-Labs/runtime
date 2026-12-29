use super::{
    CpuBackend, GqaSpec, InferenceOps, MetalBackend, Shape, close, limits, metal, read, wait,
};
use minifield_engine_api::{KvBacking, KvLayout, KvOptions, KvPrecision, KvRead, KvSlot, KvWrite};

fn reserve(b: &MetalBackend, layout: KvLayout) -> KvSlot {
    let ops = b.kv_ops().expect("packed Metal");
    let slot = ops
        .reserve(
            layout,
            KvOptions {
                precision: KvPrecision::Int8G64,
                ..KvOptions::default()
            },
        )
        .expect("reserve");
    assert_eq!(ops.stats(&slot).expect("idle").physical_bytes, 0);
    ops.resize(&slot, layout.capacity()).expect("back pages");
    let stats = ops.stats(&slot).expect("stats");
    assert_eq!(stats.backing, KvBacking::Metal);
    assert_eq!(stats.physical_bytes, layout.capacity_bytes());
    assert_eq!(stats.table_bytes, u64::from(layout.pages()) * 8);
    slot
}

fn write(slot: &KvSlot, start: u32, rows: u32, input_offset: u32) -> KvWrite<'_> {
    KvWrite {
        slot,
        layer: 0,
        start,
        rows,
        input_offset,
    }
}

fn span(slot: &KvSlot, start: u32, rows: u32, window: Option<u32>) -> KvRead<'_> {
    KvRead {
        slot,
        layer: 0,
        first_visible: window.map_or(0, |w| (start + 1).saturating_sub(w)),
        query_start: start,
        rows,
        query_offset: start,
        output_offset: start,
    }
}

fn matrix(rows: u32, width: u32) -> Shape {
    Shape::new(&[rows.into(), width.into()]).expect("matrix")
}

// Every group has one explicit extremum. Choose the remaining values off the
// code grid, and keep a separated positive winner in each value head.
fn samples(n: u32, d: u32, values: bool) -> (Vec<f32>, Vec<f32>) {
    let mut original = Vec::new();
    let mut decoded = Vec::new();
    for group in 0..n * 2 * (d / 64) {
        let magnitude = if values && group % (d / 64) == 0 {
            0.981
        } else {
            0.51 + (group % 19) as f32 / 100.0
        };
        // All magnitudes / 127 have binary exponent -8, so the half ULP is 2^-18.
        let scale = (magnitude / 127.0 * 262_144.0_f32).round_ties_even() / 262_144.0;
        for lane in 0..64 {
            let x = if lane == 0 {
                if values { magnitude } else { -magnitude }
            } else {
                ((group * 53 + lane * 37 + group * lane) % 101) as f32 / 103.0 - 0.487
            };
            original.push(x);
            decoded.push((x / scale).round().clamp(-127., 127.) * scale);
        }
    }
    (original, decoded)
}

// Match the dense CPU reduction order, but compute each query/key dot once
// rather than recomputing it for each output channel. Reuse one score row.
fn dense_reference(spec: GqaSpec, query: &[f32], keys: &[f32], values: &[f32]) -> Vec<f32> {
    let dim = spec.query_heads().head_dim() as usize;
    let heads = spec.query_heads().heads() as usize;
    let stride = spec.key_value_heads().heads() as usize * dim;
    let scale = 1.0 / (dim as f32).sqrt();
    let tokens = query.len() / (heads * dim);
    let window = spec.window_size().map_or(tokens, |size| size as usize);
    let mut scores = Vec::with_capacity(window.min(tokens));
    let mut output = vec![0.; query.len()];
    for (index, (q, out)) in query
        .chunks_exact(dim)
        .zip(output.chunks_exact_mut(dim))
        .enumerate()
    {
        let end = index / heads + 1;
        let first = end.saturating_sub(window);
        let offset = (index % heads / spec.group_size() as usize) * dim;
        scores.clear();
        let mut maximum = f32::NEG_INFINITY;
        for row in first..end {
            let base = row * stride + offset;
            let mut dot = 0.;
            for (&a, &b) in q.iter().zip(&keys[base..base + dim]) {
                dot += a * b;
            }
            let score = dot * scale;
            maximum = maximum.max(score);
            scores.push(score);
        }
        let mut denominator = 0.;
        for score in &mut scores {
            *score = (*score - maximum).exp();
            denominator += *score;
        }
        for (row, &weight) in (first..end).zip(&scores) {
            let base = row * stride + offset;
            let probability = weight / denominator;
            for (sum, &value) in out.iter_mut().zip(&values[base..base + dim]) {
                *sum += probability * value;
            }
        }
    }
    output
}

fn dense(spec: GqaSpec, qs: Shape, ks: Shape, q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
    let mut cpu = CpuBackend::new(2, limits());
    let q = cpu.upload_f32(qs, q).expect("query");
    let k = cpu.upload_f32(ks, k).expect("keys");
    let v = cpu.upload_f32(ks, v).expect("values");
    let mut kc = cpu.allocate_f32(ks).expect("K cache");
    let mut vc = cpu.allocate_f32(ks).expect("V cache");
    let mut out = cpu.allocate_f32(qs).expect("output");
    cpu.causal_gqa(&mut out, &q, &k, &v, &mut kc, &mut vc, &mut 0, spec)
        .expect("dense oracle");
    read(&cpu, &out)
}

fn winners(x: &[f32], d: u32) -> Vec<usize> {
    x.chunks_exact(d as usize)
        .map(|row| (1..row.len()).fold(0, |i, j| if row[j] > row[i] { j } else { i }))
        .collect()
}

#[test]
#[ignore = "requires real native Metal"]
fn kv_prefill_incremental_and_wrapped_gqa() {
    let mut backend = metal();
    let mut direct = 0;
    for (i, n) in [1, 7, 8, 9, 47, 63, 64, 65, 127, 128, 129, 345]
        .into_iter()
        .enumerate()
    {
        let d = if n == 9 { 320 } else { [64, 128, 192][i % 3] };
        let window = if n == 345 {
            Some(256)
        } else {
            [None, Some(1), Some(5), Some(65), Some(256)][i % 5]
        };
        let mut spec = GqaSpec::new(4, 2, d).expect("GQA");
        if let Some(w) = window {
            spec = spec.with_window(w).expect("window");
        }
        let qs = matrix(n, 4 * d);
        let ks = matrix(n, 2 * d);
        let query: Vec<_> = (0..n * 4 * d)
            .map(|j| ((j * 7 % 57) as f32 - 28.) / 53.)
            .collect();
        let (keys, decoded_keys) = samples(n, d, false);
        let (values, decoded_values) = samples(n, d, true);
        let packed = dense_reference(spec, &query, &decoded_keys, &decoded_values);
        let original = dense_reference(spec, &query, &keys, &values);
        if n <= 8 {
            assert_eq!(
                packed,
                dense(spec, qs, ks, &query, &decoded_keys, &decoded_values)
            );
            assert_eq!(original, dense(spec, qs, ks, &query, &keys, &values));
        }
        let query = backend.upload_f32(qs, &query).expect("query");
        let keys = backend.upload_f32(ks, &keys).expect("keys");
        let values = backend.upload_f32(ks, &values).expect("values");
        for step in [n, 7] {
            let mut out = backend.allocate_f32(qs).expect("output");
            let layout = if let Some(w) = window
                && step < n
            {
                KvLayout::new((w + step - 1).min(n), 1, 2, d)
                    .expect("ring")
                    .with_circular()
            } else {
                KvLayout::new(n, 1, 2, d).expect("layout")
            };
            let slot = reserve(&backend, layout);
            let ops = backend.kv_ops().expect("packed Metal");
            for start in (0..n).step_by(step as usize) {
                let rows = step.min(n - start);
                ops.kv_append_int8(write(&slot, start, rows, start), &keys, &values)
                    .expect("direct");
                ops.causal_gqa_int8(&mut out, &query, span(&slot, start, rows, window), spec)
                    .expect("flash");
                direct += 1;
            }
            let got = read(&backend, &out);
            close(&packed, &got);
            for (&x, &y) in original.iter().zip(&got) {
                assert!((x - y).abs() <= 0.01 + 0.005 * x.abs());
            }
            assert_eq!(winners(&packed, d), winners(&got, d));
            assert_eq!(winners(&original, d), winners(&got, d));
        }
    }
    let counts = backend.dispatch_counts();
    assert_eq!(counts["kv_append_int8"], direct);
    assert_eq!(counts["attention_flash_int8"], direct);
    assert_eq!(counts.len(), 2);
}

#[test]
#[ignore = "requires real native Metal"]
fn kv_decode_preflight_preserves_history() -> minifield_engine_api::Result<()> {
    let mut gpu = metal();
    let mut other = metal();
    let cache = reserve(&gpu, KvLayout::new(64, 1, 1, 64)?);
    let shape = matrix(1, 64);
    let spec = GqaSpec::new(1, 1, 64)?;
    let query = gpu.upload_f32(shape, &[0.; 64])?;
    let narrow = gpu.allocate_f32(matrix(1, 32))?;
    let mut foreign = other.allocate_f32(shape)?;
    let key = gpu.upload_f32(shape, &[1.; 64])?;
    let value = gpu.upload_f32(shape, &[127.; 64])?;
    let mut out = gpu.allocate_f32(shape)?;
    let ops = gpu.kv_ops().expect("packed Metal");
    let mut status = minifield_engine_api::VerificationStatus::default();
    let first = span(&cache, 0, 1, None);
    let initial = write(&cache, 0, 1, 0);
    for (q, read) in [
        (
            &query,
            KvRead {
                output_offset: 1,
                ..first
            },
        ),
        (
            &query,
            KvRead {
                query_offset: 1,
                ..first
            },
        ),
        (&narrow, first),
        (&foreign, first),
    ] {
        assert!(
            ops.decode_int8_row(
                &mut out,
                [q, &key, &value],
                initial,
                read,
                spec,
                &mut status
            )
            .is_err()
        );
        assert!(cache.validate_history(0, 1).is_err());
    }
    let qkv = [&query, &key, &value];
    assert_eq!(
        ops.decode_int8_row(&mut foreign, qkv, initial, first, spec, &mut status),
        Err(minifield_engine_api::ExecutorError::WrongBackend)
    );
    assert!(cache.validate_history(0, 1).is_err());
    ops.decode_int8_row(&mut out, qkv, initial, first, spec, &mut status)?;
    for (position, offset) in [(1, 1), (2, 0)] {
        let pending = KvRead {
            query_start: position,
            output_offset: offset,
            ..first
        };
        assert!(
            ops.decode_int8_row(
                &mut out,
                qkv,
                write(&cache, position, 1, 0),
                pending,
                spec,
                &mut status
            )
            .is_err()
        );
        cache.validate_history(0, 1)?;
        assert!(cache.validate_history(position, position + 1).is_err());
    }
    status.check(0)?;
    assert_eq!(read(&gpu, &out), vec![127.; 64]);
    Ok(())
}

#[test]
#[ignore = "requires real native Metal"]
fn kv_indirect_slot_offsets_validation_and_abandoned_fence() {
    let mut b = metal();
    let layout = KvLayout::new(130, 1, 1, 64).expect("layout");
    let shape = matrix(8, 64);
    let q = b.upload_f32(shape, &[0.; 512]).expect("query");
    let v = b
        .upload_f32(
            shape,
            &(1..=8).flat_map(|j| [j as f32; 64]).collect::<Vec<_>>(),
        )
        .expect("values");
    let mut out = b.allocate_f32(shape).expect("output");
    let mut reference = b.allocate_f32(shape).expect("direct output");
    let slots: Vec<_> = (0..9).map(|_| reserve(&b, layout)).collect();
    let positions = [127, 63, 128, 64, 129, 65, 0, 7];
    let batch: Vec<_> = positions
        .iter()
        .enumerate()
        .map(|(i, &start)| write(&slots[7 - i], start, 1, u32::try_from(i).expect("offset")))
        .collect();
    let spec = GqaSpec::new(1, 1, 64)
        .expect("GQA")
        .with_window(1)
        .expect("window");
    let ops = b.kv_ops().expect("packed Metal");
    let foreign = metal();
    assert!(
        foreign
            .kv_ops()
            .expect("other instance")
            .resize(&slots[0], 0)
            .is_err()
    );
    assert!(ops.kv_append_int8(batch[0], &q, &q).is_err());
    assert!(ops.kv_append_int8_indirect(&batch, &v, &v).is_err());
    let mut invalid = batch.clone();
    invalid[7].input_offset = 8;
    assert!(ops.kv_append_int8_indirect(&invalid, &q, &v).is_err());
    assert!(
        ops.kv_append_int8_indirect(&[batch[0], batch[0]], &q, &v)
            .is_err()
    );
    let mut oversized = batch.clone();
    oversized.push(write(&slots[8], 0, 1, 0));
    assert!(ops.kv_append_int8_indirect(&oversized, &q, &v).is_err());
    assert!(b.dispatch_counts().is_empty());
    ops.kv_append_int8_indirect(&batch, &q, &v)
        .expect("one indirect dispatch");
    for w in &batch {
        let mut r = span(w.slot, w.start, 1, Some(1));
        r.query_offset = w.input_offset;
        r.output_offset = w.input_offset;
        ops.causal_gqa_int8(&mut out, &q, r, spec)
            .expect("indirect result");
        ops.kv_append_int8(write(&slots[8], w.start, 1, w.input_offset), &q, &v)
            .expect("direct");
        r.slot = &slots[8];
        ops.causal_gqa_int8(&mut reference, &q, r, spec)
            .expect("direct result");
    }
    let counts = b.dispatch_counts();
    assert_eq!(counts["kv_append_int8_indirect"], 1);
    assert_eq!(counts["kv_append_int8"], 8);
    assert_eq!(counts["attention_flash_int8"], 16);
    assert_eq!(counts.len(), 3);
    let stats = ops.stats(&slots[0]).expect("pages and directory");
    drop(slots);
    assert_eq!(
        b.resource_report().cache_bytes,
        9 * (stats.physical_bytes + stats.table_bytes)
    );
    drop(b.fence().expect("abandon pending handle"));
    let got = read(&b, &out);
    close(&read(&b, &reference), &got);
    for (i, row) in got.chunks_exact(64).enumerate() {
        assert!(row.iter().all(|&v| (v - (i + 1) as f32).abs() < 0.005));
    }
    assert_eq!(b.resource_report().cache_bytes, 0);
}

#[test]
#[ignore = "requires real native Metal"]
fn kv_branch_growth_admission_and_rollback() {
    let layout = KvLayout::new(40_000_000, 1, 1, 64).expect("large logical capacity");
    assert!(layout.capacity_bytes() > u64::from(u32::MAX));
    let page = layout.page_bytes();
    // Hold the original directory through replacement. A scratch allocation
    // makes the first attempt exactly one byte short.
    let total = 2 * page + 8 + 16 + 3;
    let mut b = MetalBackend::new(
        78,
        super::ResourceLimits {
            max_allocation_bytes: page,
            max_total_bytes: total,
            ..limits()
        },
    )
    .expect("tight device");
    let scratch = b.allocate_f32(matrix(1, 1)).expect("scratch");
    let ops = b.kv_ops().expect("packed");
    let slot = ops
        .reserve(
            layout,
            KvOptions {
                precision: KvPrecision::Int8G64,
                ..KvOptions::default()
            },
        )
        .expect("logical capacity");
    ops.resize(&slot, 64).expect("one page");
    assert!(ops.resize(&slot, 65).is_err());
    assert_eq!(slot.backed_rows(), 64);
    assert_eq!(b.resource_report().cache_bytes, page + 8);
    drop(scratch);
    ops.resize(&slot, 65).expect("retry");
    assert_eq!(b.resource_report().cache_bytes, 2 * page + 16);
    ops.resize(&slot, 1).expect("trim without replacement");
    assert_eq!(b.resource_report().cache_bytes, page + 16);
    ops.resize(&slot, 0).expect("clear");
    assert_eq!(b.resource_report().cache_bytes, 0);
}

#[test]
#[ignore = "requires real native Metal"]
fn kv_branch_bounded_second_writer_and_source_release() {
    let layout = KvLayout::new(194, 1, 1, 64).expect("layout");
    let page = layout.page_bytes();
    let options = KvOptions {
        precision: KvPrecision::Int8G64,
        ..KvOptions::default()
    };
    let shape = matrix(32, 64);
    let input_bytes = 3 * 32 * 64 * 4;
    // Exactly enough for two shared pages, two private pages and the
    // directories, including the transient imported-only directory.
    let total = input_bytes + 4 * page + 2 * 24 + 16;
    let mut b = MetalBackend::new(
        79,
        super::ResourceLimits {
            max_allocation_bytes: page,
            max_total_bytes: total,
            ..limits()
        },
    )
    .expect("tight device");
    let keys = b.upload_f32(shape, &[0.25; 2048]).expect("keys");
    let values = b.upload_f32(shape, &[1.; 2048]).expect("values");
    let mut out = b.allocate_f32(shape).expect("output");
    let ops = b.kv_ops().expect("packed");
    for base in [128, 130] {
        let root = ops.reserve(layout, options).expect("root");
        ops.resize(&root, base).expect("prefix");
        for start in (0..base).step_by(32) {
            ops.kv_append_int8(write(&root, start, 32.min(base - start), 0), &keys, &values)
                .expect("seed");
        }
        wait(b.fence().expect("settle"));
        let before = b.resource_report().cache_bytes;
        let snapshot = root.clone();
        assert_eq!(before, b.resource_report().cache_bytes);
        ops.resize(&root, base + 1).expect("first writer");
        ops.kv_append_int8(write(&root, base, 1, 0), &values, &keys)
            .expect("first writer");
        wait(b.fence().expect("first writer"));
        assert_eq!(b.resource_report().cache_bytes, 3 * page + 24);
        let sibling = ops
            .reserve_branch(&snapshot, base, options)
            .expect("import");
        drop(snapshot);
        ops.resize(&sibling, base + 1).expect("one private page");
        ops.copy_range(&root, &sibling, 0, base).expect("publish");
        ops.kv_append_int8(write(&sibling, base, 1, 0), &keys, &values)
            .expect("second writer");
        wait(b.fence().expect("second writer"));
        assert_eq!(b.resource_report().cache_bytes, 4 * page + 48);
        assert_eq!(b.peak_accounted_bytes().expect("peak"), total);
        drop(root);
        assert_eq!(b.resource_report().cache_bytes, 3 * page + 24);
        let mut r = span(&sibling, base, 1, None);
        r.query_offset = 0;
        r.output_offset = 0;
        ops.causal_gqa_int8(&mut out, &keys, r, GqaSpec::new(1, 1, 64).expect("GQA"))
            .expect("read after root drop");
        drop(sibling);
        assert_eq!(b.resource_report().cache_bytes, 3 * page + 24);
        wait(b.fence().expect("retire"));
        assert_eq!(b.resource_report().cache_bytes, 0);
        assert_eq!(
            b.resource_report().total_owned_bytes().expect("total"),
            input_bytes
        );
        close(&[1.; 64], &read(&b, &out)[..64]);
    }
}

#[test]
#[ignore = "requires real native Metal"]
#[allow(clippy::too_many_lines)]
fn kv_branch_nested_pages_and_retirement() {
    let mut b = metal();
    let layout = KvLayout::new(640, 1, 2, 64).expect("layout");
    let options = KvOptions {
        precision: KvPrecision::Int8G64,
        ..KvOptions::default()
    };
    let page = layout.page_bytes();
    let n = 578;
    let shape = matrix(n, 128);
    let (host_keys, decoded_keys) = samples(n, 64, false);
    let (host_values, decoded_values) = samples(n, 64, true);
    let keys = b.upload_f32(shape, &host_keys).expect("keys");
    let values = b.upload_f32(shape, &host_values).expect("values");
    let query = b.upload_f32(shape, &host_keys).expect("query");
    let mut out = b.allocate_f32(shape).expect("output");
    let ops = b.kv_ops().expect("packed");
    let spec = GqaSpec::new(2, 2, 64).expect("GQA");
    let root = ops.reserve(layout, options).expect("root");
    ops.resize(&root, 130).expect("prefix");
    ops.kv_append_int8(write(&root, 0, 130, 0), &keys, &values)
        .expect("prefix");
    wait(b.fence().expect("seed"));
    let baseline = b.resource_report();
    assert_eq!(baseline.cache_bytes, 3 * page + 24);
    let branch = |src: &KvSlot, base, end| {
        let dst = ops
            .reserve_branch(src, base, options)
            .expect("share complete pages");
        assert!(dst.validate_history(0, 1).is_err());
        ops.resize(&dst, end).expect("private suffix");
        let before = b
            .dispatch_counts()
            .get("kv_copy_range")
            .copied()
            .unwrap_or(0);
        ops.copy_range(src, &dst, 0, base)
            .expect("publish shared prefix");
        assert_eq!(
            b.dispatch_counts()
                .get("kv_copy_range")
                .copied()
                .unwrap_or(0),
            before + u64::from(!base.is_multiple_of(64))
        );
        dst
    };
    let child = branch(&root, 130, 131);
    ops.resize(&root, 131).expect("root suffix");
    ops.kv_append_int8_indirect(
        &[write(&root, 130, 1, 131), write(&child, 130, 1, 130)],
        &keys,
        &values,
    )
    .expect("diverge");
    wait(b.fence().expect("settle"));
    let split = b.resource_report();
    assert_eq!(split.cache_bytes, baseline.cache_bytes + page + 24);
    assert_eq!(
        split.total_owned_bytes().expect("split"),
        baseline.total_owned_bytes().expect("root") + page + 24
    );
    assert_eq!(
        b.peak_accounted_bytes().expect("peak"),
        split.total_owned_bytes().expect("live") + 16
    );

    let shrunk = branch(&root, 128, 128);
    ops.resize(&shrunk, 65).expect("partial trim");
    ops.resize(&shrunk, 128).expect("regrow");
    assert_eq!(shrunk.protected_rows(), 128);
    assert!(shrunk.validate_history(0, 66).is_err());
    for pos in [65, 127] {
        let bad = write(&shrunk, pos, 1, 0);
        assert!(ops.kv_append_int8(bad, &keys, &values).is_err());
        assert!(
            ops.kv_append_int8_indirect(&[write(&root, 130, 1, 0), bad], &keys, &values)
                .is_err()
        );
        assert!(ops.copy_range(&root, &shrunk, pos, 1).is_err());
    }
    let retry = branch(&shrunk, 65, 66);
    ops.kv_append_int8(write(&retry, 65, 1, 65), &keys, &values)
        .expect("private retry");
    let check = |slot: &KvSlot, rows: u32, out: &mut minifield_backend_metal::MetalBuffer| {
        ops.causal_gqa_int8(out, &query, span(slot, rows - 2, 2, None), spec)
            .expect("read last two");
        read(&b, out)[(rows as usize - 2) * 128..rows as usize * 128].to_vec()
    };
    let reference = dense_reference(spec, &host_keys, &decoded_keys, &decoded_values);
    let expected = |rows: usize| &reference[(rows - 2) * 128..rows * 128];
    close(expected(66), &check(&retry, 66, &mut out));
    close(expected(131), &check(&child, 131, &mut out));
    let mut root_k = decoded_keys[..131 * 128].to_vec();
    let mut root_v = decoded_values[..131 * 128].to_vec();
    root_k[130 * 128..].copy_from_slice(&decoded_keys[131 * 128..132 * 128]);
    root_v[130 * 128..].copy_from_slice(&decoded_values[131 * 128..132 * 128]);
    close(
        &dense_reference(spec, &host_keys[..131 * 128], &root_k, &root_v)[129 * 128..],
        &check(&root, 131, &mut out),
    );
    drop((shrunk, retry));

    ops.resize(&child, 194).expect("grow");
    ops.kv_append_int8(write(&child, 131, 63, 131), &keys, &values)
        .expect("second generation");
    let grand = branch(&child, 194, n);
    for (slot, pos) in [(&root, 127), (&child, 191)] {
        assert!(
            ops.kv_append_int8(write(slot, pos, 1, 0), &keys, &values)
                .is_err()
        );
    }
    drop(child);
    assert!(
        ops.kv_append_int8(write(&root, 127, 1, 0), &keys, &values)
            .is_err()
    );
    let serial = reserve(&b, layout);
    ops.kv_append_int8_indirect(
        &[write(&grand, 194, n - 194, 194), write(&serial, 0, n, 0)],
        &keys,
        &values,
    )
    .expect("ten pages, unequal row counts");
    let replay = check(&serial, n, &mut out);
    close(expected(n as usize), &replay);
    assert_eq!(check(&grand, n, &mut out), replay);
    drop(serial);
    let descendant = branch(&grand, n, n + 1);
    drop(grand);
    let grand = descendant;
    ops.resize(&root, 31).expect("restore");
    let restored = ops.reserve(layout, options).expect("new writer");
    ops.resize(&restored, 32).expect("private page");
    ops.copy_range(&root, &restored, 0, 31)
        .expect("restore prefix");
    ops.kv_append_int8(write(&restored, 31, 1, 33), &keys, &values)
        .expect("new divergence");
    assert_eq!(check(&grand, n, &mut out), replay);
    drop(restored);
    ops.causal_gqa_int8(&mut out, &query, span(&grand, n - 2, 2, None), spec)
        .expect("queue");
    ops.resize(&grand, 0).expect("unmap logical rows");
    drop(grand);
    assert_eq!(root.protected_rows(), 128);
    assert_eq!(b.resource_report().cache_bytes, 10 * page + 80 + 24);
    drop(b.fence().expect("abandon fence"));
    assert_eq!(&read(&b, &out)[(n as usize - 2) * 128..], replay);
    assert_eq!(root.protected_rows(), 0);
    assert_eq!(b.resource_report().cache_bytes, page + 24);
    drop(root);
    assert_eq!(b.resource_report().cache_bytes, 0);
}

#[test]
#[ignore = "requires real native Metal"]
fn kv_negative_score_overflow_after_finite_score_poisons_row() {
    let mut backend = metal();
    let slot = reserve(&backend, KvLayout::new(2, 1, 1, 64).expect("layout"));
    let shape = matrix(2, 64);
    let mut data = [0.; 128];
    data[64] = -2.;
    let keys = backend.upload_f32(shape, &data).expect("keys");
    data[64] = f32::MAX;
    let query = backend.upload_f32(shape, &data).expect("query");
    let values = backend.upload_f32(shape, &[1.; 128]).expect("values");
    let mut output = backend.allocate_f32(shape).expect("output");
    let ops = backend.kv_ops().expect("packed Metal");
    ops.kv_append_int8(write(&slot, 0, 2, 0), &keys, &values)
        .expect("append finite values");
    ops.causal_gqa_int8(
        &mut output,
        &query,
        span(&slot, 0, 2, None),
        GqaSpec::new(1, 1, 64).expect("GQA"),
    )
    .expect("flash");
    let got = read(&backend, &output);
    assert!(got[..64].iter().all(|x| (*x - 1.).abs() < 0.001));
    assert!(got[64..].iter().all(|x| !x.is_finite()));
}

#[test]
#[ignore = "requires real native Metal"]
fn kv_rollback_copy_masked_poison_and_generation() {
    let mut b = metal();
    let layout = KvLayout::new(65, 1, 1, 64).expect("layout");
    let slot = reserve(&b, layout);
    let branch = reserve(&b, layout);
    let shape = matrix(65, 64);
    let mut host = vec![0.5; 65 * 64];
    host[63 * 64] = f32::INFINITY;
    let v = b.upload_f32(shape, &host).expect("poison");
    host.fill(-0.25);
    let q = b.upload_f32(shape, &host).expect("finite");
    let mut out = b.allocate_f32(shape).expect("output");
    let spec = GqaSpec::new(1, 1, 64)
        .expect("GQA")
        .with_window(1)
        .expect("window");
    let ops = b.kv_ops().expect("packed Metal");
    ops.kv_append_int8(write(&slot, 0, 65, 0), &q, &v)
        .expect("append");
    ops.copy_range(&slot, &branch, 0, 65)
        .expect("ordered branch copy");
    ops.causal_gqa_int8(&mut out, &q, span(&branch, 63, 2, Some(1)), spec)
        .expect("branch");
    let got = read(&b, &out);
    assert!(!got[63 * 64].is_finite());
    assert!((got[64 * 64] - 0.5).abs() < 0.001);
    for start in [64, 63, 0] {
        ops.resize(&slot, start).expect("truncate");
        ops.resize(&slot, 65).expect("regrow");
        let r = span(&slot, start, 1, Some(1));
        assert!(ops.causal_gqa_int8(&mut out, &q, r, spec).is_err());
        ops.kv_append_int8(write(&slot, start, 1, 0), &v, &q)
            .expect("diverge");
        ops.causal_gqa_int8(&mut out, &q, r, spec)
            .expect("new tail");
        assert!((read(&b, &out)[start as usize * 64] + 0.25).abs() < 0.001);
    }
    wait(b.fence().expect("drain"));
    b.advance_generation().expect("advance");
    assert!(b.kv_ops().expect("packed Metal").stats(&slot).is_err());
}

#[test]
#[ignore = "requires real native Metal"]
fn kv_signed_half_ties_underflow_and_layer_addressing() {
    let mut b = metal();
    let layout = KvLayout::new(1, 2, 1, 256).expect("layout");
    let slot = reserve(&b, layout);
    let shape = matrix(1, 256);
    let mut data = [0.; 256];
    // 1 + 2^-11 is halfway between two halfs, so the stored scale is 1.
    data[..5].copy_from_slice(&[127. * (1. + 1. / 2048.), -127., 0.5, -0.5, 1.5]);
    data[64] = 127. / 16_777_216.;
    data[128] = 127. / 33_554_432.;
    let values = b.upload_f32(shape, &data).expect("values");
    let zeros = b.upload_f32(shape, &[0.; 256]).expect("zeros");
    let mut out = b.allocate_f32(shape).expect("output");
    let ops = b.kv_ops().expect("packed Metal");
    let first = write(&slot, 0, 1, 0);
    ops.kv_append_int8_indirect(&[first, KvWrite { layer: 1, ..first }], &zeros, &values)
        .expect("same pool, distinct layers");
    ops.kv_append_int8(first, &values, &zeros)
        .expect("replace first layer");
    let spec = GqaSpec::new(1, 1, 256).expect("GQA");
    ops.causal_gqa_int8(
        &mut out,
        &zeros,
        KvRead {
            layer: 1,
            ..span(&slot, 0, 1, None)
        },
        spec,
    )
    .expect("second layer");
    let got = read(&b, &out);
    assert_eq!(&got[..5], &[127., -127., 1., -1., 2.]);
    assert_eq!(got[64], data[64]);
    assert!(got[128..].iter().all(|&x| x == 0.));
}
