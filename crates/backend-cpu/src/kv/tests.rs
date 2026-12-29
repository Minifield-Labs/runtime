use super::*;
use minifield_engine_api::{InferenceOps, KvPrecision, ResourceLimits, Shape};

fn backend(limit: u64) -> CpuBackend {
    CpuBackend::new(
        1,
        ResourceLimits {
            max_total_bytes: limit,
            max_allocation_bytes: limit,
            max_pending_operations: 4,
        },
    )
}

#[test]
fn positive_half_rounds_even_including_underflow_and_carry() {
    let tiny = 2.0_f32.powi(-24);
    for (value, expected) in [
        (0.0, 0),
        (tiny * 0.5, 0),
        (tiny, 1),
        (tiny * 1.5, 2),
        (tiny * 1023.5, 0x0400),
        (1.0 + 1.0 / 2048.0, 0x3c00),
        (1.0 + 3.0 / 2048.0, 0x3c02),
        (65504.0, 0x7bff),
        (65520.0, 0x7c00),
    ] {
        assert_eq!(half_bits(value), expected);
    }
    for bits in 0..=0x7bff {
        assert_eq!(half_bits(widen(bits)), bits);
    }
}

// Decode separately from the streaming loop, with explicit stream offsets and
// IEEE exponents. This reference also works on the original unquantized inputs.
fn decode(page: &[u8], row: usize, head: usize, dim: usize, value: bool) -> Vec<f32> {
    let stream = usize::from(value) * 2 * 64 * (dim + 2 * (dim / 64));
    let base = (head * 64 + row) * dim;
    (0..dim)
        .map(|lane| {
            let scale = stream + 2 * 64 * dim + 2 * ((base + lane) / 64);
            let bits = u16::from_le_bytes([page[scale], page[scale + 1]]);
            let exp = i32::from(bits >> 10);
            let mantissa = f32::from(bits & 1023) + if exp == 0 { 0.0 } else { 1024.0 };
            let code = i8::from_ne_bytes([page[stream + base + lane]]);
            f32::from(code) * mantissa * 2.0_f32.powi(exp.max(1) - 25)
        })
        .collect()
}

#[allow(clippy::cast_precision_loss)]
fn reference(q: &[f32], keys: &[f32], values: &[f32], head: usize) -> Vec<f32> {
    let dim = q.len();
    let scores: Vec<_> = keys
        .chunks_exact(2 * dim)
        .map(|row| {
            let key = &row[head * dim..][..dim];
            let dot: f32 = key.iter().zip(q).map(|(a, b)| a * b).sum();
            dot / (dim as f32).sqrt()
        })
        .collect();
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut output = vec![0.0; dim];
    let mut denom = 0.0;
    for (row, score) in values.chunks_exact(2 * dim).zip(scores) {
        let v = &row[head * dim..][..dim];
        let weight = (score - max).exp();
        denom += weight;
        for (dst, x) in output.iter_mut().zip(v) {
            *dst += weight * x;
        }
    }
    for x in &mut output {
        *x /= denom;
    }
    output
}

fn compare(actual: &[f32], expected: &[f32], abs: f32, rel: f32) {
    let winner =
        |xs: &[f32]| (1..xs.len()).fold(0, |best, i| if xs[i] > xs[best] { i } else { best });
    assert_eq!(winner(actual), winner(expected));
    for (&a, &b) in actual.iter().zip(expected) {
        assert!(
            a.is_finite() && (a - b).abs() <= abs + rel * b.abs(),
            "{a} != {b}"
        );
    }
}

fn packed() -> KvOptions {
    KvOptions {
        precision: KvPrecision::Int8G64,
        ..KvOptions::default()
    }
}

fn slot(cpu: &CpuBackend, layout: KvLayout) -> Result<KvSlot> {
    cpu.kv_ops()
        .expect("CPU packed support")
        .reserve(layout, packed())
}

fn write(slot: &KvSlot, start: u32, input_offset: u32) -> KvWrite<'_> {
    KvWrite {
        slot,
        layer: 0,
        start,
        rows: 1,
        input_offset,
    }
}

fn read(slot: &KvSlot, start: u32) -> KvRead<'_> {
    KvRead {
        slot,
        layer: 0,
        first_visible: 0,
        query_start: start,
        rows: 1,
        query_offset: 0,
        output_offset: 0,
    }
}

// One row of scratch per stream keeps the measured peak independent of history length.
#[allow(clippy::cast_precision_loss)]
fn seed(cpu: &mut CpuBackend, slot: &KvSlot, rows: std::ops::Range<u32>, tag: u32) -> Result<()> {
    let shape = Shape::new(&[1, 64])?;
    let mut keys = cpu.allocate_f32(shape)?;
    let mut values = cpu.allocate_f32(shape)?;
    for start in rows {
        for layer in 0..slot.layout().layers() {
            let x = (1 + start + 7 * layer + 13 * tag) as f32;
            keys.values.fill(x / 512.0);
            values.values.fill(-x);
            values.values[start as usize % 64] = x * 2.0;
            cpu.kv_append_int8(
                KvWrite {
                    layer,
                    ..write(slot, start, 0)
                },
                &keys,
                &values,
            )?;
        }
    }
    Ok(())
}

fn attend(cpu: &mut CpuBackend, slot: &KvSlot, last: u32) -> Result<Vec<f32>> {
    let shape = Shape::new(&[1, 64])?;
    let mut q = cpu.allocate_f32(shape)?;
    q.values.fill(0.25);
    let mut out = cpu.allocate_f32(shape)?;
    let mut result = Vec::new();
    for layer in 0..slot.layout().layers() {
        cpu.causal_gqa_int8(
            &mut out,
            &q,
            KvRead {
                layer,
                ..read(slot, last)
            },
            GqaSpec::new(1, 1, 64)?,
        )?;
        result.extend_from_slice(out.as_slice());
    }
    Ok(result)
}

fn replay(layout: KvLayout, segments: &[(u32, u32)]) -> Result<Vec<f32>> {
    let mut cpu = backend(1 << 20);
    let serial = slot(&cpu, layout)?;
    cpu.resize(&serial, layout.capacity())?;
    let mut start = 0;
    for &(end, tag) in segments {
        seed(&mut cpu, &serial, start..end, tag)?;
        start = end;
    }
    attend(&mut cpu, &serial, start - 1)
}

#[test]
fn kv_branch_only_private_suffix_is_charged() -> Result<()> {
    let layout = KvLayout::new(195, 2, 1, 64)?;
    let page = layout.page_bytes();
    let limit = 4 * page + 2 * 64 * 4;
    for base in [128, 130] {
        let mut cpu = backend(limit);
        let root = slot(&cpu, layout)?;
        cpu.resize(&root, base)?;
        seed(&mut cpu, &root, 0..base, 0)?;
        let before = cpu.resource_report().cache_bytes;
        let fork = root.clone();
        assert_eq!(cpu.resource_report().total_owned_bytes()?, before);
        let end = base + 1;
        cpu.resize(&root, end)?;
        seed(&mut cpu, &root, base..end, 1)?;
        assert_eq!(cpu.resource_report().cache_bytes, 3 * page);
        let child = cpu.reserve_branch(&fork, base, packed())?;
        drop(fork);
        assert_eq!(child.backed_rows(), 128);
        assert!(child.validate_history(0, 128).is_err());
        assert_eq!(cpu.resource_report().cache_bytes, 3 * page);
        cpu.resize(&child, end)?;
        cpu.copy_range(&root, &child, 0, base)?;
        seed(&mut cpu, &child, base..end, 2)?;
        assert_eq!(cpu.stats(&child)?.payload_bytes, 3 * page);
        assert_eq!(cpu.resource_report().cache_bytes, 4 * page);
        assert_eq!(cpu.resource_report().total_owned_bytes()?, 4 * page);
        assert_eq!(cpu.peak_accounted_bytes(), limit);
        assert_eq!(
            attend(&mut cpu, &root, base)?,
            replay(layout, &[(base, 0), (base + 1, 1)])?
        );
        drop(root);
        assert_eq!(cpu.resource_report().cache_bytes, 3 * page);
        assert_eq!(
            attend(&mut cpu, &child, base)?,
            replay(layout, &[(base, 0), (base + 1, 2)])?
        );
        drop(child);
        assert_eq!(cpu.resource_report().total_owned_bytes()?, 0);
    }
    Ok(())
}

#[test]
fn kv_branch_growth_one_byte_short_is_retryable() -> Result<()> {
    let layout = KvLayout::new(195, 2, 1, 64)?;
    let page = layout.page_bytes();
    let mut cpu = backend(4 * page + 3);
    let root = slot(&cpu, layout)?;
    cpu.resize(&root, 130)?;
    seed(&mut cpu, &root, 0..130, 0)?;
    let child = cpu.reserve_branch(&root, 130, packed())?;
    let held = cpu.allocate_f32(Shape::new(&[1])?)?;
    assert!(cpu.resize(&child, 131).is_err());
    assert_eq!(child.backed_rows(), 128);
    assert_eq!(cpu.resource_report().cache_bytes, 3 * page);
    drop(held);
    cpu.resize(&child, 131)?;
    cpu.copy_range(&root, &child, 0, 130)?;
    drop(root);
    assert_eq!(attend(&mut cpu, &child, 129)?, replay(layout, &[(130, 0)])?);
    Ok(())
}

#[test]
fn kv_branch_nested_pages_survive_restored_root_and_intermediate_drop() -> Result<()> {
    let layout = KvLayout::new(195, 2, 1, 64)?;
    let page = layout.page_bytes();
    let mut cpu = backend(1 << 20);
    let root = slot(&cpu, layout)?;
    cpu.resize(&root, 130)?;
    seed(&mut cpu, &root, 0..130, 0)?;
    let child = cpu.reserve_branch(&root, 130, packed())?;
    cpu.resize(&child, 194)?;
    cpu.copy_range(&root, &child, 0, 130)?;
    seed(&mut cpu, &child, 130..194, 1)?;
    let grand = cpu.reserve_branch(&child, 194, packed())?;
    cpu.resize(&grand, 195)?;
    cpu.copy_range(&child, &grand, 0, 194)?;
    seed(&mut cpu, &grand, 194..195, 2)?;
    assert_eq!(cpu.resource_report().cache_bytes, 6 * page);
    let expected = replay(layout, &[(130, 0), (194, 1), (195, 2)])?;
    assert_eq!(attend(&mut cpu, &grand, 194)?, expected);
    assert!(seed(&mut cpu, &root, 127..128, 3).is_err());
    assert!(seed(&mut cpu, &child, 191..192, 3).is_err());
    drop(child);
    assert_eq!(cpu.resource_report().cache_bytes, 5 * page);
    assert!(seed(&mut cpu, &root, 127..128, 3).is_err());
    cpu.resize(&root, 31)?;
    let restored = slot(&cpu, layout)?;
    cpu.resize(&restored, 32)?;
    cpu.copy_range(&root, &restored, 0, 31)?;
    seed(&mut cpu, &restored, 31..32, 3)?;
    drop(root);
    assert_eq!(
        attend(&mut cpu, &restored, 31)?,
        replay(layout, &[(31, 0), (32, 3)])?
    );
    drop(restored);
    assert_eq!(cpu.resource_report().cache_bytes, 4 * page);
    assert_eq!(attend(&mut cpu, &grand, 194)?, expected);
    drop(grand);
    assert_eq!(cpu.resource_report().total_owned_bytes()?, 0);
    Ok(())
}

#[test]
fn kv_branch_partial_page_stays_protected_on_regrowth() -> Result<()> {
    let layout = KvLayout::new(195, 2, 1, 64)?;
    let mut cpu = backend(1 << 20);
    let root = slot(&cpu, layout)?;
    cpu.resize(&root, 130)?;
    seed(&mut cpu, &root, 0..130, 0)?;
    let child = cpu.reserve_branch(&root, 128, packed())?;
    cpu.copy_range(&root, &child, 0, 128)?;
    cpu.resize(&child, 65)?;
    cpu.resize(&child, 128)?;
    child.validate_history(0, 65)?;
    assert!(child.validate_history(0, 66).is_err());
    let shape = Shape::new(&[1, 64])?;
    let k = cpu.allocate_f32(shape)?;
    let v = cpu.allocate_f32(shape)?;
    for pos in [65, 127] {
        for target in [&child, &root] {
            let protected = write(target, pos, 0);
            assert!(cpu.kv_append_int8(protected, &k, &v).is_err());
            let batch = [write(&root, 129, 0), protected];
            assert!(cpu.kv_append_int8_indirect(&batch, &k, &v).is_err());
        }
        assert!(cpu.copy_range(&root, &child, pos, 1).is_err());
    }
    let fresh = cpu.reserve_branch(&child, 65, packed())?;
    cpu.resize(&fresh, 66)?;
    cpu.copy_range(&child, &fresh, 0, 65)?;
    seed(&mut cpu, &fresh, 65..66, 1)?;
    assert_eq!(
        attend(&mut cpu, &fresh, 65)?,
        replay(layout, &[(65, 0), (66, 1)])?
    );
    assert_eq!(attend(&mut cpu, &root, 129)?, replay(layout, &[(130, 0)])?);
    let pin = child.share_pin().expect("imported prefix");
    drop(child);
    assert!(cpu.kv_append_int8(write(&root, 127, 0), &k, &v).is_err());
    drop(pin);
    cpu.kv_append_int8(write(&root, 127, 0), &k, &v)?;
    Ok(())
}

#[test]
fn kv_branch_ring_copies_only_wrapped_history() -> Result<()> {
    let mut cpu = backend(1 << 20);
    let layout = KvLayout::new(65, 2, 1, 64)?.with_circular();
    let root = slot(&cpu, layout)?;
    let child = slot(&cpu, layout)?;
    cpu.resize(&root, 65)?;
    cpu.resize(&child, 65)?;
    seed(&mut cpu, &root, 0..64, 0)?;
    assert!(cpu.reserve_branch(&root, 64, packed()).is_err());
    seed(&mut cpu, &root, 64..99, 0)?;
    cpu.copy_range(&root, &child, 35, 64)?;
    assert!(child.validate_history(34, 99).is_err());
    seed(&mut cpu, &child, 99..100, 1)?;
    child.validate_history(35, 100)?;
    root.validate_history(34, 99)?;
    let original = cpu.pages(&root)?.buffers.borrow();
    let copied = cpu.pages(&child)?.buffers.borrow();
    for pos in 35..99 {
        for layer in 0..2 {
            let row = Row::new(layout, layer, pos, 0)?;
            for offset in row.codes {
                assert_eq!(
                    &original[row.page].bytes[offset..offset + 64],
                    &copied[row.page].bytes[offset..offset + 64]
                );
            }
            for offset in row.scales {
                assert_eq!(
                    &original[row.page].bytes[offset..offset + 2],
                    &copied[row.page].bytes[offset..offset + 2]
                );
            }
        }
    }
    Ok(())
}

#[test]
fn sliced_kv_validates_only_selected_rows_before_mutation() -> Result<()> {
    let mut cpu = backend(1 << 20);
    let slot = slot(&cpu, KvLayout::new(2, 1, 1, 64)?)?;
    cpu.resize(&slot, 2)?;
    let shape = Shape::new(&[4, 64])?;
    let mut keys = cpu.allocate_f32(shape)?;
    let mut values = cpu.allocate_f32(shape)?;
    let mut query = cpu.allocate_f32(shape)?;
    let mut output = cpu.allocate_f32(shape)?;
    keys.values[..64].fill(f32::NAN);
    values.values[64..192].fill(127.0);
    values.values[192..].fill(f32::INFINITY);
    let write = KvWrite {
        rows: 2,
        ..write(&slot, 0, 1)
    };
    cpu.kv_append_int8(write, &keys, &values)?;
    keys.values[191] = f32::NAN;
    values.values[64..192].fill(0.0);
    assert!(cpu.kv_append_int8(write, &keys, &values).is_err());

    let spec = GqaSpec::new(1, 1, 64)?.with_window(1)?;
    let read = KvRead {
        rows: 2,
        query_offset: 2,
        output_offset: 1,
        ..read(&slot, 0)
    };
    query.values[..128].fill(f32::NAN);
    output.values[192..].fill(f32::NAN);
    cpu.causal_gqa_int8(&mut output, &query, read, spec)?;
    assert_eq!(&output.values[64..192], &[127.0; 128]);
    assert!(output.values[192].is_nan());
    query.values[255] = f32::INFINITY;
    output.values[64..192].fill(0.0);
    assert!(
        cpu.causal_gqa_int8(&mut output, &query, read, spec)
            .is_err()
    );
    assert_eq!(&output.values[64..192], &[0.0; 128]);
    Ok(())
}

#[test]
fn exact_packed_streams_and_atomic_indirect_batch() -> Result<()> {
    let mut cpu = backend(1 << 20);
    let layout = KvLayout::new(65, 1, 1, 128)?;
    let a = slot(&cpu, layout)?;
    let b = slot(&cpu, layout)?;
    cpu.resize(&a, 65)?;
    cpu.resize(&b, 64)?;
    let shape = Shape::new(&[2, 128])?;
    let mut keys = cpu.allocate_f32(shape)?;
    let mut values = cpu.allocate_f32(shape)?;
    keys.values[..6].copy_from_slice(&[127.0, -127.0, 0.5, -0.5, 1.5, -1.5]);
    keys.values[64] = 254.0;
    values.values[64] = 63.5;
    keys.values[128] = 127.0 * (1.0 + 1.0 / 2048.0);
    keys.values[129] = 0.5;
    values.values[128] = 127.0 * 2.0_f32.powi(-24);
    values.values[192] = 127.0 * 2.0_f32.powi(-25);

    let writes = [write(&a, 64, 0), write(&b, 3, 1)];
    assert!(cpu.kv_append_int8_indirect(&writes, &keys, &keys).is_err());
    cpu.kv_append_int8_indirect(&writes, &keys, &values)?;
    let check_a = || -> Result<()> {
        let pages = cpu.pages(&a)?.buffers.borrow();
        let bytes = pages[1].as_bytes();
        assert_eq!(&bytes[..6], &[127, 129, 1, 255, 2, 254]);
        assert_eq!(bytes[64], 127);
        assert_eq!(&bytes[8192..8196], &[0, 60, 0, 64]);
        assert_eq!(bytes[8448], 0);
        assert_eq!(bytes[8448 + 64], 127);
        assert_eq!(&bytes[8448 + 8192..8448 + 8196], &[0, 0, 0, 56]);
        Ok(())
    };
    check_a()?;
    {
        let pages = cpu.pages(&b)?.buffers.borrow();
        let bytes = pages[0].as_bytes();
        assert_eq!(&bytes[384..386], &[127, 1]);
        assert_eq!(&bytes[8204..8208], &[0, 60, 0, 0]);
        assert_eq!(&bytes[8448 + 8204..8448 + 8208], &[1, 0, 0, 0]);
        assert_eq!(bytes[8448 + 384], 127);
        assert_eq!(bytes[8448 + 448], 0);
    }
    keys.values[0] = -127.0;
    for invalid in [write(&b, 64, 1), write(&a, 64, 1), write(&b, 3, 2)] {
        assert!(
            cpu.kv_append_int8_indirect(&[writes[0], invalid], &keys, &values)
                .is_err()
        );
        check_a()?;
    }
    for invalid in [f32::MAX, f32::NAN] {
        values.values[255] = invalid;
        assert!(
            cpu.kv_append_int8_indirect(&writes, &keys, &values)
                .is_err()
        );
        check_a()?;
    }
    Ok(())
}

#[test]
fn growth_is_charged_and_rejection_preserves_existing_pages() -> Result<()> {
    let layout = KvLayout::new(129, 1, 1, 64)?;
    let bytes = layout.page_bytes();
    let mut cpu = backend(bytes * 2);
    let a = slot(&cpu, layout)?;
    let b = slot(&cpu, layout)?;
    assert_eq!(cpu.resource_report().cache_bytes, 0);
    cpu.resize(&a, 1)?;
    assert!(cpu.resize(&a, 129).is_err());
    assert_eq!(cpu.stats(&a)?.backed_rows, 1);
    assert_eq!(cpu.resource_report().cache_bytes, bytes);
    cpu.resize(&b, 1)?;
    assert!(cpu.resize(&a, 65).is_err());
    drop(b);
    cpu.resize(&a, 65)?;
    assert_eq!(cpu.stats(&a)?.physical_bytes, bytes * 2);
    cpu.resize(&a, 64)?;
    assert_eq!(cpu.resource_report().cache_bytes, bytes);
    cpu.resize(&a, 0)?;
    assert_eq!(cpu.resource_report().cache_bytes, 0);
    cpu.resize(&a, 1)?;
    assert!(backend(bytes).resize(&a, 0).is_err());
    cpu.advance_generation()?;
    assert!(cpu.stats(&a).is_err());
    drop(a);
    assert_eq!(cpu.resource_report().cache_bytes, 0);
    Ok(())
}

#[test]
fn copied_prefix_truncation_and_masked_suffix() -> Result<()> {
    let mut cpu = backend(1 << 20);
    let layout = KvLayout::new(65, 1, 1, 64)?;
    let a = slot(&cpu, layout)?;
    let b = slot(&cpu, layout)?;
    let shape = Shape::new(&[1, 64])?;
    let q = cpu.allocate_f32(shape)?;
    let zero = cpu.allocate_f32(shape)?;
    let mut out = cpu.allocate_f32(shape)?;
    let keys = cpu.allocate_f32(Shape::new(&[65, 64])?)?;
    let mut values = cpu.allocate_f32(Shape::new(&[65, 64])?)?;
    values.values.fill(127.0);
    let spec = GqaSpec::new(1, 1, 64)?;
    cpu.resize(&a, 65)?;
    cpu.resize(&b, 65)?;
    cpu.kv_append_int8(
        KvWrite {
            rows: 65,
            ..write(&a, 0, 0)
        },
        &keys,
        &values,
    )?;
    cpu.copy_range(&a, &b, 0, 65)?;
    for cut in [64, 63, 0] {
        cpu.resize(&b, cut)?;
        cpu.resize(&b, 65)?;
        assert!(
            cpu.causal_gqa_int8(&mut out, &q, read(&b, cut), spec)
                .is_err()
        );
        cpu.kv_append_int8(write(&b, cut, 0), &q, &zero)?;
        let current = KvRead {
            first_visible: cut,
            ..read(&b, cut)
        };
        cpu.causal_gqa_int8(&mut out, &q, current, spec.with_window(1)?)?;
        assert_eq!(out.as_slice(), &[0.0; 64]);
        cpu.causal_gqa_int8(&mut out, &q, read(&a, cut), spec)?;
        assert_eq!(out.as_slice(), &[127.0; 64]);
    }
    // A poisoned scale outside the active window must never be used.
    private_bytes(&mut cpu.pages(&a)?.buffers.borrow_mut()[0])?[4096..4098]
        .copy_from_slice(&0x7e00_u16.to_le_bytes());
    cpu.causal_gqa_int8(
        &mut out,
        &q,
        KvRead {
            first_visible: 1,
            ..read(&a, 1)
        },
        spec.with_window(1)?,
    )?;
    assert_eq!(out.as_slice(), &[127.0; 64]);
    assert!(
        cpu.causal_gqa_int8(&mut out, &q, read(&a, 1), spec)
            .is_err()
    );
    Ok(())
}

#[test]
fn prefill_and_wrapping_decode_match_dense_and_decoded_gqa() -> Result<()> {
    for (i, rows) in [1, 7, 8, 9, 47, 63, 64, 65, 127, 128, 129, 345]
        .into_iter()
        .enumerate()
    {
        parity(rows, [64, 128, 192][i % 3], [1, 256, 65, 5, 0][i % 5])?;
    }
    Ok(())
}

#[allow(clippy::cast_precision_loss)]
fn parity(rows: u32, dim: u32, window: u32) -> Result<()> {
    let mut cpu = backend(1 << 25);
    let layout = KvLayout::new(rows, 1, 2, dim)?;
    let full = slot(&cpu, layout)?;
    let ring = slot(
        &cpu,
        if window == 0 {
            layout
        } else {
            KvLayout::new(window.min(rows), 1, 2, dim)?.with_circular()
        },
    )?;
    cpu.resize(&full, rows)?;
    cpu.resize(&ring, ring.layout().capacity())?;
    let mut spec = GqaSpec::new(4, 2, dim)?;
    if window != 0 {
        spec = spec.with_window(window)?;
    }
    let q_shape = Shape::new(&[u64::from(rows), 4 * u64::from(dim)])?;
    let kv_shape = Shape::new(&[u64::from(rows), 2 * u64::from(dim)])?;
    let mut queries = cpu.allocate_f32(q_shape)?;
    let mut dense_keys = cpu.allocate_f32(kv_shape)?;
    let mut dense_values = cpu.allocate_f32(kv_shape)?;
    let mut bulk = cpu.allocate_f32(q_shape)?;
    let mut step = cpu.allocate_f32(q_shape)?;
    let d = dim as usize;
    for (seed, buffer) in [
        (19, &mut queries),
        (31, &mut dense_keys),
        (43, &mut dense_values),
    ] {
        for (i, x) in buffer.values.iter_mut().enumerate() {
            *x = ((i * seed + i / d * 7) % 241) as f32 / 223.0 - 0.54;
        }
    }
    for (head, row) in dense_values.values.chunks_exact_mut(d).enumerate() {
        row[head % 2] = 0.973;
    }
    cpu.kv_append_int8(
        KvWrite {
            rows,
            ..write(&full, 0, 0)
        },
        &dense_keys,
        &dense_values,
    )?;
    cpu.causal_gqa_int8(
        &mut bulk,
        &queries,
        KvRead {
            rows,
            ..read(&full, 0)
        },
        spec,
    )?;
    let mut keys = Vec::new();
    let mut values = Vec::new();
    for t in 0..rows {
        cpu.kv_append_int8(write(&ring, t, t), &dense_keys, &dense_values)?;
        let first = if window == 0 {
            0
        } else {
            (t + 1).saturating_sub(window)
        };
        let r = KvRead {
            first_visible: first,
            query_offset: t,
            output_offset: t,
            ..read(&ring, t)
        };
        cpu.causal_gqa_int8(&mut step, &queries, r, spec)?;
        let pages = cpu.pages(&full)?.buffers.borrow();
        let page = pages[t as usize / 64].as_bytes();
        for head in 0..2 {
            keys.extend(decode(page, t as usize % 64, head, d, false));
            values.extend(decode(page, t as usize % 64, head, d, true));
        }
        let range = first as usize * 2 * d..keys.len();
        for head in 0..4 {
            let base = (t as usize * 4 + head) * d;
            let query = &queries.values[base..base + d];
            let decoded = reference(
                query,
                &keys[range.clone()],
                &values[range.clone()],
                head / 2,
            );
            let dense = reference(
                query,
                &dense_keys.values[range.clone()],
                &dense_values.values[range.clone()],
                head / 2,
            );
            for output in [&bulk, &step] {
                let actual = &output.values[base..base + d];
                compare(actual, &decoded, 3e-4, 3e-4);
                compare(actual, &dense, 0.01, 0.005);
            }
        }
    }
    Ok(())
}
