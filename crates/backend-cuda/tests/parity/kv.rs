//! Run the same packed device cases against VMM and forced-static allocations.
#![allow(
    clippy::cast_precision_loss,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::too_many_lines
)]

use super::{CudaBackend, KV_BACKING, cuda, reserve_for_test, wait};
use minifield_engine_api::{
    ExecutorError, GqaSpec, InferenceOps, KvBacking, KvLayout, KvOps, KvOptions, KvPrecision,
    KvRead, KvSlot, KvWrite, ResourceLimits, Result, Shape,
};
use std::collections::BTreeMap;

fn slot(gpu: &CudaBackend, layout: KvLayout) -> Result<KvSlot> {
    let options = KvOptions {
        precision: KvPrecision::Int8G64,
        ..KvOptions::default()
    };
    let slot = reserve_for_test(gpu, layout, options)?;
    let ops = gpu.kv_ops().expect("packed CUDA");
    ops.resize(&slot, layout.capacity())?;
    assert_eq!(ops.stats(&slot)?.backing, KV_BACKING);
    Ok(slot)
}

fn matrix(rows: u32, width: u32) -> Result<Shape> {
    Shape::new(&[u64::from(rows), u64::from(width)])
}

// The signed extremum fixes each group's scale to an exactly representable
// half. Other elements deliberately fall off-grid, including halfway cases.
fn stream(groups: usize, seed: usize) -> (Vec<f32>, Vec<f32>) {
    let mut dense = Vec::with_capacity(groups * 64);
    let mut decoded = Vec::with_capacity(groups * 64);
    for group in 0..groups {
        let scale = (4 + (group * 3 + seed) % 5) as f32 / 1024.0;
        for lane in 0..64 {
            let code = match lane {
                0 => 127.0,
                1 => -127.0,
                2 => -0.5,
                3 => 0.5,
                _ => ((group * 37 + lane * 17 + seed) % 181) as f32 - 90.31,
            };
            dense.push(code * scale);
            decoded.push(code.round() * scale);
        }
    }
    (dense, decoded)
}

const BRANCH_OPTIONS: KvOptions = KvOptions {
    precision: KvPrecision::Int8G64,
    free_vram_reserve_bytes: 0,
};

fn branch(gpu: &CudaBackend, src: &KvSlot, base: u32, rows: u32) -> Result<KvSlot> {
    let dst = gpu.reserve_branch(src, base, BRANCH_OPTIONS)?;
    assert_eq!(dst.backed_rows(), base / 64 * 64);
    assert_eq!(gpu.stats(&dst)?.backing, KV_BACKING);
    assert!(dst.validate_history(0, 1).is_err());
    gpu.resize(&dst, rows)?;
    gpu.copy_range(src, &dst, 0, base)?;
    Ok(dst)
}

fn record(slot: &KvSlot, start: u32, rows: u32, input_offset: u32) -> KvWrite<'_> {
    KvWrite {
        slot,
        layer: 0,
        start,
        rows,
        input_offset,
    }
}

fn read_at(slot: &KvSlot, position: u32, layer: u32) -> KvRead<'_> {
    KvRead {
        slot,
        layer,
        query_start: position,
        rows: 1,
        first_visible: 0,
        query_offset: 0,
        output_offset: 0,
    }
}

#[test]
#[ignore = "requires real native CUDA device"]
fn kv_decode_preflight_preserves_history() -> Result<()> {
    let mut gpu = cuda();
    let mut other = cuda();
    let cache = slot(&gpu, KvLayout::new(64, 1, 1, 64)?)?;
    let shape = matrix(1, 64)?;
    let spec = GqaSpec::new(1, 1, 64)?;
    let query = gpu.upload_f32(shape, &[0.; 64])?;
    let narrow = gpu.allocate_f32(matrix(1, 32)?)?;
    let mut foreign = other.allocate_f32(shape)?;
    let key = gpu.upload_f32(shape, &[1.; 64])?;
    let value = gpu.upload_f32(shape, &[127.; 64])?;
    let mut out = gpu.allocate_f32(shape)?;
    let mut status = minifield_engine_api::VerificationStatus::default();
    let first = read_at(&cache, 0, 0);
    let write = record(&cache, 0, 1, 0);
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
            gpu.decode_int8_row(&mut out, [q, &key, &value], write, read, spec, &mut status)
                .is_err()
        );
        assert!(cache.validate_history(0, 1).is_err());
    }
    let qkv = [&query, &key, &value];
    assert_eq!(
        gpu.decode_int8_row(&mut foreign, qkv, write, first, spec, &mut status),
        Err(ExecutorError::WrongBackend)
    );
    assert!(cache.validate_history(0, 1).is_err());
    gpu.decode_int8_row(&mut out, qkv, write, first, spec, &mut status)?;
    for (position, offset) in [(1, 1), (2, 0)] {
        let read = KvRead {
            output_offset: offset,
            ..read_at(&cache, position, 0)
        };
        assert!(
            gpu.decode_int8_row(
                &mut out,
                qkv,
                record(&cache, position, 1, 0),
                read,
                spec,
                &mut status
            )
            .is_err()
        );
        cache.validate_history(0, 1)?;
        assert!(cache.validate_history(position, position + 1).is_err());
    }
    status.check(0)?;
    assert_eq!(wait(gpu.read_f32_async(&out)?), vec![127.; 64]);
    Ok(())
}

#[test]
#[ignore = "requires real native CUDA device"]
fn kv_branch_nested_trim_and_retirement() -> Result<()> {
    let mut gpu = cuda();
    let layout = KvLayout::new(260, 2, 1, 64)?;
    let root = slot(&gpu, layout)?;
    let replay = slot(&gpu, layout)?;
    let shape = matrix(400, 64)?;
    let keys = gpu.upload_f32(shape, &stream(400, 7).0)?;
    let values = gpu.upload_f32(shape, &stream(400, 33).0)?;
    let spec = GqaSpec::new(1, 1, 64)?;
    let mut output = gpu.allocate_f32(matrix(1, 64)?)?;
    let append = |gpu: &CudaBackend, write: KvWrite<'_>| -> Result<()> {
        for layer in 0..2 {
            gpu.kv_append_int8(KvWrite { layer, ..write }, &keys, &values)?;
        }
        Ok(())
    };
    let mut attention =
        |gpu: &mut CudaBackend, slot: &KvSlot, position, layer| -> Result<Vec<f32>> {
            gpu.causal_gqa_int8(&mut output, &keys, read_at(slot, position, layer), spec)?;
            Ok(wait(gpu.read_f32_async(&output)?))
        };
    append(&gpu, record(&root, 0, 130, 0))?;
    append(&gpu, record(&replay, 0, 130, 0))?;
    let partial = branch(&gpu, &root, 128, 128)?;
    gpu.resize(&partial, 65)?;
    gpu.resize(&partial, 130)?;
    assert_eq!(partial.protected_rows(), 128);
    assert!(partial.validate_history(0, 66).is_err());
    for pos in [65, 127] {
        let bad = record(&partial, pos, 1, 201);
        assert!(gpu.kv_append_int8(bad, &keys, &values).is_err());
        assert!(
            gpu.kv_append_int8_indirect(&[record(&replay, 0, 1, 200), bad], &keys, &values)
                .is_err()
        );
        assert!(gpu.copy_range(&replay, &partial, pos, 1).is_err());
    }
    let smaller = branch(&gpu, &partial, 65, 66)?;
    append(&gpu, record(&smaller, 65, 1, 65))?;
    for layer in 0..2 {
        assert_eq!(
            attention(&mut gpu, &smaller, 65, layer)?,
            attention(&mut gpu, &replay, 65, layer)?
        );
        assert_eq!(
            attention(&mut gpu, &root, 129, layer)?,
            attention(&mut gpu, &replay, 129, layer)?
        );
    }
    drop(smaller);
    // Regrowth after losing an imported page must replace stale addresses.
    gpu.resize(&partial, 64)?;
    gpu.resize(&partial, 130)?;
    append(&gpu, record(&partial, 64, 66, 64))?;
    assert_eq!(
        attention(&mut gpu, &partial, 129, 1)?,
        attention(&mut gpu, &replay, 129, 1)?
    );
    drop(partial);

    let child = branch(&gpu, &root, 130, 131)?;
    append(&gpu, record(&root, 130, 1, 133))?;
    for layer in 0..2 {
        gpu.kv_append_int8_indirect(
            &[
                KvWrite {
                    layer,
                    ..record(&child, 130, 1, 200)
                },
                KvWrite {
                    layer,
                    ..record(&replay, 130, 1, 200)
                },
            ],
            &keys,
            &values,
        )?;
    }
    let table = gpu.stats(&child)?.table_bytes;
    gpu.resize(&child, 194)?;
    if KV_BACKING == KvBacking::CudaStatic {
        assert_eq!(gpu.stats(&child)?.table_bytes, table + 32);
    }
    append(&gpu, record(&child, 131, 63, 201))?;
    append(&gpu, record(&replay, 131, 63, 201))?;
    let grand = branch(&gpu, &child, 194, 195)?;
    for (slot, pos) in [(&root, 127), (&child, 191)] {
        assert!(append(&gpu, record(slot, pos, 1, 300)).is_err());
    }
    append(&gpu, record(&grand, 194, 1, 300))?;
    append(&gpu, record(&replay, 194, 1, 300))?;
    drop(child);
    let expected = attention(&mut gpu, &replay, 194, 1)?;
    assert_eq!(attention(&mut gpu, &grand, 194, 1)?, expected);
    gpu.resize(&root, 31)?;
    gpu.resize(&root, 32)?;
    assert!(append(&gpu, record(&root, 31, 1, 301)).is_err());
    let restored = slot(&gpu, layout)?;
    gpu.copy_range(&root, &restored, 0, 31)?;
    append(&gpu, record(&restored, 31, 1, 301))?;
    assert_eq!(attention(&mut gpu, &grand, 194, 1)?, expected);
    drop(restored);
    drop(replay);
    gpu.resize(&root, 0)?;
    gpu.causal_gqa_int8(&mut output, &keys, read_at(&grand, 194, 1), spec)?;
    gpu.resize(&grand, 0)?;
    drop(grand);
    assert_eq!(root.protected_rows(), 128);
    assert!(gpu.resource_report().cache_bytes >= layout.capacity_bytes());
    drop(gpu.fence()?);
    assert_eq!(wait(gpu.read_f32_async(&output)?), expected);
    assert_eq!(root.protected_rows(), 0);
    assert_eq!(gpu.resource_report().cache_bytes, 0);
    Ok(())
}

#[test]
#[ignore = "requires real native CUDA device"]
fn kv_branch_aligned_indirect_table_swap() -> Result<()> {
    let mut gpu = cuda();
    let layout = KvLayout::new(768, 32, 1, 64)?;
    let root = slot(&gpu, layout)?;
    let keys = gpu.upload_f32(matrix(129, 64)?, &stream(129, 7).0)?;
    let values = gpu.upload_f32(matrix(129, 64)?, &stream(129, 21).0)?;
    let mut output = gpu.allocate_f32(matrix(1, 64)?)?;
    let spec = GqaSpec::new(1, 1, 64)?;
    for layer in 0..32 {
        gpu.kv_append_int8(
            KvWrite {
                layer,
                ..record(&root, 0, 129, 0)
            },
            &keys,
            &values,
        )?;
    }
    gpu.causal_gqa_int8(&mut output, &keys, read_at(&root, 128, 31), spec)?;
    let expected = wait(gpu.read_f32_async(&output)?);
    let before = gpu.resource_report().cache_bytes;
    let child = branch(&gpu, &root, 128, 129)?;
    let old = gpu.stats(&child)?.table_bytes;
    let extra = if KV_BACKING == KvBacking::CudaVmm {
        2 << 20
    } else {
        layout.page_bytes()
    };
    assert_eq!(gpu.resource_report().cache_bytes, before + extra + old);
    let tail = KvWrite {
        layer: 31,
        ..record(&child, 128, 1, 128)
    };
    gpu.kv_append_int8_indirect(&[tail], &keys, &values)?;
    gpu.resize(&child, 768)?;
    assert_eq!(gpu.stats(&child)?.table_bytes, old + 12 * 8);
    gpu.resize(&root, 0)?;
    drop(root);
    gpu.causal_gqa_int8(&mut output, &keys, read_at(&child, 128, 31), spec)?;
    gpu.resize(&child, 0)?;
    drop(child);
    let retained = if KV_BACKING == KvBacking::CudaVmm {
        6 << 20
    } else {
        layout.capacity_bytes() + 10 * layout.page_bytes()
    };
    assert_eq!(gpu.resource_report().cache_bytes, retained + old + 12 * 8);
    drop(gpu.fence()?);
    assert_eq!(wait(gpu.read_f32_async(&output)?), expected);
    assert_eq!(gpu.resource_report().cache_bytes, 0);
    Ok(())
}

#[test]
#[ignore = "requires real native CUDA device"]
fn kv_branch_straddling_pages_and_private_growth() -> Result<()> {
    let mut gpu = cuda();
    let layout = KvLayout::new(2048, 32, 1, 64)?;
    let root = slot(&gpu, layout)?;
    let keys = gpu.upload_f32(matrix(1027, 64)?, &stream(1027, 5).0)?;
    let values = gpu.upload_f32(matrix(1027, 64)?, &stream(1027, 11).0)?;
    let mut output = gpu.allocate_f32(matrix(1, 64)?)?;
    let spec = GqaSpec::new(1, 1, 64)?;
    for layer in 0..32 {
        gpu.kv_append_int8(
            KvWrite {
                layer,
                ..record(&root, 0, 1026, 0)
            },
            &keys,
            &values,
        )?;
    }
    gpu.causal_gqa_int8(&mut output, &keys, read_at(&root, 1025, 31), spec)?;
    let expected = wait(gpu.read_f32_async(&output)?);
    for layer in 0..32 {
        gpu.kv_append_int8(
            KvWrite {
                layer,
                ..record(&root, 1026, 1, 1)
            },
            &keys,
            &values,
        )?;
    }
    wait(gpu.fence()?);
    let before = gpu.resource_report();
    let peak = gpu.peak_accounted_bytes()?;
    let child = branch(&gpu, &root, 1026, 1027)?;
    for layer in 0..32 {
        gpu.kv_append_int8(
            KvWrite {
                layer,
                ..record(&child, 1026, 1, 1026)
            },
            &keys,
            &values,
        )?;
    }
    wait(gpu.fence()?);
    let extra = if KV_BACKING == KvBacking::CudaVmm {
        2 << 20
    } else {
        layout.page_bytes()
    };
    let delta = extra + gpu.stats(&child)?.table_bytes;
    let after = gpu.resource_report();
    assert_eq!(after.cache_bytes - before.cache_bytes, delta);
    assert_eq!(
        after.total_owned_bytes()?,
        before.total_owned_bytes()? + delta
    );
    assert!(gpu.peak_accounted_bytes()? >= peak.max(after.total_owned_bytes()? + 16 * 8));
    gpu.resize(&root, 0)?;
    drop(root);
    let shared = if KV_BACKING == KvBacking::CudaVmm {
        6 << 20
    } else {
        layout.capacity_bytes()
    };
    assert_eq!(gpu.resource_report().cache_bytes, shared + delta);
    gpu.causal_gqa_int8(&mut output, &keys, read_at(&child, 1025, 31), spec)?;
    gpu.resize(&child, 0)?;
    drop(child);
    assert_eq!(gpu.resource_report().cache_bytes, shared + delta);
    assert_eq!(wait(gpu.read_f32_async(&output)?), expected);
    assert_eq!(gpu.resource_report().cache_bytes, 0);
    Ok(())
}

fn winner(values: &[f32]) -> usize {
    (1..values.len()).fold(0, |best, i| if values[i] > values[best] { i } else { best })
}

// Independent two-pass dense softmax. The device uses one online traversal.
fn compare(
    output: &[f32],
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    dim: usize,
    window: usize,
    decoded: bool,
) {
    let mut scores = Vec::new();
    for (i, (got, q)) in output
        .chunks_exact(dim)
        .zip(query.chunks_exact(dim))
        .enumerate()
    {
        let end = i / 4 + 1;
        let start = end.saturating_sub(window);
        let head = i % 4 / 2;
        let base = |t| (t * 2 + head) * dim;
        scores.clear();
        for t in start..end {
            let k = &keys[base(t)..][..dim];
            scores.push(q.iter().zip(k).map(|(x, y)| x * y).sum::<f32>() / (dim as f32).sqrt());
        }
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut expected = vec![0.0; dim];
        let mut sum = 0.0;
        for (t, score) in (start..end).zip(&scores) {
            let weight = (score - max).exp();
            sum += weight;
            for (x, y) in expected.iter_mut().zip(&values[base(t)..][..dim]) {
                *x += y * weight;
            }
        }
        for (x, &y) in expected.iter_mut().zip(got) {
            *x /= sum;
            let tolerance = if decoded {
                3e-4 + 3e-4 * x.abs()
            } else {
                0.01 + 0.005 * x.abs()
            };
            assert!(
                y.is_finite() && (*x - y).abs() <= tolerance,
                "head {i}: {x} vs {y}"
            );
        }
        assert_eq!(winner(&expected), winner(got));
    }
}

#[test]
#[ignore = "requires real native CUDA device"]
fn kv_prefill_and_incremental_warp_parity() -> Result<()> {
    let mut gpu = cuda();
    for (tokens, dim, window) in [
        (1_u32, 64_u32, 1_u32),
        (7, 128, 5),
        (8, 192, 0),
        (9, 64, 5),
        (47, 128, 0),
        (63, 64, 1),
        (64, 128, 65),
        (65, 192, 0),
        (127, 64, 65),
        (128, 128, 256),
        (129, 192, 5),
        (345, 64, 256),
        (345, 128, 0),
        (345, 192, 65),
    ] {
        let mut spec = GqaSpec::new(4, 2, dim)?;
        if window != 0 {
            spec = spec.with_window(window)?;
        }
        let groups = (tokens * 2 * dim / 64) as usize;
        let (k, kd) = stream(groups, 19);
        let (mut v, mut vd) = stream(groups, 42);
        // Only lane zero of each head wins, not every group extremum.
        for group in 0..groups {
            if !group.is_multiple_of(dim as usize / 64) {
                for lane in group * 64..(group + 1) * 64 {
                    v[lane] *= 0.25;
                    vd[lane] *= 0.25;
                }
            }
        }
        let q: Vec<_> = (0..tokens * 4 * dim)
            .map(|i| ((i * 71 + i / dim) % 47) as f32 / 70.0 - 0.3)
            .collect();
        let keys = gpu.upload_f32(matrix(tokens, 2 * dim)?, &k)?;
        let values = gpu.upload_f32(matrix(tokens, 2 * dim)?, &v)?;
        let query = gpu.upload_f32(matrix(tokens, 4 * dim)?, &q)?;
        for chunk in [tokens, 1] {
            let layout = if chunk == 1 && window > 0 {
                KvLayout::new(window.next_multiple_of(64), 2, 2, dim)?.with_circular()
            } else {
                KvLayout::new(tokens, 2, 2, dim)?
            };
            let cache = slot(&gpu, layout)?;
            let mut output = gpu.allocate_f32(matrix(tokens, 4 * dim)?)?;
            let ops = gpu.kv_ops().expect("packed CUDA");
            gpu.reset_dispatch_counts();
            for start in (0..tokens).step_by(chunk as usize) {
                let write = KvWrite {
                    slot: &cache,
                    layer: 1,
                    start,
                    rows: chunk,
                    input_offset: start,
                };
                ops.kv_append_int8(write, &keys, &values)?;
                let read = KvRead {
                    slot: &cache,
                    layer: 1,
                    first_visible: (start + 1)
                        .saturating_sub(spec.window_size().unwrap_or(u32::MAX)),
                    query_start: start,
                    rows: chunk,
                    query_offset: start,
                    output_offset: start,
                };
                ops.causal_gqa_int8(&mut output, &query, read, spec)?;
            }
            let n = u64::from(tokens / chunk);
            assert_eq!(
                gpu.dispatch_counts(),
                BTreeMap::from([("kv_append_int8", n), ("attention_flash_int8", n)])
            );
            let result = wait(gpu.read_f32_async(&output)?);
            let visible = spec.window_size().unwrap_or(tokens) as usize;
            compare(&result, &q, &kd, &vd, dim as usize, visible, true);
            compare(&result, &q, &k, &v, dim as usize, visible, false);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires real native CUDA device"]
fn kv_failed_staging_releases_only_new_pins() -> Result<()> {
    let layout = KvLayout::new(1, 1, 1, 64)?;
    let physical = if KV_BACKING == KvBacking::CudaVmm {
        2 << 20
    } else {
        layout.capacity_bytes()
    };
    // Two one-page mappings, their tables and both inputs fit exactly.
    // There is no room for the indirect descriptor allocation.
    let per_slot = physical + 8;
    let mut gpu = CudaBackend::new(
        78,
        ResourceLimits {
            max_allocation_bytes: physical,
            max_total_bytes: 2 * per_slot + 2 * 256,
            max_pending_operations: 2,
        },
    )?;
    let earlier = slot(&gpu, layout)?;
    let rejected = slot(&gpu, layout)?;
    let keys = gpu.allocate_f32(matrix(1, 64)?)?;
    let values = gpu.allocate_f32(matrix(1, 64)?)?;
    let ops = gpu.kv_ops().expect("packed CUDA");
    let write = KvWrite {
        slot: &earlier,
        layer: 0,
        start: 0,
        rows: 1,
        input_offset: 0,
    };
    ops.kv_append_int8(write, &keys, &values)?;
    let writes = [
        write,
        KvWrite {
            slot: &rejected,
            ..write
        },
    ];
    assert!(matches!(
        ops.kv_append_int8_indirect(&writes, &keys, &values),
        Err(ExecutorError::ResourceLimit(_))
    ));
    assert_eq!(
        gpu.dispatch_counts(),
        BTreeMap::from([("kv_append_int8", 1)])
    );
    ops.resize(&rejected, 0)?;
    assert_eq!(ops.stats(&rejected)?.physical_bytes, 0);
    assert_eq!(gpu.resource_report().cache_bytes, per_slot);
    ops.resize(&earlier, 0)?;
    assert_eq!(ops.stats(&earlier)?.physical_bytes, physical);
    wait(gpu.fence()?);
    assert_eq!(gpu.resource_report().cache_bytes, 0);
    Ok(())
}

#[test]
#[ignore = "requires real native CUDA device"]
fn kv_indirect_distinct_positions_and_retention() -> Result<()> {
    let mut gpu = cuda();
    let other = cuda();
    let layout = KvLayout::new(130, 2, 1, 64)?;
    let a = slot(&gpu, layout)?;
    let b = slot(&gpu, layout)?;
    let foreign = slot(&other, layout)?;
    let shape = matrix(3, 64)?;
    let (v, vd) = stream(3, 8);
    let keys = gpu.upload_f32(shape, &[0.0; 192])?;
    let values = gpu.upload_f32(shape, &v)?;
    let mut output = gpu.allocate_f32(shape)?;
    let ops = gpu.kv_ops().expect("packed CUDA");
    let writes = [
        KvWrite {
            slot: &b,
            layer: 1,
            start: 129,
            rows: 1,
            input_offset: 2,
        },
        KvWrite {
            slot: &a,
            layer: 0,
            start: 63,
            rows: 2,
            input_offset: 0,
        },
    ];
    gpu.reset_dispatch_counts();
    assert!(ops.kv_append_int8(writes[0], &keys, &keys).is_err());
    assert!(
        ops.kv_append_int8_indirect(&writes, &values, &values)
            .is_err()
    );
    assert!(
        ops.kv_append_int8_indirect(
            &[
                writes[0],
                KvWrite {
                    slot: &foreign,
                    ..writes[1]
                }
            ],
            &keys,
            &values
        )
        .is_err()
    );
    assert!(gpu.dispatch_counts().is_empty());
    let spec = GqaSpec::new(1, 1, 64)?.with_window(1)?;
    let request = KvRead {
        slot: &b,
        layer: 1,
        first_visible: 129,
        query_start: 129,
        rows: 1,
        query_offset: 0,
        output_offset: 2,
    };
    assert!(
        ops.causal_gqa_int8(&mut output, &keys, request, spec)
            .is_err()
    );
    let first = KvRead {
        slot: &a,
        layer: 0,
        first_visible: 63,
        query_start: 63,
        rows: 2,
        output_offset: 0,
        ..request
    };
    for write in writes {
        ops.kv_append_int8(write, &keys, &values)?;
    }
    for read in [request, first] {
        ops.causal_gqa_int8(&mut output, &keys, read, spec)?;
    }
    let direct = wait(gpu.read_f32_async(&output)?);
    assert_eq!(direct, vd);
    // Clear both destinations so a skipped indirect store cannot pass.
    for write in writes {
        ops.kv_append_int8(write, &values, &keys)?;
    }
    gpu.reset_dispatch_counts();
    ops.kv_append_int8_indirect(&writes, &keys, &values)?;
    ops.causal_gqa_int8(&mut output, &keys, request, spec)?;
    ops.causal_gqa_int8(&mut output, &keys, first, spec)?;
    assert_eq!(
        gpu.dispatch_counts(),
        BTreeMap::from([("kv_append_int8_indirect", 1), ("attention_flash_int8", 2)])
    );
    drop(a);
    drop(b);
    drop(gpu.fence()?);
    assert_eq!(wait(gpu.read_f32_async(&output)?), direct);
    assert_eq!(gpu.resource_report().cache_bytes, 0);
    let stale = slot(&gpu, layout)?;
    gpu.advance_generation()?;
    assert!(gpu.kv_ops().expect("packed CUDA").stats(&stale).is_err());
    Ok(())
}

#[test]
#[ignore = "requires real native CUDA device"]
fn kv_rollback_poison_and_divergent_suffix() -> Result<()> {
    let mut gpu = cuda();
    let cache = slot(&gpu, KvLayout::new(65, 1, 1, 64)?)?;
    let mut values = vec![0.0; 65 * 64];
    values[0] = f32::NAN;
    values[64] = 127.0;
    values[65] = -0.5;
    values[66] = 0.5;
    // A tie between 1 and the next representable half rounds to 1.
    values[128] = 127.0 * (1.0 + 1.0 / 2048.0);
    values[192] = 127.0 * 2.0_f32.powi(-24);
    values[256] = 127.0 * 2.0_f32.powi(-25);
    values[320] = f32::MAX;
    values[63 * 64] = -127.0;
    values[64 * 64] = -63.5;
    let keys = gpu.upload_f32(matrix(65, 64)?, &values)?;
    let input = gpu.upload_f32(matrix(65, 64)?, &values)?;
    let query = gpu.upload_f32(matrix(1, 64)?, &[0.0; 64])?;
    let mut output = gpu.allocate_f32(matrix(1, 64)?)?;
    let branch = slot(&gpu, cache.layout())?;
    let ops = gpu.kv_ops().expect("packed CUDA");
    let write = KvWrite {
        slot: &cache,
        layer: 0,
        start: 0,
        rows: 65,
        input_offset: 0,
    };
    ops.kv_append_int8(write, &keys, &input)?;
    ops.copy_range(&cache, &branch, 63, 2)?;
    let spec = GqaSpec::new(1, 1, 64)?.with_window(1)?;
    for start in 0..6 {
        let request = KvRead {
            slot: &cache,
            layer: 0,
            first_visible: start,
            query_start: start,
            rows: 1,
            query_offset: 0,
            output_offset: 0,
        };
        ops.causal_gqa_int8(&mut output, &query, request, spec)?;
        let got = wait(gpu.read_f32_async(&output)?);
        match start {
            0 | 5 => assert!(got[0].is_nan()),
            1 => assert_eq!(&got[..3], &[127.0, -1.0, 1.0]),
            2 => assert_eq!(got[0], 127.0),
            3 => assert_eq!(got[0], values[192]),
            _ => assert_eq!(got[0], 0.0),
        }
    }
    for start in [64, 63, 0] {
        wait(gpu.fence()?);
        ops.resize(&cache, start)?;
        ops.resize(&cache, start + 1)?;
        let request = KvRead {
            slot: &cache,
            layer: 0,
            first_visible: start,
            query_start: start,
            rows: 1,
            query_offset: 0,
            output_offset: 0,
        };
        assert!(
            ops.causal_gqa_int8(&mut output, &query, request, spec)
                .is_err()
        );
        ops.kv_append_int8_indirect(
            &[KvWrite {
                start,
                rows: 1,
                input_offset: 1,
                ..write
            }],
            &keys,
            &input,
        )?;
        ops.causal_gqa_int8(&mut output, &query, request, spec)?;
        let got = wait(gpu.read_f32_async(&output)?);
        assert_eq!(&got[..3], &[127.0, -1.0, 1.0]);
        assert!(got[3..].iter().all(|&x| x == 0.0));
    }
    for start in [63, 64] {
        let request = KvRead {
            slot: &branch,
            layer: 0,
            first_visible: start,
            query_start: start,
            rows: 1,
            query_offset: 0,
            output_offset: 0,
        };
        ops.causal_gqa_int8(&mut output, &query, request, spec)?;
        let got = wait(gpu.read_f32_async(&output)?);
        assert_eq!(got[0], values[start as usize * 64]);
    }
    Ok(())
}
