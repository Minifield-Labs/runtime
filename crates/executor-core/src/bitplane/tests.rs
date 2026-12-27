#![allow(
    clippy::expect_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]

use super::*;
use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{BitplaneLayout, BitplaneScale, ResourceLimits};
use prepare::{exact_half, residual_norms};

#[test]
fn physical_fragments_round_trip_all_codes_and_compact_tail() -> Result<()> {
    let (v, k) = (16_387_usize, 256_usize);
    let source: Vec<_> = (0..v * k)
        .map(|i| ((i * 71 + i / 256) % 255) as u8 ^ 127)
        .collect();
    let scales = [1.0, -0.0].repeat(v);
    for layout in [BitplaneLayout::MetalK8, BitplaneLayout::CudaK32] {
        let spec = BitplaneSpec::new(v as u64, k as u64, layout, BitplaneScale::F16)?;
        let mut builder = SplitBuilder::new(spec)?;
        assert!(
            builder
                .push(&source[..k], &[1.0, 1.0_f32.next_up()])
                .is_err()
        );
        builder.push(&source[..k], &scales[..2])?;
        builder.push(&source[k..], &scales[2..])?;
        let (bytes, meta) = builder.finish()?;
        assert_eq!(bytes.len(), v * k);
        assert_eq!(meta.len(), v * 36);
        assert_eq!(&meta[v * 32..], &[0, 60, 0, 128].repeat(v));
        let mut high = bytes[..v * k / 2].iter();
        let fragment = if layout == BitplaneLayout::MetalK8 {
            8
        } else {
            32
        };
        for rows in (0..v).step_by(8) {
            for start in (0..k).step_by(fragment) {
                for r in rows..v.min(rows + 8) {
                    for pair in 0..fragment / 2 {
                        let offset = if fragment == 8 {
                            pair * 2
                        } else {
                            [0, 2, 16, 18, 4, 6, 20, 22, 8, 10, 24, 26, 12, 14, 28, 30][pair]
                        };
                        let index = r * k + start + offset;
                        let hi = *high.next().expect("fragment");
                        let lo = bytes[v * k / 2 + index / 2];
                        assert_eq!(source[index], (hi << 4) | (lo & 15));
                        assert_eq!(source[index + 1], (hi & 240) | (lo >> 4));
                    }
                }
            }
        }
        assert!(high.next().is_none());
    }
    Ok(())
}

#[test]
fn scale_encoding_is_exact_including_signed_zero_and_subnormals() -> Result<()> {
    for bits in 0..=u16::MAX {
        let exp = (bits >> 10) & 31;
        if exp == 31 {
            continue;
        }
        let fraction = f32::from(bits & 1023);
        let abs = if exp == 0 {
            fraction * 2_f32.powi(-24)
        } else {
            (1.0 + fraction / 1024.0) * 2_f32.powi(i32::from(exp) - 15)
        };
        assert_eq!(
            exact_half(if bits < 32768 { abs } else { -abs }),
            Some(bits)
        );
    }
    for value in [1.0_f32.next_up(), f32::from_bits(1), 65536.0, f32::MAX] {
        assert_eq!(scale_encoding(&[1.0, value])?, BitplaneScale::F32);
    }
    for value in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        assert!(scale_encoding(&[1.0_f32.next_up(), value]).is_err());
    }
    Ok(())
}

#[test]
fn staged_f32_scales_keep_every_bit_and_reject_incomplete_rows() -> Result<()> {
    let spec = BitplaneSpec::new(16384, 256, BitplaneLayout::MetalK8, BitplaneScale::F32)?;
    let mut builder = SplitBuilder::new(spec)?;
    assert!(builder.push(&[0; 255], &[1.0; 2]).is_err());
    assert!(builder.push(&[128; 256], &[1.0; 2]).is_err());
    assert!(builder.push(&[1; 256], &[1.0, f32::INFINITY]).is_err());
    let scales = [f32::from_bits(1), -1.0_f32.next_up()];
    builder.push(&[8; 256], &scales)?;
    assert!(matches!(
        builder.finish(),
        Err(ExecutorError::InvalidShape(_))
    ));
    let mut builder = SplitBuilder::new(spec)?;
    let rows = vec![8; 256 * 16384];
    builder.push(&rows, &scales.repeat(16384))?;
    assert!(builder.push(&[0; 256], &[1.0; 2]).is_err());
    let (_, metadata) = builder.finish()?;
    for bytes in metadata[32 * 16384..].chunks_exact(8) {
        assert_eq!(bytes[..4], scales[0].to_le_bytes());
        assert_eq!(bytes[4..], scales[1].to_le_bytes());
    }
    Ok(())
}

#[test]
fn every_residual_slice_encloses_direct_sum() {
    for width in [256, 768, 1024, 2048, 2304] {
        let mut row: Vec<_> = (0..width).map(|i| (i % 16) as u8).collect();
        let scales: Vec<_> = (0..width / 128)
            .map(|g: usize| (if g.is_multiple_of(2) { 1.0 } else { -1.0 }) * ((g + 1) as f32 / 7.0))
            .collect();
        let norms = residual_norms(&row, &scales);
        for (j, rho) in norms.into_iter().enumerate() {
            let direct = (j * width / 8..(j + 1) * width / 8)
                .map(|i| ((f64::from(row[i]) - 8.0) * f64::from(scales[i / 128])).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(f64::from(rho) >= direct && f64::from(rho) <= direct * (1.0 + 2e-7));
        }
        row.fill(8);
        assert_eq!(residual_norms(&row, &scales).map(f32::to_bits), [0; 8]);
        row[0] = 9;
        row[1] = 9;
        assert!(residual_norms(&row, &vec![f32::MAX; width / 128])[0].is_infinite());
        if width >= 2048 {
            row[1] = 8;
            row[128] = 9;
            let mut edge = vec![1.0; width / 128];
            edge[1] = 2.0_f32.powi(-30);
            assert!(residual_norms(&row, &edge)[0] > 1.0);
        }
    }
}

#[test]
fn admission_and_physical_accounting() -> Result<()> {
    for (v, k, valid) in [
        (16383, 256, false),
        (16384, 128, false),
        (16384, 256, true),
        (16385, 384, false),
        (1 << 24, 256, true),
        ((1 << 24) + 1, 256, false),
        (16384, 0, false),
    ] {
        assert_eq!(BitplaneSpec::eligible(v, k), valid);
    }
    let cuda = |v| BitplaneSpec::new(v, 512, BitplaneLayout::CudaK32, BitplaneScale::F32);
    assert_eq!(cuda(1 << 23)?.code_bytes(), 1 << 32);
    assert!(matches!(
        cuda((1 << 23) + 1),
        Err(ExecutorError::Overflow(_))
    ));
    let make = |k, scale| BitplaneSpec::new(128_000, k, BitplaneLayout::CudaK32, scale);
    assert!(make(u64::MAX - 255, BitplaneScale::F16).is_err());
    assert_eq!(
        make(2048, BitplaneScale::F16)?.assigned_bytes(),
        270_336_000
    );
    assert_eq!(
        make(2048, BitplaneScale::F32)?.assigned_bytes(),
        274_432_000
    );
    assert_eq!(
        make(256, BitplaneScale::F16)?.assigned_bytes(),
        128_000 * 292
    );
    Ok(())
}

#[test]
fn cpu_is_canonical_and_rejects_invalid_sources_before_upload() -> Result<()> {
    let mut cpu = CpuBackend::new(
        1,
        ResourceLimits {
            max_allocation_bytes: 1 << 23,
            max_total_bytes: 1 << 24,
            max_pending_operations: 32,
        },
    );
    for policy in [
        BitplaneHeadPolicy::default(),
        BitplaneHeadPolicy::Auto { expected_rows: 1 },
        BitplaneHeadPolicy::Auto { expected_rows: 8 },
    ] {
        for (k, codes, scales) in [
            (128, &[128_u8; 128][..], &[1.0][..]),
            (128, &[0; 128], &[f32::NAN]),
            (128, &[0; 128], &[]),
            (128, &[0; 127], &[1.0]),
            (0, &[], &[]),
            (127, &[0; 127], &[1.0]),
        ] {
            assert!(PreparedInt8Head::upload(&mut cpu, 1, k, codes, scales, policy).is_err());
        }
        assert_eq!(cpu.resource_report().resident_weight_bytes, 0);
        let large = PreparedInt8Head::upload(
            &mut cpu,
            16384,
            256,
            &vec![1; 16384 * 256],
            &vec![0.5; 32768],
            policy,
        )?;
        assert!(large.spec().is_none());
        assert_eq!(large.assigned_bytes(), 16384 * 264);
        assert_eq!(
            cpu.resource_report().resident_weight_bytes,
            large.assigned_bytes()
        );
        drop(large);
        let head =
            PreparedInt8Head::upload(&mut cpu, 3, 128, &[1; 384], &[-1.0, 2.0, 2.0], policy)?;
        for t in [0, 1, 7, 8, 9, 16, 17] {
            let input = cpu.upload_f32(Shape::new(&[t, 128])?, &vec![1.0; t as usize * 128])?;
            let mut output = cpu.allocate_f32(Shape::new(&[t])?)?;
            assert!(
                head.argmax(&mut cpu, &mut output, &input, t, Some(&[]), None)
                    .is_err()
            );
            assert!(
                head.argmax(&mut cpu, &mut output, &input, t + 1, None, None)
                    .is_err()
            );
            head.argmax(&mut cpu, &mut output, &input, t, None, None)?;
            assert_eq!(cpu.read_f32(&output)?, vec![1.0; t as usize]);
            head.argmax(&mut cpu, &mut output, &input, t, Some(&[4]), None)?;
            assert_eq!(cpu.read_f32(&output)?, vec![2.0; t as usize]);
        }
        let mut rows = cpu.allocate_f32(Shape::new(&[1, 128])?)?;
        head.gather_rows(&cpu, &mut rows, TokenIds::Host(&[0]))?;
        assert_eq!(cpu.read_f32(&rows)?, vec![-1.0; 128]);
    }
    Ok(())
}

// Stream repeated row patterns rather than materializing or recomputing identical
// 1024-element dots. The canonical oracle never decodes the centered representation.
fn interval(pattern: usize, token: usize) -> (f64, f64, f64) {
    let mut row = [0_u8; 1024];
    let mut scales = [0.0_f32; 8];
    let mut exact = 0.0;
    let mut approx = 0.0;
    let mut x2 = [0.0_f64; 8];
    let mut conversion = 0.0;
    for (i, q) in row.iter_mut().enumerate() {
        let sign = if i.is_multiple_of(2) { 1_i8 } else { -1 };
        let value = match pattern {
            0 | 1 => 119 * sign,
            2 => 118 * sign,
            _ => i8::try_from(i16::try_from((i * 31 + pattern) % 251).expect("range") - 125)
                .expect("code"),
        };
        *q = value.to_ne_bytes()[0];
        let g = i / 128;
        scales[g] = if g == 7 && pattern == 1 {
            0.5_f32.next_up()
        } else if g.is_multiple_of(2) {
            1.0
        } else {
            0.5
        };
        let scale = f64::from(scales[g]);
        let y = f64::from(sign) * (1.0 + (token as f64) / 16.0);
        let x = y * (1.0 + 2_f64.powi(-13));
        x2[g] += x * x;
        exact += f64::from(value) * scale * x;
        let high = f64::from(value.div_euclid(16)) * 16.0 + 8.0;
        approx += high * scale * y;
        conversion += (high * scale * (x - y)).abs();
    }
    let rho = residual_norms(&row, &scales);
    let error = rho
        .into_iter()
        .zip(x2)
        .fold(conversion.next_up(), |sum, (r, x)| {
            (sum + (f64::from(r) * x.sqrt().next_up()).next_up()).next_up()
        });
    (
        exact,
        (approx - error).next_down(),
        (approx + error).next_up(),
    )
}

#[test]
fn streamed_masked_first_maximum_survives_inclusive_tile_emission() {
    let mut upper = vec![f64::NEG_INFINITY; 4096];
    for tokens in [1, 4, 16] {
        for t in 0..tokens {
            let table: Vec<_> = (0..32).map(|p| interval(p, t)).collect();
            for tied in [false, true] {
                let get = |r: usize| {
                    table[if tied {
                        0
                    } else if r >= 32760 {
                        r % 3
                    } else {
                        3 + r % 29
                    }]
                };
                let allowed = |r: usize| !r.is_multiple_of(13) && r != 32761;
                let mut best = (f64::NEG_INFINITY, usize::MAX);
                let mut threshold = f64::NEG_INFINITY;
                upper.fill(f64::NEG_INFINITY);
                for r in (0..32768).filter(|&r| allowed(r)) {
                    let (score, lo, hi) = get(r);
                    assert!(lo <= score && score <= hi);
                    if score > best.0 {
                        best = (score, r);
                    }
                    threshold = threshold.max(lo);
                    upper[r / 8] = upper[r / 8].max(hi);
                }
                let mut verified = (f64::NEG_INFINITY, usize::MAX);
                let mut count = 0;
                for (tile, &hi) in upper.iter().enumerate() {
                    if hi < threshold {
                        continue;
                    }
                    count += 1;
                    for r in (tile * 8..tile * 8 + 8).filter(|&r| allowed(r)) {
                        let score = get(r).0;
                        if score > verified.0 {
                            verified = (score, r);
                        }
                    }
                }
                assert_eq!(verified.1, best.1);
                assert_eq!(count == 4096, tied);
            }
        }
    }
}
