//! Signed projection dispatch after packed storage, alias and lease validation.
use super::{
    AllocationClass, CudaBackend, CudaBuffer, DType, ExecutorError, Format, Kernel, Result, Shape,
    p, product,
};
use crate::CudaOptions;

pub(super) fn admit(
    options: CudaOptions,
    sm: (u32, u32),
    tokens: u64,
    width: u64,
    a: Format,
    b: Format,
) -> bool {
    ((options.int8_decode && sm >= (8, 6) && (1..=4).contains(&tokens))
        || (options.int8_prefill && sm >= (8, 0) && tokens >= 16))
        && width > 0
        && width % 128 == 0
        && matches!((a, b), (Format::Int8, Format::Int8))
}

pub(super) fn grid(rows: u64, tokens: u64) -> Result<[u32; 3]> {
    let blocks = rows.div_ceil(4);
    if blocks > i32::MAX as u64 || tokens > u64::from(u16::MAX) {
        return Err(ExecutorError::ResourceLimit("CUDA INT8 grid exceeds limit"));
    }
    Ok([p(blocks)?, p(tokens.div_ceil(4))?, 1])
}

fn mma_grid(rows: u64, tokens: u64) -> Result<[u32; 3]> {
    let columns = rows.div_ceil(64);
    let tiles = tokens.div_ceil(32);
    if columns > i32::MAX as u64 || tiles > u64::from(u16::MAX) {
        return Err(ExecutorError::ResourceLimit(
            "CUDA INT8 matrix grid exceeds limit",
        ));
    }
    Ok([p(columns)?, p(tiles)?, 1])
}

pub(super) fn consumer(
    rows: u64,
    tokens: u64,
    selected: u64,
    pair: bool,
) -> Result<(Kernel, [u32; 3])> {
    let (single, paired, extent) = if selected >= 16 {
        (
            Kernel::Int8LinearMma,
            Kernel::Int8PairMma,
            mma_grid(rows, tokens)?,
        )
    } else {
        (
            Kernel::Int8LinearDp4a,
            Kernel::Int8PairDp4a,
            grid(rows, tokens)?,
        )
    };
    Ok((if pair { paired } else { single }, extent))
}

impl CudaBackend {
    pub(super) fn quantize_int8(
        &self,
        tokens: u64,
        width: u64,
        input: &CudaBuffer,
        up: &CudaBuffer,
        fused: bool,
    ) -> Result<(CudaBuffer, CudaBuffer)> {
        let groups = width / 128;
        let count = product(tokens, groups)?;
        if count > i32::MAX as u64 {
            return Err(ExecutorError::ResourceLimit(
                "CUDA quantizer grid exceeds limit",
            ));
        }
        let grid = [p(count)?, 1, 1];
        // Neither temporary is submitted until both physical bucket reservations succeed.
        // Earlier consumers are ordered before this write on the same stream.
        // Both capacities are proportional to group count, and the prior launch
        // still retains the allocations until submission completion.
        let (bytes, scales) = if let Some(pair) = self.device.int8_scratch.take()
            && pair.0.descriptor.layout.byte_extent() >= product(count, 128)?
        {
            pair
        } else {
            let bytes = self.allocate_uninit(
                Shape::new(&[tokens, width])?,
                DType::U8,
                AllocationClass::Scratch,
            )?;
            let scales = self.new_scratch(Shape::new(&[tokens, groups])?)?;
            (bytes, scales)
        };
        self.device.launch(
            Kernel::Int8Quantize,
            &[&bytes, &scales, input, up],
            &[u32::from(fused)],
            grid,
            [32, 1, 1],
            0,
        )?;
        Ok((bytes, scales))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Bucket;
    #[cfg(target_os = "linux")]
    use minifield_engine_api::InferenceOps;

    #[test]
    fn int8_decode_admission_and_extents() -> Result<()> {
        let enabled = CudaOptions {
            int8_decode: true,
            int8_prefill: false,
            decode_graph: false,
        };
        let int = Format::Int8;
        for t in 0..=16 {
            assert_eq!(
                admit(enabled, (8, 6), t, 128, int, int),
                (1..=4).contains(&t)
            );
        }
        assert!(!admit(CudaOptions::default(), (9, 0), 1, 128, int, int));
        assert!(!admit(enabled, (8, 5), 1, 128, int, int));
        for k in [0, 1, 127, 129, 255] {
            assert!(!admit(enabled, (9, 0), 1, k, int, int));
        }
        for other in [Format::Ternary, Format::Nf4] {
            assert!(!admit(enabled, (9, 0), 1, 128, int, other));
            assert!(!admit(enabled, (9, 0), 1, 128, other, int));
        }
        assert!(admit(enabled, (9, 0), 4, 384, int, int));
        assert_eq!(grid(17, 4)?, [5, 1, 1]);
        assert_eq!(
            consumer(17, 16, 1, true)?,
            (Kernel::Int8PairDp4a, [5, 4, 1])
        );
        assert_eq!(
            consumer(17, 5, 1, false)?,
            (Kernel::Int8LinearDp4a, [5, 2, 1])
        );
        assert!(grid(u64::MAX, 1).is_err());
        assert!(grid(1, 65536).is_err());
        assert!(product(128, u64::MAX).is_err());
        let scratch = Bucket::Classified(AllocationClass::Scratch);
        assert_eq!(scratch.allocation_bytes(384)?, 512);
        assert_eq!(scratch.allocation_bytes(12)?, 256);
        Ok(())
    }

    #[test]
    fn int8_prefill_admission_and_tiles() -> Result<()> {
        let prefill = CudaOptions {
            int8_decode: false,
            int8_prefill: true,
            decode_graph: false,
        };
        let both = CudaOptions {
            int8_decode: true,
            ..prefill
        };
        let int = Format::Int8;
        for sm in [(8, 0), (8, 6), (9, 0)] {
            for t in [
                0, 1, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 95, 96, 97, 128, 318, 345,
            ] {
                assert_eq!(admit(prefill, sm, t, 128, int, int), t >= 16);
                assert_eq!(
                    admit(both, sm, t, 128, int, int),
                    t >= 16 || (sm >= (8, 6) && (1..=4).contains(&t))
                );
            }
        }
        assert!(!admit(prefill, (7, 5), 16, 128, int, int));
        assert!(!admit(CudaOptions::default(), (8, 6), 16, 128, int, int));
        for k in [0, 1, 127, 129, 255] {
            assert!(!admit(prefill, (8, 6), 16, k, int, int));
        }
        for other in [Format::Nf4, Format::Ternary] {
            assert!(!admit(prefill, (8, 6), 16, 128, int, other));
            assert!(!admit(prefill, (8, 6), 16, 128, other, int));
        }
        assert_eq!(mma_grid(65, 33)?, [2, 2, 1]);
        assert!(mma_grid(u64::MAX, 16).is_err());
        assert!(mma_grid(1, 65536 * 32).is_err());
        Ok(())
    }

    #[test]
    #[allow(clippy::cast_possible_truncation)]
    fn int8_decode_signed_packs() {
        let encode = |x: f32| (x.round_ties_even().clamp(-127., 127.) as i8).to_ne_bytes()[0];
        assert_eq!([-200., -1.5, 0.5, 127.5].map(encode), [129, 254, 0, 127]);
        assert_eq!([0., -0., 2.5, -2.5].map(encode), [0, 0, 2, 254]);
        assert!((-255_i16..=255).all(|x| encode(f32::from(x)) != 128));
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires native CUDA"]
    fn int8_decode_basis_and_alias() -> Result<()> {
        basis_and_alias(4, "int8_linear_dp4a")
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires native CUDA"]
    fn int8_prefill_basis_and_alias() -> Result<()> {
        basis_and_alias(17, "int8_linear_mma")
    }

    #[cfg(target_os = "linux")]
    #[allow(clippy::float_cmp)]
    fn check_basis(actual: &[f32], values: &[f32], quantized: bool) {
        for (a, x) in actual[..128].iter().zip(values) {
            assert_eq!(*a, if quantized { x.round_ties_even() } else { *x });
        }
        assert_eq!(
            &actual[128..131],
            &[254., if quantized { -4. } else { -5. }, 0.]
        );
        assert!(actual[131..512].iter().all(|&x| x == 0.));
        assert_eq!(actual[512], values[512]);
        assert!((actual[640] / values[640] - 1.).abs() < 1e-6);
        if quantized {
            assert!(actual[768..1024].iter().all(|x| x.is_nan()));
        } else {
            // A nonzero basis coefficient preserves an infinity in eager GEMV.
            assert!(!actual[768].is_finite());
            assert!(actual[769..1024].iter().all(|x| x.is_nan()));
        }
        assert_eq!(actual[1024..], values[1024..]);
    }

    #[cfg(target_os = "linux")]
    fn basis_and_alias(rows: u8, kernel: &str) -> Result<()> {
        use minifield_engine_api::{CompletionPoll, InferenceCompletion, ResourceLimits};
        let mut gpu = CudaBackend::new_with_options(
            101,
            ResourceLimits {
                max_total_bytes: 1 << 24,
                max_allocation_bytes: 1 << 22,
                max_pending_operations: 16,
            },
            CudaOptions {
                int8_decode: rows == 4,
                int8_prefill: rows >= 16,
                decode_graph: false,
            },
        )?;
        let info = gpu.device_info();
        let sm = (info.compute_major, info.compute_minor);
        let quantized = sm >= if rows == 4 { (8, 6) } else { (8, 0) };
        let shape = Shape::new(&[u64::from(rows), 256])?;
        let mut basis = vec![0; 256 * 256];
        for i in 0..256 {
            basis[i * 257] = 1;
        }
        let codes =
            gpu.upload_u8_classified(Shape::new(&[256, 256])?, &basis, AllocationClass::Weight)?;
        let scales = gpu.upload_f32(Shape::new(&[256, 2])?, &[1.; 512])?;
        let mut out = gpu.allocate_f32(shape)?;
        let alias = CudaBuffer {
            descriptor: out.descriptor,
            lease: out.lease.clone(),
            allocation: out.allocation.clone(),
            graph: None,
        };
        assert!(
            gpu.packed_linear(&mut out, &alias, &codes, &scales)
                .is_err()
        );
        for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut values = vec![0.; usize::from(rows) * 256];
            for (i, v) in (0_u8..128).zip(&mut values[..128]) {
                *v = f32::from(i) - 64.5;
            }
            values[127] = -127.;
            values[128] = 254.;
            values[129] = -5.;
            values[130] = -0.;
            // The baseline dual-half prefill can represent neither extreme.
            let half_fallback = !quantized && rows >= 16;
            values[512] = if half_fallback {
                0.125
            } else {
                f32::from_bits(1)
            };
            values[640] = if half_fallback { 1024. } else { 1e30 };
            values[768] = poison;
            for (row, spike) in values[1024..]
                .chunks_exact_mut(256)
                .zip([3, 4, 15, 16, 31, 32, 63, 64, 95, 96, 127, 128, 255])
            {
                row[spike] = if spike % 2 == 0 { 127. } else { -254. };
            }
            let x = gpu.upload_f32(shape, &values)?;
            gpu.packed_linear(&mut out, &x, &codes, &scales)?;
            let mut task = gpu.read_f32_async(&out)?;
            let start = std::time::Instant::now();
            let actual = loop {
                if let CompletionPoll::Ready(result) = task.poll_step() {
                    break result?;
                }
                assert!(start.elapsed().as_secs() < 20);
            };
            check_basis(&actual, &values, quantized);
        }
        let counts = gpu.dispatch_counts();
        let fallback = if rows == 4 {
            "packed_linear_gemv"
        } else {
            "packed_linear_mma"
        };
        let selected = 3 * u64::from(quantized);
        assert_eq!(counts.get(kernel).copied().unwrap_or_default(), selected);
        assert_eq!(
            counts.get("int8_quantize").copied().unwrap_or_default(),
            selected
        );
        assert_eq!(
            counts.get(fallback).copied().unwrap_or_default(),
            3 - selected
        );
        Ok(())
    }
}
