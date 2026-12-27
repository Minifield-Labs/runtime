//! Decode dispatch after packed storage, alias and lease validation.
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
    options.int8_decode
        && sm >= (8, 6)
        && (1..=4).contains(&tokens)
        && width > 0
        && width % 128 == 0
        && matches!((a, b), (Format::Int8, Format::Int8))
}

pub(super) fn grid(rows: u64, tokens: u64) -> Result<[u32; 3]> {
    let blocks = rows.div_ceil(4);
    if blocks > i32::MAX as u64 || tokens > u64::from(u16::MAX) {
        return Err(ExecutorError::ResourceLimit("CUDA INT8 grid exceeds limit"));
    }
    Ok([p(blocks)?, 1, 1])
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
        let enabled = CudaOptions { int8_decode: true };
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
        assert!(grid(u64::MAX, 1).is_err());
        assert!(grid(1, 65536).is_err());
        assert!(product(128, u64::MAX).is_err());
        let scratch = Bucket::Classified(AllocationClass::Scratch);
        assert_eq!(scratch.allocation_bytes(384)?, 512);
        assert_eq!(scratch.allocation_bytes(12)?, 256);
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
    #[allow(clippy::float_cmp)]
    fn int8_decode_basis_and_alias() -> Result<()> {
        use minifield_engine_api::{CompletionPoll, InferenceCompletion, ResourceLimits};
        let mut gpu = CudaBackend::new_with_options(
            101,
            ResourceLimits {
                max_total_bytes: 1 << 24,
                max_allocation_bytes: 1 << 22,
                max_pending_operations: 16,
            },
            CudaOptions { int8_decode: true },
        )?;
        let shape = Shape::new(&[4, 256])?;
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
        };
        assert!(
            gpu.packed_linear(&mut out, &alias, &codes, &scales)
                .is_err()
        );
        for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut values = vec![0.; 1024];
            for (i, v) in (0_u8..128).zip(&mut values[..128]) {
                *v = f32::from(i) - 64.5;
            }
            values[127] = -127.;
            values[128] = 254.;
            values[129] = -5.;
            values[130] = -0.;
            values[512] = f32::from_bits(1);
            values[640] = 1e30;
            values[768] = poison;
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
            for (a, x) in actual[..128].iter().zip(&values) {
                assert_eq!(*a, x.round_ties_even());
            }
            assert_eq!(&actual[128..131], &[254., -4., 0.]);
            assert!(actual[131..512].iter().all(|&x| x == 0.));
            assert_eq!(actual[512], values[512]);
            assert!((actual[640] / values[640] - 1.).abs() < 1e-6);
            assert!(actual[768..].iter().all(|x| x.is_nan()));
        }
        assert_eq!(gpu.dispatch_counts().get("int8_linear_dp4a"), Some(&3));
        Ok(())
    }
}
