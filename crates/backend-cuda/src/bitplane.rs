//! Checked launch geometry for the CUDA K32 split vocabulary head.

use crate::{CudaBackend, CudaBuffer, Kernel, p, product};
use minifield_engine_api::{
    AllocationClass, BitplaneHeadRef, BitplaneLayout, BitplaneScale, BitplaneSpec, DType,
    ExecutorError, InferenceOps, Result, Shape, TokenIds,
};

type Head<'a> = BitplaneHeadRef<'a, CudaBuffer>;

pub(super) fn layout(major: u32) -> Option<BitplaneLayout> {
    (major >= 8).then_some(BitplaneLayout::CudaK32)
}

fn geometry(spec: BitplaneSpec, tokens: u64) -> Result<[u32; 4]> {
    // BitplaneSpec checks CUDA code offsets. Split kernels use u32 element
    // offsets for the activation and projection arrays.
    p(product(tokens, spec.vocab())?)?;
    Ok(gather_geometry(spec, tokens)?.0)
}

fn gather_geometry(spec: BitplaneSpec, tokens: u64) -> Result<([u32; 4], u32)> {
    let threads = p(product(tokens, spec.width())?)?;
    let args = [
        p(tokens)?,
        p(spec.vocab())?,
        p(spec.width())?,
        u32::from(spec.scale() == BitplaneScale::F16),
    ];
    Ok((args, threads))
}

struct Screen {
    params: [u32; 14],
    bytes: u64,
}

impl Screen {
    fn new(spec: BitplaneSpec, tokens: u64, masked: bool, diagnostics: bool) -> Result<Self> {
        if !(1..=BitplaneSpec::MAX_TOKENS).contains(&tokens) {
            return Err(ExecutorError::InvalidShape("CUDA bitplane screen batch"));
        }
        let [t, v, k, half] = geometry(spec, tokens)?;
        let tiles = spec.vocab().div_ceil(8);
        let blocks = tiles.div_ceil(8);
        let workers = 1024;
        // Per token, in 32-bit words. GEMV reuses packed activations for
        // partials. MMA reuses them for exact FP22 pairs, and its four
        // packed upper pairs per tile for partials. After seed reduction
        // the block triples become queues. Each original N lane owns one
        // queue of (row, token mask) pairs in the first eight token slices.
        let matrix = t >= 8;
        let activation = if matrix {
            u64::from(k)
        } else {
            33 * u64::from(k / 128)
        };
        let upper = 16 + activation.max(2 * workers);
        let queue = upper + if matrix { 4 * tiles } else { tiles };
        let stride = queue
            + if matrix {
                2 * tiles
            } else {
                tiles.max(3 * blocks)
            };
        let words = product(tokens, stride)?;
        p(words)?;
        Ok(Self {
            params: [
                t,
                v,
                k,
                half,
                u32::from(masked),
                u32::from(diagnostics),
                p(tiles)?,
                p(blocks)?,
                p(workers)?,
                p(stride)?,
                p(upper)?,
                p(queue)?,
                0,
                0,
            ],
            bytes: product(words, 4)?,
        })
    }

    fn arena(&self, backend: &CudaBackend) -> Result<CudaBuffer> {
        backend.allocate_uninit(
            Shape::new(&[self.bytes])?,
            DType::U8,
            AllocationClass::Scratch,
        )
    }

    fn start(
        &self,
        backend: &CudaBackend,
        arena: &CudaBuffer,
        input: &CudaBuffer,
        head: Head<'_>,
        mask: &CudaBuffer,
        intervals: &CudaBuffer,
    ) -> Result<()> {
        backend.device.launch(
            Kernel::BitplanePrep,
            &[arena, input],
            &self.params,
            [self.params[0], 1, 1],
            [256, 1, 1],
            0,
        )?;
        backend.device.launch(
            Kernel::BitplaneScreen,
            &[arena, head.codes(), head.metadata(), mask, intervals],
            &self.params,
            [self.params[7], 1, 1],
            [256, 1, 1],
            0,
        )
    }
}

impl CudaBackend {
    fn check_head(&self, head: Head<'_>) -> Result<BitplaneSpec> {
        if self.graph_control().is_some() {
            return Err(ExecutorError::Unsupported(
                "CUDA split heads require eager execution",
            ));
        }
        let spec = head.spec();
        if self.bitplane_head_layout() != Some(spec.layout()) {
            return Err(ExecutorError::Unsupported("CUDA split layout unavailable"));
        }
        self.check(head.codes(), DType::U8)?;
        self.check(head.metadata(), DType::U8)?;
        Self::distinct(head.codes(), &[head.metadata()])?;
        if Self::shape(head.codes()) != Shape::new(&[spec.vocab(), spec.width()])?
            || Self::shape(head.metadata()) != Shape::new(&[spec.metadata_bytes()])?
        {
            return Err(ExecutorError::InvalidShape("CUDA split head storage"));
        }
        Ok(spec)
    }

    pub(super) fn split_argmax(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        head: Head<'_>,
        tokens: u64,
        mask: Option<&[u64]>,
        diagnostics: Option<&CudaBuffer>,
    ) -> Result<()> {
        let spec = self.check_head(head)?;
        self.check(input, DType::F32)?;
        if Self::shape(input) != Shape::new(&[tokens, spec.width()])? {
            return Err(ExecutorError::InvalidShape("CUDA bitplane input"));
        }
        self.output(output, Shape::new(&[tokens])?)?;
        Self::distinct(output, &[input, head.codes(), head.metadata()])?;
        if !spec.layout().screens(tokens) {
            if diagnostics.is_some() {
                return Err(ExecutorError::Unsupported(
                    "CUDA head batch is not screened",
                ));
            }
            let staged = self.stage_mask(mask, spec.vocab())?;
            let logits = self.new_scratch(Shape::new(&[tokens, spec.vocab()])?)?;
            self.launch_projection(&logits, input, head, tokens)?;
            return self.reduce_argmax(output, &logits, staged.as_ref(), tokens, spec.vocab());
        }
        let plan = Screen::new(spec, tokens, mask.is_some(), diagnostics.is_some())?;
        if let Some(diag) = diagnostics {
            self.output(diag, Shape::new(&[tokens, 3])?)?;
            Self::distinct(diag, &[output, input, head.codes(), head.metadata()])?;
        }
        let staged = self.stage_mask(mask, spec.vocab())?;
        let mask_buffer = staged.as_ref().unwrap_or(input);
        let arena = plan.arena(self)?;
        plan.start(self, &arena, input, head, mask_buffer, output)?;
        let args = &plan.params;
        let buffers = [&arena, input, head.codes(), head.metadata(), mask_buffer];
        let per_token = [args[0], 1, 1];
        self.device.launch(
            Kernel::BitplaneSeed,
            &buffers,
            args,
            per_token,
            [256, 1, 1],
            0,
        )?;
        let batches = if tokens >= 8 { 1 } else { args[0] };
        self.device.launch(
            Kernel::BitplaneEmit,
            &[&arena, input],
            args,
            [args[6].div_ceil(256), batches, 1],
            [256, 1, 1],
            0,
        )?;
        self.device.launch(
            Kernel::BitplaneExact,
            &buffers,
            args,
            [args[8] / 4, batches, 1],
            [128, 1, 1],
            0,
        )?;
        self.device.launch(
            Kernel::BitplaneFinal,
            &[output, &arena, diagnostics.unwrap_or(output)],
            args,
            per_token,
            [256, 1, 1],
            0,
        )
    }

    pub(super) fn project_head(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        head: Head<'_>,
    ) -> Result<()> {
        let spec = self.check_head(head)?;
        self.check(input, DType::F32)?;
        let shape = Self::shape(input);
        if shape.rank() != 2 || shape.dim(1)? != spec.width() {
            return Err(ExecutorError::InvalidShape("CUDA split projection input"));
        }
        let tokens = shape.dim(0)?;
        self.output(output, Shape::new(&[tokens, spec.vocab()])?)?;
        Self::distinct(output, &[input, head.codes(), head.metadata()])?;
        self.launch_projection(output, input, head, tokens)
    }

    fn launch_projection(
        &self,
        output: &CudaBuffer,
        input: &CudaBuffer,
        head: Head<'_>,
        tokens: u64,
    ) -> Result<()> {
        let args = geometry(head.spec(), tokens)?;
        if tokens == 0 {
            return Ok(());
        }
        let batches = if tokens < 8 {
            tokens
        } else {
            tokens.div_ceil(16)
        };
        if batches > 65_535 {
            return Err(ExecutorError::ResourceLimit("CUDA split projection grid"));
        }
        self.device.launch(
            Kernel::BitplaneLinear,
            &[output, input, head.codes(), head.metadata()],
            &args,
            [args[1].div_ceil(32), p(batches)?, 1],
            [128, 1, 1],
            0,
        )
    }

    pub(super) fn gather_head(
        &self,
        output: &mut CudaBuffer,
        head: Head<'_>,
        ids: &TokenIds<'_, Self>,
    ) -> Result<()> {
        let spec = self.check_head(head)?;
        let shape = Self::shape(output);
        if shape.rank() != 2 || shape.dim(1)? != spec.width() {
            return Err(ExecutorError::InvalidShape("CUDA split gather output"));
        }
        self.output(output, shape)?;
        Self::distinct(output, &[head.codes(), head.metadata()])?;
        let tokens = shape.dim(0)?;
        let (args, threads) = gather_geometry(spec, tokens)?;
        let selectors = self.ids(ids, tokens, spec.vocab())?;
        Self::distinct(output, &[selectors.buffer()])?;
        self.device.dispatch(
            Kernel::BitplaneGather,
            &[output, head.codes(), head.metadata(), selectors.buffer()],
            &args,
            u64::from(threads),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Bucket;
    use minifield_engine_api::ResourceLimits;
    #[cfg(target_os = "linux")]
    use minifield_engine_api::{
        CompletionPoll, DecodePackedOps, InferenceCompletion, VerificationStatus,
    };

    #[test]
    fn gather_only_indexes_selected_rows() -> Result<()> {
        let spec = BitplaneSpec::new(131_072, 256, BitplaneLayout::CudaK32, BitplaneScale::F16)?;
        assert_eq!(gather_geometry(spec, 32_768)?.1, 8_388_608);
        assert!(geometry(spec, 32_768).is_err());
        assert!(gather_geometry(spec, 1 << 24).is_err());
        Ok(())
    }

    #[test]
    fn admission_and_workspace_bounds() -> Result<()> {
        assert_eq!(layout(7), None);
        for major in [8, 9, 10] {
            assert_eq!(layout(major), Some(BitplaneLayout::CudaK32));
        }
        let spec = BitplaneSpec::new(16_385, 256, BitplaneLayout::CudaK32, BitplaneScale::F32)?;
        let plan = Screen::new(spec, 1, false, false)?;
        assert_eq!(&plan.params[6..8], &[2049, 257]);
        // The compact final K32 tile owns exactly one 16-byte B fragment per step.
        assert_eq!(spec.code_bytes() / 2 - 2048 * 8 * 128, 8 * 16);
        assert!(Screen::new(spec, 0, false, false).is_err());
        assert!(Screen::new(spec, 17, false, false).is_err());
        assert!(geometry(spec, u64::MAX).is_err());
        assert!(geometry(spec, 1 << 24).is_err());
        assert!(geometry(spec, 1 << 18).is_err());
        let oversized =
            BitplaneSpec::new(1_048_577, 4096, BitplaneLayout::CudaK32, BitplaneScale::F16);
        assert!(matches!(oversized, Err(ExecutorError::Overflow(_))));
        let edge = BitplaneSpec::new(1_048_576, 4096, BitplaneLayout::CudaK32, BitplaneScale::F16)?;
        assert!(geometry(edge, 16).is_ok());
        let scratch = Bucket::Classified(AllocationClass::Scratch);
        let spec = BitplaneSpec::new(128_000, 2048, BitplaneLayout::CudaK32, BitplaneScale::F16)?;
        for tokens in [1, 8, 16] {
            let plan = Screen::new(spec, tokens, true, true)?;
            let bytes = scratch.allocation_bytes(plan.bytes)?;
            assert_eq!(
                bytes,
                if tokens < 8 {
                    262_144
                } else {
                    524_288 * tokens
                }
            );
            let limits = ResourceLimits {
                max_total_bytes: bytes - 1,
                max_allocation_bytes: bytes - 1,
                max_pending_operations: 1,
            };
            assert!(limits.validate_allocation(bytes, 0).is_err());
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn read(backend: &CudaBackend, buffer: &CudaBuffer) -> Result<Vec<f32>> {
        let mut completion = backend.read_f32_async(buffer)?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        loop {
            if let CompletionPoll::Ready(result) = completion.poll_step() {
                return result;
            }
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires native CUDA"]
    fn packed_argmax_keeps_near_ties_with_int8_activation_options() -> Result<()> {
        let mut backend = CudaBackend::new_with_options(
            19,
            ResourceLimits {
                max_total_bytes: 16 << 20,
                max_allocation_bytes: 4 << 20,
                max_pending_operations: 8,
            },
            crate::CudaOptions {
                int8_decode: true,
                int8_prefill: true,
                decode_graph: false,
            },
        )?;
        let mut basis = [0; 384];
        basis[0] = 1;
        basis[129] = 1;
        basis[258] = 1;
        let codes = backend.upload_u8_classified(
            Shape::new(&[3, 128])?,
            &basis,
            AllocationClass::Weight,
        )?;
        let scales = backend.upload_f32(Shape::new(&[3, 1])?, &[1.; 3])?;
        for tokens in [4_u8, 16] {
            // Activation quantization would tie the first two logits. Block the larger third.
            let mut values = vec![0.; usize::from(tokens) * 128];
            let mut expected = Vec::with_capacity(usize::from(tokens));
            for (i, row) in values.chunks_exact_mut(128).enumerate() {
                row[..3].copy_from_slice(&[0.999, 1., 127.]);
                if i % 2 == 0 {
                    row.swap(0, 1);
                }
                expected.push(if i % 2 == 0 { 0. } else { 1. });
            }
            let n = u64::from(tokens);
            let x = backend.upload_f32(Shape::new(&[n, 128])?, &values)?;
            let mut ids = backend.allocate_f32(Shape::new(&[n])?)?;
            backend.packed_argmax(&mut ids, &x, &codes, &scales, [n, 3], Some(&[3]))?;
            assert_eq!(read(&backend, &ids)?, expected);
            let mut scores = backend.allocate_f32(Shape::new(&[n, 3])?)?;
            backend.packed_head_linear(&mut scores, &x, &codes, &scales)?;
            backend.argmax_masked(&mut ids, &scores, &[3])?;
            assert_eq!(read(&backend, &ids)?, expected);
            let mut status = VerificationStatus::default();
            backend.verify_packed_head_linear(&mut scores, &x, &codes, &scales, &mut status)?;
            status.check(usize::from(tokens) - 1)?;
            let actual = read(&backend, &scores)?;
            for (score, row) in actual.chunks_exact(3).zip(values.chunks_exact(128)) {
                assert_eq!(score, &row[..3]);
            }
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires native CUDA sm_80+"]
    fn bitplane_mask_and_arena_stay_charged_until_retirement() -> Result<()> {
        let spec = BitplaneSpec::new(16_384, 256, BitplaneLayout::CudaK32, BitplaneScale::F16)?;
        let plan = Screen::new(spec, 4, true, false)?;
        let scratch = Bucket::Classified(AllocationClass::Scratch);
        let working = scratch.allocation_bytes(plan.bytes)? + 2048 + 4096 + 256;
        let mut backend = CudaBackend::new_on_device(
            20,
            0,
            ResourceLimits {
                max_allocation_bytes: spec.code_bytes(),
                max_total_bytes: spec.assigned_bytes() + working,
                max_pending_operations: 1,
            },
        )?;
        let weight = AllocationClass::Weight;
        let codes = backend.upload_u8_classified(
            Shape::new(&[16_384, 256])?,
            &vec![0; 16_384 * 256],
            weight,
        )?;
        let meta = backend.upload_u8_classified(
            Shape::new(&[spec.metadata_bytes()])?,
            &vec![0; 16_384 * 36],
            weight,
        )?;
        let x = backend.upload_f32_classified(
            Shape::new(&[4, 256])?,
            &[1.0; 4 * 256],
            AllocationClass::Scratch,
        )?;
        let mut ids = backend.allocate_f32_uninit(Shape::new(&[4])?, AllocationClass::Scratch)?;
        let head = BitplaneHeadRef::new(spec, &codes, &meta);
        backend.bitplane_argmax(&mut ids, &x, head, 4, Some(&[u64::MAX; 256]), None)?;
        drop((codes, meta, x));
        assert_eq!(
            backend.resource_report().resident_weight_bytes,
            spec.assigned_bytes()
        );
        assert_eq!(backend.resource_report().scratch_bytes, working);
        assert!(matches!(
            backend.read_f32_async(&ids),
            Err(ExecutorError::ResourceLimit(_))
        ));
        let mut fence = backend.fence()?;
        assert!(matches!(fence.cancel(), Err(ExecutorError::Unsupported(_))));
        drop(fence);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while backend.resource_report().pending_operations != 0 {
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert_eq!(backend.resource_report().resident_weight_bytes, 0);
        assert_eq!(backend.resource_report().scratch_bytes, working);
        assert_eq!(read(&backend, &ids)?, [0.0; 4]);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires native CUDA sm_80+"]
    #[allow(clippy::too_many_lines)]
    fn bitplane_intervals_enclose_native_scores_across_mma_crossover() -> Result<()> {
        let mut backend = CudaBackend::new_on_device(
            19,
            0,
            ResourceLimits {
                max_total_bytes: 64 << 20,
                max_allocation_bytes: 16 << 20,
                max_pending_operations: 8,
            },
        )?;
        assert_eq!(
            backend.bitplane_head_layout(),
            Some(BitplaneLayout::CudaK32)
        );
        let spec = BitplaneSpec::new(16_385, 256, BitplaneLayout::CudaK32, BitplaneScale::F32)?;
        let rows = spec.vocab();
        let shape = Shape::new(&[rows, 256])?;
        let mut canonical = vec![8; 16_385 * 256];
        // Adjacent +1/-1 cancel. The final row's extra 17 units at K=2
        // survive GEMV but 2^-26 vanishes in both MMA half inputs.
        canonical[16_384 * 256 + 2] = 25;
        canonical[16_385 * 256 - 1] = (-8_i8).to_ne_bytes()[0];
        let weight = AllocationClass::Weight;
        let scratch = AllocationClass::Scratch;
        let codes = backend.upload_u8_classified(shape, &canonical, weight)?;
        let mut planes = vec![0; canonical.len()];
        for (dst, pair) in planes[canonical.len() / 2..]
            .iter_mut()
            .zip(canonical.chunks_exact(2))
        {
            *dst = (pair[0] & 15) | pair[1] << 4;
        }
        // First lane K2 and last lane K31 in the compact one-row tail.
        planes[16_384 * 128 + 1] = 1;
        planes[16_385 * 128 - 1] = 0xf0;
        let split = backend.upload_u8_classified(shape, &planes, weight)?;
        let mut scales = vec![1.0; 16_385 * 2];
        // An extreme second group must not yield a certified interval.
        scales[3] = f32::MAX;
        let scale_buffer =
            backend.upload_f32_classified(Shape::new(&[rows, 2])?, &scales, weight)?;
        let mut meta = vec![0; 16_385 * 32];
        meta[16_384 * 32..16_384 * 32 + 4].copy_from_slice(&1_f32.to_le_bytes());
        meta.extend(scales.iter().flat_map(|s| s.to_le_bytes()));
        let metadata =
            backend.upload_u8_classified(Shape::new(&[spec.metadata_bytes()])?, &meta, weight)?;
        let head = BitplaneHeadRef::new(spec, &split, &metadata);
        for count in [1_u8, 3, 7, 8] {
            let tokens = u64::from(count);
            let mut row = [0.0; 256];
            row[..3].copy_from_slice(&[1.0, -1.0, 2_f32.powi(-26)]);
            let x = backend.upload_f32_classified(
                Shape::new(&[tokens, 256])?,
                &row.repeat(usize::from(count)),
                scratch,
            )?;
            let mut logits = backend.allocate_f32_uninit(Shape::new(&[tokens, rows])?, scratch)?;
            let mut ids = backend.allocate_f32_uninit(Shape::new(&[tokens])?, scratch)?;
            backend.packed_linear(&mut logits, &x, &codes, &scale_buffer)?;
            backend.argmax(&mut ids, &logits)?;
            let expected = read(&backend, &ids)?;
            assert!(
                expected
                    .iter()
                    .all(|&id| id.to_bits()
                        == (if tokens < 8 { 16_384_f32 } else { 0_f32 }).to_bits())
            );
            let mut diag = backend.allocate_f32_uninit(Shape::new(&[tokens, 3])?, scratch)?;
            if tokens < 4 {
                backend.reset_dispatch_counts();
                assert!(matches!(
                    backend.bitplane_argmax(&mut ids, &x, head, tokens, None, Some(&mut diag)),
                    Err(ExecutorError::Unsupported(_))
                ));
                backend.bitplane_argmax(&mut ids, &x, head, tokens, None, None)?;
                assert_eq!(read(&backend, &ids)?, expected);
                let mut mask = [0_u64; 257];
                mask[0] = 1 << 63;
                backend.bitplane_argmax(&mut ids, &x, head, tokens, Some(&mask), None)?;
                assert_eq!(read(&backend, &ids)?, vec![63.0; expected.len()]);
                let counts = backend.dispatch_counts();
                assert_eq!(counts.get("bitplane_linear"), Some(&2));
                assert_eq!(counts.get("argmax_final_warp"), Some(&2));
                assert!(!counts.contains_key("bitplane_prep"));
                continue;
            }
            backend.bitplane_argmax(&mut ids, &x, head, tokens, None, Some(&mut diag))?;
            assert_eq!(read(&backend, &ids)?, expected);
            let scores = read(&backend, &logits)?;
            let mut plan = Screen::new(spec, tokens, false, false)?;
            plan.params[13] = 1;
            let arena = plan.arena(&backend)?;
            let intervals =
                backend.allocate_f32_uninit(Shape::new(&[tokens, rows, 2])?, scratch)?;
            plan.start(&backend, &arena, &x, head, &x, &intervals)?;
            let bounds = read(&backend, &intervals)?;
            for (i, (&score, bound)) in scores.iter().zip(bounds.chunks_exact(2)).enumerate() {
                assert!(bound[0] <= score && score <= bound[1]);
                if i % 16_385 == 1 {
                    assert!(bound[0].is_infinite() && bound[1].is_infinite());
                } else {
                    assert!(bound[0].is_finite() && bound[1].is_finite());
                }
            }
        }
        Ok(())
    }
}
