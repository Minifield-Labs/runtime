//! Checked native launches for the split INT8 vocabulary pair.
use crate::{
    MetalBackend, MetalBuffer,
    kernels::Kernel,
    p,
    packed::{Geometry, PipelineCaps},
    product,
};
use minifield_engine_api::{
    BitplaneHeadRef, BitplaneLayout, BitplaneScale, BitplaneSpec, DType, ExecutorError, Result,
    Shape, TokenIds,
};

const STAGES: [Kernel; 6] = [
    Kernel::BitplanePrep,
    Kernel::BitplaneScreen,
    Kernel::BitplaneSeed,
    Kernel::BitplaneEmit,
    Kernel::BitplaneExact,
    Kernel::BitplaneFinal,
];

pub(crate) const fn threads(kernel: Kernel) -> usize {
    match kernel {
        Kernel::BitplanePrep
        | Kernel::BitplaneSeed
        | Kernel::BitplaneEmit
        | Kernel::BitplaneFinal => 256,
        Kernel::BitplaneScreen
        | Kernel::BitplaneExact
        | Kernel::BitplaneLinear
        | Kernel::BitplaneGather => 32,
        _ => 0,
    }
}

pub(crate) fn admitted(kernel: Kernel, caps: PipelineCaps) -> bool {
    caps.execution_width == 32
        && threads(kernel) != 0
        && caps.max_threads >= threads(kernel)
        && caps.static_bytes <= caps.device_threadgroup_bytes
}

fn params(spec: BitplaneSpec, tokens: u64) -> Result<[u32; 10]> {
    let mut words = [0; 10];
    p(spec.code_bytes())?;
    p(spec.metadata_bytes())?;
    p(product(tokens, spec.width())?)?;
    p(product(tokens, spec.vocab())?)?;
    words[0] = p(tokens)?;
    words[1] = p(spec.vocab())?;
    words[2] = p(spec.width())?;
    words[3] = u32::from(spec.scale() == BitplaneScale::F16);
    Ok(words)
}

struct Screen {
    params: [u32; 10],
    tiles: usize,
    workers: usize,
    tokens: usize,
    words: u64,
}

fn grid_dim(n: u64) -> Result<usize> {
    usize::try_from(p(n)?)
        .map_err(|_| ExecutorError::ResourceLimit("Metal head grid exceeds address space"))
}

fn activation_rows(tokens: u64) -> u64 {
    if tokens < 8 {
        tokens
    } else {
        tokens.next_multiple_of(8)
    }
}

impl Screen {
    fn new(spec: BitplaneSpec, tokens: u64) -> Result<Self> {
        if !(1..=BitplaneSpec::MAX_TOKENS).contains(&tokens) {
            return Err(ExecutorError::InvalidShape(
                "Metal bitplane screen requires 1..16 tokens",
            ));
        }
        let mut params = params(spec, tokens)?;
        let tiles = spec.vocab().div_ceil(BitplaneSpec::TILE_ROWS);
        // Four packed upper words and three winner words per tile/token.
        // Reuse the latter after seed for either a queue of masked tiles
        // per token, or eight row queues per MMA group (counts in headers).
        // The remaining words hold a key/index pair per worker and token.
        let queues = product(tiles, activation_rows(tokens))?;
        let entries = product(tiles, tokens)?;
        let workers = ((3 * entries - queues) / (2 * tokens)).min(8192);
        let activation = 16 * tokens + product(7, entries)?;
        let words = activation
            .checked_add(product(activation_rows(tokens), spec.width())?)
            .ok_or(ExecutorError::Overflow("Metal head scratch overflows"))?;
        p(words)?;
        params[4] = p(tiles)?;
        params[5] = p(workers)?;
        params[9] = p(activation)?;
        Ok(Self {
            params,
            tiles: grid_dim(tiles)?,
            workers: grid_dim(workers)?,
            tokens: grid_dim(tokens)?,
            words,
        })
    }

    fn batches(&self) -> usize {
        if self.tokens < 8 {
            self.tokens
        } else {
            self.tokens.div_ceil(8)
        }
    }

    fn grid(&self, kernel: Kernel) -> Geometry {
        let groups = match kernel {
            Kernel::BitplaneScreen => [self.tiles, 1, 1],
            Kernel::BitplaneEmit => [self.tiles.div_ceil(256), self.batches(), 1],
            Kernel::BitplaneExact => [self.workers, self.batches(), 1],
            Kernel::BitplanePrep => [
                if self.tokens < 8 {
                    self.tokens
                } else {
                    self.tokens.next_multiple_of(8)
                },
                1,
                1,
            ],
            _ => [self.tokens, 1, 1],
        };
        Geometry::Bitplane(groups, threads(kernel))
    }
}

impl MetalBackend {
    pub(crate) fn split_layout(&self) -> Option<BitplaneLayout> {
        if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            return None;
        }
        for kernel in [Kernel::PackedLinearMma, Kernel::PackedLinearGemv] {
            if !self.device.raw.pipeline_caps(kernel).ok()?.admits_gemv() {
                return None;
            }
        }
        for kernel in STAGES
            .into_iter()
            .chain([Kernel::BitplaneLinear, Kernel::BitplaneGather])
        {
            if !admitted(kernel, self.device.raw.pipeline_caps(kernel).ok()?) {
                return None;
            }
        }
        Some(BitplaneLayout::MetalK8)
    }

    fn check_split(&self, head: BitplaneHeadRef<'_, MetalBuffer>) -> Result<BitplaneSpec> {
        let spec = head.spec();
        if self.split_layout() != Some(spec.layout()) {
            return Err(ExecutorError::Unsupported(
                "Metal bitplane layout or pipeline unavailable",
            ));
        }
        self.check(head.codes(), DType::U8)?;
        self.check(head.metadata(), DType::U8)?;
        if Self::shape(head.codes()) != Shape::new(&[spec.vocab(), spec.width()])?
            || Self::shape(head.metadata()) != Shape::new(&[spec.metadata_bytes()])?
        {
            return Err(ExecutorError::InvalidShape(
                "Metal bitplane pair extent differs",
            ));
        }
        Ok(spec)
    }

    pub(crate) fn split_gather(
        &self,
        output: &MetalBuffer,
        head: BitplaneHeadRef<'_, MetalBuffer>,
        ids: &TokenIds<'_, Self>,
    ) -> Result<()> {
        let spec = self.check_split(head)?;
        let count = Self::shape(output).dim(0)?;
        self.output(output, Shape::new(&[count, spec.width()])?)?;
        let selectors = self.ids(ids, count, spec.vocab())?;
        Self::distinct(output, &[head.codes(), head.metadata(), selectors.buffer()])?;
        let mut words = params(spec, 0)?;
        words[0] = p(count)?;
        let elements = product(count, spec.width())?;
        p(elements)?;
        if count == 0 {
            return Ok(());
        }
        self.device.encode(
            Kernel::BitplaneGather,
            &[output, head.codes(), head.metadata(), selectors.buffer()],
            &words,
            Geometry::Bitplane([grid_dim(elements / 128)?, 1, 1], 32),
        )
    }

    pub(crate) fn split_linear(
        &self,
        output: &MetalBuffer,
        input: &MetalBuffer,
        head: BitplaneHeadRef<'_, MetalBuffer>,
    ) -> Result<()> {
        let spec = self.check_split(head)?;
        self.check(input, DType::F32)?;
        let tokens = Self::shape(input).dim(0)?;
        if Self::shape(input) != Shape::new(&[tokens, spec.width()])? {
            return Err(ExecutorError::InvalidShape(
                "Metal split projection input differs",
            ));
        }
        self.output(output, Shape::new(&[tokens, spec.vocab()])?)?;
        Self::distinct(output, &[input, head.codes(), head.metadata()])?;
        self.encode_projection(output, input, head, tokens)
    }

    fn encode_projection(
        &self,
        output: &MetalBuffer,
        input: &MetalBuffer,
        head: BitplaneHeadRef<'_, MetalBuffer>,
        tokens: u64,
    ) -> Result<()> {
        let spec = head.spec();
        let words = params(spec, tokens)?;
        if tokens == 0 {
            return Ok(());
        }
        let blocks = if tokens < 8 {
            tokens
        } else {
            tokens.div_ceil(8)
        };
        self.device.encode(
            Kernel::BitplaneLinear,
            &[output, input, head.codes(), head.metadata()],
            &words,
            Geometry::Bitplane(
                [grid_dim(spec.vocab().div_ceil(8))?, grid_dim(blocks)?, 1],
                32,
            ),
        )
    }

    pub(crate) fn split_argmax(
        &self,
        output: &MetalBuffer,
        input: &MetalBuffer,
        head: BitplaneHeadRef<'_, MetalBuffer>,
        tokens: u64,
        mask: Option<&[u64]>,
        diagnostics: Option<&mut MetalBuffer>,
    ) -> Result<()> {
        let spec = self.check_split(head)?;
        self.check(input, DType::F32)?;
        if Self::shape(input) != Shape::new(&[tokens, spec.width()])? {
            return Err(ExecutorError::InvalidShape(
                "Metal split argmax input differs",
            ));
        }
        self.output(output, Shape::new(&[tokens])?)?;
        Self::distinct(output, &[input, head.codes(), head.metadata()])?;
        if !spec.layout().screens(tokens) {
            if diagnostics.is_some() {
                return Err(ExecutorError::Unsupported(
                    "Metal head batch is not screened",
                ));
            }
            let staged = self.stage_mask(mask, spec.vocab())?;
            let logits = self.new_scratch(Shape::new(&[tokens, spec.vocab()])?)?;
            self.encode_projection(&logits, input, head, tokens)?;
            return self.reduce_argmax(output, &logits, staged.as_ref(), tokens, spec.vocab());
        }
        let mut screen = Screen::new(spec, tokens)?;
        if let Some(diag) = diagnostics.as_deref() {
            self.output(diag, Shape::new(&[tokens, 3])?)?;
            Self::distinct(diag, &[input, head.codes(), head.metadata(), output])?;
        }
        for kernel in STAGES {
            self.device
                .raw
                .validate_dispatch(kernel, screen.grid(kernel))?;
        }
        let staged = self.stage_mask(mask, spec.vocab())?;
        let mask_buffer = staged.as_ref().unwrap_or(input);
        screen.params[6] = u32::from(mask.is_some());
        screen.params[7] = u32::from(diagnostics.is_some());
        let scratch = self.new_scratch(Shape::new(&[screen.words])?)?;
        let encode = |kernel, buffers: &[&MetalBuffer]| {
            self.device
                .encode(kernel, buffers, &screen.params, screen.grid(kernel))
        };
        encode(Kernel::BitplanePrep, &[&scratch, input])?;
        encode(
            Kernel::BitplaneScreen,
            &[
                &scratch,
                head.codes(),
                head.metadata(),
                mask_buffer,
                #[cfg(test)]
                input,
            ],
        )?;
        let exact = [&scratch, input, head.codes(), head.metadata(), mask_buffer];
        encode(Kernel::BitplaneSeed, &exact)?;
        encode(Kernel::BitplaneEmit, &[&scratch])?;
        encode(Kernel::BitplaneExact, &exact[..4])?;
        let diag = diagnostics.map_or(output, |buffer| buffer);
        encode(Kernel::BitplaneFinal, &[output, &scratch, diag])
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use crate::packed::PipelineCaps;
    #[cfg(target_os = "macos")]
    use minifield_engine_api::{AllocationClass, InferenceOps};

    #[test]
    fn complete_grids_require_exact_simd_width_and_compiled_capacity() {
        let caps = PipelineCaps {
            execution_width: 32,
            max_threads: 256,
            static_bytes: 8192,
            device_threadgroup_bytes: 8192,
        };
        let seed = Kernel::BitplaneSeed;
        let grid = Geometry::Bitplane([1, 1, 1], 256);
        assert!(grid.matches_kernel(seed));
        assert!(!grid.matches_kernel(Kernel::PackedLinearMma));
        assert!(!Geometry::Linear(256).matches_kernel(seed));
        assert!(!Geometry::Bitplane([1; 3], 32).matches_kernel(seed));
        assert!(admitted(seed, caps));
        for bad in [
            PipelineCaps {
                execution_width: 16,
                ..caps
            },
            PipelineCaps {
                max_threads: 255,
                ..caps
            },
            PipelineCaps {
                static_bytes: 8193,
                ..caps
            },
        ] {
            assert!(!admitted(seed, bad));
        }
    }

    #[test]
    fn scratch_counts_partial_tiles_and_checks_all_index_products() {
        let spec = BitplaneSpec::new(16385, 256, BitplaneLayout::MetalK8, BitplaneScale::F32)
            .expect("tail");
        assert!(Screen::new(spec, 0).is_err());
        assert!(Screen::new(spec, 17).is_err());
        let screen = Screen::new(spec, 16).expect("complete queue");
        assert_eq!(screen.tiles, 2049);
        assert!(screen.words >= 16 * (2049 * 2 + 256));
        assert!(params(spec, u64::MAX).is_err());
        assert!(params(spec, 1 << 20).is_err());
    }

    #[cfg(target_os = "macos")]
    fn readback(backend: &MetalBackend, buffer: &MetalBuffer) -> Result<Vec<f32>> {
        use minifield_engine_api::{CompletionPoll, InferenceCompletion};
        use std::time::{Duration, Instant};
        let mut pending = backend.read_f32_async(buffer)?;
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            match pending.poll_step() {
                CompletionPoll::Ready(result) => return result,
                CompletionPoll::Pending => {
                    assert!(Instant::now() < deadline, "Metal readback timed out");
                    std::thread::yield_now();
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires native Metal"]
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn bitplane_native_intervals_enclose_actual_packed_scores() -> Result<()> {
        use minifield_engine_api::ResourceLimits;
        let mut backend = MetalBackend::new(
            1,
            ResourceLimits {
                max_allocation_bytes: 1 << 26,
                max_total_bytes: 1 << 28,
                max_pending_operations: 8,
            },
        )?;
        assert_eq!(
            backend.bitplane_head_layout(),
            Some(BitplaneLayout::MetalK8)
        );
        let (v, k) = (16385, 256);
        let spec = BitplaneSpec::new(v, k, BitplaneLayout::MetalK8, BitplaneScale::F32)?;
        let mut canonical = Vec::new();
        let mut planes = vec![0_u8; 16385 * 256];
        let mut scales = Vec::new();
        let mut meta = Vec::new();
        for r in 0..16385_usize {
            for col in 0..256 {
                let high = u8::try_from((r + col * 7) % 16).expect("nibble");
                let low = if r % 2 == 0 { 8 } else { 7 };
                canonical.push(high << 4 | low);
                let pos = (r & !7) * 128
                    + col / 8 * (16385 - (r & !7)).min(8) * 4
                    + (r % 8) * 4
                    + col % 8 / 2;
                planes[pos] |= high << (col % 2 * 4);
                planes[16385 * 128 + r * 128 + col / 2] |= low << (col % 2 * 4);
            }
            let s = if r == 5 {
                f32::MAX
            } else {
                (r % 31) as f32 / 37.0
            };
            scales.extend([s, -s]);
            for _ in 0..8 {
                meta.extend((if r % 2 == 0 { 0.0 } else { 6.0 * s }).to_le_bytes());
            }
        }
        meta.extend(scales.iter().flat_map(|s| s.to_le_bytes()));
        let class = AllocationClass::Weight;
        let codes = backend.upload_u8_classified(Shape::new(&[v, k])?, &canonical, class)?;
        let split = backend.upload_u8_classified(Shape::new(&[v, k])?, &planes, class)?;
        let table =
            backend.upload_u8_classified(Shape::new(&[spec.metadata_bytes()])?, &meta, class)?;
        let scale = backend.upload_f32_classified(Shape::new(&[v, 2])?, &scales, class)?;
        let head = BitplaneHeadRef::new(spec, &split, &table);
        for t in [1, 9] {
            let values: Vec<_> = (0..t * k)
                .map(|i| ((i * 71 % 151) as f32 - 75.0) / 43.0)
                .collect();
            let x = backend.upload_f32_classified(
                Shape::new(&[t, k])?,
                &values,
                AllocationClass::Scratch,
            )?;
            let mut scores = backend.new_scratch(Shape::new(&[t, v])?)?;
            let bounds = backend.new_scratch(Shape::new(&[t, v, 2])?)?;
            backend.packed_linear(&mut scores, &x, &codes, &scale)?;
            if t == 1 {
                let mut ids = backend.new_scratch(Shape::new(&[t])?)?;
                let mut diag = backend.new_scratch(Shape::new(&[t, 3])?)?;
                assert!(matches!(
                    backend.bitplane_argmax(&mut ids, &x, head, t, None, Some(&mut diag)),
                    Err(ExecutorError::Unsupported(_))
                ));
                backend.bitplane_argmax(&mut ids, &x, head, t, None, None)?;
                assert!(readback(&backend, &ids)?[0].is_nan());
                let mut mask = [0_u64; 257];
                mask[256] = 1;
                backend.bitplane_argmax(&mut ids, &x, head, t, Some(&mask), None)?;
                assert_eq!(readback(&backend, &ids)?, [16_384.0]);
                let counts = backend.dispatch_counts();
                assert_eq!(counts.get("bitplane_linear"), Some(&2));
                assert_eq!(counts.get("argmax_final_simd"), Some(&2));
                assert!(!counts.contains_key("bitplane_prep"));
            }
            let screen = Screen::new(spec, t)?;
            let scratch = backend.new_scratch(Shape::new(&[screen.words])?)?;
            let mut words = screen.params;
            words[8] = 1;
            backend.device.encode(
                Kernel::BitplanePrep,
                &[&scratch, &x],
                &words,
                screen.grid(Kernel::BitplanePrep),
            )?;
            backend.device.encode(
                Kernel::BitplaneScreen,
                &[&scratch, head.codes(), head.metadata(), &x, &bounds],
                &words,
                screen.grid(Kernel::BitplaneScreen),
            )?;
            let scores = readback(&backend, &scores)?;
            let bounds = readback(&backend, &bounds)?;
            let mut bounded = 0;
            for (i, (&score, endpoints)) in scores.iter().zip(bounds.chunks_exact(2)).enumerate() {
                let (lo, hi) = (endpoints[0], endpoints[1]);
                if score.is_finite() && i % 16385 != 5 {
                    assert!(lo <= score && score <= hi, "{i}: {lo} <= {score} <= {hi}");
                    bounded += usize::from(lo.is_finite() && hi.is_finite());
                } else {
                    assert_eq!((lo, hi), (f32::NEG_INFINITY, f32::INFINITY));
                }
            }
            assert!(bounded > scores.len() / 2);
        }
        Ok(())
    }
}
