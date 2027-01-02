//! Checked finite CUDA operations.

mod delta;
mod greedy;
mod int8;
mod precise;
mod rect_gather;
mod routing;

use crate::{
    CudaBackend, CudaBuffer, CudaFence, CudaFenceRetirement, CudaReadback, CudaWeightWriter,
    encode_words, kernels::Kernel, p, product,
};
use minifield_engine_api::{
    AllocationClass, BackendCapabilities, BackendIdentity, BackendLease, BankRef, BitplaneHeadRef,
    BitplaneLayout, CenteredSpectrumSpec, Conv2dStride2Spec, DType, DecodeAttentionOps,
    DecodeBatchOps, DecodeConvOps, DecodeDenseOps, DecodePackedOps, DeltaSpec, DeltaStep,
    ExecutorError, FenceRetirement, FilterStep, GatedShortConvSpec, GqaSpec, GreedyDecision,
    GreedyStep, HarmonicSource, HarmonicSpec, IndexedRows, InferenceOps, PackedHeadSpec,
    PairedRect, PreciseTemporal, RangedWeightOps, RectCopy2d, RelativeAttention, ResourceReport,
    Result, RotarySpec, RouterSpec, Routes, RoutesMut, RowModulation, Shape, SignalActivation,
    TemporalWindowSpec, TokenId, TokenIds, VerificationStatus, WeightChunk, validate_f32_span,
};
use std::rc::Rc;

#[derive(Clone, Copy)]
pub(crate) enum AttentionMode {
    Causal = 0,
    Segmented = 1,
    Cross = 2,
}

#[derive(Clone, Copy)]
enum Format {
    Ternary,
    Nf4,
    Int8,
}

impl Format {
    const fn id(self) -> u32 {
        match self {
            Self::Ternary => 0,
            Self::Nf4 => 1,
            Self::Int8 => 2,
        }
    }

    fn from_code_width(bytes: u64, width: u64) -> Result<Self> {
        if bytes.checked_mul(4) == Some(width) {
            Ok(Self::Ternary)
        } else if bytes.checked_mul(2) == Some(width) {
            Ok(Self::Nf4)
        } else if bytes == width {
            Ok(Self::Int8)
        } else {
            Err(ExecutorError::InvalidShape(
                "CUDA packed codes width does not match Ternary/NF4/INT8",
            ))
        }
    }
}

// Both qualified modes select one-row arithmetic. Only independent rows share weights.
#[derive(Clone, Copy)]
enum RowPolicy {
    Ordinary,
    Decode,
    Independent,
}

impl RowPolicy {
    fn qualified(status: &VerificationStatus) -> Self {
        if status.is_independent() {
            Self::Independent
        } else {
            Self::Decode
        }
    }

    fn selection_rows(self, tokens: u64) -> u64 {
        match self {
            Self::Ordinary => tokens,
            Self::Decode | Self::Independent => 1,
        }
    }

    fn dense(self, tokens: u64, width: u64) -> Kernel {
        if self.selection_rows(tokens) >= 8 {
            Kernel::DenseLinearGemm
        } else if width >= 64 && width % 4 == 0 {
            Kernel::DenseLinearGemv
        } else {
            Kernel::DenseLinear
        }
    }

    fn packed(self, tokens: u64, rows: u64, width: u64, pair: bool) -> Kernel {
        let selected = self.selection_rows(tokens);
        let (single, paired) = if width % 128 != 0 {
            (Kernel::PackedLinear, Kernel::PackedPair)
        } else if selected >= 8 {
            (Kernel::PackedLinearMma, Kernel::PackedPairMma)
        } else if selected <= 4 && rows <= 2048 && width >= 1024 {
            (Kernel::PackedLinearGemvK4, Kernel::PackedPairGemvK4)
        } else {
            (Kernel::PackedLinearGemv, Kernel::PackedPairGemv)
        };
        if pair { paired } else { single }
    }

    fn packed_launch(
        self,
        tokens: u64,
        rows: u64,
        width: u64,
        format: Format,
        other: Option<Format>,
    ) -> Kernel {
        use Kernel::{
            PackedLinearGemvB2, PackedLinearGemvB3, PackedLinearGemvB4, PackedLinearGemvK4B2,
            PackedLinearGemvK4B3, PackedLinearGemvK4B4, PackedPairGemvB2, PackedPairGemvB3,
            PackedPairGemvB4, PackedPairGemvK4B2, PackedPairGemvK4B3, PackedPairGemvK4B4,
        };
        let kernel = self.packed(tokens, rows, width, other.is_some());
        if !matches!(self, Self::Independent)
            || !matches!((format, other), (Format::Int8, None | Some(Format::Int8)))
        {
            return kernel;
        }
        let entries = match kernel {
            Kernel::PackedLinearGemv => {
                [PackedLinearGemvB2, PackedLinearGemvB3, PackedLinearGemvB4]
            }
            Kernel::PackedLinearGemvK4 => [
                PackedLinearGemvK4B2,
                PackedLinearGemvK4B3,
                PackedLinearGemvK4B4,
            ],
            Kernel::PackedPairGemv => [PackedPairGemvB2, PackedPairGemvB3, PackedPairGemvB4],
            Kernel::PackedPairGemvK4 => {
                [PackedPairGemvK4B2, PackedPairGemvK4B3, PackedPairGemvK4B4]
            }
            _ => return kernel,
        };
        match tokens {
            2 => entries[0],
            3 => entries[1],
            4 => entries[2],
            _ => kernel,
        }
    }

    fn packed_head(self, geometry: (u64, u64, u64, Format)) -> Result<(Kernel, [u32; 5])> {
        let (tokens, vocab, width, format) = geometry;
        let kernel = self.packed_launch(tokens, vocab, width, format, None);
        let batches = if kernel == Kernel::PackedLinearMma {
            tokens.div_ceil(32)
        } else {
            tokens
        };
        if batches > 65_535 {
            return Err(ExecutorError::ResourceLimit("CUDA packed head grid"));
        }
        // Individual dimensions are u32; device row offsets are deliberately wider.
        Ok((kernel, [p(tokens)?, p(vocab)?, p(width)?, format.id(), 0]))
    }

    fn warp_rows(self, tokens: u64, offset: u64, window: u32) -> u64 {
        if self.selection_rows(tokens) != 1 || (1..256).contains(&window) {
            tokens
        } else {
            // Causal visibility increases monotonically up to the window cap.
            tokens.min(255_u64.saturating_sub(offset))
        }
    }
}

// The exact F32 index limit bounds width to 2^24, hence at most 16,384
// blocks on the short Y axis. A fallback batch can exceed 65,535 rows.
fn argmax_blocks_grid(rows: u64, width: u64) -> Result<[u32; 3]> {
    if rows > 0x7fff_ffff {
        return Err(ExecutorError::ResourceLimit("CUDA argmax row grid"));
    }
    Ok([p(rows)?, p(width.div_ceil(1024))?, 1])
}

pub(super) enum CudaIds<'a> {
    Staged(CudaBuffer),
    Borrowed(&'a CudaBuffer),
}

impl CudaIds<'_> {
    pub(super) fn buffer(&self) -> &CudaBuffer {
        match self {
            Self::Staged(b) => b,
            Self::Borrowed(b) => b,
        }
    }
}

impl CudaBackend {
    pub(super) fn shape(b: &CudaBuffer) -> Shape {
        b.descriptor.layout.shape()
    }

    fn temporal_input(&self, input: &CudaBuffer) -> Result<(u64, u64)> {
        self.check(input, DType::F32)?;
        let shape = Self::shape(input);
        if shape.rank() != 2 || shape.dim(0)? == 0 || shape.dim(1)? == 0 {
            return Err(ExecutorError::InvalidShape(
                "CUDA temporal input must be a nonempty matrix",
            ));
        }
        Ok((shape.dim(0)?, shape.dim(1)?))
    }

    fn signal_shape(&self, output: &CudaBuffer, input: &CudaBuffer) -> Result<(u32, u32, u32)> {
        let (rows, width) = self.temporal_input(input)?;
        let shape = Self::shape(input);
        self.output(output, shape)?;
        Self::distinct(output, &[input])?;
        Ok((p(rows)?, p(width)?, p(shape.element_count()?)?))
    }

    fn signal_operand(
        &self,
        output: &CudaBuffer,
        operand: &CudaBuffer,
        expected: Shape,
    ) -> Result<()> {
        self.check(operand, DType::F32)?;
        if Self::shape(operand) != expected {
            return Err(ExecutorError::InvalidShape(
                "CUDA signal operand shape differs",
            ));
        }
        Self::distinct(output, &[operand])
    }

    fn signal_epsilon(epsilon: f32) -> Result<u32> {
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(ExecutorError::InvalidArgument(
                "CUDA invalid signal epsilon",
            ));
        }
        Ok(epsilon.to_bits())
    }

    fn dispatch_centered(
        &self,
        output: &CudaBuffer,
        input: &CudaBuffer,
        plan: &CudaBuffer,
        spec: CenteredSpectrumSpec,
        magnitude_limit: Option<f32>,
    ) -> Result<()> {
        let (rows, columns) = self.temporal_input(input)?;
        self.signal_operand(output, plan, Shape::new(&spec.plan_shape()?)?)?;
        let size = spec.fft_size;
        let (kernel, width, shape, lanes) = match magnitude_limit {
            Some(limit) => (
                Kernel::CenteredWaveform,
                u64::from(size) + 2,
                spec.waveform_shape(rows, limit)?,
                size,
            ),
            None => (
                Kernel::CenteredSpectrum,
                1,
                spec.spectrum_shape(rows)?,
                size / 2 + 1,
            ),
        };
        if columns != width {
            return Err(ExecutorError::InvalidShape("CUDA centered input width"));
        }
        self.output(output, Shape::new(&shape)?)?;
        Self::distinct(output, &[input])?;
        let threads = lanes.next_multiple_of(32).min(256);
        let blocks = if magnitude_limit.is_some() {
            shape[0].div_ceil(u64::from(threads))
        } else {
            shape[0]
        };
        if blocks > i32::MAX as u64 {
            return Err(ExecutorError::ResourceLimit("CUDA centered grid"));
        }
        // The checked size bounds the shared plan plus one window or complex row.
        let shared_bytes = 4 * (4 * size + 2 * u32::from(magnitude_limit.is_some()));
        self.device.launch(
            kernel,
            &[output, input, plan],
            &[
                p(rows)?,
                size,
                spec.hop,
                magnitude_limit.map_or(0, f32::to_bits),
            ],
            [p(blocks)?, 1, 1],
            [threads, 1, 1],
            shared_bytes,
        )
    }

    fn dispatch_temporal<const N: usize>(
        &self,
        kernel: Kernel,
        output: &CudaBuffer,
        input: &CudaBuffer,
        expected: Shape,
        params: [u64; N],
    ) -> Result<()> {
        self.output(output, expected)?;
        Self::distinct(output, &[input])?;
        let elements = expected.element_count()?;
        if elements == 0 {
            return Err(ExecutorError::InvalidShape("CUDA empty temporal output"));
        }
        let blocks = elements.div_ceil(256);
        if blocks > i32::MAX as u64 {
            return Err(ExecutorError::ResourceLimit("CUDA temporal grid"));
        }
        // Low word first, including the output extent used by the last block.
        let mut words = [0; 16];
        for (pair, value) in words[..2 * (N + 1)]
            .chunks_exact_mut(2)
            .zip(std::iter::once(elements).chain(params))
        {
            pair[0] = p(value & 0xffff_ffff)?;
            pair[1] = p(value >> 32)?;
        }
        self.device.launch(
            kernel,
            &[output, input],
            &words,
            [p(blocks)?, 1, 1],
            [256, 1, 1],
            0,
        )
    }

    fn equal(&self, output: &CudaBuffer, a: &CudaBuffer, b: &CudaBuffer) -> Result<u64> {
        self.check(a, DType::F32)?;
        self.check(b, DType::F32)?;
        if Self::shape(a) != Self::shape(b) {
            return Err(ExecutorError::InvalidShape(
                "CUDA elementwise shapes differ",
            ));
        }
        self.output(output, Self::shape(a))?;
        Self::distinct(output, &[a, b])?;
        Self::shape(a).element_count()
    }

    fn packed(&self, codes: &CudaBuffer, scales: &CudaBuffer) -> Result<(u64, u64, Format)> {
        self.check(codes, DType::U8)?;
        self.check(scales, DType::F32)?;
        let c = Self::shape(codes);
        let s = Self::shape(scales);
        if c.rank() != 2 || s.rank() != 2 || c.dim(0)? != s.dim(0)? || s.dim(1)? == 0 {
            return Err(ExecutorError::InvalidShape(
                "CUDA packed codes/scales shapes differ",
            ));
        }
        let width = product(s.dim(1)?, 128)?;
        let bytes = c.dim(1)?;
        let format = Format::from_code_width(bytes, width)?;
        Ok((c.dim(0)?, width, format))
    }

    fn packed_geometry(
        &self,
        input: &CudaBuffer,
        codes: &CudaBuffer,
        scales: &CudaBuffer,
    ) -> Result<(u64, u64, u64, Format)> {
        let (rows, width, format) = self.packed(codes, scales)?;
        self.check(input, DType::F32)?;
        let shape = Self::shape(input);
        if shape.rank() != 2 || shape.dim(1)? != width {
            return Err(ExecutorError::InvalidShape(
                "CUDA packed input width differs",
            ));
        }
        Ok((shape.dim(0)?, rows, width, format))
    }

    fn packed_input(
        &self,
        output: &CudaBuffer,
        input: &CudaBuffer,
        codes: &CudaBuffer,
        scales: &CudaBuffer,
    ) -> Result<(u64, u64, u64, Format)> {
        let geometry = self.packed_geometry(input, codes, scales)?;
        self.output(output, Shape::new(&[geometry.0, geometry.1])?)?;
        Self::distinct(output, &[input, codes, scales])?;
        Ok(geometry)
    }

    #[allow(clippy::float_cmp)]
    fn validate_host_ids(ids: &[u32], count: u64, rows: u64) -> Result<()> {
        if u64::try_from(ids.len())
            .map_err(|_| ExecutorError::Overflow("CUDA selector count overflows"))?
            != count
        {
            return Err(ExecutorError::InvalidShape(
                "CUDA row selector count differs",
            ));
        }
        if ids.iter().any(|&id| u64::from(id) >= rows) {
            return Err(ExecutorError::OutOfBounds(
                "CUDA row selector exceeds table",
            ));
        }
        if ids.iter().any(|&id| {
            #[allow(clippy::cast_precision_loss)]
            let value = id as f32;
            f64::from(id) != f64::from(value)
        }) {
            return Err(ExecutorError::ResourceLimit(
                "CUDA row selector exceeds exact F32 index range",
            ));
        }
        Ok(())
    }

    pub(super) fn ids<'a>(
        &self,
        ids: &TokenIds<'a, Self>,
        count: u64,
        rows: u64,
    ) -> Result<CudaIds<'a>> {
        match ids {
            TokenIds::Host(ids) => {
                Self::validate_host_ids(ids, count, rows)?;
                #[allow(clippy::cast_precision_loss)]
                let values: Vec<_> = ids.iter().map(|&id| id as f32).collect();
                Ok(CudaIds::Staged(self.stage_f32(&values)?))
            }
            TokenIds::Device(buffer) => {
                self.check(buffer, DType::F32)?;
                if Self::shape(buffer) != Shape::new(&[count])? {
                    return Err(ExecutorError::InvalidShape(
                        "CUDA device selectors have wrong shape",
                    ));
                }
                Ok(CudaIds::Borrowed(buffer))
            }
        }
    }

    fn rms(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        weight: &CudaBuffer,
        rows: u64,
        width: u64,
        epsilon: f32,
    ) -> Result<()> {
        self.check(input, DType::F32)?;
        self.check(weight, DType::F32)?;
        self.output(output, Self::shape(input))?;
        Self::distinct(output, &[input, weight])?;
        if Self::shape(weight) != Shape::new(&[width])? {
            return Err(ExecutorError::InvalidShape(
                "CUDA RMS weight has wrong shape",
            ));
        }
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(ExecutorError::InvalidArgument(
                "CUDA RMS epsilon must be finite and positive",
            ));
        }
        if rows == 0 || width == 0 {
            return Ok(());
        }
        let words = [p(rows)?, p(width)?, epsilon.to_bits()];
        if width >= 256 {
            return self.device.launch(
                Kernel::RmsNormWarp,
                &[output, input, weight],
                &words,
                [p(rows)?, 1, 1],
                [256, 1, 1],
                0,
            );
        }
        if (32..=255).contains(&width) && width % 32 == 0 {
            return self.device.launch(
                Kernel::RmsNormWarp32,
                &[output, input, weight],
                &words,
                [p(rows)?, 1, 1],
                [32, 1, 1],
                0,
            );
        }
        self.device
            .dispatch(Kernel::RmsNorm, &[output, input, weight], &words, rows)
    }

    fn project_packed_head(
        &self,
        output: &CudaBuffer,
        input: &CudaBuffer,
        codes: &CudaBuffer,
        scales: &CudaBuffer,
        (kernel, words): (Kernel, [u32; 5]),
    ) -> Result<()> {
        if words[0] == 0 || words[1] == 0 {
            return Ok(());
        }
        // Match split-head arithmetic even when ordinary projections quantize activations.
        self.dispatch_packed(
            kernel,
            u64::from(words[0]),
            u64::from(words[1]),
            &[output, input, codes, scales, input],
            &words,
        )
    }

    fn dispatch_packed_single(
        &self,
        policy: RowPolicy,
        geometry: (u64, u64, u64),
        buffers: [&CudaBuffer; 5],
        format: Format,
        fused: bool,
    ) -> Result<()> {
        let (tokens, rows, width) = geometry;
        if tokens == 0 || rows == 0 {
            return Ok(());
        }
        let selected = policy.selection_rows(tokens);
        let info = self.device_info();
        let words = &[
            p(tokens)?,
            p(rows)?,
            p(width)?,
            format.id(),
            u32::from(fused),
        ];
        if int8::admit(
            self.options,
            (info.compute_major, info.compute_minor),
            selected,
            width,
            format,
            format,
        ) {
            let (kernel, grid) = int8::consumer(rows, tokens, selected, false)?;
            let [output, input, codes, scales, up] = buffers;
            let (bytes, xs) = self.quantize_int8(tokens, width, input, up, fused)?;
            self.device.launch(
                kernel,
                &[output, &bytes, &xs, codes, scales],
                words,
                grid,
                [128, 1, 1],
                0,
            )?;
            self.device.int8_scratch.replace(Some((bytes, xs)));
            return Ok(());
        }
        self.dispatch_packed(
            policy.packed_launch(tokens, rows, width, format, None),
            tokens,
            rows,
            &buffers,
            words,
        )
    }

    fn dense16_grid(row_tiles: u64, token_tiles: u64) -> Result<[u32; 3]> {
        const MAX_X: u64 = 0x7fff_ffff;
        const MAX_YZ: u64 = 65_535;
        if token_tiles <= MAX_YZ {
            return Ok([p(row_tiles)?, p(token_tiles)?, 1]);
        }

        // Preserve the logical token-fastest grid, but spread its linear block
        // indices over legal physical axes. The checked u32 dimensions and
        // rows-per-tile >= 16 also bound Z below MAX_YZ.
        let blocks = row_tiles * token_tiles;
        let z = blocks.div_ceil(MAX_X * MAX_YZ);
        let y = blocks.div_ceil(MAX_X * z);
        let x = blocks.div_ceil(y * z);
        Ok([p(x)?, p(y)?, p(z)?])
    }

    fn dispatch_dense16(
        &self,
        policy: RowPolicy,
        (tokens, rows, width): (u64, u64, u64),
        buffers: [&CudaBuffer; 3],
        format: u32,
    ) -> Result<()> {
        let words = [p(tokens)?, p(rows)?, p(width)?, format];
        let selection_rows = policy.selection_rows(tokens);
        if selection_rows >= 8 {
            // A 64x32 four-warp CTA needs enough independent CTAs to occupy
            // 48 SMs and hide a long K chain; below 128 full tiles the
            // 32x16 four-way sliced-K CTA raises grid coverage and adds K
            // parallelism without global scratch.
            let row_tiles = rows.div_ceil(64);
            let token_tiles = words[0].div_ceil(32);
            if row_tiles * u64::from(token_tiles) < 128 {
                // Here token_tiles <= 127, so even the finer 16-token Y
                // tiling fits on the short grid axis.
                return self.device.launch(
                    Kernel::Dense16LinearGemmSliced,
                    &buffers,
                    &words,
                    [p(rows.div_ceil(32))?, p(tokens.div_ceil(16))?, 1],
                    [128, 1, 1],
                    0,
                );
            }
            return self.device.launch(
                Kernel::Dense16LinearGemm,
                &buffers,
                &[words[0], words[1], words[2], words[3], token_tiles],
                Self::dense16_grid(row_tiles, u64::from(token_tiles))?,
                [16, 8, 1],
                0,
            );
        }
        if width >= 64 && width % 4 == 0 {
            return self.device.launch(
                Kernel::Dense16LinearGemv,
                &buffers,
                &words,
                Self::dense16_grid(rows.div_ceil(16), tokens)?,
                [128, 1, 1],
                0,
            );
        }
        self.device.dispatch(
            Kernel::Dense16Linear,
            &buffers,
            &words,
            product(tokens, rows)?,
        )
    }

    fn dispatch_packed_pair(
        &self,
        policy: RowPolicy,
        geometry: (u64, u64, u64),
        buffers: [&CudaBuffer; 7],
        formats: [Format; 2],
        fused: bool,
    ) -> Result<()> {
        let (tokens, rows, width) = geometry;
        if tokens == 0 || rows == 0 {
            return Ok(());
        }
        let selected = policy.selection_rows(tokens);
        let info = self.device_info();
        let words = &[
            p(tokens)?,
            p(rows)?,
            p(width)?,
            formats[0].id(),
            formats[1].id(),
            u32::from(fused),
        ];
        if int8::admit(
            self.options,
            (info.compute_major, info.compute_minor),
            selected,
            width,
            formats[0],
            formats[1],
        ) {
            let (kernel, grid) = int8::consumer(rows, tokens, selected, true)?;
            let [output, other, input, ca, sa, cb, sb] = buffers;
            let (bytes, xs) = self.quantize_int8(tokens, width, input, input, false)?;
            self.device.launch(
                kernel,
                &[output, other, &bytes, &xs, ca, sa, cb, sb],
                words,
                grid,
                [128, 1, 1],
                0,
            )?;
            self.device.int8_scratch.replace(Some((bytes, xs)));
            return Ok(());
        }
        self.dispatch_packed(
            policy.packed_launch(tokens, rows, width, formats[0], Some(formats[1])),
            tokens,
            rows,
            &buffers,
            words,
        )
    }

    fn dispatch_packed(
        &self,
        kernel: Kernel,
        tokens: u64,
        rows: u64,
        buffers: &[&CudaBuffer],
        words: &[u32],
    ) -> Result<()> {
        let grid = match kernel {
            Kernel::PackedLinearMma | Kernel::PackedPairMma => {
                [p(rows.div_ceil(64))?, p(tokens.div_ceil(32))?, 1]
            }
            Kernel::PackedLinearGemvK4B2
            | Kernel::PackedLinearGemvK4B3
            | Kernel::PackedLinearGemvK4B4 => [p(rows.div_ceil(2))?, 1, 1],
            Kernel::PackedPairGemvK4B2
            | Kernel::PackedPairGemvK4B3
            | Kernel::PackedPairGemvK4B4 => [p(rows)?, 1, 1],
            Kernel::PackedLinearGemvB2
            | Kernel::PackedLinearGemvB3
            | Kernel::PackedLinearGemvB4
            | Kernel::PackedPairGemvB2
            | Kernel::PackedPairGemvB3
            | Kernel::PackedPairGemvB4 => [p(rows.div_ceil(16))?, 1, 1],
            Kernel::PackedLinearGemvK4 | Kernel::PackedPairGemvK4 => [p(rows)?, p(tokens)?, 1],
            Kernel::PackedLinearGemv | Kernel::PackedPairGemv => {
                [p(rows.div_ceil(16))?, p(tokens)?, 1]
            }
            _ => {
                return self
                    .device
                    .dispatch(kernel, buffers, words, product(tokens, rows)?);
            }
        };
        self.device
            .launch(kernel, buffers, words, grid, [128, 1, 1], 0)
    }

    pub(super) fn new_scratch(&self, shape: Shape) -> Result<CudaBuffer> {
        self.allocate_uninit(shape, DType::F32, AllocationClass::Scratch)
    }

    pub(super) fn flash_geometry(head_dim: u32, group_size: u32) -> bool {
        matches!(head_dim, 32 | 64 | 96 | 128 | 160) && (1..=8).contains(&group_size)
    }

    fn flash_attention_admitted(spec: GqaSpec) -> Option<(u32, u32, u32)> {
        let head_dim = spec.query_heads().head_dim();
        let group_size = spec.group_size();
        Self::flash_geometry(head_dim, group_size).then_some((
            spec.key_value_heads().heads(),
            group_size,
            head_dim,
        ))
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn attention(
        &self,
        output: &mut CudaBuffer,
        query: &CudaBuffer,
        key: &CudaBuffer,
        value: &CudaBuffer,
        segments: &CudaBuffer,
        tokens: u64,
        key_tokens: u64,
        offset: u64,
        spec: GqaSpec,
        mode: AttentionMode,
    ) -> Result<()> {
        let heads = u64::from(spec.query_heads().heads());
        let rows = product(tokens, heads)?;
        if rows == 0 {
            return Ok(());
        }
        let window = spec.window_size().unwrap_or(0);
        if let Some((kv_heads, group_size, head_dim)) = Self::flash_attention_admitted(spec) {
            let words = [
                p(tokens)?,
                p(heads)?,
                head_dim,
                kv_heads,
                p(key_tokens)?,
                p(offset)?,
                mode as u32,
                window,
            ];
            return self.device.launch(
                Kernel::AttentionFlashWarp,
                &[output, query, key, value, segments],
                &words,
                [kv_heads, p(tokens)?, 1],
                [group_size * 32, 1, 1],
                0,
            );
        }
        // The scalar attention fallback addresses each score with a 32-bit index.
        p(product(rows, key_tokens)?)?;
        let scores = self.new_scratch(Shape::new(&[rows, key_tokens])?)?;
        let words = [
            p(tokens)?,
            p(heads)?,
            spec.query_heads().head_dim(),
            spec.key_value_heads().heads(),
            p(key_tokens)?,
            p(offset)?,
            mode as u32,
            window,
        ];
        self.device.dispatch(
            Kernel::Attention,
            &[output, query, key, value, &scores, segments],
            &words,
            rows,
        )
    }

    // Rotary phases use F32 even when absolute positions exceed its exact integer range.
    #[allow(clippy::cast_precision_loss)]
    fn rotary_coordinate(value: u64) -> f32 {
        value as f32
    }

    fn stage_rotary_table(
        &self,
        tokens: u64,
        positions: impl Iterator<Item = u64>,
        spec: RotarySpec,
    ) -> Result<CudaBuffer> {
        let half = u64::from(spec.heads().head_dim() / 2);
        let table_len = usize::try_from(product(tokens, half)?)
            .map_err(|_| ExecutorError::ResourceLimit("CUDA rotary table exceeds address space"))?;
        let size = table_len
            .checked_mul(2)
            .ok_or(ExecutorError::Overflow("CUDA rotary table size overflows"))?;
        let mut table = Vec::new();
        table
            .try_reserve_exact(size)
            .map_err(|_| ExecutorError::ResourceLimit("CUDA rotary table allocation failed"))?;
        table.resize(size, 0.0_f32);
        let rotary_half = spec.rotary_dim() / 2;
        let half_usize = usize::try_from(half)
            .map_err(|_| ExecutorError::ResourceLimit("CUDA rotary half exceeds address space"))?;
        for (token, position) in positions.enumerate() {
            let position_f32 = Self::rotary_coordinate(position);
            if !position_f32.is_finite() {
                return Err(ExecutorError::InvalidArgument(
                    "CUDA rotary position is non-finite",
                ));
            }
            for column in 0..spec.heads().head_dim() / 2 {
                let index = token * half_usize
                    + usize::try_from(column).map_err(|_| {
                        ExecutorError::ResourceLimit("CUDA rotary column exceeds address space")
                    })?;
                if column < rotary_half {
                    let exponent =
                        -2.0_f64 * f64::from(column) / f64::from(spec.heads().head_dim());
                    #[allow(clippy::cast_possible_truncation)]
                    let frequency = f64::from(spec.theta()).powf(exponent) as f32;
                    let angle = position_f32 * frequency;
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        table[index] = f64::from(angle).cos() as f32;
                        table[table_len + index] = f64::from(angle).sin() as f32;
                    }
                } else {
                    table[index] = 1.0_f32;
                    table[table_len + index] = 0.0_f32;
                }
            }
        }
        self.stage_f32(&table)
    }

    fn argmax_impl(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        mask: Option<&[u64]>,
    ) -> Result<()> {
        self.check(input, DType::F32)?;
        let s = Self::shape(input);
        if s.rank() != 2 || s.dim(1)? == 0 || s.dim(1)? > (1 << 24) {
            return Err(ExecutorError::InvalidShape(
                "CUDA argmax requires rank two and exact F32 width",
            ));
        }
        let rows = s.dim(0)?;
        let width = s.dim(1)?;
        self.output(output, Shape::new(&[rows])?)?;
        Self::distinct(output, &[input])?;
        self.validate_graph_argmax(output, rows, mask)?;
        let staged_mask = self.stage_mask(mask, width)?;
        self.reduce_argmax(output, input, staged_mask.as_ref(), rows, width)
    }

    fn validate_graph_argmax(
        &self,
        output: &CudaBuffer,
        rows: u64,
        mask: Option<&[u64]>,
    ) -> Result<()> {
        if self.graph_control().is_some() {
            if rows != 1 || mask.is_some() {
                return Err(ExecutorError::InvalidArgument(
                    "CUDA graph requires unmasked single-row argmax",
                ));
            }
            self.graph_sample(output)?;
        }
        Ok(())
    }

    pub(super) fn stage_mask(
        &self,
        mask: Option<&[u64]>,
        width: u64,
    ) -> Result<Option<CudaBuffer>> {
        if let Some(mask) = mask {
            if u64::try_from(mask.len())
                .map_err(|_| ExecutorError::Overflow("CUDA mask count overflows"))?
                != width.div_ceil(64)
            {
                return Err(ExecutorError::InvalidShape(
                    "CUDA argmax mask length differs",
                ));
            }
            let words: Vec<u32> = mask
                .iter()
                .flat_map(|v| {
                    [
                        u32::try_from(v & 0xffff_ffff).unwrap_or(0),
                        u32::try_from(v >> 32).unwrap_or(0),
                    ]
                })
                .collect();
            self.stage_u32(&words).map(Some)
        } else {
            Ok(None)
        }
    }

    pub(super) fn reduce_argmax(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        mask: Option<&CudaBuffer>,
        rows: u64,
        width: u64,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mask_buf = mask.unwrap_or(input);
        let masked_flag = u32::from(mask.is_some());
        if width >= 4096 {
            let grid = argmax_blocks_grid(rows, width)?;
            let num_blocks = u64::from(grid[1]);
            let partials = self.allocate_uninit(
                Shape::new(&[product(product(rows, num_blocks)?, 8)?])?,
                DType::U8,
                AllocationClass::Scratch,
            )?;
            self.device.launch(
                Kernel::ArgmaxBlocksWarp,
                &[&partials, input, mask_buf],
                &[grid[0], p(width)?, masked_flag, grid[1]],
                grid,
                [256, 1, 1],
                0,
            )?;
            return self.device.launch(
                Kernel::ArgmaxFinalWarp,
                &[output, &partials],
                &[grid[0], p(width)?, grid[1]],
                [p(rows)?, 1, 1],
                [256, 1, 1],
                0,
            );
        }
        if width >= 256 {
            return self.device.launch(
                Kernel::ArgmaxRowsWarp,
                &[output, input, mask_buf],
                &[p(rows)?, p(width)?, masked_flag],
                [p(rows)?, 1, 1],
                [256, 1, 1],
                0,
            );
        }
        self.device.dispatch(
            Kernel::ArgmaxRows,
            &[output, input, mask_buf],
            &[p(rows)?, p(width)?, masked_flag],
            rows,
        )
    }
}

fn dense16_format(dtype: DType) -> Result<Option<u32>> {
    match dtype {
        DType::F32 => Ok(None),
        DType::F16 => Ok(Some(0)),
        DType::BF16 => Ok(Some(1)),
        _ => Err(ExecutorError::InvalidDType(
            "CUDA dense weight or table requires F32, F16 or BF16",
        )),
    }
}

impl CudaBackend {
    fn linear_with_policy(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        weight: &CudaBuffer,
        policy: RowPolicy,
    ) -> Result<()> {
        let weight_dtype = weight.descriptor.layout.dtype();
        self.check(input, DType::F32)?;
        self.check(weight, weight_dtype)?;
        let format = dense16_format(weight_dtype)?;
        let i = Self::shape(input);
        let w = Self::shape(weight);
        if i.rank() != 2 || w.rank() != 2 || i.dim(1)? != w.dim(1)? {
            return Err(ExecutorError::InvalidShape(
                "CUDA linear input/weight geometry differs",
            ));
        }
        let tokens = i.dim(0)?;
        let rows = w.dim(0)?;
        let width = i.dim(1)?;
        self.output(output, Shape::new(&[tokens, rows])?)?;
        Self::distinct(output, &[input, weight])?;
        if tokens == 0 || rows == 0 {
            return Ok(());
        }
        if let Some(format) = format {
            return self.dispatch_dense16(
                policy,
                (tokens, rows, width),
                [output, input, weight],
                format,
            );
        }
        let words = [p(tokens)?, p(rows)?, p(width)?];
        let kernel = policy.dense(tokens, width);
        if kernel == Kernel::DenseLinearGemm {
            if self
                .device
                .cublas_sgemm(output, input, weight, words[0], words[1], words[2])?
            {
                return Ok(());
            }
            return self.device.launch(
                Kernel::DenseLinearGemm,
                &[output, input, weight],
                &words,
                [p(rows.div_ceil(32))?, p(tokens.div_ceil(32))?, 1],
                [16, 16, 1],
                0,
            );
        }
        if kernel == Kernel::DenseLinearGemv {
            return self.device.launch(
                Kernel::DenseLinearGemv,
                &[output, input, weight],
                &words,
                [p(rows.div_ceil(16))?, p(tokens)?, 1],
                [128, 1, 1],
                0,
            );
        }
        self.device.dispatch(
            Kernel::DenseLinear,
            &[output, input, weight],
            &words,
            product(tokens, rows)?,
        )
    }

    fn packed_linear_with_policy(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        codes: &CudaBuffer,
        scales: &CudaBuffer,
        policy: RowPolicy,
    ) -> Result<()> {
        let (tokens, rows, width, format) = self.packed_input(output, input, codes, scales)?;
        self.dispatch_packed_single(
            policy,
            (tokens, rows, width),
            [output, input, codes, scales, input],
            format,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn packed_linear_pair_with_policy(
        &self,
        out_a: &mut CudaBuffer,
        out_b: &mut CudaBuffer,
        input: &CudaBuffer,
        ca: &CudaBuffer,
        sa: &CudaBuffer,
        cb: &CudaBuffer,
        sb: &CudaBuffer,
        policy: RowPolicy,
    ) -> Result<()> {
        let (tokens, rows, width, format_a) = self.packed_input(out_a, input, ca, sa)?;
        let other = self.packed_input(out_b, input, cb, sb)?;
        if (tokens, rows, width) != (other.0, other.1, other.2) {
            return Err(ExecutorError::InvalidShape(
                "CUDA packed pair geometry differs",
            ));
        }
        Self::distinct(out_a, &[out_b, cb, sb])?;
        Self::distinct(out_b, &[ca, sa])?;
        self.dispatch_packed_pair(
            policy,
            (tokens, rows, width),
            [out_a, out_b, input, ca, sa, cb, sb],
            [format_a, other.3],
            false,
        )
    }

    fn packed_swiglu_linear_with_policy(
        &self,
        output: &mut CudaBuffer,
        gate: &CudaBuffer,
        up: &CudaBuffer,
        codes: &CudaBuffer,
        scales: &CudaBuffer,
        policy: RowPolicy,
    ) -> Result<()> {
        let (tokens, rows, width, format) = self.packed_input(output, gate, codes, scales)?;
        self.check(up, DType::F32)?;
        if Self::shape(gate) != Self::shape(up) {
            return Err(ExecutorError::InvalidShape("CUDA SwiGLU inputs differ"));
        }
        Self::distinct(output, &[up])?;
        self.dispatch_packed_single(
            policy,
            (tokens, rows, width),
            [output, gate, codes, scales, up],
            format,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn packed_swiglu_pair_with_policy(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        ca: &CudaBuffer,
        sa: &CudaBuffer,
        cb: &CudaBuffer,
        sb: &CudaBuffer,
        policy: RowPolicy,
    ) -> Result<()> {
        let (tokens, rows, width, format_a) = self.packed_input(output, input, ca, sa)?;
        let (rows_b, width_b, format_b) = self.packed(cb, sb)?;
        if rows != rows_b || width != width_b {
            return Err(ExecutorError::InvalidShape(
                "CUDA packed pair geometry differs",
            ));
        }
        Self::distinct(output, &[cb, sb])?;
        self.dispatch_packed_pair(
            policy,
            (tokens, rows, width),
            [output, output, input, ca, sa, cb, sb],
            [format_a, format_b],
            true,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn causal_gqa_with_policy(
        &self,
        output: &mut CudaBuffer,
        query: &CudaBuffer,
        key: &CudaBuffer,
        value: &CudaBuffer,
        key_cache: &mut CudaBuffer,
        value_cache: &mut CudaBuffer,
        cache_len: &mut u64,
        spec: GqaSpec,
        policy: RowPolicy,
    ) -> Result<()> {
        for buffer in [query, key, value] {
            self.check(buffer, DType::F32)?;
        }
        self.writable(key_cache, DType::F32)?;
        self.writable(value_cache, DType::F32)?;
        let tokens = spec.query_heads().validate_packed(Self::shape(query))?;
        let width = spec.key_value_heads().packed_width()?;
        for buffer in [key, value] {
            if spec
                .key_value_heads()
                .validate_packed(Self::shape(buffer))?
                != tokens
            {
                return Err(ExecutorError::InvalidShape("CUDA GQA token counts differ"));
            }
        }
        if Self::shape(key_cache) != Self::shape(value_cache) {
            return Err(ExecutorError::InvalidShape("CUDA KV cache shapes differ"));
        }
        let capacity = spec
            .key_value_heads()
            .validate_packed(Self::shape(key_cache))?;
        let total = cache_len
            .checked_add(tokens)
            .ok_or(ExecutorError::Overflow("CUDA KV length overflows"))?;
        if total > capacity {
            return Err(ExecutorError::OutOfBounds(
                "CUDA KV cache capacity exceeded",
            ));
        }
        self.output(output, Self::shape(query))?;
        Self::distinct(output, &[query, key, value, key_cache, value_cache])?;
        Self::distinct(key_cache, &[query, key, value, value_cache])?;
        Self::distinct(value_cache, &[query, key, value])?;
        if tokens == 0 {
            return Ok(());
        }
        if let Some(control) = self.graph_control() {
            if tokens != 1 {
                return Err(ExecutorError::InvalidShape(
                    "CUDA graph requires one KV row",
                ));
            }
            self.greedy_attention(
                output,
                query,
                key,
                value,
                key_cache,
                value_cache,
                &control,
                *cache_len,
                spec,
            )?;
            *cache_len = total;
            return Ok(());
        }
        let short = policy.warp_rows(tokens, *cache_len, spec.window_size().unwrap_or(0));
        let split = if short < tokens {
            Self::flash_attention_admitted(spec)
        } else {
            None
        };
        if matches!(policy, RowPolicy::Decode) {
            // Both the cache copy and the attention kernels use 32-bit element offsets.
            p(product(total, width)?)?;
            p(Self::shape(query).element_count()?)?;
        }
        self.copy_rect_2d(
            key_cache,
            key,
            RectCopy2d::new(0, 0, *cache_len, 0, tokens, width),
        )?;
        self.copy_rect_2d(
            value_cache,
            value,
            RectCopy2d::new(0, 0, *cache_len, 0, tokens, width),
        )?;
        // Causal attention never reads segments; pass `query` as a valid dummy binding.
        self.attention(
            output,
            query,
            key_cache,
            value_cache,
            query,
            if split.is_some() { short } else { tokens },
            total,
            *cache_len,
            spec,
            AttentionMode::Causal,
        )?;
        if let Some((kv_heads, group_size, head_dim)) = split {
            // Every admitted length has ceil(length / 32) >= 8, the decode split cap.
            let splits = 8;
            let long = tokens - short;
            if long > u64::from(u16::MAX) {
                return Err(ExecutorError::ResourceLimit(
                    "CUDA split attention grid exceeds limit",
                ));
            }
            let heads = spec.query_heads().heads();
            let shape = Shape::new(&[
                long,
                u64::from(splits),
                u64::from(heads),
                u64::from(head_dim) + 2,
            ])?;
            p(shape.element_count()?)?;
            let partials = self.new_scratch(shape)?;
            let words = [
                heads,
                head_dim,
                kv_heads,
                p(*cache_len)?,
                spec.window_size().unwrap_or(0),
                splits,
                p(short)?,
            ];
            self.device.launch(
                Kernel::AttentionFlashSplitk,
                &[&partials, query, key_cache, value_cache],
                &words,
                [kv_heads, splits, p(long)?],
                [group_size * 32, 1, 1],
                0,
            )?;
            self.device.launch(
                Kernel::AttentionFlashReduce,
                &[output, &partials],
                &words,
                [heads, p(long)?, 1],
                [32, 1, 1],
                0,
            )?;
        }
        *cache_len = total;
        Ok(())
    }
}

impl DecodeDenseOps for CudaBackend {
    fn verify_linear(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        weight: &CudaBuffer,
        _status: &mut VerificationStatus,
    ) -> Result<()> {
        self.linear_with_policy(output, input, weight, RowPolicy::Decode)
    }
}

impl DecodePackedOps for CudaBackend {
    fn verify_packed_linear(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        codes: &CudaBuffer,
        scales: &CudaBuffer,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.packed_linear_with_policy(output, input, codes, scales, RowPolicy::qualified(status))
    }

    fn verify_packed_head_linear(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        codes: &CudaBuffer,
        scales: &CudaBuffer,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        let geometry = self.packed_input(output, input, codes, scales)?;
        let launch = RowPolicy::qualified(status).packed_head(geometry)?;
        self.project_packed_head(output, input, codes, scales, launch)
    }

    fn verify_packed_linear_pair(
        &self,
        out_a: &mut CudaBuffer,
        out_b: &mut CudaBuffer,
        input: &CudaBuffer,
        ca: &CudaBuffer,
        sa: &CudaBuffer,
        cb: &CudaBuffer,
        sb: &CudaBuffer,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.packed_linear_pair_with_policy(
            out_a,
            out_b,
            input,
            ca,
            sa,
            cb,
            sb,
            RowPolicy::qualified(status),
        )
    }

    fn verify_packed_swiglu_linear(
        &self,
        output: &mut CudaBuffer,
        gate: &CudaBuffer,
        up: &CudaBuffer,
        codes: &CudaBuffer,
        scales: &CudaBuffer,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.packed_swiglu_linear_with_policy(
            output,
            gate,
            up,
            codes,
            scales,
            RowPolicy::qualified(status),
        )
    }

    fn verify_packed_swiglu_pair(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        ca: &CudaBuffer,
        sa: &CudaBuffer,
        cb: &CudaBuffer,
        sb: &CudaBuffer,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.packed_swiglu_pair_with_policy(
            output,
            input,
            ca,
            sa,
            cb,
            sb,
            RowPolicy::qualified(status),
        )
    }
}

impl DecodeAttentionOps for CudaBackend {
    fn verify_causal_gqa(
        &self,
        output: &mut CudaBuffer,
        query: &CudaBuffer,
        key: &CudaBuffer,
        value: &CudaBuffer,
        key_cache: &mut CudaBuffer,
        value_cache: &mut CudaBuffer,
        cache_len: &mut u64,
        spec: GqaSpec,
        _status: &mut VerificationStatus,
    ) -> Result<()> {
        self.causal_gqa_with_policy(
            output,
            query,
            key,
            value,
            key_cache,
            value_cache,
            cache_len,
            spec,
            RowPolicy::Decode,
        )
    }
}

// The convolution kernels both accumulate oldest through current tap. The remaining
// causal operations are row-invariant, with numerical failures carried in device data.
impl DecodeConvOps for CudaBackend {}
impl DecodeBatchOps for CudaBackend {}

impl RangedWeightOps for CudaBackend {
    type WeightWriter = CudaWeightWriter;

    fn begin_weight(&self, shape: Shape, dtype: DType) -> Result<CudaWeightWriter> {
        self.device.reject_trace()?;
        if !matches!(dtype, DType::F32 | DType::U8) {
            return Err(ExecutorError::InvalidDType("unsupported CUDA weight dtype"));
        }
        if shape.element_count()? == 0 {
            return Err(ExecutorError::InvalidShape("empty CUDA weight"));
        }
        Ok(CudaWeightWriter {
            buffer: self.allocate_uninit(shape, dtype, AllocationClass::Weight)?,
            written: Some(0),
            last: None,
        })
    }

    fn append_weight(
        &self,
        writer: &mut CudaWeightWriter,
        offset_bytes: u64,
        chunk: WeightChunk<'_>,
    ) -> Result<CudaFence> {
        // Leave the cursor poisoned on any failure, including after enqueue.
        let written = writer
            .written
            .take()
            .ok_or(ExecutorError::InvalidArgument("failed CUDA weight writer"))?;
        let layout = writer.buffer.descriptor.layout;
        self.writable(&writer.buffer, layout.dtype())?;
        writer.require_completed()?;
        let end = chunk.checked_end(layout, written, offset_bytes)?;
        let len = usize::try_from(end - written)
            .map_err(|_| ExecutorError::ResourceLimit("CUDA upload exceeds address space"))?;
        let dest = &writer.buffer.allocation;
        let raw = dest.raw()?;
        let mut submission = self.device.prepare_submission()?;
        let mut staging = Rc::new(self.device.pinned_staging(len, 0)?);
        let pin = Rc::get_mut(&mut staging)
            .ok_or(ExecutorError::BackendFailure("CUDA upload pin in use"))?;
        let copied = self
            .device
            .raw
            .upload_range(raw, offset_bytes, &mut pin.pinned, chunk);
        #[cfg(all(test, target_os = "linux"))]
        let copied =
            copied.and_then(|()| self.device.graphs.fail_after(crate::graph::Fault::Upload));
        // A copy error can report asynchronous work. Record the retirement
        // boundary even then, and quarantine both owners if recording fails.
        submission.transfer = Some((Rc::clone(dest), staging));
        let result = self.device.submit(submission)?;
        copied?;
        writer.last = Some(Rc::clone(&result));
        writer.written = Some(end);
        Ok(CudaFence::new(Rc::clone(&self.device), result))
    }

    fn finish_weight(&self, writer: CudaWeightWriter) -> Result<CudaBuffer> {
        let layout = writer.buffer.descriptor.layout;
        self.writable(&writer.buffer, layout.dtype())?;
        writer.require_completed()?;
        if writer.written != Some(layout.byte_extent()) {
            return Err(ExecutorError::InvalidArgument("incomplete CUDA weight"));
        }
        let mut buffer = writer.buffer;
        buffer.descriptor.access = minifield_engine_api::BufferAccess::ReadOnly;
        Ok(buffer)
    }
}

impl InferenceOps for CudaBackend {
    type Buffer = CudaBuffer;
    type Fence = CudaFence;
    type Readback = CudaReadback;
    type FenceRetirement = CudaFenceRetirement;

    fn kv_ops(&self) -> Option<&dyn minifield_engine_api::KvOps<CudaBuffer>> {
        Some(self)
    }

    fn try_greedy_step<F>(
        &mut self,
        step: GreedyStep<'_>,
        sampled: &mut Self::Buffer,
        record: F,
    ) -> Result<GreedyDecision>
    where
        F: FnOnce(&mut Self, &mut Self::Buffer) -> Result<()>,
    {
        self.graph_step(step, sampled, record)
    }

    fn identity(&self) -> BackendIdentity {
        self.device.identity.get()
    }

    fn lease(&self) -> BackendLease {
        self.device.lease.with_identity(self.identity())
    }

    fn fence_retirement(&self) -> Rc<CudaFenceRetirement> {
        Rc::clone(&self.retirement)
    }

    fn poll_retired_fences(&self) -> Result<()> {
        self.device.reap();
        self.retirement.poll_retired();
        Ok(())
    }

    fn capabilities(&self) -> BackendCapabilities {
        self.capabilities
    }

    fn prefers_short_int8_ffn(&self) -> bool {
        let info = self.device_info();
        (info.compute_major, info.compute_minor) == (8, 6) && !self.options.int8_prefill
    }

    fn resource_report(&self) -> ResourceReport {
        self.device.reap();
        self.device
            .accounting
            .borrow()
            .report_with_pool(self.device.pool.borrow().total_bytes)
    }

    fn driver_free_bytes(&self) -> Result<Option<u64>> {
        self.memory_info().map(|(free, _)| Some(free))
    }

    fn merged_prefill_budget(&self) -> Result<Option<u64>> {
        if !self.prefers_short_int8_ffn() {
            return Ok(None);
        }
        let used = self.admission_report()?.total_owned_bytes()?;
        let available = self.device.limits.max_total_bytes.saturating_sub(used);
        let (free, _) = self.memory_info()?;
        Ok(Some(available.min(free)))
    }

    fn release_idle_device_scratch(&self) -> Result<bool> {
        self.device.reject_trace()?;
        self.device.raw.require_allocation_context()?;
        // The idle readback pin is host storage, not VRAM.
        self.device.pool.borrow_mut().release_idle_device_blocks()
    }

    fn admission_report(&self) -> Result<ResourceReport> {
        self.device.reap();
        self.device.raw.require_allocation_context()?;
        for batch in self.device.pending.borrow().iter() {
            if let Some(Err(error)) = batch.result.get() {
                return Err(error.clone());
            }
        }
        // reserve_buffers evicts idle blocks to enforce the accounted limit.
        Ok(self.device.accounting.borrow().report)
    }

    fn peak_accounted_bytes(&self) -> Result<u64> {
        Ok(self.device.accounting.borrow().peak)
    }

    fn advance_generation(&mut self) -> Result<()> {
        self.device.reject_trace()?;
        let mut identity = self.identity();
        identity.generation = identity
            .generation
            .checked_add(1)
            .ok_or(ExecutorError::Overflow("CUDA generation exhausted"))?;
        self.device.invalidate_graph();
        self.device.int8_scratch.take();
        self.device.identity.set(identity);
        Ok(())
    }

    fn allocate_f32_classified(
        &mut self,
        shape: Shape,
        class: AllocationClass,
    ) -> Result<CudaBuffer> {
        self.allocate(shape, DType::F32, class, None)
    }

    fn allocate_u8_classified(
        &mut self,
        shape: Shape,
        class: AllocationClass,
    ) -> Result<CudaBuffer> {
        self.allocate_uninit(shape, DType::U8, class)
    }

    fn allocate_f32_uninit(&mut self, shape: Shape, class: AllocationClass) -> Result<CudaBuffer> {
        self.allocate_uninit(shape, DType::F32, class)
    }

    fn upload_f32_classified(
        &mut self,
        shape: Shape,
        values: &[f32],
        class: AllocationClass,
    ) -> Result<CudaBuffer> {
        if shape.element_count()?
            != u64::try_from(values.len())
                .map_err(|_| ExecutorError::Overflow("CUDA upload count overflows"))?
        {
            return Err(ExecutorError::InvalidShape("CUDA F32 upload count differs"));
        }
        self.preflight_allocation(shape, DType::F32, class)?;
        let bytes = encode_words(values.iter().map(|value| value.to_bits()))?;
        self.allocate(shape, DType::F32, class, Some(&bytes))
    }

    fn upload_u8_classified(
        &mut self,
        shape: Shape,
        bytes: &[u8],
        class: AllocationClass,
    ) -> Result<CudaBuffer> {
        if shape.element_count()?
            != u64::try_from(bytes.len())
                .map_err(|_| ExecutorError::Overflow("CUDA upload count overflows"))?
        {
            return Err(ExecutorError::InvalidShape("CUDA U8 upload count differs"));
        }
        self.allocate(shape, DType::U8, class, Some(bytes))
    }

    fn supports_dense_weight(&self, dtype: DType, shape: Shape) -> bool {
        matches!(dtype, DType::F16 | DType::BF16)
            && shape.rank() == 2
            && shape
                .dim(0)
                .ok()
                .is_some_and(|value| u32::try_from(value).is_ok())
            && shape
                .dim(1)
                .ok()
                .is_some_and(|value| u32::try_from(value).is_ok())
    }

    fn upload_dense_weight(
        &mut self,
        shape: Shape,
        dtype: DType,
        bytes: &[u8],
    ) -> Result<CudaBuffer> {
        Self::validate_dense_weight(shape, dtype, bytes)?;
        if u32::try_from(shape.dim(0)?).is_err() || u32::try_from(shape.dim(1)?).is_err() {
            return Err(ExecutorError::ResourceLimit(
                "CUDA dense weight dimensions exceed u32",
            ));
        }
        self.allocate(shape, dtype, AllocationClass::Weight, Some(bytes))
    }

    fn fence(&self) -> Result<CudaFence> {
        let submission = self.device.prepare_submission()?;
        Ok(CudaFence::new(
            Rc::clone(&self.device),
            self.device.submit(submission)?,
        ))
    }

    fn read_f32_async(&self, buffer: &CudaBuffer) -> Result<CudaReadback> {
        self.check(buffer, DType::F32)?;
        let bytes = buffer.descriptor.layout.byte_extent();
        let copy_len = usize::try_from(bytes)
            .map_err(|_| ExecutorError::ResourceLimit("CUDA readback exceeds address space"))?;
        let source = buffer.allocation.raw()?;
        let mut submission = self.device.prepare_submission()?;
        let staging = Rc::new(self.device.pinned_staging(copy_len, bytes)?);
        submission.transfer = Some((Rc::clone(&buffer.allocation), Rc::clone(&staging)));
        self.device
            .raw
            .copy_dtoh_async(&staging.pinned, source, copy_len)?;
        let result = self.device.submit(submission)?;
        Ok(CudaReadback::new(Rc::clone(&self.device), result, staging))
    }

    fn copy(&self, output: &mut CudaBuffer, input: &CudaBuffer) -> Result<()> {
        self.device.reject_trace()?;
        self.check(input, input.descriptor.layout.dtype())?;
        self.writable(output, input.descriptor.layout.dtype())?;
        if Self::shape(input) != Self::shape(output) {
            return Err(ExecutorError::InvalidShape("CUDA copy shapes differ"));
        }
        Self::distinct(output, &[input])?;
        let bytes = input.descriptor.layout.byte_extent();
        if bytes == 0 {
            return Ok(());
        }
        let len = usize::try_from(bytes)
            .map_err(|_| ExecutorError::ResourceLimit("CUDA copy exceeds address space"))?;
        self.device
            .raw
            .copy_dtod(output.allocation.raw()?, input.allocation.raw()?, len)?;
        self.device
            .retain(&[Rc::clone(&output.allocation), Rc::clone(&input.allocation)]);
        Ok(())
    }

    fn copy_f32_span(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        source_offset: u64,
        elements: u64,
    ) -> Result<()> {
        self.device.reject_trace()?;
        self.check(input, DType::F32)?;
        self.writable(output, DType::F32)?;
        Self::distinct(output, &[input])?;
        // CUDA allocations always carry zero-offset contiguous layouts.
        validate_f32_span(
            Self::shape(output),
            Self::shape(input),
            source_offset,
            elements,
        )?;
        let offset = product(source_offset, DType::F32.byte_width())?;
        let len = usize::try_from(output.descriptor.layout.byte_extent())
            .map_err(|_| ExecutorError::ResourceLimit("CUDA span exceeds address space"))?;
        self.device.reap();
        if output.graph.is_some() || input.graph.is_some() {
            self.device.invalidate_graph();
        }
        self.device.raw.copy_dtod_range(
            output.allocation.raw()?,
            input.allocation.raw()?,
            offset,
            len,
        )?;
        self.device
            .retain(&[Rc::clone(&output.allocation), Rc::clone(&input.allocation)]);
        let mut counts = self.device.counts.borrow_mut();
        *counts.entry("copy_f32_span").or_default() += 1;
        Ok(())
    }

    fn copy_rect_2d(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        r: RectCopy2d,
    ) -> Result<()> {
        self.check(input, DType::F32)?;
        self.writable(output, DType::F32)?;
        Self::distinct(output, &[input])?;
        r.validate(Self::shape(input), Self::shape(output))?;
        self.device.dispatch(
            Kernel::RectCopy,
            &[output, input],
            &[
                p(r.rows())?,
                p(r.columns())?,
                p(r.destination_row())?,
                p(Self::shape(output).dim(1)?)?,
                p(r.destination_column())?,
                p(r.source_row())?,
                p(Self::shape(input).dim(1)?)?,
                p(r.source_column())?,
            ],
            product(r.rows(), r.columns())?,
        )
    }

    fn copy_rect_pairs(
        &self,
        outputs: [&mut CudaBuffer; 2],
        pairs: &[PairedRect<'_, CudaBuffer>],
    ) -> Result<()> {
        self.dispatch_rect_pairs(outputs, pairs)
    }

    fn argmax(&self, output: &mut CudaBuffer, input: &CudaBuffer) -> Result<()> {
        self.argmax_impl(output, input, None)
    }

    fn argmax_masked(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        mask: &[u64],
    ) -> Result<()> {
        self.argmax_impl(output, input, Some(mask))
    }

    fn gather_rows(
        &self,
        output: &mut CudaBuffer,
        table: &CudaBuffer,
        ids: TokenIds<'_, Self>,
    ) -> Result<()> {
        let table_dtype = table.descriptor.layout.dtype();
        self.check(table, table_dtype)?;
        let format = dense16_format(table_dtype)?;
        let s = Self::shape(table);
        let o = Self::shape(output);
        if s.rank() != 2 || o.rank() != 2 || o.dim(1)? != s.dim(1)? {
            return Err(ExecutorError::InvalidShape("CUDA gather shape mismatch"));
        }
        self.output(output, o)?;
        Self::distinct(output, &[table])?;
        if self.graph_control().is_none()
            && o.dim(0)? == 1
            && o.dim(1)? != 0
            && let TokenIds::Host(host) = ids
            && host.len() == 1
        {
            Self::validate_host_ids(host, 1, s.dim(0)?)?;
            let width = p(s.dim(1)?)?;
            p(s.dim(0)?)?;
            return self.device.dispatch(
                Kernel::DenseGatherOne,
                &[output, table],
                &[width, host[0], format.unwrap_or(2)],
                o.element_count()?,
            );
        }
        let selectors = self.ids(&ids, o.dim(0)?, s.dim(0)?)?;
        Self::distinct(output, &[selectors.buffer()])?;
        if let Some(format) = format {
            if let Some(control) = self.graph_control() {
                self.graph_sample(selectors.buffer())?;
                p(s.element_count()?)?;
                return self.device.dispatch(
                    Kernel::GreedyDense16Gather,
                    &[output, table, &control],
                    &[1, p(s.dim(1)?)?, p(s.dim(0)?)?, format],
                    o.element_count()?,
                );
            }
            return self.device.dispatch(
                Kernel::Dense16Gather,
                &[output, table, selectors.buffer()],
                &[p(o.dim(0)?)?, p(s.dim(1)?)?, p(s.dim(0)?)?, format],
                o.element_count()?,
            );
        }
        if let Some(control) = self.graph_control() {
            self.graph_sample(selectors.buffer())?;
            p(s.element_count()?)?;
            return self.device.dispatch(
                Kernel::GreedyGather,
                &[output, table, &control],
                &[1, p(s.dim(1)?)?, p(s.dim(0)?)?],
                o.element_count()?,
            );
        }
        self.device.dispatch(
            Kernel::Gather,
            &[output, table, selectors.buffer()],
            &[p(o.dim(0)?)?, p(s.dim(1)?)?, p(s.dim(0)?)?],
            o.element_count()?,
        )
    }

    fn gather_columns(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        columns: &[TokenId],
    ) -> Result<()> {
        self.check(input, DType::F32)?;
        let s = Self::shape(input);
        if s.rank() != 2 {
            return Err(ExecutorError::InvalidShape(
                "CUDA column gather requires rank two",
            ));
        }
        let count = u64::try_from(columns.len())
            .map_err(|_| ExecutorError::Overflow("CUDA column count overflows"))?;
        self.output(output, Shape::new(&[s.dim(0)?, count])?)?;
        Self::distinct(output, &[input])?;
        let width = s.dim(1)?;
        if columns.iter().any(|&id| u64::from(id) >= width) {
            return Err(ExecutorError::OutOfBounds(
                "CUDA column selector exceeds width",
            ));
        }
        if count == 0 {
            return Ok(());
        }
        let ids = self.stage_u32(columns)?;
        self.device.dispatch(
            Kernel::Columns,
            &[output, input, &ids],
            &[p(s.dim(0)?)?, p(count)?, p(s.dim(1)?)?],
            product(s.dim(0)?, count)?,
        )
    }

    fn packed_head_linear(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        codes: &CudaBuffer,
        scales: &CudaBuffer,
    ) -> Result<()> {
        let geometry = self.packed_input(output, input, codes, scales)?;
        let launch = RowPolicy::Ordinary.packed_head(geometry)?;
        self.project_packed_head(output, input, codes, scales, launch)
    }

    fn packed_argmax(
        &mut self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        codes: &CudaBuffer,
        scales: &CudaBuffer,
        logits_shape: [u64; 2],
        mask: Option<&[u64]>,
    ) -> Result<()> {
        let geometry = self.packed_geometry(input, codes, scales)?;
        let (tokens, vocab, ..) = geometry;
        if logits_shape != [tokens, vocab] || vocab == 0 || vocab > 1 << 24 {
            return Err(ExecutorError::InvalidShape("CUDA packed argmax geometry"));
        }
        self.output(output, Shape::new(&[tokens])?)?;
        Self::distinct(output, &[input, codes, scales])?;
        self.validate_graph_argmax(output, tokens, mask)?;
        let launch = RowPolicy::Ordinary.packed_head(geometry)?;
        let shape = Shape::new(&logits_shape)?;
        let staged = self.stage_mask(mask, vocab)?;
        if tokens == 0 {
            return Ok(());
        }
        let logits = self.new_scratch(shape)?;
        self.project_packed_head(&logits, input, codes, scales, launch)?;
        self.reduce_argmax(output, &logits, staged.as_ref(), tokens, vocab)
    }

    fn bitplane_head_layout(&self) -> Option<BitplaneLayout> {
        crate::bitplane::layout(self.device_info().compute_major)
    }

    fn bitplane_argmax(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        head: BitplaneHeadRef<'_, CudaBuffer>,
        tokens: u64,
        mask: Option<&[u64]>,
        diagnostics: Option<&mut CudaBuffer>,
    ) -> Result<()> {
        self.split_argmax(output, input, head, tokens, mask, diagnostics.as_deref())
    }

    fn bitplane_linear(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        head: BitplaneHeadRef<'_, CudaBuffer>,
    ) -> Result<()> {
        self.project_head(output, input, head)
    }

    fn bitplane_gather_rows(
        &self,
        output: &mut CudaBuffer,
        head: BitplaneHeadRef<'_, CudaBuffer>,
        ids: TokenIds<'_, Self>,
    ) -> Result<()> {
        self.gather_head(output, head, &ids)
    }

    fn packed_gather_rows(
        &self,
        output: &mut CudaBuffer,
        codes: &CudaBuffer,
        scales: &CudaBuffer,
        ids: TokenIds<'_, Self>,
    ) -> Result<()> {
        let (rows, width, format) = self.packed(codes, scales)?;
        let o = Self::shape(output);
        if o.rank() != 2 || o.dim(1)? != width {
            return Err(ExecutorError::InvalidShape(
                "CUDA packed gather output shape differs",
            ));
        }
        self.output(output, o)?;
        Self::distinct(output, &[codes, scales])?;
        let selectors = self.ids(&ids, o.dim(0)?, rows)?;
        Self::distinct(output, &[selectors.buffer()])?;
        if let Some(control) = self.graph_control() {
            self.graph_sample(selectors.buffer())?;
            return self.device.dispatch(
                Kernel::GreedyPackedGather,
                &[output, codes, scales, &control],
                &[1, p(width)?, p(rows)?, format.id()],
                Self::shape(codes).dim(1)?,
            );
        }
        self.device.dispatch(
            Kernel::PackedGather,
            &[output, codes, scales, selectors.buffer()],
            &[p(o.dim(0)?)?, p(width)?, p(rows)?, format.id()],
            product(o.dim(0)?, Self::shape(codes).dim(1)?)?,
        )
    }

    fn packed_linear(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        codes: &CudaBuffer,
        scales: &CudaBuffer,
    ) -> Result<()> {
        self.packed_linear_with_policy(output, input, codes, scales, RowPolicy::Ordinary)
    }

    fn packed_linear_pair(
        &self,
        out_a: &mut CudaBuffer,
        out_b: &mut CudaBuffer,
        input: &CudaBuffer,
        ca: &CudaBuffer,
        sa: &CudaBuffer,
        cb: &CudaBuffer,
        sb: &CudaBuffer,
    ) -> Result<()> {
        self.packed_linear_pair_with_policy(
            out_a,
            out_b,
            input,
            ca,
            sa,
            cb,
            sb,
            RowPolicy::Ordinary,
        )
    }

    fn packed_swiglu_linear(
        &self,
        output: &mut CudaBuffer,
        gate: &CudaBuffer,
        up: &CudaBuffer,
        codes: &CudaBuffer,
        scales: &CudaBuffer,
    ) -> Result<()> {
        self.packed_swiglu_linear_with_policy(output, gate, up, codes, scales, RowPolicy::Ordinary)
    }

    fn packed_swiglu_pair(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        ca: &CudaBuffer,
        sa: &CudaBuffer,
        cb: &CudaBuffer,
        sb: &CudaBuffer,
    ) -> Result<()> {
        self.packed_swiglu_pair_with_policy(output, input, ca, sa, cb, sb, RowPolicy::Ordinary)
    }

    fn add_row_rms_norm(
        &self,
        sum: &mut CudaBuffer,
        normed: &mut CudaBuffer,
        left: &CudaBuffer,
        right: &CudaBuffer,
        weight: &CudaBuffer,
        epsilon: f32,
    ) -> Result<()> {
        self.equal(sum, left, right)?;
        self.output(normed, Self::shape(sum))?;
        Self::distinct(sum, &[normed, weight])?;
        Self::distinct(normed, &[sum, left, right, weight])?;
        self.check(weight, DType::F32)?;
        let shape = Self::shape(sum);
        if shape.rank() != 2
            || Self::shape(weight) != Shape::new(&[shape.dim(1)?])?
            || !epsilon.is_finite()
            || epsilon <= 0.0
        {
            return Err(ExecutorError::InvalidArgument(
                "CUDA fused RMS geometry/epsilon invalid",
            ));
        }
        let rows = shape.dim(0)?;
        let width = shape.dim(1)?;
        if rows == 0 || width == 0 {
            return Ok(());
        }
        let words = [p(rows)?, p(width)?, epsilon.to_bits()];
        if width >= 256 {
            return self.device.launch(
                Kernel::AddRmsNormWarp,
                &[sum, normed, left, right, weight],
                &words,
                [p(rows)?, 1, 1],
                [256, 1, 1],
                0,
            );
        }
        self.device.dispatch(
            Kernel::AddRmsNorm,
            &[sum, normed, left, right, weight],
            &words,
            rows,
        )
    }

    fn qk_norm_rope(
        &self,
        query_out: &mut CudaBuffer,
        key_out: &mut CudaBuffer,
        query: &CudaBuffer,
        key: &CudaBuffer,
        query_weight: &CudaBuffer,
        key_weight: &CudaBuffer,
        positions: &[u64],
        rope: RotarySpec,
        key_heads: PackedHeadSpec,
        epsilon: f32,
    ) -> Result<()> {
        if rope.heads().head_dim() != key_heads.head_dim() {
            return Err(ExecutorError::InvalidShape(
                "CUDA query/key head dimensions differ",
            ));
        }
        let tokens = rope.heads().validate_packed(Self::shape(query))?;
        if key_heads.validate_packed(Self::shape(key))? != tokens
            || positions.len()
                != usize::try_from(tokens).map_err(|_| {
                    ExecutorError::ResourceLimit("CUDA token count exceeds address space")
                })?
        {
            return Err(ExecutorError::InvalidShape(
                "CUDA QK positions/count differ",
            ));
        }
        self.check(query, DType::F32)?;
        self.check(key, DType::F32)?;
        self.check(query_weight, DType::F32)?;
        self.check(key_weight, DType::F32)?;
        self.output(query_out, Self::shape(query))?;
        self.output(key_out, Self::shape(key))?;
        if Self::shape(query_weight) != Shape::new(&[u64::from(rope.heads().head_dim())])?
            || Self::shape(key_weight) != Shape::new(&[u64::from(key_heads.head_dim())])?
            || !epsilon.is_finite()
            || epsilon <= 0.0
        {
            return Err(ExecutorError::InvalidArgument(
                "CUDA QK norm geometry/epsilon invalid",
            ));
        }
        Self::distinct(query_out, &[key_out, query, key, query_weight, key_weight])?;
        Self::distinct(key_out, &[query, key, query_weight, key_weight])?;
        if tokens == 0 {
            return Ok(());
        }
        let total_heads = u64::from(rope.heads().heads()) + u64::from(key_heads.heads());
        let head_dim = rope.heads().head_dim();
        let words = [
            p(tokens)?,
            rope.heads().heads(),
            key_heads.heads(),
            head_dim,
            epsilon.to_bits(),
        ];
        if let Some(control) = self.graph_control() {
            p(Self::shape(query).element_count()?)?;
            p(Self::shape(key).element_count()?)?;
            let (table, capacity) = self.greedy_rotary_table(positions, rope)?;
            let buffers: [&CudaBuffer; 8] = [
                &*query_out,
                &*key_out,
                query,
                key,
                query_weight,
                key_weight,
                &table,
                &control,
            ];
            let params = [1, words[1], words[2], head_dim, epsilon.to_bits(), capacity];
            if matches!(head_dim, 32 | 64 | 96 | 128) {
                return self.device.launch(
                    Kernel::GreedyQkNormRopeWarp,
                    &buffers,
                    &params,
                    [p(total_heads)?, 1, 1],
                    [32, 1, 1],
                    0,
                );
            }
            return self
                .device
                .dispatch(Kernel::GreedyQkNormRope, &buffers, &params, total_heads);
        }
        let staged = self.stage_rotary_table(tokens, positions.iter().copied(), rope)?;
        let buffers = [
            &*query_out,
            &*key_out,
            query,
            key,
            query_weight,
            key_weight,
            &staged,
        ];
        if matches!(head_dim, 32 | 64 | 96 | 128) {
            return self.device.launch(
                Kernel::QkNormRopeWarp,
                &buffers,
                &words,
                [p(total_heads)?, p(tokens)?, 1],
                [32, 1, 1],
                0,
            );
        }
        self.device.dispatch(
            Kernel::QkNormRope,
            &buffers,
            &words,
            product(tokens, total_heads)?,
        )
    }

    fn add(&self, output: &mut CudaBuffer, left: &CudaBuffer, right: &CudaBuffer) -> Result<()> {
        let n = self.equal(output, left, right)?;
        self.device
            .dispatch(Kernel::Elementwise, &[output, left, right], &[p(n)?, 0], n)
    }

    fn scaled_add(
        &self,
        output: &mut CudaBuffer,
        left: &CudaBuffer,
        right: &CudaBuffer,
        scale: f32,
    ) -> Result<()> {
        if !scale.is_finite() {
            return Err(ExecutorError::InvalidArgument("non-finite residual scale"));
        }
        let n = self.equal(output, left, right)?;
        self.device.dispatch(
            Kernel::Elementwise,
            &[output, left, right],
            &[p(n)?, 3, scale.to_bits()],
            n,
        )
    }

    fn cross_gqa_workspace(&self, rows: u64, memory: u64, spec: GqaSpec) -> Result<u64> {
        if Self::flash_attention_admitted(spec).is_some() {
            if rows > u64::from(u16::MAX) {
                return Err(ExecutorError::ResourceLimit("cross attention grid"));
            }
            return Ok(0);
        }
        let queries = product(rows, u64::from(spec.query_heads().heads()))?;
        let scores = product(queries, memory)?;
        p(scores)?;
        Ok(scores)
    }

    fn cross_gqa(
        &self,
        output: &mut CudaBuffer,
        query: &CudaBuffer,
        key: &CudaBuffer,
        value: &CudaBuffer,
        spec: GqaSpec,
    ) -> Result<()> {
        for buf in [query, key, value] {
            self.check(buf, DType::F32)?;
            p(Self::shape(buf).element_count()?)?;
        }
        let rows = spec.query_heads().validate_packed(Self::shape(query))?;
        let memory = spec.key_value_heads().validate_packed(Self::shape(key))?;
        if memory == 0 || Self::shape(key) != Self::shape(value) || spec.window_size().is_some() {
            return Err(ExecutorError::InvalidShape(
                "cross attention requires full, nonempty memory",
            ));
        }
        self.output(output, Self::shape(query))?;
        Self::distinct(output, &[query, key, value])?;
        // Unsegmented attention never reads the segment binding.
        self.attention(
            output,
            query,
            key,
            value,
            query,
            rows,
            memory,
            0,
            spec,
            AttentionMode::Cross,
        )
    }

    fn multiply(
        &self,
        output: &mut CudaBuffer,
        left: &CudaBuffer,
        right: &CudaBuffer,
    ) -> Result<()> {
        let n = self.equal(output, left, right)?;
        self.device
            .dispatch(Kernel::Elementwise, &[output, left, right], &[p(n)?, 1], n)
    }

    fn linear(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        weight: &CudaBuffer,
    ) -> Result<()> {
        self.linear_with_policy(output, input, weight, RowPolicy::Ordinary)
    }

    fn row_rms_norm(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        weight: &CudaBuffer,
        epsilon: f32,
    ) -> Result<()> {
        let s = Self::shape(input);
        if s.rank() != 2 {
            return Err(ExecutorError::InvalidShape(
                "CUDA row RMS requires rank two",
            ));
        }
        self.rms(output, input, weight, s.dim(0)?, s.dim(1)?, epsilon)
    }

    fn head_rms_norm(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        weight: &CudaBuffer,
        heads: PackedHeadSpec,
        epsilon: f32,
    ) -> Result<()> {
        let tokens = heads.validate_packed(Self::shape(input))?;
        self.rms(
            output,
            input,
            weight,
            product(tokens, u64::from(heads.heads()))?,
            u64::from(heads.head_dim()),
            epsilon,
        )
    }

    fn split_half_rotary(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        positions: &[u64],
        spec: RotarySpec,
    ) -> Result<()> {
        self.check(input, DType::F32)?;
        let tokens = spec.heads().validate_packed(Self::shape(input))?;
        self.output(output, Self::shape(input))?;
        Self::distinct(output, &[input])?;
        if positions.len()
            != usize::try_from(tokens).map_err(|_| {
                ExecutorError::ResourceLimit("CUDA positions count exceeds address space")
            })?
        {
            return Err(ExecutorError::InvalidShape(
                "CUDA rotary positions count differs",
            ));
        }
        if tokens == 0 {
            return Ok(());
        }
        if let Some(control) = self.graph_control() {
            p(Self::shape(input).element_count()?)?;
            let (table, capacity) = self.greedy_rotary_table(positions, spec)?;
            let heads = spec.heads();
            return self.device.dispatch(
                Kernel::GreedyRotary,
                &[output, input, &table, &control],
                &[1, heads.heads(), heads.head_dim(), capacity],
                product(u64::from(heads.heads()), u64::from(heads.head_dim() / 2))?,
            );
        }
        let staged = self.stage_rotary_table(tokens, positions.iter().copied(), spec)?;
        self.device.dispatch(
            Kernel::Rotary,
            &[output, input, &staged],
            &[p(tokens)?, spec.heads().heads(), spec.heads().head_dim()],
            product(
                product(tokens, u64::from(spec.heads().heads()))?,
                u64::from(spec.heads().head_dim() / 2),
            )?,
        )
    }

    fn prefix_rotary(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        positions: &[u64],
        spec: RotarySpec,
    ) -> Result<()> {
        self.device.reject_trace()?;
        self.check(input, DType::F32)?;
        let shape = Self::shape(input);
        let heads = spec.heads();
        let tokens = heads.validate_packed(shape)?;
        self.output(output, shape)?;
        Self::distinct(output, &[input])?;
        if usize::try_from(tokens) != Ok(positions.len()) {
            return Err(ExecutorError::InvalidShape(
                "CUDA rotary positions count differs",
            ));
        }
        if tokens == 0 {
            return Ok(());
        }
        let pairs = p(shape.element_count()?)? / 2;
        let width = u64::from(spec.rotary_dim());
        let table_shape = Shape::new(&[tokens, width])?;
        self.preflight_allocation(table_shape, DType::F32, AllocationClass::Scratch)?;
        let bytes = usize::try_from(product(table_shape.element_count()?, 4)?)
            .map_err(|_| ExecutorError::ResourceLimit("CUDA rotary table exceeds address space"))?;
        let mut table = Vec::new();
        table
            .try_reserve_exact(bytes)
            .map_err(|_| ExecutorError::ResourceLimit("CUDA rotary table allocation failed"))?;
        let denominator = Self::rotary_coordinate(width);
        for &position in positions {
            let position = Self::rotary_coordinate(position);
            for pair in 0..width / 2 {
                let exponent = Self::rotary_coordinate(2 * pair) / denominator;
                let phase = position * spec.theta().powf(exponent).recip();
                let (sine, cosine) = phase.sin_cos();
                table.extend_from_slice(&cosine.to_le_bytes());
                table.extend_from_slice(&sine.to_le_bytes());
            }
        }
        let staged = self.allocate(
            table_shape,
            DType::F32,
            AllocationClass::Scratch,
            Some(&table),
        )?;
        self.device.dispatch(
            Kernel::PrefixRotary,
            &[output, input, &staged],
            &[pairs, heads.heads(), heads.head_dim(), spec.rotary_dim()],
            u64::from(pairs),
        )
    }

    fn causal_gqa(
        &self,
        output: &mut CudaBuffer,
        query: &CudaBuffer,
        key: &CudaBuffer,
        value: &CudaBuffer,
        key_cache: &mut CudaBuffer,
        value_cache: &mut CudaBuffer,
        cache_len: &mut u64,
        spec: GqaSpec,
    ) -> Result<()> {
        self.causal_gqa_with_policy(
            output,
            query,
            key,
            value,
            key_cache,
            value_cache,
            cache_len,
            spec,
            RowPolicy::Ordinary,
        )
    }

    fn relative_attention(
        &self,
        output: &mut CudaBuffer,
        input: RelativeAttention<'_, CudaBuffer>,
    ) -> Result<()> {
        let buffers = [
            &*output,
            input.query,
            input.key,
            input.value,
            input.positions,
            input.content_bias,
            input.position_bias,
        ];
        self.writable(output, DType::F32)?;
        for buffer in &buffers[1..] {
            self.check(buffer, DType::F32)?;
        }
        Self::distinct(output, &buffers[1..])?;
        let spec = input.validate_shapes(output, Self::shape)?;
        let blocks = product(spec.rows, spec.heads)?;
        if blocks > i32::MAX as u64 {
            return Err(ExecutorError::ResourceLimit("CUDA relative attention grid"));
        }
        // Row offsets are wide, but the kernel uses a u32 packed row stride.
        p(product(spec.heads, spec.head_dim)?)?;
        self.device.launch(
            Kernel::RelativeAttention,
            &buffers,
            &[
                p(spec.rows)?,
                p(spec.memory)?,
                p(spec.heads)?,
                p(spec.head_dim)?,
            ],
            [p(blocks)?, 1, 1],
            [128, 1, 1],
            0,
        )
    }

    fn causal_depthwise_silu(
        &self,
        output: &mut CudaBuffer,
        op: FilterStep<'_, CudaBuffer>,
    ) -> Result<()> {
        self.dispatch_causal_filter(output, op)
    }

    fn gated_delta(
        &self,
        output: &mut CudaBuffer,
        op: DeltaStep<'_, CudaBuffer>,
        spec: DeltaSpec,
    ) -> Result<()> {
        self.dispatch_gated_delta(output, op, spec)
    }

    fn softmax_topk(
        &self,
        dst: RoutesMut<'_, CudaBuffer>,
        logits: &CudaBuffer,
        spec: RouterSpec,
    ) -> Result<()> {
        self.dispatch_softmax_topk(dst, logits, spec)
    }

    fn indexed_linear(
        &self,
        out: &mut CudaBuffer,
        x: &CudaBuffer,
        routes: Routes<'_, CudaBuffer>,
        bank: BankRef<'_, CudaBuffer>,
        rows: IndexedRows,
        spec: RouterSpec,
    ) -> Result<()> {
        self.dispatch_indexed_linear(out, x, routes, &bank, rows, spec)
    }

    fn weighted_rows(
        &self,
        out: &mut CudaBuffer,
        values: &CudaBuffer,
        probs: &CudaBuffer,
        fault: &mut CudaBuffer,
    ) -> Result<()> {
        self.dispatch_weighted_rows(out, values, probs, fault)
    }

    fn gated_short_convolution(
        &self,
        output: &mut CudaBuffer,
        projection: &CudaBuffer,
        kernel: &CudaBuffer,
        history: &mut CudaBuffer,
        spec: GatedShortConvSpec,
    ) -> Result<()> {
        self.check(projection, DType::F32)?;
        self.check(kernel, DType::F32)?;
        self.writable(history, DType::F32)?;
        let hidden = u64::from(spec.hidden());
        let width = u64::from(spec.width());
        let s = Self::shape(projection);
        if s.rank() != 2
            || s.dim(1)? != product(hidden, 3)?
            || Self::shape(kernel) != Shape::new(&[hidden, width])?
            || Self::shape(history) != Shape::new(&[width - 1, hidden])?
        {
            return Err(ExecutorError::InvalidShape(
                "CUDA short convolution geometry differs",
            ));
        }
        if s.dim(0)?
            .checked_add(width)
            .is_none_or(|n| n > i32::MAX as u64)
        {
            return Err(ExecutorError::ResourceLimit(
                "CUDA convolution signed tap range exceeded",
            ));
        }
        self.output(output, Shape::new(&[s.dim(0)?, hidden])?)?;
        Self::distinct(output, &[projection, kernel, history])?;
        Self::distinct(history, &[projection, kernel])?;
        let tokens = s.dim(0)?;
        if tokens == 0 {
            return Ok(());
        }
        if tokens == 1 {
            return self.device.dispatch(
                Kernel::CausalConvFused,
                &[output, history, projection, kernel],
                &[spec.hidden(), spec.width()],
                hidden,
            );
        }
        let next_history = self.new_scratch(Self::shape(history))?;
        self.device.dispatch(
            Kernel::CausalConv,
            &[output, projection, kernel, history],
            &[p(tokens)?, spec.hidden(), spec.width()],
            product(tokens, hidden)?,
        )?;
        if width > 1 {
            self.device.dispatch(
                Kernel::ConvHistory,
                &[&next_history, projection, history],
                &[p(tokens)?, spec.hidden(), spec.width() - 1],
                product(width - 1, hidden)?,
            )?;
            self.copy(history, &next_history)?;
        }
        Ok(())
    }

    fn swiglu(&self, output: &mut CudaBuffer, gate: &CudaBuffer, up: &CudaBuffer) -> Result<()> {
        let n = self.equal(output, gate, up)?;
        self.device
            .dispatch(Kernel::Elementwise, &[output, gate, up], &[p(n)?, 2], n)
    }

    fn rms_norm_add(
        &self,
        output: &mut CudaBuffer,
        residual: &CudaBuffer,
        input: &CudaBuffer,
        weight: &CudaBuffer,
        epsilon: f32,
    ) -> Result<()> {
        self.check(residual, DType::F32)?;
        self.check(input, DType::F32)?;
        self.check(weight, DType::F32)?;
        let shape = Self::shape(input);
        if shape.rank() != 2 || Self::shape(residual) != shape {
            return Err(ExecutorError::InvalidShape(
                "CUDA rms_norm_add input/residual shapes differ",
            ));
        }
        let rows = shape.dim(0)?;
        let width = shape.dim(1)?;
        if Self::shape(weight) != Shape::new(&[width])? || !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(ExecutorError::InvalidArgument(
                "CUDA rms_norm_add weight/epsilon invalid",
            ));
        }
        self.output(output, shape)?;
        Self::distinct(output, &[residual, input, weight])?;
        if rows == 0 || width == 0 {
            return Ok(());
        }
        let words = [p(rows)?, p(width)?, epsilon.to_bits()];
        if width >= 256 {
            return self.device.launch(
                Kernel::RmsNormAddWarp,
                &[output, residual, input, weight],
                &words,
                [p(rows)?, 1, 1],
                [256, 1, 1],
                0,
            );
        }
        self.device.dispatch(
            Kernel::RmsNormAdd,
            &[output, residual, input, weight],
            &words,
            rows,
        )
    }

    fn sigmoid_gate_heads(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        gate: &CudaBuffer,
        heads: PackedHeadSpec,
    ) -> Result<()> {
        self.check(input, DType::F32)?;
        self.check(gate, DType::F32)?;
        let shape = Self::shape(input);
        let tokens = heads.validate_packed(shape)?;
        if Self::shape(gate) != Shape::new(&[tokens, u64::from(heads.heads())])? {
            return Err(ExecutorError::InvalidShape(
                "CUDA sigmoid_gate_heads gate shape differs",
            ));
        }
        self.output(output, shape)?;
        Self::distinct(output, &[input, gate])?;
        let total = shape.element_count()?;
        if total == 0 {
            return Ok(());
        }
        if heads.head_dim() % 4 == 0 {
            let head_dim4 = heads.head_dim() / 4;
            return self.device.dispatch(
                Kernel::SigmoidGateHeadsVec4,
                &[output, input, gate],
                &[p(tokens)?, heads.heads(), head_dim4],
                total / 4,
            );
        }
        self.device.dispatch(
            Kernel::SigmoidGateHeads,
            &[output, input, gate],
            &[p(tokens)?, heads.heads(), heads.head_dim()],
            total,
        )
    }

    fn layer_norm(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        weight: &CudaBuffer,
        bias: &CudaBuffer,
        epsilon: f32,
    ) -> Result<()> {
        self.check(input, DType::F32)?;
        self.check(weight, DType::F32)?;
        self.check(bias, DType::F32)?;
        let shape = Self::shape(input);
        if shape.rank() != 2 {
            return Err(ExecutorError::InvalidShape(
                "CUDA layer_norm requires rank two input",
            ));
        }
        let rows = shape.dim(0)?;
        let width = shape.dim(1)?;
        let vec_shape = Shape::new(&[width])?;
        if Self::shape(weight) != vec_shape
            || Self::shape(bias) != vec_shape
            || !epsilon.is_finite()
            || epsilon <= 0.0
        {
            return Err(ExecutorError::InvalidArgument(
                "CUDA layer_norm weight/bias/epsilon invalid",
            ));
        }
        self.output(output, shape)?;
        Self::distinct(output, &[input, weight, bias])?;
        if rows == 0 || width == 0 {
            return Ok(());
        }
        let words = [p(rows)?, p(width)?, epsilon.to_bits()];
        if width >= 256 {
            return self.device.launch(
                Kernel::LayerNormWarp,
                &[output, input, weight, bias],
                &words,
                [p(rows)?, 1, 1],
                [256, 1, 1],
                0,
            );
        }
        self.device.dispatch(
            Kernel::LayerNorm,
            &[output, input, weight, bias],
            &words,
            rows,
        )
    }

    fn add_bias(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        bias: &CudaBuffer,
    ) -> Result<()> {
        self.check(input, DType::F32)?;
        self.check(bias, DType::F32)?;
        let shape = Self::shape(input);
        if shape.rank() != 2 {
            return Err(ExecutorError::InvalidShape(
                "CUDA add_bias requires rank two input",
            ));
        }
        let rows = shape.dim(0)?;
        let width = shape.dim(1)?;
        if Self::shape(bias) != Shape::new(&[width])? {
            return Err(ExecutorError::InvalidShape(
                "CUDA add_bias bias shape differs",
            ));
        }
        self.output(output, shape)?;
        Self::distinct(output, &[input, bias])?;
        let total = product(rows, width)?;
        if total == 0 {
            return Ok(());
        }
        if width % 4 == 0 {
            let width4 = width / 4;
            return self.device.dispatch(
                Kernel::AddBiasVec4,
                &[output, input, bias],
                &[p(rows)?, p(width4)?],
                product(rows, width4)?,
            );
        }
        self.device.dispatch(
            Kernel::AddBias,
            &[output, input, bias],
            &[p(rows)?, p(width)?],
            total,
        )
    }

    fn gelu(&self, output: &mut CudaBuffer, input: &CudaBuffer) -> Result<()> {
        self.check(input, DType::F32)?;
        let shape = Self::shape(input);
        self.output(output, shape)?;
        Self::distinct(output, &[input])?;
        let n = shape.element_count()?;
        if n > 0 && n % 4 == 0 {
            let n4 = n / 4;
            return self
                .device
                .dispatch(Kernel::GeluVec4, &[output, input], &[p(n4)?], n4);
        }
        self.device
            .dispatch(Kernel::Gelu, &[output, input], &[p(n)?], n)
    }

    fn silu(&self, output: &mut CudaBuffer, input: &CudaBuffer) -> Result<()> {
        self.check(input, DType::F32)?;
        let shape = Self::shape(input);
        self.output(output, shape)?;
        Self::distinct(output, &[input])?;
        let n = shape.element_count()?;
        if n > 0 && n % 4 == 0 {
            let n4 = n / 4;
            return self
                .device
                .dispatch(Kernel::SiluVec4, &[output, input], &[p(n4)?], n4);
        }
        self.device
            .dispatch(Kernel::Silu, &[output, input], &[p(n)?], n)
    }

    fn temporal_windows(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        spec: TemporalWindowSpec,
        first_row: u64,
    ) -> Result<()> {
        let (rows, channels) = self.temporal_input(input)?;
        let available = spec.output_rows(rows)?;
        let columns = spec.output_columns(channels)?;
        let count = Self::shape(output).dim(0)?;
        let end = first_row
            .checked_add(count)
            .ok_or(ExecutorError::Overflow("CUDA temporal tile end"))?;
        if end > available {
            return Err(ExecutorError::OutOfBounds(
                "CUDA temporal tile exceeds rows",
            ));
        }
        // Only the physical channel and tap counts share a parameter slot.
        let dimensions = u64::from(p(channels)?) | (u64::from(p(spec.kernel)?) << 32);
        self.dispatch_temporal(
            Kernel::TemporalWindows,
            output,
            input,
            Shape::new(&[count, columns])?,
            [
                dimensions,
                rows,
                first_row,
                spec.stride,
                spec.dilation,
                spec.repeat,
                spec.pad_left,
            ],
        )
    }

    fn relu(&self, output: &mut CudaBuffer, input: &CudaBuffer) -> Result<()> {
        self.check(input, DType::F32)?;
        self.dispatch_temporal(Kernel::Relu, output, input, Self::shape(input), [])
    }

    fn mean_pool_rows(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        width: u64,
    ) -> Result<()> {
        let (rows, channels) = self.temporal_input(input)?;
        let groups = rows
            .checked_div(width)
            .ok_or(ExecutorError::InvalidArgument("CUDA zero pooling width"))?;
        self.dispatch_temporal(
            Kernel::MeanPoolRows,
            output,
            input,
            Shape::new(&[groups, channels])?,
            [channels, width],
        )
    }

    fn prefix_min_rows(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        rows: u64,
    ) -> Result<()> {
        let (total, channels, _) = self.signal_shape(output, input)?;
        if !(1..=u64::from(total)).contains(&rows) {
            return Err(ExecutorError::InvalidArgument("CUDA invalid row prefix"));
        }
        self.device.dispatch(
            Kernel::PrefixMinRows,
            &[output, input],
            &[total, channels, p(rows)?],
            u64::from(channels),
        )
    }

    fn precise_temporal(
        &self,
        output: &mut CudaBuffer,
        step: PreciseTemporal<'_, CudaBuffer>,
    ) -> Result<()> {
        self.dispatch_precise_temporal(output, &step)
    }

    fn harmonic_source(
        &self,
        output: &mut CudaBuffer,
        source: HarmonicSource<'_, CudaBuffer>,
        spec: HarmonicSpec,
    ) -> Result<()> {
        self.dispatch_harmonic_source(output, &source, spec)
    }

    fn centered_spectrum(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        plan: &CudaBuffer,
        spec: CenteredSpectrumSpec,
    ) -> Result<()> {
        self.dispatch_centered(output, input, plan, spec, None)
    }

    fn centered_waveform(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        plan: &CudaBuffer,
        spec: CenteredSpectrumSpec,
        magnitude_limit: f32,
    ) -> Result<()> {
        self.dispatch_centered(output, input, plan, spec, Some(magnitude_limit))
    }

    fn signal_rows(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        activation: SignalActivation<'_, CudaBuffer>,
    ) -> Result<()> {
        let (_, width, count) = self.signal_shape(output, input)?;
        let (kernel, scalar) = match activation {
            SignalActivation::LeakyRelu { negative_slope } => {
                if !negative_slope.is_finite() || negative_slope < 0.0 {
                    return Err(ExecutorError::InvalidArgument(
                        "CUDA invalid negative slope",
                    ));
                }
                (Kernel::SignalLeakyRelu, negative_slope.to_bits())
            }
            SignalActivation::Mish => (Kernel::SignalMish, 0),
            SignalActivation::Tanh => (Kernel::SignalTanh, 0),
            SignalActivation::GeluTanh => (Kernel::SignalGeluTanh, 0),
            SignalActivation::Snake { alpha, epsilon } => {
                self.signal_operand(output, alpha, Shape::new(&[u64::from(width)])?)?;
                return self.device.dispatch(
                    Kernel::SignalSnake,
                    &[output, input, alpha],
                    &[count, width, Self::signal_epsilon(epsilon)?],
                    u64::from(count),
                );
            }
        };
        self.device.dispatch(
            kernel,
            &[output, input],
            &[count, width, scalar],
            u64::from(count),
        )
    }

    fn normalize_rows(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        epsilon: f32,
    ) -> Result<()> {
        let (rows, width, _) = self.signal_shape(output, input)?;
        self.device.dispatch(
            Kernel::NormalizeRows,
            &[output, input],
            &[rows, width, Self::signal_epsilon(epsilon)?],
            u64::from(rows) * 32,
        )
    }

    fn modulate_rows(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        mode: RowModulation<'_, CudaBuffer>,
    ) -> Result<()> {
        let (rows, width, count) = self.signal_shape(output, input)?;
        let vector = Shape::new(&[u64::from(width)])?;
        match mode {
            RowModulation::Normalize {
                shift,
                scale,
                epsilon,
            } => {
                self.signal_operand(output, shift, vector)?;
                self.signal_operand(output, scale, vector)?;
                self.device.dispatch(
                    Kernel::ModulateNormalizeRows,
                    &[output, input, shift, scale],
                    &[rows, width, Self::signal_epsilon(epsilon)?],
                    u64::from(rows) * 32,
                )
            }
            RowModulation::Residual { skip, gate } => {
                self.signal_operand(output, skip, Self::shape(input))?;
                self.signal_operand(output, gate, vector)?;
                self.device.dispatch(
                    Kernel::ModulateResidualRows,
                    &[output, input, skip, gate],
                    &[count, width],
                    u64::from(count),
                )
            }
        }
    }

    fn conv2d_3x3_stride2(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        weight: &CudaBuffer,
        bias: &CudaBuffer,
        spec: Conv2dStride2Spec,
    ) -> Result<()> {
        self.check(input, DType::F32)?;
        self.check(weight, DType::F32)?;
        self.check(bias, DType::F32)?;
        if Self::shape(input) != spec.input_shape()?
            || Self::shape(weight) != spec.weight_shape()?
            || Self::shape(bias) != Shape::new(&[u64::from(spec.out_channels())])?
        {
            return Err(ExecutorError::InvalidShape(
                "CUDA conv2d_3x3_stride2 operand shape differs from spec",
            ));
        }
        let out_shape = spec.output_shape()?;
        self.output(output, out_shape)?;
        Self::distinct(output, &[input, weight, bias])?;
        let words = [
            spec.in_channels(),
            spec.out_channels(),
            spec.height(),
            spec.width(),
            spec.out_height(),
            spec.out_width(),
            u32::from(spec.depthwise()),
            u32::from(spec.silu()),
        ];
        self.device.launch(
            Kernel::Conv2dStride2Tiled,
            &[output, input, weight, bias],
            &words,
            [
                spec.out_width().div_ceil(8),
                spec.out_height().div_ceil(8),
                spec.out_channels(),
            ],
            [8, 8, 1],
            0,
        )
    }
}

#[cfg(test)]
mod verification_tests {
    use super::{Format, Kernel, RowPolicy, argmax_blocks_grid};

    #[test]
    fn canonical_head_preserves_large_code_offsets_and_valid_grids() -> super::Result<()> {
        let head = |rows| (rows, 1_048_577, 4096, Format::Int8);
        for rows in [1, 16] {
            let (kernel, words) = RowPolicy::Decode.packed_head(head(rows))?;
            assert_eq!(kernel, Kernel::PackedLinearGemv);
            assert_eq!(u64::from(words[1] - 1) * u64::from(words[2]), 1 << 32);
        }
        let (kernel, _) = RowPolicy::Ordinary.packed_head(head(16))?;
        assert_eq!(kernel, Kernel::PackedLinearMma);
        assert!(RowPolicy::Ordinary.packed_head(head(65_535 * 32)).is_ok());
        assert!(
            RowPolicy::Ordinary
                .packed_head(head(65_535 * 32 + 1))
                .is_err()
        );
        assert!(RowPolicy::Decode.packed_head(head(65_536)).is_err());
        Ok(())
    }

    #[test]
    fn argmax_large_batches_fit_the_long_grid_axis() -> super::Result<()> {
        assert_eq!(argmax_blocks_grid(65_536, 16_384)?, [65_536, 16, 1]);
        assert_eq!(argmax_blocks_grid(65_535, 1 << 24)?, [65_535, 16_384, 1]);
        assert!(argmax_blocks_grid(1 << 31, 4096).is_err());
        Ok(())
    }

    #[test]
    fn verification_dense_preserves_decode_across_gemm_boundary() {
        for tokens in [1, 4, 5, 7, 8, 9, 16] {
            for (width, expected) in [
                (60, Kernel::DenseLinear),
                (64, Kernel::DenseLinearGemv),
                (65, Kernel::DenseLinear),
                (1024, Kernel::DenseLinearGemv),
            ] {
                assert_eq!(RowPolicy::Decode.dense(tokens, width), expected);
                assert_eq!(
                    RowPolicy::Ordinary.dense(tokens, width),
                    if tokens >= 8 {
                        Kernel::DenseLinearGemm
                    } else {
                        expected
                    }
                );
            }
        }
    }

    #[test]
    fn verification_packed_keeps_single_and_pair_reduction_geometry() {
        for tokens in [1, 4, 5, 7, 8, 9, 16] {
            for (rows, width, k4) in [(2048, 1024, true), (2049, 1024, false), (13, 896, false)] {
                let gemv = [Kernel::PackedLinearGemv, Kernel::PackedPairGemv];
                let split = [Kernel::PackedLinearGemvK4, Kernel::PackedPairGemvK4];
                let mma = [Kernel::PackedLinearMma, Kernel::PackedPairMma];
                let kernels = |policy: RowPolicy| {
                    [false, true].map(|pair| policy.packed(tokens, rows, width, pair))
                };
                assert_eq!(kernels(RowPolicy::Decode), if k4 { split } else { gemv });
                assert_eq!(
                    kernels(RowPolicy::Ordinary),
                    if tokens >= 8 {
                        mma
                    } else if k4 && tokens <= 4 {
                        split
                    } else {
                        gemv
                    }
                );
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires real native CUDA device"]
    #[allow(clippy::expect_used)]
    fn verification_split_scratch_is_bounded_by_the_long_suffix_and_retires() {
        use super::{
            CudaBackend, DecodeAttentionOps, ExecutorError, GqaSpec, InferenceOps, Shape,
            VerificationStatus,
        };
        use minifield_engine_api::{CompletionPoll, InferenceCompletion, ResourceLimits};
        use std::time::{Duration, Instant};

        // A single split row fits, but allocating partials for the whole batch
        // would violate the per-allocation limit (16 * 8 * 8 * 130 floats).
        let limits = ResourceLimits {
            max_allocation_bytes: 256 << 10,
            max_total_bytes: 2 << 20,
            max_pending_operations: 4,
        };
        let mut gpu = CudaBackend::new(82, limits).expect("native CUDA");
        let spec = GqaSpec::new(8, 1, 128).expect("GQA");
        let q = Shape::new(&[16, 1024]).expect("queries");
        let kv = Shape::new(&[16, 128]).expect("keys");
        let cache = Shape::new(&[271, 128]).expect("cache");
        let query = gpu.allocate_f32(q).expect("queries");
        let mut output = gpu.allocate_f32(q).expect("output");
        let input = gpu.allocate_f32(kv).expect("KV input");
        let mut keys = gpu.allocate_f32(cache).expect("keys");
        let mut values = gpu.allocate_f32(cache).expect("values");
        let mut status = VerificationStatus::default();
        let mut previous = None;
        for _ in 0..2 {
            let mut length = 240;
            gpu.reset_dispatch_counts();
            gpu.verify_causal_gqa(
                &mut output,
                &query,
                &input,
                &input,
                &mut keys,
                &mut values,
                &mut length,
                spec,
                &mut status,
            )
            .expect("only the last row needs split scratch");
            assert_eq!(length, 256);
            let counts = gpu.dispatch_counts();
            for name in [
                "attention_flash_warp",
                "attention_flash_splitk",
                "attention_flash_reduce",
            ] {
                assert_eq!(counts.get(name), Some(&1));
            }
            let mut fence = gpu.fence().expect("submit");
            let start = Instant::now();
            loop {
                match fence.poll_step() {
                    CompletionPoll::Ready(result) => break result.expect("complete"),
                    CompletionPoll::Pending => {
                        assert!(start.elapsed() < Duration::from_secs(20));
                        std::thread::yield_now();
                    }
                }
            }
            let current = gpu.resource_report().scratch_bytes;
            if let Some(bytes) = previous {
                assert_eq!(current, bytes, "completed partials must be reusable");
            }
            previous = Some(current);
        }
        let mut length = 255;
        assert!(matches!(
            gpu.verify_causal_gqa(
                &mut output,
                &query,
                &input,
                &input,
                &mut keys,
                &mut values,
                &mut length,
                spec,
                &mut status
            ),
            Err(ExecutorError::ResourceLimit(_))
        ));
        assert_eq!(length, 255);
    }

    #[test]
    fn verification_flash_partitions_only_eligible_causal_rows() {
        for tokens in 1_u64..=16 {
            for offset in [0_u64, 240, 254, 255, 256, 4096] {
                for window in [0, 1, 255, 256, 257, u32::MAX] {
                    let short = (1..=tokens)
                        .take_while(|row| {
                            let visible = offset + row;
                            let start = if window == 0 {
                                0
                            } else {
                                visible.saturating_sub(u64::from(window))
                            };
                            visible - start < 256
                        })
                        .count() as u64;
                    assert_eq!(RowPolicy::Decode.warp_rows(tokens, offset, window), short);
                    assert_eq!(
                        RowPolicy::Ordinary.warp_rows(tokens, offset, window),
                        if tokens == 1 { short } else { tokens }
                    );
                }
            }
        }
    }
}
