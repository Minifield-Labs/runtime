//! Checked finite CUDA operations.

mod greedy;
mod int8;

use crate::{
    Bucket, CudaBackend, CudaBuffer, CudaFence, CudaFenceRetirement, CudaReadback, ReadbackStaging,
    encode_words, kernels::Kernel, p, product,
};
use minifield_engine_api::{
    AllocationClass, BackendCapabilities, BackendIdentity, BackendLease, Conv2dStride2Spec, DType,
    ExecutorError, FenceRetirement, GatedShortConvSpec, GqaSpec, GreedyDecision, GreedyStep,
    InferenceOps, PackedHeadSpec, RectCopy2d, ResourceReport, Result, RotarySpec, Shape, TokenId,
    TokenIds,
};
use std::rc::Rc;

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

enum CudaIds<'a> {
    Staged(CudaBuffer),
    Borrowed(&'a CudaBuffer),
}

impl CudaIds<'_> {
    fn buffer(&self) -> &CudaBuffer {
        match self {
            Self::Staged(b) => b,
            Self::Borrowed(b) => b,
        }
    }
}

impl CudaBackend {
    fn shape(b: &CudaBuffer) -> Shape {
        b.descriptor.layout.shape()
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

    fn packed_input(
        &self,
        output: &CudaBuffer,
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
        let tokens = shape.dim(0)?;
        self.output(output, Shape::new(&[tokens, rows])?)?;
        Self::distinct(output, &[input, codes, scales])?;
        Ok((tokens, rows, width, format))
    }

    #[allow(clippy::float_cmp)]
    fn ids<'a>(&self, ids: &TokenIds<'a, Self>, count: u64, rows: u64) -> Result<CudaIds<'a>> {
        match ids {
            TokenIds::Host(ids) => {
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
                #[allow(clippy::cast_precision_loss)]
                let values: Vec<_> = ids.iter().map(|&id| id as f32).collect();
                if ids
                    .iter()
                    .zip(&values)
                    .any(|(&id, &value)| f64::from(id) != f64::from(value))
                {
                    return Err(ExecutorError::ResourceLimit(
                        "CUDA row selector exceeds exact F32 index range",
                    ));
                }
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

    fn dispatch_packed_single(
        &self,
        tokens: u64,
        rows: u64,
        width: u64,
        buffers: [&CudaBuffer; 5],
        format: Format,
        fused: bool,
    ) -> Result<()> {
        if tokens == 0 || rows == 0 {
            return Ok(());
        }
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
            tokens,
            width,
            format,
            format,
        ) {
            let (kernel, grid) = int8::consumer(rows, tokens, false)?;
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
        let buffers = &buffers;
        if tokens >= 8 && width % 128 == 0 {
            return self.device.launch(
                Kernel::PackedLinearMma,
                buffers,
                words,
                [p(rows.div_ceil(64))?, p(tokens.div_ceil(32))?, 1],
                [128, 1, 1],
                0,
            );
        }
        if (1..=4).contains(&tokens) && rows <= 2048 && width >= 1024 && width % 128 == 0 {
            return self.device.launch(
                Kernel::PackedLinearGemvK4,
                buffers,
                words,
                [p(rows)?, p(tokens)?, 1],
                [128, 1, 1],
                0,
            );
        }
        if (1..=7).contains(&tokens) && width % 128 == 0 {
            return self.device.launch(
                Kernel::PackedLinearGemv,
                buffers,
                words,
                [p(rows.div_ceil(16))?, p(tokens)?, 1],
                [128, 1, 1],
                0,
            );
        }
        self.device
            .dispatch(Kernel::PackedLinear, buffers, words, product(tokens, rows)?)
    }

    fn dispatch_packed_pair(
        &self,
        tokens: u64,
        rows: u64,
        width: u64,
        buffers: [&CudaBuffer; 7],
        formats: [Format; 2],
        fused: bool,
    ) -> Result<()> {
        if tokens == 0 || rows == 0 {
            return Ok(());
        }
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
            tokens,
            width,
            formats[0],
            formats[1],
        ) {
            let (kernel, grid) = int8::consumer(rows, tokens, true)?;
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
        let buffers = &buffers;
        if tokens >= 8 && width % 128 == 0 {
            return self.device.launch(
                Kernel::PackedPairMma,
                buffers,
                words,
                [p(rows.div_ceil(64))?, p(tokens.div_ceil(32))?, 1],
                [128, 1, 1],
                0,
            );
        }
        if (1..=4).contains(&tokens) && rows <= 2048 && width >= 1024 && width % 128 == 0 {
            return self.device.launch(
                Kernel::PackedPairGemvK4,
                buffers,
                words,
                [p(rows)?, p(tokens)?, 1],
                [128, 1, 1],
                0,
            );
        }
        if (1..=7).contains(&tokens) && width % 128 == 0 {
            return self.device.launch(
                Kernel::PackedPairGemv,
                buffers,
                words,
                [p(rows.div_ceil(16))?, p(tokens)?, 1],
                [128, 1, 1],
                0,
            );
        }
        self.device
            .dispatch(Kernel::PackedPair, buffers, words, product(tokens, rows)?)
    }

    fn new_scratch(&self, shape: Shape) -> Result<CudaBuffer> {
        self.allocate_uninit(shape, DType::F32, AllocationClass::Scratch)
    }

    fn flash_attention_admitted(spec: GqaSpec) -> Option<(u32, u32, u32)> {
        let head_dim = spec.query_heads().head_dim();
        let query_heads = spec.query_heads().heads();
        let kv_heads = spec.key_value_heads().heads();
        if !matches!(head_dim, 32 | 64 | 96 | 128) || kv_heads == 0 || query_heads % kv_heads != 0 {
            return None;
        }
        let group_size = query_heads / kv_heads;
        if !(1..=8).contains(&group_size) {
            return None;
        }
        Some((kv_heads, group_size, head_dim))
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
        bidirectional: bool,
    ) -> Result<()> {
        let heads = u64::from(spec.query_heads().heads());
        let rows = product(tokens, heads)?;
        if rows == 0 {
            return Ok(());
        }
        let window = spec.window_size().unwrap_or(0);
        if let Some((kv_heads, group_size, head_dim)) = Self::flash_attention_admitted(spec) {
            // Split-K FlashDecoding for T=1 long-context causal decode.
            if !bidirectional && tokens == 1 {
                let visible = offset
                    .checked_add(1)
                    .ok_or(ExecutorError::Overflow("CUDA visible length overflows"))?;
                let start = if window > 0 && visible > u64::from(window) {
                    visible - u64::from(window)
                } else {
                    0
                };
                let effective = visible - start;
                if effective >= 256 {
                    let splits = u32::try_from(effective.div_ceil(32).min(8)).unwrap_or(8);
                    let slot_stride = u64::from(head_dim) + 2;
                    let partials =
                        self.new_scratch(Shape::new(&[u64::from(splits), heads, slot_stride])?)?;
                    self.device.launch(
                        Kernel::AttentionFlashSplitk,
                        &[&partials, query, key, value],
                        &[
                            spec.query_heads().heads(),
                            head_dim,
                            kv_heads,
                            p(start)?,
                            p(visible)?,
                            splits,
                        ],
                        [kv_heads, splits, 1],
                        [group_size * 32, 1, 1],
                        0,
                    )?;
                    return self.device.launch(
                        Kernel::AttentionFlashReduce,
                        &[output, &partials],
                        &[spec.query_heads().heads(), head_dim, splits],
                        [spec.query_heads().heads(), 1, 1],
                        [32, 1, 1],
                        0,
                    );
                }
            }
            let words = [
                p(tokens)?,
                p(heads)?,
                head_dim,
                kv_heads,
                p(key_tokens)?,
                p(offset)?,
                u32::from(bidirectional),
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
        let scores = self.new_scratch(Shape::new(&[rows, key_tokens])?)?;
        let words = [
            p(tokens)?,
            p(heads)?,
            spec.query_heads().head_dim(),
            spec.key_value_heads().heads(),
            p(key_tokens)?,
            p(offset)?,
            u32::from(bidirectional),
            window,
        ];
        self.device.dispatch(
            Kernel::Attention,
            &[output, query, key, value, &scores, segments],
            &words,
            rows,
        )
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
            #[allow(clippy::cast_precision_loss)]
            let position_f32 = position as f32;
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
        if self.graph_control().is_some() {
            if rows != 1 || mask.is_some() {
                return Err(ExecutorError::InvalidArgument(
                    "CUDA graph requires unmasked single-row argmax",
                ));
            }
            self.graph_sample(output)?;
        }
        let staged_mask = if let Some(mask) = mask {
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
            Some(self.stage_u32(&words)?)
        } else {
            None
        };
        if rows == 0 {
            return Ok(());
        }
        let mask_buf = staged_mask.as_ref().unwrap_or(input);
        let masked_flag = u32::from(mask.is_some());
        if width >= 4096 {
            let num_blocks = width.div_ceil(1024);
            let partials = self.allocate_uninit(
                Shape::new(&[product(product(rows, num_blocks)?, 8)?])?,
                DType::U8,
                AllocationClass::Scratch,
            )?;
            self.device.launch(
                Kernel::ArgmaxBlocksWarp,
                &[&partials, input, mask_buf],
                &[p(rows)?, p(width)?, masked_flag, p(num_blocks)?],
                [p(num_blocks)?, p(rows)?, 1],
                [256, 1, 1],
                0,
            )?;
            return self.device.launch(
                Kernel::ArgmaxFinalWarp,
                &[output, &partials],
                &[p(rows)?, p(width)?, p(num_blocks)?],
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

    fn resource_report(&self) -> ResourceReport {
        self.device.reap();
        self.device
            .accounting
            .borrow()
            .report_with_pool(self.device.pool.borrow().total_bytes)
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
        let reserved = self.device.accounting.borrow_mut().reserve_buffers(
            Bucket::Pending,
            &[bytes.max(4), bytes],
            &mut self.device.pool.borrow_mut(),
            self.device.limits,
        )?;
        let pinned = match self.device.raw.alloc_pinned(copy_len.max(4)) {
            Ok(s) => s,
            Err(err) => {
                self.device
                    .accounting
                    .borrow_mut()
                    .subtract(Bucket::Pending, reserved);
                return Err(err);
            }
        };
        let staging = Rc::new(ReadbackStaging {
            pinned,
            bytes: copy_len,
            reserved,
            accounting: Rc::clone(&self.device.accounting),
        });
        submission.readback = Some((Rc::clone(&buffer.allocation), Rc::clone(&staging)));
        self.device
            .raw
            .copy_dtoh_async(&staging.pinned, source, copy_len)?;
        let result = self.device.submit(submission)?;
        Ok(CudaReadback::new(Rc::clone(&self.device), result, staging))
    }

    fn copy(&self, output: &mut CudaBuffer, input: &CudaBuffer) -> Result<()> {
        self.device.reject_trace()?;
        self.check(input, input.descriptor.layout.dtype())?;
        self.check(output, input.descriptor.layout.dtype())?;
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

    fn copy_rect_2d(
        &self,
        output: &mut CudaBuffer,
        input: &CudaBuffer,
        r: RectCopy2d,
    ) -> Result<()> {
        self.check(input, DType::F32)?;
        self.check(output, DType::F32)?;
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
        self.check(table, DType::F32)?;
        let s = Self::shape(table);
        let o = Self::shape(output);
        if s.rank() != 2 || o.rank() != 2 || o.dim(1)? != s.dim(1)? {
            return Err(ExecutorError::InvalidShape("CUDA gather shape mismatch"));
        }
        self.output(output, o)?;
        Self::distinct(output, &[table])?;
        let selectors = self.ids(&ids, o.dim(0)?, s.dim(0)?)?;
        Self::distinct(output, &[selectors.buffer()])?;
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
            p(Self::shape(codes).element_count()?)?;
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
        let (tokens, rows, width, format) = self.packed_input(output, input, codes, scales)?;
        self.dispatch_packed_single(
            tokens,
            rows,
            width,
            [output, input, codes, scales, input],
            format,
            false,
        )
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
            tokens,
            rows,
            width,
            [out_a, out_b, input, ca, sa, cb, sb],
            [format_a, other.3],
            false,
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
        let (tokens, rows, width, format) = self.packed_input(output, gate, codes, scales)?;
        self.check(up, DType::F32)?;
        if Self::shape(gate) != Self::shape(up) {
            return Err(ExecutorError::InvalidShape("CUDA SwiGLU inputs differ"));
        }
        Self::distinct(output, &[up])?;
        self.dispatch_packed_single(
            tokens,
            rows,
            width,
            [output, gate, codes, scales, up],
            format,
            true,
        )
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
        let (tokens, rows, width, format_a) = self.packed_input(output, input, ca, sa)?;
        let (rows_b, width_b, format_b) = self.packed(cb, sb)?;
        if rows != rows_b || width != width_b {
            return Err(ExecutorError::InvalidShape(
                "CUDA packed pair geometry differs",
            ));
        }
        Self::distinct(output, &[cb, sb])?;
        self.dispatch_packed_pair(
            tokens,
            rows,
            width,
            [output, output, input, ca, sa, cb, sb],
            [format_a, format_b],
            true,
        )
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
        self.check(input, DType::F32)?;
        self.check(weight, DType::F32)?;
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
        let words = [p(tokens)?, p(rows)?, p(width)?];
        if tokens >= 8 {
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
        if (1..=7).contains(&tokens) && width >= 64 && width % 4 == 0 {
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
        for buffer in [query, key, value, &*key_cache, &*value_cache] {
            self.check(buffer, DType::F32)?;
        }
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
            tokens,
            total,
            *cache_len,
            spec,
            false,
        )?;
        *cache_len = total;
        Ok(())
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
        self.check(history, DType::F32)?;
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
