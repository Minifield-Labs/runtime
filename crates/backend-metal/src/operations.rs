//! Checked finite operations. Shader indexing follows the admitted geometry.
use crate::{
    Bucket, MetalBackend, MetalBuffer, MetalFence, MetalFenceRetirement, MetalReadback,
    encode_words,
    kernels::Kernel,
    p,
    packed::{Format, Geometry, Mode, ProjectionOrder},
    product,
};
use minifield_engine_api::{
    AllocationClass, BackendCapabilities, BackendIdentity, BackendLease, Conv2dStride2Spec, DType,
    DecodeAttentionOps, DecodeBatchOps, DecodeConvOps, DecodeDenseOps, DecodePackedOps,
    ExecutorError, FenceRetirement, GatedShortConvSpec, GqaSpec, InferenceOps, PackedHeadSpec,
    RectCopy2d, ResourceReport, Result, RotarySpec, Shape, TokenId, TokenIds, VerificationStatus,
};
use std::rc::Rc;

#[derive(Clone, Copy)]
enum NormOffset<'a> {
    Residual(&'a MetalBuffer),
    Bias(&'a MetalBuffer),
}

impl MetalBackend {
    pub(crate) fn shape(b: &MetalBuffer) -> Shape {
        b.descriptor.layout.shape()
    }
    fn check_operands(
        &self,
        output: &MetalBuffer,
        shape: Shape,
        inputs: &[&MetalBuffer],
    ) -> Result<()> {
        for input in inputs {
            self.check(input, DType::F32)?;
        }
        self.output(output, shape)?;
        Self::distinct(output, inputs)
    }
    fn activation(
        &self,
        output: &mut MetalBuffer,
        input: &MetalBuffer,
        kernel: Kernel,
    ) -> Result<()> {
        let shape = Self::shape(input);
        self.check_operands(output, shape, &[input])?;
        let count = shape.element_count()?;
        self.device
            .dispatch(kernel, &[output, input], &[p(count)?], count)
    }
    fn affine_norm(
        &self,
        output: &mut MetalBuffer,
        input: &MetalBuffer,
        weight: &MetalBuffer,
        offset: NormOffset<'_>,
        epsilon: f32,
    ) -> Result<()> {
        let shape = Self::shape(input);
        if shape.rank() != 2 {
            return Err(ExecutorError::InvalidShape(
                "Metal normalization requires rank two",
            ));
        }
        let rows = shape.dim(0)?;
        let width = shape.dim(1)?;
        let columns = Shape::new(&[width])?;
        let (shift, shift_shape, scalar, simd) = match offset {
            NormOffset::Residual(residual) => (
                residual,
                shape,
                Kernel::RmsNormAdd,
                Kernel::RmsNormAddSimd32,
            ),
            NormOffset::Bias(bias) => (bias, columns, Kernel::LayerNorm, Kernel::LayerNormSimd32),
        };
        self.check_operands(output, shape, &[input, weight, shift])?;
        if Self::shape(weight) != columns || Self::shape(shift) != shift_shape {
            return Err(ExecutorError::InvalidShape(
                "Metal normalization operand geometry differs",
            ));
        }
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(ExecutorError::InvalidArgument(
                "Metal normalization epsilon must be finite and positive",
            ));
        }
        if width > 1 << 24 {
            return Err(ExecutorError::Unsupported(
                "Metal normalization width exceeds exact F32 divisor range",
            ));
        }
        if width == 0 || rows == 0 {
            return Ok(());
        }
        let buffers = [&*output, input, weight, shift];
        let words = [p(rows)?, p(width)?, epsilon.to_bits()];
        if width >= 32 && self.device.raw.pipeline_caps(simd)?.admits_simd32() {
            let groups = usize::try_from(rows).map_err(|_| {
                ExecutorError::ResourceLimit("Metal normalization grid exceeds address space")
            })?;
            return self
                .device
                .encode(simd, &buffers, &words, Geometry::Simd32([groups, 1, 1]));
        }
        self.device.dispatch(scalar, &buffers, &words, rows)
    }
    fn equal(&self, output: &MetalBuffer, a: &MetalBuffer, b: &MetalBuffer) -> Result<u64> {
        self.check(a, DType::F32)?;
        self.check(b, DType::F32)?;
        if Self::shape(a) != Self::shape(b) {
            return Err(ExecutorError::InvalidShape(
                "Metal elementwise shapes differ",
            ));
        }
        self.output(output, Self::shape(a))?;
        Self::distinct(output, &[a, b])?;
        Self::shape(a).element_count()
    }
    fn packed(&self, codes: &MetalBuffer, scales: &MetalBuffer) -> Result<(u64, u64, Format)> {
        self.check(codes, DType::U8)?;
        self.check(scales, DType::F32)?;
        let c = Self::shape(codes);
        let s = Self::shape(scales);
        if c.rank() != 2 || s.rank() != 2 || c.dim(0)? != s.dim(0)? || s.dim(1)? == 0 {
            return Err(ExecutorError::InvalidShape(
                "Metal packed codes/scales shapes differ",
            ));
        }
        let width = product(s.dim(1)?, 128)?;
        let bytes = c.dim(1)?;
        let format = Format::from_code_width(bytes, width)?;
        Ok((c.dim(0)?, width, format))
    }
    fn packed_geometry(
        &self,
        input: &MetalBuffer,
        codes: &MetalBuffer,
        scales: &MetalBuffer,
    ) -> Result<(u64, u64, u64, Format)> {
        let (rows, width, format) = self.packed(codes, scales)?;
        self.check(input, DType::F32)?;
        let shape = Self::shape(input);
        if shape.rank() != 2 || shape.dim(1)? != width {
            return Err(ExecutorError::InvalidShape(
                "Metal packed input width differs",
            ));
        }
        Ok((shape.dim(0)?, rows, width, format))
    }
    fn packed_input(
        &self,
        output: &MetalBuffer,
        input: &MetalBuffer,
        codes: &MetalBuffer,
        scales: &MetalBuffer,
    ) -> Result<(u64, u64, u64, Format)> {
        let geometry = self.packed_geometry(input, codes, scales)?;
        self.output(output, Shape::new(&[geometry.0, geometry.1])?)?;
        Self::distinct(output, &[input, codes, scales])?;
        Ok(geometry)
    }
    #[allow(clippy::float_cmp)] // Integer selectors must round-trip exactly.
    pub(crate) fn ids<'a>(
        &self,
        ids: &TokenIds<'a, Self>,
        count: u64,
        rows: u64,
    ) -> Result<MetalIds<'a>> {
        match ids {
            TokenIds::Host(ids) => {
                if u64::try_from(ids.len())
                    .map_err(|_| ExecutorError::Overflow("Metal selector count overflows"))?
                    != count
                {
                    return Err(ExecutorError::InvalidShape(
                        "Metal row selector count differs",
                    ));
                }
                if ids.iter().any(|&id| u64::from(id) >= rows) {
                    return Err(ExecutorError::OutOfBounds(
                        "Metal row selector exceeds table",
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
                        "Metal row selector exceeds exact F32 index range",
                    ));
                }
                Ok(MetalIds::Staged(self.stage_f32(&values)?))
            }
            TokenIds::Device(buffer) => {
                self.check(buffer, DType::F32)?;
                if Self::shape(buffer) != Shape::new(&[count])? {
                    return Err(ExecutorError::InvalidShape(
                        "Metal device selectors have wrong shape",
                    ));
                }
                Ok(MetalIds::Borrowed(buffer))
            }
        }
    }
    fn rms(
        &self,
        output: &mut MetalBuffer,
        input: &MetalBuffer,
        weight: &MetalBuffer,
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
                "Metal RMS weight has wrong shape",
            ));
        }
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(ExecutorError::InvalidArgument(
                "Metal RMS epsilon must be finite and positive",
            ));
        }
        let words = [p(rows)?, p(width)?, epsilon.to_bits()];
        if rows != 0
            && cooperative_rms_width(width)
            && self
                .device
                .raw
                .pipeline_caps(Kernel::RmsNormSimd)?
                .admits_rms_norm()
        {
            let groups = usize::try_from(rows).map_err(|_| {
                ExecutorError::ResourceLimit("Metal RMS grid exceeds address space")
            })?;
            return self.device.encode(
                Kernel::RmsNormSimd,
                &[output, input, weight],
                &words,
                Geometry::RmsNorm(groups),
            );
        }
        if rows != 0
            && (32..=255).contains(&width)
            && width % 32 == 0
            && self
                .device
                .raw
                .pipeline_caps(Kernel::RmsNormSimd32)?
                .admits_simd32()
        {
            let groups = usize::try_from(rows).map_err(|_| {
                ExecutorError::ResourceLimit("Metal RMS grid exceeds address space")
            })?;
            return self.device.encode(
                Kernel::RmsNormSimd32,
                &[output, input, weight],
                &words,
                Geometry::Simd32([groups, 1, 1]),
            );
        }
        self.device
            .dispatch(Kernel::RmsNorm, &[output, input, weight], &words, rows)
    }
    pub(crate) fn new_scratch(&self, shape: Shape) -> Result<MetalBuffer> {
        self.allocate_uninit(shape, DType::F32, AllocationClass::Scratch)
    }
    fn attention_flash_geometry(
        &self,
        tokens: u64,
        key_tokens: u64,
        spec: GqaSpec,
    ) -> Result<Option<Geometry>> {
        let head_dim = spec.query_heads().head_dim();
        let query_heads = spec.query_heads().heads();
        let kv_heads = spec.key_value_heads().heads();
        if tokens == 0
            || key_tokens == 0
            || !matches!(head_dim, 32 | 64 | 128)
            || kv_heads == 0
            || query_heads % kv_heads != 0
        {
            return Ok(None);
        }
        let group_size = query_heads / kv_heads;
        if !(1..=8).contains(&group_size) {
            return Ok(None);
        }
        let threads = usize::try_from(u64::from(group_size) * 32).map_err(|_| {
            ExecutorError::ResourceLimit("Metal flash attention threads exceed address space")
        })?;
        let caps = self.device.raw.pipeline_caps(Kernel::AttentionFlashSimd)?;
        if !caps.admits_attention_flash(threads) {
            return Ok(None);
        }
        let grid_x = usize::try_from(kv_heads).map_err(|_| {
            ExecutorError::ResourceLimit("Metal flash attention grid exceeds address space")
        })?;
        let grid_y = usize::try_from(tokens).map_err(|_| {
            ExecutorError::ResourceLimit("Metal flash attention grid exceeds address space")
        })?;
        Ok(Some(Geometry::AttentionFlash {
            groups: [grid_x, grid_y, 1],
            threads,
        }))
    }
    #[allow(clippy::too_many_arguments)] // Finite attention operands and geometry.
    pub(crate) fn attention(
        &self,
        output: &mut MetalBuffer,
        query: &MetalBuffer,
        key: &MetalBuffer,
        value: &MetalBuffer,
        segments: &MetalBuffer,
        tokens: u64,
        key_tokens: u64,
        offset: u64,
        spec: GqaSpec,
        bidirectional: bool,
    ) -> Result<()> {
        let heads = u64::from(spec.query_heads().heads());
        let words = [
            p(tokens)?,
            p(heads)?,
            spec.query_heads().head_dim(),
            spec.key_value_heads().heads(),
            p(key_tokens)?,
            p(offset)?,
            u32::from(bidirectional),
            spec.window_size().unwrap_or(0),
        ];
        if let Some(geometry) = self.attention_flash_geometry(tokens, key_tokens, spec)? {
            return self.device.encode(
                Kernel::AttentionFlashSimd,
                &[output, query, key, value, segments],
                &words,
                geometry,
            );
        }
        let scores = self.new_scratch(Shape::new(&[product(tokens, heads)?, key_tokens])?)?;
        self.device.dispatch(
            Kernel::Attention,
            &[output, query, key, value, &scores, segments],
            &words,
            product(tokens, heads)?,
        )
    }
}
pub(crate) enum MetalIds<'a> {
    Staged(MetalBuffer),
    Borrowed(&'a MetalBuffer),
}
impl MetalIds<'_> {
    pub(crate) fn buffer(&self) -> &MetalBuffer {
        match self {
            Self::Staged(b) => b,
            Self::Borrowed(b) => b,
        }
    }
}

impl InferenceOps for MetalBackend {
    type Buffer = MetalBuffer;
    type Fence = MetalFence;
    type Readback = MetalReadback;
    type FenceRetirement = MetalFenceRetirement;
    fn kv_ops(&self) -> Option<&dyn minifield_engine_api::KvOps<MetalBuffer>> {
        Some(self)
    }
    fn identity(&self) -> BackendIdentity {
        self.device.identity.get()
    }
    fn lease(&self) -> BackendLease {
        self.device.lease.with_identity(self.identity())
    }
    fn fence_retirement(&self) -> Rc<MetalFenceRetirement> {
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
        self.device.accounting.borrow().report
    }
    fn peak_accounted_bytes(&self) -> Result<u64> {
        Ok(self.device.accounting.borrow().peak)
    }
    fn advance_generation(&mut self) -> Result<()> {
        let mut identity = self.identity();
        identity.generation = identity
            .generation
            .checked_add(1)
            .ok_or(ExecutorError::Overflow("Metal generation exhausted"))?;
        self.device.identity.set(identity);
        Ok(())
    }
    fn allocate_f32_classified(
        &mut self,
        shape: Shape,
        class: AllocationClass,
    ) -> Result<MetalBuffer> {
        self.allocate(shape, DType::F32, class, None)
    }
    fn allocate_f32_uninit(&mut self, shape: Shape, class: AllocationClass) -> Result<MetalBuffer> {
        self.allocate_uninit(shape, DType::F32, class)
    }
    fn upload_f32_classified(
        &mut self,
        shape: Shape,
        values: &[f32],
        class: AllocationClass,
    ) -> Result<MetalBuffer> {
        if shape.element_count()?
            != u64::try_from(values.len())
                .map_err(|_| ExecutorError::Overflow("Metal upload count overflows"))?
        {
            return Err(ExecutorError::InvalidShape(
                "Metal F32 upload count differs",
            ));
        }
        self.preflight_allocation(shape, DType::F32)?;
        let bytes = encode_words(values.iter().map(|value| value.to_bits()))?;
        self.allocate(shape, DType::F32, class, Some(&bytes))
    }
    fn upload_u8_classified(
        &mut self,
        shape: Shape,
        bytes: &[u8],
        class: AllocationClass,
    ) -> Result<MetalBuffer> {
        if shape.element_count()?
            != u64::try_from(bytes.len())
                .map_err(|_| ExecutorError::Overflow("Metal upload count overflows"))?
        {
            return Err(ExecutorError::InvalidShape("Metal U8 upload count differs"));
        }
        self.allocate(shape, DType::U8, class, Some(bytes))
    }
    fn fence(&self) -> Result<MetalFence> {
        Ok(MetalFence::new(
            Rc::clone(&self.device),
            self.device.submit()?,
        ))
    }
    fn read_f32_async(&self, buffer: &MetalBuffer) -> Result<MetalReadback> {
        self.check(buffer, DType::F32)?;
        let bytes = buffer.descriptor.layout.byte_extent();
        let staging = self.device.alloc(bytes, Bucket::Pending, None, false)?;
        let reserved = self.device.accounting.borrow_mut().reserve_buffers(
            Bucket::Pending,
            &[bytes, bytes],
            self.device.limits,
        )?;
        let recorded = self.device.record(
            |command| {
                self.device.raw.copy(
                    command,
                    &staging.raw,
                    &buffer.allocation.raw,
                    usize::try_from(bytes).map_err(|_| {
                        ExecutorError::ResourceLimit("Metal copy exceeds address space")
                    })?,
                )
            },
            &[Rc::clone(&staging), Rc::clone(&buffer.allocation)],
        );
        let submission = match recorded.and_then(|()| self.device.submit()) {
            Ok(s) => s,
            Err(error) => {
                self.device
                    .accounting
                    .borrow_mut()
                    .subtract(Bucket::Pending, reserved);
                return Err(error);
            }
        };
        Ok(MetalReadback::new(
            Rc::clone(&self.device),
            submission,
            staging,
            bytes,
            reserved,
        ))
    }
    fn copy(&self, output: &mut MetalBuffer, input: &MetalBuffer) -> Result<()> {
        self.check(input, input.descriptor.layout.dtype())?;
        self.check(output, input.descriptor.layout.dtype())?;
        if Self::shape(input) != Self::shape(output) {
            return Err(ExecutorError::InvalidShape("Metal copy shapes differ"));
        }
        Self::distinct(output, &[input])?;
        let bytes = input.descriptor.layout.byte_extent();
        if bytes == 0 {
            return Ok(());
        }
        self.device.record(
            |command| {
                self.device.raw.copy(
                    command,
                    &output.allocation.raw,
                    &input.allocation.raw,
                    usize::try_from(bytes).map_err(|_| {
                        ExecutorError::ResourceLimit("Metal copy exceeds address space")
                    })?,
                )
            },
            &[Rc::clone(&output.allocation), Rc::clone(&input.allocation)],
        )
    }
    fn copy_rect_2d(
        &self,
        output: &mut MetalBuffer,
        input: &MetalBuffer,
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
    fn argmax(&self, output: &mut MetalBuffer, input: &MetalBuffer) -> Result<()> {
        self.argmax_impl(output, input, None)
    }
    fn argmax_masked(
        &self,
        output: &mut MetalBuffer,
        input: &MetalBuffer,
        mask: &[u64],
    ) -> Result<()> {
        self.argmax_impl(output, input, Some(mask))
    }
    fn gather_rows(
        &self,
        output: &mut MetalBuffer,
        table: &MetalBuffer,
        ids: TokenIds<'_, Self>,
    ) -> Result<()> {
        self.check(table, DType::F32)?;
        let s = Self::shape(table);
        let o = Self::shape(output);
        if s.rank() != 2 || o.rank() != 2 || o.dim(1)? != s.dim(1)? {
            return Err(ExecutorError::InvalidShape("Metal gather shape mismatch"));
        }
        self.output(output, o)?;
        Self::distinct(output, &[table])?;
        let selectors = self.ids(&ids, o.dim(0)?, s.dim(0)?)?;
        Self::distinct(output, &[selectors.buffer()])?;
        self.device.dispatch(
            Kernel::Gather,
            &[output, table, selectors.buffer()],
            &[p(o.dim(0)?)?, p(s.dim(1)?)?, p(s.dim(0)?)?],
            o.element_count()?,
        )
    }
    fn gather_columns(
        &self,
        output: &mut MetalBuffer,
        input: &MetalBuffer,
        columns: &[TokenId],
    ) -> Result<()> {
        self.check(input, DType::F32)?;
        let s = Self::shape(input);
        if s.rank() != 2 {
            return Err(ExecutorError::InvalidShape(
                "Metal column gather requires rank two",
            ));
        }
        let count = u64::try_from(columns.len())
            .map_err(|_| ExecutorError::Overflow("Metal column count overflows"))?;
        self.output(output, Shape::new(&[s.dim(0)?, count])?)?;
        Self::distinct(output, &[input])?;
        let width = s.dim(1)?;
        if columns.iter().any(|&id| u64::from(id) >= width) {
            return Err(ExecutorError::OutOfBounds(
                "Metal column selector exceeds width",
            ));
        }
        let ids = self.stage_u32(columns)?;
        self.device.dispatch(
            Kernel::Columns,
            &[output, input, &ids],
            &[p(s.dim(0)?)?, p(count)?, p(s.dim(1)?)?],
            product(s.dim(0)?, count)?,
        )
    }
    fn packed_argmax(
        &mut self,
        output: &mut MetalBuffer,
        input: &MetalBuffer,
        codes: &MetalBuffer,
        scales: &MetalBuffer,
        logits_shape: [u64; 2],
        mask: Option<&[u64]>,
    ) -> Result<()> {
        let (tokens, vocab, width, format) = self.packed_geometry(input, codes, scales)?;
        if logits_shape != [tokens, vocab] || vocab == 0 || vocab > 1 << 24 {
            return Err(ExecutorError::InvalidShape("Metal packed argmax geometry"));
        }
        self.output(output, Shape::new(&[tokens])?)?;
        Self::distinct(output, &[input, codes, scales])?;
        let shape = Shape::new(&logits_shape)?;
        let staged = self.stage_mask(mask, vocab)?;
        if tokens == 0 {
            return Ok(());
        }
        let logits = self.new_scratch(shape)?;
        self.device.dispatch_packed(
            ProjectionOrder::Ordinary,
            Mode::Single,
            [tokens, vocab, width],
            &[&logits, input, codes, scales, input],
            &[p(tokens)?, p(vocab)?, p(width)?, format.id(), 0],
        )?;
        self.reduce_argmax(output, &logits, staged.as_ref(), tokens, vocab)
    }
    fn bitplane_head_layout(&self) -> Option<minifield_engine_api::BitplaneLayout> {
        self.split_layout()
    }
    fn bitplane_argmax(
        &self,
        output: &mut MetalBuffer,
        input: &MetalBuffer,
        head: minifield_engine_api::BitplaneHeadRef<'_, MetalBuffer>,
        tokens: u64,
        mask: Option<&[u64]>,
        diagnostics: Option<&mut MetalBuffer>,
    ) -> Result<()> {
        self.split_argmax(output, input, head, tokens, mask, diagnostics)
    }
    fn bitplane_linear(
        &self,
        output: &mut MetalBuffer,
        input: &MetalBuffer,
        head: minifield_engine_api::BitplaneHeadRef<'_, MetalBuffer>,
    ) -> Result<()> {
        self.split_linear(output, input, head)
    }
    fn bitplane_gather_rows(
        &self,
        output: &mut MetalBuffer,
        head: minifield_engine_api::BitplaneHeadRef<'_, MetalBuffer>,
        ids: TokenIds<'_, Self>,
    ) -> Result<()> {
        self.split_gather(output, head, &ids)
    }
    fn packed_gather_rows(
        &self,
        output: &mut MetalBuffer,
        codes: &MetalBuffer,
        scales: &MetalBuffer,
        ids: TokenIds<'_, Self>,
    ) -> Result<()> {
        let (rows, width, format) = self.packed(codes, scales)?;
        let o = Self::shape(output);
        if o.rank() != 2 || o.dim(1)? != width {
            return Err(ExecutorError::InvalidShape(
                "Metal packed gather output shape differs",
            ));
        }
        self.output(output, o)?;
        Self::distinct(output, &[codes, scales])?;
        let selectors = self.ids(&ids, o.dim(0)?, rows)?;
        Self::distinct(output, &[selectors.buffer()])?;
        self.device.dispatch(
            Kernel::PackedGather,
            &[output, codes, scales, selectors.buffer()],
            &[p(o.dim(0)?)?, p(width)?, p(rows)?, format.id()],
            product(o.dim(0)?, Self::shape(codes).dim(1)?)?,
        )
    }
    fn packed_linear(
        &self,
        output: &mut MetalBuffer,
        input: &MetalBuffer,
        codes: &MetalBuffer,
        scales: &MetalBuffer,
    ) -> Result<()> {
        self.project_packed(
            ProjectionOrder::Ordinary,
            output,
            input,
            None,
            codes,
            scales,
        )
    }
    fn packed_linear_pair(
        &self,
        out_a: &mut MetalBuffer,
        out_b: &mut MetalBuffer,
        input: &MetalBuffer,
        ca: &MetalBuffer,
        sa: &MetalBuffer,
        cb: &MetalBuffer,
        sb: &MetalBuffer,
    ) -> Result<()> {
        self.project_pair(
            ProjectionOrder::Ordinary,
            out_a,
            Some(out_b),
            input,
            [ca, sa],
            [cb, sb],
        )
    }
    fn packed_swiglu_linear(
        &self,
        output: &mut MetalBuffer,
        gate: &MetalBuffer,
        up: &MetalBuffer,
        codes: &MetalBuffer,
        scales: &MetalBuffer,
    ) -> Result<()> {
        self.project_packed(
            ProjectionOrder::Ordinary,
            output,
            gate,
            Some(up),
            codes,
            scales,
        )
    }
    fn packed_swiglu_pair(
        &self,
        output: &mut MetalBuffer,
        input: &MetalBuffer,
        ca: &MetalBuffer,
        sa: &MetalBuffer,
        cb: &MetalBuffer,
        sb: &MetalBuffer,
    ) -> Result<()> {
        self.project_pair(
            ProjectionOrder::Ordinary,
            output,
            None,
            input,
            [ca, sa],
            [cb, sb],
        )
    }
    fn add_row_rms_norm(
        &self,
        sum: &mut MetalBuffer,
        normed: &mut MetalBuffer,
        left: &MetalBuffer,
        right: &MetalBuffer,
        weight: &MetalBuffer,
        epsilon: f32,
    ) -> Result<()> {
        self.equal(sum, left, right)?;
        self.output(normed, Self::shape(sum))?;
        Self::distinct(sum, &[normed, weight])?;
        Self::distinct(normed, &[sum, left, right, weight])?;
        // Validate the norm before recording the add, preserving rejected-input state.
        self.check(weight, DType::F32)?;
        let shape = Self::shape(sum);
        if shape.rank() != 2
            || Self::shape(weight) != Shape::new(&[shape.dim(1)?])?
            || !epsilon.is_finite()
            || epsilon <= 0.0
        {
            return Err(ExecutorError::InvalidArgument(
                "Metal fused RMS geometry/epsilon invalid",
            ));
        }
        let rows = shape.dim(0)?;
        let width = shape.dim(1)?;
        if rows == 0 {
            return Ok(());
        }
        if cooperative_rms_width(width)
            && self
                .device
                .raw
                .pipeline_caps(Kernel::AddRmsNormSimd)?
                .admits_rms_norm()
        {
            let groups = usize::try_from(rows).map_err(|_| {
                ExecutorError::ResourceLimit("Metal fused RMS grid exceeds address space")
            })?;
            return self.device.encode(
                Kernel::AddRmsNormSimd,
                &[sum, normed, left, right, weight],
                &[p(rows)?, p(width)?, epsilon.to_bits()],
                Geometry::RmsNorm(groups),
            );
        }
        self.add(sum, left, right)?;
        self.row_rms_norm(normed, sum, weight, epsilon)
    }
    fn qk_norm_rope(
        &self,
        query_out: &mut MetalBuffer,
        key_out: &mut MetalBuffer,
        query: &MetalBuffer,
        key: &MetalBuffer,
        query_weight: &MetalBuffer,
        key_weight: &MetalBuffer,
        positions: &[u64],
        rope: RotarySpec,
        key_heads: PackedHeadSpec,
        epsilon: f32,
    ) -> Result<()> {
        let _ = validate_qk_rotary(rope.heads(), key_heads, rope.theta())?;
        let key_rope = RotarySpec::new_partial(key_heads, rope.theta(), rope.rotary_dim())?;
        let tokens = rope.heads().validate_packed(Self::shape(query))?;
        if key_heads.validate_packed(Self::shape(key))? != tokens
            || positions.len()
                != usize::try_from(tokens).map_err(|_| {
                    ExecutorError::ResourceLimit("Metal token count exceeds address space")
                })?
        {
            return Err(ExecutorError::InvalidShape(
                "Metal QK positions/count differ",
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
                "Metal QK norm geometry/epsilon invalid",
            ));
        }
        Self::distinct(query_out, &[key_out, query, key, query_weight, key_weight])?;
        Self::distinct(key_out, &[query, key, query_weight, key_weight])?;
        if tokens == 0 {
            return Ok(());
        }
        let head_dim = rope.heads().head_dim();
        if matches!(head_dim, 32 | 64 | 128)
            && self
                .device
                .raw
                .pipeline_caps(Kernel::QkNormRopeSimd)?
                .admits_simd32()
        {
            let staged = self.stage_rotary_table(tokens, positions, rope)?;
            let total_heads = u64::from(rope.heads().heads()) + u64::from(key_heads.heads());
            let grid_x = usize::try_from(total_heads).map_err(|_| {
                ExecutorError::ResourceLimit("Metal QK norm/RoPE grid exceeds address space")
            })?;
            let grid_y = usize::try_from(tokens).map_err(|_| {
                ExecutorError::ResourceLimit("Metal QK norm/RoPE grid exceeds address space")
            })?;
            return self.device.encode(
                Kernel::QkNormRopeSimd,
                &[
                    query_out,
                    key_out,
                    query,
                    key,
                    query_weight,
                    key_weight,
                    &staged,
                ],
                &[
                    p(tokens)?,
                    rope.heads().heads(),
                    key_heads.heads(),
                    head_dim,
                    epsilon.to_bits(),
                ],
                Geometry::Simd32([grid_x, grid_y, 1]),
            );
        }
        let mut q = self.new_scratch(Self::shape(query))?;
        let mut k = self.new_scratch(Self::shape(key))?;
        self.head_rms_norm(&mut q, query, query_weight, rope.heads(), epsilon)?;
        self.head_rms_norm(&mut k, key, key_weight, key_heads, epsilon)?;
        self.split_half_rotary(query_out, &q, positions, rope)?;
        self.split_half_rotary(key_out, &k, positions, key_rope)
    }
    fn add(&self, output: &mut MetalBuffer, left: &MetalBuffer, right: &MetalBuffer) -> Result<()> {
        let n = self.equal(output, left, right)?;
        self.device
            .dispatch(Kernel::Elementwise, &[output, left, right], &[p(n)?, 0], n)
    }
    fn multiply(
        &self,
        output: &mut MetalBuffer,
        left: &MetalBuffer,
        right: &MetalBuffer,
    ) -> Result<()> {
        let n = self.equal(output, left, right)?;
        self.device
            .dispatch(Kernel::Elementwise, &[output, left, right], &[p(n)?, 1], n)
    }
    fn linear(
        &self,
        output: &mut MetalBuffer,
        input: &MetalBuffer,
        weight: &MetalBuffer,
    ) -> Result<()> {
        self.project_dense(ProjectionOrder::Ordinary, output, input, weight)
    }
    fn row_rms_norm(
        &self,
        output: &mut MetalBuffer,
        input: &MetalBuffer,
        weight: &MetalBuffer,
        epsilon: f32,
    ) -> Result<()> {
        let s = Self::shape(input);
        if s.rank() != 2 {
            return Err(ExecutorError::InvalidShape(
                "Metal row RMS requires rank two",
            ));
        }
        self.rms(output, input, weight, s.dim(0)?, s.dim(1)?, epsilon)
    }
    fn head_rms_norm(
        &self,
        output: &mut MetalBuffer,
        input: &MetalBuffer,
        weight: &MetalBuffer,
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
        output: &mut MetalBuffer,
        input: &MetalBuffer,
        positions: &[u64],
        spec: RotarySpec,
    ) -> Result<()> {
        self.check(input, DType::F32)?;
        let tokens = spec.heads().validate_packed(Self::shape(input))?;
        self.output(output, Self::shape(input))?;
        Self::distinct(output, &[input])?;
        if positions.len()
            != usize::try_from(tokens).map_err(|_| {
                ExecutorError::ResourceLimit("Metal positions count exceeds address space")
            })?
        {
            return Err(ExecutorError::InvalidShape(
                "Metal rotary positions count differs",
            ));
        }
        let staged = self.stage_rotary_table(tokens, positions, spec)?;
        self.device.dispatch(
            Kernel::Rotary,
            &[output, input, &staged],
            &[
                p(tokens)?,
                spec.heads().heads(),
                spec.heads().head_dim(),
                spec.theta().to_bits(),
            ],
            product(
                product(tokens, u64::from(spec.heads().heads()))?,
                u64::from(spec.heads().head_dim() / 2),
            )?,
        )
    }
    fn causal_gqa(
        &self,
        output: &mut MetalBuffer,
        query: &MetalBuffer,
        key: &MetalBuffer,
        value: &MetalBuffer,
        key_cache: &mut MetalBuffer,
        value_cache: &mut MetalBuffer,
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
                return Err(ExecutorError::InvalidShape("Metal GQA token counts differ"));
            }
        }
        if Self::shape(key_cache) != Self::shape(value_cache) {
            return Err(ExecutorError::InvalidShape("Metal KV cache shapes differ"));
        }
        let capacity = spec
            .key_value_heads()
            .validate_packed(Self::shape(key_cache))?;
        let total = cache_len
            .checked_add(tokens)
            .ok_or(ExecutorError::Overflow("Metal KV length overflows"))?;
        if total > capacity {
            return Err(ExecutorError::OutOfBounds(
                "Metal KV cache capacity exceeded",
            ));
        }
        self.output(output, Self::shape(query))?;
        Self::distinct(output, &[query, key, value, key_cache, value_cache])?;
        Self::distinct(key_cache, &[query, key, value, value_cache])?;
        Self::distinct(value_cache, &[query, key, value])?;
        let flash = self.attention_flash_geometry(tokens, total, spec)?;
        // Scores must be admitted before either cache is changed on the scalar fallback.
        let scores = if flash.is_some() {
            None
        } else {
            Some(self.new_scratch(Shape::new(&[
                product(tokens, u64::from(spec.query_heads().heads()))?,
                total,
            ])?)?)
        };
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
        let words = [
            p(tokens)?,
            spec.query_heads().heads(),
            spec.query_heads().head_dim(),
            spec.key_value_heads().heads(),
            p(total)?,
            p(*cache_len)?,
            0,
            spec.window_size().unwrap_or(0),
        ];
        // Causal attention never reads segments; pass `query` as a valid dummy binding.
        if let Some(geometry) = flash {
            self.device.encode(
                Kernel::AttentionFlashSimd,
                &[output, query, key_cache, value_cache, query],
                &words,
                geometry,
            )?;
        } else if let Some(scores) = scores.as_ref() {
            self.device.dispatch(
                Kernel::Attention,
                &[output, query, key_cache, value_cache, scores, query],
                &words,
                product(tokens, u64::from(spec.query_heads().heads()))?,
            )?;
        }
        *cache_len = total;
        Ok(())
    }
    fn gated_short_convolution(
        &self,
        output: &mut MetalBuffer,
        projection: &MetalBuffer,
        kernel: &MetalBuffer,
        history: &mut MetalBuffer,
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
                "Metal short convolution geometry differs",
            ));
        }
        if s.dim(0)?
            .checked_add(width)
            .is_none_or(|n| n > i32::MAX as u64)
        {
            return Err(ExecutorError::ResourceLimit(
                "Metal convolution signed tap range exceeded",
            ));
        }
        self.output(output, Shape::new(&[s.dim(0)?, hidden])?)?;
        Self::distinct(output, &[projection, kernel, history])?;
        Self::distinct(history, &[projection, kernel])?;
        let tokens = s.dim(0)?;
        if tokens == 0 {
            return Ok(());
        }
        let next_history = self.new_scratch(Self::shape(history))?;
        if tokens == 1 {
            self.device.dispatch(
                Kernel::CausalConvStep,
                &[output, &next_history, projection, kernel, history],
                &[spec.hidden(), spec.width()],
                hidden,
            )?;
        } else {
            self.device.dispatch(
                Kernel::CausalConv,
                &[output, projection, kernel, history],
                &[p(tokens)?, spec.hidden(), spec.width()],
                product(tokens, hidden)?,
            )?;
            self.device.dispatch(
                Kernel::ConvHistory,
                &[&next_history, projection, history],
                &[p(tokens)?, spec.hidden(), spec.width() - 1],
                product(width - 1, hidden)?,
            )?;
        }
        // Copy shifted history in compute so the active compute encoder stays unbroken.
        self.copy_rect_2d(
            history,
            &next_history,
            RectCopy2d::new(0, 0, 0, 0, width - 1, hidden),
        )
    }
    fn swiglu(&self, output: &mut MetalBuffer, gate: &MetalBuffer, up: &MetalBuffer) -> Result<()> {
        let n = self.equal(output, gate, up)?;
        self.device
            .dispatch(Kernel::Elementwise, &[output, gate, up], &[p(n)?, 2], n)
    }
    fn rms_norm_add(
        &self,
        output: &mut MetalBuffer,
        residual: &MetalBuffer,
        input: &MetalBuffer,
        weight: &MetalBuffer,
        epsilon: f32,
    ) -> Result<()> {
        self.affine_norm(
            output,
            input,
            weight,
            NormOffset::Residual(residual),
            epsilon,
        )
    }
    fn sigmoid_gate_heads(
        &self,
        output: &mut MetalBuffer,
        input: &MetalBuffer,
        gate: &MetalBuffer,
        heads: PackedHeadSpec,
    ) -> Result<()> {
        let shape = Self::shape(input);
        self.check_operands(output, shape, &[input, gate])?;
        let tokens = heads.validate_packed(shape)?;
        let gates = Shape::new(&[tokens, u64::from(heads.heads())])?;
        if Self::shape(gate) != gates {
            return Err(ExecutorError::InvalidShape(
                "Metal sigmoid gate must have shape [tokens, heads]",
            ));
        }
        let count = gates.element_count()?;
        self.device.dispatch(
            Kernel::SigmoidGateHeads,
            &[output, input, gate],
            &[p(count)?, heads.head_dim()],
            count,
        )
    }
    fn layer_norm(
        &self,
        output: &mut MetalBuffer,
        input: &MetalBuffer,
        weight: &MetalBuffer,
        bias: &MetalBuffer,
        epsilon: f32,
    ) -> Result<()> {
        self.affine_norm(output, input, weight, NormOffset::Bias(bias), epsilon)
    }
    fn add_bias(
        &self,
        output: &mut MetalBuffer,
        input: &MetalBuffer,
        bias: &MetalBuffer,
    ) -> Result<()> {
        let shape = Self::shape(input);
        self.check_operands(output, shape, &[input, bias])?;
        if shape.rank() != 2 || Self::shape(bias) != Shape::new(&[shape.dim(1)?])? {
            return Err(ExecutorError::InvalidShape(
                "Metal column bias requires [rows, width] input and [width] bias",
            ));
        }
        let count = shape.element_count()?;
        self.device.dispatch(
            Kernel::AddBias,
            &[output, input, bias],
            &[p(count)?, p(shape.dim(1)?)?],
            count,
        )
    }
    fn gelu(&self, output: &mut MetalBuffer, input: &MetalBuffer) -> Result<()> {
        self.activation(output, input, Kernel::Gelu)
    }
    fn silu(&self, output: &mut MetalBuffer, input: &MetalBuffer) -> Result<()> {
        self.activation(output, input, Kernel::Silu)
    }
    fn conv2d_3x3_stride2(
        &self,
        output: &mut MetalBuffer,
        input: &MetalBuffer,
        weight: &MetalBuffer,
        bias: &MetalBuffer,
        spec: Conv2dStride2Spec,
    ) -> Result<()> {
        let output_shape = spec.output_shape()?;
        self.check_operands(output, output_shape, &[input, weight, bias])?;
        if Self::shape(input) != spec.input_shape()?
            || Self::shape(weight) != spec.weight_shape()?
            || Self::shape(bias) != Shape::new(&[u64::from(spec.out_channels())])?
        {
            return Err(ExecutorError::InvalidShape("Metal Conv2d geometry differs"));
        }
        let count = output_shape.element_count()?;
        self.device.dispatch(
            Kernel::Conv2dStride2,
            &[output, input, weight, bias],
            &[
                p(count)?,
                spec.in_channels(),
                spec.height(),
                spec.width(),
                spec.out_height(),
                spec.out_width(),
                u32::from(spec.depthwise()),
                u32::from(spec.silu()),
            ],
            count,
        )
    }
}
impl MetalBackend {
    fn stage_rotary_table(
        &self,
        tokens: u64,
        positions: &[u64],
        spec: RotarySpec,
    ) -> Result<MetalBuffer> {
        let half = u64::from(spec.heads().head_dim() / 2);
        let table_len = usize::try_from(product(tokens, half)?).map_err(|_| {
            ExecutorError::ResourceLimit("Metal rotary table exceeds address space")
        })?;
        let size = table_len
            .checked_mul(2)
            .ok_or(ExecutorError::Overflow("Metal rotary table size overflows"))?;
        let mut table = Vec::new();
        table
            .try_reserve_exact(size)
            .map_err(|_| ExecutorError::ResourceLimit("Metal rotary table allocation failed"))?;
        table.resize(size, 0.0_f32);
        // The portable contract rounds frequency and trig at explicit F64-to-F32
        // boundaries. This is parameter preparation; rotation runs on Metal.
        let rotary_half = spec.rotary_dim() / 2;
        let half_usize = usize::try_from(half)
            .map_err(|_| ExecutorError::ResourceLimit("Metal rotary half exceeds address space"))?;
        for (token, &position) in positions.iter().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let position_f32 = position as f32;
            for column in 0..spec.heads().head_dim() / 2 {
                let index = token * half_usize
                    + usize::try_from(column).map_err(|_| {
                        ExecutorError::ResourceLimit("Metal rotary column exceeds address space")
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
    pub(crate) fn stage_mask(
        &self,
        mask: Option<&[u64]>,
        width: u64,
    ) -> Result<Option<MetalBuffer>> {
        let Some(mask) = mask else { return Ok(None) };
        if u64::try_from(mask.len())
            .map_err(|_| ExecutorError::Overflow("Metal mask count overflows"))?
            != width.div_ceil(64)
        {
            return Err(ExecutorError::InvalidShape(
                "Metal argmax mask length differs",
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
    }
    fn argmax_impl(
        &self,
        output: &mut MetalBuffer,
        input: &MetalBuffer,
        mask: Option<&[u64]>,
    ) -> Result<()> {
        self.check(input, DType::F32)?;
        let s = Self::shape(input);
        if s.rank() != 2 || s.dim(1)? > (1 << 24) {
            return Err(ExecutorError::InvalidShape(
                "Metal argmax requires rank two and exact F32 width",
            ));
        }
        let rows = s.dim(0)?;
        let width = s.dim(1)?;
        self.output(output, Shape::new(&[rows])?)?;
        Self::distinct(output, &[input])?;
        let staged_mask = self.stage_mask(mask, width)?;
        self.reduce_argmax(output, input, staged_mask.as_ref(), rows, width)
    }

    pub(super) fn reduce_argmax(
        &self,
        output: &MetalBuffer,
        input: &MetalBuffer,
        mask: Option<&MetalBuffer>,
        rows: u64,
        width: u64,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        // Unmasked argmax never reads the mask binding; pass `input` as a valid dummy.
        let mask_buf = mask.unwrap_or(input);
        let masked_flag = u32::from(mask.is_some());
        if width >= 4096
            && self
                .device
                .raw
                .pipeline_caps(Kernel::ArgmaxBlocksSimd)?
                .admits_argmax()
            && self
                .device
                .raw
                .pipeline_caps(Kernel::ArgmaxFinalSimd)?
                .admits_argmax()
        {
            let num_blocks = width.div_ceil(1024);
            let rows_usize = usize::try_from(rows).map_err(|_| {
                ExecutorError::ResourceLimit("Metal argmax grid exceeds address space")
            })?;
            let blocks_usize = usize::try_from(num_blocks).map_err(|_| {
                ExecutorError::ResourceLimit("Metal argmax grid exceeds address space")
            })?;
            let partials = self.allocate_uninit(
                Shape::new(&[product(product(rows, num_blocks)?, 8)?])?,
                DType::U8,
                AllocationClass::Scratch,
            )?;
            self.device.encode(
                Kernel::ArgmaxBlocksSimd,
                &[&partials, input, mask_buf],
                &[p(rows)?, p(width)?, masked_flag, p(num_blocks)?],
                Geometry::Argmax([blocks_usize, rows_usize, 1]),
            )?;
            return self.device.encode(
                Kernel::ArgmaxFinalSimd,
                &[output, &partials],
                &[p(rows)?, p(width)?, p(num_blocks)?],
                Geometry::Argmax([rows_usize, 1, 1]),
            );
        }
        if width >= 256
            && self
                .device
                .raw
                .pipeline_caps(Kernel::ArgmaxRowsSimd)?
                .admits_argmax()
        {
            let rows_usize = usize::try_from(rows).map_err(|_| {
                ExecutorError::ResourceLimit("Metal argmax grid exceeds address space")
            })?;
            return self.device.encode(
                Kernel::ArgmaxRowsSimd,
                &[output, input, mask_buf],
                &[p(rows)?, p(width)?, masked_flag],
                Geometry::Argmax([rows_usize, 1, 1]),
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

impl MetalBackend {
    fn project_dense(
        &self,
        order: ProjectionOrder,
        output: &mut MetalBuffer,
        input: &MetalBuffer,
        weight: &MetalBuffer,
    ) -> Result<()> {
        self.check(input, DType::F32)?;
        self.check(weight, DType::F32)?;
        let i = Self::shape(input);
        let w = Self::shape(weight);
        if i.rank() != 2 || w.rank() != 2 || i.dim(1)? != w.dim(1)? {
            return Err(ExecutorError::InvalidShape(
                "Metal linear input/weight geometry differs",
            ));
        }
        self.output(output, Shape::new(&[i.dim(0)?, w.dim(0)?])?)?;
        Self::distinct(output, &[input, weight])?;
        let tokens = i.dim(0)?;
        let rows = w.dim(0)?;
        let width = i.dim(1)?;
        let words = [p(tokens)?, p(rows)?, p(width)?];
        // Only eligibility follows one-token decode. Extents and grid Y retain T.
        let selection_rows = match order {
            ProjectionOrder::Ordinary => tokens,
            ProjectionOrder::Decode => 1,
        };
        if selection_rows >= 8
            && rows >= 8
            && width >= 32
            && self
                .device
                .raw
                .pipeline_caps(Kernel::DenseLinearMma)?
                .admits_gemv()
            && let Some(groups) = crate::packed::mma_groups(tokens, rows, width)
        {
            return self.device.encode(
                Kernel::DenseLinearMma,
                &[output, input, weight],
                &words,
                Geometry::Mma(groups),
            );
        }
        if (1..=7).contains(&selection_rows)
            && width >= 64
            && width % 4 == 0
            && self
                .device
                .raw
                .pipeline_caps(Kernel::DenseLinearGemv)?
                .admits_gemv()
            && let Some(groups) = crate::packed::gemv_groups(tokens, rows, width)
        {
            return self.device.encode(
                Kernel::DenseLinearGemv,
                &[output, input, weight],
                &words,
                Geometry::Gemv(groups),
            );
        }
        self.device.dispatch(
            Kernel::DenseLinear,
            &[output, input, weight],
            &words,
            product(tokens, rows)?,
        )
    }

    fn project_packed(
        &self,
        order: ProjectionOrder,
        output: &MetalBuffer,
        input: &MetalBuffer,
        up: Option<&MetalBuffer>,
        codes: &MetalBuffer,
        scales: &MetalBuffer,
    ) -> Result<()> {
        let (tokens, rows, width, format) = self.packed_input(output, input, codes, scales)?;
        let mode = if let Some(up) = up {
            self.check(up, DType::F32)?;
            if Self::shape(input) != Self::shape(up) {
                return Err(ExecutorError::InvalidShape("Metal SwiGLU inputs differ"));
            }
            Self::distinct(output, &[up])?;
            Mode::InputSwiGlu
        } else {
            Mode::Single
        };
        self.device.dispatch_packed(
            order,
            mode,
            [tokens, rows, width],
            &[output, input, codes, scales, up.unwrap_or(input)],
            &[
                p(tokens)?,
                p(rows)?,
                p(width)?,
                format.id(),
                u32::from(up.is_some()),
            ],
        )
    }

    fn project_pair(
        &self,
        order: ProjectionOrder,
        out_a: &MetalBuffer,
        out_b: Option<&MetalBuffer>,
        input: &MetalBuffer,
        [ca, sa]: [&MetalBuffer; 2],
        [cb, sb]: [&MetalBuffer; 2],
    ) -> Result<()> {
        let (tokens, rows, width, format_a) = self.packed_input(out_a, input, ca, sa)?;
        let (mode, format_b) = if let Some(out_b) = out_b {
            let other = self.packed_input(out_b, input, cb, sb)?;
            if (tokens, rows, width) != (other.0, other.1, other.2) {
                return Err(ExecutorError::InvalidShape(
                    "Metal packed pair geometry differs",
                ));
            }
            Self::distinct(out_a, &[out_b, cb, sb])?;
            Self::distinct(out_b, &[ca, sa])?;
            (Mode::Pair, other.3)
        } else {
            let (rows_b, width_b, format_b) = self.packed(cb, sb)?;
            if rows != rows_b || width != width_b {
                return Err(ExecutorError::InvalidShape(
                    "Metal packed pair geometry differs",
                ));
            }
            Self::distinct(out_a, &[cb, sb])?;
            (Mode::PairSwiGlu, format_b)
        };
        self.device.dispatch_packed(
            order,
            mode,
            [tokens, rows, width],
            &[out_a, out_b.unwrap_or(out_a), input, ca, sa, cb, sb],
            &[
                p(tokens)?,
                p(rows)?,
                p(width)?,
                format_a.id(),
                format_b.id(),
                u32::from(out_b.is_none()),
            ],
        )
    }
}

impl DecodeDenseOps for MetalBackend {
    fn verify_linear(
        &self,
        output: &mut MetalBuffer,
        input: &MetalBuffer,
        weight: &MetalBuffer,
        _: &mut VerificationStatus,
    ) -> Result<()> {
        self.project_dense(ProjectionOrder::Decode, output, input, weight)
    }
}

impl DecodePackedOps for MetalBackend {
    fn verify_packed_linear(
        &self,
        output: &mut MetalBuffer,
        input: &MetalBuffer,
        codes: &MetalBuffer,
        scales: &MetalBuffer,
        _: &mut VerificationStatus,
    ) -> Result<()> {
        self.project_packed(ProjectionOrder::Decode, output, input, None, codes, scales)
    }

    fn verify_packed_linear_pair(
        &self,
        out_a: &mut MetalBuffer,
        out_b: &mut MetalBuffer,
        input: &MetalBuffer,
        ca: &MetalBuffer,
        sa: &MetalBuffer,
        cb: &MetalBuffer,
        sb: &MetalBuffer,
        _: &mut VerificationStatus,
    ) -> Result<()> {
        self.project_pair(
            ProjectionOrder::Decode,
            out_a,
            Some(out_b),
            input,
            [ca, sa],
            [cb, sb],
        )
    }

    fn verify_packed_swiglu_linear(
        &self,
        output: &mut MetalBuffer,
        gate: &MetalBuffer,
        up: &MetalBuffer,
        codes: &MetalBuffer,
        scales: &MetalBuffer,
        _: &mut VerificationStatus,
    ) -> Result<()> {
        self.project_packed(
            ProjectionOrder::Decode,
            output,
            gate,
            Some(up),
            codes,
            scales,
        )
    }

    fn verify_packed_swiglu_pair(
        &self,
        output: &mut MetalBuffer,
        input: &MetalBuffer,
        ca: &MetalBuffer,
        sa: &MetalBuffer,
        cb: &MetalBuffer,
        sb: &MetalBuffer,
        _: &mut VerificationStatus,
    ) -> Result<()> {
        self.project_pair(
            ProjectionOrder::Decode,
            output,
            None,
            input,
            [ca, sa],
            [cb, sb],
        )
    }
}

// Causal attention always reduces the visible prefix in order. Both convolution
// kernels accumulate ascending taps, including the current tap last.
impl DecodeAttentionOps for MetalBackend {}
impl DecodeConvOps for MetalBackend {}
impl DecodeBatchOps for MetalBackend {}

/// Both operands share rotary dimensions; reject the complete fused operation
/// before it creates scratch or records any command.
pub(crate) fn validate_qk_rotary(
    query: PackedHeadSpec,
    key: PackedHeadSpec,
    theta: f32,
) -> Result<RotarySpec> {
    if query.head_dim() != key.head_dim() {
        return Err(ExecutorError::InvalidShape(
            "Metal query/key head dimensions differ",
        ));
    }
    RotarySpec::new(key, theta)
}

// Leave room for the shader's final uint column += 256, including tail lanes.
fn cooperative_rms_width(width: u64) -> bool {
    (256..=u64::from(u32::MAX - 255)).contains(&width)
}

#[cfg(test)]
mod tests {
    #[cfg(target_os = "macos")]
    mod verification {
        use super::super::*;
        use minifield_engine_api::{CompletionPoll, InferenceCompletion, ResourceLimits};
        use std::time::{Duration, Instant};

        fn device() -> Result<MetalBackend> {
            MetalBackend::new(
                1,
                ResourceLimits {
                    max_allocation_bytes: 1 << 20,
                    max_total_bytes: 32 << 20,
                    max_pending_operations: 64,
                },
            )
        }

        fn bits(b: &MetalBackend, output: &MetalBuffer) -> Result<Vec<u32>> {
            let mut read = b.read_f32_async(output)?;
            let start = Instant::now();
            loop {
                match read.poll_step() {
                    CompletionPoll::Ready(result) => {
                        return Ok(result?.into_iter().map(f32::to_bits).collect());
                    }
                    CompletionPoll::Pending => {
                        assert!(start.elapsed() < Duration::from_secs(20));
                        std::thread::yield_now();
                    }
                }
            }
        }

        #[test]
        #[ignore = "requires native Metal"]
        fn dense_order_is_scoped_to_verification() -> Result<()> {
            for (width, expected) in [(64_u16, "dense_linear_gemv"), (65, "dense_linear")] {
                let mut b = device()?;
                let data: Vec<_> = (0..9 * width).map(|i| f32::from(i % 17) - 8.25).collect();
                let shape = Shape::new(&[9, u64::from(width)])?;
                let x = b.upload_f32(shape, &data)?;
                let weights = b.upload_f32(shape, &data)?;
                let mut out = b.allocate_f32(Shape::new(&[9, 9])?)?;
                b.verify_linear(&mut out, &x, &weights, &mut VerificationStatus::default())?;
                assert_eq!(b.dispatch_counts(), [(expected, 1)].into());
                let actual = bits(&b, &out)?;
                b.linear(&mut out, &x, &weights)?;
                assert_eq!(b.dispatch_counts()["dense_linear_mma"], 1);
                let mut row = b.allocate_f32(Shape::new(&[1, 9])?)?;
                for (input, result) in data
                    .chunks_exact(usize::from(width))
                    .zip(actual.chunks_exact(9))
                {
                    let one = b.upload_f32(Shape::new(&[1, u64::from(width)])?, input)?;
                    b.linear(&mut row, &one, &weights)?;
                    assert_eq!(bits(&b, &row)?, result);
                }
            }
            Ok(())
        }

        #[test]
        #[ignore = "requires native Metal"]
        fn mixed_pair_uses_one_decode_grid_and_rejects_wrong_rows() -> Result<()> {
            let mut b = device()?;
            let data: Vec<_> = (0_u16..8 * 128)
                .map(|i| f32::from(i % 29) - 15.125)
                .collect();
            let x = b.upload_f32(Shape::new(&[8, 128])?, &data)?;
            let codes = b.upload_u8_classified(
                Shape::new(&[33, 32])?,
                &[0x92; 33 * 32],
                AllocationClass::Weight,
            )?;
            let other = b.upload_u8_classified(
                Shape::new(&[33, 64])?,
                &[0xa1; 33 * 64],
                AllocationClass::Weight,
            )?;
            let scales = b.upload_f32(Shape::new(&[33, 1])?, &[0.0123; 33])?;
            let mut out = b.allocate_f32(Shape::new(&[8, 33])?)?;
            let mut row = b.allocate_f32(Shape::new(&[1, 33])?)?;
            let mut status = VerificationStatus::default();
            assert!(
                b.verify_packed_swiglu_pair(
                    &mut row,
                    &x,
                    &codes,
                    &scales,
                    &other,
                    &scales,
                    &mut status
                )
                .is_err()
            );
            b.verify_packed_swiglu_pair(
                &mut out,
                &x,
                &codes,
                &scales,
                &other,
                &scales,
                &mut status,
            )?;
            assert_eq!(b.dispatch_counts(), [("packed_pair_gemv", 1)].into());
            let actual = bits(&b, &out)?;
            b.packed_swiglu_pair(&mut out, &x, &codes, &scales, &other, &scales)?;
            assert_eq!(b.dispatch_counts()["packed_pair_mma"], 1);
            for (input, result) in data.chunks_exact(128).zip(actual.chunks_exact(33)) {
                let one = b.upload_f32(Shape::new(&[1, 128])?, input)?;
                b.packed_swiglu_pair(&mut row, &one, &codes, &scales, &other, &scales)?;
                assert_eq!(bits(&b, &row)?, result);
            }
            Ok(())
        }
    }
    #[test]
    fn cooperative_rms_width_leaves_room_for_the_final_stride() {
        for width in [256, 257, 1024, 4_294_967_040] {
            assert!(super::cooperative_rms_width(width));
        }
        for width in [0, 255, 4_294_967_041, u64::from(u32::MAX), u64::MAX] {
            assert!(!super::cooperative_rms_width(width));
        }
    }
}
