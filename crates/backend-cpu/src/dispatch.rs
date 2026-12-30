// Portable inference contract forwarding.

use super::{CpuBackend, CpuBuffer, CpuCompletion, CpuFenceRetirement};
use minifield_engine_api::{
    AllocationClass, BackendCapabilities, BackendIdentity, BackendLease, BankRef,
    CenteredSpectrumSpec, Conv2dStride2Spec, DecodeAttentionOps, DecodeBatchOps, DecodeConvOps,
    DecodeDenseOps, DecodePackedOps, DeltaSpec, DeltaStep, ExecutorError, FenceRetirement,
    FilterStep, GatedShortConvSpec, GqaSpec, HarmonicSource, HarmonicSpec, IndexedRows,
    InferenceOps, PackedHeadSpec, PreciseTemporal, RectCopy2d, RelativeAttention, ResourceReport,
    Result, RotarySpec, RouterSpec, Routes, RoutesMut, RowModulation, Shape, SignalActivation,
    TemporalWindowSpec, TokenId, TokenIds, VerificationStatus,
};
use std::rc::Rc;

impl InferenceOps for CpuBackend {
    type Buffer = CpuBuffer;
    type Fence = CpuCompletion<()>;
    type Readback = CpuCompletion<Vec<f32>>;
    type FenceRetirement = CpuFenceRetirement;

    fn kv_ops(&self) -> Option<&dyn minifield_engine_api::KvOps<Self::Buffer>> {
        Some(self)
    }

    fn identity(&self) -> BackendIdentity {
        CpuBackend::identity(self)
    }

    fn lease(&self) -> BackendLease {
        CpuBackend::lease(self)
    }

    fn fence_retirement(&self) -> Rc<Self::FenceRetirement> {
        Rc::clone(&self.retirement)
    }

    fn poll_retired_fences(&self) -> Result<()> {
        self.retirement.poll_retired();
        Ok(())
    }

    fn capabilities(&self) -> BackendCapabilities {
        CpuBackend::capabilities(self)
    }

    fn resource_report(&self) -> ResourceReport {
        CpuBackend::resource_report(self)
    }

    fn peak_accounted_bytes(&self) -> Result<u64> {
        Ok(CpuBackend::peak_accounted_bytes(self))
    }

    fn advance_generation(&mut self) -> Result<()> {
        CpuBackend::advance_generation(self)
    }

    fn allocate_f32_classified(
        &mut self,
        shape: Shape,
        class: AllocationClass,
    ) -> Result<Self::Buffer> {
        CpuBackend::allocate_f32_classified(self, shape, class)
    }

    fn allocate_u8_classified(
        &mut self,
        shape: Shape,
        class: AllocationClass,
    ) -> Result<Self::Buffer> {
        CpuBackend::allocate_u8_classified(self, shape, class)
    }

    fn upload_f32_classified(
        &mut self,
        shape: Shape,
        values: &[f32],
        class: AllocationClass,
    ) -> Result<Self::Buffer> {
        CpuBackend::upload_f32_classified(self, shape, values, class)
    }

    fn upload_u8_classified(
        &mut self,
        shape: Shape,
        bytes: &[u8],
        class: AllocationClass,
    ) -> Result<Self::Buffer> {
        CpuBackend::upload_u8_classified(self, shape, bytes, class)
    }

    fn fence(&self) -> Result<Self::Fence> {
        CpuBackend::fence(self)
    }

    fn read_f32_async(&self, buffer: &Self::Buffer) -> Result<Self::Readback> {
        CpuBackend::read_f32_async(self, buffer)
    }

    fn copy(&self, output: &mut Self::Buffer, input: &Self::Buffer) -> Result<()> {
        CpuBackend::copy(self, output, input)
    }

    fn copy_f32_span(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        source_offset: u64,
        elements: u64,
    ) -> Result<()> {
        super::dense::copy_f32_span(self, output, input, source_offset, elements)
    }

    fn copy_rect_2d(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        rectangle: RectCopy2d,
    ) -> Result<()> {
        CpuBackend::copy_rect_2d(self, output, input, rectangle)
    }

    fn gather_rows(
        &self,
        output: &mut Self::Buffer,
        table: &Self::Buffer,
        ids: TokenIds<'_, Self>,
    ) -> Result<()> {
        CpuBackend::gather_rows(self, output, table, ids)
    }

    fn gather_columns(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        columns: &[TokenId],
    ) -> Result<()> {
        CpuBackend::gather_columns(self, output, input, columns)
    }

    fn packed_gather_rows(
        &self,
        output: &mut Self::Buffer,
        codes: &Self::Buffer,
        scales: &Self::Buffer,
        ids: TokenIds<'_, Self>,
    ) -> Result<()> {
        CpuBackend::packed_gather_rows(self, output, codes, scales, ids)
    }

    fn argmax(&self, output: &mut Self::Buffer, input: &Self::Buffer) -> Result<()> {
        CpuBackend::argmax(self, output, input)
    }

    fn argmax_masked(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        mask: &[u64],
    ) -> Result<()> {
        CpuBackend::argmax_masked(self, output, input, mask)
    }

    fn packed_linear(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        codes: &Self::Buffer,
        scales: &Self::Buffer,
    ) -> Result<()> {
        CpuBackend::packed_linear(self, output, input, codes, scales)
    }

    fn add(
        &self,
        output: &mut Self::Buffer,
        left: &Self::Buffer,
        right: &Self::Buffer,
    ) -> Result<()> {
        CpuBackend::add(self, output, left, right)
    }

    fn scaled_add(
        &self,
        output: &mut CpuBuffer,
        left: &CpuBuffer,
        right: &CpuBuffer,
        scale: f32,
    ) -> Result<()> {
        if !scale.is_finite() {
            return Err(ExecutorError::InvalidArgument("non-finite residual scale"));
        }
        self.elementwise(
            output,
            left,
            right,
            minifield_engine_api::OperationKind::ScaledAdd,
            |a, b| a + b * scale,
            &mut RowErrors::eager(),
        )
    }

    fn cross_gqa_workspace(&self, rows: u64, memory: u64, spec: GqaSpec) -> Result<u64> {
        // complete_attention stages the output and one reusable score row.
        rows.checked_mul(spec.query_heads().packed_width()?)
            .and_then(|output| output.checked_add(memory))
            .ok_or(ExecutorError::Overflow("encoder GQA staging elements"))
    }

    fn cross_gqa(
        &self,
        output: &mut CpuBuffer,
        query: &CpuBuffer,
        key: &CpuBuffer,
        value: &CpuBuffer,
        spec: GqaSpec,
    ) -> Result<()> {
        self.complete_attention(
            output,
            query,
            key,
            value,
            None,
            spec,
            &mut RowErrors::eager(),
        )
    }

    fn multiply(
        &self,
        output: &mut Self::Buffer,
        left: &Self::Buffer,
        right: &Self::Buffer,
    ) -> Result<()> {
        CpuBackend::multiply(self, output, left, right)
    }

    fn linear(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        weight: &Self::Buffer,
    ) -> Result<()> {
        CpuBackend::linear(self, output, input, weight)
    }

    fn row_rms_norm(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        epsilon: f32,
    ) -> Result<()> {
        CpuBackend::row_rms_norm(self, output, input, weight, epsilon)
    }

    fn head_rms_norm(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        heads: PackedHeadSpec,
        epsilon: f32,
    ) -> Result<()> {
        CpuBackend::head_rms_norm(self, output, input, weight, heads, epsilon)
    }

    fn split_half_rotary(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        positions: &[u64],
        spec: RotarySpec,
    ) -> Result<()> {
        CpuBackend::split_half_rotary(self, output, input, positions, spec)
    }

    fn prefix_rotary(
        &self,
        out: &mut Self::Buffer,
        input: &Self::Buffer,
        positions: &[u64],
        spec: RotarySpec,
    ) -> Result<()> {
        CpuBackend::prefix_rotary(self, out, input, positions, spec)
    }

    fn causal_depthwise_silu(
        &self,
        out: &mut Self::Buffer,
        op: FilterStep<'_, Self::Buffer>,
    ) -> Result<()> {
        super::delta::filter(self, out, op)
    }

    fn gated_delta(
        &self,
        out: &mut Self::Buffer,
        op: DeltaStep<'_, Self::Buffer>,
        spec: DeltaSpec,
    ) -> Result<()> {
        super::delta::update(self, out, op, spec)
    }

    fn softmax_topk(
        &self,
        dst: RoutesMut<'_, Self::Buffer>,
        logits: &Self::Buffer,
        spec: RouterSpec,
    ) -> Result<()> {
        super::routing::softmax_topk(self, dst, logits, spec)
    }

    fn indexed_linear(
        &self,
        out: &mut Self::Buffer,
        x: &Self::Buffer,
        routes: Routes<'_, Self::Buffer>,
        bank: BankRef<'_, Self::Buffer>,
        rows: IndexedRows,
        spec: RouterSpec,
    ) -> Result<()> {
        super::routing::indexed_linear(self, out, x, routes, &bank, rows, spec)
    }

    fn weighted_rows(
        &self,
        out: &mut Self::Buffer,
        values: &Self::Buffer,
        probs: &Self::Buffer,
        fault: &mut Self::Buffer,
    ) -> Result<()> {
        super::routing::weighted_rows(self, out, values, probs, fault)
    }

    fn relative_attention(
        &self,
        output: &mut Self::Buffer,
        input: RelativeAttention<'_, Self::Buffer>,
    ) -> Result<()> {
        super::attention_convolution::relative_attention(self, output, &input)
    }

    fn causal_gqa(
        &self,
        output: &mut Self::Buffer,
        query: &Self::Buffer,
        key: &Self::Buffer,
        value: &Self::Buffer,
        key_cache: &mut Self::Buffer,
        value_cache: &mut Self::Buffer,
        cache_len: &mut u64,
        spec: GqaSpec,
    ) -> Result<()> {
        CpuBackend::causal_gqa(
            self,
            output,
            query,
            key,
            value,
            key_cache,
            value_cache,
            cache_len,
            spec,
        )
    }

    fn gated_short_convolution(
        &self,
        output: &mut Self::Buffer,
        projection: &Self::Buffer,
        kernel: &Self::Buffer,
        history: &mut Self::Buffer,
        spec: GatedShortConvSpec,
    ) -> Result<()> {
        CpuBackend::gated_short_convolution(self, output, projection, kernel, history, spec)
    }

    fn swiglu(
        &self,
        output: &mut Self::Buffer,
        gate: &Self::Buffer,
        up: &Self::Buffer,
    ) -> Result<()> {
        CpuBackend::swiglu(self, output, gate, up)
    }

    fn packed_linear_pair(
        &self,
        out_a: &mut Self::Buffer,
        out_b: &mut Self::Buffer,
        input: &Self::Buffer,
        codes_a: &Self::Buffer,
        scales_a: &Self::Buffer,
        codes_b: &Self::Buffer,
        scales_b: &Self::Buffer,
    ) -> Result<()> {
        CpuBackend::packed_linear_pair(
            self, out_a, out_b, input, codes_a, scales_a, codes_b, scales_b,
        )
    }

    fn packed_swiglu_linear(
        &self,
        output: &mut Self::Buffer,
        gate: &Self::Buffer,
        up: &Self::Buffer,
        codes: &Self::Buffer,
        scales: &Self::Buffer,
    ) -> Result<()> {
        CpuBackend::packed_swiglu_linear(self, output, gate, up, codes, scales)
    }

    fn packed_swiglu_pair(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        codes_a: &Self::Buffer,
        scales_a: &Self::Buffer,
        codes_b: &Self::Buffer,
        scales_b: &Self::Buffer,
    ) -> Result<()> {
        CpuBackend::packed_swiglu_pair(self, output, input, codes_a, scales_a, codes_b, scales_b)
    }

    fn add_row_rms_norm(
        &self,
        sum: &mut Self::Buffer,
        normed: &mut Self::Buffer,
        left: &Self::Buffer,
        right: &Self::Buffer,
        weight: &Self::Buffer,
        epsilon: f32,
    ) -> Result<()> {
        CpuBackend::add_row_rms_norm(self, sum, normed, left, right, weight, epsilon)
    }

    fn qk_norm_rope(
        &self,
        query_out: &mut Self::Buffer,
        key_out: &mut Self::Buffer,
        query: &Self::Buffer,
        key: &Self::Buffer,
        query_weight: &Self::Buffer,
        key_weight: &Self::Buffer,
        positions: &[u64],
        rope: RotarySpec,
        key_value_heads: PackedHeadSpec,
        epsilon: f32,
    ) -> Result<()> {
        CpuBackend::qk_norm_rope(
            self,
            query_out,
            key_out,
            query,
            key,
            query_weight,
            key_weight,
            positions,
            rope,
            key_value_heads,
            epsilon,
        )
    }

    fn rms_norm_add(
        &self,
        output: &mut Self::Buffer,
        residual: &Self::Buffer,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        epsilon: f32,
    ) -> Result<()> {
        CpuBackend::rms_norm_add(self, output, residual, input, weight, epsilon)
    }

    fn sigmoid_gate_heads(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        gate: &Self::Buffer,
        heads: PackedHeadSpec,
    ) -> Result<()> {
        CpuBackend::sigmoid_gate_heads(self, output, input, gate, heads)
    }

    fn layer_norm(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        bias: &Self::Buffer,
        epsilon: f32,
    ) -> Result<()> {
        CpuBackend::layer_norm(self, output, input, weight, bias, epsilon)
    }

    fn add_bias(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        bias: &Self::Buffer,
    ) -> Result<()> {
        CpuBackend::add_bias(self, output, input, bias)
    }

    fn temporal_windows(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        spec: TemporalWindowSpec,
        first_row: u64,
    ) -> Result<()> {
        super::attention_convolution::temporal_windows(self, output, input, spec, first_row)
    }

    fn relu(&self, output: &mut Self::Buffer, input: &Self::Buffer) -> Result<()> {
        super::dense::relu(self, output, input)
    }

    fn mean_pool_rows(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        width: u64,
    ) -> Result<()> {
        super::dense::mean_pool_rows(self, output, input, width)
    }

    fn prefix_min_rows(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        rows: u64,
    ) -> Result<()> {
        super::signal::prefix_min_rows(self, output, input, rows)
    }

    fn precise_temporal(
        &self,
        output: &mut Self::Buffer,
        step: PreciseTemporal<'_, Self::Buffer>,
    ) -> Result<()> {
        super::precise::precise_temporal(self, output, &step)
    }

    fn harmonic_source(
        &self,
        output: &mut Self::Buffer,
        source: HarmonicSource<'_, Self::Buffer>,
        spec: HarmonicSpec,
    ) -> Result<()> {
        super::precise::harmonic_source(self, output, source, spec)
    }

    fn centered_spectrum(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        plan: &Self::Buffer,
        spec: CenteredSpectrumSpec,
    ) -> Result<()> {
        super::spectrum::centered_spectrum(self, output, input, plan, spec)
    }

    fn centered_waveform(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        plan: &Self::Buffer,
        spec: CenteredSpectrumSpec,
        magnitude_limit: f32,
    ) -> Result<()> {
        super::spectrum::centered_waveform(self, output, input, plan, spec, magnitude_limit)
    }

    fn signal_rows(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        activation: SignalActivation<'_, Self::Buffer>,
    ) -> Result<()> {
        super::signal::signal_rows(self, output, input, &activation)
    }

    fn normalize_rows(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        epsilon: f32,
    ) -> Result<()> {
        super::signal::normalize_rows(self, output, input, epsilon)
    }

    fn modulate_rows(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        mode: RowModulation<'_, Self::Buffer>,
    ) -> Result<()> {
        super::signal::modulate_rows(self, output, input, &mode)
    }

    fn gelu(&self, output: &mut Self::Buffer, input: &Self::Buffer) -> Result<()> {
        CpuBackend::gelu(self, output, input)
    }

    fn silu(&self, output: &mut Self::Buffer, input: &Self::Buffer) -> Result<()> {
        CpuBackend::silu(self, output, input)
    }

    fn conv2d_3x3_stride2(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        bias: &Self::Buffer,
        spec: Conv2dStride2Spec,
    ) -> Result<()> {
        CpuBackend::conv2d_3x3_stride2(self, output, input, weight, bias, spec)
    }
}

// Ordinary operations fail eagerly. Only verification may continue with finite
// scratch after an arithmetic fault, and only for its own unpublished batch.
pub(super) struct RowErrors<'a>(Option<&'a mut VerificationStatus>);

impl RowErrors<'_> {
    pub(super) fn eager() -> Self {
        Self(None)
    }

    pub(super) fn qualified(status: &mut VerificationStatus) -> RowErrors<'_> {
        RowErrors(Some(status))
    }

    #[cold]
    pub(super) fn reject(&mut self, row: usize, reason: &'static str) -> Result<()> {
        self.reject_error(row, ExecutorError::BackendFailure(reason))
    }

    #[cold]
    pub(super) fn reject_error(&mut self, row: usize, error: ExecutorError) -> Result<()> {
        if let Some(status) = &mut self.0 {
            status.record(row, error)
        } else {
            Err(error)
        }
    }

    #[cold]
    pub(super) fn reject_element(
        &mut self,
        buffer: &CpuBuffer,
        index: usize,
        reason: &'static str,
    ) -> Result<()> {
        // Elementwise ops also accept non-matrix layouts outside verification.
        if self.0.is_none() {
            return Err(ExecutorError::BackendFailure(reason));
        }
        let tokens = usize::try_from(buffer.descriptor.layout.shape().dim(0)?)
            .map_err(|_| ExecutorError::Overflow("elementwise row count exceeds usize"))?;
        self.reject(index / (buffer.values.len() / tokens), reason)
    }
}

impl DecodeDenseOps for CpuBackend {
    fn verify_linear(
        &self,
        output: &mut CpuBuffer,
        input: &CpuBuffer,
        weight: &CpuBuffer,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.linear_with_errors(output, input, weight, &mut RowErrors(Some(status)))
    }
}

impl DecodePackedOps for CpuBackend {
    fn verify_packed_linear(
        &self,
        output: &mut CpuBuffer,
        input: &CpuBuffer,
        codes: &CpuBuffer,
        scales: &CpuBuffer,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.packed_linear_with_errors(output, input, codes, scales, &mut RowErrors(Some(status)))
    }

    fn verify_packed_linear_pair(
        &self,
        out_a: &mut CpuBuffer,
        out_b: &mut CpuBuffer,
        input: &CpuBuffer,
        codes_a: &CpuBuffer,
        scales_a: &CpuBuffer,
        codes_b: &CpuBuffer,
        scales_b: &CpuBuffer,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.packed_linear_pair_with_errors(
            out_a,
            out_b,
            input,
            codes_a,
            scales_a,
            codes_b,
            scales_b,
            &mut RowErrors(Some(status)),
        )
    }

    fn verify_packed_swiglu_linear(
        &self,
        output: &mut CpuBuffer,
        gate: &CpuBuffer,
        up: &CpuBuffer,
        codes: &CpuBuffer,
        scales: &CpuBuffer,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.packed_swiglu_linear_with_errors(
            output,
            gate,
            up,
            codes,
            scales,
            &mut RowErrors(Some(status)),
        )
    }

    fn verify_packed_swiglu_pair(
        &self,
        output: &mut CpuBuffer,
        input: &CpuBuffer,
        codes_a: &CpuBuffer,
        scales_a: &CpuBuffer,
        codes_b: &CpuBuffer,
        scales_b: &CpuBuffer,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.packed_swiglu_pair_with_errors(
            output,
            input,
            codes_a,
            scales_a,
            codes_b,
            scales_b,
            &mut RowErrors(Some(status)),
        )
    }
}

impl DecodeAttentionOps for CpuBackend {
    fn verify_cross_gqa(
        &self,
        output: &mut CpuBuffer,
        query: &CpuBuffer,
        key: &CpuBuffer,
        value: &CpuBuffer,
        spec: GqaSpec,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.complete_attention(
            output,
            query,
            key,
            value,
            None,
            spec,
            &mut RowErrors(Some(status)),
        )
    }

    fn verify_causal_gqa(
        &self,
        output: &mut CpuBuffer,
        query: &CpuBuffer,
        key: &CpuBuffer,
        value: &CpuBuffer,
        key_cache: &mut CpuBuffer,
        value_cache: &mut CpuBuffer,
        cache_len: &mut u64,
        spec: GqaSpec,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.causal_gqa_with_errors(
            output,
            query,
            key,
            value,
            key_cache,
            value_cache,
            cache_len,
            spec,
            &mut RowErrors(Some(status)),
        )
    }
}

impl DecodeConvOps for CpuBackend {
    fn verify_gated_short_convolution(
        &self,
        output: &mut CpuBuffer,
        projection: &CpuBuffer,
        kernel: &CpuBuffer,
        history: &mut CpuBuffer,
        spec: GatedShortConvSpec,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.gated_short_convolution_with_errors(
            output,
            projection,
            kernel,
            history,
            spec,
            &mut RowErrors(Some(status)),
        )
    }
}

impl DecodeBatchOps for CpuBackend {
    fn verify_add(
        &self,
        output: &mut CpuBuffer,
        left: &CpuBuffer,
        right: &CpuBuffer,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.add_with_errors(output, left, right, &mut RowErrors(Some(status)))
    }

    fn verify_multiply(
        &self,
        output: &mut CpuBuffer,
        left: &CpuBuffer,
        right: &CpuBuffer,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.multiply_with_errors(output, left, right, &mut RowErrors(Some(status)))
    }

    fn verify_swiglu(
        &self,
        output: &mut CpuBuffer,
        gate: &CpuBuffer,
        up: &CpuBuffer,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.swiglu_with_errors(output, gate, up, &mut RowErrors(Some(status)))
    }

    fn verify_row_rms_norm(
        &self,
        output: &mut CpuBuffer,
        input: &CpuBuffer,
        weight: &CpuBuffer,
        epsilon: f32,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.row_rms_norm_with_errors(output, input, weight, epsilon, &mut RowErrors(Some(status)))
    }

    fn verify_add_row_rms_norm(
        &self,
        sum: &mut CpuBuffer,
        normed: &mut CpuBuffer,
        left: &CpuBuffer,
        right: &CpuBuffer,
        weight: &CpuBuffer,
        epsilon: f32,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.add_row_rms_norm_with_errors(
            sum,
            normed,
            left,
            right,
            weight,
            epsilon,
            &mut RowErrors(Some(status)),
        )
    }

    fn verify_qk_norm_rope(
        &self,
        query_out: &mut CpuBuffer,
        key_out: &mut CpuBuffer,
        query: &CpuBuffer,
        key: &CpuBuffer,
        query_weight: &CpuBuffer,
        key_weight: &CpuBuffer,
        positions: &[u64],
        rope: RotarySpec,
        key_value_heads: PackedHeadSpec,
        epsilon: f32,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.qk_norm_rope_with_errors(
            query_out,
            key_out,
            query,
            key,
            query_weight,
            key_weight,
            positions,
            rope,
            key_value_heads,
            epsilon,
            &mut RowErrors(Some(status)),
        )
    }

    fn verify_head_rms_norm(
        &self,
        output: &mut CpuBuffer,
        input: &CpuBuffer,
        weight: &CpuBuffer,
        heads: PackedHeadSpec,
        epsilon: f32,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.head_rms_norm_with_errors(
            output,
            input,
            weight,
            heads,
            epsilon,
            &mut RowErrors(Some(status)),
        )
    }

    fn verify_split_half_rotary(
        &self,
        output: &mut CpuBuffer,
        input: &CpuBuffer,
        positions: &[u64],
        spec: RotarySpec,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.rotary_with_errors::<false>(
            output,
            input,
            positions,
            spec,
            &mut RowErrors(Some(status)),
        )
    }

    fn verify_rms_norm_add(
        &self,
        output: &mut CpuBuffer,
        residual: &CpuBuffer,
        input: &CpuBuffer,
        weight: &CpuBuffer,
        epsilon: f32,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.rms_norm_add_with_errors(
            output,
            residual,
            input,
            weight,
            epsilon,
            &mut RowErrors(Some(status)),
        )
    }

    fn verify_sigmoid_gate_heads(
        &self,
        output: &mut CpuBuffer,
        input: &CpuBuffer,
        gate: &CpuBuffer,
        heads: PackedHeadSpec,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.sigmoid_gate_heads_with_errors(
            output,
            input,
            gate,
            heads,
            &mut RowErrors(Some(status)),
        )
    }
}
