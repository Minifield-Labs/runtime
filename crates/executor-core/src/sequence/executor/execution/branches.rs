//! Residual branches shared by complete acoustic encoders and conditioned decoders.

use super::{
    Branches, ExecutorError, GqaSpec, InferenceOps, Mode, ModelWeightRole, PackedHeadSpec, Rc,
    Recorder, Result, Role, Shape, compute, dispatch, layer_role, overwrite_cache, shape,
};

impl<B: InferenceOps> Recorder<'_, B> {
    pub(super) fn first_norm(&self, index: usize) -> ModelWeightRole {
        let role = match self.weights.branches {
            Branches::Expanded { .. } => Role::LeadingNorm,
            _ => Role::OperatorNorm,
        };
        layer_role(index, role)
    }

    pub(super) fn bias(
        &mut self,
        input: usize,
        extent: Shape,
        index: usize,
        role: Role,
    ) -> Result<usize> {
        if !matches!(
            self.weights.branches,
            Branches::Expanded { .. } | Branches::Append
        ) {
            return Ok(input);
        }
        let bias = self.weights.buffer_for(layer_role(index, role))?;
        let result = compute(self.backend, self.scratch, extent, |b, out, s| {
            b.add_bias(out, s.buffer(input)?, bias)
        })?;
        self.scratch.release(input)?;
        Ok(result)
    }

    pub(super) fn scaled_residual_norm(
        &mut self,
        operands: [usize; 2],
        extent: Shape,
        scale: f32,
        next: ModelWeightRole,
        epsilon: f32,
    ) -> Result<(usize, usize)> {
        let [residual, branch] = operands;
        let sum = compute(self.backend, self.scratch, extent, |b, out, s| {
            b.scaled_add(out, s.buffer(residual)?, s.buffer(branch)?, scale)
        })?;
        self.scratch.release(residual)?;
        self.scratch.release(branch)?;
        Ok((sum, self.normalize(sum, extent, next, epsilon)?))
    }

    pub(super) fn depthwise(&mut self, index: usize, input: usize, epsilon: f32) -> Result<usize> {
        let h = u64::from(self.weights.config().hidden_size);
        let extent = shape(self.rows, h)?;
        let wide = shape(self.rows, h * 2)?;
        let projected = self.project(input, wide, layer_role(index, Role::ConvInProjection))?;
        let gated = self.bias(projected, wide, index, Role::ConvInBias)?;
        let Mode::Complete { segments, ops } = &self.mode else {
            return Err(ExecutorError::Unsupported(
                "GLU convolution requires complete segments",
            ));
        };
        let kernel = self
            .weights
            .buffer_for(layer_role(index, Role::ConvKernel))?;
        let params = self
            .weights
            .buffer_for(layer_role(index, Role::ConvParameters))?;
        let activated = compute(self.backend, self.scratch, extent, |b, out, s| {
            (ops.depthwise)(b, out, s.buffer(gated)?, kernel, params, segments, epsilon)
        })?;
        self.scratch.release(gated)?;
        let output = self.project(
            activated,
            extent,
            layer_role(index, Role::ConvOutProjection),
        )?;
        self.scratch.release(activated)?;
        self.bias(output, extent, index, Role::ConvOutBias)
    }

    /// Upload and project the complete source once. The slot remains live through
    /// every layer slice of the first prompt. Later appends use only cached K/V.
    pub(in crate::sequence::executor) fn prepare_memory(&mut self, source: &[f32]) -> Result<()> {
        let Branches::Cross { source_width, .. } = self.weights.branches else {
            return Err(ExecutorError::InvalidArgument("unexpected source memory"));
        };
        let rows = (source.len() / source_width as usize) as u64;
        if rows == 0
            || !source.len().is_multiple_of(source_width as usize)
            || self
                .context
                .is_none_or(|c| rows > c.limits.max_logical_tokens)
        {
            return Err(ExecutorError::InvalidShape("invalid source rows"));
        }
        let input =
            self.scratch
                .upload(self.backend, shape(rows, u64::from(source_width))?, source)?;
        let extent = shape(rows, u64::from(self.weights.config().hidden_size))?;
        let projected = self.project(input, extent, ModelWeightRole::MemoryProjection)?;
        self.scratch.release(input)?;
        self.scratch.memory = Some((projected, rows));
        Ok(())
    }

    fn cache_memory(&mut self, index: usize, heads: PackedHeadSpec) -> Result<()> {
        let Some((source, rows)) = self.scratch.memory else {
            return Ok(());
        };
        let extent = shape(rows, heads.packed_width()?)?;
        let raw = self.project(source, extent, layer_role(index, Role::CrossKey))?;
        let Mode::Causal { memory, .. } = &mut self.mode else {
            return Err(ExecutorError::InvalidArgument(
                "memory requires causal decoding",
            ));
        };
        if memory.len() != index {
            return Err(ExecutorError::InvalidArgument(
                "source memory already initialized",
            ));
        }
        // Install both buffers in the staged prefix before recording any writes.
        // Cancellation and recording errors retire them with the self-attention cache.
        memory
            .try_reserve(1)
            .map_err(|_| ExecutorError::ResourceLimit("source memory layers"))?;
        memory.push([
            Rc::new(overwrite_cache(self.backend, extent)?),
            Rc::new(overwrite_cache(self.backend, extent)?),
        ]);
        let [key, value] = &mut memory[index];
        let key =
            Rc::get_mut(key).ok_or(ExecutorError::BackendFailure("shared key destination"))?;
        let value =
            Rc::get_mut(value).ok_or(ExecutorError::BackendFailure("shared value destination"))?;
        self.backend.head_rms_norm(
            &mut key.buffer,
            self.scratch.buffer(raw)?,
            self.weights
                .buffer_for(layer_role(index, Role::CrossKeyNorm))?,
            heads,
            self.weights.config().block_norm_epsilon,
        )?;
        self.scratch.release(raw)?;
        self.backend.linear(
            &mut value.buffer,
            self.scratch.buffer(source)?,
            self.weights
                .buffer_for(layer_role(index, Role::CrossValue))?,
        )
    }

    pub(super) fn cross_attention(
        &mut self,
        index: usize,
        input: usize,
        kv_heads: u32,
    ) -> Result<usize> {
        let c = self.weights.config();
        let spec = GqaSpec::new(c.attention_heads, kv_heads, c.head_dim)?;
        let extent = shape(self.rows, spec.query_heads().packed_width()?)?;
        if matches!(self.mode, Mode::Causal { .. }) {
            self.cache_memory(index, spec.key_value_heads())?;
        }
        let raw = self.project(input, extent, layer_role(index, Role::CrossQuery))?;
        let gain = self
            .weights
            .buffer_for(layer_role(index, Role::CrossQueryNorm))?;
        let query = compute(self.backend, self.scratch, extent, |b, out, s| {
            dispatch!(
                self.verification,
                b,
                head_rms_norm,
                out,
                s.buffer(raw)?,
                gain,
                spec.query_heads(),
                c.block_norm_epsilon,
            )
        })?;
        self.scratch.release(raw)?;
        let attended = if matches!(self.mode, Mode::BatchedCausal { .. }) {
            let width = spec.query_heads().packed_width()?;
            self.mix_rows(width, |b, s, state, row, ops| {
                let [key, value] = &state.memory[index];
                let input = super::batch::slice(b, s, query, row, width)?;
                let output = compute(b, s, shape(1, width)?, |b, out, s| {
                    (ops.cross_gqa)(
                        b,
                        out,
                        s.buffer(input)?,
                        &key.buffer,
                        &value.buffer,
                        spec,
                        ops.status,
                    )
                })?;
                s.release(input)?;
                Ok(output)
            })?
        } else {
            let Mode::Causal { memory, .. } = &self.mode else {
                return Err(ExecutorError::InvalidArgument(
                    "cross attention requires causal decoding",
                ));
            };
            let [key, value] = memory
                .get(index)
                .ok_or(ExecutorError::InvalidArgument("missing source memory"))?;
            compute(self.backend, self.scratch, extent, |b, out, s| {
                b.cross_gqa(out, s.buffer(query)?, &key.buffer, &value.buffer, spec)
            })?
        };
        self.scratch.release(query)?;
        let projected = self.project(
            attended,
            shape(self.rows, u64::from(c.hidden_size))?,
            layer_role(index, Role::CrossOutput),
        )?;
        self.scratch.release(attended)?;
        Ok(projected)
    }
}
