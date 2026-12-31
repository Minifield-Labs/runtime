// Attention and gated short convolution operations.

use super::{CpuBackend, CpuBuffer, dispatch::RowErrors};
use minifield_engine_api::{
    Conv2dStride2Spec, ExecutorError, GatedShortConvSpec, GqaSpec, OperationKind,
    RelativeAttention, Result, Shape, TemporalWindowSpec,
};

pub(super) fn temporal_windows(
    cpu: &CpuBackend,
    output: &mut CpuBuffer,
    input: &CpuBuffer,
    spec: TemporalWindowSpec,
    first_row: u64,
) -> Result<()> {
    cpu.check_operation(OperationKind::TemporalWindows)?;
    let shape = input.descriptor.layout.shape();
    let rows = shape.dim(0)?;
    let channels = shape.dim(1)?;
    let available = spec.output_rows(rows)?;
    let columns = spec.output_columns(channels)?;
    let count = output.descriptor.layout.shape().dim(0)?;
    let end = first_row
        .checked_add(count)
        .ok_or(ExecutorError::Overflow("temporal row range overflows"))?;
    if shape.rank() != 2 || end > available {
        return Err(ExecutorError::InvalidShape("invalid temporal window range"));
    }
    cpu.check_unary_output(output, input, Shape::new(&[count, columns])?)?;
    let channels = usize::try_from(channels)
        .map_err(|_| ExecutorError::Overflow("temporal channels exceed usize"))?;
    let columns = usize::try_from(columns)
        .map_err(|_| ExecutorError::Overflow("temporal columns exceed usize"))?;

    // The checked final window bounds every tap within the padded extent.
    for (index, row) in (first_row..end).zip(output.values.chunks_exact_mut(columns)) {
        let start = index * spec.stride;
        for (tap, dst) in (0..spec.kernel).zip(row.chunks_exact_mut(channels)) {
            let position = start + tap * spec.dilation;
            if let Some(offset) = position.checked_sub(spec.pad_left)
                && offset / spec.repeat < rows
            {
                let source = usize::try_from(offset / spec.repeat)
                    .map_err(|_| ExecutorError::Overflow("temporal row exceeds usize"))?
                    * channels;
                dst.copy_from_slice(&input.values[source..source + channels]);
            } else {
                dst.fill(0.0);
            }
        }
    }
    super::storage::check_finite(&output.values)
}

fn attention_scale(head_dim: usize) -> f32 {
    #[expect(clippy::cast_precision_loss, reason = "attention uses an F32 scale")]
    let dim = head_dim as f32;
    1.0 / dim.sqrt()
}

pub(super) fn relative_attention(
    cpu: &CpuBackend,
    output: &mut CpuBuffer,
    input: &RelativeAttention<'_, CpuBuffer>,
) -> Result<()> {
    cpu.check_operation(OperationKind::RelativeAttention)?;
    cpu.check_output_layout(output, input.query.descriptor.layout.shape())?;
    for operand in [
        input.query,
        input.key,
        input.value,
        input.positions,
        input.content_bias,
        input.position_bias,
    ] {
        cpu.check_f32_layout(operand)?;
        if operand.descriptor.allocation == output.descriptor.allocation {
            return Err(ExecutorError::InvalidArgument(
                "relative attention input aliases output",
            ));
        }
    }
    let spec = input.validate_shapes(output, |b| b.descriptor.layout.shape())?;
    let dim = usize::try_from(spec.head_dim)
        .map_err(|_| ExecutorError::Overflow("attention head dimension exceeds usize"))?;
    let width = input.content_bias.len();
    let rows = output.len() / width;
    let scale = attention_scale(dim);

    // Stage only the result for atomic publication. Each head streams all keys
    // with a running softmax maximum and rescales its partial sum as needed.
    let mut staged = cpu.stage_f32(output.len())?;
    staged.resize(output.len(), 0.0);
    for (i, row) in staged.chunks_exact_mut(width).enumerate() {
        // The left-padded shift is relative to the query count, not memory length.
        let start = (rows - 1 - i) * width;
        for (head, dst) in row.chunks_exact_mut(dim).enumerate() {
            let bias = head * dim;
            let query = i * width + bias;
            let mut maximum = f32::NEG_INFINITY;
            let mut denominator = 0.0;
            for key in (bias..input.key.len()).step_by(width) {
                let mut content = 0.0;
                let mut position = 0.0;
                for c in 0..dim {
                    let q = input.query.values[query + c];
                    content +=
                        (q + input.content_bias.values[bias + c]) * input.key.values[key + c];
                    position += (q + input.position_bias.values[bias + c])
                        * input.positions.values[start + key + c];
                }
                let score = (content + position) * scale;
                if !score.is_finite() {
                    return Err(ExecutorError::BackendFailure(
                        "relative attention score is non-finite",
                    ));
                }
                let weight = if score > maximum {
                    let factor = (maximum - score).exp();
                    denominator *= factor;
                    for x in &mut *dst {
                        *x *= factor;
                    }
                    maximum = score;
                    1.0
                } else {
                    (score - maximum).exp()
                };
                denominator += weight;
                for (x, v) in dst.iter_mut().zip(&input.value.values[key..key + dim]) {
                    *x += weight * v;
                }
            }
            for x in dst {
                *x /= denominator;
            }
        }
    }
    super::storage::check_finite(&staged)?;
    output.values = staged;
    Ok(())
}

impl CpuBackend {
    /// Causal grouped-query attention over packed rows and explicit non-repeated KV caches.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn causal_gqa(
        &self,
        output: &mut CpuBuffer,
        query: &CpuBuffer,
        key: &CpuBuffer,
        value: &CpuBuffer,
        key_cache: &mut CpuBuffer,
        value_cache: &mut CpuBuffer,
        cache_len: &mut u64,
        spec: GqaSpec,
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
            &mut RowErrors::eager(),
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn causal_gqa_with_errors(
        &self,
        output: &mut CpuBuffer,
        query: &CpuBuffer,
        key: &CpuBuffer,
        value: &CpuBuffer,
        key_cache: &mut CpuBuffer,
        value_cache: &mut CpuBuffer,
        cache_len: &mut u64,
        spec: GqaSpec,
        errors: &mut RowErrors<'_>,
    ) -> Result<()> {
        self.check_operation(OperationKind::GroupedQueryAttention)?;
        self.check_f32_buffer(query)?;
        self.check_f32_buffer(key)?;
        self.check_f32_buffer(value)?;
        self.check_writable_f32(key_cache)?;
        self.check_writable_f32(value_cache)?;
        if key_cache.descriptor.allocation == value_cache.descriptor.allocation {
            return Err(ExecutorError::InvalidArgument(
                "key and value caches must have distinct storage",
            ));
        }
        let query_shape = query.descriptor.layout.shape();
        let tokens = spec.query_heads().validate_packed(query_shape)?;
        let key_shape = key.descriptor.layout.shape();
        let value_shape = value.descriptor.layout.shape();
        if spec.key_value_heads().validate_packed(key_shape)? != tokens
            || spec.key_value_heads().validate_packed(value_shape)? != tokens
        {
            return Err(ExecutorError::InvalidShape(
                "GQA query, key, and value token counts differ",
            ));
        }
        self.check_output_shape(output, query_shape)?;
        let cache_shape = key_cache.descriptor.layout.shape();
        if cache_shape.rank() != 2
            || cache_shape.dim(1)? != spec.key_value_heads().packed_width()?
            || value_cache.descriptor.layout.shape() != cache_shape
        {
            return Err(ExecutorError::InvalidShape(
                "GQA caches must have matching [capacity, kv_heads * head_dim] shape",
            ));
        }
        let capacity = cache_shape.dim(0)?;
        let new_cache_len = cache_len
            .checked_add(tokens)
            .ok_or(ExecutorError::Overflow("GQA cache length overflows u64"))?;
        if *cache_len > capacity || new_cache_len > capacity {
            return Err(ExecutorError::OutOfBounds(
                "GQA append exceeds cache capacity",
            ));
        }
        let token_count = usize::try_from(tokens)
            .map_err(|_| ExecutorError::Overflow("GQA token count exceeds usize"))?;
        let query_heads = usize::try_from(spec.query_heads().heads())
            .map_err(|_| ExecutorError::Overflow("GQA query head count exceeds usize"))?;
        let head_dim = usize::try_from(spec.query_heads().head_dim())
            .map_err(|_| ExecutorError::Overflow("GQA head dimension exceeds usize"))?;
        let group_size = usize::try_from(spec.group_size())
            .map_err(|_| ExecutorError::Overflow("GQA group size exceeds usize"))?;
        let query_width = usize::try_from(spec.query_heads().packed_width()?)
            .map_err(|_| ExecutorError::Overflow("GQA query width exceeds usize"))?;
        let kv_width = usize::try_from(spec.key_value_heads().packed_width()?)
            .map_err(|_| ExecutorError::Overflow("GQA key/value width exceeds usize"))?;
        let initial_len = usize::try_from(*cache_len)
            .map_err(|_| ExecutorError::Overflow("GQA cache length exceeds usize"))?;
        let staged_elements =
            token_count
                .checked_mul(query_width)
                .ok_or(ExecutorError::Overflow(
                    "GQA staging element count overflows usize",
                ))?;
        let mut staged = self.stage_f32(staged_elements)?;
        staged.resize(staged_elements, 0.0);
        let scale = attention_scale(head_dim);
        if !scale.is_finite() {
            return Err(ExecutorError::BackendFailure("GQA scale is non-finite"));
        }
        for token in 0..token_count {
            let visible = initial_len
                .checked_add(token)
                .and_then(|count| count.checked_add(1))
                .ok_or(ExecutorError::Overflow(
                    "GQA visible length overflows usize",
                ))?;
            let start = match spec.window_size() {
                Some(window) => visible
                    .saturating_sub(usize::try_from(window).map_err(|_| {
                        ExecutorError::Overflow("GQA sliding window exceeds usize")
                    })?),
                None => 0,
            };
            'heads: for query_head in 0..query_heads {
                let kv_head = query_head / group_size;
                let query_start = token
                    .checked_mul(query_width)
                    .and_then(|offset| offset.checked_add(query_head.checked_mul(head_dim)?))
                    .ok_or(ExecutorError::Overflow("GQA query offset overflows usize"))?;
                let mut maximum = f32::NEG_INFINITY;
                for key_index in start..visible {
                    let score = Self::gqa_score(
                        query,
                        key,
                        key_cache,
                        initial_len,
                        key_index,
                        query_start,
                        kv_head,
                        kv_width,
                        head_dim,
                        scale,
                    );
                    // Later passes repeat the same dot on immutable operands.
                    if !score.is_finite() {
                        errors.reject(token, "GQA score is non-finite")?;
                        continue 'heads;
                    }
                    maximum = maximum.max(score);
                }
                let mut denominator = 0.0_f32;
                for key_index in start..visible {
                    let score = Self::gqa_score(
                        query,
                        key,
                        key_cache,
                        initial_len,
                        key_index,
                        query_start,
                        kv_head,
                        kv_width,
                        head_dim,
                        scale,
                    );
                    denominator += (score - maximum).exp();
                }
                if !denominator.is_finite() || denominator <= 0.0 {
                    errors.reject(token, "GQA softmax denominator is invalid")?;
                    continue 'heads;
                }
                for dimension in 0..head_dim {
                    let mut weighted = 0.0_f32;
                    for key_index in start..visible {
                        let score = Self::gqa_score(
                            query,
                            key,
                            key_cache,
                            initial_len,
                            key_index,
                            query_start,
                            kv_head,
                            kv_width,
                            head_dim,
                            scale,
                        );
                        let probability = (score - maximum).exp() / denominator;
                        let value_at_key = if key_index < initial_len {
                            value_cache.values
                                [key_index * kv_width + kv_head * head_dim + dimension]
                        } else {
                            value.values[(key_index - initial_len) * kv_width
                                + kv_head * head_dim
                                + dimension]
                        };
                        weighted += probability * value_at_key;
                    }
                    if !weighted.is_finite() {
                        errors.reject(token, "GQA output is non-finite")?;
                        weighted = 0.;
                    }
                    staged[token * query_width + query_head * head_dim + dimension] = weighted;
                }
            }
        }
        let appended = token_count
            .checked_mul(kv_width)
            .ok_or(ExecutorError::Overflow(
                "GQA cache copy count overflows usize",
            ))?;
        let cache_offset = initial_len
            .checked_mul(kv_width)
            .ok_or(ExecutorError::Overflow("GQA cache offset overflows usize"))?;
        key_cache.values[cache_offset..cache_offset + appended]
            .copy_from_slice(&key.values[..appended]);
        value_cache.values[cache_offset..cache_offset + appended]
            .copy_from_slice(&value.values[..appended]);
        output.values.copy_from_slice(&staged);
        *cache_len = new_cache_len;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gqa_score(
        query: &CpuBuffer,
        key: &CpuBuffer,
        key_cache: &CpuBuffer,
        initial_len: usize,
        key_index: usize,
        query_start: usize,
        kv_head: usize,
        kv_width: usize,
        head_dim: usize,
        scale: f32,
    ) -> f32 {
        let mut dot = 0.0_f32;
        for dimension in 0..head_dim {
            let key_value = if key_index < initial_len {
                key_cache.values[key_index * kv_width + kv_head * head_dim + dimension]
            } else {
                key.values[(key_index - initial_len) * kv_width + kv_head * head_dim + dimension]
            };
            dot += query.values[query_start + dimension] * key_value;
        }
        dot * scale
    }

    /// Apply B*V gated short convolution and update its old-to-new rolling U history.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn gated_short_convolution(
        &self,
        output: &mut CpuBuffer,
        projection: &CpuBuffer,
        kernel: &CpuBuffer,
        history: &mut CpuBuffer,
        spec: GatedShortConvSpec,
    ) -> Result<()> {
        self.gated_short_convolution_with_errors(
            output,
            projection,
            kernel,
            history,
            spec,
            &mut RowErrors::eager(),
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn gated_short_convolution_with_errors(
        &self,
        output: &mut CpuBuffer,
        projection: &CpuBuffer,
        kernel: &CpuBuffer,
        history: &mut CpuBuffer,
        spec: GatedShortConvSpec,
        errors: &mut RowErrors<'_>,
    ) -> Result<()> {
        self.check_operation(OperationKind::GatedShortConvolution)?;
        self.check_f32_buffer(projection)?;
        self.check_f32_buffer(kernel)?;
        self.check_writable_f32(history)?;
        let hidden_u64 = u64::from(spec.hidden());
        let projection_shape = projection.descriptor.layout.shape();
        if projection_shape.rank() != 2
            || projection_shape.dim(1)?
                != hidden_u64.checked_mul(3).ok_or(ExecutorError::Overflow(
                    "short convolution projection width overflows u64",
                ))?
        {
            return Err(ExecutorError::InvalidShape(
                "short convolution projection must be [tokens, 3 * hidden]",
            ));
        }
        let tokens_u64 = projection_shape.dim(0)?;
        self.check_output_shape(output, Shape::new(&[tokens_u64, hidden_u64])?)?;
        if kernel.descriptor.layout.shape()
            != Shape::new(&[u64::from(spec.hidden()), u64::from(spec.width())])?
        {
            return Err(ExecutorError::InvalidShape(
                "short convolution kernel must be [hidden, width]",
            ));
        }
        if history.descriptor.layout.shape()
            != Shape::new(&[spec.history_rows()?, u64::from(spec.hidden())])?
        {
            return Err(ExecutorError::InvalidShape(
                "short convolution history must be [width - 1, hidden]",
            ));
        }
        let tokens = usize::try_from(tokens_u64)
            .map_err(|_| ExecutorError::Overflow("short convolution token count exceeds usize"))?;
        let hidden = usize::try_from(spec.hidden())
            .map_err(|_| ExecutorError::Overflow("short convolution hidden width exceeds usize"))?;
        let width = usize::try_from(spec.width())
            .map_err(|_| ExecutorError::Overflow("short convolution kernel width exceeds usize"))?;
        let history_rows = width.checked_sub(1).ok_or(ExecutorError::Overflow(
            "short convolution history underflows",
        ))?;
        let row_elements = tokens.checked_mul(hidden).ok_or(ExecutorError::Overflow(
            "short convolution element count overflows usize",
        ))?;
        let staged_elements = row_elements.checked_mul(2).ok_or(ExecutorError::Overflow(
            "short convolution staging count overflows usize",
        ))?;
        let mut staged = self.stage_f32(staged_elements)?;
        staged.resize(staged_elements, 0.0);
        let (u, produced) = staged.split_at_mut(row_elements);
        // Fused projection layout: token t's B, C, V rows sit at
        // projection[t * 3h + {0, h, 2h} + channel].
        let projection_width = 3 * hidden;
        for (index, destination) in u.iter_mut().enumerate() {
            let token = index / hidden;
            let channel = index - token * hidden;
            let base = token * projection_width + channel;
            let mut gate = projection.values[base] * projection.values[base + 2 * hidden];
            if !gate.is_finite() {
                errors.reject(token, "short convolution gate product is non-finite")?;
                gate = 0.;
            }
            *destination = gate;
        }
        for token in 0..tokens {
            for channel in 0..hidden {
                let mut total = 0.0_f32;
                for tap in 0..width {
                    let relative = token as i128 + tap as i128 - history_rows as i128;
                    let u_value = if relative < 0 {
                        let history_row = usize::try_from(relative + history_rows as i128)
                            .map_err(|_| {
                                ExecutorError::Overflow(
                                    "short convolution history index exceeds usize",
                                )
                            })?;
                        history.values[history_row * hidden + channel]
                    } else {
                        let current = usize::try_from(relative).map_err(|_| {
                            ExecutorError::Overflow("short convolution token index exceeds usize")
                        })?;
                        u[current * hidden + channel]
                    };
                    total += kernel.values[channel * width + tap] * u_value;
                }
                let mut result =
                    total * projection.values[token * projection_width + hidden + channel];
                if !result.is_finite() {
                    errors.reject(token, "short convolution output is non-finite")?;
                    result = 0.;
                }
                produced[token * hidden + channel] = result;
            }
        }
        if history_rows > 0 {
            if tokens >= history_rows {
                let source_start = (tokens - history_rows) * hidden;
                history
                    .values
                    .copy_from_slice(&u[source_start..source_start + history_rows * hidden]);
            } else {
                let keep_rows = history_rows - tokens;
                history.values.copy_within(
                    (history_rows - keep_rows) * hidden..history_rows * hidden,
                    0,
                );
                history.values[keep_rows * hidden..].copy_from_slice(u);
            }
        }
        output.values.copy_from_slice(produced);
        Ok(())
    }

    /// 3x3 stride-2 padding-1 2D convolution in NCHW layout with bias and optional `SiLU`.
    #[allow(clippy::too_many_lines)]
    pub fn conv2d_3x3_stride2(
        &self,
        output: &mut CpuBuffer,
        input: &CpuBuffer,
        weight: &CpuBuffer,
        bias: &CpuBuffer,
        spec: Conv2dStride2Spec,
    ) -> Result<()> {
        self.check_operation(OperationKind::Conv2dStride2)?;
        self.check_f32_buffer(input)?;
        self.check_f32_buffer(weight)?;
        self.check_f32_buffer(bias)?;
        if input.descriptor.layout.shape() != spec.input_shape()? {
            return Err(ExecutorError::InvalidShape(
                "Conv2d input shape differs from descriptor",
            ));
        }
        if weight.descriptor.layout.shape() != spec.weight_shape()? {
            return Err(ExecutorError::InvalidShape(
                "Conv2d weight shape differs from descriptor",
            ));
        }
        if bias.descriptor.layout.shape() != Shape::new(&[u64::from(spec.out_channels())])? {
            return Err(ExecutorError::InvalidShape(
                "Conv2d bias shape differs from out_channels",
            ));
        }
        self.check_output_shape(output, spec.output_shape()?)?;
        let in_channels = usize::try_from(spec.in_channels())
            .map_err(|_| ExecutorError::Overflow("Conv2d in_channels exceeds usize"))?;
        let out_channels = usize::try_from(spec.out_channels())
            .map_err(|_| ExecutorError::Overflow("Conv2d out_channels exceeds usize"))?;
        let height = usize::try_from(spec.height())
            .map_err(|_| ExecutorError::Overflow("Conv2d height exceeds usize"))?;
        let width = usize::try_from(spec.width())
            .map_err(|_| ExecutorError::Overflow("Conv2d width exceeds usize"))?;
        let out_height = usize::try_from(spec.out_height())
            .map_err(|_| ExecutorError::Overflow("Conv2d out_height exceeds usize"))?;
        let out_width = usize::try_from(spec.out_width())
            .map_err(|_| ExecutorError::Overflow("Conv2d out_width exceeds usize"))?;
        let height_i64 = i64::from(spec.height());
        let width_i64 = i64::from(spec.width());
        for oc in 0..out_channels {
            for oh in 0..out_height {
                let out_row = i64::try_from(oh)
                    .map_err(|_| ExecutorError::Overflow("Conv2d oh exceeds i64"))?;
                for ow in 0..out_width {
                    let out_col = i64::try_from(ow)
                        .map_err(|_| ExecutorError::Overflow("Conv2d ow exceeds i64"))?;
                    let mut acc = bias.values[oc];
                    if spec.depthwise() {
                        let ic = oc;
                        for kh in 0_usize..3 {
                            let ih = out_row * 2 + i64::try_from(kh).unwrap_or(0) - 1;
                            if ih < 0 || ih >= height_i64 {
                                continue;
                            }
                            let in_row = usize::try_from(ih)
                                .map_err(|_| ExecutorError::Overflow("Conv2d ih exceeds usize"))?;
                            for kw in 0_usize..3 {
                                let iw = out_col * 2 + i64::try_from(kw).unwrap_or(0) - 1;
                                if iw < 0 || iw >= width_i64 {
                                    continue;
                                }
                                let in_col = usize::try_from(iw).map_err(|_| {
                                    ExecutorError::Overflow("Conv2d iw exceeds usize")
                                })?;
                                acc += input.values[(ic * height + in_row) * width + in_col]
                                    * weight.values[oc * 9 + kh * 3 + kw];
                            }
                        }
                    } else {
                        for ic in 0..in_channels {
                            for kh in 0_usize..3 {
                                let ih = out_row * 2 + i64::try_from(kh).unwrap_or(0) - 1;
                                if ih < 0 || ih >= height_i64 {
                                    continue;
                                }
                                let in_row = usize::try_from(ih).map_err(|_| {
                                    ExecutorError::Overflow("Conv2d ih exceeds usize")
                                })?;
                                for kw in 0_usize..3 {
                                    let iw = out_col * 2 + i64::try_from(kw).unwrap_or(0) - 1;
                                    if iw < 0 || iw >= width_i64 {
                                        continue;
                                    }
                                    let in_col = usize::try_from(iw).map_err(|_| {
                                        ExecutorError::Overflow("Conv2d iw exceeds usize")
                                    })?;
                                    acc += input.values[(ic * height + in_row) * width + in_col]
                                        * weight.values
                                            [((oc * in_channels + ic) * 3 + kh) * 3 + kw];
                                }
                            }
                        }
                    }
                    if spec.silu() {
                        acc /= 1.0_f32 + (-acc).exp();
                    }
                    if !acc.is_finite() {
                        return Err(ExecutorError::BackendFailure(
                            "Conv2d produced a non-finite value",
                        ));
                    }
                    output.values[(oc * out_height + oh) * out_width + ow] = acc;
                }
            }
        }
        Ok(())
    }
}
