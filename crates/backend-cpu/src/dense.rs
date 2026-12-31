// Dense copies, gathers, arithmetic, activations, and selectors.

use super::{CpuBackend, CpuBuffer, dispatch::RowErrors};
use minifield_engine_api::{
    BufferAccess, ExecutorError, OperationKind, PackedHeadSpec, RectCopy2d, Result, Shape, TokenId,
    TokenIds, validate_f32_span,
};

pub(super) fn copy_f32_span(
    cpu: &CpuBackend,
    output: &mut CpuBuffer,
    input: &CpuBuffer,
    source_offset: u64,
    elements: u64,
) -> Result<()> {
    cpu.check_operation(OperationKind::CopyF32Span)?;
    let shape = output.descriptor.layout.shape();
    cpu.check_unary_output(output, input, shape)?;
    validate_f32_span(
        shape,
        input.descriptor.layout.shape(),
        source_offset,
        elements,
    )?;
    let start = usize::try_from(source_offset)
        .map_err(|_| ExecutorError::Overflow("span offset exceeds usize"))?;
    // The validated span fits the input storage, including on 32-bit hosts.
    let end = start + output.len();
    output.values.copy_from_slice(&input.values[start..end]);
    Ok(())
}

pub(super) fn relu(cpu: &CpuBackend, output: &mut CpuBuffer, input: &CpuBuffer) -> Result<()> {
    cpu.check_operation(OperationKind::Relu)?;
    cpu.check_unary_output(output, input, input.descriptor.layout.shape())?;
    for (dst, &value) in output.values.iter_mut().zip(&input.values) {
        // Unlike max, comparison propagates NaN to the numerical fault check.
        *dst = if value < 0.0 { 0.0 } else { value };
    }
    Ok(())
}

pub(super) fn mean_pool_rows(
    cpu: &CpuBackend,
    output: &mut CpuBuffer,
    input: &CpuBuffer,
    width: u64,
) -> Result<()> {
    cpu.check_operation(OperationKind::MeanPoolRows)?;
    let shape = input.descriptor.layout.shape();
    let rows = shape.dim(0)?;
    let channels = shape.dim(1)?;
    if shape.rank() != 2 || width == 0 || width > rows {
        return Err(ExecutorError::InvalidShape("invalid row pooling geometry"));
    }
    cpu.check_unary_output(output, input, Shape::new(&[rows / width, channels])?)?;
    // A complete group is bounded by the validated input extent.
    let group = usize::try_from(width * channels)
        .map_err(|_| ExecutorError::Overflow("pooling group exceeds usize"))?;
    let channels = usize::try_from(channels)
        .map_err(|_| ExecutorError::Overflow("pooling channels exceed usize"))?;
    #[expect(
        clippy::cast_precision_loss,
        reason = "mean divisor rounds to F32 by contract"
    )]
    let divisor = width as f32;
    for (dst, source) in output
        .values
        .chunks_exact_mut(channels)
        .zip(input.values.chunks_exact(group))
    {
        dst.fill(0.0);
        for row in source.chunks_exact(channels) {
            for (sum, value) in dst.iter_mut().zip(row) {
                *sum += value;
            }
        }
        for sum in dst {
            *sum /= divisor;
        }
    }
    super::storage::check_finite(&output.values)
}

impl CpuBackend {
    pub fn copy(&self, output: &mut CpuBuffer, input: &CpuBuffer) -> Result<()> {
        self.check_operation(OperationKind::Copy)?;
        self.check_f32_buffer(input)?;
        self.check_output_shape(output, input.descriptor.layout.shape())?;
        output.values.copy_from_slice(&input.values);
        Ok(())
    }

    /// Resolve gather row selectors into per-row `Option<u32>` values.
    ///
    /// Host ids pass through unchanged. Device ids are f32 buffer values
    /// produced by `argmax`: each must be finite, integral, and within
    /// `[0, 2^24)`; anything else resolves to `None`, which callers turn into
    /// a NaN-filled output row so invalid device ids propagate as poisoned
    /// activations rather than host-side panics.
    pub(super) fn resolve_token_ids(&self, ids: &TokenIds<'_, Self>) -> Result<Vec<Option<u32>>> {
        match ids {
            TokenIds::Host(ids) => Ok(ids.iter().map(|id| Some(*id)).collect()),
            TokenIds::Device(buffer) => {
                self.check_f32_buffer(buffer)?;
                let shape = buffer.descriptor.layout.shape();
                if shape.rank() != 1 {
                    return Err(ExecutorError::InvalidShape(
                        "device token-id buffer must be rank one",
                    ));
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                Ok(buffer
                    .values
                    .iter()
                    .map(|value| {
                        if value.is_finite()
                            && *value >= 0.0
                            && value.fract() == 0.0
                            && *value < 16_777_216.0
                        {
                            Some(*value as u32)
                        } else {
                            None
                        }
                    })
                    .collect())
            }
        }
    }

    /// Gather selected rows from a contiguous [rows, columns] f32 table.
    #[allow(clippy::needless_pass_by_value)]
    pub fn gather_rows(
        &self,
        output: &mut CpuBuffer,
        table: &CpuBuffer,
        ids: TokenIds<'_, Self>,
    ) -> Result<()> {
        self.check_operation(OperationKind::GatherRows)?;
        self.check_f32_buffer(table)?;
        let table_shape = table.descriptor.layout.shape();
        if table_shape.rank() != 2 {
            return Err(ExecutorError::InvalidShape("gather table must be rank two"));
        }
        let rows = usize::try_from(table_shape.dim(0)?)
            .map_err(|_| ExecutorError::Overflow("row count exceeds usize"))?;
        let columns = usize::try_from(table_shape.dim(1)?)
            .map_err(|_| ExecutorError::Overflow("column count exceeds usize"))?;
        let ids = self.resolve_token_ids(&ids)?;
        let output_shape = Shape::new(&[
            u64::try_from(ids.len())
                .map_err(|_| ExecutorError::Overflow("id count overflows u64"))?,
            u64::try_from(columns)
                .map_err(|_| ExecutorError::Overflow("column count overflows u64"))?,
        ])?;
        self.check_output_shape(output, output_shape)?;
        for (destination_row, id) in ids.iter().copied().enumerate() {
            let Some(id) = id else {
                output.values[destination_row * columns..(destination_row + 1) * columns]
                    .fill(f32::NAN);
                continue;
            };
            let source_row = usize::try_from(id)
                .map_err(|_| ExecutorError::OutOfBounds("gather identifier exceeds usize"))?;
            if source_row >= rows {
                return Err(ExecutorError::OutOfBounds(
                    "gather identifier exceeds row count",
                ));
            }
            let source_start = source_row
                .checked_mul(columns)
                .ok_or(ExecutorError::Overflow(
                    "gather source offset overflows usize",
                ))?;
            let destination_start =
                destination_row
                    .checked_mul(columns)
                    .ok_or(ExecutorError::Overflow(
                        "gather destination offset overflows usize",
                    ))?;
            output.values[destination_start..destination_start + columns]
                .copy_from_slice(&table.values[source_start..source_start + columns]);
        }
        Ok(())
    }

    /// Gather selected columns from a contiguous [rows, width] f32 input:
    /// `output[r, k] = input[r, columns[k]]`. Caller order and duplicates are
    /// preserved; an empty `columns` is a valid no-op.
    pub fn gather_columns(
        &self,
        output: &mut CpuBuffer,
        input: &CpuBuffer,
        columns: &[TokenId],
    ) -> Result<()> {
        self.check_operation(OperationKind::GatherColumns)?;
        self.check_f32_buffer(input)?;
        let input_shape = input.descriptor.layout.shape();
        if input_shape.rank() != 2 {
            return Err(ExecutorError::InvalidShape(
                "column gather input must be rank two",
            ));
        }
        let rows = usize::try_from(input_shape.dim(0)?)
            .map_err(|_| ExecutorError::Overflow("row count exceeds usize"))?;
        let width = input_shape.dim(1)?;
        for id in columns {
            if u64::from(*id) >= width {
                return Err(ExecutorError::OutOfBounds(
                    "column gather identifier exceeds input width",
                ));
            }
        }
        let count = u64::try_from(columns.len())
            .map_err(|_| ExecutorError::Overflow("column count overflows u64"))?;
        self.check_output_shape(output, Shape::new(&[input_shape.dim(0)?, count])?)?;
        let width = usize::try_from(width)
            .map_err(|_| ExecutorError::Overflow("input width exceeds usize"))?;
        for (k, id) in columns.iter().copied().enumerate() {
            let column = usize::try_from(id)
                .map_err(|_| ExecutorError::OutOfBounds("gather identifier exceeds usize"))?;
            for row in 0..rows {
                output.values[row * columns.len() + k] = input.values[row * width + column];
            }
        }
        Ok(())
    }

    pub fn add(&self, output: &mut CpuBuffer, left: &CpuBuffer, right: &CpuBuffer) -> Result<()> {
        self.add_with_errors(output, left, right, &mut RowErrors::eager())
    }

    pub(super) fn add_with_errors(
        &self,
        output: &mut CpuBuffer,
        left: &CpuBuffer,
        right: &CpuBuffer,
        errors: &mut RowErrors<'_>,
    ) -> Result<()> {
        self.elementwise(
            output,
            left,
            right,
            OperationKind::Add,
            |a, b| a + b,
            errors,
        )
    }

    pub fn multiply(
        &self,
        output: &mut CpuBuffer,
        left: &CpuBuffer,
        right: &CpuBuffer,
    ) -> Result<()> {
        self.multiply_with_errors(output, left, right, &mut RowErrors::eager())
    }

    pub(super) fn multiply_with_errors(
        &self,
        output: &mut CpuBuffer,
        left: &CpuBuffer,
        right: &CpuBuffer,
        errors: &mut RowErrors<'_>,
    ) -> Result<()> {
        self.elementwise(
            output,
            left,
            right,
            OperationKind::Multiply,
            |a, b| a * b,
            errors,
        )
    }

    pub(super) fn elementwise(
        &self,
        output: &mut CpuBuffer,
        left: &CpuBuffer,
        right: &CpuBuffer,
        operation: OperationKind,
        function: impl Fn(f32, f32) -> f32,
        errors: &mut RowErrors<'_>,
    ) -> Result<()> {
        self.check_operation(operation)?;
        self.check_f32_buffer(left)?;
        self.check_f32_buffer(right)?;
        if left.descriptor.layout != right.descriptor.layout {
            return Err(ExecutorError::InvalidShape(
                "elementwise operands have different layouts",
            ));
        }
        self.check_output_shape(output, left.descriptor.layout.shape())?;
        for (index, ((destination, lhs), rhs)) in output
            .values
            .iter_mut()
            .zip(left.values.iter())
            .zip(right.values.iter())
            .enumerate()
        {
            let mut value = function(*lhs, *rhs);
            if !value.is_finite() {
                errors.reject_element(
                    left,
                    index,
                    "elementwise operation produced a non-finite value",
                )?;
                value = 0.;
            }
            *destination = value;
        }
        Ok(())
    }

    /// Row-major linear projection: input [m, k] times weight [n, k] yields output [m, n].
    /// Accumulation is sequential f32 in increasing k order.
    pub fn linear(
        &self,
        output: &mut CpuBuffer,
        input: &CpuBuffer,
        weight: &CpuBuffer,
    ) -> Result<()> {
        self.linear_with_errors(output, input, weight, &mut RowErrors::eager())
    }

    pub(super) fn linear_with_errors(
        &self,
        output: &mut CpuBuffer,
        input: &CpuBuffer,
        weight: &CpuBuffer,
        errors: &mut RowErrors<'_>,
    ) -> Result<()> {
        const COLUMNS: usize = 8;

        // Keep the eight weight streams and accumulators off the narrow projection path.
        #[inline(never)]
        fn dot_block(input: &[f32], mut weights: &[f32]) -> [f32; COLUMNS] {
            let columns: [&[f32]; COLUMNS] = std::array::from_fn(|_| {
                let (column, rest) = weights.split_at(input.len());
                weights = rest;
                column
            });
            let mut sums = [0.0_f32; COLUMNS];
            for (k, &value) in input.iter().enumerate() {
                for j in 0..COLUMNS {
                    sums[j] += value * columns[j][k];
                }
            }
            sums
        }

        self.check_operation(OperationKind::Linear)?;
        self.check_f32_buffer(input)?;
        self.check_f32_buffer(weight)?;
        let input_shape = input.descriptor.layout.shape();
        let weight_shape = weight.descriptor.layout.shape();
        if input_shape.rank() != 2 || weight_shape.rank() != 2 {
            return Err(ExecutorError::InvalidShape(
                "linear input and weight must be rank two",
            ));
        }
        let rows = usize::try_from(input_shape.dim(0)?)
            .map_err(|_| ExecutorError::Overflow("linear row count exceeds usize"))?;
        let inner = usize::try_from(input_shape.dim(1)?)
            .map_err(|_| ExecutorError::Overflow("linear inner width exceeds usize"))?;
        let output_width = usize::try_from(weight_shape.dim(0)?)
            .map_err(|_| ExecutorError::Overflow("linear output width exceeds usize"))?;
        let weight_inner = usize::try_from(weight_shape.dim(1)?)
            .map_err(|_| ExecutorError::Overflow("linear weight width exceeds usize"))?;
        if inner != weight_inner {
            return Err(ExecutorError::InvalidShape(
                "linear input width differs from weight width",
            ));
        }
        let output_shape = Shape::new(&[
            u64::try_from(rows).map_err(|_| ExecutorError::Overflow("linear rows overflow u64"))?,
            u64::try_from(output_width)
                .map_err(|_| ExecutorError::Overflow("linear width overflows u64"))?,
        ])?;
        self.check_output_shape(output, output_shape)?;
        if output.values.is_empty() || inner == 0 {
            output.values.fill(0.0);
            return Ok(());
        }

        // Validation bounds each whole row by its contiguous buffer.
        for row in 0..rows {
            let input_row = &input.values[row * inner..(row + 1) * inner];
            let output_row = &mut output.values[row * output_width..(row + 1) * output_width];
            // Publish in column order so eager errors leave the failing cell and suffix intact.
            let mut publish = |slot: &mut f32, sum: f32| -> Result<()> {
                *slot = if sum.is_finite() {
                    sum
                } else {
                    errors.reject(row, "linear projection produced a non-finite value")?;
                    0.0
                };
                Ok(())
            };

            let mut weights = weight.values.as_slice();
            let (blocks, tail) = output_row.as_chunks_mut::<COLUMNS>();
            for block in blocks {
                // Only form this product when the weight matrix has a full block.
                let (tile, rest) = weights.split_at(COLUMNS * inner);
                weights = rest;
                for (slot, sum) in block.iter_mut().zip(dot_block(input_row, tile)) {
                    publish(slot, sum)?;
                }
            }
            for slot in tail {
                let (column, rest) = weights.split_at(inner);
                weights = rest;
                let sum = input_row
                    .iter()
                    .zip(column)
                    .fold(0.0_f32, |sum, (&x, &w)| sum + x * w);
                publish(slot, sum)?;
            }
        }
        Ok(())
    }

    /// Copy a checked row-major rectangle between distinct rank-two CPU buffers.
    pub fn copy_rect_2d(
        &self,
        output: &mut CpuBuffer,
        input: &CpuBuffer,
        rectangle: RectCopy2d,
    ) -> Result<()> {
        self.check_operation(OperationKind::RectCopy2d)?;
        self.check_f32_buffer(input)?;
        self.check_f32_buffer(output)?;
        if input.descriptor.allocation == output.descriptor.allocation {
            return Err(ExecutorError::Unsupported(
                "rectangular copy does not permit overlapping source and destination allocation",
            ));
        }
        if output.descriptor.access != BufferAccess::ReadWrite {
            return Err(ExecutorError::InvalidArgument(
                "rectangular copy destination is read-only",
            ));
        }
        let source_shape = input.descriptor.layout.shape();
        let destination_shape = output.descriptor.layout.shape();
        rectangle.validate(source_shape, destination_shape)?;
        let source_width = usize::try_from(source_shape.dim(1)?)
            .map_err(|_| ExecutorError::Overflow("rectangular source width exceeds usize"))?;
        let destination_width = usize::try_from(destination_shape.dim(1)?)
            .map_err(|_| ExecutorError::Overflow("rectangular destination width exceeds usize"))?;
        let source_row = usize::try_from(rectangle.source_row())
            .map_err(|_| ExecutorError::Overflow("rectangular source row exceeds usize"))?;
        let source_column = usize::try_from(rectangle.source_column())
            .map_err(|_| ExecutorError::Overflow("rectangular source column exceeds usize"))?;
        let destination_row = usize::try_from(rectangle.destination_row())
            .map_err(|_| ExecutorError::Overflow("rectangular destination row exceeds usize"))?;
        let destination_column = usize::try_from(rectangle.destination_column())
            .map_err(|_| ExecutorError::Overflow("rectangular destination column exceeds usize"))?;
        let rows = usize::try_from(rectangle.rows())
            .map_err(|_| ExecutorError::Overflow("rectangular row count exceeds usize"))?;
        let columns = usize::try_from(rectangle.columns())
            .map_err(|_| ExecutorError::Overflow("rectangular column count exceeds usize"))?;
        for row in 0..rows {
            let source_start = source_row
                .checked_add(row)
                .and_then(|value| value.checked_mul(source_width))
                .and_then(|value| value.checked_add(source_column))
                .ok_or(ExecutorError::Overflow(
                    "rectangular source offset overflows usize",
                ))?;
            let destination_start = destination_row
                .checked_add(row)
                .and_then(|value| value.checked_mul(destination_width))
                .and_then(|value| value.checked_add(destination_column))
                .ok_or(ExecutorError::Overflow(
                    "rectangular destination offset overflows usize",
                ))?;
            let source_end = source_start
                .checked_add(columns)
                .ok_or(ExecutorError::Overflow(
                    "rectangular source end overflows usize",
                ))?;
            let destination_end =
                destination_start
                    .checked_add(columns)
                    .ok_or(ExecutorError::Overflow(
                        "rectangular destination end overflows usize",
                    ))?;
            output.values[destination_start..destination_end]
                .copy_from_slice(&input.values[source_start..source_end]);
        }
        Ok(())
    }

    /// Apply SiLU(gate) * up over matching contiguous f32 layouts.
    pub fn swiglu(&self, output: &mut CpuBuffer, gate: &CpuBuffer, up: &CpuBuffer) -> Result<()> {
        self.swiglu_with_errors(output, gate, up, &mut RowErrors::eager())
    }

    pub(super) fn swiglu_with_errors(
        &self,
        output: &mut CpuBuffer,
        gate: &CpuBuffer,
        up: &CpuBuffer,
        errors: &mut RowErrors<'_>,
    ) -> Result<()> {
        self.check_operation(OperationKind::SwiGlu)?;
        self.check_f32_buffer(gate)?;
        self.check_f32_buffer(up)?;
        if gate.descriptor.layout != up.descriptor.layout {
            return Err(ExecutorError::InvalidShape(
                "SwiGLU gate and up layouts differ",
            ));
        }
        self.check_output_shape(output, gate.descriptor.layout.shape())?;
        for (index, ((destination, gate_value), up_value)) in output
            .values
            .iter_mut()
            .zip(&gate.values)
            .zip(&up.values)
            .enumerate()
        {
            let sigmoid = 1.0_f32 / (1.0_f32 + (-*gate_value).exp());
            let mut result = (*gate_value * sigmoid) * *up_value;
            if !result.is_finite() {
                errors.reject_element(gate, index, "SwiGLU produced a non-finite value")?;
                result = 0.;
            }
            *destination = result;
        }
        Ok(())
    }

    /// Row-wise argmax over f32 `[T, V]` logits: `output[t]` is the index of the
    /// first strict maximum in row `t` as an exact f32 integer, or NaN when the
    /// row contains any non-finite element. `V` must be at most `1 << 24` so
    /// indices stay exactly representable in f32.
    pub fn argmax(&self, output: &mut CpuBuffer, input: &CpuBuffer) -> Result<()> {
        self.check_operation(OperationKind::Argmax)?;
        self.check_f32_buffer(input)?;
        let input_shape = input.descriptor.layout.shape();
        if input_shape.rank() != 2 {
            return Err(ExecutorError::InvalidShape("argmax input must be rank two"));
        }
        let rows = usize::try_from(input_shape.dim(0)?)
            .map_err(|_| ExecutorError::Overflow("argmax row count exceeds usize"))?;
        let width = usize::try_from(input_shape.dim(1)?)
            .map_err(|_| ExecutorError::Overflow("argmax width exceeds usize"))?;
        if width == 0 || width > (1_usize << 24) {
            return Err(ExecutorError::Unsupported(
                "argmax width must be in [1, 2^24] for exact f32 indices",
            ));
        }
        self.check_output_shape(output, Shape::new(&[input_shape.dim(0)?])?)?;
        #[allow(clippy::cast_precision_loss)]
        for row in 0..rows {
            let base = row * width;
            let mut best = f32::NEG_INFINITY;
            let mut best_index = 0_usize;
            let mut poisoned = false;
            for (index, value) in input.values[base..base + width].iter().enumerate() {
                if !value.is_finite() {
                    poisoned = true;
                } else if *value > best {
                    best = *value;
                    best_index = index;
                }
            }
            output.values[row] = if poisoned {
                f32::NAN
            } else {
                best_index as f32
            };
        }
        Ok(())
    }

    /// Masked row-wise argmax: only positions whose bit is set in `mask`
    /// (LSB-first u64 words, `ceil(width / 64)` long) are candidates.
    /// Masked-out values are skipped, so their NaN or infinity cannot poison
    /// the row; a non-finite value at an allowed position still does. A row
    /// with no allowed candidate yields NaN.
    pub fn argmax_masked(
        &self,
        output: &mut CpuBuffer,
        input: &CpuBuffer,
        mask: &[u64],
    ) -> Result<()> {
        self.check_operation(OperationKind::Argmax)?;
        self.check_f32_buffer(input)?;
        let input_shape = input.descriptor.layout.shape();
        if input_shape.rank() != 2 {
            return Err(ExecutorError::InvalidShape(
                "masked argmax input must be rank two",
            ));
        }
        let rows = usize::try_from(input_shape.dim(0)?)
            .map_err(|_| ExecutorError::Overflow("masked argmax row count exceeds usize"))?;
        let width = usize::try_from(input_shape.dim(1)?)
            .map_err(|_| ExecutorError::Overflow("masked argmax width exceeds usize"))?;
        if width == 0 || width > (1_usize << 24) {
            return Err(ExecutorError::Unsupported(
                "masked argmax width must be in [1, 2^24] for exact f32 indices",
            ));
        }
        let words = width.div_ceil(64);
        if mask.len() != words {
            return Err(ExecutorError::InvalidArgument(
                "masked argmax mask length must be ceil(width / 64)",
            ));
        }
        self.check_output_shape(output, Shape::new(&[input_shape.dim(0)?])?)?;
        // Exact ties retain the first allowed index; approximate comparison would change ranking.
        #[allow(clippy::cast_precision_loss, clippy::float_cmp)]
        for row in 0..rows {
            let base = row * width;
            let mut best = f32::NEG_INFINITY;
            let mut best_index = usize::MAX;
            let mut poisoned = false;
            for (index, value) in input.values[base..base + width].iter().enumerate() {
                if mask[index / 64] & (1_u64 << (index % 64)) == 0 {
                    continue;
                }
                if !value.is_finite() {
                    poisoned = true;
                } else if *value > best || (*value == best && index < best_index) {
                    best = *value;
                    best_index = index;
                }
            }
            output.values[row] = if poisoned || best_index == usize::MAX {
                f32::NAN
            } else {
                best_index as f32
            };
        }
        Ok(())
    }

    /// Per-head sigmoid output gate:
    /// `output[t, h * head_dim + c] = input[t, h * head_dim + c] * sigmoid(gate[t, h])`.
    pub fn sigmoid_gate_heads(
        &self,
        output: &mut CpuBuffer,
        input: &CpuBuffer,
        gate: &CpuBuffer,
        heads: PackedHeadSpec,
    ) -> Result<()> {
        self.sigmoid_gate_heads_with_errors(output, input, gate, heads, &mut RowErrors::eager())
    }

    pub(super) fn sigmoid_gate_heads_with_errors(
        &self,
        output: &mut CpuBuffer,
        input: &CpuBuffer,
        gate: &CpuBuffer,
        heads: PackedHeadSpec,
        errors: &mut RowErrors<'_>,
    ) -> Result<()> {
        self.check_operation(OperationKind::SigmoidGateHeads)?;
        self.check_f32_buffer(input)?;
        self.check_f32_buffer(gate)?;
        let input_shape = input.descriptor.layout.shape();
        let tokens = heads.validate_packed(input_shape)?;
        if gate.descriptor.layout.shape() != Shape::new(&[tokens, u64::from(heads.heads())])? {
            return Err(ExecutorError::InvalidShape(
                "sigmoid gate must have shape [tokens, heads]",
            ));
        }
        self.check_output_shape(output, input_shape)?;
        let token_count = usize::try_from(tokens)
            .map_err(|_| ExecutorError::Overflow("sigmoid gate token count exceeds usize"))?;
        let head_count = usize::try_from(heads.heads())
            .map_err(|_| ExecutorError::Overflow("sigmoid gate head count exceeds usize"))?;
        let head_dim = usize::try_from(heads.head_dim())
            .map_err(|_| ExecutorError::Overflow("sigmoid gate head dimension exceeds usize"))?;
        let packed_width = usize::try_from(heads.packed_width()?)
            .map_err(|_| ExecutorError::Overflow("sigmoid gate packed width exceeds usize"))?;
        for token in 0..token_count {
            for head in 0..head_count {
                let g = gate.values[token * head_count + head];
                let scale = 1.0_f32 / (1.0_f32 + (-g).exp());
                let base = token * packed_width + head * head_dim;
                for col in 0..head_dim {
                    let mut value = input.values[base + col] * scale;
                    if !value.is_finite() {
                        errors.reject(token, "sigmoid_gate_heads produced a non-finite value")?;
                        value = 0.;
                    }
                    output.values[base + col] = value;
                }
            }
        }
        Ok(())
    }

    /// Broadcast `[N]` bias onto `[T, N]` input: `output[t, c] = input[t, c] + bias[c]`.
    pub fn add_bias(
        &self,
        output: &mut CpuBuffer,
        input: &CpuBuffer,
        bias: &CpuBuffer,
    ) -> Result<()> {
        self.check_operation(OperationKind::AddBias)?;
        self.check_f32_buffer(input)?;
        self.check_f32_buffer(bias)?;
        let input_shape = input.descriptor.layout.shape();
        let bias_shape = bias.descriptor.layout.shape();
        if input_shape.rank() != 2 || bias_shape.rank() != 1 {
            return Err(ExecutorError::InvalidShape(
                "add_bias requires rank-two input and rank-one bias",
            ));
        }
        let rows = usize::try_from(input_shape.dim(0)?)
            .map_err(|_| ExecutorError::Overflow("add_bias row count exceeds usize"))?;
        let width = usize::try_from(input_shape.dim(1)?)
            .map_err(|_| ExecutorError::Overflow("add_bias width exceeds usize"))?;
        let bias_width = usize::try_from(bias_shape.dim(0)?)
            .map_err(|_| ExecutorError::Overflow("add_bias bias width exceeds usize"))?;
        if width != bias_width {
            return Err(ExecutorError::InvalidShape(
                "add_bias input width differs from bias width",
            ));
        }
        self.check_output_shape(output, input_shape)?;
        for row in 0..rows {
            let start = row.checked_mul(width).ok_or(ExecutorError::Overflow(
                "add_bias row offset overflows usize",
            ))?;
            for col in 0..width {
                let value = input.values[start + col] + bias.values[col];
                if !value.is_finite() {
                    return Err(ExecutorError::BackendFailure(
                        "add_bias produced a non-finite value",
                    ));
                }
                output.values[start + col] = value;
            }
        }
        Ok(())
    }

    /// Exact-erf GELU elementwise over equal contiguous layouts:
    /// `0.5 * x * (1.0 + erf(x / sqrt(2)))`.
    #[allow(clippy::cast_possible_truncation)]
    pub fn gelu(&self, output: &mut CpuBuffer, input: &CpuBuffer) -> Result<()> {
        self.check_operation(OperationKind::Gelu)?;
        self.check_f32_buffer(input)?;
        self.check_output_shape(output, input.descriptor.layout.shape())?;
        for (destination, &x) in output.values.iter_mut().zip(&input.values) {
            let xd = f64::from(x);
            let result =
                (0.5_f64 * xd * (1.0_f64 + erf_f64(xd * std::f64::consts::FRAC_1_SQRT_2))) as f32;
            if !result.is_finite() {
                return Err(ExecutorError::BackendFailure(
                    "GELU produced a non-finite value",
                ));
            }
            *destination = result;
        }
        Ok(())
    }

    /// Elementwise `SiLU` over equal contiguous layouts: `x / (1.0 + exp(-x))`.
    pub fn silu(&self, output: &mut CpuBuffer, input: &CpuBuffer) -> Result<()> {
        self.check_operation(OperationKind::Silu)?;
        self.check_f32_buffer(input)?;
        self.check_output_shape(output, input.descriptor.layout.shape())?;
        for (destination, &x) in output.values.iter_mut().zip(&input.values) {
            let result = x / (1.0_f32 + (-x).exp());
            if !result.is_finite() {
                return Err(ExecutorError::BackendFailure(
                    "SiLU produced a non-finite value",
                ));
            }
            *destination = result;
        }
        Ok(())
    }
}

/// High-precision error function `erf(x)` in f64 (max error < 1e-14).
///
/// Uses the Maclaurin series for `|x| <= 2.0` and Laplace's continued fraction
/// for `erfc(|x|)` on `(2.0, 6.0)`.
fn erf_f64(x: f64) -> f64 {
    if !x.is_finite() {
        return x.signum();
    }
    let ax = x.abs();
    if ax == 0.0 {
        return 0.0;
    }
    let mag = if ax <= 2.0 {
        let neg_x2 = -(ax * ax);
        let mut term = ax;
        let mut sum = ax;
        for n in 1_u32..=40 {
            term *= neg_x2 / f64::from(n);
            sum += term / f64::from(2 * n + 1);
            if term.abs() <= 1e-17 * sum.abs() {
                break;
            }
        }
        (2.0 / std::f64::consts::PI.sqrt()) * sum
    } else if ax < 6.0 {
        let mut cf = 0.0_f64;
        for k in (1_u32..=48).rev() {
            cf = (0.5 * f64::from(k)) / (ax + cf);
        }
        let erfc = (-(ax * ax)).exp() / (std::f64::consts::PI.sqrt() * (ax + cf));
        1.0 - erfc
    } else {
        1.0
    };
    if x.is_sign_negative() { -mag } else { mag }
}
