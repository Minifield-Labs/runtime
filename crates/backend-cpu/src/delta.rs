//! Finite causal history and per-head matrix updates.

use super::{CpuBackend, CpuBuffer, storage::check_finite};
use minifield_engine_api::{
    DeltaSpec, DeltaStep, ExecutorError, FilterStep, OperationKind, Result, Shape,
};

fn input(cpu: &CpuBackend, buffer: &CpuBuffer, shape: Shape) -> Result<()> {
    cpu.check_f32_layout(buffer)?;
    if buffer.descriptor.layout.shape() != shape {
        return Err(ExecutorError::InvalidShape(
            "unexpected causal operand shape",
        ));
    }
    check_finite(&buffer.values)
}

fn extent(n: u64) -> Result<usize> {
    usize::try_from(n).map_err(|_| ExecutorError::Overflow("causal extent exceeds usize"))
}

fn sigmoid(x: f32) -> f32 {
    if x < 0.0 {
        let numerator = x.exp();
        numerator / (1.0 + numerator)
    } else {
        (1.0 + (-x).exp()).recip()
    }
}

pub(super) fn filter(
    cpu: &CpuBackend,
    out: &mut CpuBuffer,
    op: FilterStep<'_, CpuBuffer>,
) -> Result<()> {
    cpu.check_operation(OperationKind::CausalDepthwiseSilu)?;
    let FilterStep {
        raw,
        taps,
        prior,
        next,
    } = op;
    let shape = raw.descriptor.layout.shape();
    let rows = shape.dim(0)?;
    let channels = shape.dim(1)?;
    let width = taps.descriptor.layout.shape().dim(1)?;
    if rows == 0 || channels == 0 || width == 0 {
        return Err(ExecutorError::InvalidShape("empty causal filter"));
    }
    let history = Shape::new(&[width - 1, channels])?;
    input(cpu, raw, Shape::new(&[rows, channels])?)?;
    input(cpu, taps, Shape::new(&[channels, width])?)?;
    input(cpu, prior, history)?;
    cpu.check_output_layout(out, shape)?;
    cpu.check_output_layout(next, history)?;

    let channels = extent(channels)?;
    let width = extent(width)?;
    for (t, row) in out.values.chunks_exact_mut(channels).enumerate() {
        for (c, (dst, weights)) in row
            .iter_mut()
            .zip(taps.values.chunks_exact(width))
            .enumerate()
        {
            let mut sum = 0.0;
            for (j, &weight) in weights.iter().enumerate() {
                let sample = if t + j < width - 1 {
                    prior.values[(t + j) * channels + c]
                } else {
                    raw.values[(t + j - (width - 1)) * channels + c]
                };
                sum += weight * sample;
            }
            *dst = sum * sigmoid(sum);
        }
    }
    check_finite(&out.values)?;
    let kept = prior.len().saturating_sub(raw.len());
    let (old, new) = next.values.split_at_mut(kept);
    old.copy_from_slice(&prior.values[prior.len() - kept..]);
    new.copy_from_slice(&raw.values[raw.len() - new.len()..]);
    Ok(())
}

fn inverse_norm(row: &[f32], epsilon: f32) -> Result<f32> {
    let norm = row.iter().map(|x| x * x).sum::<f32>() + epsilon;
    check_finite(&[norm])?;
    Ok(norm.sqrt().recip())
}

pub(super) fn update(
    cpu: &CpuBackend,
    out: &mut CpuBuffer,
    op: DeltaStep<'_, CpuBuffer>,
    spec: DeltaSpec,
) -> Result<()> {
    cpu.check_operation(OperationKind::GatedDelta)?;
    let rows = op.filtered.descriptor.layout.shape().dim(0)?;
    if rows == 0 {
        return Err(ExecutorError::InvalidShape("empty delta input"));
    }
    let heads = u64::from(spec.value().heads());
    let gates = Shape::new(&[rows, heads])?;
    let params = Shape::new(&[heads])?;
    let matrix = Shape::new(&[
        heads * u64::from(spec.key().head_dim()),
        u64::from(spec.value().head_dim()),
    ])?;
    input(cpu, op.filtered, Shape::new(&[rows, spec.channels()])?)?;
    input(cpu, op.step, gates)?;
    input(cpu, op.mix, gates)?;
    input(cpu, op.log_rate, params)?;
    input(cpu, op.step_bias, params)?;
    input(cpu, op.prior, matrix)?;
    cpu.check_output_layout(op.next, matrix)?;
    cpu.check_output_layout(out, Shape::new(&[rows, spec.value().packed_width()?])?)?;

    let key_width = spec.key().head_dim() as usize;
    let value_width = spec.value().head_dim() as usize;
    let key_block = extent(spec.key().packed_width()?)?;
    let group = (spec.value().heads() / spec.key().heads()) as usize;
    let heads = extent(heads)?;
    // Convert both halves exactly before rounding the width to F32.
    let [hi, mid_hi, mid_lo, lo] = spec.key().head_dim().to_be_bytes();
    let width = f32::from(u16::from_be_bytes([hi, mid_hi])) * 65_536.0
        + f32::from(u16::from_be_bytes([mid_lo, lo]));
    let divisor = width.sqrt();
    let next = op.next;
    let channels = extent(spec.channels())?;
    for (t, row) in op.filtered.values.chunks_exact(channels).enumerate() {
        let (queries, rest) = row.split_at(key_block);
        let (keys, values) = rest.split_at(key_block);
        for (h, value) in values.chunks_exact(value_width).enumerate() {
            let offset = (h / group) * key_width;
            let query = &queries[offset..offset + key_width];
            let key = &keys[offset..offset + key_width];
            let query_scale = inverse_norm(query, spec.l2_epsilon())?;
            let key_scale = inverse_norm(key, spec.l2_epsilon())?;
            let index = t * heads + h;
            let step = op.step.values[index] + op.step_bias.values[h];
            let softplus = step.max(0.0) + (-step.abs()).exp().ln_1p();
            let exponent = -op.log_rate.values[h].exp() * softplus;
            check_finite(&[step, exponent])?;
            let decay = exponent.exp();
            let beta = sigmoid(op.mix.values[index]);
            let start = h * key_width * value_width;
            let state = &mut next.values[start..start + key_width * value_width];
            let output = &mut out.values[index * value_width..(index + 1) * value_width];
            if t == 0 {
                for (cell, old) in state.iter_mut().zip(&op.prior.values[start..]) {
                    *cell = old * decay;
                }
            } else {
                for cell in &mut *state {
                    *cell *= decay;
                }
            }
            // Reuse the output for prediction and correction before the final read.
            project(output, state, key.iter().map(|x| x * key_scale));
            for (correction, &target) in output.iter_mut().zip(value) {
                *correction = beta * (target - *correction);
            }
            for (memory, &component) in state.chunks_exact_mut(value_width).zip(key) {
                let normalized = component * key_scale;
                for (cell, &correction) in memory.iter_mut().zip(&*output) {
                    *cell += normalized * correction;
                }
            }
            project(
                output,
                state,
                query.iter().map(|x| x * query_scale / divisor),
            );
        }
    }
    check_finite(&out.values)
}

fn project(output: &mut [f32], state: &[f32], components: impl Iterator<Item = f32>) {
    output.fill(0.0);
    for (memory, component) in state.chunks_exact(output.len()).zip(components) {
        for (result, &cell) in output.iter_mut().zip(memory) {
            *result += component * cell;
        }
    }
}
