//! Contiguous row activations, L2 normalization and channel modulation.

use super::{CpuBackend, CpuBuffer, storage::check_finite};
use minifield_engine_api::{
    ExecutorError, OperationKind, Result, RowModulation, Shape, SignalActivation,
};

fn row_width(
    cpu: &CpuBackend,
    op: OperationKind,
    output: &CpuBuffer,
    input: &CpuBuffer,
) -> Result<usize> {
    cpu.check_operation(op)?;
    let shape = input.descriptor.layout.shape();
    if shape.rank() != 2 {
        return Err(ExecutorError::InvalidShape("expected a row matrix"));
    }
    cpu.check_unary_output(output, input, shape)?;
    usize::try_from(shape.dim(1)?).map_err(|_| ExecutorError::Overflow("row width exceeds usize"))
}

pub(super) fn prefix_min_rows(
    cpu: &CpuBackend,
    output: &mut CpuBuffer,
    input: &CpuBuffer,
    rows: u64,
) -> Result<()> {
    let width = row_width(cpu, OperationKind::PrefixMinRows, output, input)?;
    if rows == 0 || rows > input.descriptor.layout.shape().dim(0)? {
        return Err(ExecutorError::InvalidShape("invalid minimum prefix length"));
    }
    let rows = usize::try_from(rows)
        .map_err(|_| ExecutorError::Overflow("minimum prefix exceeds usize"))?;
    check_finite(&input.values)?;

    // Reduce into the first output row. Strict comparison retains the first signed zero.
    let (prefix, tail) = output.values.split_at_mut(rows * width);
    let (minima, repeats) = prefix.split_at_mut(width);
    let (first, remaining) = input.values.split_at(width);
    minima.copy_from_slice(first);
    for row in remaining.chunks_exact(width) {
        for (minimum, &value) in minima.iter_mut().zip(row) {
            if value < *minimum {
                *minimum = value;
            }
        }
    }
    for row in repeats.chunks_exact_mut(width) {
        row.copy_from_slice(minima);
    }
    tail.copy_from_slice(&input.values[prefix.len()..]);
    Ok(())
}

fn operand(cpu: &CpuBackend, output: &CpuBuffer, value: &CpuBuffer, shape: Shape) -> Result<()> {
    cpu.check_f32_layout(value)?;
    if value.descriptor.layout.shape() != shape {
        return Err(ExecutorError::InvalidShape("row operand shape mismatch"));
    }
    if value.descriptor.allocation == output.descriptor.allocation {
        return Err(ExecutorError::InvalidArgument("row operand aliases output"));
    }
    Ok(())
}

fn check_epsilon(epsilon: f32) -> Result<()> {
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(ExecutorError::InvalidArgument(
            "row epsilon must be finite and positive",
        ));
    }
    Ok(())
}

fn apply(output: &mut [f32], input: &[f32], activate: impl Fn(f32) -> f32) {
    for (dst, &x) in output.iter_mut().zip(input) {
        *dst = activate(x);
    }
}

pub(super) fn signal_rows(
    cpu: &CpuBackend,
    output: &mut CpuBuffer,
    input: &CpuBuffer,
    activation: &SignalActivation<'_, CpuBuffer>,
) -> Result<()> {
    row_width(cpu, OperationKind::SignalRows, output, input)?;
    match *activation {
        SignalActivation::LeakyRelu { negative_slope } => {
            if !negative_slope.is_finite() || negative_slope < 0.0 {
                return Err(ExecutorError::InvalidArgument(
                    "negative slope must be finite and nonnegative",
                ));
            }
            apply(&mut output.values, &input.values, |x| {
                if x < 0.0 { x * negative_slope } else { x }
            });
        }
        SignalActivation::Tanh => {
            check_finite(&input.values)?;
            apply(&mut output.values, &input.values, f32::tanh);
        }
        SignalActivation::Mish => apply(&mut output.values, &input.values, |x| {
            let softplus = x.max(0.0) + (-x.abs()).exp().ln_1p();
            x * softplus.tanh()
        }),
        SignalActivation::GeluTanh => apply(&mut output.values, &input.values, |x| {
            let inner = std::f32::consts::FRAC_2_PI.sqrt() * (x + 0.044_715 * x * x * x);
            0.5 * x * (1.0 + inner.tanh())
        }),
        SignalActivation::Snake { alpha, epsilon } => {
            check_epsilon(epsilon)?;
            let channels = Shape::new(&[input.descriptor.layout.shape().dim(1)?])?;
            operand(cpu, output, alpha, channels)?;
            for ((dst, &x), &a) in output
                .values
                .iter_mut()
                .zip(&input.values)
                .zip(alpha.values.iter().cycle())
            {
                let sine = (a * x).sin();
                *dst = x + sine * sine / (a + epsilon);
            }
        }
    }
    check_finite(&output.values)
}

fn peak(row: &[f32]) -> f32 {
    row.iter().fold(0.0_f32, |max, x| max.max(x.abs()))
}

pub(super) fn normalize_rows(
    cpu: &CpuBackend,
    output: &mut CpuBuffer,
    input: &CpuBuffer,
    epsilon: f32,
) -> Result<()> {
    let width = row_width(cpu, OperationKind::NormalizeRows, output, input)?;
    check_epsilon(epsilon)?;
    for (dst, row) in output
        .values
        .chunks_exact_mut(width)
        .zip(input.values.chunks_exact(width))
    {
        // Divide before squaring and keep the norm factored: even the norm
        // itself can exceed F32, while every normalized value is bounded.
        let max = peak(row);
        if max == 0.0 {
            apply(dst, row, |x| x / epsilon);
            continue;
        }
        let norm = row.iter().map(|x| (x / max).powi(2)).sum::<f32>().sqrt();
        if max < epsilon && max * norm < epsilon {
            apply(dst, row, |x| x / epsilon);
        } else {
            apply(dst, row, |x| (x / max) / norm);
        }
    }
    check_finite(&output.values)
}

pub(super) fn modulate_rows(
    cpu: &CpuBackend,
    output: &mut CpuBuffer,
    input: &CpuBuffer,
    mode: &RowModulation<'_, CpuBuffer>,
) -> Result<()> {
    let width = row_width(cpu, OperationKind::ModulateRows, output, input)?;
    let shape = input.descriptor.layout.shape();
    let channels = Shape::new(&[shape.dim(1)?])?;
    match *mode {
        RowModulation::Normalize {
            shift,
            scale,
            epsilon,
        } => {
            check_epsilon(epsilon)?;
            operand(cpu, output, shift, channels)?;
            operand(cpu, output, scale, channels)?;
            #[expect(clippy::cast_precision_loss, reason = "LayerNorm uses an F32 divisor")]
            let count = width as f32;
            for (dst, row) in output
                .values
                .chunks_exact_mut(width)
                .zip(input.values.chunks_exact(width))
            {
                // Center around a sample before summing. Rescale extreme rows
                // by an exact power of two to leave headroom for squared deviations.
                let factor = if peak(row) > 2.0_f32.powi(45) {
                    2.0_f32.powi(-88)
                } else {
                    1.0
                };
                let anchor = row[0] * factor;
                let mean = row.iter().map(|x| x * factor - anchor).sum::<f32>() / count;
                let centered = |x: f32| x * factor - anchor - mean;
                let variance = row.iter().map(|&x| centered(x).powi(2)).sum::<f32>() / count;
                let denom = variance + epsilon * factor * factor;
                // A scaled constant row may also have underflowed epsilon.
                let inv = if denom == 0.0 {
                    0.0
                } else {
                    denom.sqrt().recip()
                };
                for (i, value) in dst.iter_mut().enumerate() {
                    *value = centered(row[i]) * inv * (1.0 + scale.values[i]) + shift.values[i];
                }
            }
        }
        RowModulation::Residual { skip, gate } => {
            operand(cpu, output, skip, shape)?;
            operand(cpu, output, gate, channels)?;
            for (((dst, &x), &base), &gain) in output
                .values
                .iter_mut()
                .zip(&input.values)
                .zip(&skip.values)
                .zip(gate.values.iter().cycle())
            {
                *dst = base + gain * x;
            }
        }
    }
    check_finite(&output.values)
}
