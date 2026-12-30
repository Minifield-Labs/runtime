//! Double-precision temporal intermediates and continuous phase storage.

use super::{CpuBackend, CpuBuffer, storage::check_finite};
use minifield_engine_api::{
    DType, ExecutorError, HarmonicSource, HarmonicSpec, OperationKind, PreciseMode,
    PreciseTemporal, Result,
};

fn index(value: u64) -> Result<usize> {
    usize::try_from(value).map_err(|_| ExecutorError::Overflow("temporal index exceeds usize"))
}

fn admit<'a>(
    cpu: &CpuBackend,
    outputs: &[&CpuBuffer],
    inputs: impl IntoIterator<Item = &'a CpuBuffer>,
) -> Result<()> {
    for (i, output) in outputs.iter().enumerate() {
        cpu.check_buffer_layout(output)?;
        output.check_writable()?;
        if outputs[..i]
            .iter()
            .any(|other| other.descriptor.allocation == output.descriptor.allocation)
        {
            return Err(ExecutorError::InvalidArgument("aliased temporal outputs"));
        }
    }
    for input in inputs {
        cpu.check_buffer_layout(input)?;
        if outputs
            .iter()
            .any(|out| out.descriptor.allocation == input.descriptor.allocation)
        {
            return Err(ExecutorError::InvalidArgument("aliased temporal input"));
        }
    }
    Ok(())
}

pub(super) fn feature(value: f64) -> f32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "round once to feature precision"
    )]
    {
        value as f32
    }
}

pub(super) fn precise_temporal(
    cpu: &CpuBackend,
    output: &mut CpuBuffer,
    step: &PreciseTemporal<'_, CpuBuffer>,
) -> Result<()> {
    cpu.check_operation(OperationKind::PreciseTemporal)?;
    let geometry = step.validate(output, CpuBuffer::descriptor)?;
    let gain = match step.mode {
        PreciseMode::NormalizedElu { gain, .. } => Some(gain),
        PreciseMode::Absolute => None,
    };
    admit(
        cpu,
        &[output],
        [step.input, step.weight, step.bias].into_iter().chain(gain),
    )?;
    check_finite(&step.bias.values)?;
    check_finite(&step.weight.values)?;
    let channels = index(geometry.channels)?;
    let outputs = index(geometry.outputs)?;
    let bytes = step.input.bytes.as_chunks::<8>().0;
    if bytes.iter().any(|&b| !f64::from_le_bytes(b).is_finite()) {
        return Err(ExecutorError::BackendFailure("non-finite temporal input"));
    }
    match step.mode {
        PreciseMode::Absolute => {
            let weights = step.weight.values.chunks_exact(channels);
            for (dst, row) in output
                .values
                .chunks_exact_mut(outputs)
                .zip(bytes.chunks_exact(channels))
            {
                for ((y, w), &bias) in dst.iter_mut().zip(weights.clone()).zip(&step.bias.values) {
                    let dot: f64 = row
                        .iter()
                        .zip(w)
                        .map(|(&x, &a)| f64::from_le_bytes(x) * f64::from(a))
                        .sum();
                    *y = feature((dot + f64::from(bias)).abs());
                }
            }
            check_finite(&output.values)
        }
        PreciseMode::NormalizedElu { gain, window } => {
            check_finite(&step.input.values)?;
            check_finite(&gain.values)?;
            let weights = step
                .weight
                .values
                .chunks_exact(step.weight.values.len() / outputs);
            // Every finite, nonzero F32 row has a positive finite squared norm in F64.
            if weights.clone().any(|w| w.iter().all(|&x| x == 0.0)) {
                return Err(ExecutorError::InvalidArgument("zero temporal direction"));
            }
            let dst = output.bytes.as_chunks_mut::<8>().0;
            for (out_index, direction) in weights.enumerate() {
                let norm = direction
                    .iter()
                    .map(|&x| f64::from(x).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let scale = f64::from(gain.values[out_index]) / norm;
                for (u, row) in (0..geometry.output_rows).zip(dst.chunks_exact_mut(outputs)) {
                    let mut sum = 0.0;
                    let taps = direction.chunks_exact(channels);
                    for (k, tap) in (0..window.kernel).zip(taps) {
                        // output_rows bounds even the last dilated tap within the padded extent.
                        let position = u * window.stride + k * window.dilation;
                        let Some(offset) = position.checked_sub(window.pad_left) else {
                            continue;
                        };
                        let source = offset / window.repeat;
                        if source >= geometry.rows {
                            break;
                        }
                        let start = index(source)? * channels;
                        for (i, &coefficient) in (start..).zip(tap) {
                            let x = if geometry.input_dtype == DType::F32 {
                                f64::from(step.input.values[i])
                            } else {
                                f64::from_le_bytes(bytes[i])
                            };
                            sum += x * (f64::from(coefficient) * scale);
                        }
                    }
                    sum += f64::from(step.bias.values[out_index]);
                    if !sum.is_finite() {
                        return Err(ExecutorError::BackendFailure("non-finite temporal result"));
                    }
                    row[out_index] = if sum < 0.0 { sum.exp_m1() } else { sum }.to_le_bytes();
                }
            }
            Ok(())
        }
    }
}

pub(super) fn harmonic_source(
    cpu: &CpuBackend,
    output: &mut CpuBuffer,
    source: HarmonicSource<'_, CpuBuffer>,
    spec: HarmonicSpec,
) -> Result<()> {
    cpu.check_operation(OperationKind::HarmonicSource)?;
    let geometry = source.validate(output, spec, CpuBuffer::descriptor)?;
    let HarmonicSource {
        pitch,
        noise,
        prior,
        next,
        ..
    } = source;
    admit(
        cpu,
        &[output, next],
        [pitch, noise].into_iter().chain(prior),
    )?;
    let prior = prior.map(|p| p.bytes.as_chunks::<8>().0);
    if prior.is_some_and(|phase| {
        phase
            .iter()
            .any(|&x| !(0.0..1.0).contains(&f64::from_le_bytes(x)))
    }) {
        return Err(ExecutorError::InvalidArgument("invalid harmonic phase"));
    }
    let partials = index(geometry.partials)?;
    let hop = index(u64::from(spec.hop))?;
    let first = index(geometry.sample_offset % geometry.noise_rows)?;
    let noise_rows = index(geometry.noise_rows)?;
    #[expect(
        clippy::cast_precision_loss,
        reason = "phase increments use F32 operands"
    )]
    let rate = spec.sample_rate as f32;
    #[expect(
        clippy::cast_precision_loss,
        reason = "validated partial numbers are exact in F32"
    )]
    let highest = partials as f32;
    if pitch
        .values
        .iter()
        .any(|&x| x < 0.0 || !(x * highest).is_finite())
    {
        return Err(ExecutorError::InvalidArgument("invalid harmonic frequency"));
    }
    let unvoiced = spec.amplitude / spec.unvoiced_divisor;
    for (h, state) in next.bytes.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        #[expect(
            clippy::cast_precision_loss,
            reason = "validated partial numbers are exact in F32"
        )]
        let harmonic = (h + 1) as f32;
        let initial = prior.map_or(0.0, |phase| f64::from_le_bytes(phase[h]));
        let mut sum = 0.0;
        let mut phase = initial;
        let mut cursor = first;
        let blocks = output.values.chunks_exact_mut(hop * partials);
        for (&frequency, block) in pitch.values.iter().zip(blocks) {
            let increment = (frequency * harmonic / rate).fract();
            sum += f64::from(increment);
            phase = (initial + f64::from(spec.hop) * sum).fract();
            let (tone, scale) = if frequency > spec.voiced_threshold {
                let sine = feature((std::f64::consts::TAU * phase).sin());
                (sine * spec.amplitude, spec.voiced_noise)
            } else {
                (0.0, unvoiced)
            };
            for row in block.chunks_exact_mut(partials) {
                row[h] = tone + scale * noise.values[cursor * partials + h];
                cursor += 1;
                if cursor == noise_rows {
                    cursor = 0;
                }
            }
        }
        *state = phase.to_le_bytes();
    }
    check_finite(&output.values)
}
