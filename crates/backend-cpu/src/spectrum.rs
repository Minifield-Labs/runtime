//! Centered direct transforms with one reusable frame and bounded overlap storage.

use super::{CpuBackend, CpuBuffer, precise::feature, storage::check_finite};
use minifield_engine_api::{CenteredSpectrumSpec, ExecutorError, OperationKind, Result, Shape};

const MAX_SIZE: usize = CenteredSpectrumSpec::MAX_FFT_SIZE as usize;

fn admit(
    cpu: &CpuBackend,
    output: &CpuBuffer,
    input: &CpuBuffer,
    plan: &CpuBuffer,
    spec: CenteredSpectrumSpec,
    channels: u64,
    shape: [u64; 2],
) -> Result<()> {
    cpu.check_unary_output(output, input, Shape::new(&shape)?)?;
    cpu.check_f32_layout(plan)?;
    let source = input.descriptor.layout.shape();
    if source.rank() != 2 || source.dim(1)? != channels {
        return Err(ExecutorError::InvalidShape("centered transform input"));
    }
    if plan.descriptor.layout.shape() != Shape::new(&spec.plan_shape()?)? {
        return Err(ExecutorError::InvalidShape("centered transform plan"));
    }
    if plan.descriptor.allocation == output.descriptor.allocation {
        return Err(ExecutorError::InvalidArgument("plan aliases output"));
    }
    check_finite(&plan.values)?;
    check_finite(&input.values)
}

pub(super) fn centered_spectrum(
    cpu: &CpuBackend,
    output: &mut CpuBuffer,
    input: &CpuBuffer,
    plan: &CpuBuffer,
    spec: CenteredSpectrumSpec,
) -> Result<()> {
    cpu.check_operation(OperationKind::CenteredSpectrum)?;
    let shape = spec.spectrum_shape(input.descriptor.layout.shape().dim(0)?)?;
    admit(cpu, output, input, plan, spec, 1, shape)?;
    let roots = plan.values.as_chunks::<3>().0;
    let size = roots.len();
    let half = size / 2;
    let last = input.len() - 1;
    let mut frame = [0.0; MAX_SIZE];
    for (j, row) in output.values.chunks_exact_mut(size + 2).enumerate() {
        let center = j * spec.hop as usize;
        for (n, &[window, _, _]) in roots.iter().enumerate() {
            // The half-window is shorter than the input, so each side reflects at most once.
            let position = (center + n).abs_diff(half);
            let sample = last - last.abs_diff(position);
            frame[n] = input.values[sample] * window;
        }
        let (real, imag) = row.split_at_mut(half + 1);
        for (k, (re, im)) in real.iter_mut().zip(imag).enumerate() {
            let mut real_sum = 0.0;
            let mut imag_sum = 0.0;
            for (n, &x) in frame[..size].iter().enumerate() {
                let [_, c, s] = roots[k * n % size];
                real_sum += f64::from(x) * f64::from(c);
                imag_sum -= f64::from(x) * f64::from(s);
            }
            *re = feature(real_sum);
            *im = if k == 0 || k == half {
                0.0
            } else {
                feature(imag_sum)
            };
        }
    }
    check_finite(&output.values)
}

pub(super) fn centered_waveform(
    cpu: &CpuBackend,
    output: &mut CpuBuffer,
    input: &CpuBuffer,
    plan: &CpuBuffer,
    spec: CenteredSpectrumSpec,
    magnitude_limit: f32,
) -> Result<()> {
    cpu.check_operation(OperationKind::CenteredWaveform)?;
    let shape = spec.waveform_shape(input.descriptor.layout.shape().dim(0)?, magnitude_limit)?;
    let channels = u64::from(spec.fft_size) + 2;
    admit(cpu, output, input, plan, spec, channels, shape)?;
    let roots = plan.values.as_chunks::<3>().0;
    let size = roots.len();
    let half = size / 2;
    let hop = spec.hop as usize;
    let saturation = magnitude_limit.ln();
    let mut bins = [(0.0, 0.0); MAX_SIZE / 2 + 1];
    let mut overlap = [(0.0, 0.0); MAX_SIZE];
    for (j, row) in input.values.chunks_exact(size + 2).enumerate() {
        let (logs, phases) = row.split_at(half + 1);
        for (bin, (&log, &angle)) in bins.iter_mut().zip(logs.iter().zip(phases)) {
            let magnitude = if log > saturation {
                magnitude_limit
            } else {
                log.exp().min(magnitude_limit)
            };
            let (sin, cos) = angle.sin().sin_cos();
            *bin = (f64::from(magnitude * cos), f64::from(magnitude * sin));
        }
        let start = j * hop;
        let first = half.saturating_sub(start);
        let end = size.min(output.len() + half - start);
        for n in first..end {
            let mut sum = 0.0;
            for (k, &(re, im)) in bins[..=half].iter().enumerate() {
                let [_, c, s] = roots[k * n % size];
                let real = re * f64::from(c);
                sum += if k == 0 || k == half {
                    real
                } else {
                    2.0 * (real - im * f64::from(s))
                };
            }
            let window = f64::from(roots[n][0]);
            let index = start + n - half;
            let slot = &mut overlap[index % size];
            slot.0 += sum / f64::from(spec.fft_size) * window;
            slot.1 += window * window;
            // No later frame covers this hop. The final frame closes all remaining slots.
            if n < hop || start == output.len() {
                if slot.1 == 0.0 {
                    return Err(ExecutorError::BackendFailure("zero window overlap"));
                }
                output.values[index] = feature(slot.0 / slot.1);
                *slot = (0.0, 0.0);
            }
        }
    }
    check_finite(&output.values)
}
