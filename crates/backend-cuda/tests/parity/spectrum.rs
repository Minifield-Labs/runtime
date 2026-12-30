use super::{cuda, read, synth};
use minifield_engine_api::{CenteredSpectrumSpec, InferenceOps, Result, Shape};
use std::f64::consts::{PI, TAU};

fn check(actual: f32, expected: f64) {
    assert!(
        (f64::from(actual) - expected).abs() <= 2e-6 * (1. + expected.abs()),
        "CUDA={actual}, reference={expected}"
    );
}

#[test]
#[ignore = "requires real native CUDA device"]
fn centered_spectrum_and_waveform_match_full_fourier_sums() -> Result<()> {
    let mut gpu = cuda();
    for (fft_size, hop, samples) in [(16, 4, 68), (10, 3, 20)] {
        let spec = CenteredSpectrumSpec { fft_size, hop };
        let n = fft_size as usize;
        let stride = hop as usize;
        let frames = samples / stride + 1;
        let bins = n / 2 + 1;
        let shape = Shape::new(&[frames as u64, (2 * bins) as u64])?;
        let plan = gpu.upload_f32(
            Shape::new(&[u64::from(fft_size), 3])?,
            &spec.coefficients()?,
        )?;
        let mut signal = vec![0.25; samples];
        signal[1] += 2.;
        signal[samples - 2] -= 3.;
        let input = gpu.upload_f32(Shape::new(&[samples as u64, 1])?, &signal)?;
        let mut spectrum = gpu.allocate_f32(shape)?;
        let mut polar = synth(frames * 2 * bins, 17);
        for (k, log) in polar[..bins].iter_mut().enumerate() {
            *log = if k % 2 == 0 { f32::MAX } else { f32::MIN };
        }
        let logits = gpu.upload_f32(shape, &polar)?;
        let len = (frames - 1) * stride;
        let mut waveform = gpu.allocate_f32(Shape::new(&[len as u64, 1])?)?;
        gpu.reset_dispatch_counts();
        gpu.centered_spectrum(&mut spectrum, &input, &plan, spec)?;
        gpu.centered_waveform(&mut waveform, &logits, &plan, spec, 6.)?;
        let counts = gpu.dispatch_counts();
        assert_eq!(counts.get("centered_spectrum"), Some(&1));
        assert_eq!(counts.get("centered_waveform"), Some(&1));

        let padded: Vec<_> = signal[1..=n / 2]
            .iter()
            .rev()
            .chain(&signal)
            .chain(signal.iter().rev().skip(1).take(n / 2))
            .collect();
        let window = |t: usize| (PI * t as f64 / n as f64).sin().powi(2);
        let angle = |t: usize, k: usize| TAU * (t * k) as f64 / n as f64;
        let mut sum = vec![0.; len + n];
        let mut power = vec![0.; len + n];
        let analysis = read(&gpu, &spectrum);
        for (j, row) in analysis.chunks_exact(2 * bins).enumerate() {
            let start = j * stride;
            for k in 0..bins {
                let mut re = 0.;
                let mut im = 0.;
                for t in 0..n {
                    let weighted = f64::from(*padded[start + t]) * window(t);
                    re += weighted * angle(t, k).cos();
                    im -= weighted * angle(t, k).sin();
                }
                check(row[k], re);
                check(row[bins + k], im);
            }
            // Reconstruct the complete conjugate spectrum, counting each endpoint once.
            let frame = &polar[j * 2 * bins..];
            for t in 0..n {
                for k in 0..n {
                    let index = k.min(n - k);
                    let magnitude = f64::from(frame[index]).exp().min(6.);
                    let phase = f64::from(frame[bins + index]).sin();
                    let theta = angle(t, k) + if k < bins { phase } else { -phase };
                    sum[start + t] += window(t) * magnitude * theta.cos() / n as f64;
                }
                power[start + t] += window(t).powi(2);
            }
        }
        for (i, sample) in read(&gpu, &waveform).into_iter().enumerate() {
            let t = i + n / 2;
            check(sample, sum[t] / power[t]);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires real native CUDA device"]
fn centered_spectrum_preflight_preserves_outputs_and_endpoint_faults_propagate() -> Result<()> {
    let mut gpu = cuda();
    let spec = CenteredSpectrumSpec {
        fft_size: 6,
        hop: 2,
    };
    let plan = gpu.upload_f32(Shape::new(&[6, 3])?, &spec.coefficients()?)?;
    let wrong = gpu.allocate_f32(Shape::new(&[3, 6])?)?;
    let shape = Shape::new(&[3, 8])?;
    let mut bins = gpu.upload_f32(shape, &[7.; 24])?;
    let mut samples = gpu.upload_f32(Shape::new(&[4, 1])?, &[9.; 4])?;
    gpu.reset_dispatch_counts();
    assert!(
        gpu.centered_spectrum(&mut bins, &samples, &wrong, spec)
            .is_err()
    );
    assert!(
        gpu.centered_waveform(&mut samples, &bins, &plan, spec, 0.)
            .is_err()
    );
    assert_eq!(gpu.dispatch_total(), 0);
    assert_eq!(read(&gpu, &bins), [7.; 24]);
    assert_eq!(read(&gpu, &samples), [9.; 4]);

    let mut polar = [0.; 24];
    polar[0] = f32::INFINITY;
    polar[23] = f32::NAN;
    let invalid = gpu.upload_f32(shape, &polar)?;
    gpu.centered_waveform(&mut samples, &invalid, &plan, spec, 2.)?;
    let result = read(&gpu, &samples);
    assert!(!result[0].is_finite() && !result[3].is_finite());
    Ok(())
}
