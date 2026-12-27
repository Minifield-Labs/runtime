use std::f64::consts::TAU;

use super::{IstftPlan, Samples, StreamingIstft};
use crate::codec::wav::{wav_sizes, write_wav_i16};
use crate::session::schema::Spectrum;
use minifield_engine_api::{ExecutorError, Result};

#[test]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn streaming_istft_reconstructs_sine_wave_and_exact_frame_length() -> Result<()> {
    let (n, hop, frames) = (1280_usize, 320_usize, 12_usize);
    let mut plan = IstftPlan::new(1280, 320)?;
    let mut stream = plan.start();
    let mut output = Samples::new(frames * hop);
    let signal: Vec<f64> = (0..frames * hop + n)
        .map(|i| (TAU * 16.0 * i as f64 / n as f64).cos())
        .collect();

    // Independent forward DFT of a periodic Hann-windowed cosine.
    let bins = n / 2 + 1;
    let mut spectrum = vec![0.0; 2 * bins];
    for frame in 0..frames {
        for k in 0..bins {
            let mut real = 0.0;
            let mut imaginary = 0.0;
            for i in 0..n {
                let window = 0.5 * (1.0 - (TAU * i as f64 / n as f64).cos());
                let sample = signal[frame * hop + i] * window;
                let angle = -TAU * k as f64 * i as f64 / n as f64;
                real += sample * angle.cos();
                imaginary += sample * angle.sin();
            }
            spectrum[k] = real.hypot(imaginary).max(1e-12).ln() as f32;
            spectrum[bins + k] = imaginary.atan2(real) as f32;
        }
        plan.process(&mut stream, Spectrum::Polar, &spectrum, &mut output)?;
    }
    let mut pcm = output.floats;
    pcm.extend(stream.finish()?.floats);
    assert_eq!(pcm.len(), frames * hop);
    let pad = (n - hop) / 2;
    for i in 640..pcm.len() - 640 {
        let want = signal[i + pad] as f32;
        assert!(
            (pcm[i] - want).abs() < 1e-4,
            "iSTFT mismatch at {i}: got {} want {want}",
            pcm[i]
        );
    }
    Ok(())
}

#[test]
fn single_speech_frame_emits_1920_samples_80ms() -> Result<()> {
    let mut plan = IstftPlan::new(1280, 320)?;
    let mut stream = plan.start();
    let mut frame = vec![0.0; 1282];
    frame[..641].fill(-10.0);
    let mut output = Samples::new(1920);
    for _ in 0..6 {
        plan.process(&mut stream, Spectrum::Polar, &frame, &mut output)?;
    }
    let tail = stream.finish()?;
    assert_eq!(output.floats.len() + tail.floats.len(), 1920);
    assert_eq!(output.pcm.len() + tail.pcm.len(), 1920);
    Ok(())
}

// Evaluate the real series directly from positive frequencies, with no FFT,
// reflection, streaming buffer or hop-by-hop trimming shared with the decoder.
#[allow(clippy::cast_precision_loss)]
fn reference(frames: &[Vec<f32>], n: usize, hop: usize) -> Vec<f64> {
    let mut samples = vec![0.0; n + (frames.len() - 1) * hop];
    let mut weights = vec![0.0; samples.len()];
    for (row, frame) in frames.iter().enumerate() {
        let (real, imag) = frame.split_at(n / 2 + 1);
        for t in 0..n {
            let phase = TAU * t as f64 / n as f64;
            let window = 0.5 - 0.5 * phase.cos();
            let mut sum = f64::from(real[0]);
            for k in 1..real.len() {
                let angle = phase * k as f64;
                if 2 * k == n {
                    sum += f64::from(real[k]) * angle.cos();
                } else {
                    sum +=
                        2.0 * (f64::from(real[k]) * angle.cos() - f64::from(imag[k]) * angle.sin());
                }
            }
            samples[row * hop + t] += sum / n as f64 * window;
            weights[row * hop + t] += window * window;
        }
    }
    let start = (n - hop) / 2;
    (start..start + frames.len() * hop)
        .map(|i| {
            if weights[i] > 1e-8 {
                samples[i] / weights[i]
            } else {
                samples[i]
            }
        })
        .collect()
}

fn synthesize(
    plan: &mut IstftPlan,
    stream: &mut StreamingIstft,
    frames: &[Vec<f32>],
) -> Result<Samples> {
    let mut result = Samples::new(0);
    for frame in frames {
        plan.process(stream, Spectrum::Cartesian, frame, &mut result)?;
    }
    Ok(result)
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn inverse_matches_direct_dft_and_split_stream_is_bit_exact() -> Result<()> {
    for (n, hop) in [(8, 2), (7, 2), (15, 4), (18, 5), (20, 3), (11, 11), (2, 1)] {
        let mut plan = IstftPlan::new(n, hop)?;
        let frames: Vec<Vec<f32>> = (0..7)
            .map(|row| {
                (0..2 * (n / 2 + 1))
                    .map(|i| ((i * 11 + row * 3) % 23) as f32 * 0.03125 - 0.23)
                    .collect()
            })
            .collect();
        let mut stream = plan.start();
        let mut whole = synthesize(&mut plan, &mut stream, &frames)?;
        let tail = stream.finish()?;
        whole.floats.extend(tail.floats);
        whole.pcm.extend(tail.pcm);
        assert!(stream.finish()?.pcm.is_empty());
        assert!(synthesize(&mut plan, &mut stream, &frames[..1]).is_err());
        let expected = reference(&frames, n as usize, hop as usize);
        assert_eq!(whole.floats.len(), expected.len());
        for (i, (&actual, want)) in whole.floats.iter().zip(expected).enumerate() {
            assert!(
                (f64::from(actual) - want).abs() < 1e-5,
                "N={n} L={hop} sample {i}: {actual} vs {want}"
            );
        }

        let mut split = plan.start();
        let mut first = synthesize(&mut plan, &mut split, &frames[..2])?;
        let mut saved = split.clone();
        synthesize(&mut plan, &mut split, &frames[..1])?;
        split.finish()?;
        let rest = synthesize(&mut plan, &mut saved, &frames[2..])?;
        let tail = saved.finish()?;
        first.pcm.extend(rest.pcm);
        first.pcm.extend(tail.pcm);
        first.floats.extend(rest.floats);
        first.floats.extend(tail.floats);
        assert_eq!(first.pcm, whole.pcm);
        assert!(
            first
                .floats
                .iter()
                .map(|x| x.to_bits())
                .eq(whole.floats.iter().map(|x| x.to_bits()))
        );
    }
    Ok(())
}

#[test]
fn shorter_than_left_trim_flushes_only_decoded_samples() -> Result<()> {
    let mut plan = IstftPlan::new(8, 2)?;
    let mut empty = plan.start();
    assert!(empty.finish()?.pcm.is_empty());
    let frames = [vec![1.0, -0.4, 0.5, 0.1, 0.3, 1.0, -0.2, 0.0, 0.2, 1.0]];
    let mut stream = plan.start();
    assert!(synthesize(&mut plan, &mut stream, &frames)?.pcm.is_empty());
    let tail = stream.finish()?;
    assert_eq!(tail.pcm.len(), 2);
    for (sample, want) in tail.floats.iter().zip(reference(&frames, 8, 2)) {
        assert!((f64::from(*sample) - want).abs() < 1e-6);
    }
    assert!(stream.finish()?.floats.is_empty());
    Ok(())
}

#[test]
fn rejects_bad_geometry_frames_and_nonfinite_synthesis() -> Result<()> {
    for (n, hop) in [(0, 1), (1, 1), (8, 0), (8, 9)] {
        assert!(IstftPlan::new(n, hop).is_err());
    }
    let mut plan = IstftPlan::new(8, 2)?;
    let mut stream = plan.start();
    let mut output = Samples::new(0);
    assert!(
        plan.process(&mut stream, Spectrum::Polar, &[0.0; 9], &mut output)
            .is_err()
    );
    let mut invalid = [0.0; 10];
    invalid[5] = f32::NAN;
    assert!(
        plan.process(&mut stream, Spectrum::Cartesian, &invalid, &mut output)
            .is_err()
    );
    invalid[5] = 0.0;
    invalid[1] = f32::MAX;
    assert!(
        plan.process(&mut stream, Spectrum::Polar, &invalid, &mut output)
            .is_err()
    );
    // Finite bins can still overflow the single-precision window normalization.
    let mut plan = IstftPlan::new(8, 8)?;
    let mut stream = plan.start();
    assert!(
        plan.process(&mut stream, Spectrum::Cartesian, &invalid, &mut output)
            .is_err()
    );
    Ok(())
}

#[test]
fn clips_and_rounds_pcm_once_then_writes_exact_mono_wav() -> Result<()> {
    let mut samples = Samples::new(7);
    for value in [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0] {
        samples.push(value)?;
    }
    assert_eq!(
        samples.pcm,
        [-32767, -32767, -16384, 0, 16384, 32767, 32767]
    );
    assert!(samples.push(f32::INFINITY).is_err());
    let wav = write_wav_i16(&samples.pcm, 8000)?;
    assert_eq!(wav.len(), 44 + 14);
    assert_eq!(
        &wav[..44],
        b"RIFF\x32\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x40\x1f\0\0\x80\x3e\0\0\x02\0\x10\0data\x0e\0\0\0"
    );
    let expected: Vec<_> = samples.pcm.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(&wav[44..], expected);
    assert_eq!(&write_wav_i16(&[i16::MIN], 1)?[44..], &[0, 128]);
    Ok(())
}

#[test]
fn rejects_unrepresentable_wave_headers_before_copying_pcm() {
    assert!(write_wav_i16(&[], 0).is_err());
    assert!(matches!(
        write_wav_i16(&[], u32::MAX / 2 + 1),
        Err(ExecutorError::Overflow(_))
    ));
    assert!(matches!(
        wav_sizes((u32::MAX as usize - 36) / 2 + 1),
        Err(ExecutorError::Overflow(_))
    ));
    assert!(matches!(
        wav_sizes(usize::MAX),
        Err(ExecutorError::Overflow(_))
    ));
}
