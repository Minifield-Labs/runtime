use super::{CpuBackend, cuda, limits, read, wait};
use minifield_engine_api::{
    AllocationClass, DType, HarmonicSource, HarmonicSpec, InferenceOps, PreciseMode,
    PreciseTemporal, RangedWeightOps, Result, Shape, SignalActivation, TemporalWindowSpec,
    WeightChunk,
};

fn check(actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() <= 3e-7 * (1. + expected.abs()),
        "{actual} vs {expected}"
    );
}

#[test]
#[ignore = "requires real native CUDA device"]
fn chained_filters_preserve_small_residuals() -> Result<()> {
    let mut gpu = cuda();
    let rows = Shape::new(&[3, 2])?;
    let bytes = Shape::new(&[3, 16])?;
    let channels = Shape::new(&[2])?;
    let taps = Shape::new(&[2, 4])?;
    let tiny = 2_f32.powi(-26);
    let input = gpu.upload_f32(rows, &[1., tiny, -1., 0., 0., 1.])?;
    let right = TemporalWindowSpec {
        kernel: 2,
        stride: 1,
        dilation: 1,
        repeat: 1,
        pad_left: 0,
        pad_right: 1,
    };
    let direction = gpu.upload_f32(taps, &[3., 4., 0., 0., 0., 3., 4., 0.])?;
    let gain = gpu.upload_f32(channels, &[2.5, 1.25])?;
    let bias = gpu.upload_f32(channels, &[0., -0.25])?;
    let first = || PreciseTemporal {
        input: &input,
        weight: &direction,
        bias: &bias,
        mode: PreciseMode::NormalizedElu {
            gain: &gain,
            window: right,
        },
    };
    let mut writer = gpu.begin_weight(bytes, DType::U8)?;
    wait(gpu.append_weight(&mut writer, 0, WeightChunk::U8(&[0; 48]))?);
    let mut immutable = gpu.finish_weight(writer)?;
    let mut hidden = gpu.allocate_u8_classified(bytes, AllocationClass::Scratch)?;
    let mut filtered = gpu.allocate_u8_classified(bytes, AllocationClass::Scratch)?;
    let mut output = gpu.upload_f32(rows, &[9.; 6])?;
    let scale = 16_777_216.;
    let projection = gpu.upload_f32(Shape::new(&[2, 2])?, &[scale, 0., 0.5, -1.])?;
    let offset = gpu.upload_f32(channels, &[-3. * scale, -0.375])?;
    let absolute = |input| PreciseTemporal {
        input,
        weight: &projection,
        bias: &offset,
        mode: PreciseMode::Absolute,
    };
    gpu.reset_dispatch_counts();
    assert!(gpu.precise_temporal(&mut immutable, first()).is_err());
    assert!(gpu.precise_temporal(&mut output, absolute(&input)).is_err());
    assert_eq!(gpu.dispatch_total(), 0);
    assert_eq!(read(&gpu, &output), [9.; 6]);

    gpu.precise_temporal(&mut hidden, first())?;
    let left = TemporalWindowSpec {
        pad_left: 1,
        pad_right: 0,
        ..right
    };
    let mix = gpu.upload_f32(taps, &[0., 0., 3., 0., 3., 0., 0., 4.])?;
    let level = gpu.upload_f32(channels, &[2., 2.5])?;
    let shift = gpu.upload_f32(channels, &[0., 0.125])?;
    gpu.precise_temporal(
        &mut filtered,
        PreciseTemporal {
            input: &hidden,
            weight: &mix,
            bias: &shift,
            mode: PreciseMode::NormalizedElu {
                gain: &level,
                window: left,
            },
        },
    )?;
    gpu.precise_temporal(&mut output, absolute(&filtered))?;
    let actual = read(&gpu, &output);
    // Each direction has norm 5 except the single coefficient of norm 3.
    let elu = |x: f64| if x < 0. { x.exp_m1() } else { x };
    let direct = [1.5 + 2. * f64::from(tiny), elu(-1.5), 2.];
    let forward = [elu(0.75 * f64::from(tiny) - 1.25), elu(-0.25), 0.5];
    for i in 0..3 {
        let previous = if i == 0 { 0. } else { direct[i - 1] };
        let x = elu(2. * direct[i]);
        let y = elu(1.5 * previous + 2. * forward[i] + 0.125);
        check(actual[2 * i], ((x - 3.).abs() * f64::from(scale)) as f32);
        check(actual[2 * i + 1], (0.5 * x - y - 0.375).abs() as f32);
    }
    let narrowed = (2. * direct[0] as f32 - 3.).abs() * scale;
    assert_eq!((actual[0], narrowed), (1., 0.));
    let counts = gpu.dispatch_counts();
    assert_eq!(counts.get("precise_normalized_elu"), Some(&2));
    assert_eq!(counts.get("precise_absolute"), Some(&1));
    Ok(())
}

const SPEC: HarmonicSpec = HarmonicSpec {
    sample_rate: 16,
    hop: 3,
    voiced_threshold: 2.,
    amplitude: 0.75,
    voiced_noise: 0.125,
    unvoiced_divisor: 3.,
};

fn excite<B: InferenceOps>(backend: &mut B) -> Result<Vec<f32>> {
    let above = 2_f32.next_up();
    let pitch = Shape::new(&[2, 1])?;
    let first = backend.upload_f32(pitch, &[above, 2.])?;
    let second = backend.upload_f32(pitch, &[12., above])?;
    let table = [[1., -1.], [0., 0.5], [-2., 1.], [2., -3.], [0.5, 2.]];
    let noise = backend.upload_f32(Shape::new(&[5, 2])?, table.as_flattened())?;
    let phase = Shape::new(&[1, 16])?;
    let mut saved = backend.allocate_u8_classified(phase, AllocationClass::Cache)?;
    let mut next = backend.allocate_u8_classified(phase, AllocationClass::Cache)?;
    let mut output = backend.allocate_f32(Shape::new(&[6, 2])?)?;
    backend.harmonic_source(
        &mut output,
        HarmonicSource {
            pitch: &first,
            noise: &noise,
            prior: None,
            next: &mut saved,
            frame_offset: 0,
        },
        SPEC,
    )?;
    let mut samples = read(backend, &output);
    let mut resume = |output: &mut B::Buffer, frame_offset, spec| {
        backend.harmonic_source(
            output,
            HarmonicSource {
                pitch: &second,
                noise: &noise,
                prior: Some(&saved),
                next: &mut next,
                frame_offset,
            },
            spec,
        )
    };
    let invalid = HarmonicSpec {
        unvoiced_divisor: 0.,
        ..SPEC
    };
    assert!(resume(&mut output, u64::MAX / 3, SPEC).is_err());
    assert!(resume(&mut output, 2, invalid).is_err());
    assert_eq!(read(backend, &output), samples);
    resume(&mut output, 2, SPEC)?;
    samples.extend(read(backend, &output));
    resume(&mut output, 2, SPEC)?;
    assert_eq!(read(backend, &output), samples[12..]);
    // Exact dyadic increments. The threshold tie still advances both phases.
    let delta = 3. * 2_f64.powi(-26);
    let cycles = [0.375 + delta, 0.75 + delta, 3. + delta, 3.375 + 2. * delta];
    for (t, row) in samples.chunks_exact(2).enumerate() {
        for (h, multiple) in [1., 2.].into_iter().enumerate() {
            let n = table[t % 5][h];
            let angle = std::f64::consts::TAU * (cycles[t / 3] * multiple).fract();
            let expected = if t / 3 == 1 {
                0.25 * n
            } else {
                0.75 * angle.sin() as f32 + 0.125 * n
            };
            check(row[h], expected);
        }
    }
    // At the wrap the first partial has no noise, exposing even a rounded carry.
    let precise = 0.75 * (std::f64::consts::TAU * delta).sin() as f32;
    let rounded = f64::from(cycles[1] as f32) - 0.75;
    let shortcut = 0.75 * (std::f64::consts::TAU * rounded).sin() as f32;
    assert!((samples[12] - precise).abs() < 1e-12);
    assert!((samples[12] - shortcut).abs() > 1e-8);

    let merge = backend.upload_f32(Shape::new(&[1, 2])?, &[2., -1.])?;
    let bias = backend.upload_f32(Shape::new(&[1])?, &[0.25])?;
    let column = Shape::new(&[6, 1])?;
    let mut mixed = backend.allocate_f32(column)?;
    let mut biased = backend.allocate_f32(column)?;
    assert!(
        backend
            .signal_rows(&mut mixed, &output, SignalActivation::Tanh)
            .is_err()
    );
    backend.linear(&mut mixed, &output, &merge)?;
    backend.add_bias(&mut biased, &mixed, &bias)?;
    backend.signal_rows(&mut mixed, &biased, SignalActivation::Tanh)?;
    for (row, value) in samples[12..].chunks_exact(2).zip(read(backend, &mixed)) {
        check(value, (2. * row[0] - row[1] + 0.25).tanh());
    }
    Ok(samples)
}

#[test]
#[ignore = "requires real native CUDA device"]
fn harmonic_clock_carries_phase_and_replays() -> Result<()> {
    let mut gpu = cuda();
    let expected = excite(&mut CpuBackend::new(1, limits()))?;
    gpu.reset_dispatch_counts();
    let actual = excite(&mut gpu)?;
    for (a, b) in actual.into_iter().zip(expected) {
        check(a, b);
    }
    let counts = gpu.dispatch_counts();
    assert_eq!(counts.get("harmonic_source"), Some(&3));
    assert_eq!(counts.get("signal_tanh"), Some(&1));
    Ok(())
}
