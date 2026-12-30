use super::{CpuBackend, cuda, limits, read, wait};
use minifield_engine_api::{
    DType, ExecutorError, InferenceOps, RangedWeightOps, Result, RowModulation, Shape,
    SignalActivation, WeightChunk,
};

fn compare(expected: &[f32], actual: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in expected.iter().zip(actual).enumerate() {
        assert!(
            a.is_finite() && (a - b).abs() <= 2e-6 * (1. + a.abs()),
            "{i}: {a} vs {b}"
        );
    }
}

fn evaluate<B: InferenceOps>(backend: &mut B) -> Result<[Vec<f32>; 7]> {
    let values = [
        [-2., 1., 100.],
        [-3., 0., 3.],
        [4093., 4096., 4099.],
        [0.; 3],
        [0.125, 0., 0.],
    ];
    let shape = Shape::new(&[5, 3])?;
    let channels = Shape::new(&[3])?;
    let input = backend.upload_f32(shape, values.as_flattened())?;
    let alpha = backend.upload_f32(channels, &[-0.5, 0., 1.])?;
    let shift = backend.upload_f32(channels, &[1., 2., -2.])?;
    let scale = backend.upload_f32(channels, &[-1.5, 0.25, 2.])?;
    let skip = backend.upload_f32(shape, &std::array::from_fn::<_, 15, _>(|i| i as f32))?;
    let mut output = backend.allocate_f32(shape)?;
    let mut activate = |activation| -> Result<_> {
        backend.signal_rows(&mut output, &input, activation)?;
        Ok(read(backend, &output))
    };
    let leaky = activate(SignalActivation::LeakyRelu {
        negative_slope: 0.125,
    })?;
    let mish = activate(SignalActivation::Mish)?;
    let gelu = activate(SignalActivation::GeluTanh)?;
    let snake = activate(SignalActivation::Snake {
        alpha: &alpha,
        epsilon: 0.25,
    })?;
    assert_eq!(&leaky[..3], &[-0.25, 1., 100.]);
    compare(&[-0.252_501_5, 0.865_098_4, 100.], &mish[..3]);
    compare(&[-0.045_402_3, 0.841_192, 100.], &gelu[..3]);
    compare(&[-2. - 4. * 1_f32.sin().powi(2), 1.], &snake[..2]);

    backend.normalize_rows(&mut output, &input, 0.25)?;
    let unit = read(backend, &output);
    let component = std::f32::consts::FRAC_1_SQRT_2;
    compare(&[-component, 0., component], &unit[3..6]);
    assert_eq!(&unit[9..], &[0., 0., 0., 0.5, 0., 0.]);
    backend.modulate_rows(
        &mut output,
        &input,
        RowModulation::Normalize {
            shift: &shift,
            scale: &scale,
            epsilon: 0.25,
        },
    )?;
    let normalized = read(backend, &output);
    // Both translated rows have population variance 6, hence denominator 2.5.
    for row in normalized[3..9].chunks_exact(3) {
        compare(&[1.6, 2., 1.6], row);
    }
    assert_eq!(&normalized[9..12], &[1., 2., -2.]);
    backend.modulate_rows(
        &mut output,
        &input,
        RowModulation::Residual {
            skip: &skip,
            gate: &scale,
        },
    )?;
    let residual = read(backend, &output);
    assert_eq!(&residual[..3], &[3., 1.25, 202.]);
    assert_eq!(&residual[12..], &[11.8125, 13., 14.]);
    Ok([leaky, mish, gelu, snake, unit, normalized, residual])
}

#[test]
#[ignore = "requires real native CUDA device"]
fn signal_rows_match_cpu_and_preserve_faults() -> Result<()> {
    let mut cpu = CpuBackend::new(1, limits());
    let mut gpu = cuda();
    let shape = Shape::new(&[2, 3])?;
    let stale = gpu.allocate_f32(Shape::new(&[3])?)?;
    gpu.advance_generation()?;
    let mut output = gpu.upload_f32(shape, &[9.; 6])?;
    let input = gpu.upload_f32(shape, &[1.; 6])?;
    let wrong = gpu.allocate_f32(Shape::new(&[2])?)?;
    let mut writer = gpu.begin_weight(shape, DType::F32)?;
    wait(gpu.append_weight(&mut writer, 0, WeightChunk::F32(&[7.; 6]))?);
    let mut weight = gpu.finish_weight(writer)?;
    gpu.reset_dispatch_counts();
    let snake = SignalActivation::Snake {
        alpha: &stale,
        epsilon: 0.25,
    };
    assert!(matches!(
        gpu.signal_rows(&mut output, &input, snake),
        Err(ExecutorError::StaleBuffer)
    ));
    let residual = RowModulation::Residual {
        skip: &input,
        gate: &wrong,
    };
    assert!(gpu.modulate_rows(&mut output, &weight, residual).is_err());
    assert!(gpu.normalize_rows(&mut output, &input, f32::NAN).is_err());
    assert!(gpu.normalize_rows(&mut weight, &input, 0.25).is_err());
    assert_eq!(gpu.dispatch_total(), 0);
    assert_eq!(read(&gpu, &output), [9.; 6]);
    assert_eq!(read(&gpu, &weight), [7.; 6]);

    let expected = evaluate(&mut cpu)?;
    let actual = evaluate(&mut gpu)?;
    let counts = gpu.dispatch_counts();
    let kernels = [
        "signal_leaky_relu",
        "signal_mish",
        "signal_gelu_tanh",
        "signal_snake",
        "normalize_rows",
        "modulate_normalize_rows",
        "modulate_residual_rows",
    ];
    for ((kernel, reference), result) in kernels.into_iter().zip(expected).zip(actual) {
        assert_eq!(counts.get(kernel), Some(&1), "{kernel}");
        compare(&reference, &result);
    }

    let invalid = [f32::NAN, 0., 1., 3., 0., 4.];
    assert!(matches!(
        cpu.upload_f32(shape, &invalid),
        Err(ExecutorError::InvalidArgument(_))
    ));
    let device_rows = gpu.upload_f32(shape, &invalid)?;
    gpu.normalize_rows(&mut output, &device_rows, 0.25)?;
    let result = read(&gpu, &output);
    assert!(result[0].is_nan());
    compare(&[0.6, 0., 0.8], &result[3..]);
    Ok(())
}

#[test]
#[ignore = "requires real native CUDA device"]
fn signal_spans_copy_raw_ranges_across_shapes() -> Result<()> {
    let mut gpu = cuda();
    let tail = [-0., f32::from_bits(0x7fc0_1234), f32::INFINITY];
    let values = [[1., 2., 3.], [4., 5., 6.], [7., 8., 9.], tail];
    let input = gpu.upload_f32(Shape::new(&[2, 6])?, values.as_flattened())?;
    let mut vector = gpu.upload_f32(Shape::new(&[3])?, &[42.; 3])?;
    let mut scalar = gpu.upload_f32(Shape::new(&[])?, &[13.])?;
    let mut packed = gpu.allocate_f32(Shape::new(&[4, 3])?)?;
    gpu.reset_dispatch_counts();
    assert!(gpu.copy_f32_span(&mut scalar, &input, 0, 1).is_err());
    for (offset, count) in [(10, 3), (u64::MAX, 3), (1, u64::MAX), (0, 2)] {
        let result = gpu.copy_f32_span(&mut vector, &input, offset, count);
        assert!(result.is_err());
    }
    assert_eq!(gpu.dispatch_total(), 0);
    assert_eq!(read(&gpu, &scalar), [13.]);
    assert_eq!(read(&gpu, &vector), [42.; 3]);

    gpu.copy_f32_span(&mut vector, &input, 9, 3)?;
    gpu.copy_f32_span(&mut packed, &input, 0, 12)?;
    for (buffer, expected) in [(&vector, tail.as_slice()), (&packed, values.as_flattened())] {
        assert!(
            read(&gpu, buffer)
                .into_iter()
                .map(f32::to_bits)
                .eq(expected.iter().copied().map(f32::to_bits))
        );
    }
    assert_eq!(gpu.dispatch_counts().get("copy_f32_span"), Some(&2));
    Ok(())
}

#[test]
#[ignore = "requires real native CUDA device"]
fn signal_spans_prefix_min_uses_all_rows_and_propagates_faults() -> Result<()> {
    let mut gpu = cuda();
    let shape = Shape::new(&[4, 3])?;
    let mut rows = [[3., 1., -4.], [2., 5., 0.], [4., -2., 1.], [-7., 8., 2.]];
    let input = gpu.upload_f32(shape, rows.as_flattened())?;
    let flat = gpu.upload_f32(Shape::new(&[12])?, rows.as_flattened())?;
    let mut output = gpu.upload_f32(shape, &[42.; 12])?;
    gpu.reset_dispatch_counts();
    assert!(gpu.prefix_min_rows(&mut output, &flat, 2).is_err());
    for count in [0, 5] {
        assert!(gpu.prefix_min_rows(&mut output, &input, count).is_err());
    }
    assert_eq!(gpu.dispatch_total(), 0);
    assert_eq!(read(&gpu, &output), [42.; 12]);

    gpu.prefix_min_rows(&mut output, &input, 2)?;
    let result = read(&gpu, &output);
    assert_eq!(&result[..6], &[-7., -2., -4., -7., -2., -4.]);
    assert_eq!(&result[6..], rows[2..].as_flattened());
    assert_eq!(read(&gpu, &input), rows.as_flattened());

    rows[0][0] = f32::NAN;
    rows[3][2] = f32::INFINITY;
    let faulty = gpu.upload_f32(shape, rows.as_flattened())?;
    gpu.prefix_min_rows(&mut output, &faulty, 2)?;
    let result = read(&gpu, &output);
    for row in result[..6].chunks_exact(3) {
        assert!(!row[0].is_finite() && !row[2].is_finite());
        assert_eq!(row[1], -2.);
    }
    assert_eq!(&result[6..], rows[2..].as_flattened());
    assert_eq!(gpu.dispatch_counts().get("prefix_min_rows"), Some(&2));
    Ok(())
}
