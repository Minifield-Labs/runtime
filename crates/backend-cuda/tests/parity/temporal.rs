use super::{CpuBackend, cuda, limits, read, wait};
use minifield_engine_api::{
    DType, ExecutorError, InferenceOps, RangedWeightOps, Result, Shape, TemporalWindowSpec,
    WeightChunk,
};

fn filter<B: InferenceOps>(
    backend: &mut B,
    spec: TemporalWindowSpec,
    tiles: &[u64],
) -> Result<Vec<f32>> {
    let input = backend.upload_f32(
        Shape::new(&[5, 2])?,
        &[1., 0., 2., -3., 0., 0., 0., 0., 0., 4.],
    )?;
    let taps = backend.upload_f32(Shape::new(&[1, 6])?, &[1., 2., 3., 4., 5., 6.])?;
    let bias = backend.upload_f32(Shape::new(&[1])?, &[1.])?;
    let mut result = Vec::new();
    let mut first = 0;
    for &rows in tiles {
        let mut windows = backend.allocate_f32(Shape::new(&[rows, 6])?)?;
        let shape = Shape::new(&[rows, 1])?;
        let mut product = backend.allocate_f32(shape)?;
        let mut output = backend.allocate_f32(shape)?;
        backend.temporal_windows(&mut windows, &input, spec, first)?;
        backend.linear(&mut product, &windows, &taps)?;
        backend.add_bias(&mut output, &product, &bias)?;
        result.extend(read(backend, &output));
        first += rows;
    }
    assert_eq!(first, spec.output_rows(5)?);
    Ok(result)
}

fn reduce<B: InferenceOps>(backend: &mut B, tail: [f32; 3]) -> Result<(Vec<f32>, Vec<f32>)> {
    // The first channel loses the middle unit in F32. The last row must not enter a mean.
    let large = 16_777_216.;
    let shape = Shape::new(&[7, 3])?;
    let rows = [
        [large, -3., 2.],
        [1., 5., -2.],
        [-large, 4., 1.],
        [3., 0., -8.],
        [6., -6., 3.],
        [0., -3., -4.],
        tail,
    ];
    let input = backend.upload_f32(shape, rows.as_flattened())?;
    let mut means = backend.allocate_f32(Shape::new(&[2, 3])?)?;
    let mut positive = backend.allocate_f32(shape)?;
    backend.mean_pool_rows(&mut means, &input, 3)?;
    backend.relu(&mut positive, &input)?;
    Ok((read(backend, &means), read(backend, &positive)))
}

#[test]
#[ignore = "requires real native CUDA device"]
fn temporal_rows_match_cpu_and_reject_invalid_tiles_before_launch() -> Result<()> {
    let mut cpu = CpuBackend::new(1, limits());
    let mut gpu = cuda();
    let shape = Shape::new(&[2, 3])?;
    let stale = gpu.allocate_f32(shape)?;
    gpu.advance_generation()?;
    let mut dst = gpu.upload_f32(shape, &[9.; 6])?;
    let input = gpu.upload_f32(shape, &[-1.; 6])?;
    let wrong = gpu.allocate_f32(Shape::new(&[3, 2])?)?;
    let mut writer = gpu.begin_weight(shape, DType::F32)?;
    wait(gpu.append_weight(&mut writer, 0, WeightChunk::F32(&[7.; 6]))?);
    let mut weight = gpu.finish_weight(writer)?;
    let identity = TemporalWindowSpec {
        kernel: 1,
        stride: 1,
        dilation: 1,
        repeat: 1,
        pad_left: 0,
        pad_right: 0,
    };
    gpu.reset_dispatch_counts();
    assert!(matches!(
        gpu.temporal_windows(&mut dst, &stale, identity, 0),
        Err(ExecutorError::StaleBuffer)
    ));
    for first in [1, u64::MAX] {
        let result = gpu.temporal_windows(&mut dst, &input, identity, first);
        assert!(result.is_err());
    }
    assert!(gpu.relu(&mut dst, &wrong).is_err());
    assert!(gpu.relu(&mut weight, &input).is_err());
    assert!(gpu.mean_pool_rows(&mut dst, &input, 0).is_err());
    assert!(gpu.mean_pool_rows(&mut dst, &input, 2).is_err());
    assert_eq!(read(&gpu, &dst), [9.; 6]);
    assert_eq!(read(&gpu, &weight), [7.; 6]);

    let centered = TemporalWindowSpec {
        kernel: 3,
        pad_left: 1,
        pad_right: 1,
        ..identity
    };
    let rated = TemporalWindowSpec {
        repeat: 3,
        stride: 2,
        dilation: 2,
        pad_left: 3,
        ..centered
    };
    let plain = filter(&mut cpu, centered, &[5])?;
    assert_eq!(plain, [-4., -4., -3., 25., 17.]);
    assert_eq!(filter(&mut gpu, centered, &[5])?, plain);
    let expected = filter(&mut cpu, rated, &[8])?;
    assert_eq!(expected, [6., -4., -12., -9., -3., 1., 25., 17.]);
    assert_eq!(filter(&mut gpu, rated, &[3, 5])?, expected);

    let tail = [-99., 77., 9.];
    let (means, positive) = reduce(&mut cpu, tail)?;
    let (actual, activated) = reduce(&mut gpu, tail)?;
    assert_eq!(means, [0., 2., 1. / 3., 3., -3., -3.]);
    assert_eq!(actual, means);
    assert_eq!(&positive[..3], &[16_777_216., 0., 2.]);
    assert_eq!(activated, positive);
    assert_eq!(&activated[18..], &[0., 77., 9.]);
    // CPU rejects nonfinite uploads. CUDA propagates faults in device values
    // through ReLU without letting an unused row poison the pooled output.
    let invalid = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    assert!(matches!(
        reduce(&mut cpu, invalid),
        Err(ExecutorError::InvalidArgument(_))
    ));
    let (pooled, values) = reduce(&mut gpu, invalid)?;
    assert_eq!(pooled, means);
    assert_eq!(&values[..18], &positive[..18]);
    assert!(values[18].is_nan());
    assert_eq!(&values[19..], &[f32::INFINITY, 0.]);
    let counts = gpu.dispatch_counts();
    assert_eq!(counts.get("temporal_windows"), Some(&3));
    assert_eq!(counts.get("relu"), Some(&2));
    assert_eq!(counts.get("mean_pool_rows"), Some(&2));
    Ok(())
}
