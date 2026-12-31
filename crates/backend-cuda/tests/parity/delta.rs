use super::{CpuBackend, close, cuda, limits, read, synth};
use minifield_engine_api::{
    DeltaSpec, DeltaStep, FilterStep, InferenceOps, PackedHeadSpec, Result, Shape,
};

fn run_chunks<B: InferenceOps>(
    backend: &mut B,
    spec: DeltaSpec,
    chunks: &[u64],
) -> Result<[Vec<f32>; 4]> {
    let rows = chunks.iter().sum::<u64>();
    let channels = spec.channels();
    let heads = u64::from(spec.value().heads());
    let width = spec.value().packed_width()?;
    let window = u64::from(spec.taps());
    let history_shape = Shape::new(&[window - 1, channels])?;
    let matrix_shape = Shape::new(&[
        heads * u64::from(spec.key().head_dim()),
        u64::from(spec.value().head_dim()),
    ])?;
    let mut upload = |shape: Shape, seed| {
        backend.upload_f32(shape, &synth(shape.element_count()? as usize, seed))
    };
    let mut history = upload(history_shape, 11)?;
    let mut matrix = upload(matrix_shape, 13)?;
    let taps = upload(Shape::new(&[channels, window])?, 17)?;
    let log_rate = upload(Shape::new(&[heads])?, 19)?;
    let step_bias = upload(Shape::new(&[heads])?, 23)?;
    let mut raw = synth((rows * channels) as usize, 29);
    // Once the initial history rolls out, both normalization inputs are zero for one row.
    for row in raw
        .chunks_exact_mut(channels as usize)
        .take(window as usize)
    {
        row[..(channels - width) as usize].fill(0.0);
    }
    let step = synth((rows * heads) as usize, 31);
    let mix = synth((rows * heads) as usize, 37);
    let mut pending = Vec::with_capacity(chunks.len());
    let mut start = 0;
    for &count in chunks {
        let mut chunk = |data: &[f32], stride| {
            let range = (start * stride) as usize..((start + count) * stride) as usize;
            backend.upload_f32(Shape::new(&[count, stride])?, &data[range])
        };
        let input = chunk(&raw, channels)?;
        let steps = chunk(&step, heads)?;
        let mixes = chunk(&mix, heads)?;
        let mut filtered = backend.allocate_f32(Shape::new(&[count, channels])?)?;
        let mut next_history = backend.allocate_f32(history_shape)?;
        backend.causal_depthwise_silu(
            &mut filtered,
            FilterStep {
                raw: &input,
                taps: &taps,
                prior: &history,
                next: &mut next_history,
            },
        )?;
        let mut output = backend.allocate_f32(Shape::new(&[count, width])?)?;
        let mut next_matrix = backend.allocate_f32(matrix_shape)?;
        backend.gated_delta(
            &mut output,
            DeltaStep {
                filtered: &filtered,
                step: &steps,
                mix: &mixes,
                log_rate: &log_rate,
                step_bias: &step_bias,
                prior: &matrix,
                next: &mut next_matrix,
            },
            spec,
        )?;
        history = next_history;
        matrix = next_matrix;
        pending.push((filtered, output));
        start += count;
    }
    let mut filtered = Vec::with_capacity(raw.len());
    let mut output = Vec::with_capacity((rows * width) as usize);
    for (input, result) in pending {
        filtered.extend(read(backend, &input));
        output.extend(read(backend, &result));
    }
    Ok([
        filtered,
        output,
        read(backend, &history),
        read(backend, &matrix),
    ])
}

#[test]
#[ignore = "requires real native CUDA device"]
fn causal_delta_matches_cpu_across_chunk_boundaries() -> Result<()> {
    let mut gpu = cuda();
    let mut cpu = CpuBackend::new(1, limits());
    for (groups, key, value, taps, chunks) in [
        (1, 3, 2, 1, [2, 3, 1]),
        (1, 3, 2, 4, [2, 3, 1]),
        (3, 97, 133, 5, [2, 15, 1]),
    ] {
        let spec = DeltaSpec::new(
            PackedHeadSpec::new(groups, key)?,
            PackedHeadSpec::new(groups * 2, value)?,
            taps,
            1e-6,
        )?;
        let full = [chunks.iter().sum()];
        let expected = run_chunks(&mut cpu, spec, &full)?;
        gpu.reset_dispatch_counts();
        let actual = run_chunks(&mut gpu, spec, &full)?;
        let split = run_chunks(&mut gpu, spec, &chunks)?;
        for (i, name) in ["filtered", "output", "history", "matrix"]
            .iter()
            .enumerate()
        {
            close(&expected[i], &actual[i]);
            assert!(actual[i] == split[i], "split {name} differs for {spec:?}");
        }
        assert!(expected[2] == actual[2], "raw history differs for {spec:?}");
        let counts = gpu.dispatch_counts();
        assert_eq!(counts.get("causal_depthwise_silu"), Some(&4));
        assert_eq!(counts.get("gated_delta"), Some(&4));
        assert_eq!(
            counts.get("causal_filter_history"),
            (taps > 1).then_some(&4)
        );
    }

    // A subnormal sigmoid still gives a normal correction for a large value.
    let head = PackedHeadSpec::new(1, 1)?;
    let scalar = Shape::new(&[1, 1])?;
    let filtered = gpu.upload_f32(Shape::new(&[1, 3])?, &[1.0, 1.0, 1e38])?;
    let mix = gpu.upload_f32(scalar, &[-90.0])?;
    let step = gpu.allocate_f32(scalar)?;
    let zero = gpu.allocate_f32(Shape::new(&[1])?)?;
    let prior = gpu.allocate_f32(scalar)?;
    let mut next = gpu.allocate_f32(scalar)?;
    let mut output = gpu.allocate_f32(scalar)?;
    gpu.gated_delta(
        &mut output,
        DeltaStep {
            filtered: &filtered,
            step: &step,
            mix: &mix,
            log_rate: &zero,
            step_bias: &zero,
            prior: &prior,
            next: &mut next,
        },
        DeltaSpec::new(head, head, 1, 1.0)?,
    )?;
    let expected = (0.5e38_f64 / (1.0 + 90.0_f64.exp())) as f32;
    close(&[expected], &read(&gpu, &output));
    Ok(())
}
