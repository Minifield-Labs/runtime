use super::{CpuBackend, cuda, limits, read, synth, wait};
use minifield_engine_api::{
    DType, ExecutorError, InferenceOps, RangedWeightOps, RelativeAttention, Result, Shape,
    WeightChunk,
};

fn attend<B: InferenceOps>(
    backend: &mut B,
    (rows, memory, heads, dim): (u64, u64, u64, u64),
) -> Result<(Vec<f32>, Vec<f32>)> {
    let width = heads * dim;
    let mut upload = |n, cols, seed| {
        backend.upload_f32(Shape::new(&[n, cols])?, &synth((n * cols) as usize, seed))
    };
    let query = upload(rows, width, 1)?;
    let key = upload(memory, width, 2)?;
    let value = upload(memory, width, 3)?;
    let positions = upload(2 * memory - 1, width, 4)?;
    let content_bias = upload(heads, dim, 5)?;
    let position_bias = upload(heads, dim, 6)?;
    let mut output = backend.allocate_f32(Shape::new(&[rows, width])?)?;
    let mut choice = backend.allocate_f32(Shape::new(&[rows])?)?;
    backend.relative_attention(
        &mut output,
        RelativeAttention {
            query: &query,
            key: &key,
            value: &value,
            positions: &positions,
            content_bias: &content_bias,
            position_bias: &position_bias,
        },
    )?;
    backend.argmax(&mut choice, &output)?;
    Ok((read(backend, &output), read(backend, &choice)))
}

#[test]
#[ignore = "requires real native CUDA device"]
fn relative_chunk_matches_cpu_across_memory_tiles() -> Result<()> {
    let mut cpu = CpuBackend::new(1, limits());
    let mut gpu = cuda();
    for shape in [
        (3, 3, 2, 5),
        (1, 31, 3, 7),
        (32, 32, 2, 32),
        (7, 33, 3, 35),
        (50, 828, 8, 64),
    ] {
        let (expected, ids) = attend(&mut cpu, shape)?;
        gpu.reset_dispatch_counts();
        let (actual, choices) = attend(&mut gpu, shape)?;
        assert_eq!(gpu.dispatch_counts().get("relative_attention"), Some(&1));
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &b)) in expected.iter().zip(&actual).enumerate() {
            assert!(
                a.is_finite() && (a - b).abs() <= 2e-5 + 2e-5 * a.abs(),
                "{shape:?} index {i}: CPU={a}, CUDA={b}"
            );
        }
        assert_eq!(choices.len(), ids.len());
        for (choice, id) in choices.iter().zip(ids) {
            assert_eq!(choice.to_bits(), id.to_bits(), "{shape:?}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires real native CUDA device"]
fn relative_chunk_preflight_preserves_output() -> Result<()> {
    let mut gpu = cuda();
    let mut other = cuda();
    let shape = Shape::new(&[2, 6])?;
    let table = Shape::new(&[5, 6])?;
    let stale = gpu.allocate_f32(table)?;
    gpu.advance_generation()?;
    let foreign = other.allocate_f32(table)?;
    let transposed = gpu.allocate_f32(Shape::new(&[6, 5])?)?;
    let oversized = gpu.allocate_f32(Shape::new(&[6, 6])?)?;
    let mut writer = gpu.begin_weight(shape, DType::F32)?;
    wait(gpu.append_weight(&mut writer, 0, WeightChunk::F32(&[7.; 12]))?);
    let mut weight = gpu.finish_weight(writer)?;
    let mut output = gpu.upload_f32(shape, &[9.; 12])?;
    let input = RelativeAttention {
        query: &gpu.allocate_f32(shape)?,
        key: &gpu.allocate_f32(Shape::new(&[3, 6])?)?,
        value: &gpu.upload_f32(Shape::new(&[3, 6])?, &[3.; 18])?,
        positions: &gpu.allocate_f32(table)?,
        content_bias: &gpu.allocate_f32(Shape::new(&[2, 3])?)?,
        position_bias: &gpu.allocate_f32(Shape::new(&[2, 3])?)?,
    };
    gpu.reset_dispatch_counts();
    let mut try_table =
        |positions| gpu.relative_attention(&mut output, RelativeAttention { positions, ..input });
    assert!(try_table(&transposed).is_err());
    assert!(try_table(&oversized).is_err());
    assert_eq!(try_table(&stale), Err(ExecutorError::StaleBuffer));
    assert_eq!(try_table(&foreign), Err(ExecutorError::WrongBackend));
    assert!(gpu.relative_attention(&mut weight, input).is_err());
    assert_eq!(gpu.dispatch_total(), 0);
    assert_eq!(read(&gpu, &output), [9.; 12]);
    assert_eq!(read(&gpu, &weight), [7.; 12]);
    Ok(())
}
