use crate::{CudaBackend, CudaBuffer, Kernel, graph_assets::finish};
use minifield_engine_api::{GqaSpec, InferenceOps, ResourceLimits, Shape};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn samples(count: usize, mut state: u32) -> impl Iterator<Item = f32> {
    (0..count).map(move |_| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let [_, _, lo, hi] = state.to_le_bytes();
        f32::from(i16::from_le_bytes([lo, hi])) / 24_001.0
    })
}

fn compare(
    gpu: &mut CudaBackend,
    tokens: u32,
    offset: u32,
    dim: u32,
    window: u32,
    poison_last: bool,
) -> TestResult {
    let mut spec = GqaSpec::new(16, 2, dim)?;
    if window != 0 {
        spec = spec.with_window(window)?;
    }
    let total = offset + tokens;
    let rows = u64::from(tokens * 16);
    let query_shape = Shape::new(&[tokens.into(), u64::from(16 * dim)])?;
    let count = usize::try_from(query_shape.element_count()?)?;
    let query = gpu.upload_f32(query_shape, &samples(count, 13).collect::<Vec<_>>())?;
    let mut output = gpu.upload_f32(query_shape, &vec![f32::NAN; count])?;
    let serial = gpu.allocate_f32(query_shape)?;
    // Keep the oracle's scores live and separate from the API's pooled scratch.
    let scores = gpu.allocate_f32(Shape::new(&[rows, total.into()])?)?;

    let width = usize::try_from(2 * dim)?;
    let start = usize::try_from(offset)? * width;
    let end = usize::try_from(total)? * width;
    let limit = spec.window_size().unwrap_or(total);
    let hidden = usize::try_from((offset + 1).saturating_sub(limit))? * width;
    let mut cache = |seed, poison| -> TestResult<(CudaBuffer, CudaBuffer, Vec<f32>)> {
        let mut data = Vec::with_capacity(end + width);
        data.resize(hidden, f32::NAN);
        data.extend(samples(start - hidden, seed));
        data.resize(end + width, f32::NEG_INFINITY);
        let capacity = Shape::new(&[u64::from(total + 1), u64::from(2 * dim)])?;
        let history = gpu.upload_f32(capacity, &data)?;
        data.truncate(start);
        data.extend(samples(end - start, seed + 1));
        if poison {
            data[end - width..].fill(f32::INFINITY);
        }
        data.resize(end + width, f32::NEG_INFINITY);
        let shape = Shape::new(&[tokens.into(), u64::from(2 * dim)])?;
        Ok((history, gpu.upload_f32(shape, &data[start..end])?, data))
    };
    let (mut keys, incoming_key, expected_keys) = cache(37, false)?;
    let (mut values, incoming_value, expected_values) = cache(53, poison_last)?;
    let mut length = u64::from(offset);
    gpu.reset_dispatch_counts();
    gpu.causal_gqa(
        &mut output,
        &query,
        &incoming_key,
        &incoming_value,
        &mut keys,
        &mut values,
        &mut length,
        spec,
    )?;
    assert_eq!(length, u64::from(total));
    let counts = gpu.dispatch_counts();
    assert_eq!(
        counts.get("attention_ordered").copied().unwrap_or(0),
        u64::from(dim == 256)
    );
    assert_eq!(
        counts.get("attention").copied().unwrap_or(0),
        u64::from(dim != 256)
    );
    gpu.device.dispatch(
        Kernel::Attention,
        &[&serial, &query, &keys, &values, &scores, &query],
        &[tokens, 16, dim, 2, total, offset, 0, window],
        rows,
    )?;
    for (buffer, expected) in [(&keys, expected_keys), (&values, expected_values)] {
        let actual = finish(gpu.read_f32_async(buffer)?);
        assert!(
            actual
                .into_iter()
                .map(f32::to_bits)
                .eq(expected.into_iter().map(f32::to_bits))
        );
    }
    let actual = finish(gpu.read_f32_async(&output)?);
    let expected = finish(gpu.read_f32_async(&serial)?);
    assert_eq!(actual.len(), count);
    assert_eq!(expected.len(), count);
    let last = count - usize::try_from(16 * dim)?;
    for (i, (a, b)) in actual.into_iter().zip(expected).enumerate() {
        assert_eq!(a.is_finite(), !(poison_last && i >= last), "element {i}");
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "T={tokens}, P={offset}, W={window}, i={i}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires real native CUDA device"]
fn ordered_causal_matches_serial() -> TestResult {
    let limits = ResourceLimits {
        max_allocation_bytes: 64 << 20,
        max_total_bytes: 256 << 20,
        max_pending_operations: 64,
    };
    let mut gpu = CudaBackend::new(77, limits)?;
    compare(&mut gpu, 1, 954, 256, 0, false)?;
    compare(&mut gpu, 2, 954, 256, 0, false)?;
    compare(&mut gpu, 10, 954, 256, 0, false)?;
    compare(&mut gpu, 47, 0, 256, 0, false)?;
    compare(&mut gpu, 10, 954, 256, 259, false)?;
    compare(&mut gpu, 2, 7, 256, 1, true)?;
    compare(&mut gpu, 2, 7, 256, 0, true)?;
    compare(&mut gpu, 2, 7, 254, 0, false)
}
