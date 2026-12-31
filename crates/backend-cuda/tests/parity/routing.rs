use super::{CpuBackend, close, cuda, limits, read, synth, synth_bytes};
use minifield_engine_api::{
    AllocationClass, BankRef, DType, ExecutorError, IndexedRows, InferenceOps, Result, RouterSpec,
    Routes, RoutesMut, Shape,
};

fn project<B: InferenceOps>(backend: &mut B, selected: u32) -> Result<[Vec<f32>; 4]> {
    let spec = RouterSpec::new(3, selected, 256)?;
    let shape = Shape::new(&[3, u64::from(selected)])?;
    let rows = shape.element_count()?;
    // The final row ties on underflowed probabilities, not logits.
    let logits = backend.upload_f32(
        Shape::new(&[3, 3])?,
        &[-0.0, 0.0, 1.0, 0.0, 2.0, 1.0, f32::MIN, 0.0, f32::MAX],
    )?;
    let mut ids = backend.allocate_f32(shape)?;
    let mut probs = backend.allocate_f32(shape)?;
    let mut fault = backend.allocate_f32(Shape::new(&[1])?)?;
    backend.softmax_topk(
        RoutesMut {
            ids: &mut ids,
            probs: &mut probs,
            fault: &mut fault,
        },
        &logits,
        spec,
    )?;
    let hidden = Shape::new(&[3, 5])?;
    let input = backend.upload_f32(hidden, &synth(15, 11))?;
    let up = backend.upload_f32(Shape::new(&[3 * 256, 5])?, &synth(3 * 256 * 5, 13))?;
    let mut expanded = backend.allocate_f32(Shape::new(&[rows, 256])?)?;
    backend.indexed_linear(
        &mut expanded,
        &input,
        Routes {
            ids: &ids,
            fault: &mut fault,
        },
        BankRef::Dense(&up),
        IndexedRows::Broadcast,
        spec,
    )?;

    // Independently expand low/high nibble pairs, with a distinct scale per group.
    let scales: Vec<_> = (1..=30).map(|i| i as f32 / 512.0).collect();
    let mut codes = synth_bytes(15 * 128, 17);
    let mut dense = Vec::with_capacity(15 * 256);
    for (i, byte) in codes.iter_mut().enumerate() {
        let (code, low, high) = match *byte % 4 {
            0 => (0x7f, 1.0, 0.0),
            1 => (0xf0, -1.0, 1.0),
            2 => (0x07, 0.0, -1.0),
            _ => (0x78, 0.079_580_3, 0.0),
        };
        *byte = code;
        let scale = scales[i / 64];
        dense.extend([low * scale, high * scale]);
    }
    let dense = backend.upload_f32(Shape::new(&[15, 256])?, &dense)?;
    let codes =
        backend.upload_u8_classified(Shape::new(&[15, 128])?, &codes, AllocationClass::Weight)?;
    let scales = backend.upload_f32(Shape::new(&[15, 2])?, &scales)?;
    let mut down = backend.allocate_f32(Shape::new(&[rows, 5])?)?;
    let mut output = backend.allocate_f32(hidden)?;
    let mut contract = |bank| -> Result<Vec<f32>> {
        backend.indexed_linear(
            &mut down,
            &expanded,
            Routes {
                ids: &ids,
                fault: &mut fault,
            },
            bank,
            IndexedRows::PerRoute,
            spec,
        )?;
        Ok(read(backend, &down))
    };
    let expected = contract(BankRef::Dense(&dense))?;
    let actual = contract(BankRef::Nf4 {
        codes: &codes,
        scales: &scales,
    })?;
    for (&a, &b) in expected.iter().zip(&actual) {
        assert!((a - b).abs() <= 1e-4 + 1e-4 * a.abs(), "dense={a}, NF4={b}");
    }
    backend.weighted_rows(&mut output, &down, &probs, &mut fault)?;
    assert_eq!(read(backend, &fault), [0.0]);
    Ok([
        read(backend, &ids),
        read(backend, &probs),
        actual,
        read(backend, &output),
    ])
}

fn check_cutoff<B: InferenceOps>(backend: &mut B) -> Result<()> {
    // The tail changes the F32 normalizer just enough to tie the first
    // three probabilities. A serial sum loses the tail and picks ID 1.
    let mut scores = [-16.0; 15];
    scores[..3].copy_from_slice(&[-f32::EPSILON / 2.0, 0.0, 0.0]);
    let logits = backend.upload_f32(Shape::new(&[1, 15])?, &scores)?;
    let shape = Shape::new(&[1, 1])?;
    let mut ids = backend.allocate_f32(shape)?;
    let mut probs = backend.allocate_f32(shape)?;
    let mut fault = backend.allocate_f32(Shape::new(&[1])?)?;
    backend.softmax_topk(
        RoutesMut {
            ids: &mut ids,
            probs: &mut probs,
            fault: &mut fault,
        },
        &logits,
        RouterSpec::new(15, 1, 1)?,
    )?;
    assert_eq!(read(backend, &ids), [0.0]);
    assert_eq!(read(backend, &probs), [1.0]);
    assert_eq!(read(backend, &fault), [0.0]);
    Ok(())
}

#[test]
#[ignore = "requires real native CUDA device"]
fn indexed_linear_rejects_native_half_banks() -> Result<()> {
    let mut gpu = cuda();
    let spec = RouterSpec::new(3, 1, 1)?;
    let row = Shape::new(&[1, 1])?;
    let ids = gpu.upload_f32(row, &[0.0])?;
    let input = gpu.upload_f32(row, &[1.0])?;
    let mut fault = gpu.allocate_f32(Shape::new(&[1])?)?;
    let mut out = gpu.allocate_f32(row)?;
    for dtype in [DType::F16, DType::BF16] {
        let bank = gpu.upload_dense_weight(Shape::new(&[3, 1])?, dtype, &[0; 6])?;
        assert!(matches!(
            gpu.indexed_linear(
                &mut out,
                &input,
                Routes {
                    ids: &ids,
                    fault: &mut fault,
                },
                BankRef::Dense(&bank),
                IndexedRows::Broadcast,
                spec,
            ),
            Err(ExecutorError::InvalidDType(_))
        ));
    }
    Ok(())
}

#[test]
#[ignore = "requires real native CUDA device"]
fn routed_rows_match_cpu_and_preserve_faults() -> Result<()> {
    let mut gpu = cuda();
    let mut cpu = CpuBackend::new(1, limits());
    check_cutoff(&mut cpu)?;
    check_cutoff(&mut gpu)?;
    for (selected, ids) in [
        (1, &[2.0, 1.0, 2.0][..]),
        (2, &[0.0, 2.0, 1.0, 2.0, 0.0, 2.0]),
        (3, &[0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0]),
    ] {
        let expected = project(&mut cpu, selected)?;
        gpu.reset_dispatch_counts();
        let actual = project(&mut gpu, selected)?;
        assert_eq!(expected[0], ids);
        assert_eq!(actual[0], ids);
        for (reference, result) in expected[1..].iter().zip(&actual[1..]) {
            close(reference, result);
        }
        if selected == 2 {
            let p = 1.0 / (1.0 + 1.0_f32.exp());
            close(&[p, 1.0 - p, 1.0 - p, p, 0.0, 1.0], &actual[1]);
            for (row, pair) in actual[2].chunks_exact(10).enumerate() {
                let weight = [p, 1.0 - p, 0.0][row];
                let sum: [f32; 5] =
                    std::array::from_fn(|i| weight * pair[i] + (1.0 - weight) * pair[i + 5]);
                close(&sum, &actual[3][row * 5..][..5]);
            }
        }
        assert_eq!(
            gpu.dispatch_counts(),
            [
                ("softmax_topk", 1),
                ("indexed_linear_dense", 2),
                ("indexed_linear_nf4", 1),
                ("weighted_rows", 1),
            ]
            .into()
        );
    }

    let spec = RouterSpec::new(3, 1, 1)?;
    let shape = Shape::new(&[3, 1])?;
    let logits_shape = Shape::new(&[3, 3])?;
    let logits = gpu.allocate_f32(logits_shape)?;
    let invalid = gpu.upload_f32(logits_shape, &[f32::NAN; 9])?;
    let mut ids = gpu.upload_f32(shape, &[3.0, 0.5, f32::NAN])?;
    let mut probs = gpu.allocate_f32(shape)?;
    let flag = Shape::new(&[1])?;
    let mut fault = gpu.allocate_f32(flag)?;
    let mut router_fault = gpu.allocate_f32(flag)?;
    let input = gpu.upload_f32(shape, &[1.0; 3])?;
    let bank = gpu.upload_f32(shape, &[1.0, 2.0, 3.0])?;
    let mut out = gpu.allocate_f32(shape)?;
    gpu.indexed_linear(
        &mut out,
        &input,
        Routes {
            ids: &ids,
            fault: &mut fault,
        },
        BankRef::Dense(&bank),
        IndexedRows::Broadcast,
        spec,
    )?;
    assert!(read(&gpu, &out).iter().all(|v| v.is_nan()));
    for (scores, sticky, poisoned) in [
        (&logits, &mut fault, false),
        (&invalid, &mut router_fault, true),
    ] {
        gpu.softmax_topk(
            RoutesMut {
                ids: &mut ids,
                probs: &mut probs,
                fault: sticky,
            },
            scores,
            spec,
        )?;
        assert_eq!(read(&gpu, sticky), [1.0]);
        if poisoned {
            assert!(read(&gpu, &probs).iter().all(|v| v.is_nan()));
        } else {
            assert_eq!(read(&gpu, &ids), [0.0; 3]);
        }
    }
    Ok(())
}
