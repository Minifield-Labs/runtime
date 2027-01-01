use super::{CudaBackend, CudaBuffer};
use minifield_engine_api::{
    AllocationClass, CompletionPoll, DType, ExecutorError, InferenceCompletion, InferenceOps,
    ResourceLimits, Result, Shape, TokenIds,
};
use std::time::{Duration, Instant};

const LIMITS: ResourceLimits = ResourceLimits {
    max_allocation_bytes: 2 << 20,
    max_total_bytes: 8 << 20,
    max_pending_operations: 4,
};

fn read(backend: &CudaBackend, buffer: &CudaBuffer) -> Result<Vec<f32>> {
    let mut readback = backend.read_f32_async(buffer)?;
    let start = Instant::now();
    loop {
        if let CompletionPoll::Ready(result) = readback.poll_step() {
            return result;
        }
        assert!(
            start.elapsed() < Duration::from_secs(20),
            "CUDA upload readback deadline"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
#[ignore = "requires real native CUDA device"]
fn borrowed_pinned_uploads_preserve_lifetime_and_order() -> Result<()> {
    const WIDTH: usize = 8192;
    const CODE_BYTES: usize = 512;
    let gpu = &mut CudaBackend::new(1, LIMITS)?;
    let shape = Shape::new(&[2, WIDTH as u64])?;
    let mut output = gpu.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
    let mut pin = gpu.device.raw.alloc_pinned(4 * WIDTH)?;

    for (dtype, words) in [
        (DType::F16, [0x3c00_u16, 0x4000, 0xb800, 0xc200]),
        (DType::BF16, [0x3f80_u16, 0x4000, 0xbf00, 0xc040]),
    ] {
        let encoded: Vec<_> = (0..2 * WIDTH)
            .flat_map(|i| words[(i / WIDTH) * 2 + i % 2].to_le_bytes())
            .collect();
        let source = pin.write_test_source(&encoded);
        let table = gpu.upload_dense_weight(shape, dtype, source)?;
        source.fill(0);
        // Consume immediately on the backend stream with no explicit fence.
        gpu.gather_rows(&mut output, &table, TokenIds::Host(&[1, 0]))?;
        let readback = read(gpu, &output)?;
        let expected = [-0.5_f32, -3.0, 1.0, 2.0];
        for (i, value) in readback.into_iter().enumerate() {
            assert_eq!(
                value.to_bits(),
                expected[(i / WIDTH) * 2 + i % 2].to_bits(),
                "{dtype:?}, index {i}"
            );
        }
    }
    let shape = Shape::new(&[2, (4 * CODE_BYTES) as u64])?;
    let mut output = gpu.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
    let scales = gpu.upload_f32(Shape::new(&[2, 16])?, &[1.0; 32])?;
    let mut encoded = [0xaa; 2 * CODE_BYTES];
    encoded[CODE_BYTES..].fill(0);
    let source = pin.write_test_source(&encoded);
    // Return the zero-fill's destination to the scratch pool without a
    // fence, then replace it with packed codes through the public upload.
    drop(gpu.allocate_f32(Shape::new(&[256])?)?);
    let codes = gpu.upload_u8_classified(
        Shape::new(&[2, CODE_BYTES as u64])?,
        source,
        AllocationClass::Scratch,
    )?;
    source.fill(0x55);
    gpu.packed_gather_rows(&mut output, &codes, &scales, TokenIds::Host(&[1, 0]))?;
    let readback = read(gpu, &output)?;
    assert!(
        readback[..4 * CODE_BYTES]
            .iter()
            .all(|v| v.to_bits() == (-1.0_f32).to_bits())
    );
    assert!(
        readback[4 * CODE_BYTES..]
            .iter()
            .all(|v| v.to_bits() == 1.0_f32.to_bits())
    );
    Ok(())
}

#[test]
#[ignore = "requires real native CUDA device"]
fn borrowed_pageable_upload_consumes_source_before_return_under_backlog() -> Result<()> {
    let limits = ResourceLimits {
        max_allocation_bytes: 4 << 20,
        max_total_bytes: 32 << 20,
        ..LIMITS
    };
    let mut gpu = CudaBackend::new(1, limits)?;
    for bytes in [1_usize << 20, 4 << 20] {
        let shape = Shape::new(&[(bytes / 4) as u64])?;
        let buffer = gpu.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
        let raw = buffer.allocation.raw()?;
        let mut source = vec![0x39; bytes];
        // Queue writes on the consumer stream before the upload. Nothing may
        // synchronize between the copy returning and the caller reusing its bytes.
        for _ in 0..64 {
            gpu.device.raw.zero_fill(raw, bytes)?;
        }
        gpu.device.raw.upload(raw, &source)?;
        source.fill(0xcd);
        std::hint::black_box(&source);
        let values = read(&gpu, &buffer)?;
        assert_eq!(values.len(), bytes / 4);
        assert!(values.iter().all(|v| v.to_bits() == 0x3939_3939));
    }
    Ok(())
}

#[test]
#[ignore = "requires real native CUDA device"]
fn borrowed_upload_failed_ordering_recovers_without_reusing_unconfirmed_storage() -> Result<()> {
    let mut gpu = CudaBackend::new(1, LIMITS)?;
    let shape = Shape::new(&[64])?;
    for unconfirmed in [false, true] {
        let scratch = gpu.allocate_f32(shape)?;
        let address = scratch.allocation.raw()?.device_ptr();
        drop(scratch);
        let active_before = gpu.device.accounting.borrow().report.scratch_bytes;
        gpu.device.raw.fail_next_upload(unconfirmed);
        assert!(matches!(
            gpu.upload_f32(shape, &[2.0; 64]),
            Err(ExecutorError::BackendFailure(_))
        ));
        let active_after = gpu.device.accounting.borrow().report.scratch_bytes;
        assert_eq!(active_after - active_before, u64::from(unconfirmed) * 256);

        let recovered = gpu.upload_f32(shape, &[3.0; 64])?;
        if unconfirmed {
            assert_ne!(recovered.allocation.raw()?.device_ptr(), address);
        }
        assert_eq!(read(&gpu, &recovered)?, vec![3.0; 64]);
    }
    Ok(())
}

#[test]
#[ignore = "requires real native CUDA device"]
fn borrowed_weight_failure_preserves_charge_and_last_weight_readback_release() -> Result<()> {
    let shape = Shape::new(&[4])?;
    let values = [1.0, -2.0, 3.0, -4.0];
    for unconfirmed in [false, true] {
        let mut gpu = CudaBackend::new(1, LIMITS)?;
        let scratch = gpu.upload_f32(shape, &[5.0; 4])?;
        gpu.device.raw.fail_next_upload(unconfirmed);
        assert!(matches!(
            gpu.upload_f32_classified(shape, &values, AllocationClass::Weight),
            Err(ExecutorError::BackendFailure(_))
        ));
        let baseline = gpu.resource_report();
        assert_eq!(baseline.resident_weight_bytes, u64::from(unconfirmed) * 16);
        assert_eq!(baseline.scratch_bytes, 256);

        // No live weight has ever existed; a scratch read can still cache a pin.
        assert_eq!(read(&gpu, &scratch)?.as_slice(), &[5.0; 4]);
        let cached = gpu.resource_report();
        assert_eq!(cached.scratch_bytes, baseline.scratch_bytes + 16);

        // If the readback finishes first, dropping the weight evicts its idle pin.
        let weight = gpu.upload_f32_classified(shape, &values, AllocationClass::Weight)?;
        assert_eq!(read(&gpu, &weight)?.as_slice(), &values);
        let both = gpu.resource_report();
        assert_eq!(
            both.resident_weight_bytes,
            baseline.resident_weight_bytes + 16
        );
        assert_eq!(both.scratch_bytes, cached.scratch_bytes);
        let peak = gpu.peak_accounted_bytes()?;
        drop(weight);
        assert_eq!(gpu.resource_report(), baseline);
        assert_eq!(gpu.peak_accounted_bytes()?, peak);

        // Retire the source before polling its reader. Only the reader owns
        // the pin now; its result must remain readable without recaching it.
        let weight = gpu.upload_f32_classified(shape, &values, AllocationClass::Weight)?;
        let mut reader = gpu.read_f32_async(&weight)?;
        drop(weight);
        let start = Instant::now();
        let retired = loop {
            let report = gpu.resource_report();
            if report.pending_operations == 0 {
                break report;
            }
            assert!(
                start.elapsed() < Duration::from_secs(20),
                "CUDA readback retirement deadline"
            );
            std::thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(
            retired.resident_weight_bytes,
            baseline.resident_weight_bytes
        );
        assert_eq!(retired.scratch_bytes, baseline.scratch_bytes);
        assert_eq!(retired.pending_operation_bytes, 32);
        assert_eq!(
            reader.poll_step(),
            CompletionPoll::Ready(Ok(values.to_vec()))
        );
        assert_eq!(gpu.resource_report(), baseline);

        assert_eq!(read(&gpu, &scratch)?.as_slice(), &[5.0; 4]);
        assert_eq!(gpu.resource_report(), cached);
    }
    Ok(())
}
