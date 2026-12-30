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

fn pinned_uploads(gpu: &mut CudaBackend) -> Result<()> {
    const WIDTH: usize = 8192;
    const CODE_BYTES: usize = 512;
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
fn borrowed_pinned_uploads_preserve_lifetime_and_order() -> Result<()> {
    let mut gpu = CudaBackend::new(1, LIMITS)?;
    pinned_uploads(&mut gpu)?;
    gpu.device.raw.force_upload_fallback();
    pinned_uploads(&mut gpu)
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
