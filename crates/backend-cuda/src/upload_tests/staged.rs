use crate::{
    CudaBackend, CudaFence, bridge::BufferReleaseFault, graph::Fault, upload::STAGING_SLOT_CAPACITY,
};
use minifield_engine_api::{
    AllocationClass, CompletionPoll, DType, ExecutorError, InferenceCompletion, InferenceOps,
    ResourceLimits, ResourceReport, Result, Shape, WeightPiece,
};
use std::time::{Duration, Instant};

fn wait(mut fence: CudaFence) -> Result<()> {
    let start = Instant::now();
    loop {
        if let CompletionPoll::Ready(result) = fence.poll_step() {
            return result;
        }
        assert!(
            start.elapsed() < Duration::from_secs(20),
            "CUDA upload retirement deadline"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
#[ignore = "requires real native CUDA device"]
fn stage_placement_reclaims_device_scratch_without_uncharging_upload_pins() -> Result<()> {
    let mut gpu = CudaBackend::new(
        1,
        ResourceLimits {
            max_allocation_bytes: STAGING_SLOT_CAPACITY,
            max_total_bytes: 128 << 20,
            max_pending_operations: 2,
        },
    )?;
    let baseline = gpu.resource_report();
    let shape = Shape::new(&[1])?;
    let mut upload = gpu
        .begin_weight_upload(shape, DType::F32)?
        .ok_or(ExecutorError::ResourceLimit("expected staged upload"))?;
    assert_eq!(
        upload.stage(WeightPiece::F32(&[7.0])),
        CompletionPoll::Ready(Ok(()))
    );
    wait(gpu.fence()?)?;
    let CompletionPoll::Ready(result) = upload.finish() else {
        panic!("the fence retired the staged upload");
    };
    let weight = result?;
    let pins = ResourceReport {
        resident_weight_bytes: DType::F32.byte_width(),
        scratch_bytes: 2 * STAGING_SLOT_CAPACITY,
        ..baseline
    };
    assert_eq!(gpu.resource_report(), pins);

    drop(gpu.allocate_f32_uninit(shape, AllocationClass::Scratch)?);
    assert!(gpu.resource_report().scratch_bytes > pins.scratch_bytes);
    assert!(gpu.release_idle_device_scratch()?);
    assert_eq!(gpu.resource_report(), pins);
    assert!(!gpu.release_idle_device_scratch()?);

    drop(weight);
    assert_eq!(gpu.resource_report(), baseline);
    Ok(())
}

#[test]
#[ignore = "requires real native CUDA device"]
fn implicit_eviction_failure_precedes_staged_pin_reservations() -> Result<()> {
    let mut gpu = CudaBackend::new(
        1,
        ResourceLimits {
            max_allocation_bytes: STAGING_SLOT_CAPACITY,
            max_total_bytes: 2 * STAGING_SLOT_CAPACITY + 512,
            max_pending_operations: 2,
        },
    )?;
    let shape = Shape::new(&[1])?;
    let first = gpu.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
    let second = gpu.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
    drop((first, second));
    let held = gpu.resource_report();
    gpu.device
        .raw
        .fail_buffer_release_after(0, BufferReleaseFault::Free);
    assert_eq!(
        gpu.begin_weight_upload(shape, DType::F32).err(),
        Some(ExecutorError::BackendFailure(
            "CUDA idle scratch free failed"
        ))
    );
    assert_eq!(gpu.resource_report(), held);
    assert_eq!(
        gpu.admission_report(),
        Err(ExecutorError::BackendFailure(
            "CUDA context has unconfirmed frees"
        ))
    );
    Ok(())
}

#[test]
#[ignore = "requires real native CUDA device"]
fn mixed_upload_fence_retires_owned_but_not_unconfirmed_borrowed() -> Result<()> {
    let bytes = [29; 256];
    let borrowed_bytes = bytes.len() as u64;
    let owned_bytes = DType::F32.byte_width();
    let mut gpu = CudaBackend::new(
        1,
        ResourceLimits {
            max_allocation_bytes: STAGING_SLOT_CAPACITY,
            max_total_bytes: 2 * STAGING_SLOT_CAPACITY + owned_bytes + borrowed_bytes,
            max_pending_operations: 2,
        },
    )?;
    let baseline = gpu.resource_report();

    let scratch = gpu.allocate_f32_uninit(
        Shape::new(&[borrowed_bytes / DType::F32.byte_width()])?,
        AllocationClass::Scratch,
    )?;
    let borrowed_address = scratch.allocation.raw()?.device_ptr();
    drop(scratch);

    let mut owned = gpu
        .begin_weight_upload(Shape::new(&[1])?, DType::F32)?
        .ok_or(ExecutorError::ResourceLimit("expected staged upload"))?;
    // Enqueue a real DMA and hold event observation so it cannot retire
    // during the reciprocal stream ordering of the borrowed fallback.
    gpu.device.graphs.fault.set(Fault::HoldEvent);
    assert_eq!(
        owned.stage(WeightPiece::F32(&[7.0])),
        CompletionPoll::Ready(Ok(()))
    );
    assert!(matches!(owned.finish(), CompletionPoll::Pending));
    let both_pins = ResourceReport {
        resident_weight_bytes: owned_bytes,
        scratch_bytes: borrowed_bytes,
        pending_operation_bytes: 2 * STAGING_SLOT_CAPACITY,
        pending_operations: 1,
        ..baseline
    };
    assert_eq!(gpu.resource_report(), both_pins);

    let shape = Shape::new(&[borrowed_bytes])?;
    gpu.device.raw.force_upload_fallback();
    gpu.device.raw.fail_next_upload(true);
    assert!(matches!(
        gpu.upload_u8_classified(shape, &bytes, AllocationClass::Scratch),
        Err(ExecutorError::BackendFailure("CUDA HtoD copy failed"))
    ));
    assert_eq!(gpu.resource_report(), both_pins);

    assert_eq!(owned.poll_abort(), CompletionPoll::Pending);
    // The second pin was idle and cannot fit in the quarter-budget pool.
    let held = ResourceReport {
        pending_operation_bytes: STAGING_SLOT_CAPACITY,
        ..both_pins
    };
    assert_eq!(gpu.resource_report(), held);

    let mut fence = gpu.fence()?;
    assert_eq!(fence.poll_step(), CompletionPoll::Pending);
    assert_eq!(
        gpu.resource_report(),
        ResourceReport {
            pending_operations: 2,
            ..held
        }
    );
    gpu.device.graphs.fault.set(Fault::None);
    wait(fence)?;

    let borrowed_only = ResourceReport {
        scratch_bytes: borrowed_bytes,
        ..baseline
    };
    assert_eq!(gpu.resource_report(), borrowed_only);
    assert_eq!(owned.poll_abort(), CompletionPoll::Ready(Ok(())));

    let replacement = gpu.upload_u8_classified(shape, &bytes, AllocationClass::Scratch)?;
    assert_ne!(replacement.allocation.raw()?.device_ptr(), borrowed_address);
    assert_eq!(
        gpu.resource_report(),
        ResourceReport {
            scratch_bytes: 2 * borrowed_bytes,
            ..borrowed_only
        }
    );
    Ok(())
}

fn staged_pins_release_with_quarantined_weight(publish: bool) -> Result<()> {
    const TOTAL: u64 = 64 << 20;
    let mut gpu = CudaBackend::new(
        1,
        ResourceLimits {
            max_allocation_bytes: TOTAL,
            max_total_bytes: TOTAL,
            max_pending_operations: 2,
        },
    )?;
    let baseline = gpu.resource_report();
    let shape = Shape::new(&[1])?;
    let weight_bytes = DType::F32.byte_width();
    let mut upload = gpu
        .begin_weight_upload(shape, DType::F32)?
        .ok_or(ExecutorError::ResourceLimit("expected staged upload"))?;
    assert_eq!(
        upload.stage(WeightPiece::F32(&[7.0])),
        CompletionPoll::Ready(Ok(()))
    );
    wait(gpu.fence()?)?;

    let both_pins = 2 * STAGING_SLOT_CAPACITY;
    let (weight, scratch_bytes, pending_operation_bytes) = if publish {
        let CompletionPoll::Ready(result) = upload.finish() else {
            panic!("the fence retired the staged upload");
        };
        (Some(result?), both_pins, 0)
    } else {
        // Both pins are still owned by the retired, unpublished transaction.
        (None, 0, both_pins)
    };
    let prepared = ResourceReport {
        resident_weight_bytes: weight_bytes,
        scratch_bytes,
        pending_operation_bytes,
        ..baseline
    };
    assert_eq!(gpu.resource_report(), prepared);
    assert_eq!(gpu.device.pool.borrow().upload_pins, 2);

    gpu.device.raw.fail_next_upload(true);
    assert!(matches!(
        gpu.upload_f32_classified(shape, &[11.0], AllocationClass::Weight),
        Err(ExecutorError::BackendFailure("CUDA HtoD copy failed"))
    ));
    assert_eq!(
        gpu.resource_report(),
        ResourceReport {
            resident_weight_bytes: 2 * weight_bytes,
            ..prepared
        }
    );

    drop(weight);
    drop(upload);
    let quarantined = ResourceReport {
        resident_weight_bytes: weight_bytes,
        ..baseline
    };
    assert_eq!(gpu.resource_report(), quarantined);
    assert_eq!(gpu.device.pool.borrow().upload_pins, 0);

    // The unconfirmed allocation still consumes Weight budget, but cannot
    // replace the charge for another usable Weight.
    assert!(matches!(
        gpu.allocate_uninit(Shape::new(&[TOTAL])?, DType::U8, AllocationClass::Weight),
        Err(ExecutorError::ResourceLimit(_))
    ));
    let replacement = gpu.upload_f32_classified(shape, &[13.0], AllocationClass::Weight)?;
    assert_eq!(
        gpu.resource_report(),
        ResourceReport {
            resident_weight_bytes: 2 * weight_bytes,
            ..quarantined
        }
    );
    drop(replacement);
    assert_eq!(gpu.resource_report(), quarantined);
    Ok(())
}

#[test]
#[ignore = "requires real native CUDA device"]
fn quarantined_borrowed_weight_does_not_keep_idle_upload_pins() -> Result<()> {
    staged_pins_release_with_quarantined_weight(true)
}

#[test]
#[ignore = "requires real native CUDA device"]
fn quarantined_borrowed_weight_does_not_repool_retired_upload_pins() -> Result<()> {
    staged_pins_release_with_quarantined_weight(false)
}
