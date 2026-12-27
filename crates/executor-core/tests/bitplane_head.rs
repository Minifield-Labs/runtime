//! Real-device qualification. No CPU substitution or adapter-absence skip.
#![cfg(any(target_os = "macos", target_os = "linux"))]
#![allow(clippy::expect_used)]

use std::collections::BTreeMap;

#[cfg(target_os = "linux")]
use minifield_backend_cuda::CudaBackend as Device;
#[cfg(target_os = "macos")]
use minifield_backend_metal::MetalBackend as Device;
use minifield_engine_api::ResourceLimits;

#[path = "bitplane_head/native.rs"]
mod native;
#[path = "bitplane_head/sequence.rs"]
mod sequence;

fn with_limits(limits: ResourceLimits) -> Device {
    #[cfg(target_os = "macos")]
    let backend = Device::new(81, limits);
    #[cfg(target_os = "linux")]
    let backend = Device::new_on_device(81, 0, limits);
    backend.expect("native device and shader compilation required")
}

fn device() -> Device {
    let backend = with_limits(ResourceLimits {
        max_allocation_bytes: 512 << 20,
        max_total_bytes: 2 << 30,
        max_pending_operations: 64,
    });
    eprintln!("{:?}", backend.device_info());
    backend
}

fn counts(backend: &Device) -> BTreeMap<String, u64> {
    backend
        .dispatch_counts()
        .into_iter()
        .map(|(key, value)| (key.to_owned(), value))
        .collect()
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires native Metal 3"]
fn metal_bitplane() {
    native::matrix(device()).expect("Metal head matrix");
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires native CUDA sm_80+"]
fn cuda_bitplane() {
    native::matrix(device()).expect("CUDA head matrix");
}
