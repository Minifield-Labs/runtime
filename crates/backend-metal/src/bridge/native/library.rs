//! Build supported pipelines from embedded library bytes or built-in MSL.

use super::{ExecutorError, Kernel, Pipeline, PipelineCaps, Result};
use crate::library_source::library_source;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLArgumentBuffersTier, MTLCompileOptions, MTLComputePipelineState, MTLDevice, MTLLibrary,
};
use std::collections::BTreeMap;

type Gpu = ProtocolObject<dyn MTLDevice>;
type Pipelines = BTreeMap<Kernel, Pipeline>;

fn supports_paged_kv(gpu: &Gpu) -> bool {
    // Directly encoded argument buffers require both the gpuAddress API
    // and the Tier 2 pointer layout. MSL compilation alone proves neither.
    objc2::available!(macos = 13.0) && gpu.argumentBuffersSupport() >= MTLArgumentBuffersTier::Tier2
}

pub(super) fn load(gpu: &Gpu) -> Result<Pipelines> {
    let paged_kv = supports_paged_kv(gpu);
    // Unit tests bind an extra interval output absent from the production library.
    #[cfg(all(embedded_metallib, not(test)))]
    {
        let data = dispatch2::DispatchData::from_static_bytes(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/library.metallib"
        )));
        if let Ok(library) = gpu.newLibraryWithData_error(&data)
            && let Ok(pipelines) = compile(gpu, &library, paged_kv)
        {
            return Ok(pipelines);
        }
    }
    let source = library_source();
    #[cfg(test)]
    let source = &format!("#define BITPLANE_INTERVALS 1\n{source}");
    load_source(gpu, source, paged_kv)
}

fn load_source(gpu: &Gpu, source: &str, paged_kv: bool) -> Result<Pipelines> {
    let fallback;
    let source = if paged_kv {
        source
    } else {
        fallback = format!("#define DISABLE_PAGED_KV 1\n{source}");
        &fallback
    };
    let options = MTLCompileOptions::new();
    #[allow(deprecated)]
    options.setFastMathEnabled(false);
    let library = gpu
        .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))
        .map_err(|error| {
            eprintln!("Metal shader compiler: {error}");
            ExecutorError::BackendFailure("Metal shader compilation failed")
        })?;
    compile(gpu, &library, paged_kv)
}

fn compile(
    gpu: &Gpu,
    library: &ProtocolObject<dyn MTLLibrary>,
    paged_kv: bool,
) -> Result<Pipelines> {
    let mut pipelines = BTreeMap::new();
    let device_threadgroup_bytes = gpu.maxThreadgroupMemoryLength();
    for kernel in Kernel::ALL {
        if !paged_kv && crate::kv::KERNELS.contains(&kernel) {
            continue;
        }
        let function = library
            .newFunctionWithName(&NSString::from_str(kernel.name()))
            .ok_or(ExecutorError::BackendFailure(
                "Metal shader function missing",
            ))?;
        let raw = gpu
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|_| ExecutorError::BackendFailure("Metal pipeline creation failed"))?;
        let caps = PipelineCaps {
            execution_width: raw.threadExecutionWidth(),
            max_threads: raw.maxTotalThreadsPerThreadgroup(),
            static_bytes: raw.staticThreadgroupMemoryLength(),
            device_threadgroup_bytes,
        };
        pipelines.insert(kernel, Pipeline { raw, caps });
    }
    Ok(pipelines)
}

#[test]
#[ignore = "requires native Metal runtime MSL compilation"]
#[allow(clippy::expect_used)]
fn runtime_source_builds_every_registered_pipeline() {
    let gpu = objc2_metal::MTLCreateSystemDefaultDevice().expect("native Metal device");
    assert!(
        supports_paged_kv(&gpu),
        "full pipeline gate requires packed KV"
    );
    let pipelines = load_source(&gpu, library_source(), true)
        .expect("compile built-in MSL and create pipelines");
    assert_eq!(pipelines.len(), Kernel::ALL.len());
    for kernel in Kernel::ALL {
        let caps = pipelines[&kernel].caps;
        assert!(
            caps.execution_width > 0 && caps.max_threads >= caps.execution_width,
            "{} unusable: {caps:?}",
            kernel.name()
        );
    }
}

#[test]
#[ignore = "requires native Metal runtime MSL compilation"]
#[allow(clippy::expect_used)]
fn runtime_source_keeps_f32_without_paged_kv() {
    let gpu = objc2_metal::MTLCreateSystemDefaultDevice().expect("native Metal device");
    let pipelines =
        load_source(&gpu, library_source(), false).expect("compile without GPU addresses");
    let queue = gpu.newCommandQueue().expect("native Metal queue");
    let device = super::Device {
        gpu,
        queue,
        pipelines,
    };
    for kernel in Kernel::ALL {
        if crate::kv::KERNELS.contains(&kernel) {
            assert!(matches!(
                device.validate_dispatch(kernel, super::Geometry::Simd32([1; 3])),
                Err(ExecutorError::Unsupported(_))
            ));
        } else {
            device.pipeline_caps(kernel).expect("non-KV pipeline");
        }
    }
}
