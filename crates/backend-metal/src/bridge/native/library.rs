//! Build the full pipeline set from embedded library bytes or built-in MSL.

use super::{ExecutorError, Kernel, Pipeline, PipelineCaps, Result};
use crate::library_source::library_source;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{MTLCompileOptions, MTLComputePipelineState, MTLDevice, MTLLibrary};
use std::collections::BTreeMap;

type Gpu = ProtocolObject<dyn MTLDevice>;
type Pipelines = BTreeMap<Kernel, Pipeline>;

pub(super) fn load(gpu: &Gpu) -> Result<Pipelines> {
    // Unit tests bind an extra interval output absent from the production library.
    #[cfg(all(embedded_metallib, not(test)))]
    {
        let data = dispatch2::DispatchData::from_static_bytes(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/library.metallib"
        )));
        if let Ok(library) = gpu.newLibraryWithData_error(&data)
            && let Ok(pipelines) = compile(gpu, &library)
        {
            return Ok(pipelines);
        }
    }
    let source = library_source();
    #[cfg(test)]
    let source = &format!("#define BITPLANE_INTERVALS 1\n{source}");
    load_source(gpu, source)
}

fn load_source(gpu: &Gpu, source: &str) -> Result<Pipelines> {
    let options = MTLCompileOptions::new();
    #[allow(deprecated)]
    options.setFastMathEnabled(false);
    let library = gpu
        .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))
        .map_err(|error| {
            eprintln!("Metal shader compiler: {error}");
            ExecutorError::BackendFailure("Metal shader compilation failed")
        })?;
    compile(gpu, &library)
}

fn compile(gpu: &Gpu, library: &ProtocolObject<dyn MTLLibrary>) -> Result<Pipelines> {
    let mut pipelines = BTreeMap::new();
    let device_threadgroup_bytes = gpu.maxThreadgroupMemoryLength();
    for kernel in Kernel::ALL {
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
    let pipelines =
        load_source(&gpu, library_source()).expect("compile built-in MSL and create pipelines");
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
