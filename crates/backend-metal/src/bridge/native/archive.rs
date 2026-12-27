//! A binary archive supplies device code, not the library functions needed
//! to describe it. Keep the library and archive identity coupled throughout.

use super::{ExecutorError, Kernel, Pipeline, PipelineCaps, Result};
use crate::{archive_key, library_source::library_source};
use dispatch2::DispatchData;
use minifield_kernel_cache::{CacheRoute, KernelCacheConfig, KernelCacheReport, archive};
use objc2::{available, rc::Retained, runtime::ProtocolObject};
use objc2_foundation::{NSArray, NSProcessInfo, NSString, NSURL};
use objc2_metal::{
    MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLCompileOptions, MTLComputePipelineDescriptor,
    MTLComputePipelineState, MTLDevice, MTLLanguageVersion, MTLLibrary, MTLPipelineOption,
};
use std::{collections::BTreeMap, path::Path};

#[cfg(embedded_metallib)]
const IR: Option<&[u8]> = Some(include_bytes!(concat!(
    env!("OUT_DIR"),
    "/library.metallib"
)));
#[cfg(not(embedded_metallib))]
const IR: Option<&[u8]> = None;

type Gpu = ProtocolObject<dyn MTLDevice>;
type Library = ProtocolObject<dyn MTLLibrary>;
type Archive = ProtocolObject<dyn MTLBinaryArchive>;
type State = ProtocolObject<dyn MTLComputePipelineState>;
type Pipelines = BTreeMap<Kernel, Pipeline>;

struct Compiled {
    pipelines: Pipelines,
    output: Option<Retained<Archive>>,
}

fn source_library(gpu: &Gpu, metal3: bool, calls: &mut usize) -> Result<Retained<Library>> {
    let options = MTLCompileOptions::new();
    #[allow(deprecated)]
    options.setFastMathEnabled(false);
    if metal3 {
        options.setLanguageVersion(MTLLanguageVersion::Version3_0);
    }
    *calls += 1;
    gpu.newLibraryWithSource_options_error(&NSString::from_str(library_source()), Some(&options))
        .map_err(|error| {
            eprintln!("Metal shader compiler: {error}");
            ExecutorError::BackendFailure("Metal shader compilation failed")
        })
}

fn url(path: &Path) -> Option<Retained<NSURL>> {
    // Both paths come from the store's exclusively locked native scratch slot,
    // never a filename or directory provided by the application.
    Some(NSURL::fileURLWithPath_isDirectory(
        &NSString::from_str(path.to_str()?),
        false,
    ))
}

fn pipeline(raw: Retained<State>, device_threadgroup_bytes: usize) -> Pipeline {
    let caps = PipelineCaps {
        execution_width: raw.threadExecutionWidth(),
        max_threads: raw.maxTotalThreadsPerThreadgroup(),
        static_bytes: raw.staticThreadgroupMemoryLength(),
        device_threadgroup_bytes,
    };
    Pipeline { raw, caps }
}

fn consume(gpu: &Gpu, library: &Library, path: &Path, hits: &mut usize) -> Option<Compiled> {
    let source = url(path)?;
    let descriptor = MTLBinaryArchiveDescriptor::new();
    descriptor.setUrl(Some(&source));
    let input = gpu.newBinaryArchiveWithDescriptor_error(&descriptor).ok()?;
    let archives = NSArray::from_slice(&[&*input]);

    // Finish each strict lookup while its descriptor and backing archive
    // are live. A miss drops the partial set before the store can rebuild.
    let device_bytes = gpu.maxThreadgroupMemoryLength();
    let mut pipelines = BTreeMap::new();
    for kernel in Kernel::ALL {
        let function = library.newFunctionWithName(&NSString::from_str(kernel.name()))?;
        let descriptor = MTLComputePipelineDescriptor::new();
        descriptor.setComputeFunction(Some(&function));
        descriptor.setBinaryArchives(Some(&archives));
        let raw = gpu
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &descriptor,
                MTLPipelineOption::FailOnBinaryArchiveMiss,
                None,
            )
            .ok()?;
        pipelines.insert(kernel, pipeline(raw, device_bytes));
    }
    *hits = pipelines.len();
    Some(Compiled {
        pipelines,
        output: None,
    })
}

fn serialize(compiled: &Compiled, path: &Path) -> bool {
    let (Some(output), Some(destination)) = (&compiled.output, url(path)) else {
        return false;
    };
    if output.serializeToURL_error(&destination).is_err() {
        return false;
    }
    #[cfg(test)]
    {
        crate::cache_tests::serialized(path)
    }
    #[cfg(not(test))]
    {
        true
    }
}

fn compile(gpu: &Gpu, library: &Library, publish: bool) -> Result<Compiled> {
    let mut output = if publish {
        gpu.newBinaryArchiveWithDescriptor_error(&MTLBinaryArchiveDescriptor::new())
            .ok()
    } else {
        None
    };
    let mut pipelines = BTreeMap::new();
    for kernel in Kernel::ALL {
        let function = library
            .newFunctionWithName(&NSString::from_str(kernel.name()))
            .ok_or(ExecutorError::BackendFailure(
                "Metal shader function missing",
            ))?;
        if let Some(archive) = &output {
            let descriptor = MTLComputePipelineDescriptor::new();
            descriptor.setComputeFunction(Some(&function));
            #[cfg(test)]
            let omit = crate::cache_tests::MODE.get()
                == crate::cache_tests::Serialization::Incomplete
                && kernel == Kernel::ALL[0];
            #[cfg(not(test))]
            let omit = false;
            if !omit
                && archive
                    .addComputePipelineFunctionsWithDescriptor_error(&descriptor)
                    .is_err()
            {
                // Never publish a partially populated pipeline set.
                output = None;
            }
        }
        let raw = gpu
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|_| ExecutorError::BackendFailure("Metal pipeline creation failed"))?;
        pipelines.insert(kernel, pipeline(raw, gpu.maxThreadgroupMemoryLength()));
    }
    Ok(Compiled { pipelines, output })
}

pub(super) fn load(gpu: &Gpu, cache: &KernelCacheConfig) -> Result<(Pipelines, KernelCacheReport)> {
    let name = gpu.name().to_string();
    let id = gpu.registryID();
    let architecture = if available!(macos = 14.0) {
        gpu.architecture().name().to_string()
    } else {
        name.clone()
    };
    let os = NSProcessInfo::processInfo()
        .operatingSystemVersionString()
        .to_string();
    let eligible = cache.enabled
        && available!(macos = 13.0)
        && id != 0
        && !name.is_empty()
        && !architecture.is_empty()
        && !os.is_empty();
    let mut report = KernelCacheReport {
        registered_kernels: Kernel::ALL.len(),
        architecture: format!("{architecture};device={name};registry={id}"),
        driver_or_os: os,
        ..Default::default()
    };
    if !eligible {
        report.route = if cache.enabled {
            CacheRoute::Bypass
        } else {
            CacheRoute::Disabled
        };
        let library = source_library(gpu, false, &mut report.source_compiles)?;
        return Ok((compile(gpu, &library, false)?.pipelines, report));
    }
    let embedded = IR.and_then(|bytes| {
        gpu.newLibraryWithData_error(&DispatchData::from_static_bytes(bytes))
            .ok()
    });
    let (library, ir) = if let Some(library) = embedded {
        (library, IR)
    } else {
        (
            source_library(gpu, true, &mut report.source_compiles)?,
            None,
        )
    };
    let (compiled, route) = archive(
        cache,
        || {
            Some(archive_key(
                &report.architecture,
                &report.driver_or_os,
                library_source(),
                ir,
                false,
            ))
        },
        |path| consume(gpu, &library, path, &mut report.archive_pipelines),
        |publish| match compile(gpu, &library, publish) {
            Err(_) if ir.is_some() => {
                // A driver can accept the library but reject an individual
                // function. Never serialize source pipelines under the IR key.
                let fallback = source_library(gpu, false, &mut report.source_compiles)?;
                compile(gpu, &fallback, false)
            }
            result => result,
        },
        serialize,
    )?;
    report.route = route;
    Ok((compiled.pipelines, report))
}
