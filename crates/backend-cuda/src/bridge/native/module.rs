//! Resolve a complete native module before accepting or publishing PTX.

use super::{
    CUDA_SUCCESS, ContextHandle, CuFunction, CuModule, DriverFns, DynLib, NVRTC_SUCCESS, NvrtcFns,
    NvrtcProgram,
};
use crate::{
    CudaDeviceInfo,
    bridge::valid_ptx,
    kernels::{self, Kernel},
};
use minifield_engine_api::{ExecutorError, Result};
use minifield_kernel_cache::{KernelCacheConfig, KernelCacheReport, Key, Kind};
use std::{cell::Cell, ffi::CString, ptr};

pub(super) fn initialize(
    context: &mut ContextHandle,
    info: &CudaDeviceInfo,
    cache: &KernelCacheConfig,
    open: fn(&[&str]) -> Option<DynLib>,
) -> Result<(Vec<CuFunction>, KernelCacheReport)> {
    let major = info.compute_major;
    let minor = info.compute_minor;
    let arch = format!("--gpu-architecture=compute_{major}{minor}");
    let flags = [arch.as_str(), "--fmad=false", "--std=c++17"];
    let source = kernels::library_source();
    let mut report = KernelCacheReport {
        architecture: format!("sm_{major}{minor}"),
        driver_or_os: info.driver_version.to_string(),
        registered_kernels: Kernel::ALL.len(),
        ..KernelCacheReport::default()
    };
    let loads = Cell::new(0);
    let (mut module, route) = minifield_kernel_cache::ptx(
        cache,
        || {
            (info.driver_version != 0).then(|| {
                Key::new(
                    Kind::Ptx,
                    &report.architecture,
                    &report.driver_or_os,
                    source.as_bytes(),
                    &flags,
                )
            })
        },
        |bytes| {
            let loaded = Module::load(&context.fns, bytes, &loads).ok()?;
            report.cached_modules += 1;
            Some(loaded)
        },
        || -> Result<_> {
            report.nvrtc_opens += 1;
            let lib = open(&[
                "/usr/local/cuda-12.8/targets/x86_64-linux/lib/libnvrtc.so.12",
                "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so.12",
                "libnvrtc.so.12",
            ])
            .ok_or(ExecutorError::Unsupported("CUDA NVRTC library not found"))?;
            let nvrtc = NvrtcFns::load(&lib)?;
            let ptx = compile(&nvrtc, &source, flags, &mut report.source_compiles)?;
            Ok((Module::load(&context.fns, &ptx, &loads)?, ptx))
        },
    )?;
    report.route = route;
    report.module_loads = loads.get();
    report.resolved_functions = module.functions.len();
    context.module = std::mem::replace(&mut module.raw, ptr::null_mut());
    Ok((std::mem::take(&mut module.functions), report))
}

struct Module<'a> {
    driver: &'a DriverFns,
    raw: CuModule,
    functions: Vec<CuFunction>,
}

impl Drop for Module<'_> {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: this module hasn't been transferred to the current context owner.
            unsafe {
                (self.driver.cu_module_unload)(self.raw);
            }
        }
    }
}

impl<'a> Module<'a> {
    fn load(driver: &'a DriverFns, bytes: &[u8], loads: &Cell<usize>) -> Result<Self> {
        let ptx = valid_ptx(bytes).ok_or(ExecutorError::BackendFailure("invalid CUDA PTX"))?;
        let mut raw = ptr::null_mut();
        loads.set(loads.get() + 1);
        // SAFETY: PTX is NUL-terminated and borrowed through the call; no JIT options.
        if unsafe {
            (driver.cu_module_load_data_ex)(
                &raw mut raw,
                ptx.as_ptr().cast(),
                0,
                ptr::null_mut(),
                ptr::null_mut(),
            )
        } != CUDA_SUCCESS
            || raw.is_null()
        {
            return Err(ExecutorError::BackendFailure("CUDA module load failed"));
        }
        let mut module = Self {
            driver,
            raw,
            functions: Vec::with_capacity(Kernel::ALL.len()),
        };
        for kernel in Kernel::ALL {
            let name = CString::new(kernel.name())
                .map_err(|_| ExecutorError::BackendFailure("CUDA kernel name invalid"))?;
            let mut function = ptr::null_mut();
            // SAFETY: the module is live and name is a NUL-terminated registry entry.
            if unsafe { (driver.cu_module_get_function)(&raw mut function, raw, name.as_ptr()) }
                != CUDA_SUCCESS
                || function.is_null()
            {
                return Err(ExecutorError::BackendFailure(
                    "CUDA kernel function lookup failed",
                ));
            }
            module.functions.push(function);
        }
        Ok(module)
    }
}

struct Program<'a> {
    nvrtc: &'a NvrtcFns,
    raw: NvrtcProgram,
}

impl Drop for Program<'_> {
    fn drop(&mut self) {
        // SAFETY: the program is owned here and the NVRTC library is still open.
        unsafe {
            (self.nvrtc.destroy_program)(&raw mut self.raw);
        }
    }
}

fn compile(
    nvrtc: &NvrtcFns,
    source: &str,
    flags: [&str; 3],
    compiles: &mut usize,
) -> Result<Vec<u8>> {
    let source = CString::new(source)
        .map_err(|_| ExecutorError::BackendFailure("CUDA kernel source contains NUL"))?;
    let option = |flag: &str| {
        CString::new(flag).map_err(|_| ExecutorError::BackendFailure("CUDA compiler flag invalid"))
    };
    let options = [option(flags[0])?, option(flags[1])?, option(flags[2])?];
    let pointers = options.each_ref().map(|s| s.as_ptr());
    let mut raw = ptr::null_mut();
    // SAFETY: valid source and program name, no headers.
    if unsafe {
        (nvrtc.create_program)(
            &raw mut raw,
            source.as_ptr(),
            c"kernels.cu".as_ptr(),
            0,
            ptr::null(),
            ptr::null(),
        )
    } != NVRTC_SUCCESS
        || raw.is_null()
    {
        return Err(ExecutorError::BackendFailure(
            "CUDA NVRTC program creation failed",
        ));
    }
    let _program = Program { nvrtc, raw };
    *compiles += 1;
    // SAFETY: the program and all three option strings remain live.
    if unsafe { (nvrtc.compile_program)(raw, 3, pointers.as_ptr()) } != NVRTC_SUCCESS {
        let mut size = 0;
        // SAFETY: query the log for the failed program, then supply that many bytes.
        unsafe {
            if (nvrtc.get_program_log_size)(raw, &raw mut size) == NVRTC_SUCCESS && size > 1 {
                let mut log = vec![0_u8; size];
                if (nvrtc.get_program_log)(raw, log.as_mut_ptr().cast()) == NVRTC_SUCCESS {
                    eprintln!("NVRTC compile error:\n{}", String::from_utf8_lossy(&log));
                }
            }
        }
        return Err(ExecutorError::BackendFailure(
            "CUDA NVRTC compilation failed",
        ));
    }
    let mut size = 0;
    // SAFETY: successful compilation, valid out pointer.
    if unsafe { (nvrtc.get_ptx_size)(raw, &raw mut size) } != NVRTC_SUCCESS || size == 0 {
        return Err(ExecutorError::BackendFailure(
            "CUDA NVRTC PTX size query failed",
        ));
    }
    let mut ptx = vec![0_u8; size];
    // SAFETY: size includes the terminating NUL and the program has not changed.
    if unsafe { (nvrtc.get_ptx)(raw, ptx.as_mut_ptr().cast()) } != NVRTC_SUCCESS {
        return Err(ExecutorError::BackendFailure(
            "CUDA NVRTC PTX retrieval failed",
        ));
    }
    Ok(ptx)
}
