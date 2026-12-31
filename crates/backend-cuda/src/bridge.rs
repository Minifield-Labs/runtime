//! Narrow CUDA Driver + NVRTC dynamic FFI bridge.
//!
//! All `unsafe` FFI calls are isolated here; other modules remain safe Rust.

// A successfully begun capture must be ended on the same thread even if
// recording returns early or unwinds. The returned source is itself an owner.
#[cfg(any(target_os = "linux", test))]
struct CaptureScope<F: FnOnce() -> T, T>(Option<F>, std::marker::PhantomData<fn() -> T>);

#[cfg(any(target_os = "linux", test))]
impl<F: FnOnce() -> T, T> Drop for CaptureScope<F, T> {
    fn drop(&mut self) {
        if let Some(end) = self.0.take() {
            drop(end());
        }
    }
}

#[cfg(any(target_os = "linux", test))]
pub(super) fn capture_scope<T>(
    begin: impl FnOnce() -> minifield_engine_api::Result<()>,
    record: impl FnOnce() -> minifield_engine_api::Result<()>,
    end: impl FnOnce() -> minifield_engine_api::Result<T>,
) -> minifield_engine_api::Result<T> {
    begin()?;
    let mut scope = CaptureScope(Some(end), std::marker::PhantomData);
    record()?;
    let finish = scope
        .0
        .take()
        .ok_or(minifield_engine_api::ExecutorError::BackendFailure(
            "CUDA capture already ended",
        ))?;
    finish()
}

#[cfg(any(test, target_os = "linux"))]
pub(crate) fn valid_ptx(bytes: &[u8]) -> Option<&std::ffi::CStr> {
    let ptx = std::ffi::CStr::from_bytes_with_nul(bytes).ok()?;
    // Do not let a binary image header select the driver's unbounded ELF loader.
    let text = ptx.to_str().ok()?.trim_start();
    (text.starts_with("//") || text.starts_with(".version")).then_some(ptx)
}

#[cfg(target_os = "linux")]
mod native {
    mod graph;
    mod module;
    mod upload;
    use crate::{CudaDeviceInfo, kernels};
    pub(crate) use graph::GraphExec;
    use minifield_engine_api::{ExecutorError, Result, WeightChunk};
    use std::{
        cell::{Cell, OnceCell},
        ffi::{CStr, CString, c_char, c_int, c_void},
        ptr,
        rc::Rc,
    };

    const RTLD_LAZY: c_int = 1;
    const CUDA_SUCCESS: c_int = 0;
    const CUDA_ERROR_NOT_READY: c_int = 600;
    const NVRTC_SUCCESS: c_int = 0;
    const CU_STREAM_NON_BLOCKING: u32 = 1;
    const CU_EVENT_DISABLE_TIMING: u32 = 2;
    const CU_MEMHOSTALLOC_PORTABLE: u32 = 1;
    const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
    const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
    const CUBLAS_STATUS_SUCCESS: c_int = 0;
    const CUBLAS_OP_N: c_int = 0;
    const CUBLAS_OP_T: c_int = 1;

    type CuDevice = c_int;
    type CuContext = *mut c_void;
    type CuModule = *mut c_void;
    type CuFunction = *mut c_void;
    type CuStream = *mut c_void;
    type CuEvent = *mut c_void;
    type CuDevicePtr = u64;
    type NvrtcProgram = *mut c_void;
    type CublasHandle = *mut c_void;

    mod virtual_memory {
        include!("bridge/vmm.rs");
    }
    pub(crate) use virtual_memory::Memory;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct Params {
        pub(crate) v: [u32; 16],
    }

    struct DynLib(*mut c_void);

    impl DynLib {
        fn open(candidates: &[&str]) -> Option<Self> {
            for &path in candidates {
                let Ok(cpath) = CString::new(path) else {
                    continue;
                };
                // SAFETY: `cpath` is a valid NUL-terminated string.
                let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_LAZY) };
                if !handle.is_null() {
                    return Some(Self(handle));
                }
            }
            None
        }

        unsafe fn sym<T: Copy>(&self, name: &CStr) -> Result<T> {
            // SAFETY: `self.0` is a live dlopen handle and `name` is NUL-terminated.
            let ptr = unsafe { dlsym(self.0, name.as_ptr()) };
            if ptr.is_null() {
                return Err(ExecutorError::BackendFailure(
                    "required CUDA/NVRTC symbol missing",
                ));
            }
            // SAFETY: caller matches the C symbol signature to function pointer `T`.
            Ok(unsafe { ptr::read((&raw const ptr).cast::<T>()) })
        }
    }

    impl Drop for DynLib {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was opened by `dlopen` and is closed once.
                unsafe {
                    let _ = dlclose(self.0);
                }
            }
        }
    }

    #[allow(clippy::struct_field_names)]
    struct DriverFns {
        graphs: Option<graph::Functions>,
        uploads: upload::Functions,
        cu_init: unsafe extern "C" fn(u32) -> c_int,
        cu_driver_get_version: unsafe extern "C" fn(*mut c_int) -> c_int,
        cu_device_get_count: unsafe extern "C" fn(*mut c_int) -> c_int,
        cu_device_get: unsafe extern "C" fn(*mut CuDevice, c_int) -> c_int,
        cu_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> c_int,
        cu_device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> c_int,
        cu_ctx_create: unsafe extern "C" fn(*mut CuContext, u32, CuDevice) -> c_int,
        cu_ctx_destroy: unsafe extern "C" fn(CuContext) -> c_int,
        cu_ctx_set_current: unsafe extern "C" fn(CuContext) -> c_int,
        cu_module_load_data_ex: unsafe extern "C" fn(
            *mut CuModule,
            *const c_void,
            u32,
            *mut c_int,
            *mut *mut c_void,
        ) -> c_int,
        cu_module_unload: unsafe extern "C" fn(CuModule) -> c_int,
        cu_module_get_function:
            unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> c_int,
        cu_stream_create: unsafe extern "C" fn(*mut CuStream, u32) -> c_int,
        cu_stream_destroy: unsafe extern "C" fn(CuStream) -> c_int,
        cu_stream_synchronize: unsafe extern "C" fn(CuStream) -> c_int,
        cu_event_create: unsafe extern "C" fn(*mut CuEvent, u32) -> c_int,
        cu_event_destroy: unsafe extern "C" fn(CuEvent) -> c_int,
        cu_event_record: unsafe extern "C" fn(CuEvent, CuStream) -> c_int,
        cu_event_query: unsafe extern "C" fn(CuEvent) -> c_int,
        cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> c_int,
        cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> c_int,
        cu_mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> c_int,
        vmm: Option<virtual_memory::Functions>,
        #[cfg(test)]
        cu_memcpy_htod: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> c_int,
        #[cfg(test)]
        cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> c_int,
        cu_memset_d8_async: unsafe extern "C" fn(CuDevicePtr, u8, usize, CuStream) -> c_int,
        cu_memcpy_htod_async:
            unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> c_int,
        cu_memcpy_dtoh_async:
            unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> c_int,
        cu_memcpy_dtod_async:
            unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize, CuStream) -> c_int,
        cu_mem_host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> c_int,
        cu_mem_free_host: unsafe extern "C" fn(*mut c_void) -> c_int,
        cu_launch_kernel: unsafe extern "C" fn(
            CuFunction,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            CuStream,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> c_int,
    }

    impl DriverFns {
        fn load(lib: &DynLib) -> Result<Self> {
            // SAFETY: symbol names match the CUDA Driver API C signatures.
            unsafe {
                Ok(Self {
                    graphs: graph::Functions::load(lib),
                    uploads: upload::Functions::load(lib)?,
                    cu_init: lib.sym(c"cuInit")?,
                    cu_driver_get_version: lib.sym(c"cuDriverGetVersion")?,
                    cu_device_get_count: lib.sym(c"cuDeviceGetCount")?,
                    cu_device_get: lib.sym(c"cuDeviceGet")?,
                    cu_device_get_name: lib.sym(c"cuDeviceGetName")?,
                    cu_device_get_attribute: lib.sym(c"cuDeviceGetAttribute")?,
                    cu_ctx_create: lib.sym(c"cuCtxCreate_v2")?,
                    cu_ctx_destroy: lib.sym(c"cuCtxDestroy_v2")?,
                    cu_ctx_set_current: lib.sym(c"cuCtxSetCurrent")?,
                    cu_module_load_data_ex: lib.sym(c"cuModuleLoadDataEx")?,
                    cu_module_unload: lib.sym(c"cuModuleUnload")?,
                    cu_module_get_function: lib.sym(c"cuModuleGetFunction")?,
                    cu_stream_create: lib.sym(c"cuStreamCreate")?,
                    cu_stream_destroy: lib.sym(c"cuStreamDestroy_v2")?,
                    cu_stream_synchronize: lib.sym(c"cuStreamSynchronize")?,
                    cu_event_create: lib.sym(c"cuEventCreate")?,
                    cu_event_destroy: lib.sym(c"cuEventDestroy_v2")?,
                    cu_event_record: lib.sym(c"cuEventRecord")?,
                    cu_event_query: lib.sym(c"cuEventQuery")?,
                    cu_mem_alloc: lib.sym(c"cuMemAlloc_v2")?,
                    cu_mem_free: lib.sym(c"cuMemFree_v2")?,
                    cu_mem_get_info: lib.sym(c"cuMemGetInfo_v2")?,
                    vmm: virtual_memory::Functions::load(lib),
                    #[cfg(test)]
                    cu_memcpy_htod: lib.sym(c"cuMemcpyHtoD_v2")?,
                    #[cfg(test)]
                    cu_memcpy_dtoh: lib.sym(c"cuMemcpyDtoH_v2")?,
                    cu_memset_d8_async: lib.sym(c"cuMemsetD8Async")?,
                    cu_memcpy_htod_async: lib.sym(c"cuMemcpyHtoDAsync_v2")?,
                    cu_memcpy_dtoh_async: lib.sym(c"cuMemcpyDtoHAsync_v2")?,
                    cu_memcpy_dtod_async: lib.sym(c"cuMemcpyDtoDAsync_v2")?,
                    cu_mem_host_alloc: lib.sym(c"cuMemHostAlloc")?,
                    cu_mem_free_host: lib.sym(c"cuMemFreeHost")?,
                    cu_launch_kernel: lib.sym(c"cuLaunchKernel")?,
                })
            }
        }
    }

    struct NvrtcFns {
        create_program: unsafe extern "C" fn(
            *mut NvrtcProgram,
            *const c_char,
            *const c_char,
            c_int,
            *const *const c_char,
            *const *const c_char,
        ) -> c_int,
        destroy_program: unsafe extern "C" fn(*mut NvrtcProgram) -> c_int,
        compile_program: unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> c_int,
        get_ptx_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> c_int,
        get_ptx: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> c_int,
        get_program_log_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> c_int,
        get_program_log: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> c_int,
    }

    impl NvrtcFns {
        fn load(lib: &DynLib) -> Result<Self> {
            // SAFETY: symbol names match the NVRTC C signatures.
            unsafe {
                Ok(Self {
                    create_program: lib.sym(c"nvrtcCreateProgram")?,
                    destroy_program: lib.sym(c"nvrtcDestroyProgram")?,
                    compile_program: lib.sym(c"nvrtcCompileProgram")?,
                    get_ptx_size: lib.sym(c"nvrtcGetPTXSize")?,
                    get_ptx: lib.sym(c"nvrtcGetPTX")?,
                    get_program_log_size: lib.sym(c"nvrtcGetProgramLogSize")?,
                    get_program_log: lib.sym(c"nvrtcGetProgramLog")?,
                })
            }
        }
    }

    struct CublasFns {
        create: unsafe extern "C" fn(*mut CublasHandle) -> c_int,
        destroy: unsafe extern "C" fn(CublasHandle) -> c_int,
        set_stream: unsafe extern "C" fn(CublasHandle, CuStream) -> c_int,
        sgemm: unsafe extern "C" fn(
            CublasHandle,
            c_int,
            c_int,
            c_int,
            c_int,
            c_int,
            *const f32,
            *const c_void,
            c_int,
            *const c_void,
            c_int,
            *const f32,
            *mut c_void,
            c_int,
        ) -> c_int,
    }

    impl CublasFns {
        fn load(lib: &DynLib) -> Option<Self> {
            // SAFETY: symbol names match the cuBLAS C API signatures.
            unsafe {
                Some(Self {
                    create: lib.sym(c"cublasCreate_v2").ok()?,
                    destroy: lib.sym(c"cublasDestroy_v2").ok()?,
                    set_stream: lib.sym(c"cublasSetStream_v2").ok()?,
                    sgemm: lib.sym(c"cublasSgemm_v2").ok()?,
                })
            }
        }
    }

    #[cfg(test)]
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(crate) enum BufferReleaseFault {
        Activate,
        Free,
    }

    /// Shared CUDA context ownership so buffers/events/staging dropped after
    /// `CudaBackend` still free cleanly before `cuCtxDestroy_v2`.
    struct ContextHandle {
        device: CuDevice,
        _cuda_lib: DynLib,
        cublas_lib: Option<DynLib>,
        cublas: Option<(CublasFns, CublasHandle)>,
        fns: DriverFns,
        ctx: CuContext,
        stream: CuStream,
        module: CuModule,
        defer_frees: Cell<bool>,
        #[cfg(test)]
        release_fault: Cell<Option<(usize, BufferReleaseFault)>>,
    }

    impl ContextHandle {
        fn require_allocation_context(&self) -> Result<()> {
            if self.defer_frees.get() {
                return Err(ExecutorError::BackendFailure(
                    "CUDA context has unconfirmed frees",
                ));
            }
            Ok(())
        }

        fn make_current(&self) -> Result<()> {
            // SAFETY: `self.ctx` is a live CUDA context.
            let rc = unsafe { (self.fns.cu_ctx_set_current)(self.ctx) };
            if rc != CUDA_SUCCESS {
                return Err(ExecutorError::BackendFailure(
                    "CUDA context activation failed",
                ));
            }
            Ok(())
        }
    }

    impl Drop for ContextHandle {
        fn drop(&mut self) {
            // SAFETY: all child handles have been dropped. If the final stream
            // drain failed, context destruction reclaims their CUDA resources.
            unsafe {
                let _ = (self.fns.cu_ctx_set_current)(self.ctx);
                if let Some((cublas, handle)) = &self.cublas
                    && !handle.is_null()
                {
                    let _ = (cublas.destroy)(*handle);
                }
                if !self.module.is_null() {
                    let _ = (self.fns.cu_module_unload)(self.module);
                }
                if !self.stream.is_null() {
                    let _ = (self.fns.cu_stream_destroy)(self.stream);
                }
                if !self.ctx.is_null() {
                    let _ = (self.fns.cu_ctx_destroy)(self.ctx);
                }
            }
        }
    }

    pub(crate) struct Buffer {
        ctx: Rc<ContextHandle>,
        ptr: CuDevicePtr,
        len: usize,
        upload_unconfirmed: Cell<bool>,
    }

    impl Buffer {
        pub(crate) fn table_words(&self) -> Result<[u32; 2]> {
            if !self.len.is_multiple_of(8) {
                return Err(ExecutorError::InvalidShape("truncated CUDA KV page table"));
            }
            let bytes = self.ptr.to_le_bytes();
            let (words, _) = bytes.as_chunks::<4>();
            Ok([u32::from_le_bytes(words[0]), u32::from_le_bytes(words[1])])
        }

        pub(crate) fn free_table(&mut self) -> Result<()> {
            self.free_confirmed("CUDA KV page table free failed")
        }

        pub(crate) fn free_idle_scratch(&mut self) -> Result<()> {
            self.ctx.require_allocation_context()?;
            self.free_confirmed("CUDA idle scratch free failed")
        }

        // Only a last-reference table or a retired pooled block reaches here.
        fn free_confirmed(&mut self, failure: &'static str) -> Result<()> {
            #[cfg(test)]
            let fault = self.ctx.release_fault.get().and_then(|(remaining, fault)| {
                self.ctx
                    .release_fault
                    .set(remaining.checked_sub(1).map(|n| (n, fault)));
                (remaining == 0).then_some(fault)
            });
            let release = || {
                #[cfg(test)]
                if fault == Some(BufferReleaseFault::Activate) {
                    return Err(ExecutorError::BackendFailure(
                        "CUDA context activation failed",
                    ));
                }
                self.ctx.make_current()?;
                #[cfg(test)]
                if fault == Some(BufferReleaseFault::Free) {
                    return Err(ExecutorError::BackendFailure(failure));
                }
                // SAFETY: this unique buffer is retired and was allocated in
                // the now-current context. No submitted work retains it.
                if unsafe { (self.ctx.fns.cu_mem_free)(self.ptr) } != CUDA_SUCCESS {
                    return Err(ExecutorError::BackendFailure(failure));
                }
                Ok(())
            };
            release().inspect_err(|_| self.ctx.defer_frees.set(true))?;
            self.ptr = 0;
            Ok(())
        }

        pub(crate) const fn device_ptr(&self) -> CuDevicePtr {
            self.ptr
        }

        pub(crate) const fn byte_len(&self) -> usize {
            self.len
        }

        pub(crate) fn upload_unconfirmed(&self) -> bool {
            self.upload_unconfirmed.get()
        }
    }

    impl Drop for Buffer {
        fn drop(&mut self) {
            if self.ptr != 0 && !self.ctx.defer_frees.get() && !self.upload_unconfirmed() {
                // SAFETY: `self.ptr` was allocated by `cuMemAlloc_v2` in `self.ctx`.
                unsafe {
                    let _ = (self.ctx.fns.cu_ctx_set_current)(self.ctx.ctx);
                    let _ = (self.ctx.fns.cu_mem_free)(self.ptr);
                }
            }
        }
    }

    pub(crate) struct Event {
        ctx: Rc<ContextHandle>,
        raw: CuEvent,
    }

    impl Event {
        pub(crate) fn record(&self) -> Result<()> {
            self.ctx.make_current()?;
            // SAFETY: the event and stream belong to the same live context.
            if unsafe { (self.ctx.fns.cu_event_record)(self.raw, self.ctx.stream) } != CUDA_SUCCESS
            {
                return Err(ExecutorError::BackendFailure("CUDA event record failed"));
            }
            Ok(())
        }

        pub(crate) fn poll(&self) -> Option<Result<()>> {
            if let Err(err) = self.ctx.make_current() {
                return Some(Err(err));
            }
            // SAFETY: `self.raw` is a live recorded CUDA event.
            let rc = unsafe { (self.ctx.fns.cu_event_query)(self.raw) };
            match rc {
                CUDA_SUCCESS => Some(Ok(())),
                CUDA_ERROR_NOT_READY => None,
                _ => Some(Err(ExecutorError::BackendFailure(
                    "CUDA event query failed",
                ))),
            }
        }
    }

    impl Drop for Event {
        fn drop(&mut self) {
            if !self.raw.is_null() && !self.ctx.defer_frees.get() {
                // SAFETY: `self.raw` was created by `cuEventCreate` in `self.ctx`.
                unsafe {
                    let _ = (self.ctx.fns.cu_ctx_set_current)(self.ctx.ctx);
                    let _ = (self.ctx.fns.cu_event_destroy)(self.raw);
                }
            }
        }
    }

    pub(crate) struct PinnedHost {
        ctx: Rc<ContextHandle>,
        ptr: *mut c_void,
        len: usize,
    }

    impl PinnedHost {
        pub(crate) fn read_f32_completed(&self, bytes: usize) -> Result<Vec<f32>> {
            if bytes > self.len || bytes % 4 != 0 {
                return Err(ExecutorError::BackendFailure(
                    "CUDA readback staging length mismatch",
                ));
            }
            let count = bytes / 4;
            let mut values = Vec::new();
            values.try_reserve_exact(count).map_err(|_| {
                ExecutorError::ResourceLimit("CUDA readback result allocation failed")
            })?;
            // SAFETY: event completion has been observed before calling this;
            // `self.ptr` holds `bytes` readable initialized bytes.
            let slice = unsafe { std::slice::from_raw_parts(self.ptr.cast::<u8>(), bytes) };
            for word in slice.chunks_exact(4) {
                values.push(f32::from_le_bytes([word[0], word[1], word[2], word[3]]));
            }
            Ok(values)
        }
    }

    impl Drop for PinnedHost {
        fn drop(&mut self) {
            if !self.ptr.is_null() && !self.ctx.defer_frees.get() {
                // SAFETY: `self.ptr` was allocated by `cuMemHostAlloc` in `self.ctx`.
                unsafe {
                    let _ = (self.ctx.fns.cu_ctx_set_current)(self.ctx.ctx);
                    let _ = (self.ctx.fns.cu_mem_free_host)(self.ptr);
                }
            }
        }
    }

    pub(crate) struct Device {
        ctx: Rc<ContextHandle>,
        functions: Vec<CuFunction>,
        upload_event: OnceCell<Event>,
        #[cfg(test)]
        force_upload_fallback: Cell<bool>,
        #[cfg(test)]
        upload_fault: Cell<Option<bool>>,
    }

    impl Drop for Device {
        fn drop(&mut self) {
            // Last device teardown only. The owner drops this bridge before
            // releasing any unconfirmed submissions and pinned destinations.
            // SAFETY: the stream belongs to this still-live context.
            if self.ctx.make_current().is_err()
                || unsafe { (self.ctx.fns.cu_stream_synchronize)(self.ctx.stream) } != CUDA_SUCCESS
            {
                self.ctx.defer_frees.set(true);
            }
        }
    }

    impl Device {
        pub(crate) fn new(
            ordinal: u32,
            cache: &crate::KernelCacheConfig,
        ) -> Result<(Self, CudaDeviceInfo, crate::KernelCacheReport)> {
            Self::with_opener(ordinal, cache, DynLib::open)
        }

        #[cfg(test)]
        pub(crate) fn without_nvrtc(
            cache: &crate::KernelCacheConfig,
        ) -> Result<(Self, CudaDeviceInfo, crate::KernelCacheReport)> {
            Self::with_opener(0, cache, |_| None)
        }

        #[allow(clippy::too_many_lines)]
        fn with_opener(
            ordinal: u32,
            cache: &crate::KernelCacheConfig,
            open: fn(&[&str]) -> Option<DynLib>,
        ) -> Result<(Self, CudaDeviceInfo, crate::KernelCacheReport)> {
            let cuda_lib = DynLib::open(&["libcuda.so.1", "libcuda.so"])
                .ok_or(ExecutorError::Unsupported("CUDA driver library not found"))?;
            let cublas_lib = DynLib::open(&[
                "/usr/local/cuda-12.8/targets/x86_64-linux/lib/libcublas.so.12",
                "/usr/local/cuda/targets/x86_64-linux/lib/libcublas.so.12",
                "libcublas.so.12",
            ]);

            let fns = DriverFns::load(&cuda_lib)?;

            // SAFETY: `cuInit(0)` is safe to call repeatedly.
            if unsafe { (fns.cu_init)(0) } != CUDA_SUCCESS {
                return Err(ExecutorError::Unsupported(
                    "CUDA driver initialization failed",
                ));
            }

            let mut driver_version: c_int = 0;
            // SAFETY: valid out pointer.
            if unsafe { (fns.cu_driver_get_version)(&raw mut driver_version) } != CUDA_SUCCESS {
                driver_version = 0;
            }

            let mut count: c_int = 0;
            // SAFETY: valid out pointer.
            if unsafe { (fns.cu_device_get_count)(&raw mut count) } != CUDA_SUCCESS || count <= 0 {
                return Err(ExecutorError::Unsupported("no CUDA device available"));
            }
            let ordinal_i32 = c_int::try_from(ordinal)
                .map_err(|_| ExecutorError::InvalidArgument("CUDA device ordinal invalid"))?;
            if ordinal_i32 >= count {
                return Err(ExecutorError::InvalidArgument(
                    "CUDA device ordinal out of range",
                ));
            }

            let mut dev: CuDevice = 0;
            // SAFETY: valid ordinal < count.
            if unsafe { (fns.cu_device_get)(&raw mut dev, ordinal_i32) } != CUDA_SUCCESS {
                return Err(ExecutorError::BackendFailure("CUDA device lookup failed"));
            }

            let mut name_buf = [0_u8; 256];
            // SAFETY: `name_buf` has 256 writable bytes.
            let name = if unsafe {
                (fns.cu_device_get_name)(
                    name_buf.as_mut_ptr().cast::<c_char>(),
                    c_int::try_from(name_buf.len()).unwrap_or(256),
                    dev,
                )
            } == CUDA_SUCCESS
            {
                let end = name_buf
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(name_buf.len());
                String::from_utf8_lossy(&name_buf[..end]).into_owned()
            } else {
                format!("CUDA Device {ordinal}")
            };

            let mut major: c_int = 0;
            let mut minor: c_int = 0;
            // SAFETY: valid out pointers.
            if unsafe {
                (fns.cu_device_get_attribute)(
                    &raw mut major,
                    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                    dev,
                )
            } != CUDA_SUCCESS
                || unsafe {
                    (fns.cu_device_get_attribute)(
                        &raw mut minor,
                        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                        dev,
                    )
                } != CUDA_SUCCESS
            {
                return Err(ExecutorError::BackendFailure(
                    "CUDA compute capability query failed",
                ));
            }

            let mut ctx: CuContext = ptr::null_mut();
            // SAFETY: creating context on valid device `dev`.
            if unsafe { (fns.cu_ctx_create)(&raw mut ctx, 0, dev) } != CUDA_SUCCESS || ctx.is_null()
            {
                return Err(ExecutorError::BackendFailure(
                    "CUDA context creation failed",
                ));
            }

            let mut stream: CuStream = ptr::null_mut();
            // SAFETY: creating non-blocking stream in current context.
            if unsafe { (fns.cu_stream_create)(&raw mut stream, CU_STREAM_NON_BLOCKING) }
                != CUDA_SUCCESS
                || stream.is_null()
            {
                // SAFETY: cleanup context on failure.
                unsafe {
                    let _ = (fns.cu_ctx_destroy)(ctx);
                }
                return Err(ExecutorError::BackendFailure("CUDA stream creation failed"));
            }

            let mut handle = ContextHandle {
                device: dev,
                _cuda_lib: cuda_lib,
                cublas_lib,
                cublas: None,
                fns,
                ctx,
                stream,
                module: ptr::null_mut(),
                defer_frees: Cell::new(false),
                #[cfg(test)]
                release_fault: Cell::new(None),
            };
            let info = CudaDeviceInfo {
                name,
                ordinal,
                compute_major: u32::try_from(major).unwrap_or(0),
                compute_minor: u32::try_from(minor).unwrap_or(0),
                driver_version: u32::try_from(driver_version).unwrap_or(0),
                api: "cuda",
            };
            if major <= 0 || minor < 0 {
                return Err(ExecutorError::BackendFailure(
                    "invalid CUDA compute capability",
                ));
            }
            let (functions, report) = module::initialize(&mut handle, &info, cache, open)?;
            handle.cublas = handle.cublas_lib.as_ref().and_then(|lib| {
                let cfns = CublasFns::load(lib)?;
                let mut h: CublasHandle = ptr::null_mut();
                // SAFETY: current context is active; creating cuBLAS handle bound to `stream`.
                if unsafe { (cfns.create)(&raw mut h) } != CUBLAS_STATUS_SUCCESS || h.is_null() {
                    return None;
                }
                if unsafe { (cfns.set_stream)(h, stream) } != CUBLAS_STATUS_SUCCESS {
                    unsafe {
                        let _ = (cfns.destroy)(h);
                    }
                    return None;
                }
                Some((cfns, h))
            });

            Ok((
                Self {
                    ctx: Rc::new(handle),
                    functions,
                    upload_event: OnceCell::new(),
                    #[cfg(test)]
                    force_upload_fallback: Cell::new(false),
                    #[cfg(test)]
                    upload_fault: Cell::new(None),
                },
                info,
                report,
            ))
        }

        pub(crate) fn require_allocation_context(&self) -> Result<()> {
            self.ctx.require_allocation_context()
        }

        #[cfg(test)]
        pub(crate) fn fail_buffer_release_after(
            &self,
            successful: usize,
            fault: BufferReleaseFault,
        ) {
            self.ctx.release_fault.set(Some((successful, fault)));
        }

        pub(crate) fn allocate(&self, len: usize) -> Result<Buffer> {
            self.ctx.make_current()?;
            let mut ptr: CuDevicePtr = 0;
            // SAFETY: `len > 0` enforced by caller.
            if unsafe { (self.ctx.fns.cu_mem_alloc)(&raw mut ptr, len) } != CUDA_SUCCESS || ptr == 0
            {
                return Err(ExecutorError::ResourceLimit(
                    "CUDA device allocation failed",
                ));
            }
            Ok(Buffer {
                ctx: Rc::clone(&self.ctx),
                ptr,
                len,
                upload_unconfirmed: Cell::new(false),
            })
        }

        pub(crate) fn upload_range(
            &self,
            dst: &Buffer,
            offset: u64,
            pin: &mut PinnedHost,
            chunk: WeightChunk<'_>,
        ) -> Result<()> {
            if !Rc::ptr_eq(&self.ctx, &dst.ctx) || !Rc::ptr_eq(&self.ctx, &pin.ctx) {
                return Err(ExecutorError::WrongBackend);
            }
            let len = match chunk {
                WeightChunk::U8(bytes) => bytes.len(),
                WeightChunk::F32(values) => std::mem::size_of_val(values),
            };
            if len == 0
                || len > pin.len
                || offset
                    .checked_add(len as u64)
                    .is_none_or(|end| end > dst.len as u64)
            {
                return Err(ExecutorError::OutOfBounds("CUDA upload exceeds storage"));
            }
            let address = dst
                .ptr
                .checked_add(offset)
                .ok_or(ExecutorError::Overflow("CUDA upload address overflows"))?;
            self.ctx.make_current()?;
            // SAFETY: this fresh, exclusive pin has room for the full slice.
            // The submission owns both checked allocations through retirement.
            let rc = unsafe {
                match chunk {
                    WeightChunk::U8(bytes) => {
                        ptr::copy_nonoverlapping(bytes.as_ptr(), pin.ptr.cast::<u8>(), len);
                    }
                    WeightChunk::F32(values) => {
                        let out = pin.ptr.cast::<[u8; 4]>();
                        for (index, value) in values.iter().enumerate() {
                            out.add(index).write(value.to_le_bytes());
                        }
                    }
                }
                (self.ctx.fns.cu_memcpy_htod_async)(address, pin.ptr, len, self.ctx.stream)
            };
            if rc != CUDA_SUCCESS {
                return Err(ExecutorError::BackendFailure("CUDA weight copy failed"));
            }
            Ok(())
        }

        pub(crate) fn zero_fill(&self, dst: &Buffer, len: usize) -> Result<()> {
            if len == 0 {
                return Ok(());
            }
            if len > dst.len {
                return Err(ExecutorError::OutOfBounds("CUDA zero_fill exceeds buffer"));
            }
            self.ctx.make_current()?;
            // SAFETY: `dst.ptr` has at least `len` bytes.
            if unsafe { (self.ctx.fns.cu_memset_d8_async)(dst.ptr, 0, len, self.ctx.stream) }
                != CUDA_SUCCESS
            {
                return Err(ExecutorError::BackendFailure("CUDA memset failed"));
            }
            Ok(())
        }

        pub(crate) fn copy_dtod(&self, dst: &Buffer, src: &Buffer, len: usize) -> Result<()> {
            if len == 0 {
                return Ok(());
            }
            if len > dst.len || len > src.len {
                return Err(ExecutorError::OutOfBounds("CUDA DtoD copy exceeds buffer"));
            }
            self.ctx.make_current()?;
            // SAFETY: both device pointers have at least `len` bytes.
            if unsafe {
                (self.ctx.fns.cu_memcpy_dtod_async)(dst.ptr, src.ptr, len, self.ctx.stream)
            } != CUDA_SUCCESS
            {
                return Err(ExecutorError::BackendFailure("CUDA DtoD copy failed"));
            }
            Ok(())
        }

        pub(crate) fn copy_dtod_range(
            &self,
            dst: &Buffer,
            src: &Buffer,
            offset: u64,
            len: usize,
        ) -> Result<()> {
            if !Rc::ptr_eq(&self.ctx, &dst.ctx) || !Rc::ptr_eq(&self.ctx, &src.ctx) {
                return Err(ExecutorError::WrongBackend);
            }
            if len == 0
                || len > dst.len
                || offset
                    .checked_add(len as u64)
                    .is_none_or(|end| end > src.len as u64)
            {
                return Err(ExecutorError::OutOfBounds("CUDA DtoD copy exceeds buffer"));
            }
            let address = src
                .ptr
                .checked_add(offset)
                .ok_or(ExecutorError::Overflow("CUDA DtoD address overflows"))?;
            self.ctx.make_current()?;
            // SAFETY: the checked source range and destination both cover `len` bytes.
            if unsafe {
                (self.ctx.fns.cu_memcpy_dtod_async)(dst.ptr, address, len, self.ctx.stream)
            } != CUDA_SUCCESS
            {
                return Err(ExecutorError::BackendFailure("CUDA DtoD copy failed"));
            }
            Ok(())
        }

        pub(crate) fn alloc_pinned(&self, len: usize) -> Result<PinnedHost> {
            self.ctx.make_current()?;
            let mut ptr: *mut c_void = ptr::null_mut();
            // SAFETY: `len > 0` enforced by caller.
            if unsafe {
                (self.ctx.fns.cu_mem_host_alloc)(&raw mut ptr, len, CU_MEMHOSTALLOC_PORTABLE)
            } != CUDA_SUCCESS
                || ptr.is_null()
            {
                return Err(ExecutorError::ResourceLimit(
                    "CUDA pinned host allocation failed",
                ));
            }
            Ok(PinnedHost {
                ctx: Rc::clone(&self.ctx),
                ptr,
                len,
            })
        }

        pub(crate) fn copy_dtoh_async(
            &self,
            dst: &PinnedHost,
            src: &Buffer,
            len: usize,
        ) -> Result<()> {
            if len == 0 {
                return Ok(());
            }
            if len > dst.len || len > src.len {
                return Err(ExecutorError::OutOfBounds("CUDA DtoH copy exceeds buffer"));
            }
            self.ctx.make_current()?;
            // SAFETY: `dst` is pinned host memory and `src` is valid device memory of `len` bytes.
            if unsafe {
                (self.ctx.fns.cu_memcpy_dtoh_async)(dst.ptr, src.ptr, len, self.ctx.stream)
            } != CUDA_SUCCESS
            {
                return Err(ExecutorError::BackendFailure("CUDA DtoH copy failed"));
            }
            Ok(())
        }

        pub(crate) fn create_event(&self) -> Result<Event> {
            self.ctx.make_current()?;
            let mut raw: CuEvent = ptr::null_mut();
            // SAFETY: creating non-timing CUDA event.
            if unsafe { (self.ctx.fns.cu_event_create)(&raw mut raw, CU_EVENT_DISABLE_TIMING) }
                != CUDA_SUCCESS
                || raw.is_null()
            {
                return Err(ExecutorError::BackendFailure("CUDA event creation failed"));
            }
            Ok(Event {
                ctx: Rc::clone(&self.ctx),
                raw,
            })
        }

        pub(crate) fn launch(
            &self,
            kernel: kernels::Kernel,
            buffers: &[&Buffer],
            params: Params,
            grid: [u32; 3],
            block: [u32; 3],
            shared_mem: u32,
        ) -> Result<()> {
            if buffers.len() > 8 {
                return Err(ExecutorError::InvalidArgument(
                    "CUDA kernel buffer count exceeds limit",
                ));
            }
            self.ctx.make_current()?;
            let func = *self
                .functions
                .get(kernel as usize)
                .ok_or(ExecutorError::BackendFailure("CUDA kernel missing"))?;
            let mut ptrs = [0_u64; 8];
            let mut arg_ptrs = [ptr::null_mut::<c_void>(); 9];
            for (i, buf) in buffers.iter().enumerate() {
                ptrs[i] = buf.device_ptr();
                arg_ptrs[i] = (&raw mut ptrs[i]).cast::<c_void>();
            }
            let mut p = params;
            arg_ptrs[buffers.len()] = (&raw mut p).cast::<c_void>();
            // SAFETY: `arg_ptrs` entries point to live stack variables matching
            // the kernel's pointer args followed by `Params`.
            let rc = unsafe {
                (self.ctx.fns.cu_launch_kernel)(
                    func,
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    shared_mem,
                    self.ctx.stream,
                    arg_ptrs.as_mut_ptr(),
                    ptr::null_mut(),
                )
            };
            if rc != CUDA_SUCCESS {
                return Err(ExecutorError::BackendFailure("CUDA kernel launch failed"));
            }
            Ok(())
        }

        pub(crate) fn cublas_sgemm(
            &self,
            out: &Buffer,
            input: &Buffer,
            weight: &Buffer,
            tokens: u32,
            rows: u32,
            width: u32,
        ) -> Result<bool> {
            let Some((cfns, handle)) = &self.ctx.cublas else {
                return Ok(false);
            };
            let (Ok(m), Ok(n), Ok(k)) = (
                c_int::try_from(rows),
                c_int::try_from(tokens),
                c_int::try_from(width),
            ) else {
                return Ok(false);
            };
            self.ctx.make_current()?;
            let alpha = 1.0_f32;
            let beta = 0.0_f32;
            // Row-major Out[T, R] = In[T, K] * W[R, K]^T maps to col-major
            // Out^T[R, T] = W^T[K, R]^T * In^T[K, T].
            // SAFETY: valid device pointers and leading dimensions checked by caller.
            let rc = unsafe {
                (cfns.sgemm)(
                    *handle,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    m,
                    n,
                    k,
                    &raw const alpha,
                    weight.device_ptr() as *const c_void,
                    k,
                    input.device_ptr() as *const c_void,
                    k,
                    &raw const beta,
                    out.device_ptr() as *mut c_void,
                    m,
                )
            };
            if rc != CUBLAS_STATUS_SUCCESS {
                return Err(ExecutorError::BackendFailure("cuBLAS SGEMM failed"));
            }
            Ok(true)
        }
    }
}

#[cfg(not(target_os = "linux"))]
#[allow(clippy::unused_self, clippy::unnecessary_wraps)]
mod unsupported {
    use crate::{CudaDeviceInfo, kernels};
    use minifield_engine_api::{ExecutorError, Result};

    #[derive(Clone, Copy)]
    pub(crate) struct Params {
        pub(crate) v: [u32; 16],
    }

    pub(crate) struct Buffer {
        len: usize,
    }

    impl Buffer {
        pub(crate) fn free_table(&mut self) -> Result<()> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }

        pub(crate) fn free_idle_scratch(&mut self) -> Result<()> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }

        pub(crate) const fn byte_len(&self) -> usize {
            self.len
        }

        pub(crate) const fn upload_unconfirmed(&self) -> bool {
            false
        }
    }

    pub(crate) struct Event;

    impl Event {
        pub(crate) fn record(&self) -> Result<()> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }

        pub(crate) fn poll(&self) -> Option<Result<()>> {
            Some(Err(ExecutorError::Unsupported(
                "native CUDA requires Linux",
            )))
        }
    }

    pub(crate) struct PinnedHost;

    impl PinnedHost {
        pub(crate) fn read_f32_completed(&self, _bytes: usize) -> Result<Vec<f32>> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }
    }

    pub(crate) struct Memory;

    impl Memory {
        pub(crate) fn is_virtual(&self) -> bool {
            false
        }
        pub(crate) fn resize(&mut self, _bytes: u64) -> Result<()> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }
        pub(crate) fn append_pages(
            &self,
            _data: &mut Vec<u8>,
            _pages: u64,
            _stride: u64,
        ) -> Result<()> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }
        pub(crate) fn quarantined(&self) -> bool {
            true
        }
        pub(crate) fn copy_from(
            &self,
            _source: &Self,
            _src_offset: u64,
            _dst_offset: u64,
            _bytes: u64,
        ) -> Result<()> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }
    }
    impl Buffer {
        pub(crate) fn table_words(&self) -> Result<[u32; 2]> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }
    }

    pub(crate) struct GraphExec;

    impl GraphExec {
        pub(crate) fn launch(&self) -> Result<()> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }

        pub(crate) fn destroy(&mut self) -> bool {
            false
        }
    }

    pub(crate) struct Device;

    impl Device {
        pub(crate) fn require_allocation_context(&self) -> Result<()> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }

        pub(crate) fn reserve_memory(&self, _bytes: u64, _enable: bool) -> Result<Memory> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }

        pub(crate) fn memory_info(&self) -> Result<(u64, u64)> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }

        pub(crate) fn require_graphs(&self) -> Result<()> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }

        pub(crate) fn capture(&self, _record: impl FnOnce() -> Result<()>) -> Result<GraphExec> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }

        pub(crate) fn upload_control(
            &self,
            _dst: &Buffer,
            _pin: &mut PinnedHost,
            _bytes: &[u8],
        ) -> Result<()> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }

        pub(crate) fn new(
            _ordinal: u32,
            _cache: &crate::KernelCacheConfig,
        ) -> Result<(Self, CudaDeviceInfo, crate::KernelCacheReport)> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }

        pub(crate) fn allocate(&self, _len: usize) -> Result<Buffer> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }

        pub(crate) fn upload(&self, _dst: &Buffer, _bytes: &[u8]) -> Result<()> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }

        pub(crate) fn upload_range(
            &self,
            _dst: &Buffer,
            _offset: u64,
            _pin: &mut PinnedHost,
            _chunk: minifield_engine_api::WeightChunk<'_>,
        ) -> Result<()> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }

        pub(crate) fn zero_fill(&self, _dst: &Buffer, _len: usize) -> Result<()> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }

        pub(crate) fn copy_dtod(&self, _dst: &Buffer, _src: &Buffer, _len: usize) -> Result<()> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }

        pub(crate) fn copy_dtod_range(
            &self,
            _dst: &Buffer,
            _src: &Buffer,
            _offset: u64,
            _len: usize,
        ) -> Result<()> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }

        pub(crate) fn alloc_pinned(&self, _len: usize) -> Result<PinnedHost> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }

        pub(crate) fn copy_dtoh_async(
            &self,
            _dst: &PinnedHost,
            _src: &Buffer,
            _len: usize,
        ) -> Result<()> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }

        pub(crate) fn create_event(&self) -> Result<Event> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }

        pub(crate) fn launch(
            &self,
            _kernel: kernels::Kernel,
            _buffers: &[&Buffer],
            _params: Params,
            _grid: [u32; 3],
            _block: [u32; 3],
            _shared_mem: u32,
        ) -> Result<()> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }

        pub(crate) fn cublas_sgemm(
            &self,
            _out: &Buffer,
            _input: &Buffer,
            _weight: &Buffer,
            _tokens: u32,
            _rows: u32,
            _width: u32,
        ) -> Result<bool> {
            Err(ExecutorError::Unsupported("native CUDA requires Linux"))
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
pub(crate) use native::BufferReleaseFault;
#[cfg(target_os = "linux")]
pub(crate) use native::{Buffer, Device, Event, GraphExec, Memory, Params, PinnedHost};
#[cfg(not(target_os = "linux"))]
pub(crate) use unsupported::{Buffer, Device, Event, GraphExec, Memory, Params, PinnedHost};
