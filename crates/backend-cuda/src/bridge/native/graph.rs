//! Driver graph handles never outlive their context and loaded symbol table.

use super::{Buffer, CUDA_SUCCESS, ContextHandle, CuStream, Device, DynLib, PinnedHost};
use minifield_engine_api::{ExecutorError, Result};
use std::{
    ffi::{c_int, c_void},
    ptr,
    rc::Rc,
};

type Handle = *mut c_void;

#[derive(Clone, Copy)]
pub(super) struct Functions {
    begin: unsafe extern "C" fn(CuStream, c_int) -> c_int,
    end: unsafe extern "C" fn(CuStream, *mut Handle) -> c_int,
    instantiate: unsafe extern "C" fn(*mut Handle, Handle, u64) -> c_int,
    launch: unsafe extern "C" fn(Handle, CuStream) -> c_int,
    destroy_exec: unsafe extern "C" fn(Handle) -> c_int,
    destroy: unsafe extern "C" fn(Handle) -> c_int,
}

impl Functions {
    pub(super) fn load(lib: &DynLib) -> Option<Self> {
        // SAFETY: these signatures match the named Driver API exports, specifically
        // the mode-taking v2 begin, not the original single-argument ABI.
        unsafe {
            Some(Self {
                begin: lib.sym(c"cuStreamBeginCapture_v2").ok()?,
                end: lib.sym(c"cuStreamEndCapture").ok()?,
                instantiate: lib.sym(c"cuGraphInstantiateWithFlags").ok()?,
                launch: lib.sym(c"cuGraphLaunch").ok()?,
                destroy_exec: lib.sym(c"cuGraphExecDestroy").ok()?,
                destroy: lib.sym(c"cuGraphDestroy").ok()?,
            })
        }
    }
}

struct Source {
    handle: Handle,
    api: Functions,
}

impl Device {
    fn finish_capture(&self, api: Functions) -> Result<Source> {
        let mut graph = Source {
            handle: ptr::null_mut(),
            api,
        };
        // SAFETY: the same thread began capture on this stream. End must be
        // called even if a kernel launch invalidated the capture.
        let rc = unsafe { (api.end)(self.ctx.stream, &raw mut graph.handle) };
        if rc != CUDA_SUCCESS || graph.handle.is_null() {
            return Err(ExecutorError::BackendFailure("CUDA stream capture failed"));
        }
        Ok(graph)
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: this sole owner is local to Device::capture on the current context.
            unsafe {
                (self.api.destroy)(self.handle);
            }
        }
    }
}

pub(crate) struct GraphExec {
    ctx: Rc<ContextHandle>,
    api: Functions,
    handle: Handle,
}

impl GraphExec {
    pub(crate) fn launch(&self) -> Result<()> {
        self.ctx.make_current()?;
        // SAFETY: the executable and stream share this live context. The batch
        // retains the executable and every binding through completion.
        if unsafe { (self.api.launch)(self.handle, self.ctx.stream) } != CUDA_SUCCESS {
            return Err(ExecutorError::BackendFailure("CUDA graph launch failed"));
        }
        Ok(())
    }

    pub(crate) fn destroy(&mut self) -> bool {
        let handle = std::mem::replace(&mut self.handle, ptr::null_mut());
        if handle.is_null() || self.ctx.defer_frees.get() || self.ctx.make_current().is_err() {
            return false;
        }
        // SAFETY: handle was taken once and no outstanding batch references remain.
        unsafe { (self.api.destroy_exec)(handle) == CUDA_SUCCESS }
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        self.destroy();
    }
}

impl Device {
    fn graph_api(&self) -> Result<Functions> {
        self.ctx.fns.graphs.ok_or(ExecutorError::Unsupported(
            "CUDA driver does not support decode graph capture",
        ))
    }

    pub(crate) fn require_graphs(&self) -> Result<()> {
        self.graph_api().map(|_| ())
    }

    pub(crate) fn capture(&self, record: impl FnOnce() -> Result<()>) -> Result<GraphExec> {
        const THREAD_LOCAL: c_int = 1;
        let api = self.graph_api()?;
        self.ctx.make_current()?;
        let source = super::super::capture_scope(
            || {
                // SAFETY: this nonblocking stream belongs to the current context and
                // the scoped capture cannot cross a thread or yield boundary.
                if unsafe { (api.begin)(self.ctx.stream, THREAD_LOCAL) } != CUDA_SUCCESS {
                    return Err(ExecutorError::BackendFailure("CUDA begin capture failed"));
                }
                Ok(())
            },
            record,
            || self.finish_capture(api),
        )?;
        let mut exec = GraphExec {
            ctx: Rc::clone(&self.ctx),
            api,
            handle: ptr::null_mut(),
        };
        // SAFETY: source is alive through instantiation, flags are zero, and
        // the caller owns writable space for the returned executable handle.
        let rc = unsafe { (api.instantiate)(&raw mut exec.handle, source.handle, 0) };
        if rc != CUDA_SUCCESS || exec.handle.is_null() {
            return Err(ExecutorError::BackendFailure(
                "CUDA graph instantiation failed",
            ));
        }
        Ok(exec)
    }

    pub(crate) fn upload_control(
        &self,
        dst: &Buffer,
        pin: &mut PinnedHost,
        bytes: &[u8],
    ) -> Result<()> {
        if !Rc::ptr_eq(&self.ctx, &pin.ctx)
            || !Rc::ptr_eq(&self.ctx, &dst.ctx)
            || bytes.len() != pin.len
            || bytes.len() > dst.len
            || pin.ptr.is_null()
        {
            return Err(ExecutorError::InvalidArgument(
                "invalid CUDA graph control storage",
            ));
        }
        self.ctx.make_current()?;
        // SAFETY: this exclusive pin is idle before the write. Both checked
        // allocations are held in the stream batch until its event completes.
        let rc = unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), pin.ptr.cast::<u8>(), bytes.len());
            (self.ctx.fns.cu_memcpy_htod_async)(dst.ptr, pin.ptr, bytes.len(), self.ctx.stream)
        };
        if rc != CUDA_SUCCESS {
            return Err(ExecutorError::BackendFailure(
                "CUDA graph control copy failed",
            ));
        }
        Ok(())
    }
}
