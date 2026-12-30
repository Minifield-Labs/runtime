//! A borrowed source must be fully consumed before returning, even on error.

#[cfg(test)]
use super::PinnedHost;
use super::{Buffer, CUDA_SUCCESS, CuDevicePtr, CuEvent, CuStream, Device, DynLib};
use minifield_engine_api::{ExecutorError, Result};
use std::{
    ffi::{c_int, c_void},
    ptr,
};

const COPY_FAILED: ExecutorError = ExecutorError::BackendFailure("CUDA HtoD copy failed");
const CU_STREAM_PER_THREAD: CuStream = ptr::without_provenance_mut(2);
const CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL: c_int = 2;

#[repr(C)]
struct CopyAttributes {
    source_order: c_int,
    source_location: [c_int; 2],
    destination_location: [c_int; 2],
    flags: u32,
}

// The original CUDA 12.8 ABI has a failure-index output. The separate _v2
// symbol does not, so it must not be loaded with this signature.
type CopyBatch = unsafe extern "C" fn(
    *mut CuDevicePtr,
    *mut CuDevicePtr,
    *mut usize,
    usize,
    *mut CopyAttributes,
    *mut usize,
    usize,
    *mut usize,
    CuStream,
) -> c_int;

pub(super) struct Functions {
    batch: Option<CopyBatch>,
    copy_ptds: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> c_int,
    wait_event: unsafe extern "C" fn(CuStream, CuEvent, u32) -> c_int,
}

impl Functions {
    pub(super) fn load(lib: &DynLib) -> Result<Self> {
        // SAFETY: signatures match the named CUDA driver entry points.
        unsafe {
            Ok(Self {
                batch: lib.sym(c"cuMemcpyBatchAsync").ok(),
                copy_ptds: lib.sym(c"cuMemcpyHtoD_v2_ptds")?,
                wait_event: lib.sym(c"cuStreamWaitEvent")?,
            })
        }
    }
}

impl Device {
    pub(crate) fn upload(&self, dst: &Buffer, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        if bytes.len() > dst.len {
            return Err(ExecutorError::OutOfBounds("CUDA upload exceeds buffer"));
        }
        self.ctx.make_current()?;
        let fns = &self.ctx.fns;
        let stream = self.ctx.stream;
        #[cfg(test)]
        let fault = self.upload_fault.take();
        #[cfg(test)]
        let force_fallback = self.force_upload_fallback.get() || fault.is_some();
        #[cfg(not(test))]
        let force_fallback = false;
        if let Some(copy) = fns.uploads.batch.filter(|_| !force_fallback) {
            let mut destination = dst.ptr;
            let mut source = bytes.as_ptr() as CuDevicePtr;
            let mut size = bytes.len();
            let mut attributes = CopyAttributes {
                source_order: CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL,
                source_location: [0; 2],
                destination_location: [0; 2],
                flags: 0,
            };
            let mut index = 0;
            let mut failed = 0;
            // SAFETY: one copy from an independently borrowed host slice to
            // a live device buffer. CUDA consumes the source within the call
            // and enqueues the destination write on the explicit stream.
            let status = unsafe {
                copy(
                    &raw mut destination,
                    &raw mut source,
                    &raw mut size,
                    1,
                    &raw mut attributes,
                    &raw mut index,
                    1,
                    &raw mut failed,
                    stream,
                )
            };
            return self.finish_host_upload(dst, stream, status, false);
        }

        let event = if let Some(event) = self.upload_event.get() {
            event.raw
        } else {
            let event = self.create_event()?;
            let raw = event.raw;
            let _ = self.upload_event.set(event);
            raw
        };
        let copy_stream = CU_STREAM_PER_THREAD;
        // The synchronous copy cannot target the nonblocking stream. Order
        // both sides explicitly, including prior writes to pooled storage.
        // Re-recording an event does not change a wait already enqueued.
        // SAFETY: both streams and the reusable event belong to this context.
        let status = unsafe {
            let record = (fns.cu_event_record)(event, stream);
            if record == CUDA_SUCCESS {
                (fns.uploads.wait_event)(copy_stream, event, 0)
            } else {
                record
            }
        };
        if status != CUDA_SUCCESS {
            return Err(ExecutorError::BackendFailure(
                "CUDA upload dependency failed",
            ));
        }
        // SAFETY: synchronous HtoD consumes pinned input before returning and
        // stages pageable input before returning. The latter may leave DMA
        // to `dst` pending on this thread's copy stream.
        let status =
            unsafe { (fns.uploads.copy_ptds)(dst.ptr, bytes.as_ptr().cast(), bytes.len()) };
        #[cfg(test)]
        if let Some(unconfirmed) = fault {
            return self.finish_host_upload(dst, copy_stream, -1, unconfirmed);
        }
        // SAFETY: the first wait already refers to the preceding record.
        let status = unsafe {
            if status == CUDA_SUCCESS {
                let record = (fns.cu_event_record)(event, copy_stream);
                if record == CUDA_SUCCESS {
                    (fns.uploads.wait_event)(stream, event, 0)
                } else {
                    record
                }
            } else {
                status
            }
        };
        self.finish_host_upload(dst, copy_stream, status, false)
    }

    fn finish_host_upload(
        &self,
        dst: &Buffer,
        copy_stream: CuStream,
        status: c_int,
        skip_drain: bool,
    ) -> Result<()> {
        if status == CUDA_SUCCESS {
            return Ok(());
        }
        // Failures can report previous asynchronous work. Release the
        // destination only if we can prove this attempted copy has retired.
        // SAFETY: the supplying stream is live in the still-current context.
        if skip_drain
            || unsafe { (self.ctx.fns.cu_stream_synchronize)(copy_stream) } != CUDA_SUCCESS
        {
            dst.upload_unconfirmed.set(true);
        }
        Err(COPY_FAILED)
    }

    #[cfg(test)]
    pub(crate) fn force_upload_fallback(&self) {
        self.force_upload_fallback.set(true);
    }

    #[cfg(test)]
    pub(crate) fn fail_next_upload(&self, unconfirmed: bool) {
        self.upload_fault.set(Some(unconfirmed));
    }
}

#[cfg(test)]
impl PinnedHost {
    pub(crate) fn write_test_source(&mut self, bytes: &[u8]) -> &mut [u8] {
        assert!(bytes.len() <= self.len);
        // SAFETY: only upload test pins with no outstanding transfer are
        // written here. The copy initializes the uniquely borrowed region.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.cast(), bytes.len());
            std::slice::from_raw_parts_mut(self.ptr.cast(), bytes.len())
        }
    }
}
