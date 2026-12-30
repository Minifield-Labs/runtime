//! Pinned host writes and offset asynchronous `HtoD` copies.

use super::{Buffer, CUDA_SUCCESS, Device, PinnedHost};
use minifield_engine_api::{ExecutorError, Result};
use std::{ffi::c_void, ptr};

impl PinnedHost {
    pub(crate) fn write_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        if bytes.len() > self.len {
            return Err(ExecutorError::OutOfBounds(
                "CUDA pinned staging exceeds capacity",
            ));
        }
        if bytes.is_empty() {
            return Ok(());
        }
        // SAFETY: `self.ptr` is a live pinned allocation of `self.len` bytes.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.cast::<u8>(), bytes.len());
        }
        Ok(())
    }

    pub(crate) fn write_f32(&mut self, values: &[f32]) -> Result<()> {
        let bytes = values
            .len()
            .checked_mul(4)
            .ok_or(ExecutorError::Overflow("CUDA pinned F32 staging overflows"))?;
        if bytes > self.len {
            return Err(ExecutorError::OutOfBounds(
                "CUDA pinned staging exceeds capacity",
            ));
        }
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: `self.ptr` is a live pinned allocation of `self.len` bytes.
        unsafe {
            ptr::copy_nonoverlapping(values.as_ptr().cast::<u8>(), self.ptr.cast::<u8>(), bytes);
        }
        Ok(())
    }
}

impl Device {
    pub(crate) fn upload_pinned(
        &self,
        dst: &Buffer,
        offset: usize,
        src: &PinnedHost,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let end = offset
            .checked_add(len)
            .ok_or(ExecutorError::Overflow("CUDA pinned HtoD offset overflows"))?;
        if end > dst.len || len > src.len {
            return Err(ExecutorError::OutOfBounds(
                "CUDA pinned HtoD copy exceeds buffer",
            ));
        }
        let offset = u64::try_from(offset)
            .map_err(|_| ExecutorError::Overflow("CUDA pinned HtoD offset exceeds u64"))?;
        let dst_ptr = dst.ptr.checked_add(offset).ok_or(ExecutorError::Overflow(
            "CUDA pinned HtoD pointer overflows",
        ))?;
        self.ctx.make_current()?;
        // SAFETY: `dst` has `len` writable bytes at `offset`; `src` is live pinned
        // host memory of at least `len` bytes; both belong to this live context.
        if unsafe {
            (self.ctx.fns.cu_memcpy_htod_async)(
                dst_ptr,
                src.ptr.cast::<c_void>().cast_const(),
                len,
                self.ctx.stream,
            )
        } != CUDA_SUCCESS
        {
            return Err(ExecutorError::BackendFailure(
                "CUDA pinned HtoD copy failed",
            ));
        }
        Ok(())
    }
}
