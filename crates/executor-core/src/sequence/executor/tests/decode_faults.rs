//! CPU readers already own their output at creation. Simulate a native reader
//! whose host result allocation fails only when the transfer has completed.

use super::{DecodeBatch, ExecutorError, Result};
use minifield_backend_cpu::CpuBackend;

impl DecodeBatch<CpuBackend> {
    pub(in crate::sequence::executor) fn reject_readback(&mut self) -> Result<()> {
        let reader = self.lead.context.borrow_backend()?.submit_ready(
            Err(ExecutorError::ResourceLimit("readback result allocation")),
            Vec::new(),
        )?;
        self.lead.read(reader);
        Ok(())
    }

    pub(in crate::sequence::executor) fn reject_cache_copy(&mut self) {
        self.reject_cache_copy = true;
    }
}
