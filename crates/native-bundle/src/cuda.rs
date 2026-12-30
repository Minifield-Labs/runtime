//! Thread-local CUDA placement in entry, continuation order.

use minifield_backend_cuda::CudaBackend;
use minifield_engine_api::{
    ExecutorError, InferenceOps, KernelCacheConfig, KvOptions, ResourceLimits, Result,
};
use minifield_executor_core::session::StageBudget;
use std::{cell::RefCell, rc::Rc};

/// Two independently limited CUDA devices shared with the resident graph.
pub struct CudaPair {
    backends: [Rc<RefCell<CudaBackend>>; 2],
    limits: [ResourceLimits; 2],
}

impl CudaPair {
    /// Open both requested devices with eager execution and a common cache
    /// limit. Neither handle escapes on failure.
    ///
    /// # Errors
    /// Rejects duplicate owners or ordinals, invalid budgets, device mismatch
    /// and native initialization or memory query failures.
    pub fn new(
        owners: [u64; 2],
        ordinals: [u32; 2],
        limits: [ResourceLimits; 2],
        cache: &KernelCacheConfig,
    ) -> Result<Self> {
        if owners[0] == owners[1] || ordinals[0] == ordinals[1] {
            return Err(ExecutorError::InvalidArgument(
                "CUDA stages require distinct owners and devices",
            ));
        }
        if limits.iter().any(|limit| {
            limit.max_total_bytes == 0
                || limit.max_allocation_bytes == 0
                || limit.max_pending_operations == 0
        }) {
            return Err(ExecutorError::InvalidArgument("empty CUDA stage budget"));
        }
        limits[0]
            .max_total_bytes
            .checked_add(limits[1].max_total_bytes)
            .ok_or(ExecutorError::Overflow("combined CUDA budget"))?;

        // PTX keys bind architecture, driver, ABI, source and compiler flags.
        // Keep other targets in the same bounded store without accepting them.
        let shared;
        let config = if cache.enabled && cache.purge_mismatched_on_open {
            shared = KernelCacheConfig {
                purge_mismatched_on_open: false,
                ..cache.clone()
            };
            &shared
        } else {
            cache
        };
        let open = |index: usize| {
            let ordinal = ordinals[index];
            let backend = CudaBackend::new_on_device_with_kernel_cache(
                owners[index],
                ordinal,
                limits[index],
                config,
            )?;
            if backend.device_info().ordinal != ordinal {
                return Err(ExecutorError::WrongBackend);
            }
            if backend.memory_info()?.0 == 0 {
                return Err(ExecutorError::ResourceLimit("no free CUDA memory"));
            }
            Ok(Rc::new(RefCell::new(backend)))
        };
        Ok(Self {
            backends: [open(0)?, open(1)?],
            limits,
        })
    }

    /// Borrow the devices for fence retirement and accounting.
    #[must_use]
    pub const fn handles(&self) -> &[Rc<RefCell<CudaBackend>>; 2] {
        &self.backends
    }

    /// Share the devices with a load task.
    #[must_use]
    pub fn backends(&self) -> [Rc<RefCell<CudaBackend>>; 2] {
        self.backends.clone()
    }

    /// Check the requested free-memory floor before reading an asset. Placement
    /// checks live free bytes again with the actual working set on each device.
    ///
    /// # Errors
    /// Returns a driver or borrow error, or rejects an exhausted device.
    pub fn budgets(&self, reserve: Option<u64>) -> Result<[StageBudget; 2]> {
        let floor = reserve.unwrap_or_else(|| KvOptions::default().free_vram_reserve_bytes);
        for handle in &self.backends {
            let backend = handle
                .try_borrow()
                .map_err(|_| ExecutorError::BackendFailure("CUDA stage is busy"))?;
            let (free, total) = backend.memory_info()?;
            if free > floor {
                continue;
            }
            // An earlier graph may have left evictable scratch in the pool.
            if total <= floor
                || !backend.release_idle_device_scratch()?
                || backend.memory_info()?.0 <= floor
            {
                return Err(ExecutorError::ResourceLimit("CUDA stage memory reserve"));
            }
        }
        Ok(self.limits.map(|limits| StageBudget {
            limits,
            safety_floor_bytes: floor,
        }))
    }
}
