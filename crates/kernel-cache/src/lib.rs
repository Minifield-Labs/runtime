//! Opt-in PTX storage and per-construction evidence for CUDA kernels.

use std::io;
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
use std::path::Path;

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod directory;
mod key;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod store;
#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
mod tests;

#[cfg(any(target_os = "linux", target_os = "macos"))]
pub use store::{clear, ptx};

/// Clear is unavailable on targets without native kernel storage.
///
/// # Errors
/// Returns `Unsupported` without touching the directory.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub fn clear(_path: &Path) -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
impl Build {
    /// # Errors
    /// Explicit native storage is unavailable on this platform.
    pub fn open(&self, config: &KernelCacheConfig) -> io::Result<()> {
        if config.enabled {
            Err(io::ErrorKind::Unsupported.into())
        } else {
            Ok(())
        }
    }
}

pub use key::{Build, Key};
pub use minifield_engine_api::KernelCacheConfig;

/// How the completed native construction obtained its kernels.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum CacheRoute {
    #[default]
    Disabled,
    Bypass,
    Populated,
    Hit,
}

/// Counts observed at native API call sites, independent of inference dispatch.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct KernelCacheReport {
    pub route: CacheRoute,
    pub source_compiles: usize,
    pub nvrtc_opens: usize,
    pub module_loads: usize,
    pub cached_modules: usize,
    pub resolved_functions: usize,
    pub registered_kernels: usize,
    pub architecture: String,
    pub driver: String,
}

/// Validate a policy without accessing the filesystem.
///
/// # Errors
/// Enabled storage requires a directory and a target no larger than its cap.
pub fn validate(config: &KernelCacheConfig) -> io::Result<()> {
    if config.enabled
        && (config.directory.as_os_str().is_empty()
            || config.target_bytes_after_evict > config.max_bytes)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid kernel cache directory or limits",
        ));
    }
    Ok(())
}
