use std::path::PathBuf;

/// CUDA PTX disk cache policy. Disabled by default and ignored by other backends.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KernelCacheConfig {
    pub enabled: bool,
    /// Explicit private directory. There is no implicit destination.
    pub directory: PathBuf,
    /// Maximum total file bytes, including non-evictable entries.
    pub max_bytes: u64,
    /// Watermark applied only when admission would exceed the maximum.
    pub target_bytes_after_evict: u64,
    /// Expire entries unused for strictly longer than this duration.
    pub max_age_secs: u64,
    pub purge_mismatched_on_open: bool,
}

impl Default for KernelCacheConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            directory: PathBuf::new(),
            max_bytes: 64 * 1024 * 1024,
            target_bytes_after_evict: 32 * 1024 * 1024,
            max_age_secs: 7 * 24 * 60 * 60,
            purge_mismatched_on_open: true,
        }
    }
}
