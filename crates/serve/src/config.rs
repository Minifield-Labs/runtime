use crate::{api::Config, wire::Device};
use minifield_engine_api::KernelCacheConfig;
use minifield_executor_core::session::PrefixSharing;
use std::{collections::BTreeMap, ffi::OsString, io, path::PathBuf, sync::Arc};

pub(crate) fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, reason)
}

fn positive(value: &str) -> io::Result<u64> {
    value
        .parse::<u64>()
        .ok()
        .filter(|&n| n != 0 && value.bytes().all(|b| b.is_ascii_digit()))
        .ok_or_else(|| invalid("limits must be positive decimal integers in range"))
}

pub(crate) fn cache_directory(path: OsString) -> io::Result<PathBuf> {
    if path.is_empty() || path.as_encoded_bytes().starts_with(b"-") {
        return Err(invalid("expected a kernel cache directory"));
    }
    Ok(path.into())
}

fn cache_bytes(value: &std::ffi::OsStr) -> io::Result<u64> {
    positive(
        value
            .to_str()
            .ok_or_else(|| invalid("invalid kernel cache limit"))?,
    )?
    .checked_mul(1 << 20)
    .ok_or_else(|| invalid("kernel cache limit out of range"))
}

fn parse_pair(value: &std::ffi::OsStr) -> io::Result<[Device; 2]> {
    let (first, second) = value
        .to_str()
        .and_then(|s| s.split_once(','))
        .ok_or_else(|| invalid("expected --cuda-pair cuda:N,cuda:M"))?;
    match (first.parse(), second.parse()) {
        (Ok(a @ Device::Cuda(_)), Ok(b @ Device::Cuda(_))) if a != b => Ok([a, b]),
        _ => Err(invalid("--cuda-pair requires two distinct CUDA ordinals")),
    }
}

pub(crate) fn parse_args(args: impl IntoIterator<Item = OsString>) -> io::Result<Config> {
    let mut socket = None;
    let mut limits = BTreeMap::new();
    let mut cuda_pair = None;
    let mut max_sessions = None;
    let mut max_sessions_per_model = None;
    let mut prefix_sharing = None;
    let mut kernel_cache = KernelCacheConfig::default();
    let mut cache_limit = None;
    let mut args = args.into_iter();
    while let Some(option) = args.next() {
        let value = args
            .next()
            .filter(|v| !v.is_empty() && !v.as_encoded_bytes().starts_with(b"--"))
            .ok_or_else(|| invalid("missing option value"))?;
        match option.to_str() {
            Some("--socket") => {
                if socket.replace(PathBuf::from(value)).is_some() {
                    return Err(invalid("duplicate --socket"));
                }
            }
            Some("--kernel-cache") => {
                if kernel_cache.enabled {
                    return Err(invalid("duplicate --kernel-cache"));
                }
                kernel_cache.directory = cache_directory(value)?;
                kernel_cache.enabled = true;
            }
            Some("--kernel-cache-max-mb") => {
                if cache_limit.replace(cache_bytes(&value)?).is_some() {
                    return Err(invalid("duplicate --kernel-cache-max-mb"));
                }
            }
            Some("--memory-limit") => {
                let (name, bytes) = value
                    .to_str()
                    .and_then(|s| s.split_once('='))
                    .ok_or_else(|| invalid("expected --memory-limit DEVICE=BYTES"))?;
                let device = name
                    .parse::<Device>()
                    .map_err(|_| invalid("invalid device"))?;
                if limits.insert(device, positive(bytes)?).is_some() {
                    return Err(invalid("duplicate device memory limit"));
                }
            }
            Some("--cuda-pair") => {
                if cuda_pair.replace(parse_pair(&value)?).is_some() {
                    return Err(invalid("duplicate --cuda-pair"));
                }
            }
            Some("--prefix-sharing") => {
                let policy = match value.to_str() {
                    Some("isolated") => PrefixSharing::Isolated,
                    Some("resident") => PrefixSharing::Resident,
                    _ => return Err(invalid("expected --prefix-sharing isolated|resident")),
                };
                if prefix_sharing.replace(policy).is_some() {
                    return Err(invalid("duplicate --prefix-sharing"));
                }
            }
            Some("--max-sessions" | "--max-sessions-per-model") => {
                let slot = if option == "--max-sessions" {
                    &mut max_sessions
                } else {
                    &mut max_sessions_per_model
                };
                let n = positive(
                    value
                        .to_str()
                        .ok_or_else(|| invalid("invalid session limit"))?,
                )?;
                let n = usize::try_from(n).map_err(|_| invalid("session limit out of range"))?;
                if slot.replace(n).is_some() {
                    return Err(invalid("duplicate session limit"));
                }
            }
            _ => return Err(invalid("unknown host option")),
        }
    }
    if let Some(bytes) = cache_limit {
        if !kernel_cache.enabled {
            return Err(invalid("--kernel-cache-max-mb requires --kernel-cache"));
        }
        kernel_cache.max_bytes = bytes;
        kernel_cache.target_bytes_after_evict = bytes / 2;
    }
    validate_limits(&limits, cuda_pair)?;
    Ok(Config {
        socket: socket.ok_or_else(|| invalid("missing --socket"))?,
        kernel_cache: Arc::new(kernel_cache),
        limits,
        cuda_pair,
        max_sessions: max_sessions.ok_or_else(|| invalid("missing --max-sessions"))?,
        max_sessions_per_model: max_sessions_per_model
            .ok_or_else(|| invalid("missing --max-sessions-per-model"))?,
        prefix_sharing: prefix_sharing.unwrap_or_default(),
    })
}

fn validate_limits(limits: &BTreeMap<Device, u64>, pair: Option<[Device; 2]>) -> io::Result<()> {
    if limits.is_empty() {
        return Err(invalid("at least one --memory-limit is required"));
    }
    if let Some(pair) = pair {
        let [Some(first), Some(second)] = pair.map(|device| limits.get(&device).copied()) else {
            return Err(invalid(
                "--cuda-pair requires --memory-limit for each member",
            ));
        };
        minifield_native_bundle::pair_asset_limit([first, second])
            .map_err(|_| invalid("paired memory limits exceed loader range"))?;
    }
    for (device, &bytes) in limits {
        let enabled = match device {
            Device::Cpu => true,
            Device::Cuda(_) => cfg!(all(feature = "cuda", target_os = "linux")),
            Device::Metal => cfg!(all(feature = "metal", target_os = "macos")),
            Device::Wgpu => cfg!(feature = "wgpu"),
        };
        if !enabled {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("device {device} is disabled in this build"),
            ));
        }
        crate::lane::validate_budget(bytes)
            .map_err(|_| invalid("device memory limit exceeds loader range"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(options: &str) -> io::Result<Config> {
        let base = "--socket s --max-sessions 2 --max-sessions-per-model 1 --memory-limit cpu=8";
        parse_args(
            base.split_ascii_whitespace()
                .chain(options.split_ascii_whitespace())
                .map(OsString::from),
        )
    }

    #[test]
    fn cuda_pair_requires_distinct_budgeted_members() {
        let limits = "--memory-limit cuda:0=8 --memory-limit cuda:1=16";
        for pair in [
            "cuda:0,cuda:00",
            "cuda:0,cuda:2",
            "cpu,cuda:1",
            "cuda:0,cuda:+1",
            "cuda:0,cuda:1,cuda:2",
            "cuda:0,cuda:1 --cuda-pair cuda:1,cuda:0",
        ] {
            let result = parse(&format!("{limits} --cuda-pair {pair}"));
            assert!(matches!(result, Err(e) if e.kind() == io::ErrorKind::InvalidInput));
        }
        let bytes = u64::MAX / 4;
        let result = parse(&format!(
            "--cuda-pair cuda:0,cuda:1 --memory-limit cuda:0={bytes} --memory-limit cuda:1={bytes}"
        ));
        assert!(matches!(result, Err(e) if e.kind() == io::ErrorKind::InvalidInput));
    }

    #[test]
    fn cuda_pair_preserves_order_and_separate_limits() -> io::Result<()> {
        let limits = "--memory-limit cuda:0=8 --memory-limit cuda:01=16";
        let result = parse(&format!("--cuda-pair cuda:1,cuda:00 {limits}"));
        if cfg!(all(feature = "cuda", target_os = "linux")) {
            let config = result?;
            assert_eq!(config.cuda_pair, Some([Device::Cuda(1), Device::Cuda(0)]));
            assert_eq!(config.limits.get(&Device::Cuda(1)), Some(&16));
            assert_eq!(config.limits.get(&Device::Cuda(0)), Some(&8));
            assert_eq!(parse(limits)?.cuda_pair, None);
        } else {
            assert!(matches!(result, Err(e) if e.kind() == io::ErrorKind::Unsupported));
        }
        Ok(())
    }
}
