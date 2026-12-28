use minifield_engine_api::KernelCacheConfig;
use std::ffi::{OsStr, OsString};

pub(super) fn valid_path(value: &OsStr) -> bool {
    !value.is_empty() && !value.as_encoded_bytes().starts_with(b"-")
}

// Consume pairs, not individual words: an option's value is never a new switch.
pub(super) fn parse(
    args: impl IntoIterator<Item = OsString>,
) -> Result<(Vec<OsString>, KernelCacheConfig), &'static str> {
    let mut args = args.into_iter();
    let mut remaining = Vec::new();
    let mut cache = KernelCacheConfig::default();
    let mut limit = None;
    while let Some(flag) = args.next() {
        match flag.to_str() {
            Some("--kernel-cache") => {
                if cache.enabled {
                    return Err("duplicate --kernel-cache");
                }
                cache.directory = args
                    .next()
                    .filter(|path| valid_path(path))
                    .ok_or("--kernel-cache requires a directory")?
                    .into();
                cache.enabled = true;
            }
            Some("--kernel-cache-max-mb") => {
                if limit.is_some() {
                    return Err("duplicate --kernel-cache-max-mb");
                }
                let value = args.next();
                let bytes = value.as_deref().and_then(OsStr::to_str)
                    .filter(|s| s.bytes().all(|b| b.is_ascii_digit()))
                    .and_then(|s| s.parse::<u64>().ok())
                    .and_then(|n| n.checked_mul(1_048_576))
                    .filter(|&n| n > 0)
                    .ok_or("--kernel-cache-max-mb requires a positive decimal MiB limit that fits in bytes")?;
                limit = Some(bytes);
            }
            Some("--clear-kernel-cache") => {
                return Err("--clear-kernel-cache DIR must be used alone");
            }
            _ => {
                remaining.push(flag);
                remaining.extend(args.next());
            }
        }
    }
    if let Some(bytes) = limit {
        if !cache.enabled {
            return Err("--kernel-cache-max-mb requires --kernel-cache DIR");
        }
        cache.max_bytes = bytes;
        cache.target_bytes_after_evict = bytes / 2;
    }
    Ok((remaining, cache))
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_cache_limits_and_argument_order() -> Result<(), &'static str> {
        let normal = ["--request", "path"].map(OsString::from);
        assert_eq!(parse(normal.clone())?.1, KernelCacheConfig::default());
        let (args, config) =
            parse(["--kernel-cache", "cache", "--request", "path"].map(OsString::from))?;
        assert_eq!(args, normal);
        assert_eq!(
            config,
            KernelCacheConfig {
                enabled: true,
                directory: "cache".into(),
                ..KernelCacheConfig::default()
            }
        );
        for (value, bytes) in [("1", 1_048_576), ("3", 3_145_728)] {
            let (args, config) = parse(
                [
                    "--kernel-cache-max-mb",
                    value,
                    "--request",
                    "path",
                    "--kernel-cache",
                    "cache",
                ]
                .map(OsString::from),
            )?;
            assert_eq!(args, normal);
            assert_eq!(config.max_bytes, bytes);
            assert_eq!(config.target_bytes_after_evict, bytes / 2);
        }
        Ok(())
    }

    #[test]
    fn kernel_cache_invalid_options_reject() {
        for value in [
            "",
            "0",
            "+1",
            "-1",
            "1 ",
            " 1",
            "1.5",
            "１",
            "17592186044416",
            "18446744073709551616",
        ] {
            assert!(
                parse(
                    ["--kernel-cache", "cache", "--kernel-cache-max-mb", value].map(OsString::from)
                )
                .is_err()
            );
        }
        for args in [
            &["--kernel-cache"][..],
            &["--kernel-cache", ""],
            &["--kernel-cache", "--other"],
            &["--kernel-cache", "a", "--kernel-cache", "b"],
            &["--kernel-cache-max-mb", "3"],
            &["--kernel-cache", "a", "--kernel-cache-max-mb"],
            &[
                "--kernel-cache",
                "a",
                "--kernel-cache-max-mb",
                "1",
                "--kernel-cache-max-mb",
                "1",
            ],
        ] {
            assert!(parse(args.iter().map(OsString::from)).is_err(), "{args:?}");
        }
    }
}
