use super::bridge::valid_ptx;

#[test]
fn kernel_cache_ptx_is_one_nonempty_c_string() {
    let ptx = b".version 7.0\n.target sm_70\n.address_size 64\n\0";
    assert!(valid_ptx(ptx).is_some());
    for invalid in [
        &b""[..],
        b"\0",
        b"\x7fELF\0",
        b".version\0junk\0",
        b".version",
        &ptx[..ptx.len() - 1],
    ] {
        assert!(valid_ptx(invalid).is_none());
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use crate::{CudaBackend, CudaOptions, Kernel, bridge, kernels};
    use minifield_engine_api::{
        AllocationClass, CompletionPoll, InferenceCompletion, InferenceOps, KernelCacheConfig,
        ResourceLimits, Shape,
    };
    use minifield_kernel_cache::{CacheRoute, Key};
    use std::{collections::BTreeMap, fs, os::unix::fs::DirBuilderExt};

    type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;
    const LIMITS: ResourceLimits = ResourceLimits {
        max_allocation_bytes: 4096,
        max_total_bytes: 4096,
        max_pending_operations: 2,
    };

    fn run(config: &KernelCacheConfig, route: CacheRoute, loads: usize) -> TestResult<(Key, Key)> {
        let hit = route == CacheRoute::Hit;
        // A different dispatch policy still uses the complete cached module.
        let mut backend = if hit {
            CudaBackend::new_on_device_with_options_and_kernel_cache(
                1,
                0,
                LIMITS,
                CudaOptions {
                    int8_decode: true,
                    int8_prefill: true,
                    ..CudaOptions::default()
                },
                config,
            )?
        } else {
            CudaBackend::new_on_device_with_kernel_cache(1, 0, LIMITS, config)?
        };
        let report = backend.kernel_cache_report();
        assert_eq!(report.route, route);
        assert_eq!(report.nvrtc_opens, usize::from(!hit));
        assert_eq!(report.source_compiles, usize::from(!hit));
        assert_eq!(report.module_loads, loads);
        assert_eq!(report.cached_modules, usize::from(hit));
        assert_eq!(report.resolved_functions, Kernel::ALL.len());
        assert_eq!(report.registered_kernels, Kernel::ALL.len());
        let info = backend.device_info();
        assert_eq!(info.ordinal, 0);
        let arch = format!(
            "--gpu-architecture=compute_{}{}",
            info.compute_major, info.compute_minor
        );
        let source = kernels::library_source();
        let key = |driver: &str| {
            Key::new(
                &report.architecture,
                driver,
                source.as_bytes(),
                &[&arch, "--fmad=false", "--std=c++17"],
            )
        };
        let keys = (key(&report.driver), key("stale"));
        let shape = Shape::new(&[4])?;
        let input = backend.upload_f32_classified(
            shape,
            &[1.5, -3.25, 0.125, 10.0],
            AllocationClass::Weight,
        )?;
        let mut output = backend.allocate_f32_classified(shape, AllocationClass::Scratch)?;
        backend.add(&mut output, &input, &input)?;
        assert_eq!(
            backend.dispatch_counts(),
            BTreeMap::from([(Kernel::Elementwise.name(), 1)])
        );
        let mut reader = backend.read_f32_async(&output)?;
        for _ in 0..1_000_000 {
            if let CompletionPoll::Ready(values) = reader.poll_step() {
                assert!(
                    values?
                        .into_iter()
                        .map(f32::to_bits)
                        .eq([3.0_f32, -6.5, 0.25, 20.0].map(f32::to_bits))
                );
                return Ok(keys);
            }
            std::thread::yield_now();
        }
        panic!("CUDA cache readback did not complete");
    }

    #[test]
    #[ignore = "requires real native CUDA device"]
    fn kernel_cache_native_module_reuse_and_recovery() -> TestResult {
        let directory = std::env::temp_dir()
            .canonicalize()?
            .join(format!("minifield-cuda-cache-{}", std::process::id()));
        let mut config = KernelCacheConfig {
            directory,
            ..KernelCacheConfig::default()
        };
        run(&config, CacheRoute::Disabled, 1)?;
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&config.directory)?;
        config.enabled = true;
        assert!(
            CudaBackend::new_on_device_with_kernel_cache(1, u32::MAX, LIMITS, &config).is_err()
        );
        assert!(bridge::Device::without_nvrtc(&config).is_err());
        let (key, stale) = run(&config, CacheRoute::Populated, 1)?;
        let artifact = || -> TestResult<_> {
            let mut files = fs::read_dir(&config.directory)?;
            let path = files.next().ok_or("missing PTX")??.path();
            assert!(files.next().is_none());
            assert_eq!(config.directory.join(key.filename(&fs::read(&path)?)), path);
            Ok(path)
        };
        let (_, _, report) = bridge::Device::without_nvrtc(&config)?;
        assert_eq!(report.route, CacheRoute::Hit);
        assert_eq!(report.nvrtc_opens, 0);
        run(&config, CacheRoute::Hit, 1)?;

        fs::write(artifact()?, b"truncated")?;
        run(&config, CacheRoute::Populated, 1)?;
        let incomplete = b".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry unrelated() { ret; }\n\0";
        let replace = |payload: &[u8]| -> TestResult<_> {
            let bad = config.directory.join(key.filename(payload));
            fs::rename(artifact()?, &bad)?;
            fs::write(&bad, payload)?;
            Ok(bad)
        };
        for payload in [&b".version invalid\n\0"[..], incomplete] {
            let bad = replace(payload)?;
            run(&config, CacheRoute::Populated, 2)?;
            assert!(!bad.exists());
        }
        let bad = replace(incomplete)?;
        assert!(bridge::Device::without_nvrtc(&config).is_err());
        assert!(!bad.exists());
        run(&config, CacheRoute::Populated, 1)?;
        let path = artifact()?;
        let old = config.directory.join(stale.filename(&fs::read(&path)?));
        fs::rename(&path, &old)?;
        run(&config, CacheRoute::Populated, 1)?;
        assert!(!old.exists());
        config.max_bytes = 1;
        config.target_bytes_after_evict = 0;
        run(&config, CacheRoute::Bypass, 1)?;
        fs::remove_dir(&config.directory)?;
        Ok(())
    }
}
