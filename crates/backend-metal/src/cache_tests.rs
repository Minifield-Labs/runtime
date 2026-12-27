#![allow(clippy::expect_used)]

use crate::{archive_key, library_source::library_source};

#[test]
fn kernel_cache_assembly_and_compilation_identity() {
    let source = library_source();
    assert_eq!(
        source,
        [
            include_str!("kernels.metal"),
            include_str!("shaders/packed_tile8.metal"),
            include_str!("shaders/attention_flash.metal"),
            include_str!("shaders/argmax_simd.metal"),
            include_str!("shaders/fused_ops.metal"),
            include_str!("shaders/packed_gemv.metal"),
            include_str!("shaders/mma_gemm.metal"),
        ]
        .join("\n")
    );
    let key = |source: &str, ir: Option<&[u8]>, fast_math| {
        archive_key("device", "os", source, ir, fast_math)
    };
    let ir = Some(b"air".as_slice());
    let expected = key(source, ir, false);
    assert_ne!(expected, key(source, None, false));
    assert_ne!(expected, key(source, Some(b"other"), false));
    assert_ne!(expected, key("other", ir, false));
    assert_ne!(expected, key(source, ir, true));
}

#[cfg(target_os = "macos")]
mod native {
    use crate::{MetalBackend, kernels::Kernel, packed::PipelineCaps};
    use minifield_engine_api::{
        CompletionPoll, InferenceCompletion, InferenceOps, KernelCacheConfig, ResourceLimits, Shape,
    };
    use minifield_kernel_cache::{CacheRoute, clear, digest_hex};
    use std::{
        cell::Cell,
        collections::BTreeMap,
        fs::{self, DirBuilder, OpenOptions},
        io::{BufRead, BufReader, Write},
        os::unix::fs::{DirBuilderExt, OpenOptionsExt, symlink},
        path::{Path, PathBuf},
        process::{Child, Command, Stdio},
        sync::mpsc,
        time::{Duration, Instant},
    };

    #[derive(Clone, Copy, PartialEq)]
    pub(crate) enum Serialization {
        Normal,
        Incomplete,
        Reject,
        Pause,
    }
    thread_local! {
        pub(crate) static MODE: Cell<Serialization> = const { Cell::new(Serialization::Normal) };
    }

    pub(crate) fn serialized(path: &Path) -> bool {
        match MODE.get() {
            Serialization::Pause => {
                println!("\nserialized={}", path.display());
                std::io::stdout().flush().expect("signal serialization");
                std::thread::park_timeout(Duration::from_secs(60));
                panic!("parent failed to interrupt serialization");
            }
            Serialization::Reject => false,
            _ => true,
        }
    }

    struct Fixture(PathBuf);
    impl Fixture {
        fn new(label: &str) -> Self {
            let root = PathBuf::from(format!(
                "/private/tmp/minifield-archive-{label}-{}",
                std::process::id()
            ));
            DirBuilder::new()
                .mode(0o700)
                .create(&root)
                .expect("exclusive fixture");
            Self(root)
        }
        fn config(&self) -> KernelCacheConfig {
            KernelCacheConfig {
                enabled: true,
                directory: self.0.join("cache"),
                ..Default::default()
            }
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[derive(Debug, PartialEq)]
    struct Observed {
        caps: [PipelineCaps; Kernel::ALL.len()],
        counts: BTreeMap<&'static str, u64>,
        bits: Vec<u32>,
    }

    fn run(config: &KernelCacheConfig, route: CacheRoute) -> Observed {
        let limits = ResourceLimits {
            max_allocation_bytes: 1 << 20,
            max_total_bytes: 8 << 20,
            max_pending_operations: 32,
        };
        let mut backend =
            MetalBackend::new_with_kernel_cache(1, limits, config).expect("native Metal");
        let report = backend.kernel_cache_report();
        assert_eq!(report.route, route, "{report:?}");
        assert_eq!(report.registered_kernels, Kernel::ALL.len());
        assert!(!report.architecture.is_empty() && !report.driver_or_os.is_empty());
        if route == CacheRoute::Hit {
            assert_eq!(report.archive_pipelines, Kernel::ALL.len());
            assert_eq!(report.source_compiles, 0);
        } else if route == CacheRoute::Disabled {
            assert_eq!(report.source_compiles, 1);
            assert_eq!(report.archive_pipelines, 0);
        }
        let caps = Kernel::ALL.map(|kernel| {
            backend
                .device
                .raw
                .pipeline_caps(kernel)
                .expect("observed caps")
        });
        let shape = Shape::new(&[2, 2]).expect("shape");
        let input = backend
            .upload_f32(shape, &[1., -3., 2., 0.5])
            .expect("input");
        let weights = backend
            .upload_f32(shape, &[1., 2., -1., 1.])
            .expect("weights");
        let mut output = backend.allocate_f32(shape).expect("output");
        backend
            .linear(&mut output, &input, &weights)
            .expect("linear");
        let mut completion = backend.read_f32_async(&output).expect("readback");
        let start = Instant::now();
        let values = loop {
            if let CompletionPoll::Ready(result) = completion.poll_step() {
                break result.expect("completed");
            }
            assert!(start.elapsed() < Duration::from_secs(20));
            std::thread::yield_now();
        };
        let bits: Vec<_> = values.into_iter().map(f32::to_bits).collect();
        assert_eq!(bits, [-5.0_f32, -4., 3., -1.5].map(f32::to_bits));
        let counts = backend.dispatch_counts();
        assert_eq!(counts.values().sum::<u64>(), 1);
        Observed { caps, counts, bits }
    }

    fn entries(config: &KernelCacheConfig) -> Vec<PathBuf> {
        fs::read_dir(&config.directory)
            .expect("cache")
            .map(|entry| entry.expect("entry").path())
            .collect()
    }

    #[test]
    #[ignore = "requires native Metal and the Xcode Metal toolchain"]
    fn kernel_cache_archive_only_parity_and_recovery() {
        let fixture = Fixture::new("parity");
        let mut config = fixture.config();
        config.enabled = false;
        let baseline = run(&config, CacheRoute::Disabled);
        assert!(!config.directory.exists());
        config.enabled = true;
        assert_eq!(run(&config, CacheRoute::Populated), baseline);
        assert_eq!(run(&config, CacheRoute::Hit), baseline);
        let files = entries(&config);
        assert_eq!(files.len(), 1);
        let path = &files[0];
        let bytes = fs::read(path).expect("archive bytes");
        assert!(!bytes.is_empty());
        fs::write(path, &bytes[..bytes.len() / 2]).expect("truncate");
        assert_eq!(run(&config, CacheRoute::Populated), baseline);
        let path = entries(&config).pop().expect("repaired");
        let invalid = b"not a binary archive";
        let name = path.file_name().expect("name").to_str().expect("ASCII");
        let bad = path.with_file_name(name.replace(
            &digest_hex(&fs::read(&path).expect("payload")),
            &digest_hex(invalid),
        ));
        fs::remove_file(&path).expect("remove");
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(&bad)
            .expect("invalid archive")
            .write_all(invalid)
            .expect("payload");
        assert_eq!(run(&config, CacheRoute::Populated), baseline);
        assert!(!bad.exists());
        let path = entries(&config).pop().expect("rebuilt");
        let stale_key = crate::archive_key(
            "other device",
            "other OS build",
            crate::library_source::library_source(),
            None,
            false,
        );
        let stale = path.with_file_name(stale_key.filename(&fs::read(&path).expect("archive")));
        fs::rename(&path, &stale).expect("stale identity");
        assert_eq!(run(&config, CacheRoute::Populated), baseline);
        assert!(!stale.exists());
        clear(&config.directory).expect("clear");
        MODE.set(Serialization::Incomplete);
        assert_eq!(run(&config, CacheRoute::Populated), baseline);
        MODE.set(Serialization::Normal);
        assert_eq!(run(&config, CacheRoute::Populated), baseline);
        assert_eq!(run(&config, CacheRoute::Hit), baseline);
        clear(&config.directory).expect("clear");
        MODE.set(Serialization::Reject);
        assert_eq!(run(&config, CacheRoute::Bypass), baseline);
        MODE.set(Serialization::Normal);
        assert!(entries(&config).is_empty());
        config.max_bytes = 1;
        config.target_bytes_after_evict = 0;
        assert_eq!(run(&config, CacheRoute::Bypass), baseline);
        assert!(entries(&config).is_empty());
        let trap = fixture.0.join("trap");
        symlink(&config.directory, &trap).expect("trap");
        let trapped = KernelCacheConfig {
            directory: trap,
            ..fixture.config()
        };
        assert_eq!(run(&trapped, CacheRoute::Bypass), baseline);
        assert!(entries(&config).is_empty());
    }

    #[test]
    #[ignore = "child process of the native archive interruption test"]
    fn kernel_cache_child() {
        let cwd = std::env::current_dir().expect("child cwd");
        if !cwd.starts_with("/private/tmp")
            || !cwd.file_name().is_some_and(|name| {
                name.as_encoded_bytes()
                    .starts_with(b"minifield-archive-interrupt-")
            })
        {
            return;
        }
        let mut command = String::new();
        std::io::stdin()
            .read_line(&mut command)
            .expect("parent instruction");
        let config = KernelCacheConfig {
            enabled: true,
            directory: cwd.join("cache"),
            ..Default::default()
        };
        match command.trim() {
            "pause" => {
                MODE.set(Serialization::Pause);
                run(&config, CacheRoute::Populated);
            }
            "hit" => {
                run(&config, CacheRoute::Hit);
            }
            _ => panic!("unexpected instruction"),
        }
    }

    fn child(root: &Path, instruction: &str) -> Child {
        let mut child = Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                "cache_tests::native::kernel_cache_child",
                "--ignored",
                "--nocapture",
            ])
            .current_dir(root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn child");
        writeln!(child.stdin.take().expect("stdin"), "{instruction}").expect("send instruction");
        child
    }

    fn interrupt(root: &Path) -> PathBuf {
        let mut writer = child(root, "pause");
        let stdout = writer.stdout.take().expect("stdout");
        let (tx, rx) = mpsc::channel();
        let reader = std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if let Some(path) = line.strip_prefix("serialized=") {
                    let _ = tx.send(PathBuf::from(path));
                    break;
                }
            }
        });
        let path = rx.recv_timeout(Duration::from_secs(45));
        let _ = writer.kill();
        let status = writer.wait().expect("reap writer");
        reader.join().expect("reader");
        assert!(!status.success());
        let path = path.expect("genuine Metal serialization");
        assert!(path.metadata().expect("stranded output").len() > 0);
        path
    }

    #[test]
    #[ignore = "requires native Metal and interruptible archive serialization"]
    fn kernel_cache_recover_after_native_serialization() {
        let fixture = Fixture::new("interrupt");
        let config = fixture.config();
        let path = interrupt(&fixture.0);
        assert!(entries(&config).is_empty());
        run(
            &KernelCacheConfig {
                enabled: false,
                ..config.clone()
            },
            CacheRoute::Disabled,
        );
        assert!(path.exists());
        let other = Fixture::new("interrupt-second");
        let other_path = interrupt(&other.0);
        assert_ne!(other_path, path);
        assert!(!path.exists());
        assert!(entries(&config).is_empty());
        clear(&config.directory).expect("unrelated clear");
        assert!(other_path.exists());
        clear(&other.config().directory).expect("recover compiler scratch");
        assert!(!other_path.exists());
        assert_eq!(interrupt(&fixture.0), path);
        run(&config, CacheRoute::Populated);
        assert!(!path.exists());
        assert_eq!(entries(&config).len(), 1);
        let mut hit = child(&fixture.0, "hit");
        let start = Instant::now();
        loop {
            if let Some(status) = hit.try_wait().expect("poll hit") {
                assert!(status.success());
                break;
            }
            if start.elapsed() > Duration::from_secs(45) {
                let _ = hit.kill();
                let _ = hit.wait();
                panic!("fresh process hit deadline");
            }
            std::thread::yield_now();
        }
        assert!(!path.exists());
    }
}

#[cfg(target_os = "macos")]
pub(crate) use native::{MODE, Serialization, serialized};
