use super::*;

#[path = "coalescing.rs"]
mod coalescing;
use minifield_executor_core::session::{
    BundleSource, GenerateParams, InputChunk, OutputChunk, OutputKind, Sampling, SessionStep,
};
use std::{
    fs,
    os::unix::fs::{DirBuilderExt, PermissionsExt},
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
    time::Duration,
};

const CONFIG: &[u8] =
    include_bytes!("../../../executor-core/tests/fixtures/synthetic-hybrid-001-config.json");
const WEIGHTS: &[u8] = include_bytes!(
    "../../../executor-core/tests/fixtures/synthetic-hybrid-001-weights.safetensors"
);

struct Bundle(PathBuf);

impl Bundle {
    fn directory() -> io::Result<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = PathBuf::from(format!(
            "/tmp/mf-lane-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::DirBuilder::new().mode(0o700).create(&dir)?;
        Ok(Self(dir))
    }

    fn new() -> io::Result<Self> {
        let bundle = Self::directory()?;
        let mut config: serde_json::Value = serde_json::from_slice(CONFIG)?;
        config["max_position_embeddings"] = 8.into();
        fs::write(bundle.0.join("config.json"), serde_json::to_vec(&config)?)?;
        fs::write(bundle.0.join("model.safetensors"), WEIGHTS)?;
        Ok(bundle)
    }

    fn load(&self, id: &str) -> Action {
        Action::Load {
            model_id: id.into(),
            source: source(self.0.clone()),
            route: None,
        }
    }
}

fn source(path: PathBuf) -> wire::LoadSource {
    wire::LoadSource {
        path,
        placement: None,
        companion: None,
        companion_config: None,
        repack_int8: None,
        kv_precision: None,
        free_vram_reserve_bytes: None,
    }
}

impl Drop for Bundle {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct JoinWorker(Option<thread::JoinHandle<()>>);

impl Drop for JoinWorker {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            assert!(
                handle.join().is_ok() || thread::panicking(),
                "lane panicked"
            );
        }
    }
}

struct Client {
    device: Device,
    tx: SyncSender<Work>,
    rx: Receiver<Event>,
    // Drop both channel endpoints before joining a worker blocked on either.
    _worker: JoinWorker,
    key: Key,
    stats: Stats,
}

impl Client {
    fn cpu(owner: u64, budget: u64) -> io::Result<Self> {
        Self::on(Device::Cpu, owner, budget)
    }

    fn on(device: Device, owner: u64, budget: u64) -> io::Result<Self> {
        let (events, rx) = sync_channel(0);
        let (tx, worker) = spawn(device, owner, budget, None, Arc::default(), events)?;
        Ok(Self {
            device,
            tx,
            rx,
            _worker: JoinWorker(Some(worker)),
            key: Key {
                client: 1,
                request: 0,
            },
            stats: Stats::default(),
        })
    }

    fn send(&mut self, session: u64, action: Action) {
        if !matches!(action, Action::Poll) {
            self.key.request += 1;
        }
        assert!(
            self.tx
                .send(Work {
                    key: self.key,
                    session,
                    action
                })
                .is_ok()
        );
    }

    fn receive(&mut self) -> Result<Outcome, Fault> {
        let Ok(Event::Completed(reply)) = self.rx.recv() else {
            panic!("device stopped before completing work");
        };
        assert_eq!(reply.device, self.device);
        assert_eq!(reply.key, self.key);
        assert!(reply.stats.peak_bytes >= reply.stats.resident_bytes);
        assert!(reply.stats.peak_bytes >= self.stats.peak_bytes);
        self.stats = reply.stats;
        reply.result
    }

    fn complete(&mut self, session: u64) -> Result<Outcome, Fault> {
        for _ in 0..4096 {
            match self.receive() {
                Ok(Outcome::Yielded | Outcome::Backbone) => self.send(session, Action::Poll),
                terminal => return terminal,
            }
        }
        panic!("synthetic operation exceeded its poll bound");
    }

    fn run(&mut self, session: u64, action: Action) -> Result<Outcome, Fault> {
        self.send(session, action);
        self.complete(session)
    }

    fn admit(&mut self, action: Action) -> u64 {
        let Ok(Outcome::Loaded { resident_bytes, .. }) = self.run(0, action) else {
            panic!("admission failed");
        };
        resident_bytes
    }

    fn ack(&mut self, session: u64, action: Action) {
        assert!(matches!(self.run(session, action), Ok(Outcome::Ack)));
    }
}

fn open(id: &str, max_tokens: u64) -> Action {
    Action::Open {
        sharing: minifield_executor_core::session::PrefixSharing::Isolated,
        model_id: id.into(),
        max_tokens,
    }
}

fn tokens(ids: &[u32]) -> Action {
    Action::Prefill(InputChunk::Tokens(ids.to_vec()))
}

fn generate() -> Action {
    Action::Generate(GenerateParams {
        output: OutputKind::Tokens,
        max_steps: Some(1),
        sampling: Sampling::default(),
        advance: true,
        finish: false,
    })
}

#[test]
fn device_workers_progress_independently() -> io::Result<()> {
    let bundle = Bundle::new()?;
    let mut first = Client::cpu(31, 1 << 20)?;
    let mut second = Client::cpu(32, 1 << 20)?;
    first.send(0, bundle.load("one"));
    // The one-slot command queue can accept this only after the first worker
    // takes Load. Its zero-capacity reply channel keeps that turn gated.
    first.send(0, Action::Poll);
    let bytes = second.admit(bundle.load("two"));
    assert_eq!(second.stats.resident_bytes, bytes);
    assert!(matches!(first.receive(), Ok(Outcome::Yielded)));
    assert!(
        matches!(first.complete(0), Ok(Outcome::Loaded { resident_bytes, .. }) if resident_bytes == bytes)
    );
    first.ack(0, Action::Unload("one".into()));
    assert_eq!(first.stats.resident_bytes, 0);
    second.ack(1, open("two", 8));
    assert_eq!(second.stats.resident_bytes, bytes);
    second.ack(1, Action::Close);
    Ok(())
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
#[test]
#[ignore = "requires real native CUDA device"]
fn cuda_load_yields_before_any_device_wait() -> io::Result<()> {
    let bundle = Bundle::new()?;
    let mut client = Client::on(Device::Cuda(0), 31, 1 << 20)?;
    client.send(0, bundle.load("one"));
    assert!(matches!(client.receive(), Ok(Outcome::Yielded)));
    Ok(())
}

#[cfg(feature = "wgpu")]
#[test]
fn only_physical_wgpu_adapters_provide_hardware_evidence() {
    use wgpu_types::{AdapterInfo, Backend, DeviceType};

    for kind in [DeviceType::Cpu, DeviceType::VirtualGpu, DeviceType::Other] {
        let info = AdapterInfo::new(kind, Backend::Vulkan);
        assert!(matches!(
            hardware_adapter(&info),
            Err(ExecutorError::Unsupported(_))
        ));
    }
    for (kind, expected) in [
        (DeviceType::DiscreteGpu, wire::AdapterType::DiscreteGpu),
        (DeviceType::IntegratedGpu, wire::AdapterType::IntegratedGpu),
    ] {
        let mut info = AdapterInfo::new(kind, Backend::Vulkan);
        info.vendor = 0x1234_5678;
        info.device = 0x8765_4321;
        assert_eq!(
            hardware_adapter(&info).map_err(Fault::from),
            Ok(wire::Adapter {
                device_type: expected,
                vendor: info.vendor,
                device: info.device,
            })
        );
    }
}

#[test]
fn startup_budget_includes_retained_staging_for_both_formats() {
    let largest = (u64::MAX - (16 << 20)) / 3;
    assert_eq!(validate_budget(largest), Ok(()));
    assert_eq!(validate_budget(largest + 1), Err(Fault::ResourceLimit));
    for gguf in [false, true] {
        assert!(assets::options(largest, gguf).is_ok());
        assert!(matches!(
            assets::options(largest + 1, gguf),
            Err(Fault::ResourceLimit)
        ));
    }
}

#[test]
fn source_limits_reject_overflow_growth_and_truncation() {
    assert!(matches!(
        assets::options(u64::MAX, false),
        Err(Fault::ResourceLimit)
    ));
    assert!(matches!(
        assets::options(u64::MAX / 3, true),
        Err(Fault::ResourceLimit)
    ));
    assert_eq!(assets::read_bounded(&b"abc"[..], 3, 3), Ok(b"abc".to_vec()));
    assert_eq!(
        assets::read_bounded(&b"abc"[..], 3, 2),
        Err(Fault::ResourceLimit)
    );
    assert_eq!(
        assets::read_bounded(&b"abc"[..], 2, 2),
        Err(Fault::ResourceLimit)
    );
    assert_eq!(
        assets::read_bounded(&b"ab"[..], 3, 3),
        Err(Fault::InvalidRequest)
    );
}

#[test]
fn gguf_reads_share_one_exact_budget_and_preserve_explicit_repacking() -> io::Result<()> {
    let bundle = Bundle::new()?;
    let mut input = source(bundle.0.join("primary"));
    let other = bundle.0.join("companion");
    let json = bundle.0.join("settings");
    fs::write(&input.path, b"abc")?;
    fs::write(&other, b"de")?;
    fs::write(&json, b"{}")?;

    input.repack_int8 = Some(true);
    assert!(matches!(
        assets::gguf(&input, 3),
        Ok(BundleSource::Gguf { bytes, repack_int8: true }) if bytes == b"abc"
    ));
    input.companion = Some(other);
    assert!(matches!(assets::gguf(&input, 4), Err(Fault::ResourceLimit)));
    assert!(matches!(
        assets::gguf(&input, 5),
        Ok(BundleSource::GgufPair { bytes, companion, config: None, repack_int8: true })
            if bytes == b"abc" && companion == b"de"
    ));
    input.companion_config = Some(json.clone());
    assert!(matches!(assets::gguf(&input, 6), Err(Fault::ResourceLimit)));
    assert!(matches!(
        assets::gguf(&input, 7),
        Ok(BundleSource::GgufPair { bytes, companion, config: Some(config), repack_int8: true })
            if bytes == b"abc" && companion == b"de" && config == b"{}"
    ));

    let config = fs::File::create(json)?;
    config.set_len(1 << 20)?;
    assert!(matches!(
        assets::gguf(&input, 2 << 20),
        Ok(BundleSource::GgufPair { config: Some(bytes), .. }) if bytes.len() == 1 << 20
    ));
    config.set_len((1 << 20) + 1)?;
    assert!(matches!(
        assets::gguf(&input, 2 << 20),
        Err(Fault::ResourceLimit)
    ));
    Ok(())
}

#[test]
fn cuda_pair_requires_exactly_one_placement_authority() -> io::Result<()> {
    let bundle = Bundle::new()?;
    let continuation = Device::Cuda(3);
    let route = PairRoute {
        max_tokens: 8,
        cut: Some(1),
    };
    let mut input = source(bundle.0.clone());
    let reject = |input: &LoadSource, route| {
        assert!(matches!(
            assets::pair_source(input, route, continuation),
            Err(Fault::InvalidRequest)
        ));
    };
    reject(&input, None);
    for max_tokens in [0, wire::MAX_TOKENS + 1] {
        reject(
            &input,
            Some(PairRoute {
                max_tokens,
                ..route
            }),
        );
    }
    reject(
        &input,
        Some(PairRoute {
            cut: Some(0),
            ..route
        }),
    );
    input.kv_precision = Some(minifield_engine_api::KvPrecision::Int8G64);
    reject(&input, Some(route));
    input.kv_precision = Some(minifield_engine_api::KvPrecision::F32);
    assert!(matches!(
        assets::pair_source(&input, Some(route), continuation),
        Ok((8, None))
    ));
    input.placement = Some(wire::Placement {
        continuation_device: continuation,
        max_tokens: 5,
    });
    reject(&input, Some(route));
    assert!(matches!(
        assets::pair_source(&input, None, continuation),
        Ok((5, None))
    ));
    assert!(matches!(
        assets::pair_source(&input, None, Device::Cuda(1)),
        Err(Fault::InvalidRequest)
    ));
    input.repack_int8 = Some(false);
    reject(&input, None);
    input.placement = None;
    reject(&input, Some(route));

    let mut client = Client::cpu(40, 1 << 20)?;
    let action = Action::Load {
        model_id: "routed".into(),
        source: source(bundle.0.clone()),
        route: Some(route),
    };
    assert!(matches!(client.run(0, action), Err(Fault::InvalidRequest)));
    assert_eq!(client.stats.resident_bytes, 0);
    assert!(client.admit(bundle.load("routed")) > 0);
    Ok(())
}

#[test]
fn cuda_pair_route_uses_metadata_and_only_explicit_gguf_members() -> io::Result<()> {
    let bundle = Bundle::directory()?;
    let route = Some(PairRoute {
        max_tokens: wire::MAX_TOKENS,
        cut: None,
    });
    let continuation = Device::Cuda(1);
    let mut input = source(bundle.0.join("primary"));
    assert!(matches!(
        assets::pair_source(&input, route, continuation),
        Err(Fault::NotFound)
    ));
    let companion = bundle.0.join("companion");
    let config = bundle.0.join("config.json");
    for path in [&input.path, &companion, &config] {
        fs::write(path, b"data")?;
    }
    assert!(matches!(
        assets::pair_source(&input, route, continuation),
        Ok((wire::MAX_TOKENS, Some(files)))
            if files.primary == input.path && files.companion.is_none()
                && files.config.is_none() && !files.repack_int8
    ));
    input.companion_config = Some(config);
    assert!(matches!(
        assets::pair_source(&input, route, continuation),
        Err(Fault::InvalidRequest)
    ));
    input.companion = Some(companion);
    input.repack_int8 = Some(true);
    assert!(matches!(
        assets::pair_source(&input, route, continuation),
        Ok((_, Some(files))) if files.primary == input.path && files.repack_int8
            && files.companion == input.companion.as_deref()
            && files.config == input.companion_config.as_deref()
    ));
    input.placement = Some(wire::Placement {
        continuation_device: continuation,
        max_tokens: 8,
    });
    assert!(matches!(
        assets::pair_source(&input, None, continuation),
        Err(Fault::InvalidRequest)
    ));
    Ok(())
}

#[test]
fn rejected_sources_release_the_candidate_and_leave_open_sessions_intact() -> io::Result<()> {
    let bundle = Bundle::new()?;
    let mut client = Client::cpu(38, 1 << 20)?;
    let bytes = client.admit(bundle.load("saved"));
    client.ack(1, open("saved", 8));
    let reject = |client: &mut Client, source, fault| {
        let action = Action::Load {
            model_id: "retry".into(),
            source,
            route: None,
        };
        assert!(matches!(client.run(0, action), Err(error) if error == fault));
        assert_eq!(client.stats.resident_bytes, bytes);
    };
    for repack in [false, true] {
        let mut directory = source(bundle.0.clone());
        directory.repack_int8 = Some(repack);
        reject(&mut client, directory, Fault::InvalidRequest);
    }
    // A valid directory must not fall back to a single backend when placement
    // was requested, even if it would fit on this device.
    let mut placed = source(bundle.0.clone());
    placed.placement = Some(wire::Placement {
        continuation_device: Device::Cuda(1),
        max_tokens: 8,
    });
    reject(&mut client, placed, Fault::InvalidRequest);

    let mut directory = source(bundle.0.clone());
    directory.companion = Some(bundle.0.join("missing"));
    reject(&mut client, directory, Fault::InvalidRequest);

    let pair = || wire::LoadSource {
        companion: Some(bundle.0.join("other")),
        ..source(bundle.0.join("primary"))
    };
    fs::write(bundle.0.join("primary"), b"invalid")?;
    reject(&mut client, pair(), Fault::NotFound);
    fs::write(bundle.0.join("other"), b"invalid")?;
    let mut input = pair();
    input.companion_config = Some(bundle.0.clone());
    reject(&mut client, input, Fault::InvalidRequest);
    reject(&mut client, pair(), Fault::InvalidRequest);
    assert!(matches!(
        client.run(2, open("retry", 8)),
        Err(Fault::NotFound)
    ));
    assert!(matches!(
        client.run(1, tokens(&[1])),
        Ok(Outcome::Step(SessionStep::Prefilled))
    ));
    client.ack(1, Action::Close);
    assert_eq!(client.admit(bundle.load("retry")), bytes);
    assert_eq!(client.stats.resident_bytes, 2 * bytes);
    Ok(())
}

#[test]
fn bundle_load_needs_search_but_not_directory_listing_permission() -> io::Result<()> {
    struct RestorePermissions<'a>(&'a Path, fs::Permissions);

    impl Drop for RestorePermissions<'_> {
        fn drop(&mut self) {
            let _ = fs::set_permissions(self.0, self.1.clone());
        }
    }

    let bundle = Bundle::new()?;
    let _restore = RestorePermissions(&bundle.0, fs::metadata(&bundle.0)?.permissions());
    fs::set_permissions(&bundle.0, fs::Permissions::from_mode(0o111))?;
    let mut client = Client::cpu(37, 1 << 20)?;
    assert!(client.admit(bundle.load("search-only")) > 0);
    Ok(())
}

#[test]
fn fifo_replacement_without_a_writer_does_not_stall_the_lane() -> io::Result<()> {
    let bundle = Bundle::new()?;
    let mut client = Client::cpu(36, 1 << 20)?;
    let weights = bundle.0.join("model.safetensors");
    let fifo = bundle.0.join("fifo");
    assert!(Command::new("mkfifo").arg(&fifo).status()?.success());

    // Replace a previously regular path before the worker opens it. There is
    // deliberately no writer to unblock a blocking open of the new inode.
    let load = bundle.load("retry");
    assert!(fs::metadata(&weights)?.is_file());
    fs::rename(&fifo, &weights)?;
    client.send(0, load);
    let Ok(Event::Completed(reply)) = client.rx.recv_timeout(Duration::from_secs(5)) else {
        panic!("lane did not reject the replacement FIFO");
    };
    assert_eq!(reply.key, client.key);
    assert!(matches!(reply.result, Err(Fault::InvalidRequest)));
    assert_eq!(reply.stats, Stats::default());

    fs::remove_file(&weights)?;
    fs::write(&weights, WEIGHTS)?;
    assert!(client.admit(bundle.load("retry")) > 0);
    Ok(())
}

#[test]
fn missing_or_nonregular_assets_do_not_reserve_the_id() -> io::Result<()> {
    let bundle = Bundle::new()?;
    let mut client = Client::cpu(35, 1 << 20)?;
    let weights = bundle.0.join("model.safetensors");
    fs::remove_file(&weights)?;
    assert!(matches!(
        client.run(0, bundle.load("retry")),
        Err(Fault::NotFound)
    ));
    fs::create_dir(&weights)?;
    assert!(matches!(
        client.run(0, bundle.load("retry")),
        Err(Fault::InvalidRequest)
    ));
    assert_eq!(client.stats.resident_bytes, 0);
    fs::remove_dir(&weights)?;
    fs::write(&weights, WEIGHTS)?;
    let bytes = client.admit(bundle.load("retry"));
    assert_eq!(client.stats.resident_bytes, bytes);
    Ok(())
}

#[test]
fn conditioned_pcm_reserves_a_complete_signed_chunk() {
    let envelope = serde_json::json!({"pcm": [], "sample_rate": u32::MAX});
    let limit = (wire::MAX_PAYLOAD - envelope.to_string().len()) / "-32768,".len();
    assert_eq!(check_conditioned_pcm(limit), Ok(()));
    for samples in [limit + 1, usize::MAX] {
        assert_eq!(check_conditioned_pcm(samples), Err(Fault::ResourceLimit));
    }
}

#[test]
fn failed_upload_and_rejected_candidate_preserve_the_other_graph() -> io::Result<()> {
    let bundle = Bundle::new()?;
    // Two dense images fit, but a third runs out partway through upload.
    let budget = 2 * WEIGHTS.len() as u64;
    let mut client = Client::cpu(33, budget)?;
    let bytes = client.admit(bundle.load("saved"));
    assert_eq!(client.stats.resident_bytes, bytes);
    client.ack(1, open("saved", 8));
    assert_eq!(client.admit(bundle.load("candidate")), bytes);
    assert_eq!(client.stats.resident_bytes, 2 * bytes);
    assert!(matches!(
        client.run(0, bundle.load("over")),
        Err(Fault::ResourceLimit)
    ));
    assert_eq!(client.stats.resident_bytes, 2 * bytes);
    assert!(client.stats.peak_bytes > 2 * bytes && client.stats.peak_bytes <= budget);
    assert!(matches!(
        client.run(2, open("over", 1)),
        Err(Fault::NotFound)
    ));
    // The coordinator rejects the fully loaded candidate before publication.
    client.ack(0, Action::Unload("candidate".into()));
    assert_eq!(client.stats.resident_bytes, bytes);
    assert!(matches!(
        client.run(0, Action::Unload("saved".into())),
        Err(Fault::Busy)
    ));
    assert!(matches!(
        client.run(1, tokens(&[1])),
        Ok(Outcome::Step(SessionStep::Prefilled))
    ));
    assert!(matches!(
        client.run(1, generate()),
        Ok(Outcome::Step(SessionStep::Generated {
            chunk: Some(OutputChunk::Token(_)),
            done: true,
        }))
    ));
    client.ack(1, Action::Close);
    assert_eq!(client.stats.resident_bytes, bytes);
    assert_eq!(client.admit(bundle.load("over")), bytes);
    client.ack(0, Action::Unload("over".into()));
    client.ack(0, Action::Unload("saved".into()));
    assert_eq!(client.stats.resident_bytes, 0);
    Ok(())
}

#[test]
fn fork_rejects_unknown_snapshot_and_child_pins_model_after_parent_close() -> io::Result<()> {
    let bundle = Bundle::new()?;
    let mut client = Client::cpu(39, 1 << 20)?;
    client.admit(bundle.load("shared"));
    client.ack(1, open("shared", 4));
    assert!(matches!(
        client.run(1, tokens(&[1, 2])),
        Ok(Outcome::Step(SessionStep::Prefilled))
    ));
    let Ok(Outcome::Snapshot(id)) = client.run(1, Action::Snapshot) else {
        panic!("snapshot failed");
    };
    let fork = |snapshot| Action::Fork {
        source: 1,
        snapshot,
    };
    assert!(matches!(client.run(2, fork(Some(0))), Err(Fault::NotFound)));
    client.ack(2, fork(Some(id)));
    assert!(matches!(
        client.run(2, fork(None)),
        Err(Fault::AlreadyExists)
    ));
    client.ack(1, Action::Close);
    assert!(matches!(
        client.run(0, Action::Unload("shared".into())),
        Err(Fault::Busy)
    ));
    assert!(matches!(
        client.run(2, Action::Restore(id)),
        Err(Fault::NotFound)
    ));
    assert!(matches!(
        client.run(2, generate()),
        Ok(Outcome::Step(SessionStep::Generated {
            chunk: Some(OutputChunk::Token(_)),
            done: true,
        }))
    ));
    client.ack(2, Action::Close);
    client.ack(0, Action::Unload("shared".into()));
    assert_eq!(client.stats.resident_bytes, 0);
    Ok(())
}

#[test]
fn independent_limits_and_session_cleanup_include_snapshots_and_inflight_work() -> io::Result<()> {
    let bundle = Bundle::new()?;
    let mut client = Client::cpu(34, 1 << 20)?;
    let bytes = client.admit(bundle.load("shared"));
    client.ack(1, open("shared", 1));
    client.ack(2, open("shared", 4));
    assert_eq!(client.stats.resident_bytes, bytes);
    assert!(matches!(
        client.run(1, tokens(&[1, 2])),
        Err(Fault::ResourceLimit)
    ));
    assert!(matches!(
        client.run(1, tokens(&[1])),
        Ok(Outcome::Step(SessionStep::Prefilled))
    ));
    assert!(matches!(
        client.run(1, generate()),
        Err(Fault::ResourceLimit)
    ));
    let Ok(Outcome::Snapshot(snapshot)) = client.run(1, Action::Snapshot) else {
        panic!("snapshot failed");
    };
    assert!(matches!(
        client.run(2, Action::Restore(snapshot)),
        Err(Fault::NotFound)
    ));
    assert!(matches!(
        client.run(2, tokens(&[1, 2])),
        Ok(Outcome::Step(SessionStep::Prefilled))
    ));
    client.send(2, generate());
    assert!(matches!(client.receive(), Ok(Outcome::Yielded)));
    client.ack(2, Action::Cancel);
    assert!(matches!(
        client.run(2, tokens(&[3, 4])),
        Ok(Outcome::Step(SessionStep::Prefilled))
    ));
    client.ack(2, Action::Close);
    client.ack(1, Action::Restore(snapshot));
    assert!(client.stats.resident_bytes > bytes);
    client.ack(1, Action::Close);
    assert_eq!(client.stats.resident_bytes, bytes);
    client.ack(3, open("shared", 8));
    client.send(3, tokens(&[1, 3, 4]));
    assert!(matches!(client.receive(), Ok(Outcome::Yielded)));
    // Close with real cache storage staged, not just an admitted input.
    for _ in 0..16 {
        if client.stats.resident_bytes > bytes {
            break;
        }
        client.send(3, Action::Poll);
        assert!(matches!(client.receive(), Ok(Outcome::Yielded)));
    }
    assert!(client.stats.resident_bytes > bytes);
    client.ack(3, Action::Close);
    assert_eq!(client.stats.resident_bytes, bytes);
    assert!(matches!(
        client.run(3, Action::Snapshot),
        Err(Fault::NotFound)
    ));
    Ok(())
}
