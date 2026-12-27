use super::*;
use minifield_executor_core::session::{
    GenerateParams, InputChunk, OutputChunk, OutputKind, Sampling, SessionStep,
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
    fn new() -> io::Result<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = PathBuf::from(format!(
            "/tmp/mf-lane-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::DirBuilder::new().mode(0o700).create(&dir)?;
        let bundle = Self(dir);
        let mut config: serde_json::Value = serde_json::from_slice(CONFIG)?;
        config["max_position_embeddings"] = 8.into();
        fs::write(bundle.0.join("config.json"), serde_json::to_vec(&config)?)?;
        fs::write(bundle.0.join("model.safetensors"), WEIGHTS)?;
        Ok(bundle)
    }

    fn load(&self, id: &str) -> Action {
        Action::Load {
            model_id: id.into(),
            path: self.0.clone(),
        }
    }
}

impl Drop for Bundle {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Client {
    tx: SyncSender<Work>,
    rx: Receiver<Event>,
    key: Key,
    stats: Stats,
}

impl Client {
    fn cpu(owner: u64, budget: u64) -> io::Result<Self> {
        let (events, rx) = sync_channel(0);
        Ok(Self {
            tx: spawn(Device::Cpu, owner, budget, events)?,
            rx,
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
        assert_eq!(reply.device, Device::Cpu);
        assert_eq!(reply.key, self.key);
        assert!(reply.stats.peak_bytes >= reply.stats.resident_bytes);
        assert!(reply.stats.peak_bytes >= self.stats.peak_bytes);
        self.stats = reply.stats;
        reply.result
    }

    fn complete(&mut self, session: u64) -> Result<Outcome, Fault> {
        for _ in 0..4096 {
            match self.receive() {
                Ok(Outcome::Pending) => self.send(session, Action::Poll),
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
    assert!(matches!(first.receive(), Ok(Outcome::Pending)));
    assert!(
        matches!(first.complete(0), Ok(Outcome::Loaded { resident_bytes, .. }) if resident_bytes == bytes)
    );
    first.ack(0, Action::Unload("one".into()));
    assert_eq!(first.stats.resident_bytes, 0);
    second.ack(0, Action::Report);
    assert_eq!(second.stats.resident_bytes, bytes);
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
    client.ack(0, Action::Report);
    assert_eq!(client.stats, Stats::default());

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
    assert!(matches!(client.receive(), Ok(Outcome::Pending)));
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
    assert!(matches!(client.receive(), Ok(Outcome::Pending)));
    // Close with real cache storage staged, not just an admitted input.
    for _ in 0..16 {
        if client.stats.resident_bytes > bytes {
            break;
        }
        client.send(3, Action::Poll);
        assert!(matches!(client.receive(), Ok(Outcome::Pending)));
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
