use super::*;
use crate::{
    api::Config,
    wire::{Device, Header},
};
use minifield_executor_core::session::PrefixSharing;
use std::{
    collections::BTreeMap,
    error::Error,
    ffi::OsString,
    os::unix::fs::DirBuilderExt,
    sync::{atomic::AtomicUsize, mpsc::RecvTimeoutError},
};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;
const DEADLINE: Duration = Duration::from_secs(5);
const INSPECT: &[u8] = b"MFRT\x01\x03\0\0\x01\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\x02\0\0\0{}";

fn parse(command: &str) -> io::Result<Config> {
    parse_args(command.split_ascii_whitespace().map(OsString::from))
}

#[test]
fn kernel_cache_requires_explicit_directory_and_checked_mib() -> TestResult {
    let base = "--socket s --max-sessions 2 --max-sessions-per-model 1 --memory-limit cpu=1024";
    assert!(!parse(base)?.kernel_cache.enabled);
    for (options, mib) in [
        ("--kernel-cache dir", 64_u64),
        ("--kernel-cache-max-mb 1 --kernel-cache dir", 1),
        ("--kernel-cache dir --kernel-cache-max-mb 3", 3),
    ] {
        for command in [format!("{base} {options}"), format!("{options} {base}")] {
            let config = parse(&format!("{command} --prefix-sharing resident"))?;
            assert_eq!(config.prefix_sharing, PrefixSharing::Resident);
            let cache = config.kernel_cache;
            assert!(cache.enabled);
            assert_eq!(cache.directory, Path::new("dir"));
            assert_eq!(cache.max_bytes, mib << 20);
            assert_eq!(cache.target_bytes_after_evict, mib << 19);
        }
    }
    for options in [
        "--kernel-cache",
        "--kernel-cache --unknown",
        "--kernel-cache -x",
        "--kernel-cache dir --kernel-cache other",
        "--kernel-cache-max-mb 1",
        "--kernel-cache dir --kernel-cache-max-mb 1 --kernel-cache-max-mb 2",
        "--kernel-cache dir --unknown 1",
        "--clear-kernel-cache dir",
    ] {
        assert!(parse(&format!("{base} {options}")).is_err(), "{options}");
    }
    for bad in ["", "0", "+1", "-1", " 1", "1 ", "3a", "17592186044416"] {
        let args = base
            .split_ascii_whitespace()
            .chain(["--kernel-cache", "dir", "--kernel-cache-max-mb", bad])
            .map(OsString::from);
        assert!(parse_args(args).is_err(), "{bad:?}");
    }
    let args = base.split_ascii_whitespace().chain(["--kernel-cache", ""]);
    assert!(parse_args(args.map(OsString::from)).is_err());
    Ok(())
}

#[test]
fn requires_one_socket_both_caps_and_distinct_enabled_devices() -> TestResult {
    let base = "--socket s --max-sessions 8 --max-sessions-per-model 4";
    let command = format!("{base} --memory-limit cpu=1024");
    let config = parse(&command)?;
    assert_eq!(config.socket, Path::new("s"));
    assert_eq!(config.limits, BTreeMap::from([(Device::Cpu, 1024)]));
    assert_eq!((config.max_sessions, config.max_sessions_per_model), (8, 4));
    assert_eq!(config.prefix_sharing, PrefixSharing::Isolated);
    for (value, expected) in [
        ("isolated", PrefixSharing::Isolated),
        ("resident", PrefixSharing::Resident),
    ] {
        let selected = parse(&format!("{command} --prefix-sharing {value}"))?;
        assert_eq!(selected.prefix_sharing, expected);
    }
    for bad in [
        "",
        base,
        "--max-sessions 1 --max-sessions-per-model 1 --memory-limit cpu=1",
        "--socket s --max-sessions-per-model 1 --memory-limit cpu=1",
        "--socket s --max-sessions 1 --memory-limit cpu=1",
        "--socket s --max-sessions 0 --max-sessions-per-model 1 --memory-limit cpu=1",
        "--socket s --max-sessions 1 --max-sessions-per-model -1 --memory-limit cpu=1",
        "--socket s --max-sessions 18446744073709551616 --max-sessions-per-model 1 --memory-limit cpu=1",
    ] {
        assert!(parse(bad).is_err(), "accepted {bad}");
    }
    for extra in [
        "--socket t",
        "--max-sessions 2",
        "--max-sessions-per-model 3",
        "--memory-limit cpu=42",
        "--memory-limit",
        "--prefix-sharing",
        "--prefix-sharing automatic",
        "--prefix-sharing resident --prefix-sharing isolated",
        "--unknown 1",
    ] {
        assert!(
            parse(&format!("{command} {extra}")).is_err(),
            "accepted {extra}"
        );
    }
    for limit in [
        "cpu=0",
        "cpu=+1",
        "cpu=18446744073709551616",
        "cpu",
        "unknown=1",
        "cuda=1",
        "cuda:4294967296=1",
    ] {
        assert!(
            matches!(parse(&format!("{base} --memory-limit {limit}")), Err(error) if error.kind() == io::ErrorKind::InvalidInput),
            "accepted {limit}"
        );
    }
    let aliases = format!("{command} --memory-limit cuda:01=8 --memory-limit cuda:1=16");
    assert!(matches!(parse(&aliases), Err(error) if error.kind() == io::ErrorKind::InvalidInput));
    Ok(())
}

#[test]
fn device_budget_must_fit_the_retained_loader_limit() -> TestResult {
    let command = "--socket s --max-sessions 8 --max-sessions-per-model 4 --memory-limit";
    // The source (twice the budget plus 16 MiB) and a decoded tensor must fit together.
    let largest = (u64::MAX - (16 << 20)) / 3;
    let config = parse(&format!("{command} cpu={largest}"))?;
    assert_eq!(config.limits.get(&Device::Cpu), Some(&largest));
    for bytes in [largest + 1, u64::MAX / 3, u64::MAX] {
        assert!(
            matches!(parse(&format!("{command} cpu={bytes}")), Err(error) if error.kind() == io::ErrorKind::InvalidInput),
            "accepted unusable budget {bytes}"
        );
    }
    Ok(())
}

#[test]
fn compiled_devices_can_be_selected_independently() -> TestResult {
    let command = "--socket s --max-sessions 8 --max-sessions-per-model 4 --memory-limit cpu=1";
    for (device, enabled) in [
        ("cuda:01", cfg!(all(feature = "cuda", target_os = "linux"))),
        ("metal", cfg!(all(feature = "metal", target_os = "macos"))),
        ("wgpu", cfg!(feature = "wgpu")),
    ] {
        let result = parse(&format!("{command} --memory-limit {device}=24"));
        if enabled {
            let limits = result?.limits;
            assert_eq!(limits.get(&Device::Cpu), Some(&1));
            assert_eq!(
                limits.get(&device.parse::<Device>().map_err(|_| "invalid device")?),
                Some(&24)
            );
        } else {
            assert!(matches!(result, Err(error) if error.kind() == io::ErrorKind::Unsupported));
        }
    }
    Ok(())
}

struct PrivateDir(PathBuf);

impl PrivateDir {
    fn new() -> io::Result<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = PathBuf::from(format!(
            "/tmp/mfrt-s4-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::DirBuilder::new().mode(0o700).create(&path)?;
        Ok(Self(path))
    }
}

impl Drop for PrivateDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn bind_requires_privacy_and_never_replaces_or_unlinks_another_entry() -> TestResult {
    let dir = PrivateDir::new()?;
    let path = dir.0.join("s");
    fs::set_permissions(&dir.0, fs::Permissions::from_mode(0o755))?;
    assert!(bind(&path).is_err());
    assert!(!path.exists());
    fs::set_permissions(&dir.0, fs::Permissions::from_mode(0o700))?;
    fs::write(&path, b"keep")?;
    assert!(bind(&path).is_err());
    assert_eq!(fs::read(&path)?, b"keep");
    fs::remove_file(&path)?;
    let original = bind(&path)?;
    assert_eq!(fs::symlink_metadata(&path)?.mode() & 0o777, 0o600);
    assert!(bind(&path).is_err());
    fs::remove_file(&path)?;
    let replacement = bind(&path)?;
    drop(original);
    assert!(fs::symlink_metadata(&path)?.file_type().is_socket());
    drop(replacement);
    assert!(!path.exists());
    Ok(())
}

struct Link {
    id: u64,
    client: UnixStream,
    control: UnixStream,
    writer: SyncSender<Frame>,
}

fn connect(clients: &mut Clients, events: &Receiver<Event>, saturated: bool) -> TestResult<Link> {
    let (mut server, client) = UnixStream::pair()?;
    client.set_read_timeout(Some(DEADLINE))?;
    if saturated {
        // Fill the actual socket before starting its writer, without depending on
        // a particular kernel buffer size or on how fast either thread runs.
        server.set_nonblocking(true)?;
        for bytes in [&[0; 8192][..], &[0][..]] {
            loop {
                match server.write(bytes) {
                    Ok(0) => return Err("socket closed while filling buffer".into()),
                    Ok(_) => (),
                    Err(error) if error.kind() == io::ErrorKind::WouldBlock => break,
                    Err(error) => return Err(error.into()),
                }
            }
        }
        server.set_nonblocking(false)?;
    }
    clients.attach(server)?;
    let Event::Connected {
        client: id,
        writer,
        stream: control,
    } = events.recv_timeout(DEADLINE)?
    else {
        return Err("missing connect event".into());
    };
    Ok(Link {
        id,
        client,
        control,
        writer,
    })
}

fn inspect(link: &mut Link, events: &Receiver<Event>) -> TestResult<Header> {
    for byte in INSPECT {
        link.client.write_all(std::slice::from_ref(byte))?;
    }
    let Event::Request { client, request } = events.recv_timeout(DEADLINE)? else {
        return Err("incomplete request".into());
    };
    assert_eq!(client, link.id);
    assert_eq!(request.header.request_id, 1);
    Ok(request.header)
}

#[test]
fn closing_the_wakeup_pipe_stops_an_idle_acceptor_without_connecting() -> TestResult {
    let dir = PrivateDir::new()?;
    let (listener, _file) = bind(&dir.0.join("s"))?;
    let (watch, wake) = UnixStream::pair()?;
    let (tx, rx) = sync_channel(1);
    let mut clients = Clients::new(tx);
    thread::scope(|scope| -> TestResult {
        let accept = scope.spawn(|| clients.serve(&listener, &watch));
        drop(wake);
        assert!(matches!(rx.recv_timeout(DEADLINE)?, Event::Shutdown));
        accept.join().map_err(|_| "acceptor panicked")?;
        Ok(())
    })
}

#[test]
fn shutdown_joins_partial_reads_unregistered_peers_and_stalled_fatal_replies() -> TestResult {
    let (tx, rx) = sync_channel(1);
    let mut clients = Clients::new(tx);
    let mut active = connect(&mut clients, &rx, false)?;
    active.client.write_all(b"MF")?;

    // A fatal rejection removes this link from the coordinator before its
    // writer can send the final error. Keep its peer's receive buffer full.
    let mut fatal = connect(&mut clients, &rx, true)?;
    let mut invalid = INSPECT.to_vec();
    invalid[4] = 3;
    fatal.client.write_all(&invalid)?;
    let Event::Rejected { rejection, .. } = rx.recv_timeout(DEADLINE)? else {
        return Err("expected fatal rejection".into());
    };
    assert!(rejection.fatal);
    fatal
        .writer
        .try_send(wire::error(rejection.header, rejection.code))?;
    fatal.control.shutdown(Shutdown::Read)?;
    drop(fatal.writer);

    // The last Connected is still queued when the coordinator shuts down.
    let (server, mut waiting) = UnixStream::pair()?;
    waiting.set_read_timeout(Some(DEADLINE))?;
    clients.attach(server)?;
    drop(rx);
    drop(active.writer);
    let (done, finished) = sync_channel(1);
    let cleanup = thread::spawn(move || {
        drop(clients);
        let _ = done.send(());
    });
    finished.recv_timeout(DEADLINE)?;
    cleanup.join().map_err(|_| "transport cleanup panicked")?;
    assert_eq!(active.client.read(&mut [0])?, 0);
    assert_eq!(waiting.read(&mut [0])?, 0);
    assert!(io::copy(&mut fatal.client, &mut io::sink())? > 0);
    Ok(())
}

#[test]
fn short_socket_reads_preserve_frame_boundaries_and_isolate_truncation() -> TestResult {
    let (tx, rx) = sync_channel(EVENT_CAPACITY);
    let mut clients = Clients::new(tx);
    let mut healthy = connect(&mut clients, &rx, false)?;
    for end in [7, INSPECT.len() - 1] {
        let mut bad = connect(&mut clients, &rx, false)?;
        assert_ne!(healthy.id, bad.id);
        bad.client.write_all(&INSPECT[..end])?;
        bad.client.shutdown(Shutdown::Write)?;
        assert!(
            matches!(rx.recv_timeout(DEADLINE)?, Event::Disconnected { client } if client == bad.id)
        );
    }
    inspect(&mut healthy, &rx)?;
    healthy.client.write_all(INSPECT)?;
    assert!(
        matches!(rx.recv_timeout(DEADLINE)?, Event::Rejected { client, rejection } if client == healthy.id && rejection.fatal && rejection.code == Fault::InvalidRequest)
    );
    Ok(())
}

#[test]
fn recoverable_error_frees_its_id_before_writer_credit_is_processed() -> TestResult {
    let (tx, rx) = sync_channel(1);
    let mut clients = Clients::new(tx);
    let mut link = connect(&mut clients, &rx, false)?;
    let mut invalid = INSPECT.to_vec();
    invalid[6] = 1;
    link.client.write_all(&invalid)?;
    let Event::Rejected { rejection, .. } = rx.recv_timeout(DEADLINE)? else {
        return Err("invalid request was not rejected".into());
    };
    assert!(!rejection.fatal);
    assert_eq!(rejection.code, Fault::InvalidRequest);
    let frame = wire::error(rejection.header, rejection.code);
    let length = 28 + u64::try_from(frame.payload().len())?;
    link.writer.try_send(frame)?;
    let read = io::copy(&mut (&link.client).take(length), &mut io::sink())?;
    assert_eq!(read, length);

    // Reuse the ID as soon as the last byte arrives. The two workers may
    // post their events in either order; neither depends on consuming Written.
    link.client.write_all(INSPECT)?;
    let mut written = false;
    let mut accepted = false;
    for _ in 0..2 {
        match rx.recv_timeout(DEADLINE)? {
            Event::Written { client } if client == link.id => written = true,
            Event::Request { client, request } if client == link.id => {
                assert_eq!(request.header.request_id, rejection.header.request_id);
                accepted = true;
            }
            _ => return Err("reuse after a complete terminal was rejected".into()),
        }
    }
    assert!(written && accepted);
    Ok(())
}

#[test]
fn partial_terminal_keeps_id_active_without_blocking_other_requests() -> TestResult {
    let (tx, rx) = sync_channel(EVENT_CAPACITY);
    let mut clients = Clients::new(tx);
    let mut link = connect(&mut clients, &rx, false)?;
    rustix::net::sockopt::set_socket_send_buffer_size(&link.control, 4096)?;
    let header = inspect(&mut link, &rx)?;
    let body = serde_json::json!({"model_id": "x".repeat(1 << 20)});
    let frame = wire::success(header, &body).map_err(|_| "could not encode large reply")?;
    link.writer.try_send(frame)?;
    // Leave the large body stalled after the header and first payload byte.
    let mut prefix = [0; 29];
    link.client.read_exact(&mut prefix)?;
    assert_eq!(prefix[28], b'{');

    let mut other = INSPECT.to_vec();
    other[8] = 2;
    link.client.write_all(&other)?;
    assert!(matches!(
        rx.recv_timeout(DEADLINE)?,
        Event::Request { request, .. } if request.header.request_id == 2
    ));
    link.client.write_all(INSPECT)?;
    assert!(matches!(
        rx.recv_timeout(DEADLINE)?,
        Event::Rejected { rejection, .. } if rejection.fatal
            && rejection.code == Fault::InvalidRequest && rejection.header == header
    ));
    link.control.shutdown(Shutdown::Both)?;
    Ok(())
}

#[test]
fn fatal_version_does_not_wait_for_an_absent_body() -> TestResult {
    unsupported_version(&INSPECT[..28])
}

#[test]
fn fatal_version_with_buffered_body_finishes_with_eof_not_reset() -> TestResult {
    unsupported_version(INSPECT)
}

fn unsupported_version(request: &[u8]) -> TestResult {
    let (tx, rx) = sync_channel(EVENT_CAPACITY);
    let mut clients = Clients::new(tx);
    let mut link = connect(&mut clients, &rx, false)?;
    let mut invalid = request.to_vec();
    invalid[4] = 3;
    link.client.write_all(&invalid)?;
    let Event::Rejected { client, rejection } = rx.recv_timeout(DEADLINE)? else {
        return Err("version did not reach coordinator".into());
    };
    assert_eq!(client, link.id);
    assert!(rejection.fatal);
    assert_eq!(rejection.code, Fault::UnsupportedVersion);
    assert!(
        link.writer
            .try_send(wire::error(rejection.header, rejection.code))
            .is_ok()
    );
    link.control.shutdown(Shutdown::Read)?;
    drop(link.writer);
    let mut reply = Vec::new();
    link.client.read_to_end(&mut reply)?;
    assert_eq!(&reply[..8], b"MFRT\x01\x03\x05\0");
    let payload: serde_json::Value = serde_json::from_slice(&reply[28..])?;
    assert_eq!(payload["code"], "unsupported_version");
    assert!(matches!(rx.recv_timeout(DEADLINE)?, Event::Written { client } if client == link.id));
    assert!(
        matches!(rx.recv_timeout(DEADLINE)?, Event::Disconnected { client } if client == link.id)
    );
    Ok(())
}

#[test]
fn blocked_writer_does_not_block_reads_peers_or_teardown() -> TestResult {
    let (tx, rx) = sync_channel(EVENT_CAPACITY);
    let mut clients = Clients::new(tx);
    let mut blocked = connect(&mut clients, &rx, true)?;
    let mut healthy = connect(&mut clients, &rx, false)?;
    let header = inspect(&mut blocked, &rx)?;
    for _ in 0..WRITER_CAPACITY {
        assert!(
            blocked
                .writer
                .try_send(wire::error(header, Fault::InvalidRequest))
                .is_ok()
        );
    }
    let header = inspect(&mut healthy, &rx)?;
    assert!(
        healthy
            .writer
            .try_send(wire::error(header, Fault::InvalidRequest))
            .is_ok()
    );
    assert!(
        matches!(rx.recv_timeout(DEADLINE)?, Event::Written { client } if client == healthy.id)
    );
    let mut bytes = [0; 8];
    healthy.client.read_exact(&mut bytes)?;
    assert_eq!(&bytes, b"MFRT\x01\x03\x05\0");
    blocked.control.shutdown(Shutdown::Both)?;
    assert!(
        matches!(rx.recv_timeout(DEADLINE)?, Event::Disconnected { client } if client == blocked.id)
    );
    drop(blocked);
    healthy.control.shutdown(Shutdown::Both)?;
    assert!(
        matches!(rx.recv_timeout(DEADLINE)?, Event::Disconnected { client } if client == healthy.id)
    );
    drop(healthy);
    drop(clients);
    // Both workers for both links must release their references, with no second disconnect.
    assert!(matches!(
        rx.recv_timeout(DEADLINE),
        Err(RecvTimeoutError::Disconnected)
    ));
    Ok(())
}
