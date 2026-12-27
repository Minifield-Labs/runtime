use minifield_engine_api::KernelCacheConfig;
use minifield_executor_core::session::PrefixSharing;
use rustix::{
    event::{PollFd, PollFlags, Timespec, poll},
    io::Errno,
    net::{SendFlags, send},
};
use signal_hook::{
    SigId,
    consts::signal::{SIGINT, SIGTERM},
    low_level::{pipe, unregister},
};
use std::{
    collections::{BTreeMap, HashSet},
    ffi::OsString,
    fs,
    io::{self, Read, Write},
    net::Shutdown,
    os::unix::{
        fs::{FileTypeExt, MetadataExt, PermissionsExt},
        net::{UnixListener, UnixStream},
    },
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, Ordering},
        mpsc::{Receiver, SyncSender, sync_channel},
    },
    thread,
    time::{Duration, Instant},
};

use crate::{
    api::{Config, Event, WRITER_CAPACITY},
    coordinator,
    wire::{self, Device, Fault, Frame, Rejection, Request},
};

#[cfg(test)]
mod tests;

const MAX_CONNECTIONS: usize = 64;
const EVENT_CAPACITY: usize = 64;
const WRITE_TIMEOUT: Duration = Duration::from_secs(30);

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, reason)
}

fn positive(value: &str) -> io::Result<u64> {
    value
        .parse::<u64>()
        .ok()
        .filter(|&n| n != 0 && value.bytes().all(|b| b.is_ascii_digit()))
        .ok_or_else(|| invalid("limits must be positive decimal integers in range"))
}

fn cache_directory(path: OsString) -> io::Result<PathBuf> {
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

fn parse_args(args: impl IntoIterator<Item = OsString>) -> io::Result<Config> {
    let mut socket = None;
    let mut limits = BTreeMap::new();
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
    validate_limits(&limits)?;
    Ok(Config {
        socket: socket.ok_or_else(|| invalid("missing --socket"))?,
        kernel_cache: Arc::new(kernel_cache),
        limits,
        max_sessions: max_sessions.ok_or_else(|| invalid("missing --max-sessions"))?,
        max_sessions_per_model: max_sessions_per_model
            .ok_or_else(|| invalid("missing --max-sessions-per-model"))?,
        prefix_sharing: prefix_sharing.unwrap_or_default(),
    })
}

fn validate_limits(limits: &BTreeMap<Device, u64>) -> io::Result<()> {
    if limits.is_empty() {
        return Err(invalid("at least one --memory-limit is required"));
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

struct SocketFile {
    path: PathBuf,
    dev: u64,
    ino: u64,
}

impl Drop for SocketFile {
    fn drop(&mut self) {
        if fs::symlink_metadata(&self.path).is_ok_and(|entry| {
            entry.file_type().is_socket() && entry.dev() == self.dev && entry.ino() == self.ino
        }) {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn bind(path: &Path) -> io::Result<(UnixListener, SocketFile)> {
    let parent = path
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if fs::metadata(parent)?.mode() & 0o077 != 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "socket directory must be private (mode 0700)",
        ));
    }
    // bind, not an existence check followed by unlink, claims the name atomically.
    let listener = UnixListener::bind(path)?;
    let entry = fs::symlink_metadata(path)?;
    if !entry.file_type().is_socket() {
        return Err(io::Error::other("bound socket was replaced"));
    }
    let file = SocketFile {
        path: path.to_owned(),
        dev: entry.dev(),
        ino: entry.ino(),
    };
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    Ok((listener, file))
}

struct Signal(SigId);

impl Drop for Signal {
    fn drop(&mut self) {
        unregister(self.0);
    }
}

pub(crate) fn run() -> io::Result<()> {
    let mut args = std::env::args_os().skip(1).peekable();
    if args.next_if(|arg| arg == "--clear-kernel-cache").is_some() {
        let (Some(path), None) = (args.next(), args.next()) else {
            return Err(invalid("expected --clear-kernel-cache DIR alone"));
        };
        return minifield_kernel_cache::clear(&cache_directory(path)?);
    }
    let config = parse_args(args)?;
    coordinator::check_config(&config)?;
    // Register before binding. Both handlers wake the same blocking accept
    // poll; unregistering them also closes its write end on any other exit.
    let (watch, wake) = UnixStream::pair()?;
    wake.set_nonblocking(true)?;
    let signals = [
        Signal(pipe::register(SIGINT, wake.try_clone()?)?),
        Signal(pipe::register(SIGTERM, wake)?),
    ];
    let (listener, _socket) = bind(&config.socket)?;
    listener.set_nonblocking(true)?;
    let (events, rx) = sync_channel(EVENT_CAPACITY);
    let mut clients = Clients::new(events.clone());
    thread::scope(|scope| {
        let _signals = signals;
        let _accept = thread::Builder::new()
            .name("accept".into())
            .spawn_scoped(scope, || clients.serve(&listener, &watch))?;
        // Even if announcing readiness fails, release blocked event producers
        // before waking and joining the acceptor, then dropping Clients.
        let inbox = rx;
        {
            let mut stdout = io::stdout().lock();
            writeln!(stdout, "ready")?;
            stdout.flush()?;
        }
        coordinator::run(config, inbox, events)
    })
}

struct Clients {
    events: SyncSender<Event>,
    workers: Vec<Workers>,
    last_id: u64,
}

impl Drop for Clients {
    fn drop(&mut self) {
        // Includes both registrations still queued and fatal replies already
        // removed from the coordinator. Wake every socket before any join.
        for workers in &self.workers {
            if let Some(link) = workers.link.upgrade() {
                link.shutdown();
            }
        }
    }
}

struct Workers {
    link: Weak<Connection>,
    threads: [Option<thread::JoinHandle<()>>; 2],
}

impl Drop for Workers {
    fn drop(&mut self) {
        for worker in self.threads.iter_mut().filter_map(Option::take) {
            let _ = worker.join();
        }
    }
}

impl Clients {
    fn new(events: SyncSender<Event>) -> Self {
        Self {
            events,
            workers: Vec::new(),
            last_id: 0,
        }
    }

    fn serve(&mut self, listener: &UnixListener, watch: &UnixStream) {
        let event = match self.listen(listener, watch) {
            Ok(()) => Event::Shutdown,
            Err(error) => Event::ListenerFailed(error),
        };
        let _ = self.events.send(event);
    }

    fn listen(&mut self, listener: &UnixListener, watch: &UnixStream) -> io::Result<()> {
        let mut fds = [
            PollFd::new(listener, PollFlags::IN),
            PollFd::new(watch, PollFlags::IN),
        ];
        loop {
            match poll(&mut fds, None) {
                Err(Errno::INTR) => continue,
                Err(error) => return Err(error.into()),
                Ok(_) if !fds[1].revents().is_empty() => return Ok(()),
                Ok(_) => {}
            }
            let stream = match listener.accept() {
                Ok((stream, _)) => stream,
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::Interrupted
                            | io::ErrorKind::ConnectionAborted
                            | io::ErrorKind::WouldBlock
                    ) =>
                {
                    continue;
                }
                Err(error) => return Err(error),
            };
            if let Err(error) = self.attach(stream) {
                let _ = writeln!(
                    io::stderr(),
                    "minifield-serve: connection setup failed: {}",
                    error.kind()
                );
            }
        }
    }

    fn attach(&mut self, stream: UnixStream) -> io::Result<()> {
        // Bound both live links and retained handles, including during churn.
        self.workers.retain(|workers| {
            workers
                .threads
                .iter()
                .flatten()
                .any(|worker| !worker.is_finished())
        });
        if self.workers.len() >= MAX_CONNECTIONS {
            return Ok(());
        }
        let client = self
            .last_id
            .checked_add(1)
            .ok_or_else(|| io::Error::other("client IDs exhausted"))?;
        self.last_id = client;
        // Darwin's send buffer wait checks O_NONBLOCK, not MSG_DONTWAIT.
        // Set it once for both halves and wait for readiness outside locks.
        stream.set_nonblocking(true)?;
        let (writer, frames) = sync_channel(WRITER_CAPACITY);
        self.events
            .send(Event::Connected {
                client,
                writer,
                stream: stream.try_clone()?,
            })
            .map_err(|_| io::Error::other("coordinator stopped"))?;
        let connection = Arc::new(Connection {
            client,
            stream,
            events: self.events.clone(),
            ids: Mutex::new(HashSet::new()),
            fatal_framing: AtomicBool::new(false),
            disconnected: AtomicBool::new(false),
        });
        let mut workers = Workers {
            link: Arc::downgrade(&connection),
            threads: [None, None],
        };
        let result = connection.spawn(frames, &mut workers);
        // A writer may have started even if spawning the reader failed.
        self.workers.push(workers);
        if result.is_err() {
            connection.disconnect();
        }
        result
    }
}

struct Connection {
    client: u64,
    stream: UnixStream,
    events: SyncSender<Event>,
    // Only requests in the bounded event queue, coordinator and writer pipeline.
    ids: Mutex<HashSet<u64>>,
    fatal_framing: AtomicBool,
    disconnected: AtomicBool,
}

impl Connection {
    fn spawn(self: &Arc<Self>, frames: Receiver<Frame>, workers: &mut Workers) -> io::Result<()> {
        let writer = Arc::clone(self);
        workers.threads[0] = Some(
            thread::Builder::new()
                .name("writer".into())
                .spawn(move || writer.write(frames))?,
        );
        let reader = Arc::clone(self);
        workers.threads[1] = Some(
            thread::Builder::new()
                .name("reader".into())
                .spawn(move || reader.read())?,
        );
        Ok(())
    }

    fn shutdown(&self) {
        // On Darwin SHUT_RDWR stops at an already closed read half without
        // sending EOF. In particular, fatal framing shuts down reads first.
        let _ = self.stream.shutdown(Shutdown::Write);
        let _ = self.stream.shutdown(Shutdown::Read);
    }

    fn disconnect(&self) {
        if !self.disconnected.swap(true, Ordering::Relaxed) {
            self.shutdown();
            let _ = self.events.send(Event::Disconnected {
                client: self.client,
            });
        }
    }

    fn read(&self) {
        let mut stream = self;
        let client = self.client;
        while let Ok(Some(item)) = wire::read(&mut stream) {
            let Ok(mut ids) = self.ids.lock() else {
                break;
            };
            let item = track_id(&mut ids, item);
            drop(ids);
            let (event, fatal) = match item {
                Ok(request) => (Event::Request { client, request }, false),
                Err(rejection) => (Event::Rejected { client, rejection }, rejection.fatal),
            };
            if fatal {
                self.fatal_framing.store(true, Ordering::Release);
            }
            if self.events.send(event).is_err() {
                break;
            }
            if fatal {
                // The coordinator will enqueue the final error and drop the sender.
                // Let the writer drain that FIFO before shutting down the socket.
                return;
            }
        }
        self.disconnect();
    }

    fn write_frame(&self, frame: &Frame) -> io::Result<()> {
        let mut writer = FrameWriter {
            link: self,
            terminal: None,
        };
        frame.write_header(&mut writer)?;
        writer.terminal = frame.terminal_id();
        writer.write_all(frame.payload())
    }

    fn write(&self, frames: Receiver<Frame>) {
        let stream = &self.stream;
        for frame in frames {
            if self.write_frame(&frame).is_err()
                || self
                    .events
                    .send(Event::Written {
                        client: self.client,
                    })
                    .is_err()
            {
                self.disconnect();
                return;
            }
        }
        // A fatal header leaves its body unread. On Linux, closing with queued
        // input can reset the peer instead of delivering EOF after our error.
        // Only after the final write, discard buffered bytes without waiting.
        if self.fatal_framing.load(Ordering::Acquire) {
            let _ = io::copy(&mut stream.take(wire::MAX_PAYLOAD as u64), &mut io::sink());
        }
        self.disconnect();
    }
}

impl Read for &Connection {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        loop {
            match (&self.stream).read(bytes) {
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    poll(&mut [PollFd::new(&self.stream, PollFlags::IN)], None)?;
                }
                result => return result,
            }
        }
    }
}

struct FrameWriter<'a> {
    link: &'a Connection,
    terminal: Option<u64>,
}

impl Write for FrameWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        // rustix does not expose the named NOSIGNAL flag on Darwin.
        let flags = SendFlags::from_bits_retain(libc::MSG_NOSIGNAL.cast_unsigned());
        let transmit = || send(&self.link.stream, bytes, flags);
        let mut blocked = None;
        loop {
            let result = if let Some(id) = self.terminal {
                // The peer can reuse the ID before Written reaches the host.
                // Serialize registration with only the nonblocking send that
                // publishes the terminal, never the readiness wait.
                let mut ids = self
                    .link
                    .ids
                    .lock()
                    .map_err(|_| io::Error::other("request tracking failed"))?;
                let result = transmit();
                if result == Ok(bytes.len()) {
                    ids.remove(&id);
                }
                result
            } else {
                transmit()
            };
            match result {
                Err(Errno::AGAIN) => {
                    wait_writable(&self.link.stream, *blocked.get_or_insert_with(Instant::now))?;
                }
                Err(Errno::INTR) => {}
                other => return other.map_err(Into::into),
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        (&self.link.stream).flush()
    }
}

fn wait_writable(stream: &UnixStream, since: Instant) -> io::Result<()> {
    let remaining = WRITE_TIMEOUT
        .checked_sub(since.elapsed())
        .ok_or(io::ErrorKind::TimedOut)?;
    let timeout = Timespec::try_from(remaining).map_err(|_| io::ErrorKind::InvalidInput)?;
    match poll(&mut [PollFd::new(stream, PollFlags::OUT)], Some(&timeout)) {
        Ok(0) => Err(io::ErrorKind::TimedOut.into()),
        Ok(_) | Err(Errno::INTR) => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn track_id(
    ids: &mut HashSet<u64>,
    item: Result<Request, Rejection>,
) -> Result<Request, Rejection> {
    let header = match &item {
        Ok(request) => request.header,
        Err(rejection) if rejection.fatal => return item,
        Err(rejection) => rejection.header,
    };
    // Recoverable errors also occupy their IDs. Zero is already rejected by the codec.
    if header.request_id == 0 || ids.insert(header.request_id) {
        return item;
    }
    Err(Rejection {
        header,
        code: Fault::InvalidRequest,
        fatal: true,
    })
}
