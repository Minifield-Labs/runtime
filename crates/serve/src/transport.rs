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
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{Receiver, SyncSender, sync_channel},
    },
    thread,
    time::Duration,
};

use crate::{
    api::{Config, Event, WRITER_CAPACITY},
    coordinator,
    wire::{self, Device, Fault, Frame, Rejection, Request},
};

#[cfg(test)]
mod tests;

const MAX_CONNECTIONS: usize = 64;
const MAX_IDS: usize = 1_048_576;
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

fn parse_args(args: impl IntoIterator<Item = OsString>) -> io::Result<Config> {
    let mut socket = None;
    let mut limits = BTreeMap::new();
    let mut max_sessions = None;
    let mut max_sessions_per_model = None;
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
    if limits.is_empty() {
        return Err(invalid("at least one --memory-limit is required"));
    }
    for (device, &bytes) in &limits {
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
    Ok(Config {
        socket: socket.ok_or_else(|| invalid("missing --socket"))?,
        limits,
        max_sessions: max_sessions.ok_or_else(|| invalid("missing --max-sessions"))?,
        max_sessions_per_model: max_sessions_per_model
            .ok_or_else(|| invalid("missing --max-sessions-per-model"))?,
    })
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

pub(crate) fn run() -> io::Result<()> {
    let config = parse_args(std::env::args_os().skip(1))?;
    coordinator::check_config(&config)?;
    let (listener, _socket) = bind(&config.socket)?;
    let (events, rx) = sync_channel(EVENT_CAPACITY);
    let mut clients = Clients::new(events.clone());
    thread::Builder::new()
        .name("accept".into())
        .spawn(move || {
            if let Err(error) = clients.listen(&listener) {
                let _ = clients.events.send(Event::ListenerFailed(error));
            }
        })?;
    {
        let mut stdout = io::stdout().lock();
        writeln!(stdout, "ready")?;
        stdout.flush()?;
    }
    coordinator::run(config, rx, events)
}

struct Clients {
    events: SyncSender<Event>,
    active: Arc<AtomicUsize>,
    last_id: u64,
}

impl Clients {
    fn new(events: SyncSender<Event>) -> Self {
        Self {
            events,
            active: Arc::new(AtomicUsize::new(0)),
            last_id: 0,
        }
    }

    fn listen(&mut self, listener: &UnixListener) -> io::Result<()> {
        loop {
            let stream = match listener.accept() {
                Ok((stream, _)) => stream,
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::Interrupted | io::ErrorKind::ConnectionAborted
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
        // Only the acceptor increments this count. Excess connections close here,
        // before allocating a queue, starting workers or registering a client.
        if self.active.load(Ordering::Relaxed) >= MAX_CONNECTIONS {
            return Ok(());
        }
        let client = self
            .last_id
            .checked_add(1)
            .ok_or_else(|| io::Error::other("client IDs exhausted"))?;
        self.last_id = client;
        stream.set_write_timeout(Some(WRITE_TIMEOUT))?;
        let (writer, frames) = sync_channel(WRITER_CAPACITY);
        self.events
            .send(Event::Connected {
                client,
                writer,
                stream: stream.try_clone()?,
            })
            .map_err(|_| io::Error::other("coordinator stopped"))?;
        self.active.fetch_add(1, Ordering::Relaxed);
        let connection = Arc::new(Connection {
            client,
            stream,
            events: self.events.clone(),
            active: Arc::clone(&self.active),
            fatal_framing: AtomicBool::new(false),
            disconnected: AtomicBool::new(false),
        });
        if let Err(error) = connection.spawn(frames) {
            connection.disconnect();
            return Err(error);
        }
        Ok(())
    }
}

struct Connection {
    client: u64,
    stream: UnixStream,
    events: SyncSender<Event>,
    active: Arc<AtomicUsize>,
    fatal_framing: AtomicBool,
    disconnected: AtomicBool,
}

impl Drop for Connection {
    fn drop(&mut self) {
        // One slot per connection, held until *both* worker references are gone.
        self.active.fetch_sub(1, Ordering::Relaxed);
    }
}

impl Connection {
    fn spawn(self: &Arc<Self>, frames: Receiver<Frame>) -> io::Result<()> {
        let writer = Arc::clone(self);
        thread::Builder::new()
            .name("writer".into())
            .spawn(move || writer.write(frames))?;
        let reader = Arc::clone(self);
        thread::Builder::new()
            .name("reader".into())
            .spawn(move || reader.read())?;
        Ok(())
    }

    fn disconnect(&self) {
        if !self.disconnected.swap(true, Ordering::Relaxed) {
            let _ = self.stream.shutdown(Shutdown::Both);
            let _ = self.events.send(Event::Disconnected {
                client: self.client,
            });
        }
    }

    fn read(&self) {
        let mut ids = HashSet::new();
        let mut stream = &self.stream;
        let client = self.client;
        while let Ok(Some(item)) = wire::read(&mut stream) {
            if matches!(&item, Err(rejection) if rejection.fatal) {
                self.fatal_framing.store(true, Ordering::Release);
            }
            let (event, fatal) = match track_id(&mut ids, item) {
                Ok(request) => (Event::Request { client, request }, false),
                Err(rejection) => (Event::Rejected { client, rejection }, rejection.fatal),
            };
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

    fn write(&self, frames: Receiver<Frame>) {
        let mut stream = &self.stream;
        for frame in frames {
            if frame.write_to(&mut stream).is_err()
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
        if self.fatal_framing.load(Ordering::Acquire) && stream.set_nonblocking(true).is_ok() {
            let _ = io::copy(&mut stream.take(wire::MAX_PAYLOAD as u64), &mut io::sink());
        }
        self.disconnect();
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
    let code = if header.request_id == 0 {
        return item;
    } else if ids.len() == MAX_IDS {
        Fault::ResourceLimit
    } else if ids.insert(header.request_id) {
        return item;
    } else {
        Fault::InvalidRequest
    };
    Err(Rejection {
        header,
        code,
        fatal: true,
    })
}
