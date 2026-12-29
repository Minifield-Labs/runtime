//! Independent v1 client and generated dense sequence bundle shared by the Unix tests.

use serde::Serialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, DirBuilder},
    io::{Read, Write},
    os::unix::{fs::DirBuilderExt, net::UnixStream},
    path::{Path, PathBuf},
    process::{self, Child, Command, Stdio},
    sync::{
        atomic::{AtomicU32, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

pub mod fork;

pub type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

pub const LOAD: u8 = 1;
pub const UNLOAD: u8 = 2;
pub const INSPECT: u8 = 3;
pub const OPEN: u8 = 4;
pub const PREFILL: u8 = 5;
pub const GENERATE: u8 = 6;
pub const SNAPSHOT: u8 = 7;
pub const RESTORE: u8 = 8;
pub const CANCEL: u8 = 9;
pub const CLOSE: u8 = 10;
pub const CREDIT: u8 = 11;
pub const FORK: u8 = 12;
pub const OK: u16 = 1;
pub const CHUNK: u16 = 2;
pub const ERROR: u16 = 5;
pub const LIMIT: u32 = 16 << 20;
pub const WAIT: Duration = Duration::from_secs(30);

pub struct Directory(pub PathBuf);

impl Directory {
    pub fn new() -> Result<Self> {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        // Keep the entire socket name well below Darwin's 104-byte sun_path limit.
        let path = PathBuf::from(format!("/tmp/mfrt-{}-{id}", process::id()));
        DirBuilder::new().mode(0o700).create(&path)?;
        Ok(Self(path))
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub struct Process(pub Child);

impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

pub fn command(socket: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_minifield-serve"));
    cmd.arg("--socket")
        .arg(socket)
        .stdin(Stdio::null())
        .stdout(Stdio::piped());
    cmd
}

pub struct Server {
    process: Process,
    dir: Directory,
    timeout: Duration,
}

impl Process {
    pub fn start(
        socket: &Path,
        limits: &[(&str, u64)],
        total: usize,
        per_model: usize,
        sharing: Option<&str>,
        cache: Option<&Path>,
    ) -> Result<Self> {
        let mut cmd = command(socket);
        if let Some(policy) = sharing {
            cmd.arg("--prefix-sharing").arg(policy);
        }
        if let Some(path) = cache {
            cmd.arg("--kernel-cache").arg(path);
        }
        for (device, bytes) in limits {
            cmd.arg("--memory-limit").arg(format!("{device}={bytes}"));
        }
        cmd.arg("--max-sessions")
            .arg(total.to_string())
            .arg("--max-sessions-per-model")
            .arg(per_model.to_string());
        let mut process = Process(cmd.spawn()?);
        let mut pipe = process.0.stdout.take().ok_or("no readiness pipe")?;
        let (tx, rx) = mpsc::sync_channel(1);
        thread::spawn(move || {
            let mut ready = [0; 6];
            let _ = tx.send(pipe.read_exact(&mut ready).map(|()| ready));
        });
        assert_eq!(&rx.recv_timeout(WAIT)??, b"ready\n");
        Ok(process)
    }

    pub fn stop(&mut self, signal: &str) -> Result {
        let sent = Command::new("kill")
            .args(["-s", signal])
            .arg(self.0.id().to_string())
            .status()?;
        assert!(sent.success());
        let deadline = Instant::now() + WAIT;
        loop {
            if let Some(status) = self.0.try_wait()? {
                assert_eq!(status.code(), Some(0), "{signal}: {status}");
                return Ok(());
            }
            assert!(Instant::now() < deadline, "no exit on {signal}");
            thread::yield_now();
        }
    }
}

impl Server {
    pub fn start(limits: &[(&str, u64)], total: usize, per_model: usize) -> Result<Self> {
        Self::with_options(limits, total, per_model, None, None)
    }

    pub fn with_options(
        limits: &[(&str, u64)],
        total: usize,
        per_model: usize,
        sharing: Option<&str>,
        cache: Option<&Path>,
    ) -> Result<Self> {
        let dir = Directory::new()?;
        let process = Process::start(&dir.0.join("s"), limits, total, per_model, sharing, cache)?;
        // First real hardware use can include shader or kernel compilation.
        let timeout = if limits.iter().any(|&(device, _)| device != "cpu") {
            Duration::from_secs(120)
        } else {
            WAIT
        };
        Ok(Self {
            process,
            dir,
            timeout,
        })
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.dir.0.join(name)
    }

    pub fn connect(&self) -> Result<Client> {
        Client::connect(&self.path("s"), self.timeout)
    }

    pub fn terminate(mut self) -> Result {
        self.process.stop("TERM")?;
        assert!(!self.path("s").try_exists()?, "socket survived SIGTERM");
        Ok(())
    }
}

pub fn header(op: u8, request: u64, session: u64, len: u32) -> [u8; 28] {
    let mut raw = [0; 28];
    raw[..4].copy_from_slice(b"MFRT");
    raw[4] = 1;
    raw[5] = op;
    raw[8..16].copy_from_slice(&request.to_le_bytes());
    raw[16..24].copy_from_slice(&session.to_le_bytes());
    raw[24..].copy_from_slice(&len.to_le_bytes());
    raw
}

pub struct Frame {
    pub op: u8,
    pub flags: u16,
    pub id: u64,
    pub session: u64,
    pub body: Value,
}

impl Frame {
    #[track_caller]
    pub fn check(&self, op: u8, id: u64, session: u64, flags: u16) {
        assert_eq!(
            (self.op, self.id, self.session, self.flags),
            (op, id, session, flags),
            "response code: {}",
            self.body["code"]
        );
    }

    #[track_caller]
    pub fn ack(&self, op: u8, id: u64, session: u64) {
        self.check(op, id, session, OK);
        assert_eq!(self.body, json!({}));
    }

    #[track_caller]
    pub fn error(&self, op: u8, id: u64, session: u64, code: &str) {
        self.check(op, id, session, ERROR);
        assert_eq!(self.body["code"], code);
    }
}

#[derive(Serialize)]
pub struct Load<'a> {
    pub model_id: &'a str,
    pub path: &'a Path,
    pub device: &'a str,
}

#[derive(Clone, Copy)]
pub struct Stream {
    pub id: u64,
    pub session: u64,
    pub steps: usize,
}

pub struct Client {
    pub io: UnixStream,
    next: u64,
}

impl Client {
    pub fn snapshot(&mut self, session: u64) -> Result<u64> {
        let id = self.send(SNAPSHOT, session, &json!({}))?;
        let reply = self.read()?;
        reply.check(SNAPSHOT, id, session, OK);
        let snapshot = number(&reply.body["snapshot_id"])?;
        assert_ne!(snapshot, 0);
        Ok(snapshot)
    }

    pub fn restore(&mut self, session: u64, snapshot: u64) -> Result {
        self.ack(RESTORE, session, &json!({"snapshot_id":snapshot}))
    }

    pub fn generate(&mut self, session: u64, request: &Value) -> Result<Vec<Value>> {
        let id = self.send(GENERATE, session, request)?;
        let mut chunks = Vec::new();
        for _ in 0..=number(&request["credits"])? {
            let frame = self.read()?;
            if frame.flags == CHUNK {
                frame.check(GENERATE, id, session, CHUNK);
                chunks.push(frame.body);
            } else {
                frame.ack(GENERATE, id, session);
                return Ok(chunks);
            }
        }
        Err("generation exceeded its credit budget".into())
    }

    pub fn scores(&mut self, session: u64, steps: usize) -> Result<Vec<Vec<f32>>> {
        let chunks = self.generate(session, &advance("logits", u64::try_from(steps)?))?;
        assert_eq!(chunks.len(), steps);
        chunks.into_iter().map(logits).collect()
    }

    pub fn tokens(&mut self, session: u64, steps: usize) -> Result<Vec<u32>> {
        let chunks = self.generate(session, &advance("tokens", u64::try_from(steps)?))?;
        assert_eq!(chunks.len(), steps);
        chunks
            .into_iter()
            .map(|c| Ok(u32::try_from(number(&c["token"])?)?))
            .collect()
    }

    pub fn one_credit(&mut self, stream: Stream) -> Result<Vec<f32>> {
        logits(self.one_chunk(stream)?)
    }

    pub fn one_chunk(&mut self, stream: Stream) -> Result<Value> {
        let grant = self.send(
            CREDIT,
            0,
            &json!({"grants":[{"request_id":stream.id,"credits":1}]}),
        )?;
        let first = self.read()?;
        let second = self.read()?;
        let (control, chunk) = if first.id == grant {
            (first, second)
        } else {
            (second, first)
        };
        control.ack(CREDIT, grant, 0);
        chunk.check(GENERATE, stream.id, stream.session, CHUNK);
        self.inspect()?;
        Ok(chunk.body)
    }

    pub fn cancel(&mut self, stream: Stream) -> Result {
        let id = self.send(CANCEL, 0, &json!({"request_id":stream.id}))?;
        let first = self.read()?;
        let second = self.read()?;
        let (control, target) = if first.id == id {
            (first, second)
        } else {
            (second, first)
        };
        target.error(GENERATE, stream.id, stream.session, "cancelled");
        control.ack(CANCEL, id, 0);
        self.send_as(stream.id, CANCEL, 0, &json!({"request_id":stream.id}))?;
        self.read()?.error(CANCEL, stream.id, 0, "not_found");
        self.inspect()?;
        Ok(())
    }

    pub fn wait_active(&mut self, name: &str, expected: usize) -> Result {
        // There is no cross-client ordering before the reader reports EOF or a control.
        let deadline = Instant::now() + WAIT;
        loop {
            let report = self.inspect()?;
            if model(&report, name)?["active_sessions"] == expected {
                return Ok(());
            }
            assert!(
                Instant::now() < deadline,
                "session count never reached {expected}"
            );
        }
    }

    pub fn connect(socket: &Path, timeout: Duration) -> Result<Self> {
        let io = UnixStream::connect(socket)?;
        io.set_read_timeout(Some(timeout))?;
        io.set_write_timeout(Some(timeout))?;
        Ok(Self {
            io,
            next: 0x0102_0304_0506_0708,
        })
    }

    pub fn send(&mut self, op: u8, session: u64, body: &impl Serialize) -> Result<u64> {
        let id = self.next;
        self.next += 1;
        self.send_as(id, op, session, body)?;
        Ok(id)
    }

    pub fn send_as(&mut self, id: u64, op: u8, session: u64, body: &impl Serialize) -> Result {
        let data = serde_json::to_vec(body)?;
        let len = u32::try_from(data.len())?;
        assert!((2..=LIMIT).contains(&len));
        self.io.write_all(&header(op, id, session, len))?;
        self.io.write_all(&data)?;
        Ok(())
    }

    pub fn read(&mut self) -> Result<Frame> {
        let mut raw = [0; 28];
        self.io.read_exact(&mut raw)?;
        assert_eq!(&raw[..5], b"MFRT\x01");
        let len = u32::from_le_bytes(raw[24..].try_into()?);
        assert!((2..=LIMIT).contains(&len));
        let mut data = vec![0; usize::try_from(len)?];
        self.io.read_exact(&mut data)?;
        let body: Value = serde_json::from_slice(&data)?;
        assert!(body.is_object());
        Ok(Frame {
            op: raw[5],
            flags: u16::from_le_bytes(raw[6..8].try_into()?),
            id: u64::from_le_bytes(raw[8..16].try_into()?),
            session: u64::from_le_bytes(raw[16..24].try_into()?),
            body,
        })
    }

    pub fn ack(&mut self, op: u8, session: u64, body: &impl Serialize) -> Result {
        let id = self.send(op, session, body)?;
        self.read()?.ack(op, id, session);
        Ok(())
    }

    pub fn reject(&mut self, op: u8, session: u64, body: &impl Serialize, code: &str) -> Result {
        let id = self.send(op, session, body)?;
        self.read()?.error(op, id, session, code);
        Ok(())
    }

    pub fn inspect(&mut self) -> Result<Value> {
        let id = self.send(INSPECT, 0, &json!({}))?;
        let frame = self.read()?;
        frame.check(INSPECT, id, 0, OK);
        assert!(frame.body["models"].is_array() && frame.body["devices"].is_array());
        Ok(frame.body)
    }

    pub fn load(&mut self, model_id: &str, path: &Path, device: &str) -> Result {
        self.ack(
            LOAD,
            0,
            &Load {
                model_id,
                path,
                device,
            },
        )
    }

    pub fn unload(&mut self, model_id: &str) -> Result {
        #[derive(Serialize)]
        struct Unload<'a> {
            model_id: &'a str,
        }
        self.ack(UNLOAD, 0, &Unload { model_id })
    }

    pub fn open_with(&mut self, model_id: &str, limits: &Value) -> Result<u64> {
        #[derive(Serialize)]
        struct Open<'a> {
            model_id: &'a str,
            limits: &'a Value,
        }
        let id = self.send(OPEN, 0, &Open { model_id, limits })?;
        let frame = self.read()?;
        frame.ack(OPEN, id, frame.session);
        assert_ne!(frame.session, 0);
        Ok(frame.session)
    }

    pub fn fork(&mut self, parent: u64, snapshot: Option<u64>) -> Result<u64> {
        let body = match snapshot {
            Some(id) => json!({"snapshot_id":id}),
            None => json!({}),
        };
        let id = self.send(FORK, parent, &body)?;
        let frame = self.read()?;
        frame.ack(FORK, id, frame.session);
        assert_ne!(frame.session, 0);
        assert_ne!(frame.session, parent);
        Ok(frame.session)
    }

    pub fn open(&mut self, model_id: &str) -> Result<u64> {
        self.open_with(model_id, &json!({}))
    }

    pub fn prefill(&mut self, session: u64, input: &Value) -> Result {
        self.ack(PREFILL, session, input)
    }

    pub fn close(&mut self, session: u64) -> Result {
        self.ack(CLOSE, session, &json!({}))
    }

    pub fn park(&mut self, session: u64, steps: usize, tier: &str) -> Result<Stream> {
        let id = self.send(
            GENERATE,
            session,
            &json!({
                "output":"logits", "max_steps":steps, "priority":tier, "credits":0
            }),
        )?;
        Ok(Stream { id, session, steps })
    }

    /// One simultaneous readiness event. Count terminals separately from actual publications.
    pub fn release(&mut self, streams: &[Stream]) -> Result<Vec<(u64, Vec<f32>)>> {
        self.release_with(streams, logits)
    }

    pub fn release_with<T>(
        &mut self,
        streams: &[Stream],
        decode: impl Fn(Value) -> Result<T>,
    ) -> Result<Vec<(u64, T)>> {
        let grants: Vec<_> = streams
            .iter()
            .map(|s| json!({"request_id":s.id,"credits":s.steps}))
            .collect();
        let credit = self.send(CREDIT, 0, &json!({"grants":grants}))?;
        let mut acknowledged = false;
        let mut counts = vec![0; streams.len()];
        let mut done = vec![false; streams.len()];
        let steps: usize = streams.iter().map(|s| s.steps).sum();
        let mut chunks = Vec::with_capacity(steps);
        for _ in 0..1 + streams.len() + steps {
            let frame = self.read()?;
            if frame.id == credit {
                frame.ack(CREDIT, credit, 0);
                assert!(!acknowledged);
                acknowledged = true;
                continue;
            }
            let i = streams
                .iter()
                .position(|s| s.id == frame.id)
                .ok_or("unexpected stream")?;
            let stream = streams[i];
            assert!(!done[i], "data or second terminal after stream completed");
            if frame.flags == CHUNK {
                frame.check(GENERATE, stream.id, stream.session, CHUNK);
                counts[i] += 1;
                assert!(counts[i] <= stream.steps);
                chunks.push((stream.id, decode(frame.body)?));
            } else {
                frame.ack(GENERATE, stream.id, stream.session);
                assert_eq!(counts[i], stream.steps);
                done[i] = true;
            }
        }
        assert!(acknowledged && done.iter().all(|&v| v));
        self.inspect()?;
        Ok(chunks)
    }
}

pub fn advance(output: &str, steps: u64) -> Value {
    json!({"output":output,"max_steps":steps,"priority":"Live","credits":steps})
}

pub fn pcm(client: &mut Client, session: u64, request: &Value) -> Result<Vec<i16>> {
    let mut samples = Vec::new();
    for mut chunk in client.generate(session, request)? {
        assert_eq!(chunk["sample_rate"], 8000);
        let data: Vec<i16> = serde_json::from_value(chunk["pcm"].take())?;
        assert!(!data.is_empty());
        samples.extend(data);
    }
    assert!(!samples.is_empty());
    Ok(samples)
}

pub fn replay_pcm(client: &mut Client, path: &Path, backend: &str) -> Result<Vec<i16>> {
    let mut bundle = Bundle::new(true, false);
    bundle.config["codec"] = json!({
        "codebook_count":1,"codebook_size":4,"fsq_dim":2,"levels":[2,2],
        "frame_stack":1,"n_fft":8,"hop_length":2,"sample_rate":8000
    });
    bundle.tensor("codec.input_proj.weight", &[WIDTH, 2]);
    bundle.tensor("codec.output_proj.weight", &[10, WIDTH]);
    bundle.save(path)?;
    client.load("stream", path, backend)?;
    let session = client.open("stream")?;
    let rows: Vec<_> = (0..32_u32).map(|i| vec![i % 4]).collect();
    let batch = json!({"codes":&rows[..16]});
    let drain = json!({"output":"pcm","priority":"Live","credits":16});
    let finish = json!({"output":"pcm","priority":"Live","credits":1,"finish":true});

    client.prefill(session, &batch)?;
    let mut actual = pcm(client, session, &drain)?;
    let checkpoint = client.snapshot(session)?;
    client.prefill(session, &batch)?;
    let continuation = pcm(client, session, &drain)?;
    let tail = pcm(client, session, &finish)?;
    // The first hop starts inside the (FFT - hop) / 2 left trim. Later drains
    // emit full hops, and only the explicit finish releases the matching tail.
    assert_eq!(actual.len(), 29);
    assert_eq!(continuation.len(), 32);
    assert_eq!(tail.len(), 3);
    client.restore(session, checkpoint)?;
    client.prefill(session, &batch)?;
    assert_eq!(pcm(client, session, &drain)?, continuation);
    assert_eq!(pcm(client, session, &finish)?, tail);
    client.reject(GENERATE, session, &finish, "invalid_request")?;

    actual.extend(continuation);
    actual.extend(tail);
    client.close(session)?;
    client.unload("stream")?;
    Ok(actual)
}

pub fn logits(mut body: Value) -> Result<Vec<f32>> {
    let row: Vec<f32> = serde_json::from_value(body["logits"].take())?;
    assert_eq!(row.len(), VOCAB);
    assert!(row.iter().all(|score| score.is_finite()));
    assert!(row.iter().any(|score| (score - row[0]).abs() > 1e-5));
    Ok(row)
}

pub fn model<'a>(report: &'a Value, id: &str) -> Result<&'a Value> {
    report["models"]
        .as_array()
        .and_then(|models| models.iter().find(|m| m["model_id"] == id))
        .ok_or_else(|| "model missing from Inspect".into())
}

pub fn device<'a>(report: &'a Value, id: &str) -> Result<&'a Value> {
    report["devices"]
        .as_array()
        .and_then(|devices| devices.iter().find(|d| d["device"] == id))
        .ok_or_else(|| "device missing from Inspect".into())
}

pub fn number(value: &Value) -> Result<u64> {
    value
        .as_u64()
        .ok_or_else(|| "expected unsigned integer".into())
}

const SLOTS: usize = 16;

struct Branch {
    client: Client,
    session: u64,
    saved: u64,
}

#[derive(Debug, PartialEq)]
struct Continuation {
    logits: Vec<Vec<u32>>,
    tokens: Vec<u32>,
}

impl Branch {
    fn new(server: &Server, prompt: &Value) -> Result<Self> {
        let mut client = server.connect()?;
        let session = client.open("shared")?;
        client.prefill(session, prompt)?;
        let saved = client.snapshot(session)?;
        for _ in 1..64 {
            assert_ne!(client.snapshot(session)?, saved);
        }
        client.reject(SNAPSHOT, session, &json!({}), "resource_limit")?;
        Ok(Self {
            client,
            session,
            saved,
        })
    }

    fn continue_with(&mut self, token: usize) -> Result<Continuation> {
        let input = json!({"tokens":[token]});
        self.client.prefill(self.session, &input)?;
        let logits = self
            .client
            .scores(self.session, 2)?
            .into_iter()
            .map(|row| row.into_iter().map(f32::to_bits).collect())
            .collect();
        let tokens = self.client.tokens(self.session, 2)?;
        Ok(Continuation { logits, tokens })
    }
}

fn owned(client: &mut Client, backend: &str) -> Result<u64> {
    number(&device(&client.inspect()?, backend)?["resident_bytes"])
}

fn prefill_branches(
    server: &Server,
    monitor: &mut Client,
    backend: &str,
    shared: bool,
) -> Result<Vec<Branch>> {
    let ids: Vec<_> = (0..97).map(|i| i % VOCAB).collect();
    let prompt = json!({"tokens":ids});
    let baseline = owned(monitor, backend)?;
    let mut branches = Vec::with_capacity(SLOTS);
    let mut charge = 0;
    for i in 0..SLOTS {
        branches.push(Branch::new(server, &prompt)?);
        let bytes = owned(monitor, backend)?;
        if backend == "cpu" {
            if i == 0 {
                charge = bytes - baseline;
                // Full attention alone has at least 97 visible K/V rows.
                assert!(charge >= 97 * 2 * u64::try_from(WIDTH)? * 4);
            }
            let copies = if shared { 1 } else { u64::try_from(i + 1)? };
            assert_eq!(bytes, baseline + copies * charge);
        }
    }
    assert_eq!(
        model(&monitor.inspect()?, "shared")?["active_sessions"],
        SLOTS
    );
    monitor.reject(
        OPEN,
        0,
        &json!({"model_id":"shared","limits":{}}),
        "resource_limit",
    )?;
    Ok(branches)
}

fn run_branches(server: &Server, backend: &str, shared: bool) -> Result<Vec<Continuation>> {
    let path = server.path("hybrid");
    let mut bundle = Bundle::new(true, true);
    bundle.config["max_position_embeddings"] = json!(128);
    bundle.config["num_hidden_layers"] = json!(3);
    bundle.config["layer_types"] = json!(["conv", "sliding_attention", "full_attention"]);
    bundle.feed_forward("", 2, WIDTH);
    bundle.attention("", 2);
    bundle.save(&path)?;
    let mut monitor = server.connect()?;
    monitor.load("shared", &path, backend)?;
    assert_eq!(model(&monitor.inspect()?, "shared")?["device"], backend);
    let baseline = owned(&mut monitor, backend)?;
    let mut branches = prefill_branches(server, &mut monitor, backend, shared)?;
    let foreign = json!({"snapshot_id":branches[0].saved});
    let peer = &mut branches[1];
    peer.client
        .reject(RESTORE, peer.session, &foreign, "not_found")?;
    let mut controls = Vec::with_capacity(SLOTS);
    let mut before = owned(&mut monitor, backend)?;
    for (i, branch) in branches.iter_mut().enumerate() {
        controls.push(branch.continue_with(i)?);
        let after = owned(&mut monitor, backend)?;
        if backend == "cpu" {
            // Five writes fit the partial full-attention page and the wrapped
            // four-row sliding page. Allow convolution, logits and sample too.
            let max_delta = (32 + 4) * 2 * u64::try_from(WIDTH)? * 4 + 1024;
            assert!(after > before && after - before <= max_delta);
        }
        before = after;
    }
    assert!(
        controls
            .windows(2)
            .any(|pair| pair[0].logits != pair[1].logits)
    );

    // Lose the producing connection with an outstanding, credit-starved stream.
    let mut producer = branches.remove(0);
    let stream = producer.client.park(producer.session, 3, "Live")?;
    producer.client.one_credit(stream)?;
    producer.client.cancel(stream)?;
    producer.client.park(producer.session, 2, "Live")?;
    producer.client.inspect()?;
    drop(producer);
    monitor.wait_active("shared", SLOTS - 1)?;
    for (i, mut branch) in (1..SLOTS).zip(branches).rev() {
        branch
            .client
            .reject(RESTORE, branch.session, &foreign, "not_found")?;
        for _ in 0..2 {
            branch.client.restore(branch.session, branch.saved)?;
            assert_eq!(branch.continue_with(i)?, controls[i]);
        }
        branch.client.close(branch.session)?;
        branch
            .client
            .reject(SNAPSHOT, branch.session, &json!({}), "not_found")?;
    }
    monitor.wait_active("shared", 0)?;
    if backend == "cpu" {
        assert_eq!(owned(&mut monitor, backend)?, baseline);
    }
    monitor.unload("shared")?;
    assert_eq!(monitor.inspect()?["models"], json!([]));
    if backend == "cpu" {
        assert_eq!(owned(&mut monitor, backend)?, 0);
    }
    Ok(controls)
}

pub fn shared_socket(backend: &str) -> Result {
    let mut expected = None;
    for policy in [None, Some("isolated"), Some("resident")] {
        let server = Server::with_options(&[(backend, 512 << 20)], SLOTS, SLOTS, policy, None)?;
        let controls = run_branches(&server, backend, policy == Some("resident"))?;
        let samples = replay_pcm(&mut server.connect()?, &server.path("speech"), backend)?;
        if let Some(reference) = &expected {
            assert_eq!(&(controls, samples), reference);
        } else {
            expected = Some((controls, samples));
        }
        server.terminate()?;
    }
    Ok(())
}

pub const WIDTH: usize = 16;
pub const VOCAB: usize = 16;
pub const CONTEXT: u64 = 64;

pub struct Bundle {
    pub config: Value,
    pub tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
}

impl Bundle {
    pub fn new(hybrid: bool, tokens: bool) -> Self {
        Self::with_ffn(hybrid, tokens, WIDTH)
    }

    pub fn with_ffn(hybrid: bool, tokens: bool, intermediate: usize) -> Self {
        let mut bundle = Self {
            config: Value::Null,
            tensors: BTreeMap::new(),
        };
        bundle.config = bundle.tower("", hybrid, intermediate);
        if tokens {
            bundle.config["vocab_size"] = json!(VOCAB);
            bundle.config["tie_word_embeddings"] = json!(true);
            bundle.tensor("model.embed_tokens.weight", &[VOCAB, WIDTH]);
        }
        bundle
    }

    pub fn wide_attention() -> Self {
        let mut bundle = Self::with_ffn(false, true, 128);
        bundle.config["head_dim"] = json!(64);
        bundle.config["max_position_embeddings"] = json!(256);
        for (role, shape) in [
            ("q_proj", &[64, WIDTH][..]),
            ("k_proj", &[64, WIDTH]),
            ("v_proj", &[64, WIDTH]),
            ("out_proj", &[WIDTH, 64]),
            ("q_layernorm", &[64]),
            ("k_layernorm", &[64]),
        ] {
            let name = format!("model.layers.0.self_attn.{role}.weight");
            bundle.tensors.remove(&name);
            bundle.tensor(&name, shape);
        }
        bundle
    }

    pub fn tensor(&mut self, name: &str, shape: &[usize]) {
        // Different, reproducible dense coefficients for every role and row. Norms stay near one.
        let mut state = name
            .bytes()
            .fold(7_u32, |s, x| s.wrapping_mul(31).wrapping_add(u32::from(x)));
        let base = if name.ends_with("norm.weight") {
            1.0
        } else {
            0.0
        };
        let values = (0..shape.iter().product::<usize>())
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                base + (f32::from(state.to_be_bytes()[0]) - 127.5) / 1024.0
            })
            .collect();
        assert!(
            self.tensors
                .insert(name.to_owned(), (shape.to_vec(), values))
                .is_none()
        );
    }

    pub fn tower(&mut self, prefix: &str, hybrid: bool, intermediate: usize) -> Value {
        let mut config = json!({
            "hidden_size":WIDTH,"intermediate_size":intermediate,"block_auto_adjust_ff_dim":false,
            "layer_types":["full_attention"],"num_hidden_layers":1,
            "num_attention_heads":1,"num_key_value_heads":1,"head_dim":WIDTH,
            "norm_eps":1e-5,"rope_theta":10000.0,"max_position_embeddings":CONTEXT,
            "tie_word_embeddings":false,"vocab_size":0,"dtype":"float32"
        });
        self.tensor(&format!("{prefix}model.embedding_norm.weight"), &[WIDTH]);
        if hybrid {
            config["layer_types"] = json!(["conv", "sliding_attention"]);
            config["num_hidden_layers"] = json!(2);
            config["conv_width"] = json!(3);
            config["sliding_window"] = json!(4);
            let stem = format!("{prefix}model.layers.0.conv");
            self.tensor(&format!("{stem}.in_proj.weight"), &[3 * WIDTH, WIDTH]);
            self.tensor(&format!("{stem}.conv.weight"), &[WIDTH, 1, 3]);
            self.tensor(&format!("{stem}.out_proj.weight"), &[WIDTH, WIDTH]);
        }
        let last = usize::from(hybrid);
        for layer in 0..=last {
            self.feed_forward(prefix, layer, intermediate);
        }
        self.attention(prefix, last);
        config
    }

    fn feed_forward(&mut self, prefix: &str, layer: usize, intermediate: usize) {
        let stem = format!("{prefix}model.layers.{layer}");
        for role in ["operator_norm", "ffn_norm"] {
            self.tensor(&format!("{stem}.{role}.weight"), &[WIDTH]);
        }
        for (role, shape) in [
            ("w1", [intermediate, WIDTH]),
            ("w2", [WIDTH, intermediate]),
            ("w3", [intermediate, WIDTH]),
        ] {
            self.tensor(&format!("{stem}.feed_forward.{role}.weight"), &shape);
        }
    }

    fn attention(&mut self, prefix: &str, layer: usize) {
        let stem = format!("{prefix}model.layers.{layer}.self_attn");
        for role in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            self.tensor(&format!("{stem}.{role}.weight"), &[WIDTH, WIDTH]);
        }
        for role in ["q_layernorm", "k_layernorm"] {
            self.tensor(&format!("{stem}.{role}.weight"), &[WIDTH]);
        }
    }

    pub fn save(&self, path: &Path) -> Result {
        fs::create_dir(path)?;
        fs::write(path.join("config.json"), serde_json::to_vec(&self.config)?)?;
        let mut header = json!({});
        let mut data = Vec::new();
        for (name, (shape, values)) in &self.tensors {
            let start = data.len();
            data.extend(values.iter().copied().flat_map(f32::to_le_bytes));
            header[name] = json!({"dtype":"F32", "shape":shape, "data_offsets":[start,data.len()]});
        }
        let mut header = serde_json::to_vec(&header)?;
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut file = fs::File::create(path.join("model.safetensors"))?;
        file.write_all(&u64::try_from(header.len())?.to_le_bytes())?;
        file.write_all(&header)?;
        file.write_all(&data)?;
        Ok(())
    }
}
