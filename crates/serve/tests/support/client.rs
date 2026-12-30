//! Independent Unix client for both wire versions.

use serde::Serialize;
use serde_json::{Value, json};
use std::{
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

use super::bundle::VOCAB;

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

impl Process {
    pub fn spawn(mut cmd: Command) -> Result<Self> {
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
    pub version: u8,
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

    pub fn connect(socket: &Path, timeout: Duration) -> Result<Self> {
        let io = UnixStream::connect(socket)?;
        io.set_read_timeout(Some(timeout))?;
        io.set_write_timeout(Some(timeout))?;
        Ok(Self {
            io,
            version: 1,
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
        let mut raw = header(op, id, session, len);
        raw[4] = self.version;
        self.io.write_all(&raw)?;
        self.io.write_all(&data)?;
        Ok(())
    }

    pub fn read(&mut self) -> Result<Frame> {
        let mut raw = [0; 28];
        self.io.read_exact(&mut raw)?;
        assert_eq!(&raw[..4], b"MFRT");
        assert_eq!(raw[4], self.version);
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
}

pub fn advance(output: &str, steps: u64) -> Value {
    json!({"output":output,"max_steps":steps,"priority":"Live","credits":steps})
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
