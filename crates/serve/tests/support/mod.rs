//! Shared fixtures and multi-session exercises for the Unix tests.

use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

mod bundle;
mod client;
pub mod fork;

pub use bundle::*;
pub use client::*;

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
        Self::spawn(cmd)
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

impl Client {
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

impl Bundle {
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
}
