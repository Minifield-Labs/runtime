//! Completed public-API snapshot, independent-session and steady decode workloads.

#[path = "snapshot_bench/fixture.rs"]
mod fixture;

use fixture::{CONTEXT, Fixture};
use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{
    CompletionPoll, EncoderOps, InferenceCompletion, ResourceLimits, ResourceReport, TokenChunk,
    TokenExecutor,
};
use minifield_executor_core::{
    InferenceWork, SequenceExecutor, SequencePrefix,
    session::{
        GenerateParams, InputChunk, OutputChunk, OutputKind, ResidentModel, Sampling, Session,
        SessionLimits, SessionStep,
    },
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    hint::black_box,
    time::{Duration, Instant},
};

type Result<T, E = Box<dyn std::error::Error>> = std::result::Result<T, E>;
type Counts = BTreeMap<&'static str, u64>;
const CLONE_BATCHES: u32 = 256;

struct Options {
    backend: String,
    workload: String,
    sharing: Option<String>,
    prefix: u32,
    slots: usize,
    steps: u32,
    warmups: usize,
    cycles: usize,
}

impl Options {
    fn parse<'a>(mut args: impl Iterator<Item = &'a str>) -> Result<Self> {
        let mut opts = Self {
            backend: "cpu".into(),
            workload: "branches".into(),
            sharing: None,
            prefix: 97,
            slots: 64,
            steps: 32,
            warmups: 2,
            cycles: 7,
        };
        let mut seen = HashSet::new();
        while let Some(key) = args.next() {
            if !seen.insert(key) {
                return Err(format!("duplicate {key}").into());
            }
            let arg = args.next().ok_or("missing option value")?;
            match key {
                "--backend" if matches!(arg, "cpu" | "metal" | "cuda:0" | "wgpu") => {
                    opts.backend = arg.into();
                }
                "--workload" if matches!(arg, "branches" | "sessions" | "decode") => {
                    opts.workload = arg.into();
                }
                "--prefix-sharing" if matches!(arg, "isolated" | "resident") => {
                    opts.sharing = Some(arg.into());
                }
                "--slots" => opts.slots = arg.parse()?,
                "--steps" => opts.steps = arg.parse()?,
                "--prefix" => opts.prefix = arg.parse()?,
                "--warmups" => opts.warmups = arg.parse()?,
                "--cycles" => opts.cycles = arg.parse()?,
                _ => return Err(format!("invalid option: {key} {arg}").into()),
            }
        }
        if opts.workload == "decode" {
            if !seen.contains("--prefix") {
                opts.prefix = 4096;
            }
            if seen.contains("--slots")
                || opts.sharing.is_some()
                || !(1..=4096).contains(&opts.prefix)
                || !(1..=64).contains(&opts.steps)
                || opts.cycles == 0
            {
                return Err("decode requires 1..4096 prefix tokens, 1..64 steps, positive cycles and no slots or sharing policy".into());
            }
            opts.slots = 1;
        } else if seen.contains("--steps")
            || !(2..=64).contains(&opts.slots)
            || opts.prefix == 0
            || u64::from(opts.prefix) + 2 > CONTEXT
            || opts.cycles == 0
            || (opts.workload != "sessions" && opts.sharing.is_some())
        {
            return Err("expected 2..64 slots, a nonempty prefix with space for two steps, positive cycles, sharing only for sessions and --steps only for decode".into());
        }
        Ok(opts)
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let report = run(&Options::parse(args.iter().map(String::as_str))?)?;
    println!("{report}");
    Ok(())
}

fn run(options: &Options) -> Result<Value> {
    let started = Instant::now();
    let limits = ResourceLimits {
        max_allocation_bytes: 1 << 30,
        max_total_bytes: 8 << 30,
        max_pending_operations: 4096,
    };
    match options.backend.as_str() {
        "cpu" => benchmark(
            options,
            started,
            CpuBackend::new(91, limits),
            json!({"implementation":"cpu_reference","api":"cpu","device":std::env::consts::ARCH,"driver":"rust-cpu-reference"}),
            |_| Counts::new(),
        ),
        #[cfg(all(feature = "metal", target_os = "macos"))]
        "metal" => {
            let backend = minifield_backend_metal::MetalBackend::new(91, limits)?;
            let info = backend.device_info();
            let identity = json!({"implementation":"native_metal","api":info.api,"device":info.name,
                "driver":"objc2-metal=0.3.2;reported_driver=unavailable","registry_id":format!("{:#x}",info.registry_id)});
            benchmark(
                options,
                started,
                backend,
                identity,
                minifield_backend_metal::MetalBackend::dispatch_counts,
            )
        }
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        "cuda:0" => {
            let backend = minifield_backend_cuda::CudaBackend::new(91, limits)?;
            let info = backend.device_info();
            let identity = json!({"implementation":"native_cuda","api":info.api,"device":info.name,
                "driver":info.driver_version,"ordinal":info.ordinal,"sm":format!("{}{}",info.compute_major,info.compute_minor)});
            benchmark(
                options,
                started,
                backend,
                identity,
                minifield_backend_cuda::CudaBackend::dispatch_counts,
            )
        }
        #[cfg(feature = "wgpu")]
        "wgpu" => {
            let backend = minifield_backend_wgpu::WgpuBackend::new_with_options(
                91,
                limits,
                minifield_backend_wgpu::WgpuOptions::default(),
            )?;
            let info = backend.adapter_info();
            if format!("{:?}", info.backend) != "Metal"
                || format!("{:?}", info.device_type) == "Cpu"
            {
                return Err("WGPU requires a hardware Metal adapter".into());
            }
            let identity = json!({"implementation":"wgpu_metal","api":"metal","device":info.name,
                "driver":format!("wgpu=30.0.1;reported_driver={};reported_info={}",info.driver,info.driver_info)});
            benchmark(
                options,
                started,
                backend,
                identity,
                minifield_backend_wgpu::WgpuBackend::dispatch_counts,
            )
        }
        _ => Err("requested backend not compiled for this platform".into()),
    }
}

fn poll<T>(mut step: impl FnMut() -> CompletionPoll<T>) -> Result<T> {
    let started = Instant::now();
    loop {
        match step() {
            CompletionPoll::Ready(result) => return Ok(result?),
            CompletionPoll::Pending if started.elapsed() < Duration::from_secs(120) => {
                std::thread::yield_now();
            }
            CompletionPoll::Pending => return Err("completion timed out".into()),
        }
    }
}

fn complete<C: InferenceCompletion>(mut task: C) -> Result<C::Output> {
    poll(|| task.poll_step())
}

fn check_dispatch(backend: &str, n: u64, split: u64, counts: &Counts) -> Result<()> {
    let require = |kernel: &str, expected: u64| -> Result<()> {
        if counts.get(kernel) != Some(&expected) {
            return Err(
                format!("expected {expected} launches of {kernel}, observed {counts:?}").into(),
            );
        }
        Ok(())
    };
    match backend {
        "cpu" => Ok(()),
        "metal" => {
            require("attention_flash_simd", 2 * n)?;
            require("causal_conv_step", n)
        }
        "cuda:0" => {
            if split != 0 {
                require("attention_flash_splitk", split)?;
                require("attention_flash_reduce", split)?;
            }
            require("attention_flash_warp", 2 * n - split)?;
            require("causal_conv_fused", n)
        }
        "wgpu" => {
            require("gqa", 2 * n)?;
            require("conv_step", n)
        }
        _ => Err("unknown device".into()),
    }
}

struct Reading {
    work: InferenceWork,
    counts: Counts,
    bytes: ResourceReport,
    peak: u64,
}

struct Cycle<'a, B: EncoderOps> {
    opts: &'a Options,
    counts: fn(&B) -> Counts,
    phases: BTreeMap<&'static str, Value>,
}

impl<B: EncoderOps> Cycle<'_, B> {
    fn read(&self, exec: &SequenceExecutor<B>) -> Result<Reading> {
        exec.inspect_backend(|backend| -> Result<_> {
            Ok(Reading {
                work: exec.inference_work(),
                counts: (self.counts)(backend),
                bytes: backend.resource_report(),
                peak: backend.peak_accounted_bytes()?,
            })
        })?
    }

    fn measure<T>(
        &mut self,
        name: &'static str,
        exec: &mut SequenceExecutor<B>,
        action: impl FnOnce(&mut SequenceExecutor<B>) -> Result<T>,
    ) -> Result<T> {
        let before = self.read(exec)?;
        let start = Instant::now();
        let output = action(exec)?;
        let elapsed = start.elapsed();
        self.record(name, before, self.read(exec)?, elapsed)?;
        Ok(output)
    }

    fn record(
        &mut self,
        name: &'static str,
        before: Reading,
        after: Reading,
        elapsed: Duration,
    ) -> Result<()> {
        let mut counts = after.counts;
        for (key, old) in before.counts {
            let count = counts.get_mut(key).ok_or("dispatch counter disappeared")?;
            *count = count.checked_sub(old).ok_or("dispatch counter decreased")?;
        }
        counts.retain(|_, count| *count != 0);
        let passes = after
            .work
            .forward_passes
            .checked_sub(before.work.forward_passes)
            .ok_or("work decreased")?;
        let positions = after
            .work
            .token_positions_processed
            .checked_sub(before.work.token_positions_processed)
            .ok_or("positions decreased")?;
        let bytes = after.bytes;
        let delta = i64::try_from(bytes.cache_bytes)? - i64::try_from(before.bytes.cache_bytes)?;
        let decoding = self.opts.workload == "decode" && name == "advance";
        let n = if decoding {
            u64::from(self.opts.steps)
        } else {
            u64::try_from(self.opts.slots)?
        };
        match name {
            "prefill" => {
                if positions != u64::from(self.opts.prefix) || passes == 0 {
                    return Err("missing producing prefill".into());
                }
                if self.opts.backend == "wgpu"
                    && self.opts.prefix > 1
                    && !counts.contains_key("gqa_batch")
                {
                    return Err("missing batched prefill dispatch".into());
                }
            }
            "write" | "replay" | "advance" | "replay_advance" => {
                if passes != n || positions != n {
                    return Err(format!(
                        "incomplete {name} work: {passes} passes, {positions} positions"
                    )
                    .into());
                }
                // Only sequential decode can cross the CUDA split-K boundary in a batch.
                let split = if decoding {
                    n.saturating_sub(255_u64.saturating_sub(u64::from(self.opts.prefix)))
                } else if self.opts.prefix + u32::from(name.ends_with("advance")) >= 255 {
                    n
                } else {
                    0
                };
                check_dispatch(&self.opts.backend, n, split, &counts)?;
            }
            // A pre-sharing runtime may launch copy kernels for a deep fork.
            "snapshot" | "clone" | "restore" | "fork"
                if passes != 0
                    || positions != 0
                    || (!counts.is_empty() && (name != "fork" || delta == 0)) =>
            {
                return Err(format!("unexpected inference during {name}").into());
            }
            "restore" if delta > 0 => return Err("restore allocated cache".into()),
            "released" if self.phases["snapshot"]["cache_bytes"] != bytes.cache_bytes => {
                return Err("released tails did not return to retained base".into());
            }
            "closed"
                if bytes.cache_bytes != 0
                    || bytes.staged_branch_bytes != 0
                    || bytes.pending_operation_bytes != 0
                    || bytes.pending_operations != 0 =>
            {
                return Err(format!("unreleased storage: {bytes:?}").into());
            }
            _ => {}
        }
        let operations = match name {
            "clone" => n * u64::from(CLONE_BATCHES),
            "prefill" | "closed" | "released" | "drop" => 1,
            "snapshot" if self.opts.workload == "branches" => 1,
            "duplicates" => n - 1,
            _ => n,
        };
        let seconds = elapsed.as_secs_f64();
        self.phases.insert(name, json!({
            "seconds":seconds,"operations":operations,"ns_per_operation":seconds*1e9/f64::from(u32::try_from(operations)?),
            "forward_passes":passes,"token_positions_processed":positions,"dispatch_counts":counts,
            "cache_bytes":bytes.cache_bytes,"cache_delta_bytes":delta,"resident_weight_bytes":bytes.resident_weight_bytes,
            "scratch_bytes":bytes.scratch_bytes,"staged_branch_bytes":bytes.staged_branch_bytes,
            "pending_operation_bytes":bytes.pending_operation_bytes,"pending_operations":bytes.pending_operations,
            "accounted_bytes":bytes.total_owned_bytes()?,"peak_accounted_bytes":after.peak,
        }));
        Ok(())
    }
}

fn check_scores(scores: &[f32]) -> Result<()> {
    if !scores.iter().all(|v| v.is_finite())
        || scores.iter().all(|v| v.to_bits() == scores[0].to_bits())
    {
        return Err("nonfinite or constant logits".into());
    }
    Ok(())
}

#[derive(PartialEq)]
struct Output {
    bits: Vec<u32>,
    sample: u32,
    position: u64,
}

fn outputs(control: &[Output], replay: &[Output]) -> Result<Value> {
    if control != replay || control.windows(2).any(|pair| pair[0].bits == pair[1].bits) {
        return Err("replay mismatch or indistinguishable sibling logits".into());
    }
    let mut hash = Sha256::new();
    for row in control {
        for bits in &row.bits {
            hash.update(bits.to_le_bytes());
        }
    }
    Ok(
        json!({"score_bits_sha256":format!("{:x}",hash.finalize()),"position":control[0].position,
        "samples":control.iter().map(|row| row.sample).collect::<Vec<_>>()}),
    )
}

fn branch_outputs<B: EncoderOps>(
    exec: &mut SequenceExecutor<B>,
    fixture: &Fixture<B>,
    children: &[SequencePrefix<B>],
) -> Result<Vec<Output>> {
    let mut rows = Vec::with_capacity(children.len());
    for (child, &tail) in children.iter().zip(&fixture.tails) {
        let history = exec.prefix_tokens(child)?;
        if history.split_last() != Some((&tail, fixture.prompt.as_slice()))
            || child.logical_length() != u64::try_from(history.len())?
        {
            return Err("incorrect token history or absolute position".into());
        }
        let scores = complete(exec.next_logits(child)?)?;
        check_scores(&scores)?;
        rows.push(Output {
            bits: scores.into_iter().map(f32::to_bits).collect(),
            sample: exec.sampled_token(child)?.ok_or("missing sample")?,
            position: child.logical_length(),
        });
    }
    Ok(rows)
}

fn branches<B: EncoderOps>(
    cycle: &mut Cycle<B>,
    exec: &mut SequenceExecutor<B>,
    fixture: &Fixture<B>,
) -> Result<Value> {
    let n = cycle.opts.slots;
    let base = cycle.measure("prefill", exec, |e| {
        complete(e.prefill(TokenChunk::all(&fixture.prompt))?)
    })?;
    let saved = cycle.measure("snapshot", exec, |e| Ok(e.snapshot_state(&base)?))?;
    let mut holders = Vec::with_capacity(n);
    let before = cycle.read(exec)?;
    let mut elapsed = Duration::ZERO;
    for _ in 0..CLONE_BATCHES {
        holders.clear();
        let start = Instant::now();
        holders.extend((0..n).map(|_| black_box(&saved).clone()));
        black_box(&holders);
        elapsed += start.elapsed();
    }
    cycle.record("clone", before, cycle.read(exec)?, elapsed)?;
    holders.clear();
    cycle.measure("fork", exec, |e| {
        for _ in 0..n {
            holders.push(complete(e.fork(&saved)?)?);
        }
        Ok(())
    })?;
    let mut children = Vec::with_capacity(n);
    let mut apply = |phase,
                     parents: &[SequencePrefix<B>],
                     cycle: &mut Cycle<B>,
                     exec: &mut SequenceExecutor<B>| {
        cycle.measure(phase, exec, |e| {
            for (parent, token) in parents.iter().zip(&fixture.tails) {
                children.push(complete(e.append_known(
                    parent,
                    TokenChunk::all(std::slice::from_ref(token)),
                )?)?);
            }
            Ok(())
        })?;
        let rows = branch_outputs(exec, fixture, &children)?;
        children.clear();
        Ok::<_, Box<dyn std::error::Error>>(rows)
    };
    let control = apply("write", &holders, cycle, exec)?;
    cycle.measure("drop", exec, |e| {
        holders.clear();
        Ok(e.poll_retired()?)
    })?;
    cycle.measure("restore", exec, |e| {
        for _ in 0..n {
            holders.push(e.restore_state(&saved)?);
        }
        Ok(())
    })?;
    let replay = apply("replay", &holders, cycle, exec)?;
    cycle.measure("released", exec, |e| {
        drop(holders);
        Ok(e.poll_retired()?)
    })?;
    if exec.prefix_tokens(&base)? != fixture.prompt || exec.prefix_tokens(&saved)? != fixture.prompt
    {
        return Err("base mutated by a sibling".into());
    }
    cycle.measure("closed", exec, |e| {
        drop((base, saved));
        Ok(e.poll_retired()?)
    })?;
    Ok(json!({"outputs":outputs(&control,&replay)?}))
}

fn open<B: EncoderOps>(model: &ResidentModel<B>, policy: Option<&str>) -> Result<Session<B>> {
    let limits = SessionLimits {
        max_tokens: model.capabilities().max_tokens,
    };
    if let Some(policy) = policy {
        use minifield_executor_core::session::PrefixSharing;
        let sharing = match policy {
            "isolated" => PrefixSharing::Isolated,
            "resident" => PrefixSharing::Resident,
            _ => return Err("invalid prefix sharing policy".into()),
        };
        return Ok(model.open_with_prefix_sharing(limits, sharing)?);
    }
    Ok(model.open(limits)?)
}

fn prefill<B: EncoderOps>(session: &mut Session<B>, ids: Vec<u32>) -> Result<()> {
    session.prefill(InputChunk::Tokens(ids))?;
    if poll(|| session.poll())? != SessionStep::Prefilled {
        return Err("missing prefill terminal".into());
    }
    Ok(())
}

fn generate<B: EncoderOps>(
    session: &mut Session<B>,
    output: OutputKind,
    advance: bool,
) -> Result<OutputChunk> {
    session.generate(GenerateParams {
        output,
        advance,
        max_steps: Some(1),
        finish: false,
        sampling: Sampling::default(),
    })?;
    let SessionStep::Generated {
        chunk: Some(row),
        done: true,
    } = poll(|| session.poll())?
    else {
        return Err("missing generation terminal".into());
    };
    Ok(row)
}

fn session_tails<B: EncoderOps>(
    cycle: &mut Cycle<B>,
    exec: &mut SequenceExecutor<B>,
    slots: &mut [Session<B>],
    tails: &[u32],
    replay: bool,
) -> Result<Vec<Output>> {
    let inputs: Vec<_> = tails.iter().map(|&id| vec![id]).collect();
    cycle.measure(if replay { "replay" } else { "write" }, exec, |_| {
        for (session, ids) in slots.iter_mut().zip(inputs) {
            prefill(session, ids)?;
        }
        Ok(())
    })?;
    let mut rows = Vec::with_capacity(slots.len());
    for session in &mut *slots {
        let OutputChunk::Logits(scores) = generate(session, OutputKind::Logits, false)? else {
            return Err("missing stepped scores".into());
        };
        check_scores(&scores)?;
        rows.push(scores);
    }
    let mut ids = Vec::with_capacity(slots.len());
    cycle.measure(
        if replay { "replay_advance" } else { "advance" },
        exec,
        |_| {
            for session in &mut *slots {
                let OutputChunk::Token(id) = generate(session, OutputKind::Tokens, true)? else {
                    return Err("missing advancing token".into());
                };
                ids.push(id);
            }
            Ok(())
        },
    )?;
    let mut result = Vec::with_capacity(slots.len());
    for ((session, scores), sample) in slots.iter().zip(rows).zip(ids) {
        if session.position() != u64::from(cycle.opts.prefix) + 2 {
            return Err("incorrect advanced position".into());
        }
        result.push(Output {
            bits: scores.into_iter().map(f32::to_bits).collect(),
            sample,
            position: session.position(),
        });
    }
    Ok(result)
}

fn sessions<B: EncoderOps>(
    cycle: &mut Cycle<B>,
    exec: &mut SequenceExecutor<B>,
    fixture: &Fixture<B>,
) -> Result<Value> {
    let opts = cycle.opts;
    let mut slots = (0..opts.slots)
        .map(|_| open(&fixture.model, opts.sharing.as_deref()))
        .collect::<Result<Vec<_>>>()?;
    let ids = fixture.prompt.clone();
    cycle.measure("prefill", exec, |_| prefill(&mut slots[0], ids))?;
    let before = cycle.read(exec)?;
    let mut hits = 0;
    let mut elapsed = Duration::ZERO;
    for slot in &mut slots[1..] {
        let ids = fixture.prompt.clone();
        let work = slot.inference_work();
        let started = Instant::now();
        prefill(slot, ids)?;
        elapsed += started.elapsed();
        let now = slot.inference_work();
        if work == now {
            hits += 1;
        } else if now.forward_passes <= work.forward_passes
            || now
                .token_positions_processed
                .checked_sub(work.token_positions_processed)
                != Some(u64::from(opts.prefix))
        {
            return Err("incomplete duplicate prefill".into());
        }
    }
    cycle.record("duplicates", before, cycle.read(exec)?, elapsed)?;
    let duplicates = &cycle.phases["duplicates"];
    if opts.sharing.as_deref() == Some("resident") {
        if hits != opts.slots - 1
            || duplicates["cache_delta_bytes"] != 0
            || duplicates["dispatch_counts"] != json!({})
        {
            return Err("resident prefills did not share the producing publication".into());
        }
    } else if hits != 0
        || duplicates["cache_delta_bytes"]
            .as_i64()
            .is_none_or(|v| v <= 0)
    {
        return Err("isolated prefills did not execute independently".into());
    }
    if slots.iter().any(|s| s.position() != u64::from(opts.prefix)) {
        return Err("prefill position mismatch".into());
    }
    let mut snapshots = Vec::with_capacity(opts.slots);
    cycle.measure("snapshot", exec, |_| {
        for slot in &mut slots {
            snapshots.push(slot.snapshot()?);
        }
        Ok(())
    })?;
    let restore = |slots: &mut [Session<B>], e: &SequenceExecutor<B>| -> Result<()> {
        for (slot, &id) in slots.iter_mut().zip(&snapshots) {
            slot.restore(id)?;
            if slot.position() != u64::from(opts.prefix) {
                return Err("restore position mismatch".into());
            }
        }
        Ok(e.poll_retired()?)
    };
    let control = session_tails(cycle, exec, &mut slots, &fixture.tails, false)?;
    cycle.measure("restore", exec, |e| restore(&mut slots, e))?;
    let replay = session_tails(cycle, exec, &mut slots, &fixture.tails, true)?;
    cycle.measure("released", exec, |e| restore(&mut slots, e))?;
    cycle.measure("closed", exec, |e| {
        for slot in slots {
            slot.close()?;
        }
        Ok(e.poll_retired()?)
    })?;
    Ok(json!({"hits":hits,"misses":opts.slots-hits,"outputs":outputs(&control,&replay)?}))
}

fn decode<B: EncoderOps>(
    cycle: &mut Cycle<B>,
    exec: &mut SequenceExecutor<B>,
    session: &mut Session<B>,
    saved: minifield_executor_core::session::SnapshotId,
) -> Result<Value> {
    cycle.measure("restore", exec, |e| {
        session.restore(saved)?;
        Ok(e.poll_retired()?)
    })?;
    let prefix = u64::from(cycle.opts.prefix);
    if session.position() != prefix {
        return Err("incorrect starting position".into());
    }
    let steps = usize::try_from(cycle.opts.steps)?;
    let mut samples = Vec::with_capacity(steps);
    let mut scores = Vec::with_capacity(steps + 1);
    let before = cycle.read(exec)?;
    let mut elapsed = Duration::ZERO;
    for step in 0..=steps {
        // Read the committed scores outside timing, including the final append's result.
        let OutputChunk::Logits(row) = generate(session, OutputKind::Logits, false)? else {
            return Err("missing decode scores".into());
        };
        check_scores(&row)?;
        scores.push(row);
        if step == steps {
            break;
        }
        let start = Instant::now();
        let chunk = generate(session, OutputKind::Tokens, true)?;
        elapsed += start.elapsed();
        let OutputChunk::Token(id) = chunk else {
            return Err("missing decode token".into());
        };
        samples.push(id);
        if session.position() != prefix + u64::try_from(samples.len())? {
            return Err("incorrect decode position".into());
        }
    }
    cycle.record("advance", before, cycle.read(exec)?, elapsed)?;
    let mut hash = Sha256::new();
    for score in scores.iter().flatten() {
        hash.update(score.to_le_bytes());
    }
    Ok(
        json!({"outputs":{"score_bits_sha256":format!("{:x}", hash.finalize()),
        "scores":scores,"samples":samples,"position":session.position()}}),
    )
}

fn summary(cycles: &[Value]) -> Result<Value> {
    let mut summary = serde_json::Map::new();
    for name in cycles[0]["phases"]
        .as_object()
        .ok_or("missing phases")?
        .keys()
    {
        let mut samples = cycles
            .iter()
            .map(|cycle| {
                cycle["phases"][name]["ns_per_operation"]
                    .as_f64()
                    .ok_or("missing time")
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        samples.sort_by(f64::total_cmp);
        let n = samples.len();
        let median = f64::midpoint(samples[(n - 1) / 2], samples[n / 2]);
        summary.insert(
            name.clone(),
            json!({"median_ns":median,"min_ns":samples[0],"max_ns":samples[n-1],
            "spread_ns":samples[n-1]-samples[0]}),
        );
    }
    Ok(Value::Object(summary))
}

fn benchmark<B: EncoderOps>(
    opts: &Options,
    started: Instant,
    backend: B,
    identity: Value,
    counts: fn(&B) -> Counts,
) -> Result<Value> {
    let fixture = fixture::load(backend, opts)?;
    let mut observer = open(&fixture.model, None)?;
    let exec = observer.executor_mut()?;
    let init = started.elapsed().as_secs_f64();
    let new_cycle = || Cycle {
        opts,
        counts,
        phases: BTreeMap::new(),
    };
    let mut setup = new_cycle();
    let mut decoder = if opts.workload == "decode" {
        let mut session = open(&fixture.model, None)?;
        let ids = fixture.prompt.clone();
        setup.measure("prefill", exec, |_| prefill(&mut session, ids))?;
        let saved = setup.measure("snapshot", exec, |_| Ok(session.snapshot()?))?;
        Some((session, saved))
    } else {
        None
    };
    let mut one = || -> Result<Value> {
        let mut cycle = new_cycle();
        let mut row = if let Some((session, saved)) = &mut decoder {
            decode(&mut cycle, exec, session, *saved)?
        } else if opts.workload == "sessions" {
            sessions(&mut cycle, exec, &fixture)?
        } else {
            branches(&mut cycle, exec, &fixture)?
        };
        row["phases"] = serde_json::to_value(cycle.phases)?;
        Ok(row)
    };
    let warmup = Instant::now();
    for _ in 0..opts.warmups {
        one()?;
    }
    let warmup_seconds = warmup.elapsed().as_secs_f64();
    let cycles = (0..opts.cycles)
        .map(|_| one())
        .collect::<Result<Vec<_>>>()?;
    let mut teardown = new_cycle();
    if let Some((session, _)) = decoder {
        teardown.measure("closed", exec, |e| {
            session.close()?;
            Ok(e.poll_retired()?)
        })?;
    }
    observer.close()?;
    if cycles
        .windows(2)
        .any(|pair| pair[0]["outputs"] != pair[1]["outputs"])
    {
        return Err("cycle outputs differ".into());
    }
    let mut report = json!({"artifacts":fixture.evidence,"arithmetic":"f32",
        "workload":opts.workload,"prefix":opts.prefix,"slots":opts.slots,"warmups":opts.warmups,
        "initialization_seconds":init,"warmup_seconds":warmup_seconds,"measured_cycles":opts.cycles,
        "summary":summary(&cycles)?,"cycles":cycles});
    report["backend"] = identity;
    if opts.workload == "decode" {
        report["steps"] = json!(opts.steps);
        report["setup"] = serde_json::to_value(setup.phases)?;
        report["teardown"] = serde_json::to_value(teardown.phases)?;
    }
    if opts.workload == "sessions" {
        report["prefix_sharing"] = json!(opts.sharing.as_deref().unwrap_or("isolated"));
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cpu(args: &str) -> Result<Value> {
        let options = Options::parse(args.split_whitespace())?;
        let report = run(&options)?;
        Ok(report["cycles"][0].clone())
    }

    #[test]
    fn retained_branches() -> Result<()> {
        let cycle = cpu("--backend cpu --prefix 97 --slots 64 --cycles 1 --warmups 0")?;
        let phases = &cycle["phases"];
        let base = phases["prefill"]["cache_bytes"]
            .as_u64()
            .ok_or("missing cache")?;
        assert!(base > 0);
        assert_eq!(
            cycle["outputs"]["samples"].as_array().map(Vec::len),
            Some(64)
        );
        assert_eq!(cycle["outputs"]["position"], 98);
        assert_eq!(phases["write"]["forward_passes"], 64);
        assert_eq!(phases["replay"]["token_positions_processed"], 64);
        assert_eq!(phases["released"]["cache_bytes"], base);
        assert_eq!(phases["closed"]["cache_bytes"], 0);
        Ok(())
    }

    #[test]
    fn independent_sessions() -> Result<()> {
        let cycle = cpu("--workload sessions --prefix 5 --slots 3 --cycles 1 --warmups 0")?;
        assert_eq!(cycle["misses"], 3);
        assert_eq!(
            cycle["phases"]["duplicates"]["token_positions_processed"],
            10
        );
        assert_eq!(cycle["phases"]["replay"]["forward_passes"], 3);
        assert_eq!(cycle["outputs"]["position"], 7);
        Ok(())
    }

    #[test]
    fn sequential_decode() -> Result<()> {
        let args = "--workload decode --prefix 7 --steps 3 --cycles 2 --warmups 1";
        let report = run(&Options::parse(args.split_whitespace())?)?;
        assert_eq!(report["setup"]["prefill"]["token_positions_processed"], 7);
        assert_eq!(report["teardown"]["closed"]["cache_bytes"], 0);
        for cycle in report["cycles"].as_array().ok_or("missing cycles")? {
            assert_eq!(cycle["phases"]["restore"]["forward_passes"], 0);
            assert_eq!(cycle["phases"]["advance"]["operations"], 3);
            assert_eq!(cycle["phases"]["advance"]["forward_passes"], 3);
            let output = &cycle["outputs"];
            assert_eq!(output["position"], 10);
            let scores = output["scores"].as_array().ok_or("missing scores")?;
            assert_eq!(scores.len(), 4);
            for (i, row) in scores.iter().take(3).enumerate() {
                let logits: Vec<f32> = serde_json::from_value(row.clone())?;
                let best = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let first = logits.iter().position(|&v| v >= best).ok_or("no maximum")?;
                assert_eq!(output["samples"][i], first);
            }
        }
        Ok(())
    }

    #[test]
    fn rejects_incomplete_evidence() {
        for args in [
            "--backend auto",
            "--cycles 0",
            "--slots 0",
            "--slots 65",
            "--prefix 0",
            "--prefix 320",
            "--steps 2",
            "--workload decode --slots 2",
            "--workload decode --steps 0",
            "--workload decode --steps 65",
            "--workload decode --prefix 4097",
            "--workload decode --prefix-sharing resident",
            "--cycles 3 --cycles 4",
        ] {
            assert!(Options::parse(args.split_whitespace()).is_err());
        }
        assert!(check_dispatch("metal", 2, 0, &Counts::new()).is_err());
        assert!(check_scores(&[1., f32::NAN]).is_err());
        assert!(check_scores(&[1., 1.]).is_err());
    }

    // The remaining bounds require the candidate's typed open and shared pages.
    #[test]
    fn policy_requires_consent() -> Result<()> {
        for args in [
            "--prefix-sharing isolated",
            "--prefix-sharing resident",
            "--workload sessions --prefix-sharing other",
        ] {
            assert!(Options::parse(args.split_whitespace()).is_err());
        }
        let opts = "--workload sessions --prefix 33 --slots 4 --cycles 1 --warmups 0";
        let ordinary = cpu(opts)?;
        let isolated = cpu(&format!("{opts} --prefix-sharing isolated"))?;
        let shared = cpu(&format!("{opts} --prefix-sharing resident"))?;
        for private in [&ordinary, &isolated] {
            assert_eq!(private["outputs"], shared["outputs"]);
            assert_eq!(private["hits"], 0);
            let duplicates = &private["phases"]["duplicates"];
            assert_eq!(duplicates["token_positions_processed"], 99);
            assert!(
                duplicates["cache_delta_bytes"]
                    .as_i64()
                    .is_some_and(|v| v > 0)
            );
        }
        assert_eq!(shared["hits"], 3);
        assert_eq!(shared["misses"], 1);
        assert_eq!(shared["phases"]["duplicates"]["cache_delta_bytes"], 0);
        assert_eq!(shared["phases"]["duplicates"]["forward_passes"], 0);
        Ok(())
    }

    #[test]
    fn publication_and_reclamation_bounds() -> Result<()> {
        let cycle = cpu("--prefix 96 --slots 64 --cycles 1 --warmups 0")?;
        let phases = &cycle["phases"];
        for phase in ["snapshot", "clone", "fork", "restore"] {
            assert_eq!(phases[phase]["cache_delta_bytes"], 0);
            assert_eq!(phases[phase]["forward_passes"], 0);
            assert_eq!(phases[phase]["token_positions_processed"], 0);
        }
        let base = phases["prefill"]["cache_bytes"].as_u64().ok_or("base")?;
        assert!(phases["write"]["cache_bytes"].as_u64().ok_or("write")? < 64 * base);
        for key in [
            "cache_bytes",
            "staged_branch_bytes",
            "pending_operation_bytes",
            "pending_operations",
        ] {
            assert_eq!(phases["closed"][key], 0);
        }
        Ok(())
    }
}
