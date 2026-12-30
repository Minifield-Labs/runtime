//! Both arms run through the public model loader, executor and generation API.
use crate::{
    fixture::{self, Model},
    operations,
};
use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{
    CompletionPoll, DecodeBatchOps, EncoderOps, InferenceCompletion, InferenceOps, ResourceLimits,
    TokenChunk, TokenExecutor,
};
use minifield_executor_core::{
    LoaderLimits, SequenceExecutionOptions, SequenceExecutor, SequenceLut2Mode, VerifyReadout,
    session::{BundleLoadTask, BundleOptions, ResidentModel, Sampling, SessionLimits},
};
use minifield_text_generation::{
    GenerationError, NeverCancel, StopReason, SuffixDraftConfig, VerifiedEvent, VerifiedRequest,
    generate_verified,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    rc::Rc,
    time::Instant,
};

pub type Result<T, E = Box<dyn std::error::Error>> = std::result::Result<T, E>;
pub type Counts = BTreeMap<&'static str, u64>;

#[derive(Clone, Copy)]
pub struct Options<'a> {
    pub warmups: usize,
    pub cycles: usize,
    pub operation: Option<&'a str>,
    pub limit: usize,
}
impl<'a> Options<'a> {
    pub fn check() -> Self {
        Self {
            warmups: 0,
            cycles: 0,
            operation: None,
            limit: 15,
        }
    }
    pub fn timed(w: &str, c: &str, limit: usize, operation: Option<&'a str>) -> Result<Self> {
        let warmups: usize = w.parse()?;
        let cycles: usize = c.parse()?;
        if warmups < 2
            || cycles < 7
            || !(1..=15).contains(&limit)
            || warmups.checked_add(cycles).is_none()
        {
            return Err("need >=2 warmups, >=7 pairs and a draft limit of 1..15".into());
        }
        Ok(Self {
            warmups,
            cycles,
            operation,
            limit,
        })
    }
}

pub trait Device: EncoderOps {
    const NAME: &'static str;
    fn info(&self) -> Value;
    fn counts(&self) -> Counts;
}
impl Device for CpuBackend {
    const NAME: &'static str = "cpu";
    fn info(&self) -> Value {
        json!({"api":"cpu","device":std::env::consts::ARCH,"driver":"rust-cpu-reference"})
    }
    fn counts(&self) -> Counts {
        Counts::new()
    }
}
#[cfg(target_os = "macos")]
impl Device for minifield_backend_metal::MetalBackend {
    const NAME: &'static str = "metal";
    fn info(&self) -> Value {
        let d = self.device_info();
        json!({"api":d.api,"device":d.name,"driver":"unavailable","registry_id":d.registry_id})
    }
    fn counts(&self) -> Counts {
        self.dispatch_counts()
    }
}
#[cfg(target_os = "linux")]
impl Device for minifield_backend_cuda::CudaBackend {
    const NAME: &'static str = "cuda:0";
    fn info(&self) -> Value {
        let d = self.device_info();
        json!({"api":d.api,"device":d.name,"driver":d.driver_version,"ordinal":d.ordinal,"sm":format!("{}{}",d.compute_major,d.compute_minor)})
    }
    fn counts(&self) -> Counts {
        self.dispatch_counts()
    }
}
#[cfg(not(target_arch = "wasm32"))]
impl Device for minifield_backend_wgpu::WgpuBackend {
    const NAME: &'static str = "wgpu";
    fn info(&self) -> Value {
        let d = self.adapter_info();
        json!({"api":format!("{:?}",d.backend),"device":d.name,"driver":d.driver,"driver_info":d.driver_info})
    }
    fn counts(&self) -> Counts {
        self.dispatch_counts()
    }
}
fn limits() -> ResourceLimits {
    ResourceLimits {
        max_allocation_bytes: 1 << 30,
        max_total_bytes: 4 << 30,
        max_pending_operations: 4096,
    }
}
pub fn run(device: &str, opts: Options<'_>) -> Result<Value> {
    let start = Instant::now();
    match device {
        "cpu" => drive(CpuBackend::new(37, limits()), opts, start),
        #[cfg(target_os = "macos")]
        "metal" => drive(
            minifield_backend_metal::MetalBackend::new(37, limits())?,
            opts,
            start,
        ),
        #[cfg(target_os = "linux")]
        "cuda:0" => drive(
            minifield_backend_cuda::CudaBackend::new(37, limits())?,
            opts,
            start,
        ),
        #[cfg(not(target_arch = "wasm32"))]
        "wgpu" => {
            let b = minifield_backend_wgpu::WgpuBackend::new_with_options(
                37,
                limits(),
                minifield_backend_wgpu::WgpuOptions::default(),
            )?;
            if format!("{:?}", b.adapter_info().device_type) == "Cpu" {
                return Err("software adapter".into());
            }
            drive(b, opts, start)
        }
        _ => Err("backend unavailable".into()),
    }
}

fn drive<B: Device + DecodeBatchOps>(mut b: B, opts: Options<'_>, start: Instant) -> Result<Value> {
    let mut report = json!({"initialization_seconds":start.elapsed().as_secs_f64(),"requested":B::NAME,"actual":b.info(),"build":env!("CARGO_PKG_VERSION"),"debug":cfg!(debug_assertions),"revision":option_env!("MINIFIELD_REVISION"),"arithmetic":"f32","max_draft":opts.limit});
    if let Some(name) = opts.operation {
        report["runs"] = Value::Array(operations::run(&mut b, name, opts)?);
        report["resources"] = resources(&b)?;
    } else {
        let shared = Rc::new(RefCell::new(b));
        let runs = if opts.cycles == 0 {
            corpus(&shared, opts)?
        } else {
            generation(&shared, opts)?
        };
        report["runs"] = Value::Array(runs);
    }
    Ok(report)
}
pub fn complete<T: InferenceCompletion>(mut task: T) -> Result<T::Output> {
    loop {
        if let CompletionPoll::Ready(value) = task.poll_step() {
            return Ok(value?);
        }
    }
}
fn resources(b: &impl Device) -> Result<Value> {
    let r = b.resource_report();
    Ok(
        json!({"resident":r.resident_weight_bytes,"cache":r.cache_bytes,"scratch_including_pool":r.scratch_bytes,"branch":r.staged_branch_bytes,"pending":r.pending_operation_bytes,"peak_accounted":b.peak_accounted_bytes()?}),
    )
}
pub fn delta(before: &Counts, after: &Counts) -> Counts {
    after
        .iter()
        .filter_map(|(&name, &n)| {
            let count = n - before.get(name).copied().unwrap_or(0);
            (count != 0).then_some((name, count))
        })
        .collect()
}
fn distribution(values: &[f64]) -> Value {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    let median = f64::midpoint(sorted[middle], sorted[(sorted.len() - 1) / 2]);
    let mut deviations: Vec<_> = sorted.iter().map(|v| (v - median).abs()).collect();
    deviations.sort_by(f64::total_cmp);
    json!({"median":median,"min":sorted[0],"max":sorted[sorted.len()-1],"mad":deviations[middle]})
}
pub fn summary(samples: &[Vec<f64>; 2]) -> Value {
    let savings: Vec<_> = samples[0]
        .iter()
        .zip(&samples[1])
        .map(|(a, b)| a - b)
        .collect();
    let ordinary = distribution(&samples[0]);
    let candidate = distribution(&samples[1]);
    let paired = distribution(&savings);
    let noise = paired["mad"].as_f64().unwrap_or(f64::INFINITY);
    let wins = savings.iter().filter(|&&x| x > noise).count();
    let lower = candidate["median"].as_f64() < ordinary["median"].as_f64();
    json!({"ordinary":ordinary,"candidate":candidate,"paired_savings":paired,"faster_pairs":savings.iter().filter(|&&x|x>0.).count(),"wins_over_paired_mad":wins,"lower_latency_beyond_noise":lower && wins>savings.len()/2})
}
fn load<B: Device>(backend: &Rc<RefCell<B>>, model: Model) -> Result<ResidentModel<B>> {
    let opts = BundleOptions {
        loader: LoaderLimits {
            max_asset_bytes: 384 << 20,
            max_header_bytes: 1 << 20,
            max_source_tensor_bytes: 192 << 20,
            max_retained_host_bytes: 384 << 20,
            max_tensor_name_bytes: 256,
            max_tensors: 256,
            max_rank: 4,
        },
        max_tokens: 512,
        tokenizer_hash: [0; 32],
        execution: SequenceExecutionOptions {
            lut2_mode: SequenceLut2Mode::Off,
            max_lut2_bytes: 0,
        },
    };
    complete(BundleLoadTask::new(
        Rc::clone(backend),
        model.source()?,
        opts,
    )?)
}
fn metadata<B: Device>(model: Model, resident: &ResidentModel<B>, prompt: &[u32]) -> Value {
    let mut hash = Sha256::new();
    for id in prompt {
        hash.update(id.to_le_bytes());
    }
    json!({"model":format!("{model:?}"),"config_sha256":resident.config_hash(),"weights_sha256":resident.weights_hash(),"input_sha256":format!("{:x}",hash.finalize()),"prompt_tokens":prompt.len(),"resident_bytes":resident.resident_bytes()})
}
fn count(counts: &Counts, name: &str) -> u64 {
    counts.get(name).copied().unwrap_or_default()
}
fn validate_passes<B: Device>(counts: &Counts, passes: u64) -> Result<()> {
    if B::NAME == "cpu" {
        return Ok(());
    }
    let gathers = [
        "gather",
        "dense_gather_one",
        "dense16_gather",
        "packed_gather",
        "packed_gather_nf4",
        "packed_gather_int8",
    ]
    .iter()
    .map(|k| count(counts, k))
    .sum::<u64>();
    if passes == 0
        || gathers != passes
        || counts
            .keys()
            .any(|k| k.contains("_mma") || k.contains("tile8") || k.contains("_mt_nf4"))
    {
        return Err(format!("unexpected decode dispatch for {passes} passes: {counts:?}").into());
    }
    Ok(())
}

// For the two-block JSON fixture: Q,K,V,gate,out; two conv projections;
// six FFN projections and one vocabulary head. Packed K/V and the two
// gate/up pairs each issue one launch, not two.
fn projections(device: &str, format: &str, passes: u64, counts: &Counts) -> Result<()> {
    let total = |names: &[&str]| names.iter().map(|name| count(counts, name)).sum::<u64>();
    let matched = match (device, format) {
        ("cpu", _) => true,
        ("wgpu", "f32") => count(counts, "gemv") == 14 * passes,
        (_, "f32") => count(counts, "dense_linear_gemv") == 14 * passes,
        ("wgpu", "nf4") => {
            total(&["packed_gemv_nf4", "packed_swiglu_gemv_nf4"]) == 8 * passes
                && count(counts, "packed_gemv_pair_nf4") == 3 * passes
        }
        _ => {
            total(&["packed_linear_gemv", "packed_linear_gemv_k4"]) == 8 * passes
                && total(&["packed_pair_gemv", "packed_pair_gemv_k4"]) == 3 * passes
        }
    };
    if !matched || passes == 0 {
        return Err(format!("invalid projection counts: {counts:?}").into());
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn reject_missing_or_replayed_heads() {
    let mut counts = Counts::from([("gemv", 28)]);
    assert!(projections("wgpu", "f32", 2, &counts).is_ok());
    for n in [0, 26, 30, 56] {
        counts.insert("gemv", n);
        assert!(projections("wgpu", "f32", 2, &counts).is_err());
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Input {
    Repeated,
    Divergent,
    Sampled,
}
fn request(prompt: &[u32], input: Input, limit: Option<usize>) -> VerifiedRequest<'_> {
    VerifiedRequest {
        prompt_ids: prompt,
        stop_token_ids: &[],
        max_context_tokens: 512,
        max_output_tokens: if input == Input::Divergent { 18 } else { 72 },
        sampling: if input == Input::Sampled {
            Sampling {
                temperature: 9.,
                top_k: 7,
                rep_penalty: 1.05,
                rep_window: 20,
                seed: Some(91),
            }
        } else {
            Sampling::default()
        },
        draft: limit.map(|proposal_limit| SuffixDraftConfig {
            proposal_limit,
            history_capacity: 512,
            ..Default::default()
        }),
    }
}

fn sample<B: Device + DecodeBatchOps>(
    exec: &mut SequenceExecutor<B>,
    req: &VerifiedRequest<'_>,
    input: Input,
) -> Result<Value> {
    let mut rng = 17;
    let mut boundary = None;
    let before = exec.inspect_backend(Device::counts)?;
    let initial = exec.resource_report()?;
    let work = exec.inference_work();
    let start = Instant::now();
    let result = generate_verified(
        exec,
        req,
        &mut rng,
        None,
        &mut NeverCancel,
        &mut |event, e| {
            if event == VerifiedEvent::Prefilled {
                boundary = Some((
                    start.elapsed(),
                    e.inspect_backend(Device::counts),
                    e.inference_work(),
                ));
            }
        },
    )?;
    let seconds = start.elapsed().as_secs_f64();
    let (prefill, counters, checkpoint) = boundary.ok_or("no prefill")?;
    let counters = counters?;
    let pre = checkpoint.since(work);
    let decode = exec.inference_work().since(checkpoint);
    let dispatch = delta(&counters, &exec.inspect_backend(Device::counts)?);
    let stats = result.stats;
    let output = result.generated_ids.len();
    let (passes, rows) = if req.draft.is_some() {
        let rows = stats
            .widths
            .iter()
            .enumerate()
            .map(|(i, n)| (i + 1) * n)
            .sum::<usize>();
        if stats.proposals != stats.widths.iter().sum::<usize>()
            || rows != stats.proposals + stats.accepted + stats.rejected
            || stats.accepted + stats.proposals + 1 != output
            || stats.accepted_by_width.iter().sum::<usize>() != stats.accepted
        {
            return Err("inconsistent proposal counts".into());
        }
        if input == Input::Repeated
            && (stats.accepted == 0
                || stats.proposals >= output - 1
                || stats.widths[1..].iter().all(|&n| n == 0))
        {
            return Err("no effective multi-row verification".into());
        }
        if input == Input::Sampled && stats.rejected == 0 {
            return Err("sampling did not exercise rejection".into());
        }
        (stats.proposals, rows)
    } else {
        (output - 1, output - 1)
    };
    if pre.forward_passes != 1
        || pre.token_positions_processed != req.prompt_ids.len() as u64
        || decode.forward_passes != passes as u64
        || decode.token_positions_processed != rows as u64
        || output != req.max_output_tokens
        || result.stop_reason != StopReason::MaxOutputTokens
    {
        return Err(format!("unexpected request work: {pre:?} {decode:?} {stats:?}").into());
    }
    validate_passes::<B>(&dispatch, decode.forward_passes)?;
    let format = if count(&dispatch, "packed_gather_nf4") > 0 {
        "nf4"
    } else if count(&dispatch, "packed_gather") > 0 {
        "packed"
    } else {
        "f32"
    };
    projections(B::NAME, format, decode.forward_passes, &dispatch)?;
    let after = exec.resource_report()?;
    if initial.resident_weight_bytes != after.resident_weight_bytes
        || initial.staged_branch_bytes != after.staged_branch_bytes
        || initial.cache_bytes != after.cache_bytes
    {
        return Err("retained branch or weight change".into());
    }
    if input != Input::Sampled {
        fixture::validate(&result.generated_ids)?;
    }
    Ok(
        json!({"seconds":seconds,"prefill_seconds":prefill.as_secs_f64(),"decode_seconds":seconds-prefill.as_secs_f64(),"tokens_per_second":f64::from(u32::try_from(output)?)/seconds,"prefill_dispatch":delta(&before,&counters),"decode_dispatch":dispatch,"decode_passes":passes,"decode_positions":rows,"accepted":stats.accepted,"rejected":stats.rejected,"widths":stats.widths,"accepted_by_width":stats.accepted_by_width,"ids":result.generated_ids,"stop":format!("{:?}",result.stop_reason),"stream":rng,"resources":exec.inspect_backend(resources)??}),
    )
}
fn compare(a: &Value, b: &Value) -> Result<()> {
    for key in ["ids", "stop", "stream"] {
        if a[key] != b[key] {
            return Err(format!("mismatched generation {key}").into());
        }
    }
    Ok(())
}
fn require_dispatch<B: Device>(case: Model, sample: &Value) -> Result<()> {
    let names: &[&str] = match (B::NAME, case.format) {
        ("cpu", _) => &[],
        ("wgpu", "nf4") => &[
            "packed_gemv_nf4",
            "packed_gemv_pair_nf4",
            "conv",
            "gqa_batch",
        ],
        ("wgpu", _) => &["gemv", "conv", "gqa_batch"],
        ("metal", "f32") => &["dense_linear_gemv", "attention_flash_simd", "causal_conv"],
        ("metal", _) => &["packed_linear_gemv", "packed_pair_gemv", "causal_conv"],
        ("cuda:0", "f32") => &[
            "dense_linear_gemv",
            "attention_flash_splitk",
            "attention_flash_reduce",
        ],
        ("cuda:0", _) => &[
            "packed_linear_gemv_k4",
            "packed_pair_gemv_k4",
            "attention_flash_splitk",
            "attention_flash_reduce",
        ],
        _ => return Err("unknown backend".into()),
    };
    for name in names {
        if sample["decode_dispatch"][*name]
            .as_u64()
            .unwrap_or_default()
            == 0
        {
            return Err(format!("missing decode kernel {name}").into());
        }
    }
    Ok(())
}
fn sampled_prompt(device: &str) -> Vec<u32> {
    // Make the first generated token complete a known triple for every ID.
    let mut ids = if device == "cuda:0" {
        fixture::cycle(9)
    } else {
        Vec::new()
    };
    ids.extend((0..37).flat_map(|id| [16, 17, id, 36]).chain([16, 17]));
    ids
}

fn require_split_decode(evidence: &Value) -> Result<()> {
    let passes = evidence["decode_passes"].as_u64().ok_or("missing passes")?;
    for name in ["attention_flash_splitk", "attention_flash_reduce"] {
        if passes == 0 || evidence["decode_dispatch"][name].as_u64() != Some(passes) {
            return Err(format!("expected {name} in every long-context decode pass").into());
        }
    }
    Ok(())
}

fn generation<B: Device + DecodeBatchOps>(
    b: &Rc<RefCell<B>>,
    opts: Options<'_>,
) -> Result<Vec<Value>> {
    let mut runs = Vec::new();
    let dense = if cfg!(test) && B::NAME == "cpu" {
        Model {
            hidden: 32,
            dim: 16,
            ..Model::default()
        }
    } else {
        Model::default()
    };
    let packed = if B::NAME == "cuda:0" {
        Model {
            format: "int8",
            hidden: 1024,
            heads: 16,
            ..dense
        }
    } else {
        Model {
            format: "nf4",
            ..Model::default()
        }
    };
    for model in [dense, packed] {
        let start = Instant::now();
        let resident = load(b, model)?;
        let setup = start.elapsed().as_secs_f64();
        let mut session = resident.open(SessionLimits { max_tokens: 512 })?;
        let exec = session.executor_mut()?;
        for input in [Input::Repeated, Input::Divergent, Input::Sampled] {
            if model.format != "f32" && input != Input::Repeated {
                continue;
            }
            let prompt = match input {
                Input::Repeated => fixture::cycle(if B::NAME == "cuda:0" { 20 } else { 3 }),
                Input::Divergent => (0..17).rev().chain([17]).collect(),
                Input::Sampled => sampled_prompt(B::NAME),
            };
            let mut warmups = Vec::new();
            let mut pairs = Vec::new();
            let mut times = [Vec::new(), Vec::new()];
            for i in 0..opts.warmups + opts.cycles {
                let mut pair = json!({"first":if i%2==0 {"plain"}else{"verified"}});
                for index in [i % 2, 1 - i % 2] {
                    let req = request(&prompt, input, (index == 1).then_some(opts.limit));
                    let evidence = sample(exec, &req, input)?;
                    if index == 1 && input == Input::Repeated {
                        require_dispatch::<B>(model, &evidence)?;
                    }
                    if B::NAME == "cuda:0" && input == Input::Sampled {
                        require_split_decode(&evidence)?;
                    }
                    if i >= opts.warmups {
                        times[index].push(evidence["seconds"].as_f64().ok_or("missing latency")?);
                    }
                    pair[if index == 0 { "plain" } else { "verified" }] = evidence;
                }
                compare(&pair["plain"], &pair["verified"])?;
                if i < opts.warmups {
                    warmups.push(pair);
                } else {
                    pairs.push(pair);
                }
            }
            runs.push(json!({"workload":format!("{input:?}"),"asset":metadata(model,&resident,&prompt),"load_seconds":setup,"warmups":warmups,"pairs":pairs,"latency":summary(&times)}));
        }
    }
    Ok(runs)
}

fn exact(a: &[f32], b: &[f32]) -> Result<()> {
    if a.len() != b.len()
        || a.iter()
            .zip(b)
            .any(|(x, y)| !x.is_finite() || x.to_bits() != y.to_bits())
    {
        return Err("different or nonfinite same-device scores".into());
    }
    Ok(())
}
fn rows<B: Device + DecodeBatchOps>(
    e: &mut SequenceExecutor<B>,
    prompt: &[u32],
    exhaustive: bool,
) -> Result<Value> {
    let base = complete(e.prefill(TokenChunk::all(prompt))?)?;
    let ids = fixture::cycle(1);
    let mut oracle = Vec::new();
    let mut serial = e.snapshot_state(&base)?;
    let mut decisions = Vec::new();
    for id in &ids {
        serial = complete(e.append_known(&serial, TokenChunk::all(&[*id]))?)?;
        oracle.push(complete(e.next_logits(&serial)?)?);
        decisions.push(
            e.sampled_token(&serial)?
                .ok_or("missing one-row decision")?,
        );
    }
    drop(serial);
    let greedy = complete(e.verify_tokens(&base, &ids[..16], VerifyReadout::Greedy)?)?;
    for (row, &expected) in decisions[..16].iter().enumerate() {
        if greedy.greedy(row)? != expected {
            return Err("greedy verification decision mismatch".into());
        }
    }
    drop(greedy);
    let mut checks = Vec::new();
    for t in 1usize..=16 {
        if !exhaustive && t != 16 {
            continue;
        }
        let keeps = if exhaustive {
            1..=t
        } else {
            t.div_ceil(2)..=t.div_ceil(2)
        };
        for keep in keeps {
            let work = e.inference_work();
            let counters = e.inspect_backend(Device::counts)?;
            let batch = complete(e.verify_tokens(&base, &ids[..t], VerifyReadout::Scores)?)?;
            let after = e.inference_work();
            let pass = after.since(work);
            let counts = delta(&counters, &e.inspect_backend(Device::counts)?);
            if pass.forward_passes != 1
                || pass.token_positions_processed != t as u64
                || batch.rows() != t
            {
                return Err("not a single T-row pass".into());
            }
            validate_passes::<B>(&counts, 1)?;
            for (i, row) in oracle[..t].iter().enumerate() {
                exact(batch.scores(i)?, row)?;
            }
            let mut committed = complete(e.commit_verified(batch, keep)?)?;
            if e.inference_work() != after
                || committed.logical_length() != (prompt.len() + keep) as u64
            {
                return Err("commit replay or length mismatch".into());
            }
            exact(&complete(e.next_logits(&committed)?)?, &oracle[keep - 1])?;
            if e.sampled_token(&committed)? != Some(decisions[keep - 1]) {
                return Err("incorrect committed sample".into());
            }
            for i in keep..keep + 2 {
                committed = complete(e.append_known(&committed, TokenChunk::all(&ids[i..=i]))?)?;
                exact(&complete(e.next_logits(&committed)?)?, &oracle[i])?;
            }
            checks.push(json!({"T":t,"keep":keep,"dispatch":counts,"decisions":&decisions[..t]}));
        }
    }
    Ok(Value::Array(checks))
}
fn cancellation<B: Device + DecodeBatchOps>(
    e: &mut SequenceExecutor<B>,
    prompt: &[u32],
) -> Result<()> {
    let before = e.resource_report()?;
    let seen = Cell::new(0);
    let mut rng = 0;
    let result = generate_verified(
        e,
        &request(prompt, Input::Repeated, Some(15)),
        &mut rng,
        None,
        &mut || seen.get() >= 3,
        &mut |event, _| {
            if matches!(event, VerifiedEvent::Token(_)) {
                seen.set(seen.get() + 1);
            }
        },
    );
    if !matches!(result, Err(GenerationError::Cancelled)) || seen.get() != 3 {
        return Err("failed cancellation".into());
    }
    complete(e.inspect_backend(InferenceOps::fence)??)?;
    e.inspect_backend(InferenceOps::poll_retired_fences)??;
    let after = e.resource_report()?;
    if before.resident_weight_bytes != after.resident_weight_bytes
        || before.staged_branch_bytes != after.staged_branch_bytes
        || before.cache_bytes != after.cache_bytes
    {
        return Err("cancelled branch still live".into());
    }
    Ok(())
}
fn corpus_models<B: Device>() -> Vec<Model> {
    let base = Model::default();
    let mut models = vec![
        Model {
            window: 5,
            sandwich: true,
            ..base
        },
        Model {
            format: "f16",
            hidden: 256,
            dim: 32,
            width: 1,
            window: 1,
            ..base
        },
        Model {
            format: "bf16",
            hidden: 384,
            dim: 96,
            ..base
        },
        Model {
            format: "ternary",
            tied: true,
            dim: 128,
            ..base
        },
        Model {
            format: "nf4",
            dim: 48,
            ..base
        },
        Model {
            format: "int8",
            ..base
        },
        Model {
            format: "mixed",
            ..base
        },
    ];
    for format in ["gguf-f32", "gguf-q8", "gguf-q8-repack", "gguf-f32-repack"] {
        models.push(Model { format, ..base });
    }
    if cfg!(debug_assertions) && B::NAME == "cpu" {
        models = vec![
            Model {
                hidden: 32,
                dim: 16,
                window: 5,
                sandwich: true,
                ..base
            },
            Model {
                format: "nf4",
                ..base
            },
        ];
    }
    models.push(Model {
        close_scores: true,
        ..base
    });
    if !cfg!(debug_assertions) {
        models.extend([
            Model {
                vocab: 42030,
                ..base
            },
            Model {
                hidden: 1024,
                heads: 16,
                format: "int8",
                ..base
            },
        ]);
    }
    models
}

fn split_rejection<B: Device + DecodeBatchOps>(
    exec: &mut SequenceExecutor<B>,
    limit: usize,
) -> Result<Value> {
    let prompt = sampled_prompt(B::NAME);
    let mut req = request(&prompt, Input::Sampled, Some(limit));
    // Prove a rejection in the initial segment, not merely in the last
    // proposal of the long run. With a 16-row cap, its tail cannot reach 72.
    let mut short = req;
    short.max_output_tokens = 17;
    let early = sample(exec, &short, Input::Sampled)?;
    require_split_decode(&early)?;
    let verified = sample(exec, &req, Input::Sampled)?;
    req.draft = None;
    let plain = sample(exec, &req, Input::Sampled)?;
    require_split_decode(&verified)?;
    require_split_decode(&plain)?;
    compare(&plain, &verified)?;
    let ids = verified["ids"].as_array().ok_or("missing continuation")?;
    if ids.get(..short.max_output_tokens) != early["ids"].as_array().map(Vec::as_slice) {
        return Err("post-rejection prefix changed".into());
    }
    Ok(json!({"early":early,"plain":plain,"verified":verified}))
}

fn corpus<B: Device + DecodeBatchOps>(b: &Rc<RefCell<B>>, opts: Options<'_>) -> Result<Vec<Value>> {
    let mut out = Vec::new();
    for (index, model) in corpus_models::<B>().into_iter().enumerate() {
        let resident = load(b, model)?;
        let mut session = resident.open(SessionLimits { max_tokens: 512 })?;
        let e = session.executor_mut()?;
        let prompt: Vec<_> = (0..18)
            .cycle()
            .take(if model.format == "bf16" || model.hidden == 1024 {
                345
            } else {
                47
            })
            .collect();
        let mut report = metadata(model, &resident, &prompt);
        report["rows"] = rows(e, &prompt, index == 0)?;
        if B::NAME == "wgpu" && matches!(model.format, "int8" | "ternary") {
            let key = if model.format == "int8" {
                "packed_gemm_int8"
            } else {
                "packed_gemv"
            };
            if report["rows"][0]["dispatch"][key]
                .as_u64()
                .unwrap_or_default()
                == 0
            {
                return Err(format!("missing {key} dispatch").into());
            }
        }
        if index == 0 {
            let repeated = fixture::cycle(if B::NAME == "cuda:0" { 20 } else { 3 });
            cancellation(e, &repeated)?;
            for input in [Input::Repeated, Input::Sampled] {
                let ids = if input == Input::Sampled {
                    sampled_prompt(B::NAME)
                } else {
                    fixture::cycle(if B::NAME == "cuda:0" { 20 } else { 3 })
                };
                let plain = sample(e, &request(&ids, input, None), input)?;
                let verified = sample(e, &request(&ids, input, Some(opts.limit)), input)?;
                compare(&plain, &verified)?;
                report[format!("{input:?}")] = json!({"plain":plain,"verified":verified});
            }
        }
        if B::NAME != "cpu" && index == 0 {
            cross_device(e, model, &prompt)?;
        }
        report["resources"] = e.inspect_backend(resources)??;
        out.push(report);
    }
    if B::NAME == "cuda:0" {
        let model = Model::default();
        let resident = load(b, model)?;
        let mut session = resident.open(SessionLimits { max_tokens: 512 })?;
        let mut report = metadata(model, &resident, &sampled_prompt(B::NAME));
        report["split_rejection"] = split_rejection(session.executor_mut()?, opts.limit)?;
        out.push(report);
    }
    Ok(out)
}
fn cross_device<B: Device>(
    e: &mut SequenceExecutor<B>,
    model: Model,
    prompt: &[u32],
) -> Result<()> {
    let resident = load(&Rc::new(RefCell::new(CpuBackend::new(91, limits()))), model)?;
    let mut session = resident.open(SessionLimits { max_tokens: 512 })?;
    let cpu = session.executor_mut()?;
    let a = complete(cpu.prefill(TokenChunk::all(prompt))?)?;
    let b = complete(e.prefill(TokenChunk::all(prompt))?)?;
    let left = complete(cpu.next_logits(&a)?)?;
    let right = complete(e.next_logits(&b)?)?;
    if left.len() != right.len()
        || left
            .iter()
            .zip(&right)
            .any(|(x, y)| !x.is_finite() || !y.is_finite() || (x - y).abs() > 2e-5)
        || cpu.sampled_token(&a)? != e.sampled_token(&b)?
    {
        return Err("CPU/device parity mismatch".into());
    }
    Ok(())
}
