//! Matched evidence for a single device, shape, input and arm order.

use std::collections::BTreeMap;

use minifield_engine_api::ResourceReport;
use serde_json::{Value, json};

use super::Options;

type Counts = BTreeMap<String, u64>;

#[derive(Clone)]
struct Memory {
    assigned: u64,
    loaded: ResourceReport,
    load_peak: u64,
    recorded: ResourceReport,
    readback: ResourceReport,
    steady: ResourceReport,
    peak: u64,
}

#[derive(Clone)]
struct Arm {
    identity: Value,
    hash: Value,
    split: bool,
    scales: u64,
    rho: u64,
    init: f64,
    cold: f64,
    warm: f64,
    samples: Vec<f64>,
    inclusive: Vec<f64>,
    ids: Vec<Vec<f32>>,
    launches: Counts,
    diagnostics: Vec<f32>,
    memory: Memory,
}

fn statistics(samples: &[f64]) -> Option<(f64, f64)> {
    fn median(values: &mut [f64]) -> f64 {
        values.sort_unstable_by(f64::total_cmp);
        let n = values.len();
        f64::midpoint(values[(n - 1) / 2], values[n / 2])
    }
    if samples.is_empty() || samples.iter().any(|&x| !x.is_finite() || x <= 0.) {
        return None;
    }
    let mut work = samples.to_vec();
    let center = median(&mut work);
    for value in &mut work {
        *value = (*value - center).abs();
    }
    Some((center, median(&mut work)))
}

// Independent qualification boundary: a dispatch regression must not turn a
// required performance measurement into a passing exact control.
fn screened(o: &Options, split: bool) -> bool {
    let first = if o.backend == "metal" { 8 } else { 4 };
    split && (first..=16).contains(&o.t)
}

fn expected(o: &Options, split: bool) -> Counts {
    let mut counts = Counts::new();
    let mut add = |name: &str| {
        counts.insert(name.to_owned(), o.cycles as u64);
    };
    if screened(o, split) {
        for name in [
            "bitplane_prep",
            "bitplane_screen",
            "bitplane_seed",
            "bitplane_emit",
            "bitplane_exact",
            "bitplane_final",
        ] {
            add(name);
        }
    } else {
        add(if o.t < 8 {
            "packed_linear_gemv"
        } else {
            "packed_linear_mma"
        });
        let suffix = if o.backend == "metal" { "simd" } else { "warp" };
        add(&format!("argmax_blocks_{suffix}"));
        add(&format!("argmax_final_{suffix}"));
    }
    counts
}

fn scratch(o: &Options, bytes: u64) -> u64 {
    if o.backend == "cuda:0" {
        bytes.max(256).next_power_of_two()
    } else {
        bytes
    }
}

fn io_size(o: &Options) -> u64 {
    scratch(o, 4 * o.t * o.k) + scratch(o, 4 * o.t)
}

// Independent physical accounting. Each buffer is rounded separately; no
// pooling of live allocations and no duplicate charge for aliased phases.
fn workspace(o: &Options, split: bool) -> [u64; 2] {
    if !screened(o, split) {
        return [
            scratch(o, 4 * o.v * o.t),
            scratch(o, 8 * o.v.div_ceil(1024) * o.t),
        ];
    }
    let tiles = o.v.div_ceil(8);
    let words = if o.backend == "cuda:0" {
        // Packed x/scale groups share storage with 1024 worker key/id
        // pairs and, for MMA, a full row of dual-half activations.
        let activation = if o.t < 8 { 33 * (o.k / 128) } else { o.k };
        let prefix = 16 + activation.max(2 * 1024);
        let tile_storage = if o.t < 8 {
            // Upper keys followed by block triples reused for the tile queue.
            tiles + tiles.max(3 * tiles.div_ceil(8))
        } else {
            // Packed upper pairs and a compact per-column verification queue.
            4 * tiles + 2 * tiles
        };
        o.t * (prefix + tile_storage)
    } else {
        // Four words of row upper keys plus peak, ID and lower arrays.
        o.t * (16 + 7 * tiles) + o.t.next_multiple_of(8) * o.k
    };
    [scratch(o, 4 * words), 0]
}

fn retained_pool(o: &Options, allocations: [u64; 2]) -> u64 {
    if o.backend != "cuda:0" {
        return 0;
    }
    // The isolated backend's 2 GiB limit admits the full 64 MiB pool.
    let mut pooled = 0;
    for size in allocations {
        if size <= (64 << 20) - pooled {
            pooled += size;
        }
    }
    pooled
}

fn resources(o: &Options, arm: &Arm) -> bool {
    let m = &arm.memory;
    let n = o.v * o.k;
    let scales = n / 128 * if arm.split { 2 } else { 4 };
    let rho = if arm.split { 32 * o.v } else { 0 };
    let resident = n + scales + rho;
    let cuda = o.backend == "cuda:0";
    let allocations = workspace(o, arm.split);
    let io = io_size(o);
    let active = io + allocations.iter().sum::<u64>();
    let idle = io + retained_pool(o, allocations);
    let pending = if cuda { 8 * o.t } else { 12 * o.t };
    // The separate diagnostic pass keeps the triples live while reading IDs,
    // then reads three times as much after the workspace has retired.
    let peak = resident
        + if screened(o, arm.split) {
            scratch(o, 12 * o.t) + (active + pending).max(idle + 3 * pending)
        } else {
            active + pending
        };
    // resource_report may reap an already finished cold readback. The host
    // reservation remains charged until we consume its completion either way.
    let readback_scratch = match m.readback.pending_operations {
        0 => idle,
        1 => active,
        _ => return false,
    };
    arm.scales == scales
        && arm.rho == rho
        && m.assigned == resident
        && m.loaded.total_owned_bytes() == Ok(resident)
        && m.load_peak == resident
        && m.recorded.scratch_bytes == active
        && m.steady.scratch_bytes == idle
        && m.readback.scratch_bytes == readback_scratch
        && m.readback.resident_weight_bytes == resident
        && m.readback.pending_operation_bytes == pending
        && m.peak == peak
        && m.readback.cache_bytes == 0
        && m.readback.staged_branch_bytes == 0
        && [m.loaded, m.recorded, m.steady].iter().all(|report| {
            report.resident_weight_bytes == resident
                && report.pending_operations == 0
                && report.pending_operation_bytes == 0
                && report.cache_bytes == 0
                && report.staged_branch_bytes == 0
        })
}

#[allow(clippy::cast_precision_loss)]
fn validate(o: &Options, a: &Arm, b: &Arm, separated: bool) -> Result<(), &'static str> {
    if a.identity != b.identity || a.hash != b.hash || a.split || b.split != screened(o, true) {
        return Err("unmatched device, inputs or head representation");
    }
    if a.ids != b.ids
        || a.ids.len() != o.cycles
        || a.ids.iter().any(|ids| {
            ids.len() as u64 != o.t
                || ids
                    .iter()
                    .any(|&id| !(0.0..o.v as f32).contains(&id) || id.fract() != 0.)
        })
    {
        return Err("wrong, missing or poisoned native winners");
    }
    for arm in [a, b] {
        if arm.samples.len() != o.cycles
            || arm.inclusive.len() != o.cycles
            || arm
                .inclusive
                .iter()
                .zip(&arm.samples)
                .any(|(&total, &head)| !total.is_finite() || total < head)
            || statistics(&[arm.init, arm.warm, arm.cold]).is_none()
        {
            return Err("missing or invalid samples");
        }
        if arm.launches != expected(o, arm.split) {
            return Err("unexpected measured dispatch deltas");
        }
        if !resources(o, arm) {
            return Err("assigned weights, scratch or peak disagree with accounting");
        }
    }
    if b.memory.assigned > a.memory.assigned || b.memory.peak > a.memory.peak {
        return Err("resident or peak regression");
    }
    let (base, base_mad) = statistics(&a.samples).ok_or("invalid Disabled latency")?;
    let (candidate, candidate_mad) = statistics(&b.samples).ok_or("invalid Auto latency")?;
    if !a.diagnostics.is_empty() || (!screened(o, b.split) && !b.diagnostics.is_empty()) {
        return Err("unexpected tile work on a full projection");
    }
    if !screened(o, b.split) {
        return Ok(());
    }
    let tiles = o.v.div_ceil(8) as f32;
    if b.diagnostics.len() as u64 != o.t * 3
        || b.diagnostics.chunks_exact(3).any(|d| {
            d[0].to_bits() != tiles.to_bits()
                || !(1.0..=tiles).contains(&d[1])
                || d[1].fract() != 0.
                || (separated && d[1] >= tiles)
                || d[2] != 0.
        })
    {
        return Err("missing diagnostics, fallback or no separated pruning");
    }
    if candidate + candidate_mad >= base - base_mad {
        return Err("no latency win beyond combined median absolute deviations");
    }
    Ok(())
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
mod native {
    use std::time::{Duration, Instant};

    use minifield_engine_api::{
        BitplaneScale, CompletionPoll, InferenceCompletion, InferenceOps, Shape,
    };
    use minifield_executor_core::{BitplaneHeadPolicy as Policy, PreparedInt8Head};
    use sha2::{Digest, Sha256};

    use super::{Arm, Counts, Memory, Options, ResourceReport, Value, json, statistics, validate};
    use crate::{Device, Result};

    const SEED: u32 = 0x27ab_51d9;

    struct Input {
        codes: Vec<u8>,
        scales: Vec<f32>,
        x: Vec<f32>,
        hash: Value,
    }

    fn digest(values: &[f32]) -> String {
        let mut hash = Sha256::new();
        for value in values {
            hash.update(value.to_le_bytes());
        }
        format!("{:x}", hash.finalize())
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn generate(o: &Options, separated: bool) -> Input {
        let mut state = SEED;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let n = (o.v * o.k) as usize;
        let codes = (0..n)
            .map(|_| ((next() % 255) as u8).wrapping_sub(127))
            .collect::<Vec<_>>();
        let scales = (0..n / 128)
            .map(|_| ((next() % 512) + 512) as f32 / 131_072.)
            .collect::<Vec<_>>();
        let mut x = Vec::with_capacity((o.t * o.k) as usize);
        for _ in 0..o.t {
            let offset = (u64::from(next()) % o.v * o.k) as usize;
            for j in offset..offset + o.k as usize {
                let noise = (next() >> 8) as f32 / 8_388_608. - 1.;
                x.push(if separated {
                    f32::from(codes[j].cast_signed()) * scales[j / 128] + noise / 8.
                } else {
                    noise
                });
            }
        }
        let hash = json!({"codes":format!("{:x}",Sha256::digest(&codes)),"scales":digest(&scales),"activations":digest(&x)});
        Input {
            codes,
            scales,
            x,
            hash,
        }
    }

    fn complete<C: InferenceCompletion>(mut work: C, start: Instant) -> Result<C::Output> {
        loop {
            let status = work.poll_step();
            if start.elapsed() > Duration::from_secs(30) {
                return Err("GPU completion deadline exceeded".into());
            }
            if let CompletionPoll::Ready(value) = status {
                return Ok(value?);
            }
            std::hint::spin_loop();
        }
    }

    fn identity(gpu: &Device) -> Value {
        let info = gpu.device_info();
        #[cfg(target_os = "macos")]
        let value =
            json!({"name":info.name,"api":info.api,"registry_id":info.registry_id,"driver":null});
        #[cfg(target_os = "linux")]
        let value = json!({"name":info.name,"api":info.api,"ordinal":info.ordinal,"driver":info.driver_version,
            "sm":[info.compute_major,info.compute_minor]});
        value
    }

    fn dispatches(gpu: &Device) -> Counts {
        gpu.dispatch_counts()
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect()
    }

    fn measured_dispatches(gpu: &Device, before: Counts) -> Result<Counts> {
        let mut launches = dispatches(gpu);
        for (key, value) in before {
            let count = launches
                .get_mut(&key)
                .ok_or("dispatch counter disappeared")?;
            *count = count.checked_sub(value).ok_or("dispatch count decreased")?;
        }
        launches.retain(|_, count| *count != 0);
        Ok(launches)
    }

    fn elapsed(start: Instant) -> f64 {
        start.elapsed().as_secs_f64() * 1e6
    }

    fn measure(o: &Options, input: &Input, policy: Policy) -> Result<Arm> {
        let start = Instant::now();
        let mut gpu = o.open()?;
        let identity = identity(&gpu);
        if gpu.resource_report().total_owned_bytes()? != 0 {
            return Err("backend not initially empty".into());
        }
        let head =
            PreparedInt8Head::upload(&mut gpu, o.v, o.k, &input.codes, &input.scales, policy)?;
        complete(gpu.fence()?, Instant::now())?;
        let loaded = gpu.resource_report();
        let load_peak = gpu.peak_accounted_bytes()?;
        let split = head.spec().is_some();
        let scales = o.v * o.k / 128 * head.spec().map_or(4, |s| s.scale().bytes());
        let rho = if split { o.v * 32 } else { 0 };
        if split != super::screened(o, policy != Policy::Disabled)
            || head.spec().is_some_and(|s| s.scale() != BitplaneScale::F16)
        {
            return Err("required representation not admitted".into());
        }
        let x = gpu.upload_f32(Shape::new(&[o.t, o.k])?, &input.x)?;
        let mut out = gpu.allocate_f32(Shape::new(&[o.t])?)?;
        complete(gpu.fence()?, Instant::now())?;
        let init = elapsed(start);
        // Snapshot the live allocation set before submission, outside steady timing.
        let start = Instant::now();
        head.argmax(&mut gpu, &mut out, &x, o.t, None, None)?;
        let recorded = gpu.resource_report();
        let work = gpu.read_f32_async(&out)?;
        let readback = gpu.resource_report();
        let reference = complete(work, start)?;
        let cold = elapsed(start);
        let mut cycle = |gpu: &mut Device| -> Result<(f64, f64, Vec<f32>)> {
            let start = Instant::now();
            head.argmax(gpu, &mut out, &x, o.t, None, None)?;
            // Finish every dispatch before staging the result. CUDA readback
            // allocates and releases pinned host memory even for a single ID.
            complete(gpu.fence()?, start)?;
            let time = elapsed(start);
            let ids = complete(gpu.read_f32_async(&out)?, start)?;
            let total = elapsed(start);
            if ids != reference {
                return Err("unstable native winners".into());
            }
            Ok((time, total, ids))
        };
        let start = Instant::now();
        for _ in 0..o.warmups {
            cycle(&mut gpu)?;
        }
        let warm = elapsed(start);
        let before = dispatches(&gpu);
        let mut samples = Vec::with_capacity(o.cycles);
        let mut inclusive = Vec::with_capacity(o.cycles);
        let mut ids = Vec::with_capacity(o.cycles);
        for _ in 0..o.cycles {
            let (time, total, winners) = cycle(&mut gpu)?;
            samples.push(time);
            inclusive.push(total);
            ids.push(winners);
        }
        let launches = measured_dispatches(&gpu, before)?;
        let steady = gpu.resource_report();
        let diagnostics = if super::screened(o, split) {
            let mut buffer = gpu.allocate_f32(Shape::new(&[o.t, 3])?)?;
            let start = Instant::now();
            head.argmax(&mut gpu, &mut out, &x, o.t, None, Some(&mut buffer))?;
            if complete(gpu.read_f32_async(&out)?, start)? != reference {
                return Err("diagnostic winners differ".into());
            }
            complete(gpu.read_f32_async(&buffer)?, start)?
        } else {
            vec![]
        };
        let memory = Memory {
            assigned: head.assigned_bytes(),
            loaded,
            load_peak,
            recorded,
            readback,
            steady,
            peak: gpu.peak_accounted_bytes()?,
        };
        Ok(Arm {
            identity,
            hash: input.hash.clone(),
            split,
            scales,
            rho,
            init,
            cold,
            warm,
            samples,
            inclusive,
            ids,
            launches,
            diagnostics,
            memory,
        })
    }

    fn snapshot(r: ResourceReport) -> Result<Value> {
        Ok(
            json!({"resident_weight_bytes":r.resident_weight_bytes,"cache_bytes":r.cache_bytes,
            "scratch_including_pool_bytes":r.scratch_bytes,"branch_bytes":r.staged_branch_bytes,
            "pending_bytes":r.pending_operation_bytes,"pending_operations":r.pending_operations,
            "total_owned_bytes":r.total_owned_bytes()?}),
        )
    }

    pub(super) fn report(o: &Options, arm: &Arm) -> Result<Value> {
        let m = &arm.memory;
        let (median, mad) = statistics(&arm.samples).ok_or("invalid sample")?;
        let (inclusive_median, inclusive_mad) =
            statistics(&arm.inclusive).ok_or("invalid inclusive sample")?;
        let readback: Vec<_> = arm
            .inclusive
            .iter()
            .zip(&arm.samples)
            .map(|(total, head)| total - head)
            .collect();
        let codes = o.v * o.k;
        let screened = super::screened(o, arm.split);
        // Logical payload, not a claim about cache misses or physical DRAM traffic.
        let width = u32::try_from(o.k)?;
        let io_bytes = super::io_size(o);
        let allocations = super::workspace(o, arm.split);
        let tokens = arm
            .diagnostics
            .chunks_exact(3)
            .map(|d| {
                json!({"eligible_tiles":d[0],"verified_tiles":d[1],"exact_fallback":d[2],
                "verified_code_bytes_upper_bound":f64::from(d[1])*8.*f64::from(width),
                "seed_rows":1})
            })
            .collect::<Vec<_>>();
        Ok(
            json!({"identity":arm.identity,"sha256":arm.hash,"representation":if arm.split {"split-f16"} else {"canonical-f32"},
            "initialization_us":arm.init,"cold_us":arm.cold,"warmup_total_us":arm.warm,
            "samples_us":arm.samples,"median_us":median,"mad_us":mad,"ids":arm.ids,"launches":arm.launches,
            "timing_boundary":"argmax_through_completed_fence","readback_us":readback,
            "inclusive_samples_us":arm.inclusive,"inclusive_median_us":inclusive_median,"inclusive_mad_us":inclusive_mad,
            "diagnostics":tokens,"work_per_call":{
                "screened_tiles":if screened {o.t*o.v.div_ceil(8)} else {0},
                "seed_rows":if screened {o.t} else {0},
                "full_projection_rows":if screened {0} else {o.t*o.v}},
            "logical_traffic_bytes":{
                "code_stream":if screened {codes/2} else {codes},"scale_stream":arm.scales,"rho_stream":if screened {arm.rho} else {0},
                "input":4*o.t*o.k,"id_output":4*o.t,"full_logits_write_and_read":if screened {0} else {8*o.t*o.v}},
            "memory":{"codes":codes,"scales":arm.scales,"rho":arm.rho,"assigned":m.assigned,
                "loaded":snapshot(m.loaded)?,"load_peak":m.load_peak,"recorded":snapshot(m.recorded)?,
                "readback":snapshot(m.readback)?,"steady":snapshot(m.steady)?,
                "steady_io_bytes":io_bytes,"steady_pool_bytes":m.steady.scratch_bytes.checked_sub(io_bytes),
                "expected_workspace_bytes":allocations.iter().sum::<u64>(),
                "expected_pool_bytes":super::retained_pool(o, allocations),
                "peak_accounted_bytes":m.peak,"physical_high_water_bytes":null}}),
        )
    }

    pub(crate) fn run(o: &Options) -> Result<()> {
        let mut workloads = Vec::new();
        let screened = super::screened(o, true);
        let auto = Policy::Auto { expected_rows: o.t };
        let mut passed = true;
        for separated in [false, true] {
            let input = generate(o, separated);
            // Each call drops the entire device, pool and head before the next arm.
            let (a, b) = if o.order == "ab" {
                let a = measure(o, &input, Policy::Disabled)?;
                (a, measure(o, &input, auto)?)
            } else {
                let b = measure(o, &input, auto)?;
                (measure(o, &input, Policy::Disabled)?, b)
            };
            let verdict = validate(o, &a, &b, separated);
            passed &= verdict.is_ok();
            let base = statistics(&a.samples).ok_or("invalid baseline")?.0;
            let candidate = statistics(&b.samples).ok_or("invalid candidate")?.0;
            workloads.push(
                json!({"workload":if separated {"separated-correlated"} else {"broad-signed"},
                "disabled":report(o,&a)?,"auto":report(o,&b)?,
                "speedup":(screened && verdict.is_ok()).then_some(base/candidate),
                "latency_ratio":base/candidate,
                "pass":verdict.is_ok(),"failure":verdict.err()}),
            );
        }
        println!(
            "{}",
            json!({"backend":o.backend,"vocab":o.v,"width":o.k,"tokens":o.t,
            "qualification":if screened {"screened-performance"} else {"exact-control"},
            "warmups":o.warmups,"cycles":o.cycles,"order":o.order,"seed":SEED,"workloads":workloads,"pass":passed})
        );
        if !passed {
            return Err("matched qualification failed; see JSON".into());
        }
        Ok(())
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(crate) use native::run;

#[cfg(test)]
mod tests {
    use super::*;

    fn records(backend: &str, tokens: usize) -> (Options, Arm, Arm) {
        let options = Options {
            backend: backend.into(),
            v: 128_000,
            k: 2048,
            t: tokens as u64,
            warmups: 5,
            cycles: 5,
            order: "ab".into(),
        };
        let loaded = ResourceReport {
            resident_weight_bytes: 270_336_000,
            ..ResourceReport::default()
        };
        let memory = |split| {
            let t = options.t;
            let cuda = backend == "cuda:0";
            let (io, pending, work, diagnostic_peak) = if cuda {
                let round = |bytes: u64| bytes.next_power_of_two();
                let full = round(512_000 * t) + round(1000 * t);
                let (work, extra) = match (split, t) {
                    (true, 4..=7) => (round(136_256 * t), 256 + 16 * t),
                    (true, 8..=16) => (round(392_256 * t), 256 + 16 * t),
                    _ => (full, 0),
                };
                (round(8192 * t) + 256, 8 * t, work, extra)
            } else if split && t >= 8 {
                (
                    8196 * t,
                    12 * t,
                    448_064 * t + 8192 * t.next_multiple_of(8),
                    12 * t,
                )
            } else {
                (8196 * t, 12 * t, 513_000 * t, 0)
            };
            let recorded = ResourceReport {
                scratch_bytes: io + work,
                ..loaded
            };
            Memory {
                assigned: 270_336_000,
                loaded,
                load_peak: 270_336_000,
                recorded,
                readback: ResourceReport {
                    pending_operation_bytes: pending,
                    pending_operations: 1,
                    ..recorded
                },
                steady: ResourceReport {
                    scratch_bytes: if cuda { io + work } else { io },
                    ..loaded
                },
                peak: 270_336_000 + io + work + pending + diagnostic_peak,
            }
        };
        let a = Arm {
            identity: json!({"registry":1}),
            hash: json!(["codes", "scales", "activations"]),
            split: false,
            scales: 8_192_000,
            rho: 0,
            cold: 10.,
            warm: 50.,
            init: 100.,
            samples: vec![10., 9., 11., 10., 10.],
            inclusive: vec![20., 19., 21., 20., 20.],
            ids: vec![vec![7.; tokens]; 5],
            launches: expected(&options, false),
            diagnostics: vec![],
            memory: memory(false),
        };
        let mut b = a.clone();
        if tokens >= 8 || (backend == "cuda:0" && tokens >= 4) {
            b.split = true;
            b.scales = 4_096_000;
            b.rho = 4_096_000;
            b.samples = vec![4., 5., 6., 5., 5.];
            b.launches = expected(&options, true);
            b.diagnostics = [16_000., 1., 0.].repeat(tokens);
            b.memory = memory(true);
        }
        (options, a, b)
    }

    #[test]
    fn median_and_median_absolute_deviation() {
        assert_eq!(statistics(&[7., 1., 8., 2., 30.]), Some((7., 5.)));
        assert_eq!(statistics(&[4., 1., 2., 7.]), Some((3., 1.5)));
        assert_eq!(statistics(&[]), None);
    }

    #[test]
    fn reject_invalid_pairs() {
        let (options, a, b) = records("metal", 8);
        let check = |candidate: &Arm| validate(&options, &a, candidate, true);
        assert_eq!(check(&b), Ok(()));
        let changes: &[fn(&mut Arm)] = &[
            |r| r.hash = json!(["different"]),
            |r| r.identity = json!({"registry":2}),
            |r| {
                r.launches.remove("bitplane_screen");
            },
            |r| {
                r.launches.insert("bitplane_exact".into(), 0);
            },
            |r| {
                r.launches.insert("bitplane_linear".into(), 1);
            },
            |r| r.diagnostics[1] = 16_000.,
            |r| r.diagnostics[2] = 1.,
            |r| r.diagnostics.clear(),
            |r| r.ids[3][0] = 8.,
            |r| r.ids[0][0] = f32::NAN,
            |r| r.inclusive.clear(),
            |r| r.inclusive[2] = f64::INFINITY,
            |r| r.inclusive[0] = 3.,
            |r| r.samples[0] = f64::INFINITY,
            |r| r.samples[1] = 0.,
            |r| {
                r.samples.pop();
            },
            |r| r.scales -= 1,
            |r| r.rho -= 1,
            |r| r.memory.assigned += 1,
            |r| r.memory.loaded.resident_weight_bytes += 1,
            |r| r.memory.load_peak += 1,
            |r| r.memory.peak += 1,
            |r| r.memory.peak -= 1,
            |r| r.memory.recorded.cache_bytes = 4,
            |r| r.memory.readback.staged_branch_bytes = 4,
            |r| r.memory.steady.scratch_bytes = 0,
            |r| r.memory.readback.pending_operation_bytes = 0,
            |r| r.memory.recorded.scratch_bytes += 1_000_000,
            |r| r.samples.fill(10.),
            |r| r.samples.fill(11.),
            |r| r.samples = vec![4., 5., 9., 13., 14.],
        ];
        for (i, change) in changes.iter().enumerate() {
            let mut broken = b.clone();
            change(&mut broken);
            assert!(check(&broken).is_err(), "mutation {i}");
        }
    }

    #[test]
    fn exact_controls_require_complete_work_but_never_a_speedup() {
        for backend in ["metal", "cuda:0"] {
            for tokens in [1, 3, 4, 7, 8, 16] {
                let (options, a, mut b) = records(backend, tokens);
                let check = |candidate: &Arm| validate(&options, &a, candidate, true);
                assert_eq!(check(&b), Ok(()));
                b.samples.fill(12.);
                if tokens >= 8 || (backend == "cuda:0" && tokens >= 4) {
                    assert!(check(&b).is_err());
                    continue;
                }
                assert_eq!(check(&b), Ok(()));
                assert_eq!(b.launches.get("packed_linear_gemv"), Some(&5));
                assert_eq!(b.launches, a.launches);
                let mut split = b.clone();
                split.split = true;
                split.scales /= 2;
                split.rho = split.scales;
                assert!(check(&split).is_err());
                for name in [
                    "bitplane_linear",
                    "bitplane_seed",
                    "bitplane_screen",
                    "bitplane_emit",
                ] {
                    b.launches.insert(name.into(), 5);
                    assert!(check(&b).is_err());
                    b.launches.remove(name);
                }
                b.diagnostics = [16_000., 1., 0.].repeat(tokens);
                assert!(check(&b).is_err());
                b.diagnostics.clear();
                b.memory.recorded.scratch_bytes -= 512_000 * options.t;
                assert!(check(&b).is_err());
            }
        }
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn exact_control_reports_full_traffic_without_screen_work() -> crate::Result<()> {
        for (backend, tokens) in [("metal", 7), ("cuda:0", 3)] {
            let (options, a, b) = records(backend, tokens);
            let baseline = native::report(&options, &a)?;
            let candidate = native::report(&options, &b)?;
            assert_eq!(candidate["diagnostics"], json!([]));
            assert_eq!(
                candidate["work_per_call"],
                json!({"seed_rows":0,"screened_tiles":0,"full_projection_rows":128_000*tokens})
            );
            let traffic = &candidate["logical_traffic_bytes"];
            assert_eq!(traffic["code_stream"], 262_144_000);
            assert_eq!(traffic["rho_stream"], 0);
            assert_eq!(traffic["scale_stream"], 8_192_000);
            assert_eq!(traffic["full_logits_write_and_read"], 1_024_000 * tokens);
            assert_eq!(candidate["representation"], "canonical-f32");
            assert_eq!(candidate["memory"]["rho"], 0);
            assert_eq!(candidate["memory"], baseline["memory"]);
        }
        Ok(())
    }

    #[test]
    fn cuda_pool_remains_charged() {
        let (options, a, mut b) = records("cuda:0", 4);
        assert_eq!(validate(&options, &a, &b, true), Ok(()));
        let mut missing_pool = b.clone();
        missing_pool.memory.steady.scratch_bytes -= 256;
        assert!(validate(&options, &a, &missing_pool, true).is_err());

        // A queue-only estimate rounds down one entire bucket even when
        // every snapshot agrees and the reported peak covers the estimate.
        b.memory.recorded.scratch_bytes = 33_024 + 524_288;
        b.memory.readback.scratch_bytes = b.memory.recorded.scratch_bytes;
        b.memory.steady = b.memory.recorded;
        assert!(validate(&options, &a, &b, true).is_err());
    }

    #[test]
    fn full_arenas_include_activation_and_worker_storage() {
        let (mut options, a, mut b) = records("metal", 8);
        b.memory.recorded.scratch_bytes -= 4 * options.k * options.t;
        b.memory.readback.scratch_bytes = b.memory.recorded.scratch_bytes;
        assert!(validate(&options, &a, &b, true).is_err());
        options.t = 9;
        assert_eq!(workspace(&options, true), [4_163_648, 0]);
        options.t = 8;
        assert_eq!(workspace(&options, true), [3_650_048, 0]);
        options.backend = "cuda:0".into();
        assert_eq!(workspace(&options, true), [4_194_304, 0]);
        assert_eq!(workspace(&options, false), [4_194_304, 8192]);
        options.v = 16_384;
        options.k = 8192;
        assert_eq!(workspace(&options, true), [1_048_576, 0]);
    }
}
