//! One native constructor per process. Matched runs compare fresh child processes.

#[path = "../src/cache_args.rs"]
mod cache_args;

use minifield_kernel_cache::KernelCacheConfig;
use serde_json::{Value, json};
use std::process::Command;

type Result<T, E = Box<dyn std::error::Error>> = std::result::Result<T, E>;

fn main() -> Result<()> {
    let (args, config) = cache_args::parse(std::env::args_os().skip(1))?;
    let [flag, device, mode, value] = args.as_slice() else {
        return Err(
            "use --backend metal|cuda:0 and --expect disabled|populated|hit or --rounds N".into(),
        );
    };
    let device = device.to_str().ok_or("invalid backend")?;
    let value = value.to_str().ok_or("invalid mode value")?;
    if flag != "--backend" || !matches!(device, "metal" | "cuda:0") {
        return Err("expected --backend metal or --backend cuda:0".into());
    }
    if !matches!(
        (std::env::consts::OS, device),
        ("macos", "metal") | ("linux", "cuda:0")
    ) {
        return Err("requested native backend isn't available on this platform".into());
    }
    let result = match mode.to_str() {
        Some("--rounds") if config.enabled => matched(device, &config, value.parse()?)?,
        Some("--expect") if matches!(value, "hit" | "populated" | "disabled") => {
            if config.enabled == (value == "disabled") {
                return Err("cache options must agree with the requested route".into());
            }
            probe(device, &config, value)?
        }
        _ => return Err("invalid expectation or missing --kernel-cache for --rounds".into()),
    };
    serde_json::to_writer(std::io::stdout().lock(), &result)?;
    println!();
    Ok(())
}

fn matched(device: &str, config: &KernelCacheConfig, rounds: usize) -> Result<Value> {
    if rounds < 6 {
        return Err("at least six matched rounds required".into());
    }
    let executable = std::env::current_exe()?;
    let sample = |expected: &str| -> Result<Value> {
        let mut command = Command::new(&executable);
        command.args(["--backend", device, "--expect", expected]);
        if expected != "disabled" {
            command
                .arg("--kernel-cache")
                .arg(&config.directory)
                .arg("--kernel-cache-max-mb")
                .arg((config.max_bytes >> 20).to_string());
        }
        let start = std::time::Instant::now();
        let output = command.output()?;
        let wall = start.elapsed().as_secs_f64();
        if !output.status.success() {
            return Err(format!(
                "{expected} probe failed ({}): {}",
                output.status,
                String::from_utf8_lossy(&output.stderr)
            )
            .into());
        }
        let mut record: Value = serde_json::from_slice(&output.stdout)?;
        record["process_wall_seconds"] = json!(wall);
        Ok(record)
    };

    // Prime both variants before timing. Keep the full readback only once.
    let baseline = sample("disabled")?;
    let paired = |expected| -> Result<Value> {
        let mut record = sample(expected)?;
        evidence::parity(&baseline["evidence"], &record["evidence"])?;
        record
            .as_object_mut()
            .ok_or("invalid probe record")?
            .remove("evidence");
        Ok(record)
    };
    let population = paired("populated")?;
    let warm_hit = paired("hit")?;
    let mut samples = Vec::new();
    for round in 0..rounds {
        let mut order = ["disabled", "hit"];
        if round % 2 != 0 {
            order.reverse();
        }
        samples.push([paired(order[0])?, paired(order[1])?]);
    }
    let mut result = json!({"rounds":samples});
    result["priming"] = Value::Array(vec![baseline, population, warm_hit]);
    Ok(result)
}

#[cfg(not(any(
    all(target_os = "macos", feature = "metal"),
    all(target_os = "linux", feature = "cuda")
)))]
fn probe(_: &str, _: &KernelCacheConfig, _: &str) -> Result<Value> {
    Err("build with --features metal on macOS or --features cuda on Linux".into())
}

mod evidence {
    use super::{Result, Value};

    pub(super) fn parity(reference: &Value, observed: &Value) -> Result<()> {
        if reference.is_null() || reference != observed {
            return Err("device, workload, dispatches, output bits or first argmax changed".into());
        }
        Ok(())
    }

    #[cfg(any(
        test,
        all(target_os = "macos", feature = "metal"),
        all(target_os = "linux", feature = "cuda")
    ))]
    pub(super) use validation::{N, argmax, dispatch, validate};

    #[cfg(any(
        test,
        all(target_os = "macos", feature = "metal"),
        all(target_os = "linux", feature = "cuda")
    ))]
    mod validation {
        use super::Result;
        use minifield_kernel_cache::{CacheRoute, KernelCacheReport};
        use std::collections::BTreeMap;

        pub(crate) const N: usize = 37;
        type Counts = BTreeMap<&'static str, u64>;

        pub(crate) fn validate(
            device: &str,
            api: &str,
            ordinal: Option<u32>,
            expected: &str,
            report: &KernelCacheReport,
        ) -> Result<&'static str> {
            let route = match report.route {
                CacheRoute::Hit => "hit",
                CacheRoute::Populated => "populated",
                CacheRoute::Disabled => "disabled",
                CacheRoute::Bypass => return Err("cache bypassed".into()),
            };
            let hit = report.route == CacheRoute::Hit;
            let count = report.registered_kernels;
            let complete = match (device, api, ordinal) {
                ("cuda:0", "cuda", Some(0)) => {
                    report.source_compiles == usize::from(!hit)
                        && report.nvrtc_opens == usize::from(!hit)
                        && report.module_loads == 1
                        && report.cached_modules == usize::from(hit)
                        && report.resolved_functions == count
                }
                ("metal", "metal", None) => {
                    report.source_compiles == usize::from(report.route == CacheRoute::Disabled)
                        && report.archive_pipelines == if hit { count } else { 0 }
                }
                _ => false,
            };
            if route != expected
                || !complete
                || count == 0
                || report.architecture.is_empty()
                || report.driver_or_os.is_empty()
            {
                return Err(format!(
                    "expected {device} {expected}, got {api} {ordinal:?} {report:?}"
                )
                .into());
            }
            Ok(route)
        }

        pub(crate) fn dispatch(
            before: &Counts,
            mut after: Counts,
            expected: &str,
        ) -> Result<Counts> {
            for (key, count) in before {
                let observed = after.get_mut(key).ok_or("missing dispatch counter")?;
                *observed = observed
                    .checked_sub(*count)
                    .ok_or("dispatch count decreased")?;
            }
            after.retain(|_, count| *count != 0);
            if after.len() != 1 || after.get(expected) != Some(&1) {
                return Err(format!("expected one {expected} launch, got {after:?}").into());
            }
            Ok(after)
        }

        pub(crate) fn argmax(scores: &[f32], tokens: usize) -> Result<Vec<usize>> {
            if scores.len() != N * tokens || !scores.iter().all(|x| x.is_finite()) {
                return Err("incomplete or nonfinite native output".into());
            }
            scores
                .chunks_exact(N)
                .map(|row| {
                    if row.iter().all(|x| x.total_cmp(&row[0]).is_eq()) {
                        return Err("constant native output".into());
                    }
                    Ok((1..N).fold(0, |best, i| if row[i] > row[best] { i } else { best }))
                })
                .collect()
        }
    }
}

#[cfg(any(
    all(target_os = "macos", feature = "metal"),
    all(target_os = "linux", feature = "cuda")
))]
use native::probe;

#[cfg(any(
    all(target_os = "macos", feature = "metal"),
    all(target_os = "linux", feature = "cuda")
))]
mod native {
    use super::{
        KernelCacheConfig, Result, Value,
        evidence::{N, argmax, dispatch, validate},
        json,
    };
    #[cfg(target_os = "linux")]
    use minifield_backend_cuda::CudaBackend as Backend;
    #[cfg(target_os = "macos")]
    use minifield_backend_metal::MetalBackend as Backend;
    use minifield_engine_api::{
        AllocationClass, CompletionPoll, InferenceCompletion, InferenceOps, ResourceLimits, Shape,
    };
    use std::time::{Duration, Instant};

    pub(super) fn probe(device: &str, config: &KernelCacheConfig, expected: &str) -> Result<Value> {
        let limits = ResourceLimits {
            max_allocation_bytes: 64 << 20,
            max_total_bytes: 256 << 20,
            max_pending_operations: 64,
        };
        let started = Instant::now();
        #[cfg(target_os = "linux")]
        let mut backend = Backend::new_on_device_with_kernel_cache(91, 0, limits, config)?;
        #[cfg(target_os = "macos")]
        let mut backend = Backend::new_with_kernel_cache(91, limits, config)?;
        let construction_seconds = started.elapsed().as_secs_f64();
        let report = backend.kernel_cache_report();
        let info = backend.device_info();
        #[cfg(target_os = "linux")]
        let (implementation, ordinal, registry_id) =
            ("native_cuda", Some(info.ordinal), None::<u64>);
        #[cfg(target_os = "macos")]
        let (implementation, ordinal, registry_id) = ("native_metal", None, Some(info.registry_id));
        let route = validate(device, info.api, ordinal, expected, report)?;
        let mut record = json!({
            "construction_seconds":construction_seconds, "route":route,
            "source_compiles":report.source_compiles,"nvrtc_opens":report.nvrtc_opens,
            "cached_modules":report.cached_modules,"module_loads":report.module_loads,
            "resolved_functions":report.resolved_functions,"archive_pipelines":report.archive_pipelines,
            "evidence":{
                "implementation":implementation,"api":info.api,"device":info.name,
                "ordinal":ordinal,"registry_id":registry_id,"architecture":report.architecture,
                "driver_or_os":report.driver_or_os,"registered_kernels":report.registered_kernels,
            }
        });
        let mut workloads = Vec::new();
        for k in [128, 256, 384] {
            for t in [1, 7, 8, 9, 47, 345] {
                let activations: Vec<_> = (0_u8..23)
                    .map(|i| f32::from((i * 7) % 23) / 16.0 - 0.6875)
                    .cycle()
                    .take(t * k)
                    .collect();
                let input = backend.upload_f32(shape(t, k)?, &activations)?;
                for format in [Format::Dense, Format::Ternary, Format::Nf4, Format::Int8] {
                    if t == 1 || !matches!(format, Format::Dense) {
                        workloads.push(workload(&mut backend, &input, format, t, k)?);
                    }
                }
            }
        }
        record["evidence"]["workloads"] = Value::Array(workloads);
        Ok(record)
    }

    fn shape(rows: usize, cols: usize) -> Result<Shape> {
        Ok(Shape::new(&[rows.try_into()?, cols.try_into()?])?)
    }

    #[derive(Clone, Copy, serde::Serialize)]
    #[serde(rename_all = "lowercase")]
    enum Format {
        Dense,
        Ternary,
        Nf4,
        Int8,
    }

    fn workload(
        backend: &mut Backend,
        input: &<Backend as InferenceOps>::Buffer,
        format: Format,
        t: usize,
        k: usize,
    ) -> Result<Value> {
        let mut out = backend.allocate_f32(shape(t, N)?)?;
        let (before, expected) = if matches!(format, Format::Dense) {
            let values: Vec<_> = (0_u8..17)
                .map(|i| f32::from((i * 3) % 17) / 8.0 - 1.0)
                .cycle()
                .take(N * k)
                .collect();
            let weight = backend.upload_f32(shape(N, k)?, &values)?;
            let snapshot = backend.dispatch_counts();
            backend.linear(&mut out, input, &weight)?;
            (snapshot, "dense_linear_gemv")
        } else {
            // Low bits first. No reserved ternary 3 or signed -128.
            let pattern: &[u8] = match format {
                Format::Ternary => &[0x24, 0x49, 0x92, 0x86, 0x18],
                Format::Nf4 => &[0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x7f],
                Format::Int8 => &[129, 255, 7, 19, 0, 127, 197],
                Format::Dense => unreachable!(),
            };
            let cols = k / match format {
                Format::Ternary => 4,
                Format::Nf4 => 2,
                _ => 1,
            };
            let bytes: Vec<_> = pattern.iter().copied().cycle().take(N * cols).collect();
            let codes =
                backend.upload_u8_classified(shape(N, cols)?, &bytes, AllocationClass::Weight)?;
            let groups: Vec<_> = [0.0625, 0.125, 0.25, 0.03125, 0.5]
                .into_iter()
                .cycle()
                .take(N * k / 128)
                .collect();
            let scales = backend.upload_f32(shape(N, k / 128)?, &groups)?;
            let snapshot = backend.dispatch_counts();
            backend.packed_linear(&mut out, input, &codes, &scales)?;
            (
                snapshot,
                if t < 8 {
                    "packed_linear_gemv"
                } else {
                    "packed_linear_mma"
                },
            )
        };
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut readback = backend.read_f32_async(&out)?;
        let scores = loop {
            let poll = readback.poll_step();
            if Instant::now() >= deadline {
                return Err("native readback timed out".into());
            }
            match poll {
                CompletionPoll::Ready(result) => break result?,
                CompletionPoll::Pending => std::thread::sleep(Duration::from_millis(1)),
            }
        };
        let counts = dispatch(&before, backend.dispatch_counts(), expected)?;
        let winners = argmax(&scores, t)?;
        let bits: Vec<_> = scores.into_iter().map(f32::to_bits).collect();
        Ok(
            json!({"format":format, "t":t, "n":N, "k":k, "dispatch_counts":counts,
            "argmax":winners, "output_bits":bits}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::evidence::*;
    use minifield_kernel_cache::{CacheRoute, KernelCacheReport};
    use serde_json::json;
    use std::collections::BTreeMap;

    #[test]
    fn kernel_cache_requires_complete_native_load_without_source_work() {
        let mut report = KernelCacheReport {
            route: CacheRoute::Hit,
            cached_modules: 1,
            module_loads: 1,
            resolved_functions: 3,
            registered_kernels: 3,
            architecture: "sm_86".into(),
            driver_or_os: "12000".into(),
            ..KernelCacheReport::default()
        };
        let cuda = |r: &KernelCacheReport| validate("cuda:0", "cuda", Some(0), "hit", r);
        assert!(cuda(&report).is_ok());
        assert!(validate("cuda:0", "cuda", Some(1), "hit", &report).is_err());
        assert!(validate("cuda:0", "wgpu", Some(0), "hit", &report).is_err());
        report.nvrtc_opens = 1;
        assert!(cuda(&report).is_err());
        report.nvrtc_opens = 0;
        report.resolved_functions = 2;
        assert!(cuda(&report).is_err());
        report.resolved_functions = 0;
        report.cached_modules = 0;
        report.module_loads = 0;
        report.archive_pipelines = 2;
        let metal = |r: &KernelCacheReport| validate("metal", "metal", None, "hit", r);
        assert!(metal(&report).is_err());
        report.archive_pipelines = 3;
        assert!(metal(&report).is_ok());
        report.source_compiles = 1;
        assert!(metal(&report).is_err());
        report.route = CacheRoute::Populated;
        assert!(metal(&report).is_err());
    }

    #[test]
    fn kernel_cache_rejects_fallback_and_incomplete_work() {
        let expected = "packed_linear_mma";
        for counts in [
            BTreeMap::new(),
            BTreeMap::from([("packed_linear", 1)]),
            BTreeMap::from([(expected, 2)]),
        ] {
            assert!(dispatch(&BTreeMap::new(), counts, expected).is_err());
        }
        let mut scores = [0.0; N];
        scores[2] = 1.0;
        scores[3] = 1.0;
        assert_eq!(argmax(&scores, 1).ok(), Some(vec![2]));
        assert!(argmax(&scores, 2).is_err());
        scores[1] = f32::NAN;
        assert!(argmax(&scores, 1).is_err());
    }

    #[test]
    fn kernel_cache_rejects_one_changed_bit_even_with_identical_prediction() {
        let reference = json!({"output_bits":[0,1065353216],"argmax":[1]});
        let mut observed = reference.clone();
        assert!(parity(&reference, &observed).is_ok());
        observed["output_bits"][0] = json!(1);
        assert!(parity(&reference, &observed).is_err());
    }
}
