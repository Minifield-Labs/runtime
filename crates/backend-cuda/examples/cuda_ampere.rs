//! Matched, synchronized CUDA qualification. Run in release mode on Linux.
//! `packed` compares greedy replay with eager CUDA using the same `Int8G64` cache.
//! `graph` and `combined` check F32 paged fallback, not graph throughput.
//! Memory peaks are cumulative for each model backend and separately for each
//! projection shape's fresh backend pair, including setup, readbacks and warmup.
#![allow(
    clippy::expect_used,
    clippy::cast_precision_loss,
    clippy::similar_names
)]

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("cuda_ampere requires Linux and native CUDA");
    std::process::exit(2);
}
#[cfg(target_os = "linux")]
#[path = "ampere/fixture.rs"]
mod fixture;
#[cfg(target_os = "linux")]
fn main() {
    linux::compare();
}

#[cfg(target_os = "linux")]
mod linux {
    use super::fixture::{
        Assets, Bound, OPS, Op, Projection, Run, finish, first, play, play_observed,
    };
    use minifield_backend_cpu::CpuBackend;
    use minifield_backend_cuda::{CudaBackend, CudaGraphStats, CudaOptions};
    use minifield_engine_api::{InferenceOps, KvOptions, KvPrecision, ResourceLimits};
    use minifield_executor_core::session::ResidentModel;
    use serde_json::{Value, json};
    use std::{cell::RefCell, collections::BTreeMap, rc::Rc, time::Instant};

    type Counts = BTreeMap<&'static str, u64>;
    const LIMITS: ResourceLimits = ResourceLimits {
        max_allocation_bytes: 256 << 20,
        max_total_bytes: 2 << 30,
        max_pending_operations: 256,
    };
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Case {
        Dp4a,
        Mma,
        Graph,
        Combined,
        Packed,
    }
    impl Case {
        fn name(self) -> &'static str {
            match self {
                Self::Dp4a => "dp4a",
                Self::Mma => "mma",
                Self::Graph => "graph",
                Self::Combined => "combined",
                Self::Packed => "packed",
            }
        }
        fn options(self) -> CudaOptions {
            CudaOptions {
                int8_decode: matches!(self, Self::Dp4a | Self::Combined),
                int8_prefill: matches!(self, Self::Mma | Self::Combined),
                decode_graph: matches!(self, Self::Graph | Self::Combined | Self::Packed),
            }
        }
        fn projections(self) -> &'static [usize] {
            match self {
                Self::Dp4a => &[1, 4],
                Self::Mma => &[16, 47, 128, 345],
                Self::Graph | Self::Combined | Self::Packed => &[],
            }
        }
        fn math(self) -> &'static str {
            match self {
                Self::Dp4a => "group-128 signed INT8 DP4A dots, F32 group accumulation, T=1..4",
                Self::Mma => "group-128 signed INT8 m16n8k32 dots, F32 group accumulation, T>=16",
                Self::Graph => "F32 activations, graph requested, paged KV eager fallback",
                Self::Packed => "F32 activations, Int8G64 full and sliding KV, greedy graph replay",
                Self::Combined => {
                    "group-128 signed INT8 DP4A and m16n8k32, graph requested, paged KV eager fallback"
                }
            }
        }
    }
    struct Args {
        case: Case,
        warmups: usize,
        cycles: usize,
        prompt: usize,
        steps: usize,
    }
    impl Args {
        fn parse() -> Self {
            let mut flags = BTreeMap::new();
            let mut args = std::env::args().skip(1);
            while let Some(key) = args.next() {
                let value = args.next().expect("missing option value");
                assert!(flags.insert(key, value).is_none(), "duplicate option");
            }
            let case = match flags.remove("--compare").as_deref() {
                Some("dp4a") => Case::Dp4a,
                Some("mma") => Case::Mma,
                Some("graph") => Case::Graph,
                Some("combined") => Case::Combined,
                Some("packed") => Case::Packed,
                _ => panic!("expected --compare dp4a, mma, graph, combined or packed"),
            };
            let auto_prompt = case == Case::Packed && !flags.contains_key("--prompt");
            let mut number = |key: &str, min, max| {
                let n: usize = flags
                    .remove(key)
                    .expect("missing option")
                    .parse()
                    .expect("unsigned count");
                assert!((min..=max).contains(&n), "out of range: {key}");
                n
            };
            let steps = number(
                "--steps",
                if case.options().decode_graph { 7 } else { 2 },
                4095,
            );
            let prompt = if case == Case::Packed {
                packed_prompt((!auto_prompt).then(|| number("--prompt", 1, 4094)), steps)
            } else {
                number(
                    "--prompt",
                    if case.options().int8_prefill { 16 } else { 1 },
                    4094,
                )
            };
            let result = Self {
                case,
                warmups: number("--warmups", 2, 100),
                cycles: number("--cycles", 5, 200),
                prompt,
                steps,
            };
            assert!(
                flags.is_empty() && result.prompt + result.steps <= 4096,
                "unknown option or excess context"
            );
            result
        }
    }

    fn packed_prompt(requested: Option<usize>, steps: usize) -> usize {
        // 15 and 31 complete 64-row pages fit in one and two 2 MiB mappings.
        // Use these bounds to choose the workload, not to count physical growth.
        let prompt = requested.unwrap_or_else(|| {
            if steps >= 72 {
                890
            } else {
                (975 - steps).min(958)
            }
        });
        assert!(
            prompt + 1 < 960 && (962..=1984).contains(&(prompt + steps)),
            "packed needs one growth with replay before and after"
        );
        prompt
    }

    fn distribution(mut xs: Vec<f64>) -> Value {
        assert!(xs.len() >= 5 && xs.iter().all(|x| x.is_finite() && *x > 0.));
        xs.sort_by(f64::total_cmp);
        let n = xs.len();
        let median = |v: &[f64]| f64::midpoint(v[n / 2], v[(n - 1) / 2]);
        let mid = median(&xs);
        let mut dev: Vec<_> = xs.iter().map(|x| (x - mid).abs()).collect();
        dev.sort_by(f64::total_cmp);
        json!({"median":mid,"mad":median(&dev),"min":xs[0],"max":xs[n-1]})
    }
    fn summarize(case: Case, samples: &[Value], keys: &[&str]) -> Value {
        let mut result = json!({});
        for arm in ["default", case.name()] {
            for &key in keys {
                result[arm][key] = distribution(
                    samples
                        .iter()
                        .map(|v| v[arm][key].as_f64().expect("numeric sample"))
                        .collect(),
                );
            }
        }
        result
    }
    fn paired(args: &Args, mut measure: impl FnMut(usize) -> Value) -> (Vec<Value>, Vec<Value>) {
        let mut warm = Vec::new();
        let mut samples = Vec::new();
        for i in 0..args.warmups + args.cycles {
            let names = ["default", args.case.name()];
            let mut record = json!({"first":names[i%2]});
            for arm in [i % 2, 1 - i % 2] {
                record[names[arm]] = measure(arm);
            }
            if i < args.warmups {
                warm.push(record);
            } else {
                samples.push(record);
            }
        }
        (warm, samples)
    }

    fn errors(base: &[f32], got: &[f32], width: usize, oracle: Option<&[f32]>) -> Value {
        assert_eq!(base.len(), got.len());
        assert!(!base.is_empty() && base.len() % width == 0);
        if let Some(q) = oracle {
            assert_eq!(q.len(), base.len());
        }
        let mut absolute = 0_f32;
        let mut relative = 0_f64;
        let mut at_zero = 0_f32;
        for (a, b) in base.chunks_exact(width).zip(got.chunks_exact(width)) {
            assert_eq!(first(a), first(b), "changed decision");
        }
        for (i, (&a, &b)) in base.iter().zip(got).enumerate() {
            let err = (a - b).abs();
            absolute = absolute.max(err);
            if a == 0. {
                at_zero = at_zero.max(err);
            } else {
                relative = relative.max(f64::from(err) / f64::from(a.abs()));
            }
            assert!(err <= 0.02 + 0.02 * a.abs(), "drift at {i}: {a} vs {b}");
            if let Some(q) = oracle {
                let tol = 3e-4 + 3e-4 * q[i].abs();
                assert!(
                    (q[i] - b).abs() <= tol && err <= (q[i] - a).abs() + tol,
                    "integer oracle mismatch at {i}"
                );
            }
        }
        json!({"max_absolute":absolute,"max_relative_nonzero":relative,"max_absolute_at_zero":at_zero})
    }

    struct Arm {
        options: CudaOptions,
        backend: Rc<RefCell<CudaBackend>>,
        model: ResidentModel<CudaBackend>,
        init: f64,
    }
    impl Arm {
        fn new(assets: &Assets, options: CudaOptions, capacity: u64) -> Self {
            Self::with_kv(assets, options, capacity, KvOptions::default())
        }
        fn with_kv(assets: &Assets, options: CudaOptions, capacity: u64, kv: KvOptions) -> Self {
            let start = Instant::now();
            let gpu = CudaBackend::new_on_device_with_options(
                21 + u64::from(options.int8_decode)
                    + 2 * u64::from(options.int8_prefill)
                    + 4 * u64::from(options.decode_graph),
                0,
                LIMITS,
                options,
            )
            .expect("native CUDA device zero");
            let info = gpu.device_info();
            assert!((info.compute_major, info.compute_minor) >= (8, 6));
            let backend = Rc::new(RefCell::new(gpu));
            let model = assets.load_with_kv(backend.clone(), capacity, kv);
            Self {
                options,
                backend,
                model,
                init: start.elapsed().as_secs_f64(),
            }
        }
        fn run(&self, ids: &[u32], steps: usize, inspect: bool) -> (Run, Vec<Counts>, Value) {
            self.backend.borrow().reset_dispatch_counts();
            let start = self.backend.borrow().graph_stats();
            let mut phases = Vec::with_capacity(2);
            let mut stats = Vec::with_capacity(2);
            let run = play(&self.model, ids, steps, inspect, || {
                let gpu = self.backend.borrow();
                phases.push(gpu.dispatch_counts());
                stats.push(gpu.graph_stats());
                gpu.reset_dispatch_counts();
            });
            let end = self.backend.borrow().graph_stats();
            let before = &stats[0];
            let after = &stats[1];
            assert_eq!(start.launches, before.launches);
            assert_eq!(start.captures, before.captures);
            assert_eq!(end.live_executables, 0);
            let launches = after.launches - before.launches;
            let captures = after.captures - before.captures;
            let hits = after.hits - before.hits;
            let writes = after.control_updates - before.control_updates;
            let destroyed = end.destroyed - start.destroyed;
            let direct = after.direct_launches - before.direct_launches;
            let n = steps as u64;
            // Both arms contain paged attention. Changing page bindings preclude replay.
            require_model(&phases[0], ids.len(), 1, self.options);
            require_model(&phases[1], 1, n, self.options);
            assert_eq!(
                (launches, hits, writes, captures, destroyed),
                (0, 0, 0, 0, 0)
            );
            assert!(direct > 0);
            assert_eq!(after.live_executables, 0);
            assert!(after.inventory.is_empty());
            assert!(!phases[1].keys().any(|k| k.starts_with("greedy_")));
            assert_eq!(phases[1]["causal_conv_fused"], n);
            let proof = json!({
                "requested": self.options.decode_graph, "execution": "eager",
                "paged_kv_fallback": self.options.decode_graph,
                "launches": launches, "captures": captures, "hits": hits,
                "hit_ratio": hits as f64/n as f64, "control_updates": writes,
                "direct_launches": direct, "destroyed": destroyed,
                "live_after_drop": end.live_executables, "last_inventory": after.inventory
            });
            (run, phases, proof)
        }
    }

    #[derive(Default)]
    struct Events {
        capture_steps: Vec<usize>,
        growth_steps: Vec<usize>,
        growth_bytes: u64,
    }

    impl Events {
        fn observe(&mut self, step: usize, prior: &CudaGraphStats, now: &CudaGraphStats) {
            if now.captures != prior.captures {
                assert_eq!(now.captures - prior.captures, 1);
                self.capture_steps.push(step);
            }
            let [full, sliding] = now.packed_physical_bytes;
            if step == 1 {
                // The first launch establishes the session's mapping baseline.
                assert_eq!([full, sliding], [2 << 20; 2]);
                return;
            }
            let [old_full, old_sliding] = prior.packed_physical_bytes;
            assert_eq!(sliding, old_sliding);
            if full != old_full {
                self.growth_bytes += full.checked_sub(old_full).expect("full KV shrank");
                self.growth_steps.push(step);
            }
        }
    }

    fn packed_run(arm: &Arm, ids: &[u32], steps: usize, inspect: bool) -> (Run, Value, Events) {
        let requested = arm.options.decode_graph;
        let mut events = Events::default();
        let mut before = CudaGraphStats::default();
        let mut after = CudaGraphStats::default();
        let run = play_observed(&arm.model, ids, steps, inspect, |step| {
            let gpu = arm.backend.borrow();
            if step == 0 {
                before = gpu.graph_stats();
                gpu.reset_dispatch_counts();
            } else {
                let now = gpu.graph_stats();
                if inspect && requested {
                    let prior = if step == 1 { &before } else { &after };
                    assert_eq!(now.launches - prior.launches, 1);
                    assert_eq!(now.control_updates - prior.control_updates, 1);
                    events.observe(step, prior, &now);
                }
                after = now;
            }
        });
        let gpu = arm.backend.borrow();
        let end = gpu.graph_stats();
        let counts = gpu.dispatch_counts();
        let launches = after.launches - before.launches;
        let captures = after.captures - before.captures;
        let hits = after.hits - before.hits;
        let updates = after.control_updates - before.control_updates;
        let direct = after.direct_launches - before.direct_launches;
        let n = steps as u64;
        assert_eq!(end.live_executables, 0);
        assert_eq!(end.destroyed - before.destroyed, captures);
        assert_eq!(counts["argmax_rows"], n);
        assert_eq!(counts["causal_conv_fused"], n);
        assert!(!counts.keys().any(|k| k.starts_with("int8_")));
        if requested {
            assert_eq!(
                (launches, updates, captures, hits, direct),
                (n, n, 2, n - 2, 0)
            );
            assert_eq!(after.live_executables, 1);
            assert_eq!(counts["greedy_packed_gather"], n);
            assert_eq!(counts["greedy_kv_append_int8"], 2 * n);
            assert_eq!(counts["greedy_attention_flash_int8"], 2 * n);
        } else {
            assert_eq!((launches, updates, captures, hits), (0, 0, 0, 0));
            assert!(direct > 0);
            assert_eq!(counts["packed_gather"], n);
            assert_eq!(counts["kv_append_int8_indirect"], 2 * n);
            assert_eq!(counts["attention_flash_int8"], 2 * n);
        }
        let proof = json!({
            "requested":requested,"launches":launches,"captures":captures,"hits":hits,
            "control_updates":updates,"direct_launches":direct,"live_after_drop":end.live_executables
        });
        (run, proof, events)
    }

    fn packed_bench(args: &Args, ids: &[u32], arms: &[Arm; 2]) -> Value {
        let steps = args.steps;
        let (base, eager, _) = packed_run(&arms[0], ids, steps, true);
        let (candidate, graph, events) = packed_run(&arms[1], ids, steps, true);
        let cursor = candidate.history.len();
        assert_eq!(cursor, ids.len() + steps);
        assert_eq!(base.history.len(), cursor);
        let token_mismatches = base.history[ids.len()..]
            .iter()
            .zip(&candidate.history[ids.len()..])
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(token_mismatches, 0);
        let mut compared = 0;
        let mut logit_mismatches = 0;
        let mut max_diff = 0_f32;
        assert_eq!(base.logits.len(), steps + 1);
        assert_eq!(candidate.logits.len(), steps + 1);
        for (a, b) in base.logits.iter().zip(&candidate.logits) {
            assert_eq!((a.len(), b.len()), (128, 128));
            for (&x, &y) in a.iter().zip(b) {
                assert!(x.is_finite() && y.is_finite());
                compared += 1;
                let diff = (x - y).abs();
                logit_mismatches += usize::from(diff > 0.);
                max_diff = max_diff.max(diff);
            }
        }
        assert_eq!(logit_mismatches, 0);
        let wraps: Vec<_> = (1..=steps)
            .filter(|step| (ids.len() + step - 1) % Assets::WINDOW == 0)
            .collect();
        assert!(!wraps.is_empty());
        assert_eq!(events.growth_bytes, 2 << 20);
        assert_eq!(events.growth_steps.len(), 1);
        let growth = events.growth_steps[0];
        assert!((3..steps).contains(&growth));
        assert_eq!(events.capture_steps, [1, growth]);
        let evidence = json!({
            "default":{"graph":eager},"packed":{"graph":graph},"decoded_steps":steps,
            "token_mismatches":token_mismatches,"compared_logits":compared,
            "logit_mismatches":logit_mismatches,"max_logit_diff":max_diff,
            "vocab_size":128,"cursor":cursor,"window":Assets::WINDOW,"wrap_steps":wraps,
            "capture_steps":events.capture_steps,"growth_steps":events.growth_steps,
            "growth_bytes":events.growth_bytes
        });

        let (warm, samples) = paired(args, |arm| {
            let (run, proof, _) = packed_run(&arms[arm], ids, steps, false);
            assert_eq!(run.history, base.history);
            let decode_s = run.decode.as_secs_f64();
            // Exclude the same two completed steps on both sides for steady rates.
            let steady_s = run
                .completed
                .iter()
                .enumerate()
                .filter(|(i, _)| !events.capture_steps.contains(&(i + 1)))
                .map(|(_, elapsed)| elapsed.as_secs_f64())
                .sum::<f64>();
            json!({
                "decode_s":decode_s,"decode_tok_s":steps as f64 / decode_s,"graph":proof,
                "steady_steps":steps-2,"steady_decode_tok_s":(steps-2) as f64 / steady_s
            })
        });
        let mut summary = summarize(
            args.case,
            &samples,
            &["decode_s", "decode_tok_s", "steady_decode_tok_s"],
        );
        summary["paired_packed_over_default_tok_s"] = distribution(
            samples
                .iter()
                .map(|pair| {
                    pair["packed"]["decode_tok_s"]
                        .as_f64()
                        .expect("packed rate")
                        / pair["default"]["decode_tok_s"]
                            .as_f64()
                            .expect("eager rate")
                })
                .collect(),
        );
        json!({"correctness":evidence,"timed":true,"warmup":warm,"pairs":samples,"summary":summary})
    }

    // Conv in/out, FFN pair/down, attention Q/KV/O, final FFN pair/down and LM.
    // Only the final FFN and LM prune the prompt to one row.
    fn require_model(counts: &Counts, t: usize, steps: u64, options: CudaOptions) {
        // The 128-way vocabulary projection never quantizes its activation.
        let mut expected = Counts::from([("packed_linear_gemv_k4", steps)]);
        for (rows, n, pair) in [
            (t, 3072, false),
            (t, 1024, false),
            (t, 3072, true),
            (t, 1024, false),
            (t, 1024, false),
            (t, 512, true),
            (t, 1024, false),
            (1, 3072, true),
            (1, 1024, false),
        ] {
            let name = if rows >= 16 && options.int8_prefill {
                *expected.entry("int8_quantize").or_default() += steps;
                if pair {
                    "int8_pair_mma"
                } else {
                    "int8_linear_mma"
                }
            } else if rows <= 4 && options.int8_decode {
                *expected.entry("int8_quantize").or_default() += steps;
                if pair {
                    "int8_pair_dp4a"
                } else {
                    "int8_linear_dp4a"
                }
            } else if rows >= 8 {
                if pair {
                    "packed_pair_mma"
                } else {
                    "packed_linear_mma"
                }
            } else if rows <= 4 && n <= 2048 {
                if pair {
                    "packed_pair_gemv_k4"
                } else {
                    "packed_linear_gemv_k4"
                }
            } else if pair {
                "packed_pair_gemv"
            } else {
                "packed_linear_gemv"
            };
            *expected.entry(name).or_default() += steps;
        }
        expected.insert("packed_gather", steps);
        expected.insert("argmax_rows", steps);
        let actual: Counts = counts
            .iter()
            .filter(|(name, _)| {
                name.starts_with("packed_")
                    || **name == "greedy_packed_gather"
                    || name.starts_with("int8_")
                    || name.starts_with("argmax_")
            })
            .map(|(&k, &v)| (k, v))
            .collect();
        assert_eq!(actual, expected, "wrong model launches");
    }
    #[allow(clippy::too_many_lines)]
    fn model_bench(args: &Args, ids: &[u32], arms: &[Arm; 2], cpu: &Run, assets: &Assets) -> Value {
        let controls = arms.each_ref().map(|arm| arm.run(ids, args.steps, true));
        for (run, _, _) in &controls {
            assert_eq!(run.history, cpu.history);
            assert_eq!(run.logits.len(), args.steps + 1);
        }
        let scores = |run: &Run| run.logits.concat();
        let reference = scores(cpu);
        let off = scores(&controls[0].0);
        let on = scores(&controls[1].0);
        let mut evidence = json!({"cpu":errors(&reference,&on,128,None),"cuda":errors(&off,&on,128,None),"history":cpu.history,"first_maxima":cpu.logits.iter().map(|row|first(row)).collect::<Vec<_>>()});
        if args.case.options().decode_graph {
            evidence["paged_kv_fallback"] = controls[1].2.clone();
            evidence["prompt_dispatch"] = json!(controls[1].1[0]);
            evidence["decode_dispatch"] = json!(controls[1].1[1]);
            let strict = |base: &[f32]| {
                assert_eq!(base.len(), on.len());
                assert!(
                    base.iter()
                        .zip(&on)
                        .all(|(&a, &b)| (a - b).abs() <= 3e-4 + 3e-4 * a.abs())
                );
            };
            if args.case == Case::Combined {
                let eager = Arm::new(
                    assets,
                    CudaOptions {
                        decode_graph: false,
                        ..args.case.options()
                    },
                    (ids.len() + args.steps) as u64,
                );
                let (run, phases, proof) = eager.run(ids, args.steps, true);
                assert_eq!(run.history, cpu.history);
                let same = scores(&run);
                strict(&same);
                evidence["eager_int8"] = json!({"error":errors(&same,&on,128,None),"prompt_dispatch":phases[0],"decode_dispatch":phases[1],"graph":proof});
                return json!({"correctness":evidence,"timed":false});
            }
            strict(&reference);
            strict(&off);
            return json!({"correctness":evidence,"timed":false});
        }
        if args.case == Case::Mma {
            // Independent correctness run only. Neither timed arm enables both switches.
            let both = CudaOptions {
                int8_decode: true,
                int8_prefill: true,
                decode_graph: false,
            };
            let arm = Arm::new(assets, both, (args.prompt + args.steps) as u64);
            let (run, phases, _) = arm.run(ids, args.steps, true);
            assert_eq!(run.history, cpu.history);
            require_model(&phases[0], ids.len(), 1, both);
            require_model(&phases[1], 1, args.steps as u64, both);
            let combined = scores(&run);
            evidence["combined_untimed"] = json!({"cpu":errors(&reference,&combined,128,None),"cuda":errors(&off,&combined,128,None),"prompt_dispatch":phases[0],"decode_dispatch":phases[1],"history":run.history});
        }
        let (warm, samples) = paired(args, |arm| {
            // Activate this arm's context using a separate, completed session.
            // The timed session starts fresh and collects its own dispatch deltas.
            let prime = Instant::now();
            let _ = arms[arm].run(&ids[..1], 2, false);
            let prime_us = prime.elapsed().as_secs_f64() * 1e6;
            let (run, phases, proof) = arms[arm].run(ids, args.steps, false);
            assert_eq!(run.history, cpu.history);
            let host: Vec<_> = run.enqueue.iter().map(|s| s.as_secs_f64() * 1e6).collect();
            assert_eq!(host.len(), args.steps);
            let mean_host = host.iter().sum::<f64>() / args.steps as f64;
            let steady_s = run
                .completed
                .iter()
                .map(std::time::Duration::as_secs_f64)
                .sum::<f64>();
            json!({"context_prime_us":prime_us,"prompt_s":run.prompt.as_secs_f64(),"decode_s":run.decode.as_secs_f64(),"wall_s":(run.prompt+run.decode).as_secs_f64(),"prompt_tok_s":ids.len() as f64/run.prompt.as_secs_f64(),"decode_tok_s":args.steps as f64/run.decode.as_secs_f64(),"encode_enqueue_us":host,"mean_encode_enqueue_us":mean_host,"prompt_dispatch":phases[0],"decode_dispatch":phases[1],"graph":proof,"setup_positions":[],"steady_steps":args.steps,"steady_decode_tok_s":args.steps as f64/steady_s,"steady_mean_encode_enqueue_us":mean_host})
        });
        json!({"correctness":evidence,"warmup":warm,"pairs":samples,"summary":summarize(args.case,&samples,&["prompt_s","decode_s","prompt_tok_s","decode_tok_s","wall_s","mean_encode_enqueue_us","steady_decode_tok_s","steady_mean_encode_enqueue_us"])})
    }
    fn result<B: InferenceOps>(b: &B, work: &mut Bound<B>, op: Op) -> Vec<f32> {
        work.run(b, op);
        let mut v = finish(b.read_f32_async(&work.a).expect("read"));
        if op == Op::Pair {
            v.extend(finish(b.read_f32_async(&work.b).expect("second read")));
        }
        v
    }
    fn projections(args: &Args) -> (Vec<Value>, Vec<Value>) {
        let mut reports = Vec::new();
        let mut peaks = Vec::new();
        let options = [CudaOptions::default(), args.case.options()];
        let mut cpu = CpuBackend::new(10, LIMITS);
        for (n, k) in [(7680, 2048), (512, 1024)] {
            for &t in args.case.projections() {
                let data = Projection::new(t, n, k);
                let mut reference = data.bind(&mut cpu, [1, 1]);
                // Peak accounting is monotonic for the lifetime of a backend.
                // Don't inherit resident model weights or a different shape's pool.
                let mut devices = [0, 1].map(|i| {
                    CudaBackend::new_on_device_with_options(31 + i as u64, 0, LIMITS, options[i])
                        .expect("projection device zero")
                });
                let mut work = devices.each_mut().map(|gpu| data.bind(gpu, [1, 1]));
                for op in OPS {
                    let expected = result(&cpu, &mut reference, op);
                    let q = data.oracle(op);
                    let off = result(&devices[0], &mut work[0], op);
                    let on = result(&devices[1], &mut work[1], op);
                    let evidence = json!({"cpu":errors(&expected,&on,n,Some(&q)),"cuda":errors(&off,&on,n,Some(&q)),"quantized_oracle":errors(&q,&on,n,Some(&q))});
                    let (warm, samples) = paired(args, |arm| {
                        let b = &devices[arm];
                        // Each backend owns a separate driver context. Pay and report
                        // the context switch before timing either steady-state arm.
                        b.reset_dispatch_counts();
                        let prime = Instant::now();
                        work[arm].run(b, op);
                        finish(b.fence().expect("context warmup"));
                        let prime_us = prime.elapsed().as_secs_f64() * 1e6;
                        assert_eq!(b.dispatch_counts(), data.launches(op, options[arm]));
                        b.reset_dispatch_counts();
                        let start = Instant::now();
                        work[arm].run(b, op);
                        let fence = b.fence().expect("fence");
                        let host = start.elapsed();
                        finish(fence);
                        let elapsed = start.elapsed();
                        let counts = b.dispatch_counts();
                        assert_eq!(counts, data.launches(op, options[arm]));
                        json!({"context_prime_us":prime_us,"wall_us":elapsed.as_secs_f64()*1e6,"encode_enqueue_us":host.as_secs_f64()*1e6,"dispatch":counts})
                    });
                    reports.push(json!({"operation":format!("{op:?}"),"t":t,"n":n,"k":k,"correctness":evidence,"warmup":warm,"pairs":samples,"summary":summarize(args.case,&samples,&["wall_us","encode_enqueue_us"])}));
                }
                let [baseline, candidate] = devices
                    .each_ref()
                    .map(|gpu| gpu.peak_accounted_bytes().expect("accounting"));
                peaks.push(
                    json!({"t":t,"n":n,"k":k,"default":baseline,(args.case.name()):candidate}),
                );
            }
        }
        (reports, peaks)
    }

    // Use the same partial column tile on both sides of the admission boundary.
    fn prefill_transition(arms: &[Arm; 2]) -> Vec<Value> {
        let mut cpu = CpuBackend::new(11, LIMITS);
        let mut evidence = Vec::new();
        for t in [15, 16] {
            let data = Projection::new(t, 65, 384);
            let mut reference = data.bind(&mut cpu, [1, 1]);
            let mut work = arms
                .each_ref()
                .map(|arm| data.bind(&mut *arm.backend.borrow_mut(), [1, 1]));
            for op in OPS {
                let expected = result(&cpu, &mut reference, op);
                let mut run = |index: usize| {
                    let arm = &arms[index];
                    let backend = arm.backend.borrow();
                    backend.reset_dispatch_counts();
                    let output = result(&*backend, &mut work[index], op);
                    let counts = backend.dispatch_counts();
                    assert_eq!(counts, data.launches(op, arm.options));
                    (output, counts)
                };
                let (off, baseline) = run(0);
                let (on, candidate) = run(1);
                let quantized = (t == 16).then(|| data.oracle(op));
                let oracle = quantized.as_deref().unwrap_or(&expected);
                evidence.push(json!({
                    "t": t, "operation":format!("{op:?}"),
                    "default":baseline, "mma":candidate,
                    "cpu":errors(&expected,&on,data.n,Some(oracle)),
                    "cuda":errors(&off,&on,data.n,Some(oracle))
                }));
            }
        }
        evidence
    }

    pub fn compare() {
        let args = Args::parse();
        let ids: Vec<_> = (0..args.prompt)
            .map(|i| u32::try_from((i * 17 + 5) % 128).expect("selector"))
            .collect();
        let capacity = (args.prompt + args.steps) as u64;
        let options = [CudaOptions::default(), args.case.options()];
        let (arms, model) = if args.case == Case::Packed {
            let assets = Assets::packed();
            let kv = KvOptions {
                precision: KvPrecision::Int8G64,
                ..KvOptions::default()
            };
            let arms = options.map(|opt| Arm::with_kv(&assets, opt, capacity.max(974), kv));
            let model = packed_bench(&args, &ids, &arms);
            (arms, model)
        } else {
            let assets = Assets::new(1024, 3072, &["conv", "full_attention"]);
            let cpu = assets.load(Rc::new(RefCell::new(CpuBackend::new(3, LIMITS))), capacity);
            let reference = play(&cpu, &ids, args.steps, true, || {});
            drop(cpu);
            let arms = options.map(|opt| Arm::new(&assets, opt, capacity));
            let model = model_bench(&args, &ids, &arms, &reference, &assets);
            (arms, model)
        };
        let devices=arms.each_ref().map(|arm|{let b=arm.backend.borrow();let d=b.device_info();json!({"device":d.name,"ordinal":d.ordinal,"sm":[d.compute_major,d.compute_minor],"driver":d.driver_version,"initialization_s":arm.init,"model_cumulative_peak_accounted_bytes":b.peak_accounted_bytes().expect("accounting")})});
        let transition = (args.case == Case::Mma).then(|| prefill_transition(&arms));
        drop(arms);
        let (cases, peaks) = projections(&args);
        let mut math = json!({"default":"F32 activations, existing packed kernels"});
        if args.case == Case::Packed {
            math["default"] = json!("F32 activations, Int8G64 full and sliding KV, eager");
        }
        math[args.case.name()] = json!(args.case.math());
        let mut report = json!({"compare":args.case.name(),"math":math,"prompt":args.prompt,"steps":args.steps,"warmups":args.warmups,"cycles":args.cycles,"limits":{"total_bytes":LIMITS.max_total_bytes,"allocation_bytes":LIMITS.max_allocation_bytes,"pending":LIMITS.max_pending_operations},"model":model,"projections":cases});
        report[format!("devices_default_then_{}", args.case.name())] = json!(devices);
        report["projection_shape_cumulative_peak_accounted_bytes"] = json!(peaks);
        if let Some(transition) = transition {
            report["prefill_transition_untimed"] = json!(transition);
        }
        println!("{report}");
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn packed_prompt_leaves_replay_on_both_sides_of_growth() {
            for steps in [7, 65, 80] {
                let prompt = packed_prompt(None, steps);
                assert!(prompt + 1 < 960 && prompt + steps > 961);
                assert!((prompt..prompt + steps).any(|pos| pos % Assets::WINDOW == 0));
            }
            assert_eq!(packed_prompt(None, 65), 910);
            assert_eq!(packed_prompt(None, 80), 890);
        }

        #[test]
        #[should_panic(expected = "replay before and after")]
        fn packed_prompt_rejects_growth_on_last_step() {
            packed_prompt(Some(896), 65);
        }

        #[test]
        fn packed_events_use_observed_mapping_and_capture_deltas() {
            let mut events = Events::default();
            let mut stats = CudaGraphStats::default();
            let mut prior = stats.clone();
            for step in 1..=6 {
                stats.captures += u64::from(matches!(step, 1 | 4));
                stats.packed_physical_bytes = [if step < 4 { 2 } else { 4 } << 20, 2 << 20];
                events.observe(step, &prior, &stats);
                prior.clone_from(&stats);
            }
            assert_eq!(events.capture_steps, [1, 4]);
            assert_eq!(events.growth_steps, [4]);
            assert_eq!(events.growth_bytes, 2 << 20);
        }
    }
}
