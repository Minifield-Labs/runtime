//! Matched, synchronized CUDA qualification. Run in release mode on Linux.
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
    use super::fixture::{Assets, Bound, OPS, Op, Projection, Run, finish, first, play};
    use minifield_backend_cpu::CpuBackend;
    use minifield_backend_cuda::{CudaBackend, CudaOptions};
    use minifield_engine_api::{InferenceOps, ResourceLimits};
    use minifield_executor_core::session::ResidentModel;
    use serde_json::{Value, json};
    use std::{cell::RefCell, collections::BTreeMap, rc::Rc, time::Instant};

    type Counts = BTreeMap<&'static str, u64>;
    const LIMITS: ResourceLimits = ResourceLimits {
        max_allocation_bytes: 256 << 20,
        max_total_bytes: 2 << 30,
        max_pending_operations: 256,
    };
    struct Args {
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
            assert_eq!(flags.remove("--compare").as_deref(), Some("dp4a"));
            let mut number = |key: &str, min, max| {
                let n: usize = flags
                    .remove(key)
                    .expect("missing option")
                    .parse()
                    .expect("unsigned count");
                assert!((min..=max).contains(&n), "out of range: {key}");
                n
            };
            let result = Self {
                warmups: number("--warmups", 2, 100),
                cycles: number("--cycles", 5, 200),
                prompt: number("--prompt", 1, 4094),
                steps: number("--steps", 2, 4095),
            };
            assert!(
                flags.is_empty() && result.prompt + result.steps <= 4096,
                "unknown option or excess context"
            );
            result
        }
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
    fn summarize(samples: &[Value], keys: &[&str]) -> Value {
        let mut result = json!({});
        for arm in ["default", "dp4a"] {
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
            let mut record = json!({"first":if i%2==0{"default"}else{"dp4a"}});
            for arm in [i % 2, 1 - i % 2] {
                record[["default", "dp4a"][arm]] = measure(arm);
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
        backend: Rc<RefCell<CudaBackend>>,
        model: ResidentModel<CudaBackend>,
        init: f64,
    }
    impl Arm {
        fn new(assets: &Assets, enabled: bool, capacity: u64) -> Self {
            let start = Instant::now();
            let gpu = CudaBackend::new_on_device_with_options(
                21 + u64::from(enabled),
                0,
                LIMITS,
                CudaOptions {
                    int8_decode: enabled,
                },
            )
            .expect("native CUDA device zero");
            let info = gpu.device_info();
            assert!((info.compute_major, info.compute_minor) >= (8, 6));
            let backend = Rc::new(RefCell::new(gpu));
            let model = assets.load(backend.clone(), capacity);
            Self {
                backend,
                model,
                init: start.elapsed().as_secs_f64(),
            }
        }
        fn run(&self, ids: &[u32], steps: usize, inspect: bool) -> (Run, Vec<Counts>) {
            self.backend.borrow().reset_dispatch_counts();
            let mut phases = Vec::with_capacity(2);
            let run = play(&self.model, ids, steps, inspect, || {
                let gpu = self.backend.borrow();
                phases.push(gpu.dispatch_counts());
                gpu.reset_dispatch_counts();
            });
            (run, phases)
        }
    }

    // Conv in/out, FFN pair/down, attention Q/KV/O, final FFN pair/down and LM.
    // Only the final FFN and LM prune the prompt to one row.
    fn require_model(counts: &Counts, t: usize, steps: u64, enabled: bool) {
        let mut expected = Counts::new();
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
            (1, 128, false),
        ] {
            let name = if rows <= 4 && enabled {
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
                    || name.starts_with("int8_")
                    || name.starts_with("argmax_")
            })
            .map(|(&k, &v)| (k, v))
            .collect();
        assert_eq!(actual, expected, "wrong model launches");
    }
    fn model_bench(args: &Args, ids: &[u32], arms: &[Arm; 2], cpu: &Run) -> Value {
        let controls = arms.each_ref().map(|arm| arm.run(ids, args.steps, true).0);
        for run in &controls {
            assert_eq!(run.history, cpu.history);
            assert_eq!(run.logits.len(), args.steps + 1);
        }
        let scores = |run: &Run| run.logits.concat();
        let reference = scores(cpu);
        let off = scores(&controls[0]);
        let on = scores(&controls[1]);
        let evidence = json!({"cpu":errors(&reference,&on,128,None),"cuda":errors(&off,&on,128,None),"history":cpu.history,"first_maxima":cpu.logits.iter().map(|row|first(row)).collect::<Vec<_>>()});
        let (warm, samples) = paired(args, |arm| {
            // Activate this arm's context using a separate, completed session.
            // The timed session starts fresh and collects its own dispatch deltas.
            let prime = Instant::now();
            let (_, prime_phases) = arms[arm].run(&ids[..1], 2, false);
            let prime_us = prime.elapsed().as_secs_f64() * 1e6;
            require_model(&prime_phases[0], 1, 1, arm == 1);
            require_model(&prime_phases[1], 1, 2, arm == 1);
            let (run, phases) = arms[arm].run(ids, args.steps, false);
            assert_eq!(run.history, cpu.history);
            require_model(&phases[0], ids.len(), 1, arm == 1);
            require_model(&phases[1], 1, args.steps as u64, arm == 1);
            let host: Vec<_> = run.enqueue.iter().map(|s| s.as_secs_f64() * 1e6).collect();
            assert_eq!(host.len(), args.steps);
            json!({"context_prime_us":prime_us,"prompt_s":run.prompt.as_secs_f64(),"decode_s":run.decode.as_secs_f64(),"wall_s":(run.prompt+run.decode).as_secs_f64(),"prompt_tok_s":ids.len() as f64/run.prompt.as_secs_f64(),"decode_tok_s":args.steps as f64/run.decode.as_secs_f64(),"encode_enqueue_us":host,"mean_encode_enqueue_us":host.iter().sum::<f64>()/args.steps as f64,"prompt_dispatch":phases[0],"decode_dispatch":phases[1],"peak_accounted_bytes":arms[arm].backend.borrow().peak_accounted_bytes().expect("accounting")})
        });
        json!({"correctness":evidence,"warmup":warm,"pairs":samples,"summary":summarize(&samples,&["prompt_s","decode_s","prompt_tok_s","decode_tok_s","wall_s","mean_encode_enqueue_us"])})
    }
    fn result<B: InferenceOps>(b: &B, work: &mut Bound<B>, op: Op) -> Vec<f32> {
        work.run(b, op);
        let mut v = finish(b.read_f32_async(&work.a).expect("read"));
        if op == Op::Pair {
            v.extend(finish(b.read_f32_async(&work.b).expect("second read")));
        }
        v
    }
    fn projections(args: &Args, arms: &[Arm; 2]) -> Vec<Value> {
        let mut reports = Vec::new();
        let mut cpu = CpuBackend::new(10, LIMITS);
        for (n, k) in [(7680, 2048), (512, 1024)] {
            for t in [1, 4] {
                let data = Projection::new(t, n, k);
                let mut reference = data.bind(&mut cpu, [1, 1]);
                let mut work = arms
                    .each_ref()
                    .map(|a| data.bind(&mut *a.backend.borrow_mut(), [1, 1]));
                for op in OPS {
                    let expected = result(&cpu, &mut reference, op);
                    let q = data.oracle(op);
                    let off = result(&*arms[0].backend.borrow(), &mut work[0], op);
                    let on = result(&*arms[1].backend.borrow(), &mut work[1], op);
                    let evidence = json!({"cpu":errors(&expected,&on,n,Some(&q)),"cuda":errors(&off,&on,n,Some(&q)),"quantized_oracle":errors(&q,&on,n,Some(&q))});
                    let (warm, samples) = paired(args, |arm| {
                        let b = arms[arm].backend.borrow();
                        // Each backend owns a separate driver context. Pay and report
                        // the context switch before timing either steady-state arm.
                        b.reset_dispatch_counts();
                        let prime = Instant::now();
                        work[arm].run(&b, op);
                        finish(b.fence().expect("context warmup"));
                        let prime_us = prime.elapsed().as_secs_f64() * 1e6;
                        assert_eq!(b.dispatch_counts(), data.launches(op, arm == 1));
                        b.reset_dispatch_counts();
                        let start = Instant::now();
                        work[arm].run(&b, op);
                        let fence = b.fence().expect("fence");
                        let host = start.elapsed();
                        finish(fence);
                        let elapsed = start.elapsed();
                        let counts = b.dispatch_counts();
                        assert_eq!(counts, data.launches(op, arm == 1));
                        json!({"context_prime_us":prime_us,"wall_us":elapsed.as_secs_f64()*1e6,"encode_enqueue_us":host.as_secs_f64()*1e6,"dispatch":counts,"peak_accounted_bytes":b.peak_accounted_bytes().expect("accounting")})
                    });
                    reports.push(json!({"operation":format!("{op:?}"),"t":t,"n":n,"k":k,"correctness":evidence,"warmup":warm,"pairs":samples,"summary":summarize(&samples,&["wall_us","encode_enqueue_us"])}));
                }
            }
        }
        reports
    }

    pub fn compare() {
        let args = Args::parse();
        let ids: Vec<_> = (0..args.prompt)
            .map(|i| u32::try_from((i * 17 + 5) % 128).expect("selector"))
            .collect();
        let capacity = (args.prompt + args.steps) as u64;
        let assets = Assets::new(1024, 3072);
        let cpu = assets.load(Rc::new(RefCell::new(CpuBackend::new(3, LIMITS))), capacity);
        let reference = play(&cpu, &ids, args.steps, true, || {});
        drop(cpu);
        let arms = [false, true].map(|enabled| Arm::new(&assets, enabled, capacity));
        let model = model_bench(&args, &ids, &arms, &reference);
        let cases = projections(&args, &arms);
        let devices=arms.each_ref().map(|arm|{let b=arm.backend.borrow();let d=b.device_info();json!({"device":d.name,"ordinal":d.ordinal,"sm":[d.compute_major,d.compute_minor],"driver":d.driver_version,"initialization_s":arm.init})});
        let report = json!({"compare":"dp4a","math":{"default":"F32 activations, existing packed kernels","dp4a":"group-128 signed INT8 activation and weight dots, F32 group accumulation, T=1..4"},"prompt":args.prompt,"steps":args.steps,"warmups":args.warmups,"cycles":args.cycles,"limits":{"total_bytes":LIMITS.max_total_bytes,"allocation_bytes":LIMITS.max_allocation_bytes,"pending":LIMITS.max_pending_operations},"devices_default_then_dp4a":devices,"model":model,"projections":cases});
        println!("{report}");
    }
}
