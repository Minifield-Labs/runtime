use super::{
    fixture::{Assets, OPS, Op, Projection, first, play},
    *,
};
use minifield_backend_cuda::CudaOptions;
use std::{cell::RefCell, collections::BTreeMap, rc::Rc};

const DECODE: CudaOptions = CudaOptions {
    decode_graph: false,
    int8_decode: true,
    int8_prefill: false,
};
const PREFILL: CudaOptions = CudaOptions {
    decode_graph: false,
    int8_decode: false,
    int8_prefill: true,
};
const BOTH: CudaOptions = CudaOptions {
    decode_graph: false,
    int8_decode: true,
    int8_prefill: true,
};

// Request the original options even when unsupported. Only adjust the independent
// dispatch and arithmetic expectations, so an unintended launch still fails.
fn expected_options(gpu: &CudaBackend, requested: CudaOptions) -> CudaOptions {
    let info = gpu.device_info();
    let sm = (info.compute_major, info.compute_minor);
    CudaOptions {
        int8_decode: requested.int8_decode && sm >= (8, 6),
        int8_prefill: requested.int8_prefill && sm >= (8, 0),
        ..requested
    }
}

fn enabled(options: CudaOptions) -> CudaBackend {
    let gpu = CudaBackend::new_with_options(78, limits(), options).expect("native CUDA");
    eprintln!("{:?}", gpu.device_info());
    gpu
}

#[test]
#[ignore = "requires native CUDA"]
fn int8_decode_projections() {
    projections(
        DECODE,
        &[
            (0, 1, 128),
            (1, 7, 256),
            (2, 8, 384),
            (3, 17, 768),
            (4, 33, 1024),
            (1, 512, 2048),
            (2, 2048, 1024),
            (1, 2049, 1024),
            (1, 42030, 128),
            (5, 1, 128),
            (7, 7, 256),
            (8, 8, 384),
            (9, 17, 128),
            (15, 33, 128),
            (16, 7, 128),
        ],
    );
}

#[test]
#[ignore = "requires native CUDA"]
fn int8_prefill_projections() {
    projections(
        PREFILL,
        &[
            (0, 1, 128),
            (1, 7, 128),
            (4, 8, 1024),
            (5, 9, 128),
            (7, 17, 256),
            (8, 63, 384),
            (9, 64, 128),
            (15, 65, 128),
            (16, 1, 2048),
            (17, 7, 256),
            (31, 8, 384),
            (32, 9, 1024),
            (33, 17, 128),
            (47, 63, 256),
            (95, 64, 128),
            (96, 65, 128),
            (97, 67, 384),
            (128, 17, 128),
            (318, 8, 128),
            (345, 9, 256),
        ],
    );
}

fn projections(options: CudaOptions, shapes: &[(usize, usize, usize)]) {
    let mut cpu = CpuBackend::new(1, limits());
    let mut off = cuda();
    let mut on = enabled(options);
    let options = expected_options(&on, options);
    for &(t, n, k) in shapes {
        let data = Projection::new(t, n, k);
        let mut control = data.bind(&mut off, [1, 1]);
        let mut candidate = data.bind(&mut on, [1, 1]);
        let mut reference = (t > 0).then(|| data.bind(&mut cpu, [1, 1]));
        for op in OPS {
            off.reset_dispatch_counts();
            on.reset_dispatch_counts();
            control.run(&off, op);
            candidate.run(&on, op);
            assert_eq!(
                off.dispatch_counts(),
                data.launches(op, CudaOptions::default())
            );
            assert_eq!(on.dispatch_counts(), data.launches(op, options));
            let Some(reference) = &mut reference else {
                continue;
            };
            reference.run(&cpu, op);
            let mut a = read(&cpu, &reference.a);
            let mut b = read(&off, &control.a);
            let mut c = read(&on, &candidate.a);
            if op == Op::Pair {
                a.extend(read(&cpu, &reference.b));
                b.extend(read(&off, &control.b));
                c.extend(read(&on, &candidate.b));
                assert_ne!(c[..t * n], c[t * n..]);
            }
            close(&a, &b);
            let quantized;
            let oracle = if (options.int8_decode && t <= 4) || (options.int8_prefill && t >= 16) {
                quantized = data.oracle(op);
                &quantized
            } else {
                &a
            };
            close(oracle, &c);
            for base in [&a, &b] {
                for ((&got, &expected), &q) in c.iter().zip(base).zip(oracle) {
                    let err = (got - expected).abs();
                    assert!(err <= (q - expected).abs() + 3e-4 + 3e-4 * q.abs());
                    assert!(err <= 0.02 + 0.02 * expected.abs());
                }
                for (got, expected) in c.chunks_exact(n).zip(base.chunks_exact(n)) {
                    assert_eq!(first(got), first(expected));
                }
            }
        }
    }
}

#[test]
#[ignore = "requires native CUDA"]
fn int8_decode_mixed_and_invalid() {
    mixed_and_invalid(DECODE, 2);
}

#[test]
#[ignore = "requires native CUDA"]
fn int8_prefill_mixed_and_invalid() {
    mixed_and_invalid(PREFILL, 17);
}

fn mixed_and_invalid(options: CudaOptions, tokens: usize) {
    let mut gpu = enabled(options);
    let options = expected_options(&gpu, options);
    let mut cpu = CpuBackend::new(1, limits());
    let data = Projection::new(tokens, 7, 128);
    for a in [4, 2, 1] {
        for b in [4, 2, 1] {
            let mut input = data.bind(&mut gpu, [a, b]);
            let mut control = data.bind(&mut cpu, [a, b]);
            for op in OPS {
                gpu.reset_dispatch_counts();
                input.run(&gpu, op);
                // The CPU pair API requires identical physical code widths.
                // Mixed formats share logical geometry, not storage geometry.
                if a != b && op.paired() {
                    control.run(&cpu, Op::Linear);
                    cpu.packed_linear(
                        &mut control.b,
                        &control.x,
                        &control.codes[1],
                        &control.scales[1],
                    )
                    .expect("second CPU projection");
                    if op == Op::OutputGate {
                        let mut fused = cpu
                            .allocate_f32(
                                Shape::new(&[data.t as u64, data.n as u64]).expect("shape"),
                            )
                            .expect("CPU fused output");
                        cpu.swiglu(&mut fused, &control.a, &control.b)
                            .expect("CPU SwiGLU");
                        control.a = fused;
                    }
                } else {
                    control.run(&cpu, op);
                }
                let selected = (options.int8_decode || options.int8_prefill)
                    && a == 1
                    && (!op.paired() || b == 1);
                assert_eq!(
                    gpu.dispatch_counts(),
                    data.launches(
                        op,
                        if selected {
                            options
                        } else {
                            CudaOptions::default()
                        }
                    )
                );
                if !selected {
                    close(&read(&cpu, &control.a), &read(&gpu, &input.a));
                    if op == Op::Pair {
                        close(&read(&cpu, &control.b), &read(&gpu, &input.b));
                    }
                }
            }
        }
    }
    let mut other = cuda();
    let mut foreign = other
        .allocate_f32(Shape::new(&[1, 1]).expect("shape"))
        .expect("out");
    let mut out = gpu
        .allocate_f32(Shape::new(&[1, 1]).expect("shape"))
        .expect("out");
    let x = gpu
        .allocate_f32(Shape::new(&[1, 129]).expect("shape"))
        .expect("input");
    let w = gpu
        .allocate_f32(Shape::new(&[1, 129]).expect("shape"))
        .expect("weight");
    gpu.reset_dispatch_counts();
    gpu.linear(&mut out, &x, &w).expect("odd dense");
    assert_eq!(gpu.dispatch_counts(), BTreeMap::from([("dense_linear", 1)]));
    let bad = gpu
        .upload_u8_classified(
            Shape::new(&[1, 129]).expect("shape"),
            &[1; 129],
            AllocationClass::Weight,
        )
        .expect("bad width");
    let s = gpu
        .upload_f32(Shape::new(&[1, 1]).expect("shape"), &[1.])
        .expect("scale");
    assert!(gpu.packed_linear(&mut out, &x, &bad, &s).is_err());
    let x = gpu
        .allocate_f32(Shape::new(&[1, 128]).expect("shape"))
        .expect("input");
    let codes = gpu
        .upload_u8_classified(
            Shape::new(&[1, 128]).expect("shape"),
            &[1; 128],
            AllocationClass::Weight,
        )
        .expect("codes");
    assert!(gpu.packed_linear(&mut foreign, &x, &codes, &s).is_err());
    wait(gpu.fence().expect("fence"));
    gpu.advance_generation().expect("generation");
    assert!(gpu.packed_linear(&mut out, &x, &codes, &s).is_err());
    assert!(!gpu.dispatch_counts().contains_key("int8_quantize"));
}

#[test]
#[ignore = "requires native CUDA"]
fn int8_decode_scratch_rollback() {
    let mut gpu = CudaBackend::new_with_options(
        89,
        ResourceLimits {
            max_total_bytes: 2048,
            max_allocation_bytes: 1024,
            max_pending_operations: 2,
        },
        DECODE,
    )
    .expect("GPU");
    let shape = Shape::new(&[1, 128]).expect("shape");
    let one = Shape::new(&[1, 1]).expect("shape");
    let x = gpu
        .upload_f32_classified(shape, &[1.; 128], AllocationClass::Weight)
        .expect("x");
    let w = gpu
        .upload_u8_classified(shape, &[1; 128], AllocationClass::Weight)
        .expect("w");
    let s = gpu
        .upload_f32_classified(one, &[1.], AllocationClass::Weight)
        .expect("s");
    let mut out = gpu.allocate_f32(one).expect("out");
    let pressure = gpu
        .upload_f32_classified(shape, &[1.; 128], AllocationClass::Weight)
        .expect("pressure");
    let extra = gpu
        .upload_f32_classified(
            Shape::new(&[1, 48]).expect("shape"),
            &[1.; 48],
            AllocationClass::Weight,
        )
        .expect("extra");
    wait(gpu.fence().expect("fence"));
    let decode = expected_options(&gpu, DECODE).int8_decode;
    let attempt = gpu.packed_linear(&mut out, &x, &w, &s);
    if decode {
        assert!(matches!(attempt, Err(ExecutorError::ResourceLimit(_))));
        assert!(gpu.dispatch_counts().is_empty());
    } else {
        attempt.expect("fallback needs no quantizer scratch");
        wait(gpu.fence().expect("fallback fence"));
        assert_eq!(
            gpu.dispatch_counts(),
            BTreeMap::from([("packed_linear_gemv", 1)])
        );
        gpu.reset_dispatch_counts();
    }
    drop((pressure, extra));
    gpu.packed_linear(&mut out, &x, &w, &s).expect("recovered");
    assert_eq!(read(&gpu, &out), [128.]);
    assert_eq!(
        gpu.dispatch_counts(),
        if decode {
            BTreeMap::from([("int8_quantize", 1), ("int8_linear_dp4a", 1)])
        } else {
            BTreeMap::from([("packed_linear_gemv", 1)])
        }
    );
}

#[test]
#[ignore = "requires native CUDA"]
fn int8_decode_mask_and_ties() {
    let mut gpu = enabled(DECODE);
    let x = gpu
        .upload_f32(Shape::new(&[1, 128]).expect("shape"), &[1.; 128])
        .expect("input");
    let codes = gpu
        .upload_u8_classified(
            Shape::new(&[4, 128]).expect("shape"),
            &[1; 512],
            AllocationClass::Weight,
        )
        .expect("codes");
    let scales = gpu
        .upload_f32(
            Shape::new(&[4, 1]).expect("shape"),
            &[-0., 0., f32::NAN, -1.],
        )
        .expect("scales");
    let mut logits = gpu
        .allocate_f32(Shape::new(&[1, 4]).expect("shape"))
        .expect("logits");
    let mut sample = gpu
        .allocate_f32(Shape::new(&[1]).expect("shape"))
        .expect("sample");
    gpu.packed_linear(&mut logits, &x, &codes, &scales)
        .expect("project");
    gpu.argmax(&mut sample, &logits).expect("unmasked");
    assert!(read(&gpu, &sample)[0].is_nan());
    gpu.argmax_masked(&mut sample, &logits, &[0b1011])
        .expect("masked");
    assert_eq!(read(&gpu, &sample), [0.]);
    let counts = gpu.dispatch_counts();
    let decode = u64::from(expected_options(&gpu, DECODE).int8_decode);
    for (kernel, expected) in [
        ("int8_linear_dp4a", decode),
        ("int8_quantize", decode),
        ("packed_linear_gemv", 1 - decode),
    ] {
        assert_eq!(counts.get(kernel).copied().unwrap_or_default(), expected);
    }
}

#[test]
#[ignore = "requires native CUDA"]
fn int8_decode_session() {
    session(DECODE, &[7, 4, 9, 2, 6, 1, 10, 8, 3]);
}

#[test]
#[ignore = "requires native CUDA"]
fn int8_prefill_session() {
    let ids = [7, 4, 9, 2, 6, 1, 10, 8, 3, 6, 7, 5, 7, 20, 2, 8, 11];
    session(PREFILL, &ids);
    session(BOTH, &ids);
}

fn session(options: CudaOptions, ids: &[u32]) {
    let assets = Assets::new(128, 256, &["conv", "full_attention"]);
    let cpu = Rc::new(RefCell::new(CpuBackend::new(1, limits())));
    let off = Rc::new(RefCell::new(cuda()));
    let on = Rc::new(RefCell::new(enabled(options)));
    let a = play(&assets.load(cpu, 32), ids, 6, true, || {});
    let b = play(&assets.load(off, 32), ids, 6, true, || {});
    let c = play(&assets.load(on.clone(), 32), ids, 6, true, || {});
    assert_eq!(c.enqueue.len(), 6);
    assert_eq!(c.completed.len(), 6);
    eprintln!(
        "prompt {:?} decode {:?} counts {:?}",
        c.prompt,
        c.decode,
        on.borrow().dispatch_counts()
    );
    let counts = on.borrow().dispatch_counts();
    // Seven multirow projections. The final FFN pair/down use decode arithmetic;
    // the prompt and six appends always score with native packed GEMV.
    let options = expected_options(&on.borrow(), options);
    let prefill = u64::from(options.int8_prefill);
    let decode = u64::from(options.int8_decode);
    for (name, expected) in [
        ("int8_quantize", 7 * prefill + 56 * decode),
        ("packed_linear_mma", 5 * (1 - prefill)),
        ("packed_pair_mma", 2 * (1 - prefill)),
        ("packed_linear_gemv", 7 + 37 * (1 - decode)),
        ("packed_pair_gemv", 19 * (1 - decode)),
        ("int8_linear_mma", 5 * prefill),
        ("int8_pair_mma", 2 * prefill),
        ("int8_linear_dp4a", 37 * decode),
        ("int8_pair_dp4a", 19 * decode),
    ] {
        assert_eq!(counts.get(name).copied().unwrap_or_default(), expected);
    }
    assert_eq!(a.history, c.history);
    assert_eq!(b.history, c.history);
    for ((a, b), c) in a.logits.iter().zip(&b.logits).zip(&c.logits) {
        close(a, b);
        for base in [a, b] {
            assert_eq!(first(base), first(c));
            for (&x, &y) in base.iter().zip(c) {
                assert!((x - y).abs() <= 0.02 + 0.02 * x.abs());
            }
        }
    }
}

#[test]
#[ignore = "requires native CUDA"]
fn int8_prefill_scratch_rollback() {
    let mut gpu = CudaBackend::new_with_options(
        91,
        ResourceLimits {
            max_total_bytes: 11_050,
            max_allocation_bytes: 8192,
            max_pending_operations: 2,
        },
        PREFILL,
    )
    .expect("GPU");
    let x = gpu
        .upload_f32_classified(
            Shape::new(&[16, 128]).expect("shape"),
            &[1.; 2048],
            AllocationClass::Weight,
        )
        .expect("activations");
    let codes = gpu
        .upload_u8_classified(
            Shape::new(&[1, 128]).expect("shape"),
            &[1; 128],
            AllocationClass::Weight,
        )
        .expect("codes");
    let scales = gpu
        .upload_f32_classified(
            Shape::new(&[1, 1]).expect("shape"),
            &[1.],
            AllocationClass::Weight,
        )
        .expect("scales");
    let mut out = gpu
        .allocate_f32(Shape::new(&[16, 1]).expect("shape"))
        .expect("out");
    // Live 8,580 + 256 pressure + 2,048 codes fits, but a 256-byte scale bucket does not.
    let pressure = gpu
        .allocate_f32(Shape::new(&[1]).expect("shape"))
        .expect("pressure");
    wait(gpu.fence().expect("fence"));
    let prefill = expected_options(&gpu, PREFILL).int8_prefill;
    let attempt = gpu.packed_linear(&mut out, &x, &codes, &scales);
    if prefill {
        assert!(matches!(attempt, Err(ExecutorError::ResourceLimit(_))));
        assert!(gpu.dispatch_counts().is_empty());
    } else {
        attempt.expect("fallback needs no quantizer scratch");
        wait(gpu.fence().expect("fallback fence"));
        assert_eq!(
            gpu.dispatch_counts(),
            BTreeMap::from([("packed_linear_mma", 1)])
        );
        gpu.reset_dispatch_counts();
    }
    drop(pressure);
    gpu.packed_linear(&mut out, &x, &codes, &scales)
        .expect("recovered");
    assert_eq!(read(&gpu, &out), [128.; 16]);
    assert_eq!(
        gpu.dispatch_counts(),
        if prefill {
            BTreeMap::from([("int8_quantize", 1), ("int8_linear_mma", 1)])
        } else {
            BTreeMap::from([("packed_linear_mma", 1)])
        }
    );
}
