//! Explicit hardware gate. Run with --ignored --test-threads=1 on real Metal.
#![cfg(target_os = "macos")]
#![allow(clippy::expect_used, clippy::float_cmp, clippy::cast_precision_loss)]
use minifield_backend_cpu::CpuBackend;
use minifield_backend_metal::MetalBackend;
use minifield_engine_api::{
    AllocationClass, CompletionPoll, Conv2dStride2Spec, EncoderOps, EncoderSegments, ExecutorError,
    FenceRetirement, GatedShortConvSpec, GqaSpec, InferenceCompletion, InferenceOps, OperationKind,
    PackedHeadSpec, RectCopy2d, ResourceLimits, RotarySpec, Shape, TokenIds,
};
use std::time::{Duration, Instant};
#[path = "parity/kv.rs"]
mod kv;
fn limits() -> ResourceLimits {
    ResourceLimits {
        max_allocation_bytes: 64 << 20,
        max_total_bytes: 256 << 20,
        max_pending_operations: 64,
    }
}
fn metal() -> MetalBackend {
    MetalBackend::new(77, limits())
        .expect("real native Metal device and shader compilation required")
}
fn wait<C: InferenceCompletion>(mut completion: C) -> C::Output {
    let start = Instant::now();
    loop {
        match completion.poll_step() {
            CompletionPoll::Ready(result) => return result.expect("completion"),
            CompletionPoll::Pending => {
                assert!(
                    start.elapsed() < Duration::from_secs(20),
                    "native Metal completion deadline"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
}
fn read<B: InferenceOps>(backend: &B, buffer: &B::Buffer) -> Vec<f32> {
    wait(backend.read_f32_async(buffer).expect("readback"))
}
fn close(left: &[f32], right: &[f32]) {
    assert_eq!(left.len(), right.len());
    for (i, (&a, &b)) in left.iter().zip(right).enumerate() {
        assert!(a.is_finite() && b.is_finite(), "nonfinite {i}");
        assert!(
            (a - b).abs() <= 3e-4 + 3e-4 * a.abs(),
            "index {i}: CPU={a}, Metal={b}"
        );
    }
}
fn dense<B: InferenceOps>(b: &mut B) -> Vec<f32> {
    let input = b
        .upload_f32(
            Shape::new(&[3, 5]).expect("shape"),
            &[
                1., 2., -1., 0.5, 3., -2., 0., 1., 1.5, -1., 0.25, 0.5, 0.75, 1., 1.25,
            ],
        )
        .expect("input");
    let weight = b
        .upload_f32(
            Shape::new(&[2, 5]).expect("shape"),
            &[0.2, 0.3, -0.5, 1., 0.75, 1., -1., 0.25, 0.5, 0.],
        )
        .expect("weight");
    let mut out = b
        .allocate_f32(Shape::new(&[3, 2]).expect("shape"))
        .expect("output");
    b.linear(&mut out, &input, &weight).expect("linear");
    let mut result = read(b, &out);
    let norm = b
        .upload_f32(Shape::new(&[2]).expect("shape"), &[1.5, 0.5])
        .expect("norm weight");
    let mut normalized = b
        .allocate_f32(Shape::new(&[3, 2]).expect("shape"))
        .expect("normalized");
    b.row_rms_norm(&mut normalized, &out, &norm, 1e-5)
        .expect("rms");
    result.extend(read(b, &normalized));
    let mut sum = b
        .allocate_f32(Shape::new(&[3, 2]).expect("shape"))
        .expect("sum");
    let mut fused = b
        .allocate_f32(Shape::new(&[3, 2]).expect("shape"))
        .expect("fused");
    b.add_row_rms_norm(&mut sum, &mut fused, &out, &normalized, &norm, 1e-5)
        .expect("fused rms");
    result.extend(read(b, &sum));
    result.extend(read(b, &fused));
    let mut activation = b
        .allocate_f32(Shape::new(&[3, 2]).expect("shape"))
        .expect("act");
    b.swiglu(&mut activation, &out, &normalized)
        .expect("swiglu");
    result.extend(read(b, &activation));
    b.multiply(&mut activation, &out, &normalized)
        .expect("multiply");
    result.extend(read(b, &activation));
    let mut gathered = b
        .allocate_f32(Shape::new(&[2, 5]).expect("shape"))
        .expect("gathered");
    b.gather_rows(&mut gathered, &input, TokenIds::Host(&[2, 0]))
        .expect("gather");
    result.extend(read(b, &gathered));
    let mut columns = b
        .allocate_f32(Shape::new(&[3, 3]).expect("shape"))
        .expect("columns");
    b.gather_columns(&mut columns, &input, &[4, 0, 4])
        .expect("columns");
    result.extend(read(b, &columns));
    let mut copied = b
        .allocate_f32(Shape::new(&[3, 3]).expect("shape"))
        .expect("copy");
    b.copy(&mut copied, &columns).expect("copy");
    b.copy_rect_2d(&mut copied, &input, RectCopy2d::new(1, 1, 0, 0, 2, 2))
        .expect("rectangle");
    result.extend(read(b, &copied));
    let mut max = b
        .allocate_f32(Shape::new(&[3]).expect("shape"))
        .expect("max");
    b.argmax(&mut max, &input).expect("argmax");
    result.extend(read(b, &max));
    b.argmax_masked(&mut max, &input, &[0b00111])
        .expect("masked max");
    result.extend(read(b, &max));
    result
}
#[test]
#[ignore = "requires real native Metal"]
fn dense_norm_copy_selectors_and_fused_operations_match_cpu() {
    let mut cpu = CpuBackend::new(1, limits());
    let mut gpu = metal();
    close(&dense(&mut cpu), &dense(&mut gpu));
    assert!(
        gpu.dispatch_counts()
            .get("dense_linear")
            .copied()
            .unwrap_or(0)
            > 0
    );
    assert_eq!(gpu.device_info().api, "metal");
}

fn post_norm_and_gate<B: InferenceOps>(b: &mut B, width: usize) -> Vec<f32> {
    let shape = Shape::new(&[3, width as u64]).expect("shape");
    let vector = Shape::new(&[width as u64]).expect("vector");
    let mut rows = flash_synth(3 * width, 13);
    rows[width..2 * width].fill(1.25);
    let input = b.upload_f32(shape, &rows).expect("input");
    let residual = b
        .upload_f32(shape, &flash_synth(3 * width, 1))
        .expect("residual");
    let gain = b.upload_f32(vector, &flash_synth(width, 2)).expect("gain");
    let bias = b.upload_f32(vector, &flash_synth(width, 3)).expect("bias");
    let mut out = b.allocate_f32(shape).expect("output");
    b.rms_norm_add(&mut out, &residual, &input, &gain, 0.125)
        .expect("normalize before residual");
    let mut values = read(b, &out);
    b.layer_norm(&mut out, &input, &gain, &bias, 0.03125)
        .expect("layer norm");
    values.extend(read(b, &out));
    b.add_bias(&mut out, &input, &bias).expect("column bias");
    values.extend(read(b, &out));
    let gate = b
        .upload_f32(
            Shape::new(&[3, 2]).expect("gates"),
            &[0., 1., -2., 4., 100., -100.],
        )
        .expect("gate");
    let heads = PackedHeadSpec::new(2, u32::try_from(width / 2).expect("head dim")).expect("heads");
    b.sigmoid_gate_heads(&mut out, &input, &gate, heads)
        .expect("head gate");
    values.extend(read(b, &out));
    values
}

fn activations<B: InferenceOps>(b: &mut B) -> Vec<f32> {
    let shape = Shape::new(&[13]).expect("shape");
    let input = b
        .upload_f32(
            shape,
            &[
                -10., -5., -3., -2.7, -1., -0.25, 0., 0.125, 0.5, 1., 2.7, 3., 9.,
            ],
        )
        .expect("input");
    let mut out = b.allocate_f32(shape).expect("output");
    b.gelu(&mut out, &input).expect("erf GELU");
    let mut values = read(b, &out);
    b.silu(&mut out, &input).expect("SiLU");
    values.extend(read(b, &out));
    values
}

#[test]
#[ignore = "requires real native Metal"]
fn post_norm_gate_affine_and_activations_match_cpu() {
    let mut cpu = CpuBackend::new(1, limits());
    let mut gpu = metal();
    for op in [
        OperationKind::RmsNormAdd,
        OperationKind::SigmoidGateHeads,
        OperationKind::LayerNorm,
        OperationKind::AddBias,
        OperationKind::Gelu,
        OperationKind::Silu,
    ] {
        assert!(gpu.capabilities().operations.contains(op), "{op:?}");
    }
    for width in [6, 34, 1024] {
        close(
            &post_norm_and_gate(&mut cpu, width),
            &post_norm_and_gate(&mut gpu, width),
        );
    }
    let counts = gpu.dispatch_counts();
    for kernel in ["rms_norm_add", "layer_norm"] {
        assert_eq!(counts.get(kernel), Some(&1), "{kernel} narrow fallback");
    }
    for kernel in ["rms_norm_add_simd32", "layer_norm_simd32"] {
        assert_eq!(counts.get(kernel), Some(&2), "{kernel} cooperative rows");
    }
    let expected = activations(&mut cpu);
    let actual = activations(&mut gpu);
    assert_eq!(actual.len(), expected.len());
    for (reference, value) in expected.into_iter().zip(actual) {
        // The tanh GELU approximation differs by more than 4e-4 near ±2.7.
        assert!(
            (reference - value).abs() < 1e-6,
            "CPU={reference}, Metal={value}"
        );
    }
}

fn stride_two<B: InferenceOps>(b: &mut B, spec: Conv2dStride2Spec) -> Vec<f32> {
    let input_shape = spec.input_shape().expect("input shape");
    let weight_shape = spec.weight_shape().expect("weight shape");
    let data = |shape: Shape, seed| {
        flash_synth(
            usize::try_from(shape.element_count().expect("size")).expect("count"),
            seed,
        )
    };
    let input = b
        .upload_f32(input_shape, &data(input_shape, 5))
        .expect("input");
    let weight = b
        .upload_f32(weight_shape, &data(weight_shape, 11))
        .expect("weight");
    let channels = Shape::new(&[u64::from(spec.out_channels())]).expect("channels");
    let bias = b.upload_f32(channels, &data(channels, 7)).expect("bias");
    let mut out = b
        .allocate_f32(spec.output_shape().expect("shape"))
        .expect("output");
    b.conv2d_3x3_stride2(&mut out, &input, &weight, &bias, spec)
        .expect("convolve");
    read(b, &out)
}

#[test]
#[ignore = "requires real native Metal"]
fn stride_two_regular_and_depthwise_match_cpu_at_padded_edges() {
    let mut cpu = CpuBackend::new(1, limits());
    let mut gpu = metal();
    assert!(
        gpu.capabilities()
            .operations
            .contains(OperationKind::Conv2dStride2)
    );
    for (height, width) in [(1, 1), (5, 4), (6, 7)] {
        for depthwise in [false, true] {
            for silu in [false, true] {
                let channels = if depthwise { 2 } else { 3 };
                let spec = Conv2dStride2Spec::new(2, channels, height, width, depthwise, silu)
                    .expect("convolution geometry");
                close(&stride_two(&mut cpu, spec), &stride_two(&mut gpu, spec));
            }
        }
    }
}

#[test]
#[ignore = "requires real native Metal"]
fn invalid_affine_gate_and_convolution_inputs_preserve_outputs_and_dispatches() {
    let mut gpu = metal();
    let shape = Shape::new(&[2, 4]).expect("shape");
    let input = gpu.allocate_f32(shape).expect("input");
    let mut out = gpu.upload_f32(shape, &[7.; 8]).expect("output");
    let vector = gpu
        .allocate_f32(Shape::new(&[4]).expect("vector"))
        .expect("weight");
    let wrong = gpu
        .allocate_f32(Shape::new(&[1, 4]).expect("wrong rank"))
        .expect("bad bias");
    let heads = PackedHeadSpec::new(2, 2).expect("heads");
    let spec = Conv2dStride2Spec::new(1, 1, 2, 4, false, true).expect("spec");
    let before = gpu.dispatch_counts();
    for epsilon in [0., -1., f32::NAN, f32::INFINITY] {
        assert!(
            gpu.rms_norm_add(&mut out, &input, &input, &vector, epsilon)
                .is_err()
        );
        assert!(
            gpu.layer_norm(&mut out, &input, &vector, &vector, epsilon)
                .is_err()
        );
    }
    assert!(gpu.add_bias(&mut out, &input, &wrong).is_err());
    assert!(
        gpu.sigmoid_gate_heads(&mut out, &input, &wrong, heads)
            .is_err()
    );
    assert!(
        gpu.conv2d_3x3_stride2(&mut out, &input, &wrong, &vector, spec)
            .is_err()
    );
    assert_eq!(gpu.dispatch_counts(), before);
    assert_eq!(read(&gpu, &out), [7.; 8]);
}

fn packed<B: InferenceOps>(b: &mut B, format: u32) -> Vec<f32> {
    let width = 256_usize;
    let rows = 3_usize;
    let bytes = match format {
        0 => width / 4,
        1 => width / 2,
        _ => width,
    };
    let stream: Vec<_> = (0..rows * bytes)
        .map(|i| match format {
            0 => 0x24_u8,
            1 => u8::try_from(i % 256).expect("byte"),
            _ => {
                if i % 2 == 0 {
                    3
                } else {
                    251
                }
            }
        })
        .collect();
    let codes = b
        .upload_u8_classified(
            Shape::new(&[rows as u64, bytes as u64]).expect("shape"),
            &stream,
            AllocationClass::Weight,
        )
        .expect("codes");
    let scales = b
        .upload_f32(
            Shape::new(&[3, 2]).expect("shape"),
            &[0.125, 0.25, 0.5, 0.125, 0.25, 0.5],
        )
        .expect("scales");
    let values: Vec<_> = (0..2 * width)
        .map(|i| ((i % 13) as f32 - 6.) * 0.03125)
        .collect();
    let input = b
        .upload_f32(Shape::new(&[2, 256]).expect("shape"), &values)
        .expect("input");
    let mut out = b
        .allocate_f32(Shape::new(&[2, 3]).expect("shape"))
        .expect("out");
    b.packed_linear(&mut out, &input, &codes, &scales)
        .expect("packed");
    let mut result = read(b, &out);
    let mut second = b
        .allocate_f32(Shape::new(&[2, 3]).expect("shape"))
        .expect("second");
    b.packed_linear_pair(
        &mut out,
        &mut second,
        &input,
        &codes,
        &scales,
        &codes,
        &scales,
    )
    .expect("pair");
    result.extend(read(b, &out));
    result.extend(read(b, &second));
    b.packed_swiglu_pair(&mut out, &input, &codes, &scales, &codes, &scales)
        .expect("packed swiglu pair");
    result.extend(read(b, &out));
    b.packed_swiglu_linear(&mut out, &input, &input, &codes, &scales)
        .expect("packed swiglu linear");
    result.extend(read(b, &out));
    let mut gather = b
        .allocate_f32(Shape::new(&[2, 256]).expect("shape"))
        .expect("gather");
    b.packed_gather_rows(&mut gather, &codes, &scales, TokenIds::Host(&[2, 0]))
        .expect("packed gather");
    result.extend(read(b, &gather));
    result
}
#[test]
#[ignore = "requires real native Metal"]
fn ternary_nf4_and_signed_int8_streams_match_cpu() {
    for format in 0..3 {
        let mut cpu = CpuBackend::new(1, limits());
        let mut gpu = metal();
        close(&packed(&mut cpu, format), &packed(&mut gpu, format));
    }
}
fn attention_conv<B: EncoderOps>(b: &mut B) -> Vec<f32> {
    let heads = PackedHeadSpec::new(2, 4).expect("heads");
    let kvheads = PackedHeadSpec::new(1, 4).expect("kv heads");
    let spec = GqaSpec::new(2, 1, 4).expect("GQA");
    let values: Vec<_> = (0..32).map(|i| (i as f32 - 15.) * 0.025).collect();
    let q = b
        .upload_f32(Shape::new(&[4, 8]).expect("shape"), &values)
        .expect("q");
    let kv: Vec<_> = (0..16).map(|i| (i as f32 - 7.) * 0.05).collect();
    let k = b
        .upload_f32(Shape::new(&[4, 4]).expect("shape"), &kv)
        .expect("k");
    let v = b
        .upload_f32(
            Shape::new(&[4, 4]).expect("shape"),
            &kv.iter().map(|x| x + 0.1).collect::<Vec<_>>(),
        )
        .expect("v");
    let qweight = b
        .upload_f32(Shape::new(&[4]).expect("shape"), &[1., 0.8, 1.2, 1.])
        .expect("qweight");
    let kweight = b
        .upload_f32(Shape::new(&[4]).expect("shape"), &[0.9, 1., 1., 1.1])
        .expect("kweight");
    let mut qo = b
        .allocate_f32(Shape::new(&[4, 8]).expect("shape"))
        .expect("qo");
    let mut ko = b
        .allocate_f32(Shape::new(&[4, 4]).expect("shape"))
        .expect("ko");
    b.qk_norm_rope(
        &mut qo,
        &mut ko,
        &q,
        &k,
        &qweight,
        &kweight,
        &[0, 1, 0, 0],
        RotarySpec::new(heads, 10000.).expect("rope"),
        kvheads,
        1e-5,
    )
    .expect("QK norm rope");
    let mut result = read(b, &qo);
    result.extend(read(b, &ko));
    let mut out = b
        .allocate_f32(Shape::new(&[4, 8]).expect("shape"))
        .expect("attention out");
    let segments = EncoderSegments::new(vec![1, 1, 2, 0]).expect("segments");
    b.bidirectional_gqa(&mut out, &qo, &ko, &v, &segments, spec)
        .expect("encoder GQA");
    result.extend(read(b, &out));
    let mut kc = b
        .allocate_f32(Shape::new(&[6, 4]).expect("shape"))
        .expect("key cache");
    let mut vc = b
        .allocate_f32(Shape::new(&[6, 4]).expect("shape"))
        .expect("value cache");
    let mut length = 0;
    b.causal_gqa(&mut out, &qo, &ko, &v, &mut kc, &mut vc, &mut length, spec)
        .expect("causal GQA");
    assert_eq!(length, 4);
    result.extend(read(b, &out));
    let conv = GatedShortConvSpec::new(2, 3).expect("conv");
    let pv: Vec<_> = (0..24).map(|i| (i as f32 - 10.) * 0.0625).collect();
    let projection = b
        .upload_f32(Shape::new(&[4, 6]).expect("shape"), &pv)
        .expect("projection");
    let kernel = b
        .upload_f32(
            Shape::new(&[2, 3]).expect("shape"),
            &[0.25, 0.5, -0.125, 0.75, -0.25, 0.125],
        )
        .expect("kernel");
    let mut history = b
        .upload_f32(Shape::new(&[2, 2]).expect("shape"), &[0.1, 0.2, 0.3, 0.4])
        .expect("history");
    let mut co = b
        .allocate_f32(Shape::new(&[4, 2]).expect("shape"))
        .expect("conv output");
    b.gated_short_convolution(&mut co, &projection, &kernel, &mut history, conv)
        .expect("causal conv");
    result.extend(read(b, &co));
    result.extend(read(b, &history));
    b.centered_gated_convolution(&mut co, &projection, &kernel, &segments, conv)
        .expect("encoder conv");
    result.extend(read(b, &co));
    result
}
#[test]
#[ignore = "requires real native Metal"]
fn causal_and_segmented_attention_convolution_rope_match_cpu() {
    let mut cpu = CpuBackend::new(1, limits());
    let mut gpu = metal();
    close(&attention_conv(&mut cpu), &attention_conv(&mut gpu));
}
#[test]
#[ignore = "requires real native Metal"]
fn foreign_and_stale_buffers_reject_before_dispatch() {
    let mut a = metal();
    let mut b = metal();
    let source = a
        .upload_f32(Shape::new(&[1, 2]).expect("shape"), &[1., 2.])
        .expect("source");
    let mut output = b
        .allocate_f32(Shape::new(&[1, 2]).expect("shape"))
        .expect("output");
    assert_eq!(
        b.copy(&mut output, &source),
        Err(ExecutorError::WrongBackend)
    );
    let mut own = a
        .allocate_f32(Shape::new(&[1, 2]).expect("shape"))
        .expect("own");
    a.advance_generation().expect("generation");
    assert_eq!(a.copy(&mut own, &source), Err(ExecutorError::StaleBuffer));
    assert!(a.dispatch_counts().is_empty());
}
#[test]
#[ignore = "requires real native Metal"]
fn readback_is_snapshot_and_queued_buffers_survive_drop() {
    let mut gpu = metal();
    let source = gpu
        .upload_f32(Shape::new(&[4]).expect("shape"), &[1., 2., 3., 4.])
        .expect("source");
    let mut destination = gpu
        .allocate_f32(Shape::new(&[4]).expect("shape"))
        .expect("destination");
    gpu.copy(&mut destination, &source).expect("copy");
    let snapshot = gpu.read_f32_async(&destination).expect("snapshot");
    let replacement = gpu
        .upload_f32(Shape::new(&[4]).expect("shape"), &[5., 6., 7., 8.])
        .expect("replacement");
    gpu.copy(&mut destination, &replacement).expect("replace");
    drop(source);
    drop(replacement);
    assert_eq!(wait(snapshot), vec![1., 2., 3., 4.]);
    assert_eq!(read(&gpu, &destination), vec![5., 6., 7., 8.]);
    let peak = gpu.peak_accounted_bytes().expect("peak");
    assert!(peak >= 64);
    drop(destination);
    wait(gpu.fence().expect("fence"));
    assert_eq!(gpu.resource_report().total_owned_bytes().expect("total"), 0);
}
#[test]
#[ignore = "requires real native Metal"]
fn retirement_preserves_rejected_payload_and_unresolved_submission() {
    let mut a = metal();
    let b = metal();
    let buffer = a
        .upload_f32(Shape::new(&[4]).expect("shape"), &[1., 2., 3., 4.])
        .expect("buffer");
    let mut fence = a.fence().expect("fence");
    assert!(matches!(fence.cancel(), Err(ExecutorError::Unsupported(_))));
    let rejected = b
        .fence_retirement()
        .retire(fence, vec![buffer])
        .expect_err("foreign retirement rejected");
    assert_eq!(rejected.cause(), &ExecutorError::WrongBackend);
    let (_, fence, retained) = rejected.into_parts();
    assert!(
        a.fence_retirement().retire(fence, retained).is_ok(),
        "own retirement"
    );
    let queue = a.fence_retirement();
    let start = Instant::now();
    while queue.has_unresolved() {
        queue.poll_retired();
        assert!(start.elapsed() < Duration::from_secs(20));
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(a.resource_report().total_owned_bytes().expect("total"), 0);
}
#[test]
#[ignore = "requires real native Metal"]
fn empty_readback_and_nonfinite_device_selectors_are_defined() {
    let mut gpu = metal();
    let empty = gpu
        .allocate_f32(Shape::new(&[0, 3]).expect("shape"))
        .expect("empty");
    assert!(read(&gpu, &empty).is_empty());
    let table = gpu
        .upload_f32(Shape::new(&[2, 2]).expect("shape"), &[1., 2., 3., 4.])
        .expect("table");
    let ids = gpu
        .upload_f32(
            Shape::new(&[3]).expect("shape"),
            &[f32::NAN, f32::INFINITY, -1.],
        )
        .expect("ids");
    let mut output = gpu
        .allocate_f32(Shape::new(&[3, 2]).expect("shape"))
        .expect("out");
    gpu.gather_rows(&mut output, &table, TokenIds::Device(&ids))
        .expect("gather");
    assert!(read(&gpu, &output).iter().all(|value| value.is_nan()));
}

#[test]
#[ignore = "requires real native Metal"]
fn masked_encoder_values_never_read_inactive_infinities() {
    let mut gpu = metal();
    let q = gpu
        .upload_f32(Shape::new(&[2, 2]).expect("shape"), &[1., 1., 1., 1.])
        .expect("query");
    let k = gpu
        .upload_f32(
            Shape::new(&[2, 2]).expect("shape"),
            &[0.5, 0.5, f32::INFINITY, f32::INFINITY],
        )
        .expect("key");
    let v = gpu
        .upload_f32(
            Shape::new(&[2, 2]).expect("shape"),
            &[2., 3., f32::INFINITY, f32::INFINITY],
        )
        .expect("value");
    let mut out = gpu
        .allocate_f32(Shape::new(&[2, 2]).expect("shape"))
        .expect("output");
    gpu.bidirectional_gqa(
        &mut out,
        &q,
        &k,
        &v,
        &EncoderSegments::new(vec![1, 0]).expect("segments"),
        GqaSpec::new(1, 1, 2).expect("spec"),
    )
    .expect("GQA");
    assert_eq!(read(&gpu, &out), vec![2., 3., 0., 0.]);
}

#[test]
#[ignore = "requires real native Metal"]
fn invalid_qk_head_dimensions_preserve_outputs_counts_and_resources() {
    let mut gpu = metal();
    let q = gpu
        .upload_f32(Shape::new(&[1, 2]).expect("query shape"), &[1., 2.])
        .expect("query");
    let qw = gpu
        .upload_f32(Shape::new(&[2]).expect("weight shape"), &[1., 1.])
        .expect("query weight");
    for dimension in [3_u32, 4] {
        let key_values = vec![1.; usize::try_from(dimension).expect("dimension")];
        let k = gpu
            .upload_f32(
                Shape::new(&[1, u64::from(dimension)]).expect("key shape"),
                &key_values,
            )
            .expect("key");
        let kw = gpu
            .upload_f32(
                Shape::new(&[u64::from(dimension)]).expect("key weight shape"),
                &key_values,
            )
            .expect("key weight");
        let mut qo = gpu
            .upload_f32(Shape::new(&[1, 2]).expect("query output shape"), &[8., 9.])
            .expect("query output");
        let sentinel = vec![7.; usize::try_from(dimension).expect("dimension")];
        let mut ko = gpu
            .upload_f32(
                Shape::new(&[1, u64::from(dimension)]).expect("key output shape"),
                &sentinel,
            )
            .expect("key output");
        let counts = gpu.dispatch_counts();
        let resources = gpu.resource_report();
        let peak = gpu.peak_accounted_bytes().expect("peak");
        assert!(
            gpu.qk_norm_rope(
                &mut qo,
                &mut ko,
                &q,
                &k,
                &qw,
                &kw,
                &[0],
                RotarySpec::new(PackedHeadSpec::new(1, 2).expect("query heads"), 10000.)
                    .expect("query rotary"),
                PackedHeadSpec::new(1, dimension).expect("key heads"),
                1e-5
            )
            .is_err()
        );
        assert_eq!(gpu.dispatch_counts(), counts);
        assert_eq!(gpu.resource_report(), resources);
        assert_eq!(gpu.peak_accounted_bytes().expect("peak"), peak);
        assert_eq!(read(&gpu, &qo), vec![8., 9.]);
        assert_eq!(read(&gpu, &ko), sentinel);
    }
}

#[test]
#[ignore = "requires real native Metal"]
fn readback_fits_four_independent_sixteen_byte_allocations() {
    let mut gpu = MetalBackend::new(
        89,
        ResourceLimits {
            max_allocation_bytes: 16,
            max_total_bytes: 64,
            max_pending_operations: 2,
        },
    )
    .expect("native Metal");
    let source = gpu
        .upload_f32(Shape::new(&[4]).expect("shape"), &[1., 2., 3., 4.])
        .expect("source");
    assert_eq!(read(&gpu, &source), vec![1., 2., 3., 4.]);
    assert_eq!(gpu.peak_accounted_bytes().expect("peak"), 64);
    assert_eq!(
        gpu.resource_report().total_owned_bytes().expect("total"),
        16
    );
}

#[test]
#[ignore = "requires real native Metal"]
fn dense_and_packed_gather_compare_large_row_bounds_as_integers() {
    // The last valid id is exactly representable; the table's odd row count
    // rounds down if converted to F32. This also exercises the uint cast guard.
    const ROWS: u64 = 16_777_217;
    let mut gpu = MetalBackend::new(
        90,
        ResourceLimits {
            max_allocation_bytes: 1 << 30,
            max_total_bytes: 2 << 30,
            max_pending_operations: 8,
        },
    )
    .expect("native Metal");
    let ids = gpu
        .upload_f32(
            Shape::new(&[3]).expect("ids shape"),
            &[16_777_216., 16_777_218., 4_294_967_296.],
        )
        .expect("device ids");
    let table = gpu
        .allocate_f32(Shape::new(&[ROWS, 1]).expect("dense table shape"))
        .expect("dense table");
    let mut selected = gpu
        .allocate_f32(Shape::new(&[3, 1]).expect("dense output shape"))
        .expect("dense output");
    gpu.gather_rows(&mut selected, &table, TokenIds::Device(&ids))
        .expect("dense gather");
    let values = read(&gpu, &selected);
    assert_eq!(values[0], 0.);
    assert!(values[1..].iter().all(|value| value.is_nan()));
    drop(table);
    drop(selected);

    let code_bytes = usize::try_from(ROWS * 32).expect("code bytes");
    let codes = gpu
        .upload_u8_classified(
            Shape::new(&[ROWS, 32]).expect("codes shape"),
            &vec![0; code_bytes],
            AllocationClass::Weight,
        )
        .expect("ternary codes");
    let scales = gpu
        .allocate_f32(Shape::new(&[ROWS, 1]).expect("scale shape"))
        .expect("zero scales");
    let mut selected = gpu
        .allocate_f32(Shape::new(&[3, 128]).expect("packed output shape"))
        .expect("packed output");
    gpu.packed_gather_rows(&mut selected, &codes, &scales, TokenIds::Device(&ids))
        .expect("packed gather");
    let values = read(&gpu, &selected);
    assert!(values[..128].iter().all(|&value| value == 0.));
    assert!(values[128..].iter().all(|value| value.is_nan()));
}

fn short_history_and_even_convolution<B: EncoderOps>(backend: &mut B) -> Vec<f32> {
    let projection = backend
        .upload_f32(
            Shape::new(&[1, 6]).expect("shape"),
            &[2., 3., 4., 5., 6., 7.],
        )
        .expect("projection");
    let kernel = backend
        .upload_f32(
            Shape::new(&[2, 4]).expect("shape"),
            &[0.5, 0.25, 0.125, 1., 0.5, 0.25, 0.125, 1.],
        )
        .expect("kernel");
    let mut history = backend
        .upload_f32(
            Shape::new(&[3, 2]).expect("shape"),
            &[1., 2., 3., 4., 5., 6.],
        )
        .expect("history");
    let mut output = backend
        .allocate_f32(Shape::new(&[1, 2]).expect("shape"))
        .expect("output");
    backend
        .gated_short_convolution(
            &mut output,
            &projection,
            &kernel,
            &mut history,
            GatedShortConvSpec::new(2, 4).expect("spec"),
        )
        .expect("short causal convolution");
    let mut values = read(backend, &output);
    values.extend(read(backend, &history));
    let projection = backend
        .upload_f32(
            Shape::new(&[3, 3]).expect("shape"),
            &[1., 1., 1., 1., 1., 2., 1., 1., 3.],
        )
        .expect("even projection");
    let kernel = backend
        .upload_f32(Shape::new(&[1, 4]).expect("shape"), &[1., 2., 3., 4.])
        .expect("even kernel");
    let mut output = backend
        .allocate_f32(Shape::new(&[3, 1]).expect("shape"))
        .expect("even output");
    backend
        .centered_gated_convolution(
            &mut output,
            &projection,
            &kernel,
            &EncoderSegments::single(3).expect("single segment"),
            GatedShortConvSpec::new(1, 4).expect("spec"),
        )
        .expect("even centered convolution");
    values.extend(read(backend, &output));
    backend
        .centered_gated_convolution(
            &mut output,
            &projection,
            &kernel,
            &EncoderSegments::new(vec![1, 1, 2]).expect("segments"),
            GatedShortConvSpec::new(1, 4).expect("spec"),
        )
        .expect("even segmented convolution");
    values.extend(read(backend, &output));
    values
}
#[test]
#[ignore = "requires real native Metal"]
fn short_history_updates_and_even_centered_crop_match_cpu() {
    let mut cpu = CpuBackend::new(1, limits());
    let mut gpu = metal();
    let expected = vec![
        55.5, 118.75, 3., 4., 5., 6., 12., 21., 11., 20., 14., 11., 8., 9.,
    ];
    assert_eq!(short_history_and_even_convolution(&mut cpu), expected);
    assert_eq!(short_history_and_even_convolution(&mut gpu), expected);
}

#[test]
#[ignore = "requires actual Metal device and cooperative RMS shader compilation"]
fn cooperative_rms_matches_cpu_at_group_boundaries() {
    fn run<B: InferenceOps>(backend: &mut B, width: u64) -> Vec<f32> {
        let shape = Shape::new(&[3, width]).expect("RMS shape");
        let input: Vec<_> = (0..3 * width)
            .map(|i| {
                if i < width {
                    0.0
                } else {
                    ((i * 17 % 101) as f32 - 50.0) * 0.125
                }
            })
            .collect();
        let weights: Vec<_> = (0..width).map(|i| 0.5 + (i % 11) as f32 * 0.125).collect();
        let source = backend.upload_f32(shape, &input).expect("RMS input");
        let gain = backend
            .upload_f32(Shape::new(&[width]).expect("gain shape"), &weights)
            .expect("RMS gain");
        let mut output = backend.allocate_f32(shape).expect("RMS output");
        backend
            .row_rms_norm(&mut output, &source, &gain, 1e-5)
            .expect("RMS dispatch");
        read(backend, &output)
    }

    let mut gpu = metal();
    let mut cpu = CpuBackend::new(78, limits());
    for width in [64, 255, 256, 257, 1024, 1025] {
        close(&run(&mut cpu, width), &run(&mut gpu, width));
    }
    let counts = gpu.dispatch_counts();
    assert_eq!(
        counts.get("rms_norm"),
        Some(&1),
        "non-SIMD32 small-row scalar fallback"
    );
    assert_eq!(
        counts.get("rms_norm_simd32"),
        Some(&1),
        "narrow 1-SIMD pipeline admission"
    );
    assert_eq!(
        counts.get("rms_norm_simd"),
        Some(&4),
        "cooperative pipeline admission"
    );
}

#[test]
#[ignore = "requires real native Metal"]
fn dependent_dispatches_survive_copy_and_submission_boundaries() {
    let mut gpu = metal();
    let shape = Shape::new(&[4]).expect("shape");
    let input = gpu.upload_f32(shape, &[1., 2., 3., 4.]).expect("input");
    let mut doubled = gpu.allocate_f32(shape).expect("doubled");
    let mut squared = gpu.allocate_f32(shape).expect("squared");
    let mut copied = gpu.allocate_f32(shape).expect("copied");
    let mut result = gpu.allocate_f32(shape).expect("result");
    gpu.add(&mut doubled, &input, &input)
        .expect("first compute");
    gpu.multiply(&mut squared, &doubled, &doubled)
        .expect("dependent compute");
    gpu.copy(&mut copied, &squared).expect("blit boundary");
    gpu.add(&mut result, &copied, &input)
        .expect("compute after blit");
    assert_eq!(read(&gpu, &result), [5., 18., 39., 68.]);
    gpu.add(&mut result, &copied, &doubled)
        .expect("new submission");
    assert_eq!(read(&gpu, &result), [6., 20., 42., 72.]);
}

#[test]
#[ignore = "requires real native Metal"]
fn allocate_f32_uninit_respects_limits_and_generation_while_classified_stays_zeroed() {
    let mut gpu = MetalBackend::new(
        91,
        ResourceLimits {
            max_allocation_bytes: 64,
            max_total_bytes: 192,
            max_pending_operations: 4,
        },
    )
    .expect("native Metal");
    let shape = Shape::new(&[8]).expect("shape");
    let zeroed = gpu
        .allocate_f32_classified(shape, AllocationClass::Scratch)
        .expect("classified");
    assert_eq!(read(&gpu, &zeroed), vec![0.0_f32; 8]);
    assert_eq!(gpu.resource_report().scratch_bytes, 32);

    let mut uninit = gpu
        .allocate_f32_uninit(shape, AllocationClass::Cache)
        .expect("uninit");
    assert_eq!(gpu.resource_report().cache_bytes, 32);
    let source = gpu
        .upload_f32_classified(
            shape,
            &[1., 2., 3., 4., 5., 6., 7., 8.],
            AllocationClass::Weight,
        )
        .expect("source");
    gpu.copy(&mut uninit, &source).expect("overwrite uninit");
    assert_eq!(read(&gpu, &uninit), vec![1., 2., 3., 4., 5., 6., 7., 8.]);

    let before = gpu.resource_report();
    assert!(matches!(
        gpu.allocate_f32_uninit(
            Shape::new(&[17]).expect("oversized"),
            AllocationClass::Scratch
        ),
        Err(ExecutorError::ResourceLimit(_))
    ));
    assert_eq!(gpu.resource_report(), before);

    gpu.advance_generation().expect("generation");
    assert_eq!(
        gpu.copy(&mut uninit, &source),
        Err(ExecutorError::StaleBuffer)
    );
}

fn flash_synth(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 13 + seed * 7) % 41) as f32 - 20.0) * 0.03125)
        .collect()
}

fn run_causal_prefill_and_decode<B: InferenceOps>(
    b: &mut B,
    spec: GqaSpec,
    prefill_tokens: usize,
    decode_steps: usize,
) -> Vec<f32> {
    let q_width = usize::try_from(spec.query_heads().packed_width().expect("q width"))
        .expect("q width usize");
    let kv_width = usize::try_from(spec.key_value_heads().packed_width().expect("kv width"))
        .expect("kv width usize");
    let capacity = u64::try_from(prefill_tokens + decode_steps).expect("cap");
    let mut kc = b
        .allocate_f32(Shape::new(&[capacity, kv_width as u64]).expect("kc"))
        .expect("kc");
    let mut vc = b
        .allocate_f32(Shape::new(&[capacity, kv_width as u64]).expect("vc"))
        .expect("vc");
    let mut cache_len = 0_u64;
    let mut results = Vec::new();

    // Prefill in two chunks to exercise both offset=0 and non-zero cache_offset.
    let first_chunk = (prefill_tokens / 3).max(1);
    let second_chunk = prefill_tokens - first_chunk;
    for (chunk_idx, chunk) in [first_chunk, second_chunk].into_iter().enumerate() {
        if chunk == 0 {
            continue;
        }
        let q = b
            .upload_f32(
                Shape::new(&[chunk as u64, q_width as u64]).expect("q"),
                &flash_synth(chunk * q_width, chunk_idx + 1),
            )
            .expect("q");
        let k = b
            .upload_f32(
                Shape::new(&[chunk as u64, kv_width as u64]).expect("k"),
                &flash_synth(chunk * kv_width, chunk_idx + 11),
            )
            .expect("k");
        let v = b
            .upload_f32(
                Shape::new(&[chunk as u64, kv_width as u64]).expect("v"),
                &flash_synth(chunk * kv_width, chunk_idx + 21),
            )
            .expect("v");
        let mut out = b
            .allocate_f32(Shape::new(&[chunk as u64, q_width as u64]).expect("out"))
            .expect("out");
        b.causal_gqa(&mut out, &q, &k, &v, &mut kc, &mut vc, &mut cache_len, spec)
            .expect("causal prefill");
        results.extend(read(b, &out));
    }

    // Single-token decode steps across awkward total lengths.
    for step in 0..decode_steps {
        let q = b
            .upload_f32(
                Shape::new(&[1, q_width as u64]).expect("q"),
                &flash_synth(q_width, 100 + step),
            )
            .expect("q");
        let k = b
            .upload_f32(
                Shape::new(&[1, kv_width as u64]).expect("k"),
                &flash_synth(kv_width, 200 + step),
            )
            .expect("k");
        let v = b
            .upload_f32(
                Shape::new(&[1, kv_width as u64]).expect("v"),
                &flash_synth(kv_width, 300 + step),
            )
            .expect("v");
        let mut out = b
            .allocate_f32(Shape::new(&[1, q_width as u64]).expect("out"))
            .expect("out");
        b.causal_gqa(&mut out, &q, &k, &v, &mut kc, &mut vc, &mut cache_len, spec)
            .expect("causal decode");
        results.extend(read(b, &out));
    }
    results
}

fn run_bidirectional_flash<B: EncoderOps>(
    b: &mut B,
    spec: GqaSpec,
    tokens: usize,
    seg_ids: Vec<u32>,
) -> Vec<f32> {
    let q_width = usize::try_from(spec.query_heads().packed_width().expect("q width"))
        .expect("q width usize");
    let kv_width = usize::try_from(spec.key_value_heads().packed_width().expect("kv width"))
        .expect("kv width usize");
    let q = b
        .upload_f32(
            Shape::new(&[tokens as u64, q_width as u64]).expect("q"),
            &flash_synth(tokens * q_width, 7),
        )
        .expect("q");
    let k = b
        .upload_f32(
            Shape::new(&[tokens as u64, kv_width as u64]).expect("k"),
            &flash_synth(tokens * kv_width, 17),
        )
        .expect("k");
    let v = b
        .upload_f32(
            Shape::new(&[tokens as u64, kv_width as u64]).expect("v"),
            &flash_synth(tokens * kv_width, 29),
        )
        .expect("v");
    let mut out = b
        .allocate_f32(Shape::new(&[tokens as u64, q_width as u64]).expect("out"))
        .expect("out");
    let segments = EncoderSegments::new(seg_ids).expect("segments");
    b.bidirectional_gqa(&mut out, &q, &k, &v, &segments, spec)
        .expect("bidirectional gqa");
    read(b, &out)
}

#[test]
#[ignore = "requires real native Metal"]
fn flash_attention_causal_and_bidirectional_match_cpu_across_dims_groups_and_lengths() {
    let mut cpu = CpuBackend::new(1, limits());
    let mut gpu = metal();

    // Sweep head_dim in {32, 64, 128} and G in {1, 2, 4, 8}.
    for head_dim in [32_u32, 64, 128] {
        for group_size in [1_u32, 2, 4, 8] {
            let kv_heads = 2_u32;
            let spec = GqaSpec::new(kv_heads * group_size, kv_heads, head_dim).expect("spec");
            let expected = run_causal_prefill_and_decode(&mut cpu, spec, 17, 5);
            let actual = run_causal_prefill_and_decode(&mut gpu, spec, 17, 5);
            close(&expected, &actual);
        }
    }

    // Long causal length (257) at D=64, G=2.
    let grouped = GqaSpec::new(4, 2, 64).expect("grouped spec");
    close(
        &run_causal_prefill_and_decode(&mut cpu, grouped, 255, 2),
        &run_causal_prefill_and_decode(&mut gpu, grouped, 255, 2),
    );

    // Bidirectional across awkward lengths {1, 3, 4, 5, 17, 65} with multi-segment + padding 0.
    for tokens in [1_usize, 3, 4, 5, 17, 65] {
        let seg_ids: Vec<u32> = (0..tokens)
            .map(|i| {
                if tokens == 1 || i < tokens / 2 {
                    1
                } else if i + 1 < tokens {
                    2
                } else {
                    0
                }
            })
            .collect();
        close(
            &run_bidirectional_flash(&mut cpu, grouped, tokens, seg_ids.clone()),
            &run_bidirectional_flash(&mut gpu, grouped, tokens, seg_ids),
        );
    }

    // Masked infinity values in padding / foreign segments must never contaminate active rows.
    let inf_spec = GqaSpec::new(4, 2, 64).expect("inf spec");
    let q_vals = flash_synth(5 * 256, 3);
    let mut k_vals = flash_synth(5 * 128, 5);
    let mut v_vals = flash_synth(5 * 128, 9);
    for token in [3_usize, 4] {
        for i in 0..128 {
            k_vals[token * 128 + i] = f32::INFINITY;
            v_vals[token * 128 + i] = f32::INFINITY;
        }
    }
    let q = gpu
        .upload_f32(Shape::new(&[5, 256]).expect("q"), &q_vals)
        .expect("q");
    let k = gpu
        .upload_f32(Shape::new(&[5, 128]).expect("k"), &k_vals)
        .expect("k");
    let v = gpu
        .upload_f32(Shape::new(&[5, 128]).expect("v"), &v_vals)
        .expect("v");
    let mut out = gpu
        .allocate_f32(Shape::new(&[5, 256]).expect("out"))
        .expect("out");
    let segs = EncoderSegments::new(vec![1, 1, 1, 2, 0]).expect("segs");
    gpu.bidirectional_gqa(&mut out, &q, &k, &v, &segs, inf_spec)
        .expect("masked inf");
    let gpu_out = read(&gpu, &out);
    // Token 4 is padding segment 0 -> exact zeros.
    assert!(gpu_out[4 * 256..5 * 256].iter().all(|&x| x == 0.0));
    // Active segment 1 tokens (0, 1, 2) must be finite (no NaN from segment 2/0 infinities).
    for token in [0_usize, 1, 2] {
        assert!(
            gpu_out[token * 256..(token + 1) * 256]
                .iter()
                .all(|x| x.is_finite()),
            "token {token} contaminated by masked infinity"
        );
    }

    let counts = gpu.dispatch_counts();
    assert!(
        counts.get("attention_flash_simd").copied().unwrap_or(0) > 0,
        "flash attention must be dispatched"
    );
    assert_eq!(
        counts.get("attention").copied().unwrap_or(0),
        0,
        "admitted shapes must not fall back to scalar attention"
    );
}

#[test]
#[ignore = "requires real native Metal"]
fn complete_attention_clamps_both_window_edges_in_scalar_and_flash_kernels() {
    let mut gpu = metal();
    let mut cpu = CpuBackend::new(1, limits());
    let segments = EncoderSegments::new(vec![1, 1, 1, 1, 2, 2, 0]).expect("segments");
    let entire = [8.5, 8.5, 8.5, 8.5, 36., 36., 0.];
    for (dim, kernel) in [(3_u32, "attention"), (64, "attention_flash_simd")] {
        let spec = GqaSpec::new(2, 1, dim).expect("geometry");
        let queries = Shape::new(&[7, 2 * u64::from(dim)]).expect("queries");
        let keys = Shape::new(&[7, u64::from(dim)]).expect("keys");
        let q = gpu.allocate_f32(queries).expect("zero queries");
        let k = gpu.allocate_f32(keys).expect("zero keys");
        let width = usize::try_from(dim).expect("width");
        let values: Vec<_> = [2., 4., 12., 16., 30., 42., f32::INFINITY]
            .into_iter()
            .flat_map(|v| std::iter::repeat_n(v, width))
            .collect();
        let v = gpu.upload_f32(keys, &values).expect("values");
        let mut out = gpu.allocate_f32(queries).expect("output");
        for (window, means) in [
            (None, entire),
            (Some(u32::MAX), entire),
            (Some(1), [2., 4., 12., 16., 30., 42., 0.]),
            (Some(2), [3., 6., 32. / 3., 14., 36., 36., 0.]),
            (Some(3), [6., 8.5, 8.5, 32. / 3., 36., 36., 0.]),
        ] {
            let local = window.map_or(spec, |w| spec.with_window(w).expect("window"));
            gpu.bidirectional_gqa(&mut out, &q, &k, &v, &segments, local)
                .expect("attention");
            let actual = read(&gpu, &out);
            for (row, expected) in actual.chunks_exact(2 * width).zip(means) {
                assert!(
                    row.iter().all(|&x| (x - expected).abs() < 1e-5),
                    "{kernel} {window:?}"
                );
            }
        }
        let local = spec.with_window(3).expect("window");
        close(
            &run_bidirectional_flash(&mut cpu, local, 7, segments.ids().to_vec()),
            &run_bidirectional_flash(&mut gpu, local, 7, segments.ids().to_vec()),
        );

        // Nonfinite K/V in the same segment must not affect an out-of-window query.
        let mut poisoned = values;
        poisoned[3 * width..4 * width].fill(f32::INFINITY);
        let poison = gpu.upload_f32(keys, &poisoned).expect("poison");
        gpu.bidirectional_gqa(&mut out, &q, &poison, &poison, &segments, local)
            .expect("masked nonfinite");
        assert!(read(&gpu, &out)[..2 * width].iter().all(|&x| x == 6.));
        assert_eq!(gpu.dispatch_counts().get(kernel), Some(&7));
    }
}

fn run_argmax_case<B: InferenceOps>(
    b: &mut B,
    rows: usize,
    width: usize,
    data: &[f32],
    mask: Option<&[u64]>,
) -> Vec<f32> {
    let input = b
        .upload_f32(
            Shape::new(&[rows as u64, width as u64]).expect("shape"),
            data,
        )
        .expect("input");
    let mut out = b
        .allocate_f32(Shape::new(&[rows as u64]).expect("out"))
        .expect("out");
    if let Some(mask) = mask {
        b.argmax_masked(&mut out, &input, mask).expect("masked");
    } else {
        b.argmax(&mut out, &input).expect("argmax");
    }
    read(b, &out)
}

fn assert_argmax_eq(expected: &[f32], actual: &[f32], label: &str) {
    assert_eq!(expected.len(), actual.len(), "{label}");
    for (i, (&e, &a)) in expected.iter().zip(actual).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "{label} row {i}: expected NaN, got {a}");
        } else {
            assert_eq!(e, a, "{label} row {i}: expected {e}, got {a}");
        }
    }
}

#[test]
#[ignore = "requires real native Metal"]
fn simd_argmax_matches_cpu_across_widths_masks_ties_and_nonfinite() {
    let mut cpu = CpuBackend::new(1, limits());
    let mut gpu = metal();

    // Multi-row sweep across single-pass (256, 1025) and two-pass (4096, 42030) widths.
    for (rows, width) in [(3_usize, 256_usize), (2, 1025), (2, 4096), (2, 42030)] {
        let mut data: Vec<f32> = (0..rows * width)
            .map(|i| -5.0 + ((i * 37 % 997) as f32) * 0.01)
            .collect();
        // Inject exact ties across different SIMD groups and 1024-elem blocks.
        data[width - 1] = 12.5;
        data[137] = 12.5;
        if width > 2050 {
            data[2050] = 12.5;
        }
        // Second row: all negative with -0.0 / +0.0 tie.
        for x in &mut data[width..2 * width] {
            *x = -1.0;
        }
        data[width + 19] = -0.0;
        data[width + 200] = 0.0;

        let expected = run_argmax_case(&mut cpu, rows, width, &data, None);
        let actual = run_argmax_case(&mut gpu, rows, width, &data, None);
        assert_argmax_eq(&expected, &actual, "unmasked");

        // Mask allowing only every 3rd word + last column.
        let mut mask = vec![0_u64; width.div_ceil(64)];
        for (w_idx, word) in mask.iter_mut().enumerate() {
            if w_idx % 3 == 0 {
                *word = 0x5555_5555_5555_5555;
            }
        }
        let last = width - 1;
        mask[last / 64] |= 1_u64 << (last % 64);
        let expected = run_argmax_case(&mut cpu, rows, width, &data, Some(&mask));
        let actual = run_argmax_case(&mut gpu, rows, width, &data, Some(&mask));
        assert_argmax_eq(&expected, &actual, "masked");

        // Single allowed candidate at the very last column.
        let mut last_only = vec![0_u64; width.div_ceil(64)];
        last_only[last / 64] = 1_u64 << (last % 64);
        let expected = run_argmax_case(&mut cpu, rows, width, &data, Some(&last_only));
        let actual = run_argmax_case(&mut gpu, rows, width, &data, Some(&last_only));
        assert_argmax_eq(&expected, &actual, "last_only");

        // Empty mask -> NaN.
        let empty_mask = vec![0_u64; width.div_ceil(64)];
        let actual = run_argmax_case(&mut gpu, rows, width, &data, Some(&empty_mask));
        assert!(
            actual.iter().all(|v| v.is_nan()),
            "empty_mask width={width}: expected NaN, got {actual:?}"
        );
    }

    // Non-finite poisoning (NaN, +Inf, -Inf) at allowed vs masked-out positions.
    for width in [1025_usize, 5000_usize] {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut data = vec![-2.0_f32; width];
            data[width - 3] = 3.5;
            data[77] = bad;
            // Allowed non-finite -> NaN.
            let actual = run_argmax_case(&mut gpu, 1, width, &data, None);
            assert!(
                actual.len() == 1 && actual[0].is_nan(),
                "allowed_nonfinite width={width}: expected NaN, got {actual:?}"
            );

            // Masked-out non-finite -> must NOT poison!
            let mut mask = vec![u64::MAX; width.div_ceil(64)];
            mask[77 / 64] &= !(1_u64 << (77 % 64));
            let actual = run_argmax_case(&mut gpu, 1, width, &data, Some(&mask));
            assert_eq!(actual, vec![(width - 3) as f32], "masked_nonfinite");
        }
    }

    let counts = gpu.dispatch_counts();
    assert!(counts.get("argmax_rows_simd").copied().unwrap_or(0) > 0);
    assert!(counts.get("argmax_blocks_simd").copied().unwrap_or(0) > 0);
    assert!(counts.get("argmax_final_simd").copied().unwrap_or(0) > 0);
}

fn run_fused_add_rms<B: InferenceOps>(b: &mut B, rows: usize, width: usize) -> Vec<f32> {
    let shape = Shape::new(&[rows as u64, width as u64]).expect("shape");
    let left = b
        .upload_f32(shape, &flash_synth(rows * width, 3))
        .expect("left");
    let right = b
        .upload_f32(shape, &flash_synth(rows * width, 7))
        .expect("right");
    let weight = b
        .upload_f32(
            Shape::new(&[width as u64]).expect("w"),
            &(0..width)
                .map(|i| 0.5 + (i % 13) as f32 * 0.125)
                .collect::<Vec<_>>(),
        )
        .expect("weight");
    let mut sum = b.allocate_f32(shape).expect("sum");
    let mut normed = b.allocate_f32(shape).expect("normed");
    b.add_row_rms_norm(&mut sum, &mut normed, &left, &right, &weight, 1e-5)
        .expect("add_row_rms_norm");
    let mut out = read(b, &sum);
    out.extend(read(b, &normed));
    out
}

fn run_fused_qk_rope<B: InferenceOps>(
    b: &mut B,
    tokens: usize,
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    positions: &[u64],
) -> Vec<f32> {
    let q_spec = PackedHeadSpec::new(q_heads, head_dim).expect("q spec");
    let k_spec = PackedHeadSpec::new(kv_heads, head_dim).expect("k spec");
    let q_w = usize::try_from(q_spec.packed_width().expect("qw")).expect("qw");
    let k_w = usize::try_from(k_spec.packed_width().expect("kw")).expect("kw");
    let d = usize::try_from(head_dim).expect("d");
    let q = b
        .upload_f32(
            Shape::new(&[tokens as u64, q_w as u64]).expect("q"),
            &flash_synth(tokens * q_w, 5),
        )
        .expect("q");
    let k = b
        .upload_f32(
            Shape::new(&[tokens as u64, k_w as u64]).expect("k"),
            &flash_synth(tokens * k_w, 9),
        )
        .expect("k");
    let qw = b
        .upload_f32(
            Shape::new(&[u64::from(head_dim)]).expect("qw"),
            &(0..d)
                .map(|i| 0.75 + (i % 7) as f32 * 0.1)
                .collect::<Vec<_>>(),
        )
        .expect("qw");
    let kw = b
        .upload_f32(
            Shape::new(&[u64::from(head_dim)]).expect("kw"),
            &(0..d)
                .map(|i| 0.6 + (i % 9) as f32 * 0.1)
                .collect::<Vec<_>>(),
        )
        .expect("kw");
    let mut qo = b
        .allocate_f32(Shape::new(&[tokens as u64, q_w as u64]).expect("qo"))
        .expect("qo");
    let mut ko = b
        .allocate_f32(Shape::new(&[tokens as u64, k_w as u64]).expect("ko"))
        .expect("ko");
    b.qk_norm_rope(
        &mut qo,
        &mut ko,
        &q,
        &k,
        &qw,
        &kw,
        positions,
        RotarySpec::new(q_spec, 10000.0).expect("rope"),
        k_spec,
        1e-5,
    )
    .expect("qk_norm_rope");
    let mut out = read(b, &qo);
    out.extend(read(b, &ko));
    out
}

fn run_conv_sequence<B: InferenceOps>(b: &mut B, hidden: u32, width: u32) -> Vec<f32> {
    let spec = GatedShortConvSpec::new(hidden, width).expect("conv spec");
    let h = usize::try_from(hidden).expect("h");
    let w = usize::try_from(width).expect("w");
    let kernel = b
        .upload_f32(
            Shape::new(&[u64::from(hidden), u64::from(width)]).expect("k"),
            &flash_synth(h * w, 13),
        )
        .expect("k");
    let mut history = b
        .upload_f32(
            Shape::new(&[u64::from(width - 1), u64::from(hidden)]).expect("hist"),
            &flash_synth((w - 1) * h, 17),
        )
        .expect("hist");
    let mut out_all = Vec::new();
    // 4 consecutive T=1 decode steps.
    for step in 0..4_usize {
        let proj = b
            .upload_f32(
                Shape::new(&[1, u64::from(hidden * 3)]).expect("proj"),
                &flash_synth(3 * h, 30 + step),
            )
            .expect("proj");
        let mut out = b
            .allocate_f32(Shape::new(&[1, u64::from(hidden)]).expect("out"))
            .expect("out");
        b.gated_short_convolution(&mut out, &proj, &kernel, &mut history, spec)
            .expect("t1 conv");
        out_all.extend(read(b, &out));
        out_all.extend(read(b, &history));
    }
    // Follow with a T=5 prefill chunk.
    let proj = b
        .upload_f32(
            Shape::new(&[5, u64::from(hidden * 3)]).expect("proj5"),
            &flash_synth(5 * 3 * h, 99),
        )
        .expect("proj5");
    let mut out = b
        .allocate_f32(Shape::new(&[5, u64::from(hidden)]).expect("out5"))
        .expect("out5");
    b.gated_short_convolution(&mut out, &proj, &kernel, &mut history, spec)
        .expect("t5 conv");
    out_all.extend(read(b, &out));
    out_all.extend(read(b, &history));
    out_all
}

#[test]
#[ignore = "requires real native Metal"]
fn fused_norms_rope_conv_and_packed_gather_match_cpu() {
    let mut cpu = CpuBackend::new(1, limits());
    let mut gpu = metal();

    for width in [256_usize, 1024, 1025] {
        close(
            &run_fused_add_rms(&mut cpu, 3, width),
            &run_fused_add_rms(&mut gpu, 3, width),
        );
    }

    // Head RMSNorm at D=64 exercises rms_norm_simd32.
    let h_spec = PackedHeadSpec::new(4, 64).expect("h64");
    let h_vals = flash_synth(2 * 256, 4);
    let h_w = (0..64)
        .map(|i| 0.5 + (i % 9) as f32 * 0.1)
        .collect::<Vec<_>>();
    let c_in = cpu
        .upload_f32(Shape::new(&[2, 256]).expect("s"), &h_vals)
        .expect("in");
    let c_w = cpu
        .upload_f32(Shape::new(&[64]).expect("w"), &h_w)
        .expect("w");
    let mut c_o = cpu
        .allocate_f32(Shape::new(&[2, 256]).expect("o"))
        .expect("o");
    cpu.head_rms_norm(&mut c_o, &c_in, &c_w, h_spec, 1e-5)
        .expect("cpu head rms");
    let g_in = gpu
        .upload_f32(Shape::new(&[2, 256]).expect("s"), &h_vals)
        .expect("in");
    let g_w = gpu
        .upload_f32(Shape::new(&[64]).expect("w"), &h_w)
        .expect("w");
    let mut g_o = gpu
        .allocate_f32(Shape::new(&[2, 256]).expect("o"))
        .expect("o");
    gpu.head_rms_norm(&mut g_o, &g_in, &g_w, h_spec, 1e-5)
        .expect("gpu head rms");
    close(&read(&cpu, &c_o), &read(&gpu, &g_o));

    // Fused QK norm + RoPE across D=32, 64, 128 at T=1 and T=5.
    for head_dim in [32_u32, 64, 128] {
        close(
            &run_fused_qk_rope(&mut cpu, 1, 4, 2, head_dim, &[7]),
            &run_fused_qk_rope(&mut gpu, 1, 4, 2, head_dim, &[7]),
        );
        close(
            &run_fused_qk_rope(&mut cpu, 5, 4, 2, head_dim, &[0, 1, 2, 10, 11]),
            &run_fused_qk_rope(&mut gpu, 5, 4, 2, head_dim, &[0, 1, 2, 10, 11]),
        );
    }

    // Blit-free gated short convolution (T=1 step + T>1 prefill).
    close(
        &run_conv_sequence(&mut cpu, 64, 3),
        &run_conv_sequence(&mut gpu, 64, 3),
    );

    // Byte-level packed_gather invalid/OOB device ids -> all-NaN rows across all 3 formats.
    for (format, bytes_per_row) in [(0_u32, 64_u64), (1, 128), (2, 256)] {
        let stream: Vec<u8> = (0..3 * usize::try_from(bytes_per_row).expect("b"))
            .map(|i| match format {
                0 => 0x24,
                1 => u8::try_from(i % 256).expect("b"),
                _ => 5,
            })
            .collect();
        let codes = gpu
            .upload_u8_classified(
                Shape::new(&[3, bytes_per_row]).expect("c"),
                &stream,
                AllocationClass::Weight,
            )
            .expect("c");
        let scales = gpu
            .upload_f32(Shape::new(&[3, 2]).expect("s"), &[0.5; 6])
            .expect("s");
        let ids = gpu
            .upload_f32(
                Shape::new(&[4]).expect("ids"),
                &[1.0, f32::NAN, f32::INFINITY, 3.0],
            )
            .expect("ids");
        let mut out = gpu
            .allocate_f32(Shape::new(&[4, 256]).expect("out"))
            .expect("out");
        gpu.packed_gather_rows(&mut out, &codes, &scales, TokenIds::Device(&ids))
            .expect("gather");
        let vals = read(&gpu, &out);
        assert!(vals[..256].iter().all(|v| v.is_finite()));
        assert!(vals[256..].iter().all(|v| v.is_nan()));
    }

    let counts = gpu.dispatch_counts();
    assert!(counts.get("add_rms_norm_simd").copied().unwrap_or(0) > 0);
    assert!(counts.get("rms_norm_simd32").copied().unwrap_or(0) > 0);
    assert!(counts.get("qk_norm_rope_simd").copied().unwrap_or(0) > 0);
    assert!(counts.get("causal_conv_step").copied().unwrap_or(0) > 0);
}

#[test]
#[ignore = "requires real native Metal"]
fn dense_linear_gemv_matches_cpu() {
    let mut cpu = CpuBackend::new(1, limits());
    let mut gpu = metal();

    for (tokens, rows, width) in [
        (1_usize, 1_usize, 64_usize),
        (1, 15, 128),
        (4, 16, 260),
        (7, 17, 128),
        (1, 65, 1024),
    ] {
        let in_vals = flash_synth(tokens * width, 11);
        let w_vals = flash_synth(rows * width, 23);
        let in_shape = Shape::new(&[tokens as u64, width as u64]).expect("in");
        let w_shape = Shape::new(&[rows as u64, width as u64]).expect("w");
        let out_shape = Shape::new(&[tokens as u64, rows as u64]).expect("out");

        let c_in = cpu.upload_f32(in_shape, &in_vals).expect("c_in");
        let c_w = cpu.upload_f32(w_shape, &w_vals).expect("c_w");
        let mut c_out = cpu.allocate_f32(out_shape).expect("c_out");
        cpu.linear(&mut c_out, &c_in, &c_w).expect("cpu linear");

        let g_in = gpu.upload_f32(in_shape, &in_vals).expect("g_in");
        let g_w = gpu.upload_f32(w_shape, &w_vals).expect("g_w");
        let mut g_out = gpu.allocate_f32(out_shape).expect("g_out");
        gpu.linear(&mut g_out, &g_in, &g_w).expect("gpu linear");

        close(&read(&cpu, &c_out), &read(&gpu, &g_out));
    }

    assert_eq!(gpu.dispatch_counts().get("dense_linear_gemv"), Some(&5));
    assert_eq!(
        gpu.dispatch_counts()
            .get("dense_linear")
            .copied()
            .unwrap_or(0),
        0
    );
}

#[test]
#[ignore = "requires real native Metal"]
fn dense_linear_mma_matches_cpu() {
    let mut cpu = CpuBackend::new(1, limits());
    let mut gpu = metal();

    for (tokens, rows, width) in [
        (9_usize, 17_usize, 33_usize),
        (33, 33, 64),
        (47, 256, 128),
        (16, 65, 1024),
    ] {
        let in_vals = flash_synth(tokens * width, 19);
        let w_vals = flash_synth(rows * width, 31);
        let in_shape = Shape::new(&[tokens as u64, width as u64]).expect("in");
        let w_shape = Shape::new(&[rows as u64, width as u64]).expect("w");
        let out_shape = Shape::new(&[tokens as u64, rows as u64]).expect("out");

        let c_in = cpu.upload_f32(in_shape, &in_vals).expect("c_in");
        let c_w = cpu.upload_f32(w_shape, &w_vals).expect("c_w");
        let mut c_out = cpu.allocate_f32(out_shape).expect("c_out");
        cpu.linear(&mut c_out, &c_in, &c_w).expect("cpu linear");

        let g_in = gpu.upload_f32(in_shape, &in_vals).expect("g_in");
        let g_w = gpu.upload_f32(w_shape, &w_vals).expect("g_w");
        let mut g_out = gpu.allocate_f32(out_shape).expect("g_out");
        gpu.linear(&mut g_out, &g_in, &g_w).expect("gpu linear");

        close(&read(&cpu, &c_out), &read(&gpu, &g_out));
    }

    assert_eq!(gpu.dispatch_counts().get("dense_linear_mma"), Some(&4));
    assert_eq!(
        gpu.dispatch_counts()
            .get("dense_linear")
            .copied()
            .unwrap_or(0),
        0
    );
}

#[test]
#[ignore = "requires real native Metal"]
#[allow(clippy::similar_names, clippy::too_many_lines)]
fn partial_rope_and_sliding_window_gqa_match_cpu() {
    let mut cpu = CpuBackend::new(1, limits());
    let mut gpu = metal();

    // Partial RoPE across SIMD fast path (head_dim=64, 128) and fallback (head_dim=96).
    for (q_heads, kv_heads, head_dim, rotary_dim) in [
        (4_u32, 2_u32, 64_u32, 32_u32),
        (8, 4, 96, 48),
        (16, 4, 128, 64),
    ] {
        let q_spec = PackedHeadSpec::new(q_heads, head_dim).expect("q_spec");
        let kv_spec = PackedHeadSpec::new(kv_heads, head_dim).expect("kv_spec");
        let rope = RotarySpec::new_partial(q_spec, 1_000_000.0, rotary_dim).expect("rope");
        let tokens = 4_usize;
        let q_vals = flash_synth(tokens * (q_heads * head_dim) as usize, 41);
        let k_vals = flash_synth(tokens * (kv_heads * head_dim) as usize, 43);
        let qw_vals = flash_synth(head_dim as usize, 47);
        let kw_vals = flash_synth(head_dim as usize, 53);
        let positions = [0_u64, 5, 19, 102];

        let q_shape = Shape::new(&[tokens as u64, u64::from(q_heads * head_dim)]).expect("q");
        let k_shape = Shape::new(&[tokens as u64, u64::from(kv_heads * head_dim)]).expect("k");
        let w_shape = Shape::new(&[u64::from(head_dim)]).expect("w");

        let c_q = cpu.upload_f32(q_shape, &q_vals).expect("c_q");
        let c_k = cpu.upload_f32(k_shape, &k_vals).expect("c_k");
        let c_qw = cpu.upload_f32(w_shape, &qw_vals).expect("c_qw");
        let c_kw = cpu.upload_f32(w_shape, &kw_vals).expect("c_kw");
        let mut c_rot = cpu.allocate_f32(q_shape).expect("c_rot");
        cpu.split_half_rotary(&mut c_rot, &c_q, &positions, rope)
            .expect("cpu rope");
        let mut c_qo = cpu.allocate_f32(q_shape).expect("c_qo");
        let mut c_ko = cpu.allocate_f32(k_shape).expect("c_ko");
        cpu.qk_norm_rope(
            &mut c_qo, &mut c_ko, &c_q, &c_k, &c_qw, &c_kw, &positions, rope, kv_spec, 1e-5,
        )
        .expect("cpu qk");

        let g_q = gpu.upload_f32(q_shape, &q_vals).expect("g_q");
        let g_k = gpu.upload_f32(k_shape, &k_vals).expect("g_k");
        let g_qw = gpu.upload_f32(w_shape, &qw_vals).expect("g_qw");
        let g_kw = gpu.upload_f32(w_shape, &kw_vals).expect("g_kw");
        let mut g_rot = gpu.allocate_f32(q_shape).expect("g_rot");
        gpu.split_half_rotary(&mut g_rot, &g_q, &positions, rope)
            .expect("gpu rope");
        let mut g_qo = gpu.allocate_f32(q_shape).expect("g_qo");
        let mut g_ko = gpu.allocate_f32(k_shape).expect("g_ko");
        gpu.qk_norm_rope(
            &mut g_qo, &mut g_ko, &g_q, &g_k, &g_qw, &g_kw, &positions, rope, kv_spec, 1e-5,
        )
        .expect("gpu qk");

        close(&read(&cpu, &c_rot), &read(&gpu, &g_rot));
        close(&read(&cpu, &c_qo), &read(&gpu, &g_qo));
        close(&read(&cpu, &c_ko), &read(&gpu, &g_ko));
    }

    // Sliding-window causal GQA across flash (head_dim=64, 128) and scalar fallback (head_dim=96).
    for (q_heads, kv_heads, head_dim, window) in [
        (4_u32, 2_u32, 64_u32, 3_u32),
        (8, 4, 96, 3),
        (16, 4, 128, 4),
    ] {
        let spec = GqaSpec::new(q_heads, kv_heads, head_dim)
            .expect("spec")
            .with_window(window)
            .expect("window");
        let prefill = 7_usize;
        let q_w = (q_heads * head_dim) as usize;
        let kv_w = (kv_heads * head_dim) as usize;
        let q_pre = flash_synth(prefill * q_w, 59);
        let k_pre = flash_synth(prefill * kv_w, 61);
        let v_pre = flash_synth(prefill * kv_w, 67);
        let q_dec = flash_synth(q_w, 71);
        let k_dec = flash_synth(kv_w, 73);
        let v_dec = flash_synth(kv_w, 79);

        let q_pre_s = Shape::new(&[prefill as u64, q_w as u64]).expect("qp");
        let kv_pre_s = Shape::new(&[prefill as u64, kv_w as u64]).expect("kvp");
        let q_dec_s = Shape::new(&[1, q_w as u64]).expect("qd");
        let kv_dec_s = Shape::new(&[1, kv_w as u64]).expect("kvd");
        let cache_s = Shape::new(&[12, kv_w as u64]).expect("cache");

        let mut c_kc = cpu.allocate_f32(cache_s).expect("c_kc");
        let mut c_vc = cpu.allocate_f32(cache_s).expect("c_vc");
        let mut c_len = 0_u64;
        let mut c_out_p = cpu.allocate_f32(q_pre_s).expect("c_out_p");
        let cq = cpu.upload_f32(q_pre_s, &q_pre).expect("cq");
        let ck = cpu.upload_f32(kv_pre_s, &k_pre).expect("ck");
        let cv = cpu.upload_f32(kv_pre_s, &v_pre).expect("cv");
        cpu.causal_gqa(
            &mut c_out_p,
            &cq,
            &ck,
            &cv,
            &mut c_kc,
            &mut c_vc,
            &mut c_len,
            spec,
        )
        .expect("cpu prefill");
        let mut c_out_d = cpu.allocate_f32(q_dec_s).expect("c_out_d");
        let cqd = cpu.upload_f32(q_dec_s, &q_dec).expect("cqd");
        let ckd = cpu.upload_f32(kv_dec_s, &k_dec).expect("ckd");
        let cvd = cpu.upload_f32(kv_dec_s, &v_dec).expect("cvd");
        cpu.causal_gqa(
            &mut c_out_d,
            &cqd,
            &ckd,
            &cvd,
            &mut c_kc,
            &mut c_vc,
            &mut c_len,
            spec,
        )
        .expect("cpu decode");

        let mut g_kc = gpu.allocate_f32(cache_s).expect("g_kc");
        let mut g_vc = gpu.allocate_f32(cache_s).expect("g_vc");
        let mut g_len = 0_u64;
        let mut g_out_p = gpu.allocate_f32(q_pre_s).expect("g_out_p");
        let gq = gpu.upload_f32(q_pre_s, &q_pre).expect("gq");
        let gk = gpu.upload_f32(kv_pre_s, &k_pre).expect("gk");
        let gv = gpu.upload_f32(kv_pre_s, &v_pre).expect("gv");
        gpu.causal_gqa(
            &mut g_out_p,
            &gq,
            &gk,
            &gv,
            &mut g_kc,
            &mut g_vc,
            &mut g_len,
            spec,
        )
        .expect("gpu prefill");
        let mut g_out_d = gpu.allocate_f32(q_dec_s).expect("g_out_d");
        let gqd = gpu.upload_f32(q_dec_s, &q_dec).expect("gqd");
        let gkd = gpu.upload_f32(kv_dec_s, &k_dec).expect("gkd");
        let gvd = gpu.upload_f32(kv_dec_s, &v_dec).expect("gvd");
        gpu.causal_gqa(
            &mut g_out_d,
            &gqd,
            &gkd,
            &gvd,
            &mut g_kc,
            &mut g_vc,
            &mut g_len,
            spec,
        )
        .expect("gpu decode");

        assert_eq!(c_len, g_len);
        close(&read(&cpu, &c_out_p), &read(&gpu, &g_out_p));
        close(&read(&cpu, &c_out_d), &read(&gpu, &g_out_d));
    }
}
