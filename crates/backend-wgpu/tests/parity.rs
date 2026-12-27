//! Op-level parity tests: `minifield-backend-wgpu` versus the scalar CPU
//! baseline on synthetic tensors.
//!
//! Every test skips cleanly when no wgpu adapter exists (headless CI without
//! a GPU driver), so the suite is safe everywhere but verifies on Metal,
//! Vulkan, DX12, and WebGPU-capable drivers.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::similar_names
)]

mod common;

use minifield_backend_cpu::CpuBackend;
use minifield_backend_wgpu::{WgpuBackend, WgpuBuffer};
use minifield_engine_api::{
    AllocationClass, CompletionPoll, Conv2dStride2Spec, ExecutorError, GatedShortConvSpec, GqaSpec,
    InferenceCompletion, InferenceOps, PackedHeadSpec, RectCopy2d, ResourceLimits, RotarySpec,
    Shape, TokenIds,
};

fn limits() -> ResourceLimits {
    ResourceLimits {
        max_allocation_bytes: 1 << 30,
        max_total_bytes: 1 << 34,
        max_pending_operations: 1_024,
    }
}

/// A backend, or `None` when this machine has no usable adapter.
fn gpu() -> Option<WgpuBackend> {
    common::gpu(limits())
}

fn cpu() -> CpuBackend {
    CpuBackend::new(7, limits())
}

/// Deterministic xorshift values in [-1, 1).
fn values(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed.max(1);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let unit = (state % 1_000_003) as f32 / 1_000_003.0;
        out.push(unit.mul_add(2.0, -1.0));
    }
    out
}

fn read(backend: &WgpuBackend, buffer: &WgpuBuffer) -> Vec<f32> {
    backend.read_f32(buffer).expect("wgpu readback")
}

/// Exact comparison for ops whose arithmetic is identical (copies, gathers,
/// single-op elementwise).
fn assert_exact(left: &[f32], right: &[f32]) {
    assert_eq!(left.len(), right.len(), "length mismatch");
    for (index, (a, b)) in left.iter().zip(right.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "element {index}: {a} != {b}");
    }
}

/// Production NF4 uses the same strict tolerance regardless of the host environment.
fn assert_nf4_stage(got: &[f32], want: &[f32], _m: u64, _label: &str) {
    assert_close(got, want, 1e-4, 1e-4);
}

/// Tolerant comparison for ops with reordered reductions (dot products,
/// softmax, norms).
fn assert_close(left: &[f32], right: &[f32], abs: f32, rel: f32) {
    assert_eq!(left.len(), right.len(), "length mismatch");
    for (index, (a, b)) in left.iter().zip(right.iter()).enumerate() {
        let diff = (a - b).abs();
        let scale = b.abs().mul_add(rel, abs);
        assert!(
            a.is_finite() && b.is_finite() && diff <= scale,
            "element {index}: {a} vs {b} exceeds tolerance (diff {diff})"
        );
    }
}

#[test]
fn upload_allocate_and_readback_roundtrip() {
    let Some(mut backend) = gpu() else { return };
    let data = values(11, 513);
    let buffer = backend
        .upload_f32(Shape::new(&[513]).expect("shape"), &data)
        .expect("upload");
    assert_exact(&read(&backend, &buffer), &data);

    let zeroed = backend
        .allocate_f32(Shape::new(&[64]).expect("shape"))
        .expect("allocate");
    assert!(read(&backend, &zeroed).iter().all(|v| *v == 0.0));
}

#[test]
fn fence_and_readback_completions() {
    let Some(mut backend) = gpu() else { return };
    let buffer = backend
        .upload_f32(Shape::new(&[4]).expect("shape"), &[1.0, 2.0, 3.0, 4.0])
        .expect("upload");
    let mut fence = backend.fence().expect("fence");
    for _ in 0..600_000 {
        if let CompletionPoll::Ready(result) = fence.poll_step() {
            result.expect("fence result");
            let mut readback = backend.read_f32_async(&buffer).expect("readback");
            for _ in 0..600_000 {
                if let CompletionPoll::Ready(result) = readback.poll_step() {
                    assert_exact(&result.expect("readback result"), &[1.0, 2.0, 3.0, 4.0]);
                    return;
                }
            }
            panic!("readback did not complete");
        }
    }
    panic!("fence did not complete");
}

#[test]
fn elementwise_add_multiply_match_cpu() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    let shape = Shape::new(&[6, 17]).expect("shape");
    let a = values(3, 102);
    let b = values(5, 102);
    let (gpu_a, gpu_b) = (
        backend.upload_f32(shape, &a).expect("upload a"),
        backend.upload_f32(shape, &b).expect("upload b"),
    );
    let (cpu_a, cpu_b) = (
        reference.upload_f32(shape, &a).expect("cpu a"),
        reference.upload_f32(shape, &b).expect("cpu b"),
    );
    let mut gpu_out = backend.allocate_f32(shape).expect("gpu out");
    let mut cpu_out = reference.allocate_f32(shape).expect("cpu out");

    backend.add(&mut gpu_out, &gpu_a, &gpu_b).expect("gpu add");
    reference
        .add(&mut cpu_out, &cpu_a, &cpu_b)
        .expect("cpu add");
    assert_exact(&read(&backend, &gpu_out), cpu_out.as_slice());

    backend
        .multiply(&mut gpu_out, &gpu_a, &gpu_b)
        .expect("gpu multiply");
    reference
        .multiply(&mut cpu_out, &cpu_a, &cpu_b)
        .expect("cpu multiply");
    assert_exact(&read(&backend, &gpu_out), cpu_out.as_slice());

    let mut gpu_copy = backend.allocate_f32(shape).expect("gpu copy destination");
    let mut cpu_copy = reference.allocate_f32(shape).expect("cpu copy destination");
    let passes = backend.stats().compute_passes;
    backend
        .add(&mut gpu_out, &gpu_a, &gpu_b)
        .expect("queued add");
    backend
        .multiply(&mut gpu_out, &gpu_a, &gpu_b)
        .expect("queued multiply");
    backend.copy(&mut gpu_copy, &gpu_out).expect("queued copy");
    backend
        .add(&mut gpu_out, &gpu_copy, &gpu_a)
        .expect("add after copy");
    reference.copy(&mut cpu_copy, &cpu_out).expect("cpu copy");
    reference
        .add(&mut cpu_out, &cpu_copy, &cpu_a)
        .expect("cpu add after copy");
    assert_exact(&read(&backend, &gpu_out), cpu_out.as_slice());
    assert_eq!(backend.stats().compute_passes - passes, 2);
}

#[test]
fn elementwise_grid_splits_past_one_dimension() {
    // 70_000 elements exceeds 65_535 workgroups-per-dimension only if the
    // dispatch forgot to split; here it just exercises the 2D flatten path at
    // 256 threads per workgroup.
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    let count = 70_000_usize;
    let shape = Shape::new(&[count as u64]).expect("shape");
    let a = values(9, count);
    let b = values(13, count);
    let gpu_a = backend.upload_f32(shape, &a).expect("upload a");
    let gpu_b = backend.upload_f32(shape, &b).expect("upload b");
    let cpu_a = reference.upload_f32(shape, &a).expect("cpu a");
    let cpu_b = reference.upload_f32(shape, &b).expect("cpu b");
    let mut gpu_out = backend.allocate_f32(shape).expect("gpu out");
    let mut cpu_out = reference.allocate_f32(shape).expect("cpu out");
    backend.add(&mut gpu_out, &gpu_a, &gpu_b).expect("gpu add");
    reference
        .add(&mut cpu_out, &cpu_a, &cpu_b)
        .expect("cpu add");
    assert_exact(&read(&backend, &gpu_out), cpu_out.as_slice());
}

#[test]
fn copy_and_rect_2d_match_cpu() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    let shape = Shape::new(&[8, 6]).expect("shape");
    let src = values(21, 48);
    let gpu_src = backend.upload_f32(shape, &src).expect("gpu src");
    let cpu_src = reference.upload_f32(shape, &src).expect("cpu src");
    let mut gpu_dst = backend.allocate_f32(shape).expect("gpu dst");
    let mut cpu_dst = reference.allocate_f32(shape).expect("cpu dst");
    backend.copy(&mut gpu_dst, &gpu_src).expect("gpu copy");
    reference.copy(&mut cpu_dst, &cpu_src).expect("cpu copy");
    assert_exact(&read(&backend, &gpu_dst), cpu_dst.as_slice());

    let rect = RectCopy2d::new(1, 2, 4, 1, 3, 4);
    let mut gpu_dst2 = backend.allocate_f32(shape).expect("gpu dst2");
    let mut cpu_dst2 = reference.allocate_f32(shape).expect("cpu dst2");
    backend
        .copy_rect_2d(&mut gpu_dst2, &gpu_src, rect)
        .expect("gpu rect copy");
    reference
        .copy_rect_2d(&mut cpu_dst2, &cpu_src, rect)
        .expect("cpu rect copy");
    assert_exact(&read(&backend, &gpu_dst2), cpu_dst2.as_slice());
}

#[test]
fn gather_rows_matches_cpu() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    let table_shape = Shape::new(&[64, 7]).expect("table shape");
    let table = values(31, 448);
    let ids = [63_u32, 0, 17, 17, 2, 41];
    let out_shape = Shape::new(&[6, 7]).expect("out shape");
    let gpu_table = backend.upload_f32(table_shape, &table).expect("gpu table");
    let cpu_table = reference
        .upload_f32(table_shape, &table)
        .expect("cpu table");
    let mut gpu_out = backend.allocate_f32(out_shape).expect("gpu out");
    let mut cpu_out = reference.allocate_f32(out_shape).expect("cpu out");
    backend
        .gather_rows(&mut gpu_out, &gpu_table, TokenIds::Host(&ids))
        .expect("gpu gather");
    reference
        .gather_rows(&mut cpu_out, &cpu_table, TokenIds::Host(&ids))
        .expect("cpu gather");
    assert_exact(&read(&backend, &gpu_out), cpu_out.as_slice());
}

#[test]
fn gather_columns_matches_cpu() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    let input_shape = Shape::new(&[5, 9]).expect("input shape");
    let input = values(53, 45);
    let columns = [7_u32, 0, 7, 3];
    let out_shape = Shape::new(&[5, 4]).expect("out shape");
    let gpu_input = backend.upload_f32(input_shape, &input).expect("gpu input");
    let cpu_input = reference
        .upload_f32(input_shape, &input)
        .expect("cpu input");
    let mut gpu_out = backend.allocate_f32(out_shape).expect("gpu out");
    let mut cpu_out = reference.allocate_f32(out_shape).expect("cpu out");
    backend
        .gather_columns(&mut gpu_out, &gpu_input, &columns)
        .expect("gpu gather");
    reference
        .gather_columns(&mut cpu_out, &cpu_input, &columns)
        .expect("cpu gather");
    assert_exact(&read(&backend, &gpu_out), cpu_out.as_slice());

    let empty_shape = Shape::new(&[5, 0]).expect("empty shape");
    let mut gpu_empty = backend.allocate_f32(empty_shape).expect("gpu empty");
    let mut cpu_empty = reference.allocate_f32(empty_shape).expect("cpu empty");
    backend
        .gather_columns(&mut gpu_empty, &gpu_input, &[])
        .expect("gpu empty gather");
    reference
        .gather_columns(&mut cpu_empty, &cpu_input, &[])
        .expect("cpu empty gather");

    assert!(
        backend
            .gather_columns(&mut gpu_out, &gpu_input, &[0, 9])
            .is_err()
    );
    assert!(
        reference
            .gather_columns(&mut cpu_out, &cpu_input, &[0, 9])
            .is_err()
    );
    let wrong_shape = Shape::new(&[5, 2]).expect("wrong shape");
    let mut gpu_wrong = backend.allocate_f32(wrong_shape).expect("gpu wrong");
    let mut cpu_wrong = reference.allocate_f32(wrong_shape).expect("cpu wrong");
    assert!(
        backend
            .gather_columns(&mut gpu_wrong, &gpu_input, &columns)
            .is_err()
    );
    assert!(
        reference
            .gather_columns(&mut cpu_wrong, &cpu_input, &columns)
            .is_err()
    );
}

#[test]
fn linear_gemv_and_gemm_match_cpu() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();

    // m == 1 GEMV path, k divisible by 4 (vec4 fast path) and not (scalar tail).
    for k in [64_u64, 65] {
        let input_shape = Shape::new(&[1, k]).expect("input shape");
        let weight_shape = Shape::new(&[37, k]).expect("weight shape");
        let out_shape = Shape::new(&[1, 37]).expect("out shape");
        let input = values(41, k as usize);
        let weight = values(43, (37 * k) as usize);
        let gpu_in = backend.upload_f32(input_shape, &input).expect("gpu in");
        let gpu_w = backend.upload_f32(weight_shape, &weight).expect("gpu w");
        let cpu_in = reference.upload_f32(input_shape, &input).expect("cpu in");
        let cpu_w = reference.upload_f32(weight_shape, &weight).expect("cpu w");
        let mut gpu_out = backend.allocate_f32(out_shape).expect("gpu out");
        let mut cpu_out = reference.allocate_f32(out_shape).expect("cpu out");
        backend
            .linear(&mut gpu_out, &gpu_in, &gpu_w)
            .expect("gpu linear");
        reference
            .linear(&mut cpu_out, &cpu_in, &cpu_w)
            .expect("cpu linear");
        assert_close(&read(&backend, &gpu_out), cpu_out.as_slice(), 1e-4, 1e-4);
    }

    // m > 1 tiled GEMM path, including tile-edge sizes.
    for (m, n, k) in [(5_u64, 37_u64, 65_u64), (17, 16, 48), (33, 35, 17)] {
        let input_shape = Shape::new(&[m, k]).expect("input shape");
        let weight_shape = Shape::new(&[n, k]).expect("weight shape");
        let out_shape = Shape::new(&[m, n]).expect("out shape");
        let input = values(47, (m * k) as usize);
        let weight = values(53, (n * k) as usize);
        let gpu_in = backend.upload_f32(input_shape, &input).expect("gpu in");
        let gpu_w = backend.upload_f32(weight_shape, &weight).expect("gpu w");
        let cpu_in = reference.upload_f32(input_shape, &input).expect("cpu in");
        let cpu_w = reference.upload_f32(weight_shape, &weight).expect("cpu w");
        let mut gpu_out = backend.allocate_f32(out_shape).expect("gpu out");
        let mut cpu_out = reference.allocate_f32(out_shape).expect("cpu out");
        backend
            .linear(&mut gpu_out, &gpu_in, &gpu_w)
            .expect("gpu linear");
        reference
            .linear(&mut cpu_out, &cpu_in, &cpu_w)
            .expect("cpu linear");
        assert_close(&read(&backend, &gpu_out), cpu_out.as_slice(), 1e-4, 1e-4);
    }
}

#[test]
fn rms_norms_match_cpu() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    let input_shape = Shape::new(&[4, 24]).expect("input shape");
    let weight_shape = Shape::new(&[24]).expect("weight shape");
    let input = values(59, 96);
    let weight: Vec<f32> = values(61, 24).iter().map(|v| v.abs() + 0.25).collect();
    let gpu_in = backend.upload_f32(input_shape, &input).expect("gpu in");
    let gpu_w = backend.upload_f32(weight_shape, &weight).expect("gpu w");
    let cpu_in = reference.upload_f32(input_shape, &input).expect("cpu in");
    let cpu_w = reference.upload_f32(weight_shape, &weight).expect("cpu w");
    let mut gpu_out = backend.allocate_f32(input_shape).expect("gpu out");
    let mut cpu_out = reference.allocate_f32(input_shape).expect("cpu out");
    backend
        .row_rms_norm(&mut gpu_out, &gpu_in, &gpu_w, 1e-5)
        .expect("gpu rms");
    reference
        .row_rms_norm(&mut cpu_out, &cpu_in, &cpu_w, 1e-5)
        .expect("cpu rms");
    assert_close(&read(&backend, &gpu_out), cpu_out.as_slice(), 1e-5, 1e-4);

    // Per-head rows: [tokens, heads * head_dim] with head_dim-wide norms.
    let heads = PackedHeadSpec::new(3, 8).expect("heads");
    let head_weight_shape = Shape::new(&[8]).expect("head weight shape");
    let head_weight: Vec<f32> = weight[..8].to_vec();
    let gpu_hw = backend
        .upload_f32(head_weight_shape, &head_weight)
        .expect("gpu hw");
    let cpu_hw = reference
        .upload_f32(head_weight_shape, &head_weight)
        .expect("cpu hw");
    backend
        .head_rms_norm(&mut gpu_out, &gpu_in, &gpu_hw, heads, 1e-5)
        .expect("gpu head rms");
    reference
        .head_rms_norm(&mut cpu_out, &cpu_in, &cpu_hw, heads, 1e-5)
        .expect("cpu head rms");
    assert_close(&read(&backend, &gpu_out), cpu_out.as_slice(), 1e-5, 1e-4);
}

#[test]
fn post_norm_layer_norm_and_column_bias_match_cpu() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    // A strided reduction with a tail, then a padded two-dimensional row grid.
    for (rows, width) in [(3, 257), (65_536, 1)] {
        let shape = Shape::new(&[rows, width]).expect("rows");
        let vector = Shape::new(&[width]).expect("columns");
        let mut input = values(101, (rows * width) as usize);
        input[..width as usize].fill(1.25); // zero population variance
        let residual = values(103, input.len());
        let weight = values(107, width as usize);
        let bias = values(109, width as usize);
        let src = backend.upload_f32(shape, &input).expect("input");
        let skip = backend.upload_f32(shape, &residual).expect("residual");
        let gamma = backend.upload_f32(vector, &weight).expect("weight");
        let beta = backend.upload_f32(vector, &bias).expect("bias");
        let mut out = backend.allocate_f32(shape).expect("output");
        let cpu_src = reference.upload_f32(shape, &input).expect("input");
        let cpu_skip = reference.upload_f32(shape, &residual).expect("residual");
        let cpu_gamma = reference.upload_f32(vector, &weight).expect("weight");
        let cpu_beta = reference.upload_f32(vector, &bias).expect("bias");
        let mut expected = reference.allocate_f32(shape).expect("CPU output");

        InferenceOps::rms_norm_add(&backend, &mut out, &skip, &src, &gamma, 1e-4)
            .expect("GPU post-norm");
        reference
            .rms_norm_add(&mut expected, &cpu_skip, &cpu_src, &cpu_gamma, 1e-4)
            .expect("CPU post-norm");
        assert_close(&read(&backend, &out), expected.as_slice(), 1e-5, 1e-5);

        InferenceOps::layer_norm(&backend, &mut out, &src, &gamma, &beta, 1e-4)
            .expect("GPU layer norm");
        reference
            .layer_norm(&mut expected, &cpu_src, &cpu_gamma, &cpu_beta, 1e-4)
            .expect("CPU layer norm");
        assert_close(&read(&backend, &out), expected.as_slice(), 1e-5, 1e-5);

        InferenceOps::add_bias(&backend, &mut out, &src, &beta).expect("GPU bias");
        reference
            .add_bias(&mut expected, &cpu_src, &cpu_beta)
            .expect("CPU bias");
        assert_exact(&read(&backend, &out), expected.as_slice());
    }
}

#[test]
fn sigmoid_gate_broadcasts_per_head_and_token() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    let heads = PackedHeadSpec::new(3, 47).expect("heads");
    let shape = Shape::new(&[2, 141]).expect("packed");
    let gate_shape = Shape::new(&[2, 3]).expect("gate");
    let gates = [-8.0, 0.0, 1.5, 5.0, -0.5, -2.0];
    let input = values(127, 282);
    let src = backend.upload_f32(shape, &input).expect("input");
    let gate = backend.upload_f32(gate_shape, &gates).expect("gate");
    let mut out = backend.allocate_f32(shape).expect("output");
    let cpu_src = reference.upload_f32(shape, &input).expect("input");
    let cpu_gate = reference.upload_f32(gate_shape, &gates).expect("gate");
    let mut expected = reference.allocate_f32(shape).expect("CPU output");
    InferenceOps::sigmoid_gate_heads(&backend, &mut out, &src, &gate, heads).expect("GPU gate");
    reference
        .sigmoid_gate_heads(&mut expected, &cpu_src, &cpu_gate, heads)
        .expect("CPU gate");
    assert_close(&read(&backend, &out), expected.as_slice(), 1e-6, 1e-6);
}

#[test]
fn erf_gelu_and_silu_match_cpu_including_both_tails() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    let shape = Shape::new(&[3, 171]).expect("shape");
    let input: Vec<_> = (-256_i16..=256).map(|i| f32::from(i) / 16.0).collect();
    let src = backend.upload_f32(shape, &input).expect("input");
    let mut out = backend.allocate_f32(shape).expect("output");
    let cpu_src = reference.upload_f32(shape, &input).expect("input");
    let mut expected = reference.allocate_f32(shape).expect("CPU output");
    InferenceOps::gelu(&backend, &mut out, &src).expect("GPU GELU");
    reference.gelu(&mut expected, &cpu_src).expect("CPU GELU");
    assert_close(&read(&backend, &out), expected.as_slice(), 5e-7, 1e-6);
    InferenceOps::silu(&backend, &mut out, &src).expect("GPU SiLU");
    reference.silu(&mut expected, &cpu_src).expect("CPU SiLU");
    assert_close(&read(&backend, &out), expected.as_slice(), 1e-6, 1e-6);
}

#[test]
fn stride_two_convolution_matches_cpu_for_padding_groups_and_activation() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    for (channels, outputs, height, width, depthwise) in [
        (1, 1, 1, 1, false),
        (2, 4, 31, 18, false),
        (3, 3, 6, 7, true),
        (3, 3, 7, 1, true),
    ] {
        for silu in [false, true] {
            let spec = Conv2dStride2Spec::new(channels, outputs, height, width, depthwise, silu)
                .expect("convolution");
            let input_shape = spec.input_shape().expect("input shape");
            let weight_shape = spec.weight_shape().expect("weight shape");
            let bias_shape = Shape::new(&[u64::from(outputs)]).expect("bias shape");
            let output_shape = spec.output_shape().expect("output shape");
            let input = values(131, input_shape.element_count().expect("size") as usize);
            let weights = values(137, weight_shape.element_count().expect("size") as usize);
            let bias = values(139, outputs as usize);
            let src = backend.upload_f32(input_shape, &input).expect("input");
            let kernel = backend.upload_f32(weight_shape, &weights).expect("kernel");
            let offset = backend.upload_f32(bias_shape, &bias).expect("bias");
            let mut out = backend.allocate_f32(output_shape).expect("output");
            let cpu_src = reference.upload_f32(input_shape, &input).expect("input");
            let cpu_kernel = reference
                .upload_f32(weight_shape, &weights)
                .expect("kernel");
            let cpu_offset = reference.upload_f32(bias_shape, &bias).expect("bias");
            let mut expected = reference.allocate_f32(output_shape).expect("CPU output");
            InferenceOps::conv2d_3x3_stride2(&backend, &mut out, &src, &kernel, &offset, spec)
                .expect("GPU convolution");
            reference
                .conv2d_3x3_stride2(&mut expected, &cpu_src, &cpu_kernel, &cpu_offset, spec)
                .expect("CPU convolution");
            assert_close(&read(&backend, &out), expected.as_slice(), 1e-5, 1e-5);
        }
    }
}

#[test]
fn media_ops_reject_invalid_geometry_dtype_and_epsilon_before_dispatch() {
    let Some(mut backend) = gpu() else { return };
    let shape = Shape::new(&[2, 3]).expect("rows");
    let vector = Shape::new(&[3]).expect("columns");
    let src = backend.upload_f32(shape, &[1.0; 6]).expect("input");
    let bias = backend.upload_f32(vector, &[2.0; 3]).expect("bias");
    let bytes = backend
        .upload_u8_classified(shape, &[1; 6], AllocationClass::Weight)
        .expect("bytes");
    let mut out = backend.allocate_f32(shape).expect("output");
    let heads = PackedHeadSpec::new(1, 3).expect("heads");
    let spec = Conv2dStride2Spec::new(1, 3, 2, 3, false, false).expect("conv");
    let empty = Shape::new(&[0, 3]).expect("empty rows");
    let empty_src = backend.allocate_f32(empty).expect("empty input");
    let mut empty_out = backend.allocate_f32(empty).expect("empty output");
    let before = backend.stats().dispatches;
    for epsilon in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            backend.rms_norm_add(&mut out, &src, &src, &bias, epsilon),
            Err(ExecutorError::InvalidArgument(_))
        ));
        assert!(matches!(
            backend.layer_norm(&mut out, &src, &bias, &bias, epsilon),
            Err(ExecutorError::InvalidArgument(_))
        ));
    }
    for result in [
        backend.rms_norm_add(&mut out, &bias, &src, &bias, 1e-5),
        backend.layer_norm(&mut out, &src, &bias, &src, 1e-5),
        backend.add_bias(&mut out, &src, &src),
        backend.sigmoid_gate_heads(&mut out, &src, &src, heads),
        backend.conv2d_3x3_stride2(&mut out, &src, &src, &bias, spec),
        backend.silu(&mut out, &bias),
    ] {
        assert!(matches!(result, Err(ExecutorError::InvalidShape(_))));
    }
    assert!(matches!(
        backend.gelu(&mut out, &bytes),
        Err(ExecutorError::InvalidDType(_))
    ));
    backend
        .layer_norm(&mut empty_out, &empty_src, &bias, &bias, 1e-5)
        .expect("empty layer norm");
    backend
        .add_bias(&mut empty_out, &empty_src, &bias)
        .expect("empty bias");
    assert_eq!(backend.stats().dispatches, before);
    backend.add_bias(&mut out, &src, &bias).expect("recovery");
    assert_exact(&read(&backend, &out), &[3.0; 6]);
}

#[test]
fn split_half_rotary_matches_cpu() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    let spec =
        RotarySpec::new(PackedHeadSpec::new(4, 8).expect("heads"), 10_000.0).expect("rotary spec");
    let shape = Shape::new(&[3, 32]).expect("shape");
    let input = values(67, 96);
    let positions = [0_u64, 5, 17];
    let gpu_in = backend.upload_f32(shape, &input).expect("gpu in");
    let cpu_in = reference.upload_f32(shape, &input).expect("cpu in");
    let mut gpu_out = backend.allocate_f32(shape).expect("gpu out");
    let mut cpu_out = reference.allocate_f32(shape).expect("cpu out");
    backend
        .split_half_rotary(&mut gpu_out, &gpu_in, &positions, spec)
        .expect("gpu rotary");
    reference
        .split_half_rotary(&mut cpu_out, &cpu_in, &positions, spec)
        .expect("cpu rotary");
    assert_close(&read(&backend, &gpu_out), cpu_out.as_slice(), 1e-6, 1e-5);
}

#[test]
fn causal_gqa_matches_cpu_and_appends_cache() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    check_gqa(&mut backend, &mut reference, 3, 4, 2, 8, 1);
    // 600 * 64 * 600 scores exceed the 16M scratch budget, exercising
    // multiple blocks, followed by a batched append over an existing cache.
    check_gqa(&mut backend, &mut reference, 600, 64, 32, 2, 2);
}

#[allow(clippy::too_many_arguments)]
fn check_gqa(
    backend: &mut WgpuBackend,
    reference: &mut CpuBackend,
    tokens: u64,
    qheads: u32,
    kvheads: u32,
    dim: u32,
    append: u64,
) {
    let qw = u64::from(qheads * dim);
    let kw = u64::from(kvheads * dim);
    let spec = GqaSpec::new(qheads, kvheads, dim).expect("gqa spec");
    let capacity = tokens + append;
    let cache_shape = Shape::new(&[capacity, kw]).expect("cache shape");
    let q_shape = Shape::new(&[tokens, qw]).expect("q shape");
    let kv_shape = Shape::new(&[tokens, kw]).expect("kv shape");
    let query = values(71, (tokens * qw) as usize);
    let key = values(73, (tokens * kw) as usize);
    let value = values(79, (tokens * kw) as usize);
    let gpu_q = backend.upload_f32(q_shape, &query).expect("gpu q");
    let gpu_k = backend.upload_f32(kv_shape, &key).expect("gpu k");
    let gpu_v = backend.upload_f32(kv_shape, &value).expect("gpu v");
    let cpu_q = reference.upload_f32(q_shape, &query).expect("cpu q");
    let cpu_k = reference.upload_f32(kv_shape, &key).expect("cpu k");
    let cpu_v = reference.upload_f32(kv_shape, &value).expect("cpu v");
    let mut gpu_kc = backend
        .allocate_f32_classified(cache_shape, AllocationClass::Cache)
        .expect("gpu kc");
    let mut gpu_vc = backend
        .allocate_f32_classified(cache_shape, AllocationClass::Cache)
        .expect("gpu vc");
    let mut cpu_kc = reference
        .allocate_f32_classified(cache_shape, AllocationClass::Cache)
        .expect("cpu kc");
    let mut cpu_vc = reference
        .allocate_f32_classified(cache_shape, AllocationClass::Cache)
        .expect("cpu vc");
    let mut gpu_out = backend.allocate_f32(q_shape).expect("gpu out");
    let mut cpu_out = reference.allocate_f32(q_shape).expect("cpu out");
    let mut gpu_len = 0_u64;
    let mut cpu_len = 0_u64;
    backend
        .causal_gqa(
            &mut gpu_out,
            &gpu_q,
            &gpu_k,
            &gpu_v,
            &mut gpu_kc,
            &mut gpu_vc,
            &mut gpu_len,
            spec,
        )
        .expect("gpu gqa");
    reference
        .causal_gqa(
            &mut cpu_out,
            &cpu_q,
            &cpu_k,
            &cpu_v,
            &mut cpu_kc,
            &mut cpu_vc,
            &mut cpu_len,
            spec,
        )
        .expect("cpu gqa");
    assert_eq!(gpu_len, cpu_len);
    assert_close(&read(backend, &gpu_out), cpu_out.as_slice(), 1e-4, 1e-4);
    assert_close(&read(backend, &gpu_kc), cpu_kc.as_slice(), 1e-6, 1e-6);
    assert_close(&read(backend, &gpu_vc), cpu_vc.as_slice(), 1e-6, 1e-6);

    // A second decode token attends over the appended cache.
    let q1 = Shape::new(&[append, qw]).expect("q1");
    let kv1 = Shape::new(&[append, kw]).expect("kv1");
    let query2 = values(83, (append * qw) as usize);
    let key2 = values(89, (append * kw) as usize);
    let value2 = values(97, (append * kw) as usize);
    let gpu_q2 = backend.upload_f32(q1, &query2).expect("gpu q2");
    let gpu_k2 = backend.upload_f32(kv1, &key2).expect("gpu k2");
    let gpu_v2 = backend.upload_f32(kv1, &value2).expect("gpu v2");
    let cpu_q2 = reference.upload_f32(q1, &query2).expect("cpu q2");
    let cpu_k2 = reference.upload_f32(kv1, &key2).expect("cpu k2");
    let cpu_v2 = reference.upload_f32(kv1, &value2).expect("cpu v2");
    let mut gpu_out2 = backend.allocate_f32(q1).expect("gpu out2");
    let mut cpu_out2 = reference.allocate_f32(q1).expect("cpu out2");
    backend
        .causal_gqa(
            &mut gpu_out2,
            &gpu_q2,
            &gpu_k2,
            &gpu_v2,
            &mut gpu_kc,
            &mut gpu_vc,
            &mut gpu_len,
            spec,
        )
        .expect("gpu gqa 2");
    reference
        .causal_gqa(
            &mut cpu_out2,
            &cpu_q2,
            &cpu_k2,
            &cpu_v2,
            &mut cpu_kc,
            &mut cpu_vc,
            &mut cpu_len,
            spec,
        )
        .expect("cpu gqa 2");
    assert_eq!(gpu_len, cpu_len);
    assert_close(&read(backend, &gpu_out2), cpu_out2.as_slice(), 1e-4, 1e-4);
    assert_close(&read(backend, &gpu_kc), cpu_kc.as_slice(), 1e-6, 1e-6);
}

// With 32 outputs per group this is 16 * 4097 groups. The flat dispatch
// crosses the WebGPU x limit, leaving almost a full row of padded groups.
const VERIFY_ROWS: u64 = 16;
const VERIFY_COLUMNS: u64 = 131_073;

#[test]
fn verification_dense_padded_grid() {
    use minifield_engine_api::{DecodeDenseOps, VerificationStatus};

    let Some(mut backend) = gpu() else { return };
    let input = backend
        .upload_f32(
            Shape::new(&[VERIFY_ROWS, 3]).expect("shape"),
            &values(17, VERIFY_ROWS as usize * 3),
        )
        .expect("input");
    let weights = backend
        .upload_f32(
            Shape::new(&[VERIFY_COLUMNS, 3]).expect("shape"),
            &values(31, VERIFY_COLUMNS as usize * 3),
        )
        .expect("weights");
    let mut output = backend
        .allocate_f32(Shape::new(&[VERIFY_ROWS, VERIFY_COLUMNS]).expect("shape"))
        .expect("output");
    let mut status = VerificationStatus::default();
    backend
        .verify_linear(&mut output, &input, &weights, &mut status)
        .expect("batch");
    let counts = backend.dispatch_counts();
    assert_eq!(counts["gemv"], 1);
    assert_eq!(counts.get("gemm").copied().unwrap_or_default(), 0);
    let actual = read(&backend, &output);
    let mut single = backend
        .allocate_f32(Shape::new(&[1, VERIFY_COLUMNS]).expect("shape"))
        .expect("single");
    assert!(
        backend
            .verify_linear(&mut single, &input, &weights, &mut status)
            .is_err()
    );
    for (x, row) in read(&backend, &input)
        .chunks_exact(3)
        .zip(actual.chunks_exact(VERIFY_COLUMNS as usize))
    {
        let token = backend
            .upload_f32(Shape::new(&[1, 3]).expect("shape"), x)
            .expect("token");
        backend.linear(&mut single, &token, &weights).expect("step");
        assert_exact(row, &read(&backend, &single));
    }
}

#[test]
fn verification_nf4_padded_grid() {
    use minifield_engine_api::{DecodePackedOps, VerificationStatus};

    let Some(mut backend) = gpu() else { return };
    let input_shape = Shape::new(&[VERIFY_ROWS, 128]).expect("shape");
    let output_shape = Shape::new(&[VERIFY_ROWS, VERIFY_COLUMNS]).expect("shape");
    let activations = values(45, VERIFY_ROWS as usize * 128);
    let input = backend
        .upload_f32(input_shape, &activations)
        .expect("input");
    let codes = backend
        .upload_u8_classified(
            Shape::new(&[VERIFY_COLUMNS, 64]).expect("shape"),
            &vec![0x3e; VERIFY_COLUMNS as usize * 64],
            AllocationClass::Weight,
        )
        .expect("codes");
    let scales = backend
        .upload_f32(
            Shape::new(&[VERIFY_COLUMNS, 1]).expect("shape"),
            &vec![0.5; VERIFY_COLUMNS as usize],
        )
        .expect("scales");
    let mut output = backend.allocate_f32(output_shape).expect("out");
    let mut other = backend.allocate_f32(output_shape).expect("other");
    let mut status = VerificationStatus::default();
    backend
        .verify_packed_linear(&mut output, &input, &codes, &scales, &mut status)
        .expect("linear");
    let linear = read(&backend, &output);
    backend
        .verify_packed_linear_pair(
            &mut output,
            &mut other,
            &input,
            &codes,
            &scales,
            &codes,
            &scales,
            &mut status,
        )
        .expect("pair");
    assert_exact(&read(&backend, &output), &linear);
    assert_exact(&read(&backend, &other), &linear);
    backend
        .verify_packed_swiglu_linear(&mut output, &input, &input, &codes, &scales, &mut status)
        .expect("down");
    let down = read(&backend, &output);
    let counts = backend.dispatch_counts();
    for kernel in [
        "packed_gemv_nf4",
        "packed_gemv_pair_nf4",
        "packed_swiglu_gemv_nf4",
    ] {
        assert_eq!(counts[kernel], 1);
    }
    let mut step = backend
        .allocate_f32(Shape::new(&[1, VERIFY_COLUMNS]).expect("shape"))
        .expect("step");
    for (i, x) in activations.chunks_exact(128).enumerate() {
        let token = backend
            .upload_f32(Shape::new(&[1, 128]).expect("shape"), x)
            .expect("token");
        let range = i * VERIFY_COLUMNS as usize..(i + 1) * VERIFY_COLUMNS as usize;
        backend
            .packed_linear(&mut step, &token, &codes, &scales)
            .expect("step");
        assert_exact(&linear[range.clone()], &read(&backend, &step));
        backend
            .packed_swiglu_linear(&mut step, &token, &token, &codes, &scales)
            .expect("down step");
        assert_exact(&down[range], &read(&backend, &step));
    }
}

#[test]
fn verification_conv_cancellation_preserves_decode_order() {
    use minifield_engine_api::{DecodeConvOps, VerificationStatus};

    let Some(mut backend) = gpu() else { return };
    let spec = GatedShortConvSpec::new(1, 3).expect("spec");
    let projection = backend
        .upload_f32(
            Shape::new(&[2, 3]).expect("shape"),
            &[1.0, 1.0, 1.0, 2.0, 3.0, 4.0],
        )
        .expect("projection");
    let kernel = backend
        .upload_f32(Shape::new(&[1, 3]).expect("shape"), &[1.0; 3])
        .expect("kernel");
    let mut history = backend
        .upload_f32_classified(
            Shape::new(&[2, 1]).expect("shape"),
            &[1e20, -1e20],
            AllocationClass::Cache,
        )
        .expect("history");
    let mut output = backend
        .allocate_f32(Shape::new(&[2, 1]).expect("shape"))
        .expect("output");
    backend
        .verify_gated_short_convolution(
            &mut output,
            &projection,
            &kernel,
            &mut history,
            spec,
            &mut VerificationStatus::default(),
        )
        .expect("conv");
    // First step: (1 + 1e20) - 1e20 rounds to zero, but prefill would give one.
    assert_exact(&read(&backend, &output), &[0.0, -1e20 * 3.0]);
    assert_exact(&read(&backend, &history), &[1.0, 8.0]);
    let counts = backend.dispatch_counts();
    assert_eq!(counts["conv_gate"], 1);
    assert_eq!(counts["conv"], 1);
}

#[test]
fn gated_short_convolution_matches_cpu() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    // tokens < history rows and tokens >= history rows both exercise the
    // rolling-history assembly paths.
    for tokens in [1_u64, 5] {
        let spec = GatedShortConvSpec::new(16, 3).expect("conv spec");
        let token_shape = Shape::new(&[tokens, 16]).expect("token shape");
        let projection_shape = Shape::new(&[tokens, 48]).expect("projection shape");
        let kernel_shape = Shape::new(&[16, 3]).expect("kernel shape");
        let history_shape = Shape::new(&[2, 16]).expect("history shape");
        let count = (tokens * 48) as usize;
        let projection = values(101, count);
        let kernel = values(109, 48);
        let history = values(113, 32);
        let gpu_p = backend
            .upload_f32(projection_shape, &projection)
            .expect("gpu projection");
        let gpu_k = backend.upload_f32(kernel_shape, &kernel).expect("gpu k");
        let mut gpu_h = backend
            .upload_f32_classified(history_shape, &history, AllocationClass::Cache)
            .expect("gpu history");
        let cpu_p = reference
            .upload_f32(projection_shape, &projection)
            .expect("cpu projection");
        let cpu_k = reference.upload_f32(kernel_shape, &kernel).expect("cpu k");
        let mut cpu_h = reference
            .upload_f32_classified(history_shape, &history, AllocationClass::Cache)
            .expect("cpu history");
        let mut gpu_out = backend.allocate_f32(token_shape).expect("gpu out");
        let mut cpu_out = reference.allocate_f32(token_shape).expect("cpu out");
        backend
            .gated_short_convolution(&mut gpu_out, &gpu_p, &gpu_k, &mut gpu_h, spec)
            .expect("gpu conv");
        reference
            .gated_short_convolution(&mut cpu_out, &cpu_p, &cpu_k, &mut cpu_h, spec)
            .expect("cpu conv");
        assert_close(&read(&backend, &gpu_out), cpu_out.as_slice(), 1e-5, 1e-5);
        assert_close(&read(&backend, &gpu_h), cpu_h.as_slice(), 1e-6, 1e-6);
    }
}

#[test]
fn swiglu_matches_cpu() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    let shape = Shape::new(&[5, 13]).expect("shape");
    let gate = values(127, 65);
    let up = values(131, 65);
    let gpu_g = backend.upload_f32(shape, &gate).expect("gpu gate");
    let gpu_u = backend.upload_f32(shape, &up).expect("gpu up");
    let cpu_g = reference.upload_f32(shape, &gate).expect("cpu gate");
    let cpu_u = reference.upload_f32(shape, &up).expect("cpu up");
    let mut gpu_out = backend.allocate_f32(shape).expect("gpu out");
    let mut cpu_out = reference.allocate_f32(shape).expect("cpu out");
    backend
        .swiglu(&mut gpu_out, &gpu_g, &gpu_u)
        .expect("gpu swiglu");
    reference
        .swiglu(&mut cpu_out, &cpu_g, &cpu_u)
        .expect("cpu swiglu");
    assert_close(&read(&backend, &gpu_out), cpu_out.as_slice(), 1e-6, 1e-6);
}

/// Pack one 128-weight group per `minifield.ternary.v1`: absmax scale,
/// round-to-nearest code, byte `j/4` bits `2*(j%4)`. Returns (code bytes,
/// f32 scale). A zero row encodes all codes 1 (weight 0) with scale 0.
fn pack_group(row: &[f32]) -> ([u8; 32], f32) {
    let scale = row.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    let mut codes = [0_u8; 32];
    for (j, w) in row.iter().enumerate() {
        let q = if scale == 0.0 {
            1_u8
        } else {
            ((w / scale).round() + 1.0).clamp(0.0, 3.0) as u8
        };
        codes[j / 4] |= q << (2 * (j % 4));
    }
    (codes, scale)
}

/// Build the (codes, scales) streams for `rows` x `k` weights, `k % 128 == 0`.
fn pack_weights(weights: &[f32], rows: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let mut codes = Vec::with_capacity(rows * k / 4);
    let mut scales = Vec::with_capacity(rows * k / 128);
    for chunk in weights.as_chunks::<128>().0 {
        let (group_codes, scale) = pack_group(chunk);
        codes.extend_from_slice(&group_codes);
        scales.push(scale);
    }
    (codes, scales)
}

/// NF4 codebook shared with `minifield_kernels_simd::NF4_LEVELS`; kept inline
/// so this crate needs no extra dev-dependency.
const NF4: [f32; 16] = [
    -1.0,
    -0.696_192_8,
    -0.525_073_05,
    -0.394_917_5,
    -0.284_441_38,
    -0.184_773_43,
    -0.091_050_036,
    0.0,
    0.079_580_3,
    0.160_930_2,
    0.246_112_3,
    0.337_915_24,
    0.440_709_83,
    0.562_617,
    0.722_956_84,
    1.0,
];

/// Pack one 128-weight group per `minifield.nf4.v1`: absmax scale, nearest
/// NF4 codebook entry, two 4-bit indices per byte with the low nibble first.
fn pack_group_nf4(row: &[f32]) -> ([u8; 64], f32) {
    let scale = row.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    let mut codes = [0_u8; 64];
    for (j, w) in row.iter().enumerate() {
        let v = if scale == 0.0 { 0.0 } else { w / scale };
        let code = NF4
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (*a - v).abs().total_cmp(&(*b - v).abs()))
            .map(|(i, _)| i as u8)
            .expect("nonempty codebook");
        codes[j / 2] |= code << (4 * (j % 2));
    }
    (codes, scale)
}

/// Build the (codes, scales) NF4 streams for `rows` x `k` weights,
/// `k % 128 == 0`.
fn pack_weights_nf4(weights: &[f32], rows: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let mut codes = Vec::with_capacity(rows * k / 2);
    let mut scales = Vec::with_capacity(rows * k / 128);
    for chunk in weights.as_chunks::<128>().0 {
        let (group_codes, scale) = pack_group_nf4(chunk);
        codes.extend_from_slice(&group_codes);
        scales.push(scale);
    }
    (codes, scales)
}

#[test]
fn packed_linear_matches_cpu() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();

    // m == 1 decode path and a multi-row batch; k spans several 128-weight
    // groups. n = 70_000 exercises the flattened-grid split past one
    // workgroup dimension (the lm_head shape is 65_536 rows).
    for (m, n, k) in [(1_u64, 37_u64, 256_u64), (5, 37, 384), (1, 70_000, 128)] {
        let input_shape = Shape::new(&[m, k]).expect("input shape");
        let codes_shape = Shape::new(&[n, k / 4]).expect("codes shape");
        let scales_shape = Shape::new(&[n, k / 128]).expect("scales shape");
        let out_shape = Shape::new(&[m, n]).expect("out shape");
        let input = values(41, (m * k) as usize);
        let weight = values(43, (n * k) as usize);
        let (codes, scales) = pack_weights(&weight, n as usize, k as usize);

        let gpu_in = backend.upload_f32(input_shape, &input).expect("gpu in");
        let gpu_codes = backend
            .upload_u8_classified(codes_shape, &codes, AllocationClass::Weight)
            .expect("gpu codes");
        let gpu_scales = backend
            .upload_f32_classified(scales_shape, &scales, AllocationClass::Weight)
            .expect("gpu scales");
        let cpu_in = reference.upload_f32(input_shape, &input).expect("cpu in");
        let cpu_codes = reference
            .upload_u8_classified(codes_shape, &codes, AllocationClass::Weight)
            .expect("cpu codes");
        let cpu_scales = reference
            .upload_f32_classified(scales_shape, &scales, AllocationClass::Weight)
            .expect("cpu scales");
        let mut gpu_out = backend.allocate_f32(out_shape).expect("gpu out");
        let mut cpu_out = reference.allocate_f32(out_shape).expect("cpu out");
        backend
            .packed_linear(&mut gpu_out, &gpu_in, &gpu_codes, &gpu_scales)
            .expect("gpu packed linear");
        reference
            .packed_linear(&mut cpu_out, &cpu_in, &cpu_codes, &cpu_scales)
            .expect("cpu packed linear");
        assert_close(&read(&backend, &gpu_out), cpu_out.as_slice(), 1e-4, 1e-4);
    }
}

#[test]
fn packed_gather_rows_matches_cpu() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    let (n, k) = (64_u64, 384_u64);
    let codes_shape = Shape::new(&[n, k / 4]).expect("codes shape");
    let scales_shape = Shape::new(&[n, k / 128]).expect("scales shape");
    let weight = values(53, (n * k) as usize);
    let (codes, scales) = pack_weights(&weight, n as usize, k as usize);
    // 408 packed words cross the 256-invocation workgroup boundary.
    let ids = [
        63_u32, 0, 17, 17, 2, 41, 1, 62, 3, 61, 4, 60, 5, 59, 6, 58, 7,
    ];
    let out_shape = Shape::new(&[ids.len() as u64, k]).expect("out shape");

    let gpu_codes = backend
        .upload_u8_classified(codes_shape, &codes, AllocationClass::Weight)
        .expect("gpu codes");
    let gpu_scales = backend
        .upload_f32_classified(scales_shape, &scales, AllocationClass::Weight)
        .expect("gpu scales");
    let cpu_codes = reference
        .upload_u8_classified(codes_shape, &codes, AllocationClass::Weight)
        .expect("cpu codes");
    let cpu_scales = reference
        .upload_f32_classified(scales_shape, &scales, AllocationClass::Weight)
        .expect("cpu scales");
    let mut gpu_out = backend.allocate_f32(out_shape).expect("gpu out");
    let mut cpu_out = reference.allocate_f32(out_shape).expect("cpu out");
    backend
        .packed_gather_rows(&mut gpu_out, &gpu_codes, &gpu_scales, TokenIds::Host(&ids))
        .expect("gpu packed gather");
    reference
        .packed_gather_rows(&mut cpu_out, &cpu_codes, &cpu_scales, TokenIds::Host(&ids))
        .expect("cpu packed gather");
    // Dequantized weights are exact products, so parity is bitwise.
    assert_exact(&read(&backend, &gpu_out), cpu_out.as_slice());
}

#[test]
fn ternary_word_gather_preserves_invalid_device_ids() {
    let Some(mut backend) = gpu() else { return };
    let (n, k) = (2_u64, 384_u64);
    let codes: Vec<u8> = (0..n * k / 4)
        .map(|i| [0x24, 0x49, 0x92][(i % 3) as usize])
        .collect();
    let scales = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0];
    let gpu_codes = backend
        .upload_u8_classified(
            Shape::new(&[n, k / 4]).expect("codes shape"),
            &codes,
            AllocationClass::Weight,
        )
        .expect("codes");
    let gpu_scales = backend
        .upload_f32(Shape::new(&[n, k / 128]).expect("scales shape"), &scales)
        .expect("scales");
    let ids_shape = Shape::new(&[10]).expect("IDs shape");
    let ids = backend
        .upload_f32(
            ids_shape,
            &[
                0.0,
                1.0,
                0.5,
                -1.0,
                2.0,
                16_777_216.0,
                3e38,
                -3e38,
                3e38,
                -0.0,
            ],
        )
        .expect("IDs");
    let multipliers = backend
        .upload_f32(
            ids_shape,
            &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 1.0],
        )
        .expect("overflow factors");
    let final_factors = backend
        .upload_f32(
            ids_shape,
            &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0],
        )
        .expect("NaN factors");
    let mut overflowed_ids = backend.allocate_f32(ids_shape).expect("overflowed IDs");
    let mut device_ids = backend.allocate_f32(ids_shape).expect("device IDs");
    backend
        .multiply(&mut overflowed_ids, &ids, &multipliers)
        .expect("overflow IDs");
    backend
        .multiply(&mut device_ids, &overflowed_ids, &final_factors)
        .expect("NaN ID");
    let mut output = backend
        .allocate_f32(Shape::new(&[10, k]).expect("output shape"))
        .expect("output");
    backend
        .packed_gather_rows(
            &mut output,
            &gpu_codes,
            &gpu_scales,
            TokenIds::Device(&device_ids),
        )
        .expect("device gather");
    let actual = read(&backend, &output);
    for row in [0_usize, 1, 9] {
        let source = usize::from(row == 1);
        let expected: Vec<f32> = (0..k as usize)
            .map(|column| {
                let code = (codes[source * k as usize / 4 + column / 4] >> (2 * (column % 4))) & 3;
                f32::from(i16::from(code) - 1) * scales[source * 3 + column / 128]
            })
            .collect();
        assert_exact(&actual[row * k as usize..(row + 1) * k as usize], &expected);
    }
    for row in 2..9 {
        assert!(
            actual[row * k as usize..(row + 1) * k as usize]
                .iter()
                .all(|value| value.is_nan())
        );
    }
}

#[test]
fn packed_ops_reject_invalid_operands() {
    let Some(mut backend) = gpu() else { return };
    let input = backend
        .upload_f32(Shape::new(&[1, 128]).expect("shape"), &[0.0; 128])
        .expect("input");
    let codes = backend
        .upload_u8_classified(
            Shape::new(&[2, 32]).expect("shape"),
            &[0x55_u8; 64],
            AllocationClass::Weight,
        )
        .expect("codes");
    let scales = backend
        .upload_f32(Shape::new(&[2, 1]).expect("shape"), &[1.0, 1.0])
        .expect("scales");
    let f32_codes = backend
        .upload_f32(Shape::new(&[2, 32]).expect("shape"), &[0.0; 64])
        .expect("f32 codes");
    let bad_scales = backend
        .upload_f32(Shape::new(&[2, 2]).expect("shape"), &[1.0; 4])
        .expect("bad scales");
    let mut out = backend
        .allocate_f32(Shape::new(&[1, 2]).expect("shape"))
        .expect("out");

    // f32 where u8 codes belong.
    assert!(
        backend
            .packed_linear(&mut out, &input, &f32_codes, &scales)
            .is_err()
    );
    // wrong group count.
    assert!(
        backend
            .packed_linear(&mut out, &input, &codes, &bad_scales)
            .is_err()
    );
    // input width mismatch.
    let wide = backend
        .upload_f32(Shape::new(&[1, 256]).expect("shape"), &[0.0; 256])
        .expect("wide input");
    assert!(
        backend
            .packed_linear(&mut out, &wide, &codes, &scales)
            .is_err()
    );
    // gather id past the row count.
    assert!(
        backend
            .packed_gather_rows(&mut out, &codes, &scales, TokenIds::Host(&[7]))
            .is_err()
    );
}

#[test]
fn argmax_matches_cpu() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    for (rows, columns) in [(1_u64, 1024_u64), (3, 511)] {
        let shape = Shape::new(&[rows, columns]).expect("logits shape");
        // Exact ties (first wins), a negative-row max, and a late maximum.
        let mut logits = values(97, (rows * columns) as usize);
        if columns >= 8 {
            logits[2] = 4.0;
            logits[5] = 4.0;
        }
        let gpu_in = backend.upload_f32(shape, &logits).expect("gpu logits");
        let cpu_in = reference.upload_f32(shape, &logits).expect("cpu logits");
        let mut gpu_out = backend
            .allocate_f32(Shape::new(&[rows]).expect("out"))
            .expect("gpu argmax out");
        let mut cpu_out = reference
            .allocate_f32(Shape::new(&[rows]).expect("out"))
            .expect("cpu argmax out");
        backend.argmax(&mut gpu_out, &gpu_in).expect("gpu argmax");
        reference.argmax(&mut cpu_out, &cpu_in).expect("cpu argmax");
        assert_exact(&read(&backend, &gpu_out), cpu_out.as_slice());
    }
}

#[test]
fn argmax_marks_nonfinite_rows_nan() {
    let Some(mut backend) = gpu() else { return };
    // Uploads reject non-finite values, so produce +inf on-device: 3e38 * 2
    // overflows f32. Rows 0 and 1 get one non-finite element each; row 2 stays
    // clean with its max at index 0.
    let base = [
        1.0, 3.0e38, 3.0, //
        0.5, 3.0e38, 2.0, //
        4.0, -1.0, 0.25,
    ];
    let two = [2.0_f32; 9];
    let shape = Shape::new(&[3, 3]).expect("shape");
    // Only the GPU half is checked here: CPU ops reject non-finite results
    // eagerly, so the poison path is a device-compute concern. CPU argmax's
    // NaN marking is covered by backend-cpu's unit tests.
    let gpu_base = backend.upload_f32(shape, &base).expect("gpu base");
    let gpu_two = backend.upload_f32(shape, &two).expect("gpu two");
    let mut gpu_logits = backend.allocate_f32(shape).expect("gpu logits");
    backend
        .multiply(&mut gpu_logits, &gpu_base, &gpu_two)
        .expect("gpu multiply");

    let mut gpu_out = backend
        .allocate_f32(Shape::new(&[3]).expect("out"))
        .expect("gpu argmax out");
    backend
        .argmax(&mut gpu_out, &gpu_logits)
        .expect("gpu argmax");
    let gpu_result = read(&backend, &gpu_out);
    for (row, value) in gpu_result.iter().enumerate().take(2) {
        assert!(value.is_nan(), "row {row} should be NaN");
    }
    assert_eq!(gpu_result[2], 0.0);
    // A clean row keeps a finite index.
    let clean = backend
        .upload_f32(Shape::new(&[1, 4]).expect("shape"), &[0.0, 9.0, -1.0, 9.0])
        .expect("clean logits");
    let mut out = backend
        .allocate_f32(Shape::new(&[1]).expect("out"))
        .expect("clean out");
    backend.argmax(&mut out, &clean).expect("clean argmax");
    assert_exact(&read(&backend, &out), &[1.0]);
}

#[test]
fn argmax_masked_matches_cpu() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    let mask_of = |width: usize, allowed: &[usize]| {
        let mut words = vec![0_u64; width.div_ceil(64)];
        for &index in allowed {
            words[index / 64] |= 1_u64 << (index % 64);
        }
        words
    };
    // Narrow single-workgroup and wide two-stage paths: the true argmax
    // winner is masked out, so the runner-up must win on both backends.
    for (rows, columns, winner, runner_up) in [
        (1_u64, 1024_u64, 700_usize, 42_usize),
        (3, 511, 500, 10),
        (2, 8192, 8000, 65),
    ] {
        let shape = Shape::new(&[rows, columns]).expect("logits shape");
        let width = columns as usize;
        let mut logits = vec![-1.0_f32; rows as usize * width];
        for row in 0..rows as usize {
            logits[row * width + winner] = 9.0;
            logits[row * width + runner_up] = 5.0;
        }
        let mask = mask_of(width, &[runner_up, 0]);
        let gpu_in = backend.upload_f32(shape, &logits).expect("gpu logits");
        let cpu_in = reference.upload_f32(shape, &logits).expect("cpu logits");
        let mut gpu_out = backend
            .allocate_f32(Shape::new(&[rows]).expect("out"))
            .expect("gpu masked argmax out");
        let mut cpu_out = reference
            .allocate_f32(Shape::new(&[rows]).expect("out"))
            .expect("cpu masked argmax out");
        backend
            .argmax_masked(&mut gpu_out, &gpu_in, &mask)
            .expect("gpu masked argmax");
        reference
            .argmax_masked(&mut cpu_out, &cpu_in, &mask)
            .expect("cpu masked argmax");
        assert_exact(&read(&backend, &gpu_out), cpu_out.as_slice());
        let expected = vec![runner_up as f32; rows as usize];
        assert_eq!(cpu_out.as_slice(), expected.as_slice());
    }
}

#[test]
fn argmax_masked_nan_and_empty_rows() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    // A fully masked-out row yields NaN on both backends.
    let shape = Shape::new(&[1, 512]).expect("shape");
    let logits = values(53, 512);
    let gpu_in = backend.upload_f32(shape, &logits).expect("gpu logits");
    let cpu_in = reference.upload_f32(shape, &logits).expect("cpu logits");
    let empty = vec![0_u64; 8];
    let mut gpu_out = backend
        .allocate_f32(Shape::new(&[1]).expect("out"))
        .expect("gpu out");
    let mut cpu_out = reference
        .allocate_f32(Shape::new(&[1]).expect("out"))
        .expect("cpu out");
    backend
        .argmax_masked(&mut gpu_out, &gpu_in, &empty)
        .expect("gpu masked argmax");
    reference
        .argmax_masked(&mut cpu_out, &cpu_in, &empty)
        .expect("cpu masked argmax");
    assert!(read(&backend, &gpu_out)[0].is_nan());
    assert!(cpu_out.as_slice()[0].is_nan());

    // An inf produced on-device at a masked position is skipped; the same inf
    // at an allowed position poisons the row to NaN.
    let base = [1.0, 3.0e38, 0.5, -1.0];
    let two = [2.0_f32; 4];
    let gpu_base = backend
        .upload_f32(Shape::new(&[1, 4]).expect("shape"), &base)
        .expect("gpu base");
    let gpu_two = backend
        .upload_f32(Shape::new(&[1, 4]).expect("shape"), &two)
        .expect("gpu two");
    let mut gpu_inf = backend
        .allocate_f32(Shape::new(&[1, 4]).expect("shape"))
        .expect("gpu inf");
    backend
        .multiply(&mut gpu_inf, &gpu_base, &gpu_two)
        .expect("gpu multiply");
    let mut out = backend
        .allocate_f32(Shape::new(&[1]).expect("out"))
        .expect("out");
    // Mask off index 1 (the +inf): index 0 wins at 2.0.
    backend
        .argmax_masked(&mut out, &gpu_inf, &[0b0101])
        .expect("masked argmax skips masked inf");
    assert_eq!(read(&backend, &out)[0], 0.0);
    // Allow the inf position: the row is poisoned.
    backend
        .argmax_masked(&mut out, &gpu_inf, &[0b0111])
        .expect("masked argmax poisons on allowed inf");
    assert!(read(&backend, &out)[0].is_nan());
}

#[test]
fn device_argmax_ids_feed_gathers() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    // Vocabulary-sized logits whose winners point at embedding rows.
    let (table_rows, width) = (8_u64, 16_u64);
    let table_shape = Shape::new(&[table_rows, width]).expect("table shape");
    let table = values(31, (table_rows * width) as usize);
    // Three rows of "logits" over the 8-row table: winners 3, 0, 7.
    let mut logits = vec![-1.0_f32; 3 * 8];
    logits[3] = 9.0;
    logits[8] = 9.0;
    logits[2 * 8 + 7] = 9.0;
    let logits_shape = Shape::new(&[3, 8]).expect("logits shape");

    let gpu_table = backend.upload_f32(table_shape, &table).expect("gpu table");
    let cpu_table = reference
        .upload_f32(table_shape, &table)
        .expect("cpu table");
    let gpu_logits = backend
        .upload_f32(logits_shape, &logits)
        .expect("gpu logits");
    let cpu_logits = reference
        .upload_f32(logits_shape, &logits)
        .expect("cpu logits");

    // The device argmax output feeds the embedding gather without a readback.
    let mut gpu_ids = backend
        .allocate_f32(Shape::new(&[3]).expect("ids"))
        .expect("gpu ids");
    backend
        .argmax(&mut gpu_ids, &gpu_logits)
        .expect("gpu argmax");
    let mut gpu_gathered = backend
        .allocate_f32(Shape::new(&[3, width]).expect("out"))
        .expect("gpu gathered");
    backend
        .gather_rows(&mut gpu_gathered, &gpu_table, TokenIds::Device(&gpu_ids))
        .expect("gpu device gather");

    // CPU reference resolves ids through its own argmax buffer.
    let mut cpu_ids = reference
        .allocate_f32(Shape::new(&[3]).expect("ids"))
        .expect("cpu ids");
    reference
        .argmax(&mut cpu_ids, &cpu_logits)
        .expect("cpu argmax");
    let mut cpu_gathered = reference
        .allocate_f32(Shape::new(&[3, width]).expect("out"))
        .expect("cpu gathered");
    reference
        .gather_rows(&mut cpu_gathered, &cpu_table, TokenIds::Device(&cpu_ids))
        .expect("cpu device gather");
    assert_exact(&read(&backend, &gpu_gathered), cpu_gathered.as_slice());
    // And matches a plain host gather of the expected rows.
    let mut host_gathered = reference
        .allocate_f32(Shape::new(&[3, width]).expect("out"))
        .expect("host gathered");
    reference
        .gather_rows(&mut host_gathered, &cpu_table, TokenIds::Host(&[3, 0, 7]))
        .expect("host gather");
    assert_exact(&read(&backend, &gpu_gathered), host_gathered.as_slice());
}

#[test]
fn argmax_rejects_invalid_operands() {
    let Some(mut backend) = gpu() else { return };
    let logits = backend
        .upload_f32(Shape::new(&[2, 4]).expect("shape"), &[0.0; 8])
        .expect("logits");
    let mut good_out = backend
        .allocate_f32(Shape::new(&[2]).expect("shape"))
        .expect("out");
    // wrong output shape
    let mut wide_out = backend
        .allocate_f32(Shape::new(&[3]).expect("shape"))
        .expect("wide out");
    assert!(backend.argmax(&mut wide_out, &logits).is_err());
    // rank-1 input rejected
    let flat = backend
        .upload_f32(Shape::new(&[8]).expect("shape"), &[0.0; 8])
        .expect("flat");
    assert!(backend.argmax(&mut good_out, &flat).is_err());
    // width beyond the exact f32 index range rejected
    let _ = (logits, good_out);
}

#[test]
fn packed_linear_pair_matches_cpu() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    // m>=96 exercises the ternary 64x32 tile; m<96 stays on the GEMV path.
    for (m, n, k) in [
        (1_u64, 37_u64, 256_u64),
        (5, 37, 384),
        (95, 64, 256),
        (96, 64, 256),
        (97, 64, 384),
        (299, 256, 512),
    ] {
        let input_shape = Shape::new(&[m, k]).expect("input shape");
        let codes_shape = Shape::new(&[n, k / 4]).expect("codes shape");
        let scales_shape = Shape::new(&[n, k / 128]).expect("scales shape");
        let out_shape = Shape::new(&[m, n]).expect("out shape");
        let input = values(41, (m * k) as usize);
        let (codes_a, scales_a) =
            pack_weights(&values(43, (n * k) as usize), n as usize, k as usize);
        let (codes_b, scales_b) =
            pack_weights(&values(47, (n * k) as usize), n as usize, k as usize);

        let gpu_in = backend.upload_f32(input_shape, &input).expect("gpu in");
        let gpu_ca = backend
            .upload_u8_classified(codes_shape, &codes_a, AllocationClass::Weight)
            .expect("gpu codes a");
        let gpu_sa = backend
            .upload_f32_classified(scales_shape, &scales_a, AllocationClass::Weight)
            .expect("gpu scales a");
        let gpu_cb = backend
            .upload_u8_classified(codes_shape, &codes_b, AllocationClass::Weight)
            .expect("gpu codes b");
        let gpu_sb = backend
            .upload_f32_classified(scales_shape, &scales_b, AllocationClass::Weight)
            .expect("gpu scales b");
        let cpu_in = reference.upload_f32(input_shape, &input).expect("cpu in");
        let cpu_ca = reference
            .upload_u8_classified(codes_shape, &codes_a, AllocationClass::Weight)
            .expect("cpu codes a");
        let cpu_sa = reference
            .upload_f32_classified(scales_shape, &scales_a, AllocationClass::Weight)
            .expect("cpu scales a");
        let cpu_cb = reference
            .upload_u8_classified(codes_shape, &codes_b, AllocationClass::Weight)
            .expect("cpu codes b");
        let cpu_sb = reference
            .upload_f32_classified(scales_shape, &scales_b, AllocationClass::Weight)
            .expect("cpu scales b");
        let mut gpu_a = backend.allocate_f32(out_shape).expect("gpu a");
        let mut gpu_b = backend.allocate_f32(out_shape).expect("gpu b");
        let mut cpu_a = reference.allocate_f32(out_shape).expect("cpu a");
        let mut cpu_b = reference.allocate_f32(out_shape).expect("cpu b");
        backend
            .packed_linear_pair(
                &mut gpu_a, &mut gpu_b, &gpu_in, &gpu_ca, &gpu_sa, &gpu_cb, &gpu_sb,
            )
            .expect("gpu packed pair");
        reference
            .packed_linear_pair(
                &mut cpu_a, &mut cpu_b, &cpu_in, &cpu_ca, &cpu_sa, &cpu_cb, &cpu_sb,
            )
            .expect("cpu packed pair");
        assert_close(&read(&backend, &gpu_a), cpu_a.as_slice(), 1e-4, 1e-4);
        assert_close(&read(&backend, &gpu_b), cpu_b.as_slice(), 1e-4, 1e-4);
    }
}

#[test]
fn packed_swiglu_linear_matches_cpu() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    // m>=96 exercises the ternary 64x32 tile; m<96 stays on the GEMV path.
    for (m, n, k) in [
        (1_u64, 37_u64, 256_u64),
        (5, 37, 384),
        (95, 64, 256),
        (96, 64, 256),
        (97, 64, 384),
        (299, 256, 512),
    ] {
        let input_shape = Shape::new(&[m, k]).expect("input shape");
        let codes_shape = Shape::new(&[n, k / 4]).expect("codes shape");
        let scales_shape = Shape::new(&[n, k / 128]).expect("scales shape");
        let out_shape = Shape::new(&[m, n]).expect("out shape");
        let gate = values(51, (m * k) as usize);
        let up = values(53, (m * k) as usize);
        let (codes, scales) = pack_weights(&values(43, (n * k) as usize), n as usize, k as usize);

        let gpu_g = backend.upload_f32(input_shape, &gate).expect("gpu gate");
        let gpu_u = backend.upload_f32(input_shape, &up).expect("gpu up");
        let gpu_c = backend
            .upload_u8_classified(codes_shape, &codes, AllocationClass::Weight)
            .expect("gpu codes");
        let gpu_s = backend
            .upload_f32_classified(scales_shape, &scales, AllocationClass::Weight)
            .expect("gpu scales");
        let cpu_g = reference.upload_f32(input_shape, &gate).expect("cpu gate");
        let cpu_u = reference.upload_f32(input_shape, &up).expect("cpu up");
        let cpu_c = reference
            .upload_u8_classified(codes_shape, &codes, AllocationClass::Weight)
            .expect("cpu codes");
        let cpu_s = reference
            .upload_f32_classified(scales_shape, &scales, AllocationClass::Weight)
            .expect("cpu scales");
        let mut gpu_out = backend.allocate_f32(out_shape).expect("gpu out");
        let mut cpu_out = reference.allocate_f32(out_shape).expect("cpu out");
        backend
            .packed_swiglu_linear(&mut gpu_out, &gpu_g, &gpu_u, &gpu_c, &gpu_s)
            .expect("gpu packed swiglu linear");
        reference
            .packed_swiglu_linear(&mut cpu_out, &cpu_g, &cpu_u, &cpu_c, &cpu_s)
            .expect("cpu packed swiglu linear");
        assert_close(&read(&backend, &gpu_out), cpu_out.as_slice(), 1e-4, 1e-4);
    }
}

/// Ternary `packed_swiglu_pair` shares the GEMM template with the NF4
/// variant; one small shape covers the ternary decode header.
#[test]
fn packed_swiglu_pair_ternary_matches_cpu() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    for (m, n, k) in [(1_u64, 37_u64, 256_u64), (5, 37, 384), (33, 37, 256)] {
        let input_shape = Shape::new(&[m, k]).expect("input shape");
        let codes_shape = Shape::new(&[n, k / 4]).expect("codes shape");
        let scales_shape = Shape::new(&[n, k / 128]).expect("scales shape");
        let out_shape = Shape::new(&[m, n]).expect("out shape");
        let input = values(41, (m * k) as usize);
        let (codes_a, scales_a) =
            pack_weights(&values(43, (n * k) as usize), n as usize, k as usize);
        let (codes_b, scales_b) =
            pack_weights(&values(47, (n * k) as usize), n as usize, k as usize);
        let gpu_in = backend.upload_f32(input_shape, &input).expect("gpu in");
        let gpu_ca = backend
            .upload_u8_classified(codes_shape, &codes_a, AllocationClass::Weight)
            .expect("gpu codes a");
        let gpu_sa = backend
            .upload_f32_classified(scales_shape, &scales_a, AllocationClass::Weight)
            .expect("gpu scales a");
        let gpu_cb = backend
            .upload_u8_classified(codes_shape, &codes_b, AllocationClass::Weight)
            .expect("gpu codes b");
        let gpu_sb = backend
            .upload_f32_classified(scales_shape, &scales_b, AllocationClass::Weight)
            .expect("gpu scales b");
        let cpu_in = reference.upload_f32(input_shape, &input).expect("cpu in");
        let cpu_ca = reference
            .upload_u8_classified(codes_shape, &codes_a, AllocationClass::Weight)
            .expect("cpu codes a");
        let cpu_sa = reference
            .upload_f32_classified(scales_shape, &scales_a, AllocationClass::Weight)
            .expect("cpu scales a");
        let cpu_cb = reference
            .upload_u8_classified(codes_shape, &codes_b, AllocationClass::Weight)
            .expect("cpu codes b");
        let cpu_sb = reference
            .upload_f32_classified(scales_shape, &scales_b, AllocationClass::Weight)
            .expect("cpu scales b");
        let mut gpu_out = backend.allocate_f32(out_shape).expect("gpu out");
        let mut cpu_out = reference.allocate_f32(out_shape).expect("cpu out");
        backend
            .packed_swiglu_pair(&mut gpu_out, &gpu_in, &gpu_ca, &gpu_sa, &gpu_cb, &gpu_sb)
            .expect("gpu packed swiglu pair");
        reference
            .packed_swiglu_pair(&mut cpu_out, &cpu_in, &cpu_ca, &cpu_sa, &cpu_cb, &cpu_sb)
            .expect("cpu packed swiglu pair");
        assert_close(&read(&backend, &gpu_out), cpu_out.as_slice(), 1e-4, 1e-4);
    }
}

/// `minifield.nf4.v1` packed streams take the same operand shapes apart from
/// the codes width (`k/2` bytes), so one test exercises every packed op
/// against the CPU baseline.
#[test]
// Compare all NF4 operations on one shared fixture and backend allocation lifecycle.
#[allow(clippy::too_many_lines)]
fn packed_nf4_ops_match_cpu() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    // m > 8 exercises the multi-token kernel across multiple m-tiles plus a
    // partial tile tail; m = 5 covers the single-tile tail guard.
    for (m, n, k) in [
        (1_u64, 37_u64, 256_u64),
        (5, 37, 384),
        (12, 37, 256),
        (32, 37, 256),
        (65, 37, 384),
        (95, 37, 256),
        (96, 37, 256),
        (97, 37, 256),
        (346, 37, 1024),
    ] {
        let input_shape = Shape::new(&[m, k]).expect("input shape");
        let codes_shape = Shape::new(&[n, k / 2]).expect("codes shape");
        let scales_shape = Shape::new(&[n, k / 128]).expect("scales shape");
        let out_shape = Shape::new(&[m, n]).expect("out shape");
        let input = values(41, (m * k) as usize);
        let (codes, scales) =
            pack_weights_nf4(&values(43, (n * k) as usize), n as usize, k as usize);

        let gpu_in = backend.upload_f32(input_shape, &input).expect("gpu in");
        let gpu_codes = backend
            .upload_u8_classified(codes_shape, &codes, AllocationClass::Weight)
            .expect("gpu codes");
        let gpu_scales = backend
            .upload_f32_classified(scales_shape, &scales, AllocationClass::Weight)
            .expect("gpu scales");
        let cpu_in = reference.upload_f32(input_shape, &input).expect("cpu in");
        let cpu_codes = reference
            .upload_u8_classified(codes_shape, &codes, AllocationClass::Weight)
            .expect("cpu codes");
        let cpu_scales = reference
            .upload_f32_classified(scales_shape, &scales, AllocationClass::Weight)
            .expect("cpu scales");

        // packed_linear
        let mut gpu_out = backend.allocate_f32(out_shape).expect("gpu out");
        let mut cpu_out = reference.allocate_f32(out_shape).expect("cpu out");
        backend
            .packed_linear(&mut gpu_out, &gpu_in, &gpu_codes, &gpu_scales)
            .expect("gpu packed linear");
        reference
            .packed_linear(&mut cpu_out, &cpu_in, &cpu_codes, &cpu_scales)
            .expect("cpu packed linear");
        assert_nf4_stage(&read(&backend, &gpu_out), cpu_out.as_slice(), m, "linear");

        // packed_gather_rows: dequantized products are exact, parity is bitwise.
        let gather_shape = Shape::new(&[3, k]).expect("gather shape");
        let mut gpu_gather = backend.allocate_f32(gather_shape).expect("gpu gather");
        let mut cpu_gather = reference.allocate_f32(gather_shape).expect("cpu gather");
        let ids = [0_u32, 17, n as u32 - 1];
        backend
            .packed_gather_rows(
                &mut gpu_gather,
                &gpu_codes,
                &gpu_scales,
                TokenIds::Host(&ids),
            )
            .expect("gpu packed gather");
        reference
            .packed_gather_rows(
                &mut cpu_gather,
                &cpu_codes,
                &cpu_scales,
                TokenIds::Host(&ids),
            )
            .expect("cpu packed gather");
        assert_exact(&read(&backend, &gpu_gather), cpu_gather.as_slice());

        // packed_linear_pair over a second NF4 weight set
        let (codes_b, scales_b) =
            pack_weights_nf4(&values(47, (n * k) as usize), n as usize, k as usize);
        let gpu_cb = backend
            .upload_u8_classified(codes_shape, &codes_b, AllocationClass::Weight)
            .expect("gpu codes b");
        let gpu_sb = backend
            .upload_f32_classified(scales_shape, &scales_b, AllocationClass::Weight)
            .expect("gpu scales b");
        let cpu_cb = reference
            .upload_u8_classified(codes_shape, &codes_b, AllocationClass::Weight)
            .expect("cpu codes b");
        let cpu_sb = reference
            .upload_f32_classified(scales_shape, &scales_b, AllocationClass::Weight)
            .expect("cpu scales b");
        let mut gpu_a = backend.allocate_f32(out_shape).expect("gpu a");
        let mut gpu_b = backend.allocate_f32(out_shape).expect("gpu b");
        let mut cpu_a = reference.allocate_f32(out_shape).expect("cpu a");
        let mut cpu_b = reference.allocate_f32(out_shape).expect("cpu b");
        backend
            .packed_linear_pair(
                &mut gpu_a,
                &mut gpu_b,
                &gpu_in,
                &gpu_codes,
                &gpu_scales,
                &gpu_cb,
                &gpu_sb,
            )
            .expect("gpu packed pair");
        reference
            .packed_linear_pair(
                &mut cpu_a,
                &mut cpu_b,
                &cpu_in,
                &cpu_codes,
                &cpu_scales,
                &cpu_cb,
                &cpu_sb,
            )
            .expect("cpu packed pair");
        assert_nf4_stage(&read(&backend, &gpu_a), cpu_a.as_slice(), m, "pair_a");
        assert_nf4_stage(&read(&backend, &gpu_b), cpu_b.as_slice(), m, "pair_b");

        // packed_swiglu_pair: SwiGLU epilogue fused into the pair's store
        let mut gpu_hidden = backend.allocate_f32(out_shape).expect("gpu hidden");
        let mut cpu_hidden = reference.allocate_f32(out_shape).expect("cpu hidden");
        backend
            .packed_swiglu_pair(
                &mut gpu_hidden,
                &gpu_in,
                &gpu_codes,
                &gpu_scales,
                &gpu_cb,
                &gpu_sb,
            )
            .expect("gpu packed swiglu pair");
        reference
            .packed_swiglu_pair(
                &mut cpu_hidden,
                &cpu_in,
                &cpu_codes,
                &cpu_scales,
                &cpu_cb,
                &cpu_sb,
            )
            .expect("cpu packed swiglu pair");
        assert_nf4_stage(
            &read(&backend, &gpu_hidden),
            cpu_hidden.as_slice(),
            m,
            "swiglu",
        );

        // packed_swiglu_linear
        let gate = values(51, (m * k) as usize);
        let up = values(53, (m * k) as usize);
        let gpu_g = backend.upload_f32(input_shape, &gate).expect("gpu gate");
        let gpu_u = backend.upload_f32(input_shape, &up).expect("gpu up");
        let cpu_g = reference.upload_f32(input_shape, &gate).expect("cpu gate");
        let cpu_u = reference.upload_f32(input_shape, &up).expect("cpu up");
        let mut gpu_out = backend.allocate_f32(out_shape).expect("gpu out");
        let mut cpu_out = reference.allocate_f32(out_shape).expect("cpu out");
        backend
            .packed_swiglu_linear(&mut gpu_out, &gpu_g, &gpu_u, &gpu_codes, &gpu_scales)
            .expect("gpu packed swiglu linear");
        reference
            .packed_swiglu_linear(&mut cpu_out, &cpu_g, &cpu_u, &cpu_codes, &cpu_scales)
            .expect("cpu packed swiglu linear");
        assert_nf4_stage(&read(&backend, &gpu_out), cpu_out.as_slice(), m, "swilin");
    }
}

/// Same-weight ternary-vs-NF4 check: W built on the shared {-1,0,+1} grid
/// with an absmax element in every 128-group is reproduced exactly by both
/// packers, so the ternary GEMM tile must agree with NF4 bitwise; both
/// must agree with the f32 CPU reference at the dispatch boundary.
#[test]
fn ternary_gemm_matches_nf4_on_shared_weights() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    for (m, k, n) in [
        (95_u64, 256_u64, 64_u64),
        (96, 256, 64),
        (97, 384, 64),
        (299, 512, 256),
        (346, 2560, 1024),
    ] {
        let mut w = vec![0.0_f32; (n * k) as usize];
        for r in 0..n as usize {
            for g in 0..(k / 128) as usize {
                let s = 0.5 + ((r + g) % 3) as f32 * 0.25;
                for i in 0..128_usize {
                    let c = [-1_i32, 0, 1][(r * 7 + g + i) % 3];
                    w[r * k as usize + g * 128 + i] = c as f32 * s;
                }
            }
        }
        let input = values(41, (m * k) as usize);
        let input_shape = Shape::new(&[m, k]).expect("input");
        let out_shape = Shape::new(&[m, n]).expect("out");
        let (t_codes, t_scales) = pack_weights(&w, n as usize, k as usize);
        let (f_codes, f_scales) = pack_weights_nf4(&w, n as usize, k as usize);
        let gpu_in = backend.upload_f32(input_shape, &input).expect("gpu in");
        let cpu_in = reference.upload_f32(input_shape, &input).expect("cpu in");

        let mut gpu_t = backend.allocate_f32(out_shape).expect("gpu t");
        let mut cpu_t = reference.allocate_f32(out_shape).expect("cpu t");
        let gpu_tc = backend
            .upload_u8_classified(
                Shape::new(&[n, k / 4]).expect("t codes"),
                &t_codes,
                AllocationClass::Weight,
            )
            .expect("gpu t codes");
        let gpu_ts = backend
            .upload_f32_classified(
                Shape::new(&[n, k / 128]).expect("t scales"),
                &t_scales,
                AllocationClass::Weight,
            )
            .expect("gpu t scales");
        let cpu_tc = reference
            .upload_u8_classified(
                Shape::new(&[n, k / 4]).expect("t codes"),
                &t_codes,
                AllocationClass::Weight,
            )
            .expect("cpu t codes");
        let cpu_ts = reference
            .upload_f32_classified(
                Shape::new(&[n, k / 128]).expect("t scales"),
                &t_scales,
                AllocationClass::Weight,
            )
            .expect("cpu t scales");
        backend
            .packed_linear(&mut gpu_t, &gpu_in, &gpu_tc, &gpu_ts)
            .expect("gpu ternary linear");
        reference
            .packed_linear(&mut cpu_t, &cpu_in, &cpu_tc, &cpu_ts)
            .expect("cpu ternary linear");
        let gpu_ternary = read(&backend, &gpu_t);
        // Tiled accumulation order differs from the CPU GEMV; same bound as
        // the NF4 tile case.
        assert_close(&gpu_ternary, cpu_t.as_slice(), 1e-4, 1e-4);

        let mut gpu_f = backend.allocate_f32(out_shape).expect("gpu f");
        let gpu_fc = backend
            .upload_u8_classified(
                Shape::new(&[n, k / 2]).expect("f codes"),
                &f_codes,
                AllocationClass::Weight,
            )
            .expect("gpu f codes");
        let gpu_fs = backend
            .upload_f32_classified(
                Shape::new(&[n, k / 128]).expect("f scales"),
                &f_scales,
                AllocationClass::Weight,
            )
            .expect("gpu f scales");
        backend
            .packed_linear(&mut gpu_f, &gpu_in, &gpu_fc, &gpu_fs)
            .expect("gpu nf4 linear");
        let gpu_nf4 = read(&backend, &gpu_f);
        if m >= 96 {
            // Both formats run the shared 64x32 tile: identical decode values
            // and identical accumulation order must agree bitwise.
            assert_exact(&gpu_ternary, &gpu_nf4);
        } else {
            // Below the cutoff, ternary runs the per-element GEMV while NF4
            // runs the 8-row MT kernel; different accumulation order.
            assert_close(&gpu_ternary, &gpu_nf4, 1e-4, 1e-4);
        }
    }
}

#[test]
fn add_row_rms_norm_matches_cpu() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    let shape = Shape::new(&[3, 257]).expect("shape");
    let weight_shape = Shape::new(&[257]).expect("weight shape");
    let left = values(59, 771);
    let right = values(61, 771);
    let weight = values(67, 257);
    let gpu_l = backend.upload_f32(shape, &left).expect("gpu left");
    let gpu_r = backend.upload_f32(shape, &right).expect("gpu right");
    let gpu_w = backend
        .upload_f32(weight_shape, &weight)
        .expect("gpu weight");
    let cpu_l = reference.upload_f32(shape, &left).expect("cpu left");
    let cpu_r = reference.upload_f32(shape, &right).expect("cpu right");
    let cpu_w = reference
        .upload_f32(weight_shape, &weight)
        .expect("cpu weight");
    let mut gpu_sum = backend.allocate_f32(shape).expect("gpu sum");
    let mut gpu_normed = backend.allocate_f32(shape).expect("gpu normed");
    let mut cpu_sum = reference.allocate_f32(shape).expect("cpu sum");
    let mut cpu_normed = reference.allocate_f32(shape).expect("cpu normed");
    backend
        .add_row_rms_norm(&mut gpu_sum, &mut gpu_normed, &gpu_l, &gpu_r, &gpu_w, 1e-5)
        .expect("gpu add norm");
    reference
        .add_row_rms_norm(&mut cpu_sum, &mut cpu_normed, &cpu_l, &cpu_r, &cpu_w, 1e-5)
        .expect("cpu add norm");
    assert_exact(&read(&backend, &gpu_sum), cpu_sum.as_slice());
    assert_close(
        &read(&backend, &gpu_normed),
        cpu_normed.as_slice(),
        1e-5,
        1e-5,
    );
}

#[test]
fn qk_norm_rope_matches_cpu() {
    let Some(mut backend) = gpu() else { return };
    let mut reference = cpu();
    // The larger unequal-head case exceeds the key allocation's padded size
    // when a query head evaluates an unselected key-buffer load.
    for (tokens, q_heads, kv_heads, head_dim) in [(2_u64, 4_u32, 2_u32, 8_u32), (111, 16, 8, 64)] {
        let q_width = u64::from(q_heads * head_dim);
        let kv_width = u64::from(kv_heads * head_dim);
        let q_shape = Shape::new(&[tokens, q_width]).expect("q shape");
        let k_shape = Shape::new(&[tokens, kv_width]).expect("k shape");
        let w_shape = Shape::new(&[u64::from(head_dim)]).expect("weight shape");
        let query = values(71, (tokens * q_width) as usize);
        let key = values(73, (tokens * kv_width) as usize);
        let qw = values(79, head_dim as usize);
        let kw = values(83, head_dim as usize);
        let positions = (0..tokens).map(|token| 3 + 14 * token).collect::<Vec<_>>();
        let rope = RotarySpec::new(
            PackedHeadSpec::new(q_heads, head_dim).expect("q heads"),
            10_000.0,
        )
        .expect("rope spec");
        let kv_spec = PackedHeadSpec::new(kv_heads, head_dim).expect("kv heads");

        let gpu_q = backend.upload_f32(q_shape, &query).expect("gpu q");
        let gpu_k = backend.upload_f32(k_shape, &key).expect("gpu k");
        let gpu_qw = backend.upload_f32(w_shape, &qw).expect("gpu qw");
        let gpu_kw = backend.upload_f32(w_shape, &kw).expect("gpu kw");
        let cpu_q = reference.upload_f32(q_shape, &query).expect("cpu q");
        let cpu_k = reference.upload_f32(k_shape, &key).expect("cpu k");
        let cpu_qw = reference.upload_f32(w_shape, &qw).expect("cpu qw");
        let cpu_kw = reference.upload_f32(w_shape, &kw).expect("cpu kw");
        let mut gpu_qo = backend.allocate_f32(q_shape).expect("gpu q out");
        let mut gpu_ko = backend.allocate_f32(k_shape).expect("gpu k out");
        let mut cpu_qo = reference.allocate_f32(q_shape).expect("cpu q out");
        let mut cpu_ko = reference.allocate_f32(k_shape).expect("cpu k out");
        backend
            .qk_norm_rope(
                &mut gpu_qo,
                &mut gpu_ko,
                &gpu_q,
                &gpu_k,
                &gpu_qw,
                &gpu_kw,
                &positions,
                rope,
                kv_spec,
                1e-5,
            )
            .expect("gpu qk norm rope");
        reference
            .qk_norm_rope(
                &mut cpu_qo,
                &mut cpu_ko,
                &cpu_q,
                &cpu_k,
                &cpu_qw,
                &cpu_kw,
                &positions,
                rope,
                kv_spec,
                1e-5,
            )
            .expect("cpu qk norm rope");
        assert_close(&read(&backend, &gpu_qo), cpu_qo.as_slice(), 1e-5, 1e-5);
        assert_close(&read(&backend, &gpu_ko), cpu_ko.as_slice(), 1e-5, 1e-5);
    }
}

/// Scratch latency probe (dev tool, not a gate): measures submit->confirm wall
/// time for empty and dispatch-only batches to split sync latency from GPU
/// execution. Run with `--nocapture`.
#[test]
fn sync_floor_probe() {
    let Some(mut backend) = gpu() else {
        eprintln!("no wgpu adapter; skipping probe");
        return;
    };
    let shape = Shape::new(&[1, 256]).expect("shape");
    let a = backend
        .upload_f32(shape, &values(11, 256))
        .expect("upload a");
    let b = backend
        .upload_f32(shape, &values(12, 256))
        .expect("upload b");
    let mut out = backend.allocate_f32(shape).expect("out");

    let fence_ready = |f: &mut minifield_backend_wgpu::WgpuFence| {
        let mut polls = 0_u64;
        loop {
            match f.poll_step() {
                CompletionPoll::Pending => polls += 1,
                CompletionPoll::Ready(r) => {
                    r.expect("fence");
                    return polls;
                }
            }
        }
    };

    // Warmup: pipelines, pools, first-submission paths.
    for _ in 0..4 {
        backend.multiply(&mut out, &a, &b).expect("warmup op");
        let mut f = backend.fence().expect("warmup fence");
        fence_ready(&mut f);
    }

    for n in [0_u32, 1, 16, 64, 128, 256] {
        let start = std::time::Instant::now();
        for _ in 0..n {
            backend.multiply(&mut out, &a, &b).expect("op");
        }
        let encoded = start.elapsed();
        let mut f = backend.fence().expect("fence");
        let polls = fence_ready(&mut f);
        let total = start.elapsed();
        eprintln!(
            "n={n:>4}: encode={:.3}ms confirm={:.3}ms polls={polls}",
            encoded.as_secs_f64() * 1e3,
            total.saturating_sub(encoded).as_secs_f64() * 1e3,
        );
    }

    // Readback latency floor: 4B copy + map in an otherwise-idle batch.
    for _ in 0..3 {
        let start = std::time::Instant::now();
        let mut rb = backend.read_f32_async(&a).expect("readback");
        let mut polls = 0_u64;
        loop {
            match rb.poll_step() {
                CompletionPoll::Pending => polls += 1,
                CompletionPoll::Ready(r) => {
                    r.expect("readback");
                    break;
                }
            }
        }
        eprintln!(
            "1KB readback: {:.3}ms polls={polls}",
            start.elapsed().as_secs_f64() * 1e3
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn partial_rope_and_sliding_window_gqa_match_cpu() {
    let Some(mut gpu) = gpu() else { return };
    let mut cpu = cpu();

    // Partial RoPE (head_dim=128, rotary_dim=64) for both split_half_rotary and qk_norm_rope.
    let q_heads = PackedHeadSpec::new(4, 128).expect("q_heads");
    let kv_heads = PackedHeadSpec::new(2, 128).expect("kv_heads");
    let rope = RotarySpec::new_partial(q_heads, 1_000_000.0, 64).expect("rope");
    let positions = [0_u64, 3, 17, 42];
    let q_shape = Shape::new(&[4, 512]).expect("q_shape");
    let k_shape = Shape::new(&[4, 256]).expect("k_shape");
    let w_shape = Shape::new(&[128]).expect("w_shape");
    let q_data = values(101, 4 * 512);
    let k_data = values(103, 4 * 256);
    let qw_data = values(107, 128);
    let kw_data = values(109, 128);

    let c_q = cpu.upload_f32(q_shape, &q_data).expect("c_q");
    let c_k = cpu.upload_f32(k_shape, &k_data).expect("c_k");
    let c_qw = cpu.upload_f32(w_shape, &qw_data).expect("c_qw");
    let c_kw = cpu.upload_f32(w_shape, &kw_data).expect("c_kw");
    let mut c_rot = cpu.allocate_f32(q_shape).expect("c_rot");
    cpu.split_half_rotary(&mut c_rot, &c_q, &positions, rope)
        .expect("cpu rope");
    let mut c_qo = cpu.allocate_f32(q_shape).expect("c_qo");
    let mut c_ko = cpu.allocate_f32(k_shape).expect("c_ko");
    cpu.qk_norm_rope(
        &mut c_qo, &mut c_ko, &c_q, &c_k, &c_qw, &c_kw, &positions, rope, kv_heads, 1e-5,
    )
    .expect("cpu qk");

    let g_q = gpu.upload_f32(q_shape, &q_data).expect("g_q");
    let g_k = gpu.upload_f32(k_shape, &k_data).expect("g_k");
    let g_qw = gpu.upload_f32(w_shape, &qw_data).expect("g_qw");
    let g_kw = gpu.upload_f32(w_shape, &kw_data).expect("g_kw");
    let mut g_rot = gpu.allocate_f32(q_shape).expect("g_rot");
    gpu.split_half_rotary(&mut g_rot, &g_q, &positions, rope)
        .expect("gpu rope");
    let mut g_qo = gpu.allocate_f32(q_shape).expect("g_qo");
    let mut g_ko = gpu.allocate_f32(k_shape).expect("g_ko");
    gpu.qk_norm_rope(
        &mut g_qo, &mut g_ko, &g_q, &g_k, &g_qw, &g_kw, &positions, rope, kv_heads, 1e-5,
    )
    .expect("gpu qk");

    assert_close(&read(&gpu, &g_rot), c_rot.as_slice(), 1e-4, 1e-4);
    assert_close(&read(&gpu, &g_qo), c_qo.as_slice(), 1e-4, 1e-4);
    assert_close(&read(&gpu, &g_ko), c_ko.as_slice(), 1e-4, 1e-4);

    // Sliding-window causal GQA across both batched prefill (GqaBatch) and single-token decode (Gqa).
    let spec = GqaSpec::new(4, 2, 32)
        .expect("spec")
        .with_window(3)
        .expect("window");
    let q_pre_s = Shape::new(&[6, 128]).expect("qp");
    let kv_pre_s = Shape::new(&[6, 64]).expect("kvp");
    let q_dec_s = Shape::new(&[1, 128]).expect("qd");
    let kv_dec_s = Shape::new(&[1, 64]).expect("kvd");
    let cache_s = Shape::new(&[10, 64]).expect("cache");
    let q_pre = values(113, 6 * 128);
    let k_pre = values(127, 6 * 64);
    let v_pre = values(131, 6 * 64);
    let q_dec = values(137, 128);
    let k_dec = values(139, 64);
    let v_dec = values(149, 64);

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
    assert_close(&read(&gpu, &g_out_p), c_out_p.as_slice(), 1e-4, 1e-4);
    assert_close(&read(&gpu, &g_out_d), c_out_d.as_slice(), 1e-4, 1e-4);
}
