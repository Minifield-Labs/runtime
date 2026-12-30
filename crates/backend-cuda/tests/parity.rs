//! Exhaustive CPU-vs-CUDA hardware parity gate.
//! Run with: `cargo +1.89.0 test -p minifield-backend-cuda --locked -- --ignored --nocapture --test-threads=1`
#![cfg(target_os = "linux")]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::too_many_lines
)]

use minifield_backend_cpu::CpuBackend;
use minifield_backend_cuda::CudaBackend;
use minifield_engine_api::{
    AllocationClass, CompletionPoll, Conv2dStride2Spec, DType, DecodeDenseOps, EncoderOps,
    EncoderSegments, ExecutorError, FenceRetirement, GatedShortConvSpec, GqaSpec,
    InferenceCompletion, InferenceOps, PackedHeadSpec, RectCopy2d, ResourceLimits, RotarySpec,
    Shape, TokenIds, VerificationStatus, WEIGHT_CHUNK_BYTES, WeightPiece,
};
use std::time::{Duration, Instant};

#[path = "parity/continuous_source.rs"]
mod continuous_source;
#[path = "parity/delta.rs"]
mod delta;
#[path = "../examples/ampere/fixture.rs"]
mod fixture;
#[path = "parity/greedy.rs"]
mod greedy;
#[path = "parity/int8.rs"]
mod int8;
#[path = "parity/kv.rs"]
mod kv;
#[path = "parity/relative.rs"]
mod relative;
#[path = "parity/routing.rs"]
mod routing;
#[path = "parity/signal.rs"]
mod signal;
#[path = "parity/spectrum.rs"]
mod spectrum;
#[path = "parity/temporal.rs"]
mod temporal;

const KV_BACKING: minifield_engine_api::KvBacking = minifield_engine_api::KvBacking::CudaVmm;

fn reserve_for_test(
    gpu: &CudaBackend,
    layout: minifield_engine_api::KvLayout,
    options: minifield_engine_api::KvOptions,
) -> minifield_engine_api::Result<minifield_engine_api::KvSlot> {
    gpu.kv_ops().expect("packed CUDA").reserve(layout, options)
}

fn limits() -> ResourceLimits {
    ResourceLimits {
        max_allocation_bytes: 64 << 20,
        max_total_bytes: 256 << 20,
        max_pending_operations: 64,
    }
}

fn cuda() -> CudaBackend {
    CudaBackend::new(77, limits()).expect("real native CUDA device and NVRTC compilation required")
}

fn wait<C: InferenceCompletion>(mut completion: C) -> C::Output {
    let start = Instant::now();
    loop {
        match completion.poll_step() {
            CompletionPoll::Ready(result) => return result.expect("completion"),
            CompletionPoll::Pending => {
                assert!(
                    start.elapsed() < Duration::from_secs(20),
                    "native CUDA completion deadline"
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
    for (i, (&a, &b)) in left.iter().zip(right.iter()).enumerate() {
        assert!(
            a.is_finite() && b.is_finite(),
            "nonfinite {i}: CPU={a}, CUDA={b}"
        );
        assert!(
            (a - b).abs() <= 3e-4 + 3e-4 * a.abs(),
            "index {i}: CPU={a}, CUDA={b}"
        );
    }
}

fn synth(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.max(1);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let unit = ((state >> 33) as u32 % 10_000) as f32 / 10_000.0;
        out.push(unit * 2.0 - 1.0);
    }
    out
}

const DENSE16_VALUES: [f32; 8] = [1.0, -1.0, 0.5, -0.5, 0.0, 2.0, 3.0, -3.0];
const F16_WORDS: [u16; 8] = [
    0x3c00, 0xbc00, 0x3800, 0xb800, 0x0000, 0x4000, 0x4200, 0xc200,
];
const BF16_WORDS: [u16; 8] = [
    0x3f80, 0xbf80, 0x3f00, 0xbf00, 0x0000, 0x4000, 0x4040, 0xc040,
];

fn dense16_weights(
    rows: usize,
    width: usize,
    dtype: DType,
    pattern: impl Fn(usize) -> usize,
) -> (Vec<u8>, Vec<f32>) {
    let words = if dtype == DType::F16 {
        &F16_WORDS
    } else {
        &BF16_WORDS
    };
    let count = rows * width;
    let mut bits = Vec::with_capacity(count * 2);
    let mut values = Vec::with_capacity(count);
    for index in 0..count {
        let value_index = pattern(index);
        bits.extend_from_slice(&words[value_index].to_le_bytes());
        values.push(DENSE16_VALUES[value_index]);
    }
    (bits, values)
}

fn dense16_pattern(rows: usize, width: usize, dtype: DType) -> (Vec<u8>, Vec<f32>) {
    dense16_weights(rows, width, dtype, |index| index % DENSE16_VALUES.len())
}

fn shape(dims: &[usize]) -> Shape {
    let dims: Vec<u64> = dims
        .iter()
        .map(|&dim| u64::try_from(dim).expect("small dim"))
        .collect();
    Shape::new(&dims).expect("shape")
}

fn synth_bytes(count: usize, seed: u64) -> Vec<u8> {
    let mut state = seed.max(1);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        out.push((state >> 40) as u8);
    }
    out
}

#[test]
#[ignore = "requires real native CUDA device"]
fn staged_uploads_three_piece_charge_under_budget_width_and_abandonment() {
    fn poll<T>(gpu: &CudaBackend, mut step: impl FnMut() -> CompletionPoll<T>) -> T {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            match step() {
                CompletionPoll::Ready(Ok(value)) => return value,
                CompletionPoll::Ready(Err(error)) => panic!("staged upload failed: {error}"),
                CompletionPoll::Pending => {
                    assert!(Instant::now() < deadline, "staged upload stalled");
                    gpu.poll_retired_fences().expect("reap");
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
        }
    }
    fn state(gpu: &CudaBackend) -> (u64, u64, u64, u32) {
        let report = gpu.resource_report();
        (
            report.resident_weight_bytes,
            report.pending_operation_bytes,
            report.scratch_bytes,
            report.pending_operations,
        )
    }
    let budget = ResourceLimits {
        max_total_bytes: 128 << 20,
        ..limits()
    };
    let mut gpu = CudaBackend::new(80, budget).expect("device");
    assert!(gpu.supports_staged_upload());
    let total = 3 * (WEIGHT_CHUNK_BYTES / 4) + 424;
    let values = synth(total, 181);
    let shape = Shape::new(&[total as u64]).expect("shape");
    let mut upload = gpu
        .begin_weight_upload(shape, DType::F32)
        .expect("begin staged")
        .expect("staged upload");
    assert_eq!(state(&gpu), ((total * 4) as u64, 16 << 20, 0, 0));
    for piece in values.chunks(WEIGHT_CHUNK_BYTES / 4) {
        poll(&gpu, || upload.stage(WeightPiece::F32(piece)));
    }
    let destination = poll(&gpu, || upload.finish());
    assert!(matches!(
        upload.finish(),
        CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
    ));
    assert!(matches!(
        upload.stage(WeightPiece::U8(&[])),
        CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
    ));
    assert_eq!(state(&gpu), ((total * 4) as u64, 0, 16 << 20, 0));
    let output = wait(gpu.read_f32_async(&destination).expect("readback"));
    assert_eq!(output, values);
    drop(destination);
    drop(upload);
    assert_eq!(state(&gpu), (0, 0, 0, 0));

    let mut short = gpu
        .begin_weight_upload(Shape::new(&[1024]).expect("shape"), DType::F32)
        .expect("short begin")
        .expect("short upload");
    let short_values = synth(256, 183);
    assert!(matches!(
        short.stage(WeightPiece::F32(&short_values)),
        CompletionPoll::Ready(Err(ExecutorError::InvalidArgument(_)))
    ));
    assert_eq!(state(&gpu), (0, 0, 0, 0));
    drop(short);

    let bytes = synth_bytes(16, 191);
    let mut abandoned = gpu
        .begin_weight_upload(Shape::new(&[bytes.len() as u64]).expect("shape"), DType::U8)
        .expect("u8 begin")
        .expect("u8 upload");
    assert_eq!(gpu.resource_report().pending_operation_bytes, 16 << 20);
    poll(&gpu, || abandoned.stage(WeightPiece::U8(&bytes)));
    drop(abandoned);
    wait(gpu.fence().expect("retirement fence"));
    assert_eq!(state(&gpu), (0, 0, 0, 0));

    let tight = ResourceLimits {
        max_allocation_bytes: 8 << 20,
        max_total_bytes: 12 << 20,
        max_pending_operations: 8,
    };
    let mut small = CudaBackend::new(81, tight).expect("small");
    let small_shape = Shape::new(&[1024]).expect("shape");
    assert!(matches!(
        small.begin_weight_upload(small_shape, DType::F32),
        Ok(None)
    ));
    assert_eq!(state(&small), (0, 0, 0, 0));
    let small_values = synth(1024, 193);
    let pageable = small
        .upload_f32_classified(small_shape, &small_values, AllocationClass::Weight)
        .expect("pageable fallback");
    assert_eq!(small.resource_report().resident_weight_bytes, 4096);
    drop(pageable);
    small.poll_retired_fences().expect("reap");
    assert_eq!(state(&small), (0, 0, 0, 0));

    assert!(matches!(
        gpu.begin_weight_upload(Shape::new(&[256]).expect("shape"), DType::F16),
        Err(ExecutorError::InvalidShape(_))
    ));
    assert!(matches!(
        gpu.begin_weight_upload(Shape::new(&[2, 64]).expect("shape"), DType::I8),
        Err(ExecutorError::InvalidDType(_))
    ));
    let mut wrong = gpu
        .begin_weight_upload(Shape::new(&[2, 64]).expect("shape"), DType::F16)
        .expect("f16 begin")
        .expect("f16 upload");
    assert!(matches!(
        wrong.stage(WeightPiece::Dense16(&[0_u8; 4], DType::BF16)),
        CompletionPoll::Ready(Err(ExecutorError::InvalidDType(_)))
    ));
    assert!(matches!(
        wrong.finish(),
        CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
    ));
    assert_eq!(state(&gpu), (0, 0, 0, 0));
    drop(wrong);

    let dense_shape = Shape::new(&[1, (WEIGHT_CHUNK_BYTES / 2 + 2) as u64]).expect("dense shape");
    let mut dense = vec![0_u8; WEIGHT_CHUNK_BYTES + 4];
    dense[WEIGHT_CHUNK_BYTES + 2..].copy_from_slice(&0x7c00_u16.to_le_bytes());
    assert!(matches!(
        WeightPiece::Dense16(&dense[..3], DType::F16).validate_dense16(),
        Err(ExecutorError::InvalidArgument(_))
    ));
    let mut nonfinite = gpu
        .begin_weight_upload(dense_shape, DType::F16)
        .expect("dense begin")
        .expect("dense upload");
    assert_eq!(
        state(&gpu),
        ((WEIGHT_CHUNK_BYTES + 4) as u64, 16 << 20, 0, 0)
    );
    poll(&gpu, || {
        nonfinite.stage(WeightPiece::Dense16(
            &dense[..WEIGHT_CHUNK_BYTES],
            DType::F16,
        ))
    });
    assert!(matches!(
        nonfinite.stage(WeightPiece::Dense16(
            &dense[WEIGHT_CHUNK_BYTES..],
            DType::F16
        )),
        CompletionPoll::Ready(Err(ExecutorError::InvalidLayout(_)))
    ));
    assert!(matches!(
        nonfinite.finish(),
        CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
    ));
    wait(gpu.fence().expect("retirement fence"));
    assert_eq!(state(&gpu), (0, 0, 0, 0));
    drop(nonfinite);
}

#[test]
#[ignore = "requires real native CUDA device"]
fn abandoned_readback_does_not_corrupt_the_next_copy_or_leak_charges() {
    let budget = ResourceLimits {
        max_allocation_bytes: 4096,
        max_total_bytes: 6 * 4096,
        max_pending_operations: 2,
    };
    let mut gpu = CudaBackend::new(78, budget).expect("device");
    let baseline = gpu.resource_report();
    let shape = Shape::new(&[1024]).expect("shape");
    let first = gpu
        .upload_f32_classified(shape, &[-1.0; 1024], AllocationClass::Weight)
        .expect("first source");
    let values = synth(1024, 101);
    let next = gpu
        .upload_f32_classified(shape, &values, AllocationClass::Weight)
        .expect("next source");
    let mut abandoned = gpu.read_f32_async(&first).expect("first copy");
    assert!(matches!(
        abandoned.cancel(),
        Err(ExecutorError::Unsupported(_))
    ));
    drop(abandoned);
    drop(first);
    let mut reader = gpu.read_f32_async(&next).expect("next copy");
    let output = (0..1_000_000)
        .find_map(|_| match reader.poll_step() {
            CompletionPoll::Pending => {
                std::thread::yield_now();
                None
            }
            CompletionPoll::Ready(result) => Some(result.expect("copy succeeded")),
        })
        .expect("next readback completed");
    assert_eq!(output, values);

    let retirement = gpu.fence_retirement();
    let fence = gpu.fence().expect("subsequent fence");
    assert!(retirement.retire(fence, vec![next]).is_ok());
    for _ in 0..1_000_000 {
        gpu.poll_retired_fences().expect("retirement");
        if !retirement.has_unresolved() {
            break;
        }
        std::thread::yield_now();
    }
    assert!(!retirement.has_unresolved());
    assert_eq!(gpu.resource_report(), baseline);
    assert!(gpu.peak_accounted_bytes().expect("peak") <= budget.max_total_bytes);
}

#[test]
#[ignore = "requires real native CUDA device"]
fn reused_readback_keeps_an_unread_snapshot_exclusive() {
    let mut gpu = cuda();
    let large = gpu
        .upload_f32_classified(
            Shape::new(&[1024]).expect("shape"),
            &[1.; 1024],
            AllocationClass::Weight,
        )
        .expect("large");
    let small = gpu
        .upload_f32(Shape::new(&[1]).expect("shape"), &[-7.])
        .expect("small");
    let scratch = gpu.resource_report().scratch_bytes;
    assert_eq!(read(&gpu, &large), [1.; 1024]);

    let unread = gpu.read_f32_async(&small).expect("second read");
    // Reusing the larger pin charges its full capacity plus just one result.
    assert_eq!(gpu.resource_report().pending_operation_bytes, 4096 + 4);
    assert_eq!(read(&gpu, &large), [1.; 1024]);
    assert_eq!(wait(unread), [-7.]);
    assert_eq!(gpu.resource_report().pending_operation_bytes, 0);
    drop(large);
    assert_eq!(gpu.resource_report().scratch_bytes, scratch);
}

#[test]
#[ignore = "requires real native CUDA device"]
fn scratch_limit_rejects_the_bucket_but_not_an_exact_weight() {
    let budget = ResourceLimits {
        max_allocation_bytes: 300,
        max_total_bytes: 1024,
        max_pending_operations: 2,
    };
    let mut gpu = CudaBackend::new(80, budget).expect("device");
    let shape = Shape::new(&[65]).expect("shape");
    assert!(matches!(
        gpu.allocate_f32(shape),
        Err(ExecutorError::ResourceLimit(_))
    ));
    assert!(matches!(
        gpu.upload_f32(shape, &[1.0; 65]),
        Err(ExecutorError::ResourceLimit(_))
    ));
    assert_eq!(gpu.peak_accounted_bytes().expect("peak"), 0);
    let weight = gpu
        .upload_f32_classified(shape, &[1.0; 65], AllocationClass::Weight)
        .expect("unrounded weight");
    assert_eq!(gpu.resource_report().resident_weight_bytes, 260);
    assert_eq!(read(&gpu, &weight), [1.0; 65]);
    assert_eq!(gpu.peak_accounted_bytes().expect("peak"), 780);
}

#[test]
#[ignore = "requires real native CUDA device"]
fn scratch_reuse_and_eviction_charge_only_physical_storage() {
    let budget = ResourceLimits {
        max_allocation_bytes: 2048,
        max_total_bytes: 2048,
        max_pending_operations: 2,
    };
    let mut gpu = CudaBackend::new(81, budget).expect("device");
    let first = gpu
        .allocate_f32(Shape::new(&[65]).expect("shape"))
        .expect("first bucket");
    assert_eq!(first.descriptor().layout.byte_extent(), 260);
    assert_eq!(gpu.resource_report().scratch_bytes, 512);
    drop(first);
    assert_eq!(gpu.resource_report().scratch_bytes, 512);

    let shape = Shape::new(&[96]).expect("shape");
    let values = synth(96, 17);
    let reused = gpu.upload_f32(shape, &values).expect("same bucket");
    assert_eq!(gpu.resource_report().scratch_bytes, 512);
    assert_eq!(gpu.peak_accounted_bytes().expect("peak"), 512);
    let mut output = gpu.allocate_f32(shape).expect("destination");
    gpu.copy(&mut output, &reused).expect("copy");
    drop(reused);
    // The batch still owns both physical buffers. Neither can be evicted.
    assert_eq!(gpu.resource_report().scratch_bytes, 1024);
    assert!(matches!(
        gpu.allocate_f32_classified(Shape::new(&[300]).expect("shape"), AllocationClass::Weight),
        Err(ExecutorError::ResourceLimit(_))
    ));
    assert_eq!(read(&gpu, &output), values);
    assert_eq!(gpu.peak_accounted_bytes().expect("peak"), 1024 + 2 * 384);
    drop(output);
    assert_eq!(gpu.resource_report().scratch_bytes, 512);

    let weight = gpu
        .allocate_f32_classified(Shape::new(&[225]).expect("shape"), AllocationClass::Weight)
        .expect("weight");
    assert_eq!(
        gpu.resource_report().total_owned_bytes().expect("total"),
        900 + 512
    );
    // The logical 516 bytes fit with the pool; its 1024-byte bucket does not.
    let large = gpu
        .allocate_f32(Shape::new(&[129]).expect("shape"))
        .expect("evict idle bucket");
    let live = gpu.resource_report();
    assert_eq!(live.scratch_bytes, 1024);
    assert_eq!(live.total_owned_bytes().expect("total"), 1924);
    assert!(matches!(
        gpu.allocate_f32(Shape::new(&[1]).expect("shape")),
        Err(ExecutorError::ResourceLimit(_))
    ));
    assert_eq!(gpu.resource_report(), live);
    assert_eq!(gpu.peak_accounted_bytes().expect("peak"), 1924);
    drop(large);
    drop(weight);
    assert_eq!(gpu.resource_report().total_owned_bytes().expect("total"), 0);
}

#[test]
#[ignore = "requires real native CUDA device"]
fn readback_evicts_only_idle_scratch_and_releases_the_reservation() {
    let budget = ResourceLimits {
        max_allocation_bytes: 2048,
        max_total_bytes: 2048,
        max_pending_operations: 2,
    };
    let mut gpu = CudaBackend::new(82, budget).expect("device");
    let values = synth(160, 31);
    let source = gpu
        .upload_f32_classified(
            Shape::new(&[160]).expect("shape"),
            &values,
            AllocationClass::Weight,
        )
        .expect("source");
    let scratch = gpu
        .allocate_f32(Shape::new(&[65]).expect("shape"))
        .expect("scratch");
    assert!(matches!(
        gpu.read_f32_async(&source),
        Err(ExecutorError::ResourceLimit(_))
    ));
    drop(scratch);

    // Even evicting all 512 idle bytes would not make this readback fit.
    let guard = gpu
        .allocate_f32_classified(Shape::new(&[64]).expect("shape"), AllocationClass::Cache)
        .expect("cache");
    let before = gpu.resource_report();
    assert_eq!(before.scratch_bytes, 512);
    assert!(matches!(
        gpu.read_f32_async(&source),
        Err(ExecutorError::ResourceLimit(_))
    ));
    assert_eq!(gpu.resource_report(), before);
    drop(guard);

    let reader = gpu.read_f32_async(&source).expect("evict idle scratch");
    let reserved = gpu.resource_report();
    assert_eq!(reserved.scratch_bytes, 0);
    assert_eq!(reserved.pending_operation_bytes, 1280);
    assert_eq!(reserved.total_owned_bytes().expect("total"), 1920);
    assert_eq!(wait(reader), values);
    let drained = gpu.resource_report();
    assert_eq!(drained.pending_operations, 0);
    assert_eq!(drained.pending_operation_bytes, 0);
    assert_eq!(drained.total_owned_bytes().expect("total"), 640);
    assert_eq!(read(&gpu, &source), values);
    assert_eq!(gpu.resource_report(), drained);
    assert_eq!(gpu.peak_accounted_bytes().expect("peak"), 1920);
}

#[test]
#[ignore = "requires real native CUDA device"]
fn dense_ops_match_cpu() {
    // Dense linear, RMSNorm, add_row_rms_norm, add, multiply, swiglu, gather_rows, gather_columns,
    // copy, copy_rect_2d, argmax, argmax_masked.
    fn exec_dense<B: InferenceOps>(b: &mut B) -> Vec<f32> {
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
            .expect("out");
        b.linear(&mut out, &input, &weight).expect("linear");
        let mut result = read(b, &out);

        let norm = b
            .upload_f32(Shape::new(&[2]).expect("shape"), &[1.5, 0.5])
            .expect("norm");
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
            .expect("add_row_rms_norm");
        result.extend(read(b, &sum));
        result.extend(read(b, &fused));

        let mut act = b
            .allocate_f32(Shape::new(&[3, 2]).expect("shape"))
            .expect("act");
        b.swiglu(&mut act, &out, &normalized).expect("swiglu");
        result.extend(read(b, &act));
        b.multiply(&mut act, &out, &normalized).expect("mul");
        result.extend(read(b, &act));
        b.add(&mut act, &out, &normalized).expect("add");
        result.extend(read(b, &act));

        let mut gathered = b
            .allocate_f32(Shape::new(&[2, 5]).expect("shape"))
            .expect("gathered");
        b.gather_rows(&mut gathered, &input, TokenIds::Host(&[2, 0]))
            .expect("gather");
        result.extend(read(b, &gathered));

        let mut cols = b
            .allocate_f32(Shape::new(&[3, 3]).expect("shape"))
            .expect("cols");
        b.gather_columns(&mut cols, &input, &[4, 0, 4])
            .expect("columns");
        result.extend(read(b, &cols));

        let mut copied = b
            .allocate_f32(Shape::new(&[3, 3]).expect("shape"))
            .expect("copy");
        b.copy(&mut copied, &cols).expect("copy");
        b.copy_rect_2d(&mut copied, &input, RectCopy2d::new(1, 1, 0, 0, 2, 2))
            .expect("rect");
        result.extend(read(b, &copied));

        let mut max_out = b
            .allocate_f32(Shape::new(&[3]).expect("shape"))
            .expect("max");
        b.argmax(&mut max_out, &input).expect("argmax");
        result.extend(read(b, &max_out));
        b.argmax_masked(&mut max_out, &input, &[0b01011])
            .expect("argmax_masked");
        result.extend(read(b, &max_out));

        // Device token id gather with valid row indices into `out` (3 rows).
        let dev_ids = b
            .upload_f32(Shape::new(&[2]).expect("s"), &[2.0, 0.0])
            .expect("dev_ids");
        let mut dg2 = b
            .allocate_f32(Shape::new(&[2, 2]).expect("s"))
            .expect("dg2");
        b.gather_rows(&mut dg2, &out, TokenIds::Device(&dev_ids))
            .expect("dg2");
        result.extend(read(b, &dg2));
        result
    }

    let mut cpu = CpuBackend::new(1, limits());
    let mut gpu = cuda();
    close(&exec_dense(&mut cpu), &exec_dense(&mut gpu));
}

#[test]
#[ignore = "requires real native CUDA device"]
fn sandwich_norm_gate_and_media_ops_match_cpu() {
    fn exec_media<B: InferenceOps>(b: &mut B) -> Vec<f32> {
        let mut out = Vec::new();
        let shape = Shape::new(&[5, 67]).expect("shape");
        let w_shape = Shape::new(&[67]).expect("w");
        let res = b.upload_f32(shape, &synth(5 * 67, 11)).expect("res");
        let inp = b.upload_f32(shape, &synth(5 * 67, 13)).expect("inp");
        let w = b.upload_f32(w_shape, &synth(67, 17)).expect("w");
        let bias = b.upload_f32(w_shape, &synth(67, 19)).expect("bias");
        let mut dst = b.allocate_f32(shape).expect("dst");

        b.rms_norm_add(&mut dst, &res, &inp, &w, 1e-5)
            .expect("rms_norm_add");
        out.extend(read(b, &dst));

        b.layer_norm(&mut dst, &inp, &w, &bias, 1e-5)
            .expect("layer_norm");
        out.extend(read(b, &dst));

        b.add_bias(&mut dst, &inp, &bias).expect("add_bias");
        out.extend(read(b, &dst));

        b.gelu(&mut dst, &inp).expect("gelu");
        out.extend(read(b, &dst));

        b.silu(&mut dst, &inp).expect("silu");
        out.extend(read(b, &dst));

        // Sigmoid per-head gate (Q=16, D=128).
        let heads = PackedHeadSpec::new(16, 128).expect("heads");
        let gate_in_s = Shape::new(&[3, 16 * 128]).expect("s");
        let gate_s = Shape::new(&[3, 16]).expect("gs");
        let gate_in = b
            .upload_f32(gate_in_s, &synth(3 * 16 * 128, 23))
            .expect("gi");
        let gate = b.upload_f32(gate_s, &synth(3 * 16, 29)).expect("g");
        let mut gated = b.allocate_f32(gate_in_s).expect("gated");
        b.sigmoid_gate_heads(&mut gated, &gate_in, &gate, heads)
            .expect("sigmoid_gate_heads");
        out.extend(read(b, &gated));

        // Conv2d 3x3 stride-2: standard + SiLU (audio stem conv_in shape scaled down)
        // and depthwise without SiLU (conv_mid shape scaled down).
        for spec in [
            Conv2dStride2Spec::new(1, 8, 9, 13, false, true).expect("std"),
            Conv2dStride2Spec::new(8, 8, 5, 7, true, false).expect("dw"),
            Conv2dStride2Spec::new(3, 5, 8, 8, false, false).expect("even"),
        ] {
            let ci_n = usize::try_from(spec.input_shape().expect("s").element_count().expect("n"))
                .expect("usize");
            let cw_n = usize::try_from(spec.weight_shape().expect("s").element_count().expect("n"))
                .expect("usize");
            let ci = b
                .upload_f32(spec.input_shape().expect("s"), &synth(ci_n, 31))
                .expect("ci");
            let cw = b
                .upload_f32(spec.weight_shape().expect("s"), &synth(cw_n, 37))
                .expect("cw");
            let cb = b
                .upload_f32(
                    Shape::new(&[u64::from(spec.out_channels())]).expect("s"),
                    &synth(spec.out_channels() as usize, 41),
                )
                .expect("cb");
            let mut co = b.allocate_f32(spec.output_shape().expect("s")).expect("co");
            b.conv2d_3x3_stride2(&mut co, &ci, &cw, &cb, spec)
                .expect("conv2d");
            out.extend(read(b, &co));
        }

        out
    }

    let mut cpu = CpuBackend::new(2, limits());
    let mut gpu = cuda();
    close(&exec_media(&mut cpu), &exec_media(&mut gpu));
}

#[test]
#[ignore = "requires real native CUDA device"]
fn prefix_rotary_non_flash_attention_matches_cpu() {
    fn run<B: InferenceOps>(backend: &mut B, values: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let spec = GqaSpec::new(2, 1, 10).expect("heads");
        let rope = RotarySpec::new_partial(spec.query_heads(), 97.0, 6).expect("prefix");
        let shape = Shape::new(&[2, 20]).expect("query");
        let kv = Shape::new(&[2, 10]).expect("kv");
        let input = backend.upload_f32(shape, values).expect("input");
        let mut query = backend.allocate_f32(shape).expect("query");
        backend
            .prefix_rotary(&mut query, &input, &[7, 8193], rope)
            .expect("prefix rotary");
        let key = backend.upload_f32(kv, &synth(20, 23)).expect("key");
        let value = backend.upload_f32(kv, &synth(20, 37)).expect("value");
        let mut keys = backend.allocate_f32(kv).expect("keys");
        let mut cached = backend.allocate_f32(kv).expect("values");
        let mut out = backend.allocate_f32(shape).expect("out");
        let mut len = 0;
        backend
            .causal_gqa(
                &mut out,
                &query,
                &key,
                &value,
                &mut keys,
                &mut cached,
                &mut len,
                spec,
            )
            .expect("attention");
        (read(backend, &query), read(backend, &out))
    }

    let mut input = synth(40, 13);
    input[6] = -0.0;
    let mut gpu = cuda();
    let (expected, attention) = run(&mut CpuBackend::new(3, limits()), &input);
    let (actual, output) = run(&mut gpu, &input);
    close(&expected, &actual);
    close(&attention, &output);
    for (i, value) in actual.iter().enumerate() {
        if i % 10 >= 6 {
            assert_eq!(value.to_bits(), input[i].to_bits());
        }
    }
    let counts = gpu.dispatch_counts();
    assert_eq!(counts.get("prefix_rotary"), Some(&1));
    assert_eq!(counts.get("attention"), Some(&1));
}

#[test]
#[ignore = "requires real native CUDA device"]
fn partial_rope_and_sliding_window_gqa_across_head_dimensions() {
    let mut cpu = CpuBackend::new(3, limits());
    let mut gpu = cuda();

    // Test D in {32, 64, 96, 128} with full & 0.5 partial RoPE, and W in {30, 32, 256}.
    for (q_heads, kv_heads, head_dim, rotary_dim, window, prefill) in [
        (8_u32, 4_u32, 32_u32, 32_u32, Some(30_u32), 12_usize),
        (8, 2, 64, 32, Some(30), 34),
        (8, 4, 96, 96, Some(32), 36),
        (16, 4, 128, 64, None, 10),
        (16, 4, 128, 128, Some(256), 10),
    ] {
        let q_spec = PackedHeadSpec::new(q_heads, head_dim).expect("qs");
        let kv_spec = PackedHeadSpec::new(kv_heads, head_dim).expect("kvs");
        let rope = RotarySpec::new_partial(q_spec, 1_000_000.0, rotary_dim).expect("rope");
        let gqa_base = GqaSpec::new(q_heads, kv_heads, head_dim).expect("gqa");
        let gqa = match window {
            Some(w) => gqa_base.with_window(w).expect("w"),
            None => gqa_base,
        };

        let q_w = (q_heads * head_dim) as usize;
        let kv_w = (kv_heads * head_dim) as usize;
        let q_vals = synth(prefill * q_w, 43);
        let k_vals = synth(prefill * kv_w, 47);
        let v_vals = synth(prefill * kv_w, 53);
        let qw_vals = synth(head_dim as usize, 59);
        let kw_vals = synth(head_dim as usize, 61);
        let q_dec = synth(q_w, 67);
        let k_dec = synth(kv_w, 71);
        let v_dec = synth(kv_w, 73);
        let positions: Vec<u64> = (0..prefill as u64).map(|t| t * 3 + 1).collect();

        let q_s = Shape::new(&[prefill as u64, q_w as u64]).expect("qs");
        let kv_s = Shape::new(&[prefill as u64, kv_w as u64]).expect("kvs");
        let qd_s = Shape::new(&[1, q_w as u64]).expect("qds");
        let kvd_s = Shape::new(&[1, kv_w as u64]).expect("kvds");
        let w_s = Shape::new(&[u64::from(head_dim)]).expect("ws");
        let cap_s = Shape::new(&[(prefill + 4) as u64, kv_w as u64]).expect("cap");

        macro_rules! run_case {
            ($b:expr) => {{
                let q = $b.upload_f32(q_s, &q_vals).expect("q");
                let k = $b.upload_f32(kv_s, &k_vals).expect("k");
                let v = $b.upload_f32(kv_s, &v_vals).expect("v");
                let qw = $b.upload_f32(w_s, &qw_vals).expect("qw");
                let kw = $b.upload_f32(w_s, &kw_vals).expect("kw");
                let mut q_rot = $b.allocate_f32(q_s).expect("qr");
                $b.split_half_rotary(&mut q_rot, &q, &positions, rope)
                    .expect("rotary");
                let mut qo = $b.allocate_f32(q_s).expect("qo");
                let mut ko = $b.allocate_f32(kv_s).expect("ko");
                $b.qk_norm_rope(
                    &mut qo, &mut ko, &q, &k, &qw, &kw, &positions, rope, kv_spec, 1e-5,
                )
                .expect("qk_norm_rope");

                let mut kc = $b.allocate_f32(cap_s).expect("kc");
                let mut vc = $b.allocate_f32(cap_s).expect("vc");
                let mut len = 0_u64;
                let mut out_p = $b.allocate_f32(q_s).expect("op");
                $b.causal_gqa(&mut out_p, &qo, &ko, &v, &mut kc, &mut vc, &mut len, gqa)
                    .expect("prefill");
                let qd = $b.upload_f32(qd_s, &q_dec).expect("qd");
                let kd = $b.upload_f32(kvd_s, &k_dec).expect("kd");
                let vd = $b.upload_f32(kvd_s, &v_dec).expect("vd");
                let mut out_d = $b.allocate_f32(qd_s).expect("od");
                $b.causal_gqa(&mut out_d, &qd, &kd, &vd, &mut kc, &mut vc, &mut len, gqa)
                    .expect("decode");
                (
                    read($b, &q_rot),
                    read($b, &qo),
                    read($b, &ko),
                    read($b, &out_p),
                    read($b, &out_d),
                )
            }};
        }

        let (cr, cqo, cko, cop, cod) = run_case!(&mut cpu);
        let (gr, gqo, gko, gop, god) = run_case!(&mut gpu);
        close(&cr, &gr);
        close(&cqo, &gqo);
        close(&cko, &gko);
        close(&cop, &gop);
        close(&cod, &god);
    }
}

#[test]
#[ignore = "requires real native CUDA device"]
fn segmented_windows_match_independent_means_on_scalar_and_flash_paths() {
    let mut gpu = cuda();
    let segments = EncoderSegments::new(vec![3, 3, 3, 3, 4, 4, 4, 0]).expect("segments");
    let values = [2.0, 4.0, 12.0, 20.0, 30.0, 60.0, 120.0, f32::NAN];
    let full = [9.5, 9.5, 9.5, 9.5, 70.0, 70.0, 70.0, 0.0];
    for (dim, kernel) in [
        (3_u32, "attention"),
        (32, "attention_flash_warp"),
        (160, "attention_flash_warp"),
    ] {
        let width = dim as usize;
        let query_shape = Shape::new(&[8, 2 * u64::from(dim)]).expect("query shape");
        let kv_shape = Shape::new(&[8, u64::from(dim)]).expect("KV shape");
        let query = gpu.allocate_f32(query_shape).expect("zero query");
        let mut keys = vec![0.0; 8 * width];
        keys[7 * width..].fill(f32::NAN);
        let key = gpu.upload_f32(kv_shape, &keys).expect("key");
        let rows: Vec<_> = values
            .iter()
            .flat_map(|&v| std::iter::repeat_n(v, width))
            .collect();
        let value = gpu.upload_f32(kv_shape, &rows).expect("value");
        let mut output = gpu.allocate_f32(query_shape).expect("output");
        let base = GqaSpec::new(2, 1, dim).expect("GQA");
        gpu.reset_dispatch_counts();
        for (window, expected) in [
            (Some(1), [2.0, 4.0, 12.0, 20.0, 30.0, 60.0, 120.0, 0.0]),
            (Some(2), [3.0, 6.0, 12.0, 16.0, 45.0, 70.0, 90.0, 0.0]),
            (Some(3), [6.0, 9.5, 9.5, 12.0, 70.0, 70.0, 70.0, 0.0]),
            (Some(u32::MAX), full),
            (None, full),
        ] {
            let spec = window.map_or(base, |w| base.with_window(w).expect("window"));
            gpu.bidirectional_gqa(&mut output, &query, &key, &value, &segments, spec)
                .expect("segmented attention");
            let actual = read(&gpu, &output);
            for (row, mean) in actual.chunks_exact(2 * width).zip(expected) {
                for value in row {
                    close(std::slice::from_ref(&mean), std::slice::from_ref(value));
                }
            }
        }
        assert_eq!(gpu.dispatch_counts().get(kernel), Some(&5));
    }
}

#[test]
#[ignore = "requires real native CUDA device"]
fn short_conv_and_encoder_ops_match_cpu() {
    let mut cpu = CpuBackend::new(4, limits());
    let mut gpu = cuda();

    for (hidden, width) in [(64_u32, 3_u32), (128, 7)] {
        let spec = GatedShortConvSpec::new(hidden, width).expect("spec");
        let pre_s = Shape::new(&[5, u64::from(hidden) * 3]).expect("ps");
        let dec_s = Shape::new(&[1, u64::from(hidden) * 3]).expect("ds");
        let ker_s = Shape::new(&[u64::from(hidden), u64::from(width)]).expect("ks");
        let hist_s = Shape::new(&[u64::from(width - 1), u64::from(hidden)]).expect("hs");
        let pre_v = synth(5 * hidden as usize * 3, 79);
        let dec_v = synth(hidden as usize * 3, 83);
        let ker_v = synth(hidden as usize * width as usize, 89);

        macro_rules! run_conv {
            ($b:expr) => {{
                let p = $b.upload_f32(pre_s, &pre_v).expect("p");
                let d = $b.upload_f32(dec_s, &dec_v).expect("d");
                let k = $b.upload_f32(ker_s, &ker_v).expect("k");
                let mut h = $b.allocate_f32(hist_s).expect("h");
                let mut op = $b
                    .allocate_f32(Shape::new(&[5, u64::from(hidden)]).expect("s"))
                    .expect("op");
                let mut od = $b
                    .allocate_f32(Shape::new(&[1, u64::from(hidden)]).expect("s"))
                    .expect("od");
                $b.gated_short_convolution(&mut op, &p, &k, &mut h, spec)
                    .expect("pre");
                $b.gated_short_convolution(&mut od, &d, &k, &mut h, spec)
                    .expect("dec");
                (read($b, &op), read($b, &od), read($b, &h))
            }};
        }

        let (cop, cod, ch) = run_conv!(&mut cpu);
        let (gop, god, gh) = run_conv!(&mut gpu);
        close(&cop, &gop);
        close(&cod, &god);
        close(&ch, &gh);
    }

    // Complete encoder branches with multiple segments and padding.
    let segs = EncoderSegments::new(vec![1, 1, 1, 0, 2, 2]).expect("segs");
    let gqa = GqaSpec::new(4, 2, 32).expect("gqa");
    let conv = GatedShortConvSpec::new(64, 5).expect("conv");
    let q_v = synth(6 * 128, 97);
    let k_v = synth(6 * 64, 101);
    let v_v = synth(6 * 64, 103);
    let proj_v = synth(6 * 192, 107);
    let ker_v = synth(64 * 5, 109);

    macro_rules! run_enc {
        ($b:expr) => {{
            let q = $b
                .upload_f32(Shape::new(&[6, 128]).expect("s"), &q_v)
                .expect("q");
            let k = $b
                .upload_f32(Shape::new(&[6, 64]).expect("s"), &k_v)
                .expect("k");
            let v = $b
                .upload_f32(Shape::new(&[6, 64]).expect("s"), &v_v)
                .expect("v");
            let mut ao = $b
                .allocate_f32(Shape::new(&[6, 128]).expect("s"))
                .expect("ao");
            $b.bidirectional_gqa(&mut ao, &q, &k, &v, &segs, gqa)
                .expect("bidir");
            let proj = $b
                .upload_f32(Shape::new(&[6, 192]).expect("s"), &proj_v)
                .expect("proj");
            let ker = $b
                .upload_f32(Shape::new(&[64, 5]).expect("s"), &ker_v)
                .expect("ker");
            let mut co = $b
                .allocate_f32(Shape::new(&[6, 64]).expect("s"))
                .expect("co");
            $b.centered_gated_convolution(&mut co, &proj, &ker, &segs, conv)
                .expect("centered");
            let params = $b
                .upload_f32(Shape::new(&[5, 64]).expect("params"), &[0.5; 320])
                .expect("params");
            let mut gated = $b
                .allocate_f32(Shape::new(&[6, 64]).expect("shape"))
                .expect("gated");
            $b.centered_glu_convolution(&mut gated, &q, &ker, &params, &segs, 1e-5)
                .expect("GLU");
            let mut sum = $b
                .allocate_f32(Shape::new(&[6, 64]).expect("shape"))
                .expect("sum");
            $b.scaled_add(&mut sum, &co, &gated, 0.5).expect("residual");
            let shape = Shape::new(&[2, 128]).expect("short query");
            let query = $b.upload_f32(shape, &q_v[..256]).expect("query");
            let mut cross = $b.allocate_f32(shape).expect("cross output");
            $b.cross_gqa(&mut cross, &query, &k, &sum, gqa)
                .expect("cross");
            [
                read($b, &ao),
                read($b, &co),
                read($b, &gated),
                read($b, &sum),
                read($b, &cross),
            ]
        }};
    }

    assert_eq!(cpu.cross_gqa_workspace(2, 6, gqa).expect("staging"), 262);
    assert_eq!(gpu.cross_gqa_workspace(2, 6, gqa).expect("online"), 0);
    let scalar = GqaSpec::new(4, 2, 4).expect("scalar GQA");
    assert_eq!(gpu.cross_gqa_workspace(2, 6, scalar).expect("scores"), 48);
    assert!(gpu.cross_gqa_workspace(65_536, 6, gqa).is_err());
    let expected = run_enc!(&mut cpu);
    let actual = run_enc!(&mut gpu);
    assert_eq!(&expected[2][192..256], &[0.0; 64]);
    for (cpu, gpu) in expected.iter().zip(actual) {
        close(cpu, &gpu);
    }
}

#[test]
#[ignore = "requires real native CUDA device"]
fn packed_formats_and_all_nine_mixed_pairs_match_cpu() {
    let mut cpu = CpuBackend::new(5, limits());
    let mut gpu = cuda();

    let tokens = 3_u64;
    let rows = 17_u64;
    let width = 256_u64;
    let groups = width / 128;

    let inp_v = synth((tokens * width) as usize, 113);
    let up_v = synth((tokens * width) as usize, 127);
    let scales_a_v = synth((rows * groups) as usize, 131);
    let scales_b_v = synth((rows * groups) as usize, 137);

    // Format byte widths: Ternary (width/4), NF4 (width/2), INT8 (width; 0x80/-128 is reserved).
    let int8_bytes: Vec<u8> = synth_bytes((rows * width) as usize, 151)
        .into_iter()
        .map(|b| if b == 0x80 { 0x7f } else { b })
        .collect();
    let formats = [
        (width / 4, synth_bytes((rows * (width / 4)) as usize, 139)),
        (width / 2, synth_bytes((rows * (width / 2)) as usize, 149)),
        (width, int8_bytes),
    ];

    for (idx_a, (bw_a, codes_a_v)) in formats.iter().enumerate() {
        // Test packed_gather_rows, packed_linear, packed_swiglu_linear for each format.
        macro_rules! run_single {
            ($b:expr) => {{
                let inp = $b
                    .upload_f32(Shape::new(&[tokens, width]).expect("s"), &inp_v)
                    .expect("inp");
                let up = $b
                    .upload_f32(Shape::new(&[tokens, width]).expect("s"), &up_v)
                    .expect("up");
                let ca = $b
                    .upload_u8_classified(
                        Shape::new(&[rows, *bw_a]).expect("s"),
                        codes_a_v,
                        AllocationClass::Weight,
                    )
                    .expect("ca");
                let sa = $b
                    .upload_f32_classified(
                        Shape::new(&[rows, groups]).expect("s"),
                        &scales_a_v,
                        AllocationClass::Weight,
                    )
                    .expect("sa");
                let mut g = $b
                    .allocate_f32(Shape::new(&[2, width]).expect("s"))
                    .expect("g");
                $b.packed_gather_rows(&mut g, &ca, &sa, TokenIds::Host(&[16, 3]))
                    .expect("pg");
                let mut lin = $b
                    .allocate_f32(Shape::new(&[tokens, rows]).expect("s"))
                    .expect("lin");
                $b.packed_linear(&mut lin, &inp, &ca, &sa).expect("pl");
                let mut swi = $b
                    .allocate_f32(Shape::new(&[tokens, rows]).expect("s"))
                    .expect("swi");
                $b.packed_swiglu_linear(&mut swi, &inp, &up, &ca, &sa)
                    .expect("psl");
                (read($b, &g), read($b, &lin), read($b, &swi))
            }};
        }
        let (cg, cl, cs) = run_single!(&mut cpu);
        let (gg, gl, gs) = run_single!(&mut gpu);
        close(&cg, &gg);
        close(&cl, &gl);
        close(&cs, &gs);

        for (idx_b, (bw_b, codes_b_v)) in formats.iter().enumerate() {
            let _ = (idx_a, idx_b);
            // Reference CPU computes independent packed_linear + swiglu so all 9 mixed format pairs are verified.
            let c_inp = cpu
                .upload_f32(Shape::new(&[tokens, width]).expect("s"), &inp_v)
                .expect("inp");
            let c_ca = cpu
                .upload_u8_classified(
                    Shape::new(&[rows, *bw_a]).expect("s"),
                    codes_a_v,
                    AllocationClass::Weight,
                )
                .expect("ca");
            let c_sa = cpu
                .upload_f32_classified(
                    Shape::new(&[rows, groups]).expect("s"),
                    &scales_a_v,
                    AllocationClass::Weight,
                )
                .expect("sa");
            let c_cb = cpu
                .upload_u8_classified(
                    Shape::new(&[rows, *bw_b]).expect("s"),
                    codes_b_v,
                    AllocationClass::Weight,
                )
                .expect("cb");
            let c_sb = cpu
                .upload_f32_classified(
                    Shape::new(&[rows, groups]).expect("s"),
                    &scales_b_v,
                    AllocationClass::Weight,
                )
                .expect("sb");
            let mut c_oa = cpu
                .allocate_f32(Shape::new(&[tokens, rows]).expect("s"))
                .expect("oa");
            let mut c_ob = cpu
                .allocate_f32(Shape::new(&[tokens, rows]).expect("s"))
                .expect("ob");
            cpu.packed_linear(&mut c_oa, &c_inp, &c_ca, &c_sa)
                .expect("cpu a");
            cpu.packed_linear(&mut c_ob, &c_inp, &c_cb, &c_sb)
                .expect("cpu b");
            let mut c_osp = cpu
                .allocate_f32(Shape::new(&[tokens, rows]).expect("s"))
                .expect("osp");
            cpu.swiglu(&mut c_osp, &c_oa, &c_ob).expect("cpu swiglu");

            let g_inp = gpu
                .upload_f32(Shape::new(&[tokens, width]).expect("s"), &inp_v)
                .expect("inp");
            let g_ca = gpu
                .upload_u8_classified(
                    Shape::new(&[rows, *bw_a]).expect("s"),
                    codes_a_v,
                    AllocationClass::Weight,
                )
                .expect("ca");
            let g_sa = gpu
                .upload_f32_classified(
                    Shape::new(&[rows, groups]).expect("s"),
                    &scales_a_v,
                    AllocationClass::Weight,
                )
                .expect("sa");
            let g_cb = gpu
                .upload_u8_classified(
                    Shape::new(&[rows, *bw_b]).expect("s"),
                    codes_b_v,
                    AllocationClass::Weight,
                )
                .expect("cb");
            let g_sb = gpu
                .upload_f32_classified(
                    Shape::new(&[rows, groups]).expect("s"),
                    &scales_b_v,
                    AllocationClass::Weight,
                )
                .expect("sb");
            let mut g_oa = gpu
                .allocate_f32(Shape::new(&[tokens, rows]).expect("s"))
                .expect("oa");
            let mut g_ob = gpu
                .allocate_f32(Shape::new(&[tokens, rows]).expect("s"))
                .expect("ob");
            gpu.packed_linear_pair(&mut g_oa, &mut g_ob, &g_inp, &g_ca, &g_sa, &g_cb, &g_sb)
                .expect("gpu pair");
            let mut g_osp = gpu
                .allocate_f32(Shape::new(&[tokens, rows]).expect("s"))
                .expect("osp");
            gpu.packed_swiglu_pair(&mut g_osp, &g_inp, &g_ca, &g_sa, &g_cb, &g_sb)
                .expect("gpu swiglu_pair");

            close(&read(&cpu, &c_oa), &read(&gpu, &g_oa));
            close(&read(&cpu, &c_ob), &read(&gpu, &g_ob));
            close(&read(&cpu, &c_osp), &read(&gpu, &g_osp));
        }
    }
}

#[test]
#[ignore = "requires real native CUDA device"]
fn nan_mask_oob_limits_generation_and_fence_retirement() {
    let mut gpu = cuda();
    // NaN poisoning on argmax & unmasked vs masked skip.
    let logits = gpu
        .upload_f32(
            Shape::new(&[2, 4]).expect("s"),
            &[1.0, f32::NAN, 5.0, 2.0, -1.0, f32::INFINITY, 3.0, 2.0],
        )
        .expect("logits");
    let mut out = gpu.allocate_f32(Shape::new(&[2]).expect("s")).expect("out");
    gpu.argmax(&mut out, &logits).expect("argmax");
    let unmasked = read(&gpu, &out);
    assert!(unmasked[0].is_nan() && unmasked[1].is_nan());
    // Mask out index 1 (where NaN/Inf sit) -> index 2 wins both rows!
    gpu.argmax_masked(&mut out, &logits, &[0b1101])
        .expect("masked");
    assert_eq!(read(&gpu, &out), vec![2.0, 2.0]);
    // Empty mask -> NaN.
    gpu.argmax_masked(&mut out, &logits, &[0])
        .expect("empty mask");
    let empty = read(&gpu, &out);
    assert!(empty[0].is_nan() && empty[1].is_nan());

    // OOB gather rejected.
    let mut g_out = gpu
        .allocate_f32(Shape::new(&[1, 4]).expect("s"))
        .expect("go");
    assert!(matches!(
        gpu.gather_rows(&mut g_out, &logits, TokenIds::Host(&[2])),
        Err(ExecutorError::OutOfBounds(_))
    ));

    // Stale generation rejected.
    let buf = gpu
        .upload_f32(Shape::new(&[4]).expect("s"), &[1.0, 2.0, 3.0, 4.0])
        .expect("buf");
    gpu.advance_generation().expect("gen");
    assert!(matches!(
        gpu.read_f32_async(&buf),
        Err(ExecutorError::StaleBuffer)
    ));
    drop(buf);

    // Wrong backend rejected.
    let mut other = CudaBackend::new(78, limits()).expect("other");
    let other_buf = other
        .upload_f32(Shape::new(&[4]).expect("s"), &[1.0; 4])
        .expect("ob");
    assert!(matches!(
        gpu.read_f32_async(&other_buf),
        Err(ExecutorError::WrongBackend)
    ));

    // Fence retirement works and drains cleanly.
    let retained = gpu
        .upload_f32_classified(
            Shape::new(&[4]).expect("s"),
            &[1.0; 4],
            AllocationClass::Weight,
        )
        .expect("ret");
    let fence = gpu.fence().expect("fence");
    assert!(
        gpu.fence_retirement().retire(fence, vec![retained]).is_ok(),
        "retire"
    );
    let start = Instant::now();
    while gpu.fence_retirement().has_unresolved() {
        gpu.poll_retired_fences().expect("poll");
        assert!(start.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(1));
    }

    // Resource limits enforced.
    let tight = ResourceLimits {
        max_allocation_bytes: 64,
        max_total_bytes: 128,
        max_pending_operations: 4,
    };
    let mut small = CudaBackend::new(79, tight).expect("small");
    assert!(matches!(
        small.allocate_f32(Shape::new(&[64]).expect("s")),
        Err(ExecutorError::ResourceLimit(_))
    ));
}

#[test]
#[ignore = "requires real native CUDA device"]
fn splitk_flash_decoding_and_large_vocab_argmax_match_cpu() {
    let mut cpu = CpuBackend::new(6, limits());
    let mut gpu = cuda();

    // 1. T=1 long-context Split-K FlashDecoding (visible >= 256) for all flash widths
    //    both full causal (visible=300) and sliding-window (W=256, visible=300 -> start=44, effective=256).
    for (q_heads, kv_heads, head_dim, window) in [
        (8_u32, 4_u32, 32_u32, None),
        (8, 2, 64, Some(256_u32)),
        (8, 4, 96, None),
        (16, 4, 128, Some(256)),
        (3, 3, 160, None),
    ] {
        let base = GqaSpec::new(q_heads, kv_heads, head_dim).expect("gqa");
        let spec = match window {
            Some(w) => base.with_window(w).expect("w"),
            None => base,
        };
        let prefill = 299_usize;
        let q_w = (q_heads * head_dim) as usize;
        let kv_w = (kv_heads * head_dim) as usize;
        let k_hist = synth(prefill * kv_w, 163);
        let v_hist = synth(prefill * kv_w, 167);
        let q_dec = synth(q_w, 173);
        let k_dec = synth(kv_w, 179);
        let v_dec = synth(kv_w, 181);

        let cap_s = Shape::new(&[320, kv_w as u64]).expect("cap");
        let hist_s = Shape::new(&[prefill as u64, kv_w as u64]).expect("hist");
        let qd_s = Shape::new(&[1, q_w as u64]).expect("qd");
        let kvd_s = Shape::new(&[1, kv_w as u64]).expect("kvd");

        // CPU
        let mut c_kc = cpu.allocate_f32(cap_s).expect("c_kc");
        let mut c_vc = cpu.allocate_f32(cap_s).expect("c_vc");
        let c_kh = cpu.upload_f32(hist_s, &k_hist).expect("ckh");
        let c_vh = cpu.upload_f32(hist_s, &v_hist).expect("cvh");
        cpu.copy_rect_2d(
            &mut c_kc,
            &c_kh,
            RectCopy2d::new(0, 0, 0, 0, prefill as u64, kv_w as u64),
        )
        .expect("cp_k");
        cpu.copy_rect_2d(
            &mut c_vc,
            &c_vh,
            RectCopy2d::new(0, 0, 0, 0, prefill as u64, kv_w as u64),
        )
        .expect("cp_v");
        let c_q = cpu.upload_f32(qd_s, &q_dec).expect("cq");
        let c_k = cpu.upload_f32(kvd_s, &k_dec).expect("ck");
        let c_v = cpu.upload_f32(kvd_s, &v_dec).expect("cv");
        let mut c_out = cpu.allocate_f32(qd_s).expect("co");
        let mut c_len = prefill as u64;
        cpu.causal_gqa(
            &mut c_out, &c_q, &c_k, &c_v, &mut c_kc, &mut c_vc, &mut c_len, spec,
        )
        .expect("cpu splitk");

        // CUDA
        gpu.reset_dispatch_counts();
        let mut g_kc = gpu.allocate_f32(cap_s).expect("g_kc");
        let mut g_vc = gpu.allocate_f32(cap_s).expect("g_vc");
        let g_kh = gpu.upload_f32(hist_s, &k_hist).expect("gkh");
        let g_vh = gpu.upload_f32(hist_s, &v_hist).expect("gvh");
        gpu.copy_rect_2d(
            &mut g_kc,
            &g_kh,
            RectCopy2d::new(0, 0, 0, 0, prefill as u64, kv_w as u64),
        )
        .expect("gcp_k");
        gpu.copy_rect_2d(
            &mut g_vc,
            &g_vh,
            RectCopy2d::new(0, 0, 0, 0, prefill as u64, kv_w as u64),
        )
        .expect("gcp_v");
        let g_q = gpu.upload_f32(qd_s, &q_dec).expect("gq");
        let g_k = gpu.upload_f32(kvd_s, &k_dec).expect("gk");
        let g_v = gpu.upload_f32(kvd_s, &v_dec).expect("gv");
        let mut g_out = gpu.allocate_f32(qd_s).expect("go");
        let mut g_len = prefill as u64;
        gpu.causal_gqa(
            &mut g_out, &g_q, &g_k, &g_v, &mut g_kc, &mut g_vc, &mut g_len, spec,
        )
        .expect("gpu splitk");

        assert_eq!(
            gpu.dispatch_counts().get("attention_flash_splitk"),
            Some(&1)
        );
        assert_eq!(
            gpu.dispatch_counts().get("attention_flash_reduce"),
            Some(&1)
        );
        close(&read(&cpu, &c_out), &read(&gpu, &g_out));
    }

    // 2. Large-vocab argmax: medium (512 -> argmax_rows_warp) and V=128000 (two-pass argmax_blocks_warp + argmax_final_warp)
    //    testing ties (including -0.0 == +0.0), masked-out NaN/Inf isolation, and empty mask -> NaN.
    for width in [512_usize, 128_000_usize] {
        let mut row0 = vec![-10.0_f32; width];
        let mut row1 = vec![-5.0_f32; width];
        let mut row2 = vec![-1.0_f32; width];
        // Row 0: exact tie at indices 123 and width-7 -> must pick lowest index 123.
        row0[123] = 4.25;
        row0[width - 7] = 4.25;
        // Row 1: masked-out NaN at index 5 and +Inf at index width-1; valid max at index 300.
        row1[5] = f32::NAN;
        row1[width - 1] = f32::INFINITY;
        row1[300] = 9.5;
        // Row 2: negative-zero vs positive-zero tie at indices 10 and 20 -> must pick 10.
        row2[10] = -0.0;
        row2[20] = 0.0;

        let mut data = Vec::with_capacity(3 * width);
        data.extend_from_slice(&row0);
        data.extend_from_slice(&row1);
        data.extend_from_slice(&row2);

        let shape = Shape::new(&[3, width as u64]).expect("s");
        let out_s = Shape::new(&[3]).expect("os");

        // Mask allowing everything except indices 5 and width-1.
        let mut mask = vec![u64::MAX; width.div_ceil(64)];
        mask[0] &= !(1_u64 << 5);
        let last = width - 1;
        mask[last / 64] &= !(1_u64 << (last % 64));

        // Finite CPU reference (replace masked-out NaN/Inf with finite sentinel for CPU upload).
        let mut cpu_data = data.clone();
        cpu_data[width + 5] = 999.0;
        cpu_data[width + last] = 999.0;
        let c_in = cpu.upload_f32(shape, &cpu_data).expect("cin");
        let mut c_out = cpu.allocate_f32(out_s).expect("cout");
        cpu.argmax_masked(&mut c_out, &c_in, &mask).expect("cmask");

        gpu.reset_dispatch_counts();
        let g_in = gpu.upload_f32(shape, &data).expect("gin");
        let mut g_out = gpu.allocate_f32(out_s).expect("gout");
        gpu.argmax_masked(&mut g_out, &g_in, &mask).expect("gmask");

        if width >= 4096 {
            assert_eq!(gpu.dispatch_counts().get("argmax_blocks_warp"), Some(&1));
            assert_eq!(gpu.dispatch_counts().get("argmax_final_warp"), Some(&1));
        } else {
            assert_eq!(gpu.dispatch_counts().get("argmax_rows_warp"), Some(&1));
        }
        assert_eq!(read(&cpu, &c_out), vec![123.0, 300.0, 10.0]);
        assert_eq!(read(&gpu, &g_out), vec![123.0, 300.0, 10.0]);

        // Unmasked: row 1 MUST poison to NaN!
        gpu.argmax(&mut g_out, &g_in).expect("gunmasked");
        let unmasked = read(&gpu, &g_out);
        assert_eq!(unmasked[0], 123.0);
        assert!(unmasked[1].is_nan());
        assert_eq!(unmasked[2], 10.0);

        // Empty mask: all rows -> NaN.
        let zero_mask = vec![0_u64; width.div_ceil(64)];
        gpu.argmax_masked(&mut g_out, &g_in, &zero_mask)
            .expect("gempty");
        let empty = read(&gpu, &g_out);
        assert!(empty.iter().all(|v| v.is_nan()));
    }
}

#[test]
#[ignore = "requires real native CUDA device"]
fn fused_norms_vec4_ops_short_conv_and_tiled_conv2d_match_cpu() {
    let mut cpu = CpuBackend::new(7, limits());
    let mut gpu = cuda();

    // Test warp-fused norms & vec4 ops across widths 768, 1024, 2048, and 2560 (>2048 fallback loop).
    for width in [768_u64, 1024, 2048, 2560] {
        let rows = 3_u64;
        let shape = Shape::new(&[rows, width]).expect("s");
        let w_s = Shape::new(&[width]).expect("ws");
        let n = (rows * width) as usize;
        let a_v = synth(n, 191 + width);
        let b_v = synth(n, 193 + width);
        let w_v = synth(width as usize, 197 + width);
        let bias_v = synth(width as usize, 199 + width);

        let ca = cpu.upload_f32(shape, &a_v).expect("ca");
        let cb = cpu.upload_f32(shape, &b_v).expect("cb");
        let cw = cpu.upload_f32(w_s, &w_v).expect("cw");
        let cbias = cpu.upload_f32(w_s, &bias_v).expect("cbias");
        let mut c_rms = cpu.allocate_f32(shape).expect("c_rms");
        let mut c_sum = cpu.allocate_f32(shape).expect("c_sum");
        let mut c_add_rms = cpu.allocate_f32(shape).expect("c_add_rms");
        let mut c_rms_add = cpu.allocate_f32(shape).expect("c_rms_add");
        let mut c_ln = cpu.allocate_f32(shape).expect("c_ln");
        let mut c_bias = cpu.allocate_f32(shape).expect("c_bias");
        let mut c_gelu = cpu.allocate_f32(shape).expect("c_gelu");
        let mut c_silu = cpu.allocate_f32(shape).expect("c_silu");

        cpu.row_rms_norm(&mut c_rms, &ca, &cw, 1e-5).expect("c_rms");
        cpu.add_row_rms_norm(&mut c_sum, &mut c_add_rms, &ca, &cb, &cw, 1e-5)
            .expect("c_add_rms");
        cpu.rms_norm_add(&mut c_rms_add, &ca, &cb, &cw, 1e-5)
            .expect("c_rms_add");
        cpu.layer_norm(&mut c_ln, &ca, &cw, &cbias, 1e-5)
            .expect("c_ln");
        cpu.add_bias(&mut c_bias, &ca, &cbias).expect("c_bias");
        cpu.gelu(&mut c_gelu, &ca).expect("c_gelu");
        cpu.silu(&mut c_silu, &ca).expect("c_silu");

        gpu.reset_dispatch_counts();
        let ga = gpu.upload_f32(shape, &a_v).expect("ga");
        let gb = gpu.upload_f32(shape, &b_v).expect("gb");
        let gw = gpu.upload_f32(w_s, &w_v).expect("gw");
        let gbias = gpu.upload_f32(w_s, &bias_v).expect("gbias");
        let mut g_rms = gpu.allocate_f32(shape).expect("g_rms");
        let mut g_sum = gpu.allocate_f32(shape).expect("g_sum");
        let mut g_add_rms = gpu.allocate_f32(shape).expect("g_add_rms");
        let mut g_rms_add = gpu.allocate_f32(shape).expect("g_rms_add");
        let mut g_ln = gpu.allocate_f32(shape).expect("g_ln");
        let mut g_bias = gpu.allocate_f32(shape).expect("g_bias");
        let mut g_gelu = gpu.allocate_f32(shape).expect("g_gelu");
        let mut g_silu = gpu.allocate_f32(shape).expect("g_silu");

        gpu.row_rms_norm(&mut g_rms, &ga, &gw, 1e-5).expect("g_rms");
        gpu.add_row_rms_norm(&mut g_sum, &mut g_add_rms, &ga, &gb, &gw, 1e-5)
            .expect("g_add_rms");
        gpu.rms_norm_add(&mut g_rms_add, &ga, &gb, &gw, 1e-5)
            .expect("g_rms_add");
        gpu.layer_norm(&mut g_ln, &ga, &gw, &gbias, 1e-5)
            .expect("g_ln");
        gpu.add_bias(&mut g_bias, &ga, &gbias).expect("g_bias");
        gpu.gelu(&mut g_gelu, &ga).expect("g_gelu");
        gpu.silu(&mut g_silu, &ga).expect("g_silu");

        let counts = gpu.dispatch_counts();
        assert_eq!(counts.get("rms_norm_warp"), Some(&1));
        assert_eq!(counts.get("add_rms_norm_warp"), Some(&1));
        assert_eq!(counts.get("rms_norm_add_warp"), Some(&1));
        assert_eq!(counts.get("layer_norm_warp"), Some(&1));
        assert_eq!(counts.get("add_bias_vec4"), Some(&1));
        assert_eq!(counts.get("gelu_vec4"), Some(&1));
        assert_eq!(counts.get("silu_vec4"), Some(&1));

        close(&read(&cpu, &c_rms), &read(&gpu, &g_rms));
        close(&read(&cpu, &c_sum), &read(&gpu, &g_sum));
        close(&read(&cpu, &c_add_rms), &read(&gpu, &g_add_rms));
        close(&read(&cpu, &c_rms_add), &read(&gpu, &g_rms_add));
        close(&read(&cpu, &c_ln), &read(&gpu, &g_ln));
        close(&read(&cpu, &c_bias), &read(&gpu, &g_bias));
        close(&read(&cpu, &c_gelu), &read(&gpu, &g_gelu));
        close(&read(&cpu, &c_silu), &read(&gpu, &g_silu));
    }

    // Verify fused T=1 in-place causal_conv_fused across 4 consecutive steps for width=3 and width=7.
    for width in [3_u32, 7_u32] {
        let hidden = 256_u32;
        let spec = GatedShortConvSpec::new(hidden, width).expect("spec");
        let ker_v = synth((hidden * width) as usize, 211 + u64::from(width));
        let ker_s = Shape::new(&[u64::from(hidden), u64::from(width)]).expect("ks");
        let hist_s = Shape::new(&[u64::from(width - 1), u64::from(hidden)]).expect("hs");
        let dec_s = Shape::new(&[1, u64::from(hidden) * 3]).expect("ds");
        let out_s = Shape::new(&[1, u64::from(hidden)]).expect("os");

        let ck = cpu.upload_f32(ker_s, &ker_v).expect("ck");
        let mut ch = cpu.allocate_f32(hist_s).expect("ch");
        let gk = gpu.upload_f32(ker_s, &ker_v).expect("gk");
        let mut gh = gpu.allocate_f32(hist_s).expect("gh");
        gpu.reset_dispatch_counts();

        for step in 0..4_u64 {
            let pv = synth(hidden as usize * 3, 223 + step);
            let cp = cpu.upload_f32(dec_s, &pv).expect("cp");
            let gp = gpu.upload_f32(dec_s, &pv).expect("gp");
            let mut co = cpu.allocate_f32(out_s).expect("co");
            let mut go = gpu.allocate_f32(out_s).expect("go");
            cpu.gated_short_convolution(&mut co, &cp, &ck, &mut ch, spec)
                .expect("cpu conv");
            gpu.gated_short_convolution(&mut go, &gp, &gk, &mut gh, spec)
                .expect("gpu conv");
            close(&read(&cpu, &co), &read(&gpu, &go));
        }
        assert_eq!(gpu.dispatch_counts().get("causal_conv_fused"), Some(&4));
        close(&read(&cpu, &ch), &read(&gpu, &gh));
    }

    // Verify tiled Conv2d 3x3 stride-2 on multi-tile spatial dimensions (standard + depthwise).
    for spec in [
        Conv2dStride2Spec::new(1, 16, 32, 32, false, true).expect("std32"),
        Conv2dStride2Spec::new(16, 16, 17, 25, true, false).expect("dw17x25"),
    ] {
        let in_n = usize::try_from(spec.input_shape().expect("s").element_count().expect("n"))
            .expect("usize");
        let w_n = usize::try_from(spec.weight_shape().expect("s").element_count().expect("n"))
            .expect("usize");
        let in_v = synth(in_n, 227);
        let w_v = synth(w_n, 229);
        let b_v = synth(spec.out_channels() as usize, 233);
        let b_s = Shape::new(&[u64::from(spec.out_channels())]).expect("bs");

        let ci = cpu
            .upload_f32(spec.input_shape().expect("s"), &in_v)
            .expect("ci");
        let cw = cpu
            .upload_f32(spec.weight_shape().expect("s"), &w_v)
            .expect("cw");
        let cb = cpu.upload_f32(b_s, &b_v).expect("cb");
        let mut co = cpu
            .allocate_f32(spec.output_shape().expect("s"))
            .expect("co");
        cpu.conv2d_3x3_stride2(&mut co, &ci, &cw, &cb, spec)
            .expect("cpu conv2d");

        gpu.reset_dispatch_counts();
        let gi = gpu
            .upload_f32(spec.input_shape().expect("s"), &in_v)
            .expect("gi");
        let gw = gpu
            .upload_f32(spec.weight_shape().expect("s"), &w_v)
            .expect("gw");
        let gb = gpu.upload_f32(b_s, &b_v).expect("gb");
        let mut go = gpu
            .allocate_f32(spec.output_shape().expect("s"))
            .expect("go");
        gpu.conv2d_3x3_stride2(&mut go, &gi, &gw, &gb, spec)
            .expect("gpu conv2d");
        assert_eq!(
            gpu.dispatch_counts().get("conv2d_3x3_stride2_tiled"),
            Some(&1)
        );
        close(&read(&cpu, &co), &read(&gpu, &go));
    }
}

#[test]
#[ignore = "requires real native CUDA device"]
fn quantized_gemv_splitk_and_dense_gemv_match_cpu() {
    let mut cpu = CpuBackend::new(8, limits());
    let mut gpu = cuda();

    // Cover T in {1, 4, 7}, K in {128, 384, 768, 2048}, N in {16, 33, 512, 2048, 2064}
    // exercising both packed_linear_gemv / packed_pair_gemv AND Split-K k4 paths!
    for (tokens, rows, width, expect_k4) in [
        (1_u64, 16_u64, 128_u64, false),
        (1, 33, 384, false),
        (4, 33, 768, false),
        (1, 512, 2048, true),
        (4, 2048, 1024, true),
        (7, 33, 2048, false),
        (1, 2064, 1024, false),
    ] {
        let groups = width / 128;
        let inp_v = synth((tokens * width) as usize, 239 + width);
        let up_v = synth((tokens * width) as usize, 241 + width);
        let sa_v: Vec<f32> = synth((rows * groups) as usize, 251 + rows)
            .into_iter()
            .map(|v| v * 0.02)
            .collect();
        let sb_v: Vec<f32> = synth((rows * groups) as usize, 257 + rows)
            .into_iter()
            .map(|v| v * 0.02)
            .collect();

        let int8_v: Vec<u8> = synth_bytes((rows * width) as usize, 263 + width)
            .into_iter()
            .map(|b| if b == 0x80 { 0x7f } else { b })
            .collect();
        let formats = [
            (width / 4, synth_bytes((rows * (width / 4)) as usize, 269)),
            (width / 2, synth_bytes((rows * (width / 2)) as usize, 271)),
            (width, int8_v),
        ];

        let in_s = Shape::new(&[tokens, width]).expect("is");
        let out_s = Shape::new(&[tokens, rows]).expect("os");
        let sc_s = Shape::new(&[rows, groups]).expect("ss");

        let c_in = cpu.upload_f32(in_s, &inp_v).expect("ci");
        let c_up = cpu.upload_f32(in_s, &up_v).expect("cu");
        let g_in = gpu.upload_f32(in_s, &inp_v).expect("gi");
        let g_up = gpu.upload_f32(in_s, &up_v).expect("gu");

        for (fmt_idx, (bw, codes_v)) in formats.iter().enumerate() {
            let c_s = Shape::new(&[rows, *bw]).expect("cs");
            let c_c = cpu
                .upload_u8_classified(c_s, codes_v, AllocationClass::Weight)
                .expect("cc");
            let c_sc = cpu
                .upload_f32_classified(sc_s, &sa_v, AllocationClass::Weight)
                .expect("csc");
            let g_c = gpu
                .upload_u8_classified(c_s, codes_v, AllocationClass::Weight)
                .expect("gc");
            let g_sc = gpu
                .upload_f32_classified(sc_s, &sa_v, AllocationClass::Weight)
                .expect("gsc");

            let mut c_out = cpu.allocate_f32(out_s).expect("co");
            let mut g_out = gpu.allocate_f32(out_s).expect("go");
            gpu.reset_dispatch_counts();
            cpu.packed_linear(&mut c_out, &c_in, &c_c, &c_sc)
                .expect("cpl");
            gpu.packed_linear(&mut g_out, &g_in, &g_c, &g_sc)
                .expect("gpl");
            let expected_kernel = if expect_k4 {
                "packed_linear_gemv_k4"
            } else {
                "packed_linear_gemv"
            };
            assert_eq!(gpu.dispatch_counts().get(expected_kernel), Some(&1));
            close(&read(&cpu, &c_out), &read(&gpu, &g_out));

            // Test packed_swiglu_linear and mixed-format packed_swiglu_pair against next format.
            let mut c_swi = cpu.allocate_f32(out_s).expect("cs");
            let mut g_swi = gpu.allocate_f32(out_s).expect("gs");
            cpu.packed_swiglu_linear(&mut c_swi, &c_in, &c_up, &c_c, &c_sc)
                .expect("cpsl");
            gpu.packed_swiglu_linear(&mut g_swi, &g_in, &g_up, &g_c, &g_sc)
                .expect("gpsl");
            close(&read(&cpu, &c_swi), &read(&gpu, &g_swi));

            let (bw_b, codes_b_v) = &formats[(fmt_idx + 1) % 3];
            let cb_s = Shape::new(&[rows, *bw_b]).expect("cbs");
            let c_cb = cpu
                .upload_u8_classified(cb_s, codes_b_v, AllocationClass::Weight)
                .expect("ccb");
            let c_sb = cpu
                .upload_f32_classified(sc_s, &sb_v, AllocationClass::Weight)
                .expect("csb");
            let g_cb = gpu
                .upload_u8_classified(cb_s, codes_b_v, AllocationClass::Weight)
                .expect("gcb");
            let g_sb = gpu
                .upload_f32_classified(sc_s, &sb_v, AllocationClass::Weight)
                .expect("gsb");

            let mut c_b = cpu.allocate_f32(out_s).expect("cb");
            let mut c_pair = cpu.allocate_f32(out_s).expect("cp");
            cpu.packed_linear(&mut c_b, &c_in, &c_cb, &c_sb)
                .expect("cpb");
            cpu.swiglu(&mut c_pair, &c_out, &c_b).expect("csw");

            let mut g_pair = gpu.allocate_f32(out_s).expect("gp");
            gpu.reset_dispatch_counts();
            gpu.packed_swiglu_pair(&mut g_pair, &g_in, &g_c, &g_sc, &g_cb, &g_sb)
                .expect("gpsp");
            let expected_pair = if expect_k4 {
                "packed_pair_gemv_k4"
            } else {
                "packed_pair_gemv"
            };
            assert_eq!(gpu.dispatch_counts().get(expected_pair), Some(&1));
            close(&read(&cpu, &c_pair), &read(&gpu, &g_pair));
        }
    }

    // Dense GEMV parity across T in {1, 4, 7}, odd N=33 and wide N=512, K in {64, 768}.
    for (tokens, rows, width) in [(1_u64, 33_u64, 64_u64), (4, 512, 768), (7, 17, 128)] {
        let in_v = synth((tokens * width) as usize, 277 + width);
        let w_v = synth((rows * width) as usize, 281 + rows);
        let in_s = Shape::new(&[tokens, width]).expect("is");
        let w_s = Shape::new(&[rows, width]).expect("ws");
        let out_s = Shape::new(&[tokens, rows]).expect("os");

        let ci = cpu.upload_f32(in_s, &in_v).expect("ci");
        let cw = cpu.upload_f32(w_s, &w_v).expect("cw");
        let mut co = cpu.allocate_f32(out_s).expect("co");
        cpu.linear(&mut co, &ci, &cw).expect("clin");

        gpu.reset_dispatch_counts();
        let gi = gpu.upload_f32(in_s, &in_v).expect("gi");
        let gw = gpu.upload_f32(w_s, &w_v).expect("gw");
        let mut go = gpu.allocate_f32(out_s).expect("go");
        gpu.linear(&mut go, &gi, &gw).expect("glin");
        assert_eq!(gpu.dispatch_counts().get("dense_linear_gemv"), Some(&1));
        close(&read(&cpu, &co), &read(&gpu, &go));
    }
}

#[test]
#[ignore = "requires real native CUDA device"]
fn dense16_short_grid_axis_boundary_preserves_results() {
    let mut gpu = cuda();
    for (width, limit, verify, kernel) in [
        (1, 65_535 * 32, false, "dense16_linear_gemm"),
        (64, 65_535, true, "dense16_linear_gemv"),
    ] {
        for tokens in [limit, limit + 1] {
            let mut values = vec![0.0; tokens * width];
            for (token, row) in values.chunks_exact_mut(width).enumerate() {
                row[token % width] = (token + 1) as f32;
            }
            let input = gpu
                .upload_f32(shape(&[tokens, width]), &values)
                .expect("activation");
            for dtype in [DType::F16, DType::BF16] {
                let (bits, weights) = dense16_pattern(1, width, dtype);
                let weight = gpu
                    .upload_dense_weight(shape(&[1, width]), dtype, &bits)
                    .expect("native weight");
                let mut output = gpu.allocate_f32(shape(&[tokens, 1])).expect("output");
                gpu.reset_dispatch_counts();
                if verify {
                    gpu.verify_linear(
                        &mut output,
                        &input,
                        &weight,
                        &mut VerificationStatus::default(),
                    )
                    .expect("verification linear");
                } else {
                    gpu.linear(&mut output, &input, &weight)
                        .expect("native linear");
                }
                assert_eq!(gpu.dispatch_counts().get(kernel), Some(&1));
                let scores = read(&gpu, &output);
                assert_eq!(scores.len(), tokens);
                for (token, &score) in scores.iter().enumerate() {
                    let expected = (token + 1) as f32 * weights[token % width];
                    assert_eq!(score, expected, "{dtype:?} {tokens} {width}, token {token}");
                }
            }
        }
    }
}

#[test]
#[ignore = "requires real native CUDA device"]
fn dense16_sliced_full_gemm_boundary_matches_promoted_f32() {
    let mut gpu = cuda();
    let (tokens, width) = (32, 128);
    let mut input_values = synth(tokens * width, 751);
    for (token, row) in input_values.chunks_exact_mut(width).enumerate() {
        // Give each token its own decisive column with a wide winning margin.
        row[..tokens].fill(0.0);
        row[token] = 1024.0;
    }
    let input = gpu
        .upload_f32(shape(&[tokens, width]), &input_values)
        .expect("activation");
    for (rows, kernel) in [
        (8128, "dense16_linear_gemm_sliced"),
        (8129, "dense16_linear_gemm"),
    ] {
        let winner = |token| token * (rows - 1) / (tokens - 1);
        let winners: Vec<_> = (0..tokens).map(|token| winner(token) as f32).collect();
        let weight_shape = shape(&[rows, width]);
        let output_shape = shape(&[tokens, rows]);
        for dtype in [DType::F16, DType::BF16] {
            let (bits, weights) = dense16_weights(rows, width, dtype, |index| {
                let (row, column) = (index / width, index % width);
                if column < tokens {
                    if row == winner(column) {
                        6 // +3, higher than any other row in this column.
                    } else {
                        (row + column) % 6
                    }
                } else {
                    (row + column) % DENSE16_VALUES.len()
                }
            });
            let promoted = gpu.upload_f32(weight_shape, &weights).expect("f32 weight");
            let native = gpu
                .upload_dense_weight(weight_shape, dtype, &bits)
                .expect("native weight");
            let mut promoted_out = gpu.allocate_f32(output_shape).expect("f32 output");
            let mut native_out = gpu.allocate_f32(output_shape).expect("native output");
            let mut ids = gpu.allocate_f32(shape(&[tokens])).expect("argmax output");
            gpu.linear(&mut promoted_out, &input, &promoted)
                .expect("promoted linear");
            gpu.reset_dispatch_counts();
            gpu.linear(&mut native_out, &input, &native)
                .expect("native linear");
            assert_eq!(
                gpu.dispatch_counts().get(kernel),
                Some(&1),
                "{dtype:?} {rows}"
            );
            close(&read(&gpu, &promoted_out), &read(&gpu, &native_out));
            for output in [&promoted_out, &native_out] {
                gpu.argmax(&mut ids, output).expect("argmax");
                assert_eq!(read(&gpu, &ids), winners, "{dtype:?} {rows}");
            }
        }
    }
}

#[test]
#[ignore = "requires real native CUDA device"]
fn dense16_native_weights_match_promoted_f32_and_charge_native_bytes() {
    let mut gpu = cuda();
    let base = gpu.resource_report().resident_weight_bytes;
    let (sample, _) = dense16_pattern(13, 128, DType::BF16);
    let weight = gpu
        .upload_dense_weight(shape(&[13, 128]), DType::BF16, &sample)
        .expect("native weight");
    assert_eq!(weight.descriptor().layout.dtype(), DType::BF16);
    assert_eq!(
        gpu.resource_report().resident_weight_bytes - base,
        13 * 128 * 2
    );
    drop(weight);
    assert_eq!(gpu.resource_report().resident_weight_bytes, base);

    for dtype in [DType::F16, DType::BF16] {
        let (mut nonfinite, _) = dense16_pattern(4, 64, dtype);
        let bad_word = if dtype == DType::F16 {
            0x7c00_u16
        } else {
            0x7f80_u16
        };
        nonfinite[..2].copy_from_slice(&bad_word.to_le_bytes());
        assert!(matches!(
            gpu.upload_dense_weight(shape(&[4, 64]), dtype, &nonfinite),
            Err(ExecutorError::InvalidLayout(_))
        ));
        assert!(matches!(
            gpu.upload_dense_weight(shape(&[4, 64]), dtype, &nonfinite[..nonfinite.len() - 1]),
            Err(ExecutorError::InvalidArgument(_))
        ));

        let (rows, width) = (13_usize, 128_usize);
        for tokens in 1_usize..=9 {
            let (bits, w_values) = dense16_pattern(rows, width, dtype);
            let in_values = synth(
                tokens * width,
                701 + u64::try_from(tokens).expect("small token count"),
            );
            let in_shape = shape(&[tokens, width]);
            let w_shape = shape(&[rows, width]);
            let out_shape = shape(&[tokens, rows]);

            let promoted_in = gpu.upload_f32(in_shape, &in_values).expect("f32 in");
            let promoted_w = gpu.upload_f32(w_shape, &w_values).expect("f32 weight");
            let mut promoted_out = gpu.allocate_f32(out_shape).expect("f32 out");
            gpu.linear(&mut promoted_out, &promoted_in, &promoted_w)
                .expect("promoted linear");

            let native_in = gpu.upload_f32(in_shape, &in_values).expect("native in");
            let native_w = gpu
                .upload_dense_weight(w_shape, dtype, &bits)
                .expect("native weight");
            let mut native_out = gpu.allocate_f32(out_shape).expect("native out");
            gpu.reset_dispatch_counts();
            gpu.linear(&mut native_out, &native_in, &native_w)
                .expect("native linear");
            let expected = if tokens >= 8 {
                "dense16_linear_gemm_sliced"
            } else {
                "dense16_linear_gemv"
            };
            assert_eq!(
                gpu.dispatch_counts().get(expected),
                Some(&1),
                "{dtype:?} {tokens}"
            );
            let promoted = read(&gpu, &promoted_out);
            let native = read(&gpu, &native_out);
            if tokens < 8 {
                assert_eq!(native, promoted, "{dtype:?} {tokens}");
            } else {
                close(&promoted, &native);
            }

            if tokens == 8 {
                let mut verified = gpu.allocate_f32(out_shape).expect("verified out");
                let mut status = VerificationStatus::default();
                gpu.reset_dispatch_counts();
                gpu.verify_linear(&mut verified, &native_in, &native_w, &mut status)
                    .expect("verify linear");
                assert_eq!(gpu.dispatch_counts().get("dense16_linear_gemv"), Some(&1));
                assert!(!gpu.dispatch_counts().contains_key("dense16_linear_gemm"));
                assert!(
                    !gpu.dispatch_counts()
                        .contains_key("dense16_linear_gemm_sliced")
                );
                close(&promoted, &read(&gpu, &verified));
            }
        }

        for (tokens, rows, width) in [
            (8_usize, 5_usize, 1_usize),
            (8, 5, 8),
            (12, 17, 131),
            (16, 33, 128),
            (32, 13, 128),
            (35, 17, 131),
            (64, 13, 128),
            (79, 33, 131),
        ] {
            let (bits, w_values) = dense16_pattern(rows, width, dtype);
            let in_values = synth(tokens * width, 751);
            let in_shape = shape(&[tokens, width]);
            let w_shape = shape(&[rows, width]);
            let out_shape = shape(&[tokens, rows]);
            let promoted_in = gpu.upload_f32(in_shape, &in_values).expect("f32 in");
            let promoted_w = gpu.upload_f32(w_shape, &w_values).expect("f32 weight");
            let mut promoted_out = gpu.allocate_f32(out_shape).expect("f32 out");
            gpu.linear(&mut promoted_out, &promoted_in, &promoted_w)
                .expect("promoted linear");
            let native_in = gpu.upload_f32(in_shape, &in_values).expect("native in");
            let native_w = gpu
                .upload_dense_weight(w_shape, dtype, &bits)
                .expect("native weight");
            let mut native_out = gpu.allocate_f32(out_shape).expect("native out");
            gpu.reset_dispatch_counts();
            gpu.linear(&mut native_out, &native_in, &native_w)
                .expect("native linear");
            assert_eq!(
                gpu.dispatch_counts().get("dense16_linear_gemm_sliced"),
                Some(&1),
                "{dtype:?} {tokens} {rows} {width}"
            );
            close(&read(&gpu, &promoted_out), &read(&gpu, &native_out));
        }

        for (tokens, rows, width) in [(3_usize, 5_usize, 130_usize), (2, 5, 12)] {
            let (bits, w_values) = dense16_pattern(rows, width, dtype);
            let in_values = synth(tokens * width, 733);
            let in_shape = shape(&[tokens, width]);
            let w_shape = shape(&[rows, width]);
            let out_shape = shape(&[tokens, rows]);
            let promoted_in = gpu.upload_f32(in_shape, &in_values).expect("f32 in");
            let promoted_w = gpu.upload_f32(w_shape, &w_values).expect("f32 weight");
            let mut promoted_out = gpu.allocate_f32(out_shape).expect("f32 out");
            gpu.linear(&mut promoted_out, &promoted_in, &promoted_w)
                .expect("promoted linear");
            let native_in = gpu.upload_f32(in_shape, &in_values).expect("native in");
            let native_w = gpu
                .upload_dense_weight(w_shape, dtype, &bits)
                .expect("native weight");
            let mut native_out = gpu.allocate_f32(out_shape).expect("native out");
            gpu.reset_dispatch_counts();
            gpu.linear(&mut native_out, &native_in, &native_w)
                .expect("native linear");
            assert_eq!(gpu.dispatch_counts().get("dense16_linear"), Some(&1));
            assert_eq!(
                read(&gpu, &native_out),
                read(&gpu, &promoted_out),
                "{dtype:?} {tokens} {rows} {width}"
            );
        }

        let (table_bits, table_values) = dense16_pattern(5, 64, dtype);
        let table_shape = shape(&[5, 64]);
        let promoted_table = gpu
            .upload_f32(table_shape, &table_values)
            .expect("f32 table");
        let native_table = gpu
            .upload_dense_weight(table_shape, dtype, &table_bits)
            .expect("native table");
        let ids = [4_u32, 0, 2];
        let out_shape = shape(&[3, 64]);
        let mut promoted_out = gpu.allocate_f32(out_shape).expect("f32 gather");
        let mut native_out = gpu.allocate_f32(out_shape).expect("native gather");
        gpu.gather_rows(&mut promoted_out, &promoted_table, TokenIds::Host(&ids))
            .expect("promoted gather");
        gpu.reset_dispatch_counts();
        gpu.gather_rows(&mut native_out, &native_table, TokenIds::Host(&ids))
            .expect("native gather");
        assert_eq!(gpu.dispatch_counts().get("dense16_gather"), Some(&1));
        assert_eq!(read(&gpu, &native_out), read(&gpu, &promoted_out));

        let device_ids = gpu
            .upload_f32(shape(&[3]), &[4.0, 0.0, f32::NAN])
            .expect("device ids");
        gpu.gather_rows(
            &mut promoted_out,
            &promoted_table,
            TokenIds::Device(&device_ids),
        )
        .expect("promoted device gather");
        gpu.gather_rows(
            &mut native_out,
            &native_table,
            TokenIds::Device(&device_ids),
        )
        .expect("native device gather");
        let native = read(&gpu, &native_out);
        let promoted = read(&gpu, &promoted_out);
        assert_eq!(native[..128], promoted[..128]);
        assert!(native[128..].iter().all(|value| value.is_nan()));
    }

    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let (bits, values) = dense16_pattern(5, 64, dtype);
        let table_shape = shape(&[5, 64]);
        let table = if dtype == DType::F32 {
            gpu.upload_f32(table_shape, &values)
                .expect("f32 one-row table")
        } else {
            gpu.upload_dense_weight(table_shape, dtype, &bits)
                .expect("native one-row table")
        };
        let mut output = gpu.allocate_f32(shape(&[1, 64])).expect("one-row output");
        gpu.reset_dispatch_counts();
        gpu.gather_rows(&mut output, &table, TokenIds::Host(&[4]))
            .expect("one-row gather");
        assert_eq!(gpu.dispatch_counts().get("dense_gather_one"), Some(&1));
        let actual = read(&gpu, &output);
        assert_eq!(actual.as_slice(), &values[4 * 64..], "{dtype:?}");
        assert!(matches!(
            gpu.gather_rows(&mut output, &table, TokenIds::Host(&[5])),
            Err(ExecutorError::OutOfBounds(_))
        ));
    }

    let empty_weight = gpu
        .upload_dense_weight(shape(&[2, 0]), DType::BF16, &[])
        .expect("empty weight");
    let empty_in = gpu.upload_f32(shape(&[3, 0]), &[]).expect("empty input");
    let mut empty_out = gpu.allocate_f32(shape(&[3, 2])).expect("empty out");
    gpu.linear(&mut empty_out, &empty_in, &empty_weight)
        .expect("zero-width linear");
    assert_eq!(read(&gpu, &empty_out), vec![0.0; 6]);

    let u8_matrix = gpu
        .upload_u8_classified(
            shape(&[5, 64]),
            &synth_bytes(5 * 64, 911),
            AllocationClass::Weight,
        )
        .expect("u8 matrix");
    let u8_in = gpu.upload_f32(shape(&[0, 64]), &[]).expect("u8 input");
    let mut u8_out = gpu.allocate_f32(shape(&[0, 5])).expect("u8 output");
    assert!(matches!(
        gpu.linear(&mut u8_out, &u8_in, &u8_matrix),
        Err(ExecutorError::InvalidDType(_))
    ));
    let mut u8_gather = gpu.allocate_f32(shape(&[3, 64])).expect("u8 gather");
    assert!(matches!(
        gpu.gather_rows(&mut u8_gather, &u8_matrix, TokenIds::Host(&[5, 0, 2])),
        Err(ExecutorError::InvalidDType(_))
    ));
}

#[test]
#[ignore = "requires real native CUDA device"]
fn tensor_core_prefill_mma_and_cublas_dense_gemm_match_cpu() {
    let mut cpu = CpuBackend::new(9, limits());
    let mut gpu = cuda();

    // 1. Dense prefill GEMM via cuBLAS SGEMM across T in {8, 9, 47, 128}.
    for (tokens, rows, width) in [(8_u64, 17_u64, 33_u64), (9, 65, 128), (47, 256, 128)] {
        let in_v = synth((tokens * width) as usize, 283 + tokens);
        let w_v = synth((rows * width) as usize, 293 + rows);
        let in_s = Shape::new(&[tokens, width]).expect("is");
        let w_s = Shape::new(&[rows, width]).expect("ws");
        let out_s = Shape::new(&[tokens, rows]).expect("os");

        let ci = cpu.upload_f32(in_s, &in_v).expect("ci");
        let cw = cpu.upload_f32(w_s, &w_v).expect("cw");
        let mut co = cpu.allocate_f32(out_s).expect("co");
        cpu.linear(&mut co, &ci, &cw).expect("clin");

        gpu.reset_dispatch_counts();
        let gi = gpu.upload_f32(in_s, &in_v).expect("gi");
        let gw = gpu.upload_f32(w_s, &w_v).expect("gw");
        let mut go = gpu.allocate_f32(out_s).expect("go");
        gpu.linear(&mut go, &gi, &gw).expect("glin");
        let counts = gpu.dispatch_counts();
        assert!(
            counts.get("cublas_sgemm") == Some(&1) || counts.get("dense_linear_gemm") == Some(&1)
        );
        close(&read(&cpu, &co), &read(&gpu, &go));
    }

    // 2. Packed prefill MMA (Dual-Half FP22 + per-group-128 FP32 scaling) across T in {8, 9, 47, 84, 128, 318}
    //    covering all 3 formats + mixed pairs + boundary scales!
    for (tokens, rows, width) in [
        (8_u64, 17_u64, 128_u64),
        (9, 65, 256),
        (47, 128, 256),
        (84, 67, 128),
        (128, 128, 256),
        (318, 64, 128),
    ] {
        let groups = width / 128;
        let inp_v = synth((tokens * width) as usize, 307 + tokens);
        let up_v = synth((tokens * width) as usize, 311 + tokens);
        let sa_v: Vec<f32> = synth((rows * groups) as usize, 313 + rows)
            .into_iter()
            .map(|v| v * 0.02)
            .collect();
        let sb_v: Vec<f32> = synth((rows * groups) as usize, 317 + rows)
            .into_iter()
            .map(|v| v * 0.02)
            .collect();

        let int8_v: Vec<u8> = synth_bytes((rows * width) as usize, 331 + width)
            .into_iter()
            .map(|b| if b == 0x80 { 0x7f } else { b })
            .collect();
        let formats = [
            (width / 4, synth_bytes((rows * (width / 4)) as usize, 337)),
            (width / 2, synth_bytes((rows * (width / 2)) as usize, 347)),
            (width, int8_v),
        ];

        let in_s = Shape::new(&[tokens, width]).expect("is");
        let out_s = Shape::new(&[tokens, rows]).expect("os");
        let sc_s = Shape::new(&[rows, groups]).expect("ss");

        let c_in = cpu.upload_f32(in_s, &inp_v).expect("ci");
        let c_up = cpu.upload_f32(in_s, &up_v).expect("cu");
        let g_in = gpu.upload_f32(in_s, &inp_v).expect("gi");
        let g_up = gpu.upload_f32(in_s, &up_v).expect("gu");

        for (fmt_idx, (bw, codes_v)) in formats.iter().enumerate() {
            let c_s = Shape::new(&[rows, *bw]).expect("cs");
            let c_c = cpu
                .upload_u8_classified(c_s, codes_v, AllocationClass::Weight)
                .expect("cc");
            let c_sc = cpu
                .upload_f32_classified(sc_s, &sa_v, AllocationClass::Weight)
                .expect("csc");
            let g_c = gpu
                .upload_u8_classified(c_s, codes_v, AllocationClass::Weight)
                .expect("gc");
            let g_sc = gpu
                .upload_f32_classified(sc_s, &sa_v, AllocationClass::Weight)
                .expect("gsc");

            let mut c_out = cpu.allocate_f32(out_s).expect("co");
            let mut g_out = gpu.allocate_f32(out_s).expect("go");
            gpu.reset_dispatch_counts();
            cpu.packed_linear(&mut c_out, &c_in, &c_c, &c_sc)
                .expect("cpl");
            gpu.packed_linear(&mut g_out, &g_in, &g_c, &g_sc)
                .expect("gpl");
            assert_eq!(gpu.dispatch_counts().get("packed_linear_mma"), Some(&1));
            close(&read(&cpu, &c_out), &read(&gpu, &g_out));

            let mut c_swi = cpu.allocate_f32(out_s).expect("cs");
            let mut g_swi = gpu.allocate_f32(out_s).expect("gs");
            cpu.packed_swiglu_linear(&mut c_swi, &c_in, &c_up, &c_c, &c_sc)
                .expect("cpsl");
            gpu.packed_swiglu_linear(&mut g_swi, &g_in, &g_up, &g_c, &g_sc)
                .expect("gpsl");
            close(&read(&cpu, &c_swi), &read(&gpu, &g_swi));

            let (bw_b, codes_b_v) = &formats[(fmt_idx + 1) % 3];
            let cb_s = Shape::new(&[rows, *bw_b]).expect("cbs");
            let c_cb = cpu
                .upload_u8_classified(cb_s, codes_b_v, AllocationClass::Weight)
                .expect("ccb");
            let c_sb = cpu
                .upload_f32_classified(sc_s, &sb_v, AllocationClass::Weight)
                .expect("csb");
            let g_cb = gpu
                .upload_u8_classified(cb_s, codes_b_v, AllocationClass::Weight)
                .expect("gcb");
            let g_sb = gpu
                .upload_f32_classified(sc_s, &sb_v, AllocationClass::Weight)
                .expect("gsb");

            let mut c_b = cpu.allocate_f32(out_s).expect("cb");
            let mut c_pair = cpu.allocate_f32(out_s).expect("cp");
            cpu.packed_linear(&mut c_b, &c_in, &c_cb, &c_sb)
                .expect("cpb");
            cpu.swiglu(&mut c_pair, &c_out, &c_b).expect("csw");

            let mut g_pair = gpu.allocate_f32(out_s).expect("gp");
            gpu.reset_dispatch_counts();
            gpu.packed_swiglu_pair(&mut g_pair, &g_in, &g_c, &g_sc, &g_cb, &g_sb)
                .expect("gpsp");
            assert_eq!(gpu.dispatch_counts().get("packed_pair_mma"), Some(&1));
            close(&read(&cpu, &c_pair), &read(&gpu, &g_pair));
        }
    }
}
