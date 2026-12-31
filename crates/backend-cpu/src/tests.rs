// CPU ownership and operation contract regressions.

use super::{CpuBackend, CpuCompletion};
use minifield_engine_api::{
    AllocationClass, CompletionPoll, Conv2dStride2Spec, DecodeAttentionOps, DecodeBatchOps,
    DecodeConvOps, DecodeDenseOps, DecodePackedOps, EncoderOps, EncoderSegments, ExecutorError,
    FenceRetirement, GatedShortConvSpec, GqaSpec, InferenceCompletion, InferenceOps,
    PackedHeadSpec, RangedWeightOps, RelativeAttention, ResourceLimits, RotarySpec, Shape,
    TemporalWindowSpec, TokenIds, VerificationStatus, WeightChunk,
};
use std::rc::Rc;

mod centered_spectrum;
mod continuous_source;

fn limits() -> ResourceLimits {
    ResourceLimits {
        max_allocation_bytes: 4096,
        max_total_bytes: 4096,
        max_pending_operations: 2,
    }
}

#[test]
fn ranged_weight_publishes_immutable_storage() -> minifield_engine_api::Result<()> {
    use minifield_engine_api::{BufferAccess, DType};

    let mut cpu = CpuBackend::new(1, limits());
    let shape = Shape::new(&[1, 128])?;
    let mut dense = cpu.begin_weight(shape, DType::F32)?;
    let mut codes = cpu.begin_weight(Shape::new(&[1, 32])?, DType::U8)?;
    let append = |writer: &mut _, offset, chunk: WeightChunk<'_>| {
        let mut fence = cpu.append_weight(writer, offset, chunk)?;
        assert_eq!(fence.poll_step(), CompletionPoll::Ready(Ok(())));
        Ok::<_, ExecutorError>(())
    };
    append(&mut dense, 0, WeightChunk::F32(&[2.0; 127]))?;
    append(&mut dense, 508, WeightChunk::F32(&[-1.0]))?;
    append(&mut codes, 0, WeightChunk::U8(&[0; 31]))?;
    append(&mut codes, 31, WeightChunk::U8(&[0xaa]))?;
    let mut weight = cpu.finish_weight(dense)?;
    let codes = cpu.finish_weight(codes)?;
    assert_eq!(cpu.peak_accounted_bytes(), 544);
    assert_eq!(weight.descriptor().access, BufferAccess::ReadOnly);
    assert_eq!(codes.descriptor().access, BufferAccess::ReadOnly);
    let scales = cpu.upload_f32(Shape::new(&[1, 1])?, &[0.5])?;
    let mut out = cpu.allocate_f32(shape)?;
    let gather = |dst: &mut _| cpu.packed_gather_rows(dst, &codes, &scales, TokenIds::Host(&[0]));
    assert!(gather(&mut weight).is_err());
    cpu.copy(&mut out, &weight)?;
    assert_close(&out.as_slice()[126..], &[2.0, -1.0], 0.0);
    gather(&mut out)?;
    assert_close(&out.as_slice()[123..], &[-0.5, 0.5, 0.5, 0.5, 0.5], 0.0);
    Ok(())
}

#[test]
fn ranged_weight_rejects_failed_or_unconfirmed_writes() -> minifield_engine_api::Result<()> {
    use minifield_engine_api::DType;

    let mut cpu = CpuBackend::new(1, limits());
    let other = CpuBackend::new(1, limits());
    let shape = Shape::new(&[2])?;
    let valid = WeightChunk::F32(&[1.0]);
    assert!(cpu.begin_weight(Shape::new(&[0])?, DType::F32).is_err());
    assert!(cpu.begin_weight(shape, DType::F16).is_err());
    let mut partial = cpu.begin_weight(shape, DType::F32)?;
    let mut first = cpu.append_weight(&mut partial, 0, valid)?;
    assert_eq!(first.poll_step(), CompletionPoll::Ready(Ok(())));
    assert!(cpu.finish_weight(partial).is_err());
    for (offset, chunk) in [
        (0, valid),
        (5, valid),
        (8, valid),
        (4, WeightChunk::U8(&[1])),
        (4, WeightChunk::F32(&[])),
        (4, WeightChunk::F32(&[f32::INFINITY])),
        (4, WeightChunk::F32(&[1.0, 2.0])),
    ] {
        let mut writer = cpu.begin_weight(shape, DType::F32)?;
        let mut first = cpu.append_weight(&mut writer, 0, valid)?;
        assert_eq!(first.poll_step(), CompletionPoll::Ready(Ok(())));
        assert!(cpu.append_weight(&mut writer, offset, chunk).is_err());
        assert!(cpu.append_weight(&mut writer, 4, valid).is_err());
        assert!(cpu.finish_weight(writer).is_err());
    }
    let mut writer = cpu.begin_weight(shape, DType::U8)?;
    let bytes = WeightChunk::U8(&[1, 2]);
    assert!(matches!(
        other.append_weight(&mut writer, 0, bytes),
        Err(ExecutorError::WrongBackend)
    ));
    drop(writer);
    let mut writer = cpu.begin_weight(shape, DType::U8)?;
    let mut fence = cpu.append_weight(&mut writer, 0, bytes)?;
    fence.cancel()?;
    assert_eq!(
        fence.poll_step(),
        CompletionPoll::Ready(Err(ExecutorError::Cancelled))
    );
    assert!(cpu.finish_weight(writer).is_err());
    let mut writer = cpu.begin_weight(shape, DType::U8)?;
    let mut fence = cpu.append_weight(&mut writer, 0, bytes)?;
    assert_eq!(fence.poll_step(), CompletionPoll::Ready(Ok(())));
    cpu.advance_generation()?;
    assert!(matches!(
        cpu.finish_weight(writer),
        Err(ExecutorError::StaleBuffer)
    ));
    assert_eq!(cpu.resource_report().total_owned_bytes()?, 0);
    Ok(())
}

#[test]
fn peak_accounting_includes_readback_ownership_and_survives_release() {
    let mut backend = CpuBackend::new(7, limits());
    assert_eq!(backend.peak_accounted_bytes(), 0);
    let buffer = backend
        .upload_f32(Shape::new(&[2]).expect("shape"), &[1.0, 2.0])
        .expect("buffer");
    assert_eq!(backend.peak_accounted_bytes(), 8);
    let mut readback = backend.read_f32_async(&buffer).expect("readback");
    assert_eq!(backend.peak_accounted_bytes(), 16);
    assert_eq!(backend.resource_report().total_owned_bytes(), Ok(16));
    assert_eq!(
        readback.poll_step(),
        CompletionPoll::Ready(Ok(vec![1.0, 2.0]))
    );
    drop(buffer);
    assert_eq!(backend.resource_report().total_owned_bytes(), Ok(0));
    assert_eq!(backend.peak_accounted_bytes(), 16);
}

#[test]
fn completion_retains_buffers_for_pending_success_and_error() {
    let mut backend = CpuBackend::new(7, limits());
    let buffer = backend
        .upload_f32(Shape::new(&[2]).expect("shape"), &[1.0, 2.0])
        .expect("buffer");
    let before = backend.resource_report();
    assert_eq!(before.total_owned_bytes().expect("total"), 8);

    let mut pending =
        CpuCompletion::deferred_for_test(Rc::clone(&backend.tracker), Ok(5_u32), vec![buffer], 0)
            .expect("completion");
    assert_eq!(backend.resource_report().pending_operation_bytes, 8);
    assert_eq!(pending.poll_step(), CompletionPoll::Pending);
    assert_eq!(backend.resource_report().pending_operation_bytes, 8);
    assert_eq!(pending.poll_step(), CompletionPoll::Ready(Ok(5)));
    assert_eq!(
        backend
            .resource_report()
            .total_owned_bytes()
            .expect("total"),
        0
    );

    let buffer = backend
        .upload_f32(Shape::new(&[1]).expect("shape"), &[3.0])
        .expect("buffer");
    let mut failed = CpuCompletion::deferred_for_test(
        Rc::clone(&backend.tracker),
        Err::<u32, _>(ExecutorError::BackendFailure("synthetic failure")),
        vec![buffer],
        0,
    )
    .expect("completion");
    assert_eq!(failed.poll_step(), CompletionPoll::Pending);
    assert_eq!(
        failed.poll_step(),
        CompletionPoll::Ready(Err(ExecutorError::BackendFailure("synthetic failure")))
    );
    assert_eq!(
        backend
            .resource_report()
            .total_owned_bytes()
            .expect("total"),
        0
    );
}

#[test]
fn abandoned_fence_retirement_keeps_buffers_accounted_until_terminal_poll() {
    let mut backend = CpuBackend::new(7, limits());
    let buffer = backend
        .upload_f32_classified(
            Shape::new(&[2]).expect("shape"),
            &[1.0, 2.0],
            AllocationClass::Weight,
        )
        .expect("buffer");
    let fence =
        CpuCompletion::deferred_for_test(Rc::clone(&backend.tracker), Ok(()), Vec::new(), 0)
            .expect("deferred fence");
    backend
        .fence_retirement()
        .retire(fence, vec![buffer])
        .expect("same-instance retirement");
    assert_eq!(backend.resource_report().resident_weight_bytes, 0);
    assert_eq!(backend.resource_report().pending_operation_bytes, 8);
    assert_eq!(backend.resource_report().pending_operations, 1);

    backend
        .poll_retired_fences()
        .expect("pending retirement poll");
    assert_eq!(backend.resource_report().pending_operation_bytes, 8);
    backend
        .poll_retired_fences()
        .expect("terminal retirement poll");
    assert_eq!(backend.resource_report().total_owned_bytes(), Ok(0));
}

#[test]
#[allow(clippy::too_many_lines)]
fn retirement_admission_rejects_foreign_or_mixed_payloads_without_losing_inputs() {
    let mut owner = CpuBackend::new(
        0xCAFE,
        ResourceLimits {
            max_allocation_bytes: 8,
            max_total_bytes: 8,
            max_pending_operations: 4,
        },
    );
    let mut foreign = CpuBackend::new(
        0xCAFE,
        ResourceLimits {
            max_allocation_bytes: 8,
            max_total_bytes: 8,
            max_pending_operations: 4,
        },
    );
    assert_eq!(owner.identity(), foreign.identity());

    let foreign_buffer = foreign
        .upload_f32_classified(
            Shape::new(&[2]).expect("shape"),
            &[1.0, 2.0],
            AllocationClass::Weight,
        )
        .expect("foreign buffer");
    let owner_fence = owner.fence().expect("owner fence");
    let rejected = owner
        .fence_retirement()
        .retire(owner_fence, vec![foreign_buffer])
        .expect_err("foreign buffer must not enter owner accounting");
    assert_eq!(rejected.cause(), &ExecutorError::WrongBackend);
    assert_eq!(owner.resource_report().total_owned_bytes(), Ok(0));
    assert_eq!(foreign.resource_report().total_owned_bytes(), Ok(8));
    let (_, owner_fence, foreign_buffers) = rejected.into_parts();
    assert_eq!(foreign_buffers.len(), 1);
    drop(owner_fence);
    drop(foreign_buffers);
    assert_eq!(owner.resource_report().total_owned_bytes(), Ok(0));
    assert_eq!(foreign.resource_report().total_owned_bytes(), Ok(0));

    let owner_buffer = owner
        .upload_f32_classified(
            Shape::new(&[2]).expect("shape"),
            &[3.0, 4.0],
            AllocationClass::Weight,
        )
        .expect("owner buffer");
    let foreign_fence = foreign.fence().expect("foreign fence");
    let rejected = owner
        .fence_retirement()
        .retire(foreign_fence, vec![owner_buffer])
        .expect_err("foreign fence must not enter owner queue");
    assert_eq!(rejected.cause(), &ExecutorError::WrongBackend);
    let (_, foreign_fence, owner_buffers) = rejected.into_parts();
    assert_eq!(owner_buffers.len(), 1);
    drop(foreign_fence);
    drop(owner_buffers);
    assert_eq!(owner.resource_report().total_owned_bytes(), Ok(0));
    assert_eq!(foreign.resource_report().total_owned_bytes(), Ok(0));

    let owner_buffer = owner
        .upload_f32_classified(
            Shape::new(&[1]).expect("shape"),
            &[5.0],
            AllocationClass::Weight,
        )
        .expect("owner mixed buffer");
    let foreign_buffer = foreign
        .upload_f32_classified(
            Shape::new(&[1]).expect("shape"),
            &[6.0],
            AllocationClass::Weight,
        )
        .expect("foreign mixed buffer");
    let owner_fence = owner.fence().expect("mixed fence");
    let rejected = owner
        .fence_retirement()
        .retire(owner_fence, vec![owner_buffer, foreign_buffer])
        .expect_err("mixed retained set must not partially enter owner queue");
    assert_eq!(rejected.cause(), &ExecutorError::WrongBackend);
    assert_eq!(owner.resource_report().total_owned_bytes(), Ok(4));
    assert_eq!(foreign.resource_report().total_owned_bytes(), Ok(4));
    let (_, owner_fence, mut mixed) = rejected.into_parts();
    let owner_buffer = mixed.remove(0);
    let foreign_buffer = mixed.remove(0);
    owner
        .fence_retirement()
        .retire(owner_fence, vec![owner_buffer])
        .expect("returned owner payload admits without a foreign element");
    drop(foreign_buffer);
    owner.poll_retired_fences().expect("owner terminal poll");
    assert_eq!(owner.resource_report().total_owned_bytes(), Ok(0));
    assert_eq!(foreign.resource_report().total_owned_bytes(), Ok(0));

    let stale_buffer = owner
        .upload_f32_classified(
            Shape::new(&[2]).expect("shape"),
            &[7.0, 8.0],
            AllocationClass::Weight,
        )
        .expect("stale generation buffer");
    let stale_fence = owner.fence().expect("stale generation fence");
    owner.advance_generation().expect("generation advance");
    owner
        .fence_retirement()
        .retire(stale_fence, vec![stale_buffer])
        .expect("same actual instance accepts an older generation");
    assert_eq!(owner.resource_report().pending_operation_bytes, 8);
    owner.poll_retired_fences().expect("stale terminal poll");
    assert_eq!(owner.resource_report().total_owned_bytes(), Ok(0));
}

#[test]
fn cancellation_before_submit_produces_a_ready_cancelled_completion() {
    let mut backend = CpuBackend::new(9, limits());
    backend.request_cancel();
    let mut completion = backend
        .submit_ready::<()>(Ok(()), Vec::new())
        .expect("submit");
    assert_eq!(
        completion.poll_step(),
        CompletionPoll::Ready(Err(ExecutorError::Cancelled))
    );
}

#[test]
fn deferred_readback_withholds_host_output_until_completion_is_ready() {
    let mut backend = CpuBackend::new(10, limits());
    let buffer = backend
        .upload_f32(Shape::new(&[2]).expect("shape"), &[8.0, 13.0])
        .expect("buffer");
    let expected = buffer.as_slice().to_vec();
    let mut readback = CpuCompletion::deferred_for_test(
        Rc::clone(&backend.tracker),
        Ok(expected),
        vec![buffer],
        8,
    )
    .expect("deferred readback");

    assert_eq!(backend.resource_report().pending_operation_bytes, 16);
    assert_eq!(readback.poll_step(), CompletionPoll::Pending);
    assert_eq!(backend.resource_report().pending_operation_bytes, 16);
    assert_eq!(
        readback.poll_step(),
        CompletionPoll::Ready(Ok(vec![8.0, 13.0]))
    );
    assert_eq!(backend.resource_report().pending_operation_bytes, 0);
}

#[test]
fn argmax_picks_first_strict_max_and_feeds_device_gather() {
    let mut backend = CpuBackend::new(11, limits());
    let logits = backend
        .upload_f32(
            Shape::new(&[3, 4]).expect("shape"),
            &[
                0.0, 9.0, -1.0, 9.0, // tie at 1 and 3: first wins
                5.0, 1.0, 2.0, 3.0, // clean max at 0
                1.0, 2.0, 3.0, 4.0, // max at 3
            ],
        )
        .expect("logits");
    let mut out = backend
        .allocate_f32(Shape::new(&[3]).expect("out"))
        .expect("out");
    backend.argmax(&mut out, &logits).expect("argmax");
    assert_eq!(out.as_slice(), &[1.0, 0.0, 3.0]);

    // The device-id path resolves the argmax buffer into gather selectors.
    let table = backend
        .upload_f32(
            Shape::new(&[4, 2]).expect("table"),
            &[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5],
        )
        .expect("table");
    let mut gathered = backend
        .allocate_f32(Shape::new(&[3, 2]).expect("gathered"))
        .expect("gathered");
    backend
        .gather_rows(&mut gathered, &table, TokenIds::Device(&out))
        .expect("device gather");
    assert_eq!(gathered.as_slice(), &[2.0, 2.5, 1.0, 1.5, 4.0, 4.5]);

    // Invalid operands: rank-1 input, mismatched output. Non-finite input
    // is rejected at operand validation on this eager backend rather than
    // propagating NaN like the deferred wgpu path.
    let flat = backend
        .upload_f32(Shape::new(&[4]).expect("flat"), &[0.0; 4])
        .expect("flat");
    assert!(backend.argmax(&mut out, &flat).is_err());
    let mut wrong = backend
        .allocate_f32(Shape::new(&[2]).expect("wrong"))
        .expect("wrong");
    assert!(backend.argmax(&mut wrong, &logits).is_err());

    let mut poisoned = backend
        .upload_f32(Shape::new(&[3, 4]).expect("shape"), &[1.0; 12])
        .expect("poisoned");
    poisoned.values[5] = f32::NAN;
    assert!(backend.argmax(&mut out, &poisoned).is_err());
    let mut bad_ids = backend
        .upload_f32(Shape::new(&[1]).expect("ids"), &[1.0])
        .expect("ids");
    bad_ids.values[0] = f32::NAN;
    assert!(
        backend
            .gather_rows(&mut gathered, &table, TokenIds::Device(&bad_ids))
            .is_err()
    );
}

#[test]
fn rectangle_rejects_nonfinite_rows_outside_the_copy() -> minifield_engine_api::Result<()> {
    use minifield_engine_api::RectCopy2d;

    let mut cpu = CpuBackend::new(1, limits());
    let table = cpu.upload_f32(Shape::new(&[1, 1])?, &[7.0])?;
    let shape = Shape::new(&[129, 1])?;
    let rect = RectCopy2d::new(0, 0, 0, 0, 1, 1);
    for row in [63, 64, 127, 128] {
        let mut selectors = [0.0; 129];
        selectors[row] = 0.5;
        let ids = cpu.upload_f32(Shape::new(&[129])?, &selectors)?;
        let mut gathered = cpu.allocate_f32(shape)?;
        cpu.gather_rows(&mut gathered, &table, TokenIds::Device(&ids))?;
        assert!(gathered.as_slice()[row].is_nan());

        let mut clean = cpu.upload_f32(shape, &[-1.0; 129])?;
        assert!(matches!(
            cpu.copy_rect_2d(&mut clean, &gathered, rect),
            Err(ExecutorError::BackendFailure(_))
        ));
        assert_eq!(clean.as_slice(), &[-1.0; 129]);
        assert!(matches!(
            cpu.copy_rect_2d(&mut gathered, &clean, rect),
            Err(ExecutorError::BackendFailure(_))
        ));
        assert_eq!(gathered.as_slice()[0].to_bits(), 7_f32.to_bits());
    }
    Ok(())
}

#[test]
fn copy_rejects_nonfinite_values_but_accepts_finite_extremes() -> minifield_engine_api::Result<()> {
    let mut cpu = CpuBackend::new(1, limits());
    let shape = Shape::new(&[64])?;
    let mut input = cpu.upload_f32(shape, &[f32::MIN; 64])?;
    let mut output = cpu.allocate_f32(shape)?;
    for bad in [
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0xff80_0001),
    ] {
        input.values[31] = bad;
        assert!(matches!(
            cpu.copy(&mut output, &input),
            Err(ExecutorError::BackendFailure(_))
        ));
        assert_eq!(output.as_slice(), &[0.0; 64]);
    }
    input.values[31] = f32::MAX;
    cpu.copy(&mut output, &input)?;
    assert_eq!(output.as_slice(), input.as_slice());
    Ok(())
}

#[test]
fn gather_columns_preserves_caller_order_duplicates_and_rows() {
    let mut backend = CpuBackend::new(12, limits());
    let input = backend
        .upload_f32(
            Shape::new(&[3, 4]).expect("input"),
            &[
                0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0,
            ],
        )
        .expect("input");
    let mut out = backend
        .allocate_f32(Shape::new(&[3, 3]).expect("out"))
        .expect("out");
    backend
        .gather_columns(&mut out, &input, &[2, 0, 2])
        .expect("gather");
    assert_eq!(
        out.as_slice(),
        &[2.0, 0.0, 2.0, 12.0, 10.0, 12.0, 22.0, 20.0, 22.0]
    );

    let mut empty = backend
        .allocate_f32(Shape::new(&[3, 0]).expect("empty"))
        .expect("empty");
    backend
        .gather_columns(&mut empty, &input, &[])
        .expect("empty gather");

    assert!(backend.gather_columns(&mut out, &input, &[1, 4]).is_err());
    assert!(
        backend
            .gather_columns(&mut out, &input, &[u32::MAX])
            .is_err()
    );
    let flat = backend
        .upload_f32(Shape::new(&[4]).expect("flat"), &[0.0; 4])
        .expect("flat");
    assert!(backend.gather_columns(&mut out, &flat, &[0]).is_err());
    let mut wrong = backend
        .allocate_f32(Shape::new(&[3, 3]).expect("wrong"))
        .expect("wrong");
    assert!(backend.gather_columns(&mut wrong, &input, &[0, 1]).is_err());
    let mut wrong_rows = backend
        .allocate_f32(Shape::new(&[2, 2]).expect("wrong rows"))
        .expect("wrong rows");
    assert!(
        backend
            .gather_columns(&mut wrong_rows, &input, &[0, 1])
            .is_err()
    );
}

fn assert_close(got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len());
    for (index, (&a, &b)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= tol,
            "index {index}: got {a}, want {b}, tol {tol}"
        );
    }
}

fn shifted_reference(input: &RelativeAttention<'_, super::CpuBuffer>, offset: usize) -> Vec<f32> {
    let rows = input.query.len() / 6;
    let memory = input.key.len() / 6;
    let mut result = vec![0.; input.query.len()];
    for base in [0, 3] {
        let dot = |i: usize, bias: &[f32], row: &[f32]| {
            (base..base + 3)
                .map(|c| (input.query.as_slice()[6 * i + c] + bias[c]) * row[c])
                .sum::<f32>()
        };
        let mut padded = Vec::new();
        for i in 0..rows {
            padded.push(0.);
            for pos in input.positions.as_slice().chunks_exact(6) {
                padded.push(dot(i, input.position_bias.as_slice(), pos));
            }
        }
        // Reshape to [2*memory, rows], discard the first row, then reshape back.
        let shifted = padded[rows..].chunks_exact(2 * memory - 1);
        for (i, relative) in shifted.enumerate() {
            let mut scores: Vec<_> = input
                .key
                .as_slice()
                .chunks_exact(6)
                .zip(&relative[offset..])
                .map(|(key, p)| (dot(i, input.content_bias.as_slice(), key) + p) / 3_f32.sqrt())
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for score in &mut scores {
                *score = (*score - max).exp();
            }
            let total = scores.iter().sum::<f32>();
            for (score, value) in scores.iter().zip(input.value.as_slice().chunks_exact(6)) {
                for c in base..base + 3 {
                    result[i * 6 + c] += score / total * value[c];
                }
            }
        }
    }
    result
}

#[test]
fn relative_chunk_shift_and_full_visibility() -> minifield_engine_api::Result<()> {
    use minifield_engine_api::OperationKind;

    let mut cpu = CpuBackend::new(
        7,
        ResourceLimits {
            max_total_bytes: 8192,
            ..limits()
        },
    );
    assert!(
        cpu.capabilities()
            .operations
            .contains(OperationKind::RelativeAttention)
    );
    for (rows, memory) in [(1_u16, 5_u16), (3, 3), (3, 73)] {
        let mut matrix = |count: u16, step: f32| {
            let values: Vec<_> = (1..=count * 6)
                .map(|n| (f32::from(n) * step).sin())
                .collect();
            cpu.upload_f32(Shape::new(&[u64::from(count), 6])?, &values)
        };
        let query = matrix(rows, 0.3)?;
        let key = matrix(memory, 0.7)?;
        let value = matrix(memory, 0.17)?;
        let positions = matrix(2 * memory - 1, 0.17)?;
        let bias = Shape::new(&[2, 3])?;
        let content_bias = cpu.upload_f32(bias, &[1., -1., 2., 0.1, 0.5, -0.2])?;
        let position_bias = cpu.upload_f32(bias, &[0.5, 2., -1., -1., 1., 0.5])?;
        let input = RelativeAttention {
            query: &query,
            key: &key,
            value: &value,
            positions: &positions,
            content_bias: &content_bias,
            position_bias: &position_bias,
        };
        let expected = shifted_reference(&input, 0);
        if memory > rows {
            // Centering at memory - 1 instead of rows - 1 must be observable.
            let wrong = shifted_reference(&input, usize::from(memory - rows));
            assert!(
                wrong
                    .iter()
                    .zip(&expected)
                    .any(|(a, b)| (a - b).abs() > 0.01)
            );
        }
        let mut out = cpu.allocate_f32(query.descriptor().layout.shape())?;
        cpu.relative_attention(&mut out, input)?;
        assert_close(out.as_slice(), &expected, 2e-6);
    }
    Ok(())
}

#[test]
fn relative_chunk_rejects_before_publication() -> minifield_engine_api::Result<()> {
    use minifield_engine_api::DType;

    let mut cpu = CpuBackend::new(7, limits());
    let shape = Shape::new(&[2, 1])?;
    let table = Shape::new(&[3, 1])?;
    let stale = cpu.allocate_f32(table)?;
    cpu.advance_generation()?;
    let foreign = CpuBackend::new(7, limits()).allocate_f32(table)?;
    let oversized = cpu.allocate_f32(Shape::new(&[4, 1])?)?;
    let transposed = cpu.allocate_f32(Shape::new(&[1, 3])?)?;
    let empty = cpu.allocate_f32(Shape::new(&[0, 1])?)?;
    let positions = cpu.allocate_f32(table)?;
    let bias = cpu.allocate_f32(Shape::new(&[1, 1])?)?;
    let query = cpu.upload_f32(shape, &[0., f32::MAX])?;
    let key = cpu.upload_f32(shape, &[0., -2.])?;
    let mut out = cpu.upload_f32(shape, &[9., 8.])?;
    let mut writer = cpu.begin_weight(shape, DType::F32)?;
    let mut fence = cpu.append_weight(&mut writer, 0, WeightChunk::F32(&[5., 6.]))?;
    assert_eq!(fence.poll_step(), CompletionPoll::Ready(Ok(())));
    let mut weight = cpu.finish_weight(writer)?;
    let run = |dst: &mut _, positions: &_| {
        cpu.relative_attention(
            dst,
            RelativeAttention {
                query: &query,
                key: &key,
                value: &key,
                positions,
                content_bias: &bias,
                position_bias: &bias,
            },
        )
    };
    assert_eq!(run(&mut out, &foreign), Err(ExecutorError::WrongBackend));
    assert_eq!(run(&mut out, &stale), Err(ExecutorError::StaleBuffer));
    for bad in [&oversized, &transposed, &empty] {
        assert!(matches!(
            run(&mut out, bad),
            Err(ExecutorError::InvalidShape(_))
        ));
    }
    assert!(matches!(
        run(&mut weight, &positions),
        Err(ExecutorError::InvalidArgument(_))
    ));
    // The first row is finite. A later negative overflow must not be masked by softmax.
    assert_eq!(
        run(&mut out, &positions),
        Err(ExecutorError::BackendFailure(
            "relative attention score is non-finite"
        ))
    );
    assert_close(out.as_slice(), &[9., 8.], 0.);
    assert_close(weight.as_slice(), &[5., 6.], 0.);
    Ok(())
}

const WINDOWS: TemporalWindowSpec = TemporalWindowSpec {
    kernel: 3,
    stride: 1,
    dilation: 1,
    repeat: 1,
    pad_left: 1,
    pad_right: 1,
};

#[test]
fn temporal_rows_project_activate_and_pool() -> minifield_engine_api::Result<()> {
    use minifield_engine_api::OperationKind;

    let mut cpu = CpuBackend::new(7, limits());
    for op in [
        OperationKind::TemporalWindows,
        OperationKind::Relu,
        OperationKind::MeanPoolRows,
    ] {
        assert!(cpu.capabilities().operations.contains(op));
    }
    let input = cpu.upload_f32(Shape::new(&[3, 2])?, &[1., -2., -3., 4., 5., 6.])?;
    let filter = cpu.upload_f32(Shape::new(&[1, 6])?, &[1., 2., 3., 4., 5., -1.])?;
    let mut windows = cpu.allocate_f32(Shape::new(&[3, 6])?)?;
    let mut scores = cpu.allocate_f32(Shape::new(&[3, 1])?)?;
    let mut active = cpu.allocate_f32(Shape::new(&[3, 1])?)?;
    let mut pooled = cpu.allocate_f32(Shape::new(&[1, 1])?)?;
    let peak = cpu.peak_accounted_bytes();
    cpu.temporal_windows(&mut windows, &input, WINDOWS, 0)?;
    cpu.linear(&mut scores, &windows, &filter)?;
    assert_close(scores.as_slice(), &[-24., 23., 44.], 0.);
    cpu.relu(&mut active, &scores)?;
    assert_close(active.as_slice(), &[0., 23., 44.], 0.);
    cpu.mean_pool_rows(&mut pooled, &active, 2)?;
    assert_close(pooled.as_slice(), &[11.5], 0.);
    assert_eq!(cpu.peak_accounted_bytes(), peak);
    assert_eq!(cpu.resource_report().pending_operations, 0);

    let mut even = cpu.upload_f32(Shape::new(&[4, 2])?, &[1., 2., 3., 4., -5., -6., 7., 8.])?;
    let rate = TemporalWindowSpec {
        repeat: 3,
        dilation: 2,
        stride: 2,
        pad_right: 2,
        ..WINDOWS
    };
    cpu.temporal_windows(&mut windows, &even, rate, 3)?;
    assert_close(
        windows.as_slice(),
        &[
            3., 4., -5., -6., 7., 8., -5., -6., 7., 8., 7., 8., 7., 8., 7., 8., 0., 0.,
        ],
        0.,
    );
    even.values
        .copy_from_slice(&[1e20, 1., 1., 2., -1e20, 4., f32::NAN, f32::INFINITY]);
    let mut pair = cpu.allocate_f32(Shape::new(&[1, 2])?)?;
    cpu.mean_pool_rows(&mut pair, &even, 3)?;
    assert_close(pair.as_slice(), &[0., 7. / 3.], 0.);
    let mut rectified = cpu.allocate_f32(Shape::new(&[4, 2])?)?;
    cpu.relu(&mut rectified, &even)?;
    assert!(rectified.as_slice()[6].is_nan());
    assert_eq!(rectified.as_slice()[7].to_bits(), f32::INFINITY.to_bits());
    Ok(())
}

#[test]
fn temporal_rows_preflight_preserves_destination() -> minifield_engine_api::Result<()> {
    let mut cpu = CpuBackend::new(7, limits());
    let shape = Shape::new(&[2, 2])?;
    let stale = cpu.allocate_f32(shape)?;
    cpu.advance_generation()?;
    let mut input = cpu.upload_f32(shape, &[-1., 2., 3., -4.])?;
    let mut out = cpu.upload_f32(shape, &[9.; 4])?;
    let foreign = CpuBackend::new(7, limits()).allocate_f32(shape)?;
    let bytes = cpu.allocate_u8_classified(shape, AllocationClass::Scratch)?;
    let mut empty = cpu.allocate_f32(Shape::new(&[0, 2])?)?;
    let unit = TemporalWindowSpec {
        kernel: 1,
        pad_left: 0,
        pad_right: 0,
        ..WINDOWS
    };
    let peak = cpu.peak_accounted_bytes();
    for spec in [
        WINDOWS,
        TemporalWindowSpec { stride: 0, ..unit },
        TemporalWindowSpec { kernel: 3, ..unit },
        TemporalWindowSpec {
            repeat: u64::MAX,
            ..unit
        },
    ] {
        assert!(cpu.temporal_windows(&mut out, &input, spec, 0).is_err());
    }
    for offset in [1, u64::MAX] {
        assert!(
            cpu.temporal_windows(&mut out, &input, unit, offset)
                .is_err()
        );
    }
    for width in [0, 2, 3] {
        assert!(cpu.mean_pool_rows(&mut out, &input, width).is_err());
    }
    assert!(cpu.temporal_windows(&mut empty, &input, unit, 0).is_err());
    assert!(cpu.mean_pool_rows(&mut out, &foreign, 1).is_err());
    assert!(cpu.relu(&mut out, &stale).is_err());
    assert!(cpu.relu(&mut out, &bytes).is_err());
    out.descriptor.access = minifield_engine_api::BufferAccess::ReadOnly;
    assert!(cpu.relu(&mut out, &input).is_err());
    out.descriptor.access = minifield_engine_api::BufferAccess::ReadWrite;
    let allocation = input.descriptor.allocation;
    input.descriptor.allocation = out.descriptor.allocation;
    assert!(cpu.temporal_windows(&mut out, &input, unit, 0).is_err());
    assert!(cpu.mean_pool_rows(&mut out, &input, 1).is_err());
    assert!(cpu.relu(&mut out, &input).is_err());
    input.descriptor.allocation = allocation;
    cpu.request_cancel();
    assert_eq!(cpu.relu(&mut out, &input), Err(ExecutorError::Cancelled));
    cpu.clear_cancel();
    assert_close(out.as_slice(), &[9.; 4], 0.);
    assert_eq!(cpu.peak_accounted_bytes(), peak);
    cpu.relu(&mut out, &input)?;
    assert_close(out.as_slice(), &[0., 2., 3., 0.], 0.);
    Ok(())
}

#[test]
fn signal_spans_extract_and_reshape() -> minifield_engine_api::Result<()> {
    use minifield_engine_api::{OperationKind, RowModulation};

    let mut cpu = CpuBackend::new(7, limits());
    let ops = cpu.capabilities().operations;
    assert!(ops.contains(OperationKind::CopyF32Span));
    let mut packed = cpu.upload_f32(Shape::new(&[1, 6])?, &[9., 8., 4., -2., 3., 1.])?;
    let mut shift = cpu.allocate_f32(Shape::new(&[2])?)?;
    let mut scale = cpu.allocate_f32(Shape::new(&[2])?)?;
    let shape = Shape::new(&[2, 2])?;
    let input = cpu.upload_f32(shape, &[-3., 3., 3., -3.])?;
    let mut out = cpu.allocate_f32(shape)?;
    let mut heads = cpu.allocate_f32(Shape::new(&[2, 1, 2])?)?;
    let mut lanes = cpu.allocate_f32(Shape::new(&[1, 2, 1, 2])?)?;
    let peak = cpu.peak_accounted_bytes();
    cpu.copy_f32_span(&mut shift, &packed, 2, 2)?;
    cpu.copy_f32_span(&mut scale, &packed, 4, 2)?;
    cpu.modulate_rows(
        &mut out,
        &input,
        RowModulation::Normalize {
            shift: &shift,
            scale: &scale,
            epsilon: 7.,
        },
    )?;
    assert_close(out.as_slice(), &[1., -0.5, 7., -3.5], 0.);
    let bits = [
        -0.,
        f32::from_bits(0x7fc0_0012),
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    packed.values[1..5].copy_from_slice(&bits);
    cpu.copy_f32_span(&mut heads, &packed, 1, 4)?;
    cpu.copy_f32_span(&mut lanes, &heads, 0, 4)?;
    cpu.copy_f32_span(&mut out, &lanes, 0, 4)?;
    for (&got, expected) in out.as_slice().iter().zip(bits) {
        assert_eq!(got.to_bits(), expected.to_bits());
    }
    assert_eq!(cpu.peak_accounted_bytes(), peak);
    Ok(())
}

#[test]
fn signal_spans_column_minima() -> minifield_engine_api::Result<()> {
    use minifield_engine_api::OperationKind;

    let mut cpu = CpuBackend::new(7, limits());
    let ops = cpu.capabilities().operations;
    assert!(ops.contains(OperationKind::PrefixMinRows));
    let shape = Shape::new(&[4, 3])?;
    let data = [4., 3., 0., -2., 2., 5., 7., 8., -0., 1., -6., 2.];
    let input = cpu.upload_f32(shape, &data)?;
    let mut out = cpu.allocate_f32(shape)?;
    let peak = cpu.peak_accounted_bytes();
    for rows in [1_u8, 2, 4] {
        cpu.prefix_min_rows(&mut out, &input, u64::from(rows))?;
        let mut expected = data;
        for row in expected.chunks_exact_mut(3).take(usize::from(rows)) {
            row.copy_from_slice(&[-2., -6., 0.]);
        }
        for (&got, want) in out.as_slice().iter().zip(expected) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
    }
    assert_close(input.as_slice(), &data, 0.);
    assert_eq!(cpu.peak_accounted_bytes(), peak);
    Ok(())
}

#[test]
fn signal_spans_reject_before_writing() -> minifield_engine_api::Result<()> {
    use minifield_engine_api::BufferAccess;

    let mut cpu = CpuBackend::new(7, limits());
    let shape = Shape::new(&[2, 2])?;
    let stale = cpu.allocate_f32(shape)?;
    cpu.advance_generation()?;
    let mut input = cpu.upload_f32(shape, &[1., 2., 3., 4.])?;
    let mut out = cpu.upload_f32(shape, &[9.; 4])?;
    let foreign = CpuBackend::new(7, limits()).allocate_f32(shape)?;
    let bytes = cpu.allocate_u8_classified(shape, AllocationClass::Scratch)?;
    for src in [&foreign, &stale, &bytes] {
        assert!(cpu.copy_f32_span(&mut out, src, 0, 4).is_err());
        assert!(cpu.prefix_min_rows(&mut out, src, 1).is_err());
    }
    for (offset, len) in [(0, 0), (0, 3), (1, 4), (u64::MAX, 4), (1, u64::MAX)] {
        assert!(cpu.copy_f32_span(&mut out, &input, offset, len).is_err());
    }
    let mut scalar = cpu.allocate_f32(Shape::new(&[])?)?;
    assert!(cpu.copy_f32_span(&mut scalar, &input, 0, 1).is_err());
    let flat = cpu.allocate_f32(Shape::new(&[4])?)?;
    assert!(cpu.prefix_min_rows(&mut out, &flat, 1).is_err());
    for rows in [0, 3, u64::MAX] {
        assert!(cpu.prefix_min_rows(&mut out, &input, rows).is_err());
    }
    for (i, fault) in [(0, f32::NAN), (3, f32::INFINITY), (1, f32::NEG_INFINITY)] {
        let saved = input.values[i];
        input.values[i] = fault;
        assert!(cpu.prefix_min_rows(&mut out, &input, 1).is_err());
        input.values[i] = saved;
    }
    out.descriptor.access = BufferAccess::ReadOnly;
    assert!(cpu.copy_f32_span(&mut out, &input, 0, 4).is_err());
    assert!(cpu.prefix_min_rows(&mut out, &input, 1).is_err());
    out.descriptor.access = BufferAccess::ReadWrite;
    let allocation = input.descriptor.allocation;
    input.descriptor.allocation = out.descriptor.allocation;
    assert!(cpu.copy_f32_span(&mut out, &input, 0, 4).is_err());
    assert!(cpu.prefix_min_rows(&mut out, &input, 1).is_err());
    input.descriptor.allocation = allocation;
    cpu.request_cancel();
    assert!(cpu.copy_f32_span(&mut out, &input, 0, 4).is_err());
    assert!(cpu.prefix_min_rows(&mut out, &input, 1).is_err());
    assert_close(out.as_slice(), &[9.; 4], 0.);
    Ok(())
}

#[test]
fn signal_rows_activations_and_reductions() -> minifield_engine_api::Result<()> {
    use minifield_engine_api::{OperationKind, RowModulation, SignalActivation};

    let mut cpu = CpuBackend::new(7, limits());
    for op in [
        OperationKind::SignalRows,
        OperationKind::NormalizeRows,
        OperationKind::ModulateRows,
    ] {
        assert!(cpu.capabilities().operations.contains(op));
    }
    let shape = Shape::new(&[2, 3])?;
    let channels = Shape::new(&[3])?;
    let input = cpu.upload_f32(shape, &[-100., -1., 0., 100., 1., 2.])?;
    let alpha = cpu.upload_f32(channels, &[0., -1., 1.])?;
    let mut out = cpu.allocate_f32(shape)?;
    for (activation, expected) in [
        (
            SignalActivation::LeakyRelu {
                negative_slope: 0.25,
            },
            [-25., -0.25, 0., 100., 1., 2.],
        ),
        (
            SignalActivation::Mish,
            [0., -0.303_401_5, 0., 100., 0.865_098_4, 1.943_959],
        ),
        (
            SignalActivation::GeluTanh,
            [0., -0.158_808, 0., 100., 0.841_192, 1.954_598],
        ),
        (
            SignalActivation::Snake {
                alpha: &alpha,
                epsilon: 0.5,
            },
            [-100., -2.416_147, 0., 100., -0.416_146_8, 2.551_215],
        ),
    ] {
        cpu.signal_rows(&mut out, &input, activation)?;
        assert_close(out.as_slice(), &expected, 1e-6);
    }

    let large = f32::MAX;
    let rows = Shape::new(&[4, 2])?;
    let vectors = cpu.upload_f32(rows, &[0., 0., 0., -0.25, 3., 4., large, -large])?;
    let mut unit = cpu.allocate_f32(rows)?;
    cpu.normalize_rows(&mut unit, &vectors, 0.5)?;
    let h = std::f32::consts::FRAC_1_SQRT_2;
    assert_close(unit.as_slice(), &[0., 0., 0., -0.5, 0.6, 0.8, h, -h], 1e-6);

    let features = cpu.upload_f32(shape, &[1., 2., 3., large, large, large])?;
    let scale = cpu.upload_f32(channels, &[-2., 1., 2.])?;
    let shift = cpu.upload_f32(channels, &[2., 3., -4.])?;
    let skip = cpu.upload_f32(shape, &[1., 2., 3., 4., 5., 6.])?;
    let mut result = cpu.allocate_f32(shape)?;
    let peak = cpu.peak_accounted_bytes();
    cpu.modulate_rows(
        &mut out,
        &features,
        RowModulation::Normalize {
            shift: &shift,
            scale: &scale,
            epsilon: 1. / 3.,
        },
    )?;
    assert_close(out.as_slice(), &[3., 3., -1., 2., 3., -4.], 1e-6);
    cpu.modulate_rows(
        &mut result,
        &out,
        RowModulation::Residual {
            skip: &skip,
            gate: &scale,
        },
    )?;
    assert_close(result.as_slice(), &[-5., 5., 1., 0., 8., -2.], 1e-6);
    assert_eq!(cpu.peak_accounted_bytes(), peak);
    Ok(())
}

#[test]
fn signal_rows_reject_before_writing() -> minifield_engine_api::Result<()> {
    use minifield_engine_api::{DType, RowModulation, SignalActivation};

    let mut cpu = CpuBackend::new(7, limits());
    let shape = Shape::new(&[1, 3])?;
    let channels = Shape::new(&[3])?;
    let stale = cpu.allocate_f32(channels)?;
    cpu.advance_generation()?;
    let mut writer = cpu.begin_weight(shape, DType::F32)?;
    let mut fence = cpu.append_weight(&mut writer, 0, WeightChunk::F32(&[1., -2., 3.]))?;
    assert_eq!(fence.poll_step(), CompletionPoll::Ready(Ok(())));
    let mut weight = cpu.finish_weight(writer)?;
    let mut out = cpu.upload_f32(shape, &[9.; 3])?;
    let empty = Shape::new(&[0, 3])?;
    let mut dst = cpu.allocate_f32(empty)?;
    let src = cpu.allocate_f32(empty)?;
    assert!(cpu.normalize_rows(&mut dst, &src, 1.).is_err());
    assert!(cpu.normalize_rows(&mut weight, &out, 1.).is_err());
    assert!(
        cpu.normalize_rows(&mut out, &weight, f32::INFINITY)
            .is_err()
    );
    let wrong = cpu.allocate_f32(Shape::new(&[2])?)?;
    let foreign = CpuBackend::new(7, limits()).allocate_f32(channels)?;
    for alpha in [&stale, &wrong, &foreign, &weight] {
        let activation = SignalActivation::Snake {
            alpha,
            epsilon: 0.5,
        };
        assert!(cpu.signal_rows(&mut out, &weight, activation).is_err());
    }
    let slope = SignalActivation::LeakyRelu {
        negative_slope: f32::NAN,
    };
    assert!(cpu.signal_rows(&mut out, &weight, slope).is_err());
    let mode = RowModulation::Residual {
        skip: &weight,
        gate: &stale,
    };
    assert!(cpu.modulate_rows(&mut out, &weight, mode).is_err());
    assert_close(out.as_slice(), &[9.; 3], 0.);
    cpu.signal_rows(&mut out, &weight, SignalActivation::Mish)?;
    assert_close(weight.as_slice(), &[1., -2., 3.], 0.);
    Ok(())
}

#[test]
fn routed_rows() -> minifield_engine_api::Result<()> {
    use minifield_engine_api::{BankRef, IndexedRows, RouterSpec, Routes, RoutesMut};

    let mut cpu = CpuBackend::new(7, limits());
    let spec = RouterSpec::new(3, 2, 1)?;
    let mut logits = cpu.upload_f32(
        Shape::new(&[2, 3])?,
        &[-0., 0., 2_f32.ln(), -f32::MAX, f32::MAX, f32::MAX],
    )?;
    let pair = Shape::new(&[2, 2])?;
    let mut ids = cpu.allocate_f32(pair)?;
    let mut probs = cpu.allocate_f32(pair)?;
    let mut fault = cpu.allocate_f32(Shape::new(&[1])?)?;
    let x = cpu.upload_f32(pair, &[1., 2., 3., 4.])?;
    let up = cpu.upload_f32(Shape::new(&[3, 2])?, &[1., 0., 0., 1., 1., 1.])?;
    let down = cpu.upload_f32(Shape::new(&[6, 1])?, &[1., 2., 3., 4., 5., 6.])?;
    let mut hidden = cpu.allocate_f32(Shape::new(&[4, 1])?)?;
    let mut values = cpu.allocate_f32(Shape::new(&[4, 2])?)?;
    let mut out = cpu.allocate_f32(pair)?;
    let select = |ids: &mut _, probs: &mut _, fault: &mut _, logits: &_| {
        cpu.softmax_topk(RoutesMut { ids, probs, fault }, logits, spec)
    };
    let expand = |hidden: &mut _, ids: &_, fault: &mut _| {
        cpu.indexed_linear(
            hidden,
            &x,
            Routes { ids, fault },
            BankRef::Dense(&up),
            IndexedRows::Broadcast,
            spec,
        )
    };
    select(&mut ids, &mut probs, &mut fault, &logits)?;
    assert_close(ids.as_slice(), &[0., 2., 1., 2.], 0.);
    assert_close(probs.as_slice(), &[1. / 3., 2. / 3., 0.5, 0.5], 1e-6);
    expand(&mut hidden, &ids, &mut fault)?;
    assert_close(hidden.as_slice(), &[1., 3., 4., 7.], 0.);
    cpu.indexed_linear(
        &mut values,
        &hidden,
        Routes {
            ids: &ids,
            fault: &mut fault,
        },
        BankRef::Dense(&down),
        IndexedRows::PerRoute,
        spec,
    )?;
    cpu.weighted_rows(&mut out, &values, &probs, &mut fault)?;
    assert_close(out.as_slice(), &[31. / 3., 38. / 3., 23.5, 29.], 2e-6);
    assert_close(fault.as_slice(), &[0.], 0.);

    ids.values[0] = 1.5;
    expand(&mut hidden, &ids, &mut fault)?;
    assert!(hidden.as_slice()[0].is_nan());
    assert_close(fault.as_slice(), &[1.], 0.);
    logits.values[0] = f32::INFINITY;
    select(&mut ids, &mut probs, &mut fault, &logits)?;
    assert!(ids.as_slice()[0].is_nan());
    logits.values[0] = 0.;
    select(&mut ids, &mut probs, &mut fault, &logits)?;
    assert_close(ids.as_slice(), &[0., 2., 1., 2.], 0.);
    assert_close(fault.as_slice(), &[1.], 0.);

    // The small terms change the denominator enough to tie the first
    // three probabilities. Serial summation would instead choose ID 1.
    let mut cutoff = [-16.; 15];
    cutoff[..3].copy_from_slice(&[-f32::EPSILON / 2., 0., 0.]);
    let logits = cpu.upload_f32(Shape::new(&[1, 15])?, &cutoff)?;
    let single = Shape::new(&[1, 1])?;
    let mut ids = cpu.allocate_f32(single)?;
    let mut probs = cpu.allocate_f32(single)?;
    let mut fault = cpu.allocate_f32(Shape::new(&[1])?)?;
    cpu.softmax_topk(
        RoutesMut {
            ids: &mut ids,
            probs: &mut probs,
            fault: &mut fault,
        },
        &logits,
        RouterSpec::new(15, 1, 1)?,
    )?;
    assert_close(ids.as_slice(), &[0.], 0.);
    assert_close(probs.as_slice(), &[1.], 0.);
    assert_close(fault.as_slice(), &[0.], 0.);
    Ok(())
}

fn check_causal_filter() -> minifield_engine_api::Result<()> {
    use minifield_engine_api::FilterStep;

    let mut cpu = CpuBackend::new(7, limits());
    let taps = cpu.upload_f32(Shape::new(&[2, 3])?, &[1., 2., -1., -1., 1., 2.])?;
    let history = Shape::new(&[2, 2])?;
    let initial = cpu.upload_f32(history, &[1., 0., 2., 1.])?;
    let mut filter = |raw: &[f32], prior: &super::CpuBuffer| {
        let shape = Shape::new(&[raw.len() as u64 / 2, 2])?;
        let raw = cpu.upload_f32(shape, raw)?;
        let mut out = cpu.allocate_f32(shape)?;
        let mut next = cpu.allocate_f32(history)?;
        cpu.causal_depthwise_silu(
            &mut out,
            FilterStep {
                raw: &raw,
                taps: &taps,
                prior,
                next: &mut next,
            },
        )?;
        Ok::<_, ExecutorError>((out, next))
    };
    let raw = [3., 1., 4., 2., 5., 3.];
    let (all, tail) = filter(&raw, &initial)?;
    let (first, middle) = filter(&raw[..4], &initial)?;
    let (last, suffix) = filter(&raw[4..], &middle)?;
    let sums = [2_f32, 3., 4., 4., 6., 7.];
    assert_close(all.as_slice(), &sums.map(|x| x / (1. + (-x).exp())), 1e-6);
    assert_eq!(first.as_slice(), &all.as_slice()[..4]);
    assert_eq!(last.as_slice(), &all.as_slice()[4..]);
    assert_eq!(tail.as_slice(), &raw[2..]);
    assert_eq!(suffix.as_slice(), tail.as_slice());

    let empty = Shape::new(&[0, 2])?;
    let single = cpu.upload_f32(Shape::new(&[2, 1])?, &[1., -90.])?;
    let mut out = cpu.allocate_f32(history)?;
    let mut next = cpu.allocate_f32(empty)?;
    let prior = cpu.allocate_f32(empty)?;
    let mut one_tap = |out: &mut super::CpuBuffer, prior: &super::CpuBuffer| {
        cpu.causal_depthwise_silu(
            out,
            FilterStep {
                raw: &initial,
                taps: &single,
                prior,
                next: &mut next,
            },
        )
    };
    let mut other = CpuBackend::new(7, limits());
    assert_eq!(
        one_tap(&mut out, &other.allocate_f32(empty)?),
        Err(ExecutorError::WrongBackend)
    );
    assert_eq!(out.as_slice(), &[0.; 4]);
    one_tap(&mut out, &prior)?;
    assert_close(&out.as_slice()[..3], &[0.731_058_6, 0., 1.761_594], 1e-6);
    assert!((out.as_slice()[3] * 1e38 + 7.374_611).abs() < 1e-5);
    Ok(())
}

#[test]
fn causal_delta_matches_scalar_steps_and_continuation() -> minifield_engine_api::Result<()> {
    use minifield_engine_api::{DeltaSpec, DeltaStep};

    check_causal_filter()?;
    let mut cpu = CpuBackend::new(7, limits());
    let spec = DeltaSpec::new(
        PackedHeadSpec::new(1, 2)?,
        PackedHeadSpec::new(2, 1)?,
        3,
        1.,
    )?;
    let matrix = Shape::new(&[4, 1])?;
    let start = cpu.upload_f32(matrix, &[4., 2., 8., -4.])?;
    let zero = cpu.allocate_f32(matrix)?;
    let rates = cpu.upload_f32(Shape::new(&[2])?, &[0., std::f32::consts::LN_2])?;
    let bias = cpu.upload_f32(Shape::new(&[2])?, &[1., -1.])?;
    let root = std::f32::consts::SQRT_2;
    let rows = [
        [1., 0., 1., 0., root, 0.],
        [0., 0., 0., 0., 2., 3.],
        [0., 1., 0., 1., -root, root],
        [1., 0., 1., 0., 1e38, 0.],
    ];
    let gates = [[0., 0.], [0., 0.], [0., 3_f32.ln()], [-90., 0.]];
    let mut advance = |range: std::ops::Range<usize>, prior: &super::CpuBuffer| {
        let n = range.len() as u64;
        let shape = Shape::new(&[n, 2])?;
        let filtered = cpu.upload_f32(Shape::new(&[n, 6])?, rows[range.clone()].as_flattened())?;
        let step = cpu.upload_f32(shape, [[-1., 1.]; 4][range.clone()].as_flattened())?;
        let mix = cpu.upload_f32(shape, gates[range].as_flattened())?;
        let mut out = cpu.allocate_f32(shape)?;
        let mut next = cpu.allocate_f32(matrix)?;
        cpu.gated_delta(
            &mut out,
            DeltaStep {
                filtered: &filtered,
                step: &step,
                mix: &mix,
                log_rate: &rates,
                step_bias: &bias,
                prior,
                next: &mut next,
            },
            spec,
        )?;
        Ok::<_, ExecutorError>((out, next))
    };
    // Decay is 1/2 and 1/4. On the selected axis q = 1/2 and k² = 1/2.
    let (all, end) = advance(0..3, &start)?;
    let (first, middle) = advance(0..2, &start)?;
    let (last, suffix) = advance(2..3, &middle)?;
    assert_close(middle.as_slice(), &[1., 0.5, 0.375, -0.25], 1e-6);
    assert_close(end.as_slice(), &[0.5, -0.3125, 0.09375, 0.710_937_5], 1e-6);
    assert_close(
        all.as_slice(),
        &[1., 0.75, 0., 0., -0.15625, 0.355_468_75],
        1e-6,
    );
    assert_eq!(first.as_slice(), &all.as_slice()[..4]);
    assert_eq!(last.as_slice(), &all.as_slice()[4..]);
    assert_eq!(suffix.as_slice(), end.as_slice());
    // The tiny but representable gate still contributes to a large value.
    let (extreme, _) = advance(3..4, &zero)?;
    assert_close(extreme.as_slice(), &[0.081_940_13 / (2. * root), 0.], 1e-6);
    Ok(())
}

#[test]
fn prefix_rotary_uses_only_the_active_width() {
    let mut backend = CpuBackend::new(13, limits());
    let heads = PackedHeadSpec::new(2, 10).expect("heads");
    let spec = RotarySpec::new_partial(heads, 8.0, 6).expect("prefix");
    let shape = Shape::new(&[2, 20]).expect("shape");
    let mut values: Vec<_> = (-19_i16..21).map(f32::from).collect();
    values[6] = -0.0;
    let input = backend.upload_f32(shape, &values).expect("input");
    let mut output = backend.allocate_f32(shape).expect("output");
    let positions = [3, 113];
    InferenceOps::prefix_rotary(&backend, &mut output, &input, &positions, spec).expect("prefix");

    // With theta 8 the three inverse frequencies are exactly 1, 1/2 and 1/4.
    for (row, position) in [3.0_f32, 113.0].into_iter().enumerate() {
        for base in [row * 20, row * 20 + 10] {
            let source = &values[base..base + 10];
            let result = &output.as_slice()[base..base + 10];
            for (i, divisor) in [1.0, 2.0, 4.0].into_iter().enumerate() {
                let (sine, cosine) = (position / divisor).sin_cos();
                let x = source[i] * cosine - source[i + 3] * sine;
                let y = source[i] * sine + source[i + 3] * cosine;
                assert!((result[i] - x).abs() < 1e-5);
                assert!((result[i + 3] - y).abs() < 1e-5);
            }
            for i in 6..10 {
                assert_eq!(result[i].to_bits(), source[i].to_bits());
            }
        }
    }
    backend
        .split_half_rotary(&mut output, &input, &positions, spec)
        .expect("head basis");
    let (sine, cosine) = 3.0_f32.sin_cos();
    let expected = values[0] * cosine - values[5] * sine;
    assert!((output.as_slice()[0] - expected).abs() < 1e-5);
}

#[test]
#[allow(clippy::similar_names, clippy::too_many_lines)]
fn partial_rope_rotates_prefix_and_preserves_zero_tail() {
    let heads = PackedHeadSpec::new(2, 8).expect("heads");
    assert!(RotarySpec::new_partial(heads, 10_000.0, 0).is_err());
    assert!(RotarySpec::new_partial(heads, 10_000.0, 3).is_err());
    assert!(RotarySpec::new_partial(heads, 10_000.0, 10).is_err());

    let full = RotarySpec::new(heads, 10_000.0).expect("full");
    assert_eq!(full.rotary_dim(), 8);
    let partial = RotarySpec::new_partial(heads, 10_000.0, 4).expect("partial");
    assert_eq!(partial.rotary_dim(), 4);

    let mut backend = CpuBackend::new(13, limits());
    #[allow(clippy::cast_precision_loss)]
    let values: Vec<f32> = (0..32).map(|i| (i as f32 - 15.5) * 0.25).collect();
    let input = backend
        .upload_f32(Shape::new(&[2, 16]).expect("shape"), &values)
        .expect("input");
    let mut out_full = backend
        .allocate_f32(Shape::new(&[2, 16]).expect("shape"))
        .expect("out_full");
    let mut out_partial = backend
        .allocate_f32(Shape::new(&[2, 16]).expect("shape"))
        .expect("out_partial");
    backend
        .split_half_rotary(&mut out_full, &input, &[3, 7], full)
        .expect("full rope");
    backend
        .split_half_rotary(&mut out_partial, &input, &[3, 7], partial)
        .expect("partial rope");

    for token in 0..2 {
        for head in 0..2 {
            let base = token * 16 + head * 8;
            // Rotated prefix cols 0..2 and 4..6 must match full RoPE exactly (same inv_freq denominator head_dim).
            for col in [0, 1, 4, 5] {
                assert_eq!(
                    out_partial.as_slice()[base + col].to_bits(),
                    out_full.as_slice()[base + col].to_bits()
                );
            }
            // Unrotated tail cols 2..4 and 6..8 must pass through unchanged.
            for col in [2, 3, 6, 7] {
                assert_eq!(
                    out_partial.as_slice()[base + col].to_bits(),
                    values[base + col].to_bits()
                );
            }
        }
    }

    // Verify qk_norm_rope also honors partial rotary_dim.
    let kv_heads = PackedHeadSpec::new(1, 8).expect("kv_heads");
    let key_in = backend
        .upload_f32(Shape::new(&[2, 8]).expect("shape"), &values[..16])
        .expect("key");
    let qw = backend
        .upload_f32(Shape::new(&[8]).expect("shape"), &[1.0; 8])
        .expect("qw");
    let kw = backend
        .upload_f32(Shape::new(&[8]).expect("shape"), &[1.0; 8])
        .expect("kw");
    let mut q_fused = backend
        .allocate_f32(Shape::new(&[2, 16]).expect("shape"))
        .expect("qf");
    let mut k_fused = backend
        .allocate_f32(Shape::new(&[2, 8]).expect("shape"))
        .expect("kf");
    backend
        .qk_norm_rope(
            &mut q_fused,
            &mut k_fused,
            &input,
            &key_in,
            &qw,
            &kw,
            &[3, 7],
            partial,
            kv_heads,
            1e-5,
        )
        .expect("qk_norm_rope");

    let mut q_norm = backend
        .allocate_f32(Shape::new(&[2, 16]).expect("shape"))
        .expect("qn");
    let mut k_norm = backend
        .allocate_f32(Shape::new(&[2, 8]).expect("shape"))
        .expect("kn");
    let mut q_ref = backend
        .allocate_f32(Shape::new(&[2, 16]).expect("shape"))
        .expect("qr");
    let mut k_ref = backend
        .allocate_f32(Shape::new(&[2, 8]).expect("shape"))
        .expect("kr");
    backend
        .head_rms_norm(&mut q_norm, &input, &qw, heads, 1e-5)
        .expect("q_norm");
    backend
        .head_rms_norm(&mut k_norm, &key_in, &kw, kv_heads, 1e-5)
        .expect("k_norm");
    backend
        .split_half_rotary(&mut q_ref, &q_norm, &[3, 7], partial)
        .expect("q_ref");
    backend
        .split_half_rotary(
            &mut k_ref,
            &k_norm,
            &[3, 7],
            RotarySpec::new_partial(kv_heads, 10_000.0, 4).expect("k_rope"),
        )
        .expect("k_ref");
    assert_close(q_fused.as_slice(), q_ref.as_slice(), 1e-6);
    assert_close(k_fused.as_slice(), k_ref.as_slice(), 1e-6);
}

#[test]
fn bidirectional_gqa_averages_only_the_symmetric_window_in_each_segment() {
    let mut backend = CpuBackend::new(15, limits());
    let segments = EncoderSegments::new(vec![3, 3, 3, 3, 4, 4, 4, 0]).expect("segments");
    let query_shape = Shape::new(&[8, 2]).expect("query shape");
    let kv_shape = Shape::new(&[8, 1]).expect("KV shape");
    let query = backend.allocate_f32(query_shape).expect("zero query");
    let key = backend.allocate_f32(kv_shape).expect("zero key");
    let value = backend
        .upload_f32(kv_shape, &[2.0, 4.0, 12.0, 20.0, 30.0, 60.0, 120.0, 900.0])
        .expect("value");
    let mut output = backend.allocate_f32(query_shape).expect("output");
    let base = GqaSpec::new(2, 1, 1).expect("GQA");
    let full = [9.5, 9.5, 9.5, 9.5, 70.0, 70.0, 70.0, 0.0];
    for (window, expected) in [
        (Some(1), [2.0, 4.0, 12.0, 20.0, 30.0, 60.0, 120.0, 0.0]),
        (Some(2), [3.0, 6.0, 12.0, 16.0, 45.0, 70.0, 90.0, 0.0]),
        (Some(3), [6.0, 9.5, 9.5, 12.0, 70.0, 70.0, 70.0, 0.0]),
        (Some(u32::MAX), full),
        (None, full),
    ] {
        let spec = window.map_or(base, |w| base.with_window(w).expect("window"));
        backend
            .bidirectional_gqa(&mut output, &query, &key, &value, &segments, spec)
            .expect("segmented attention");
        for (row, mean) in output.as_slice().chunks_exact(2).zip(expected) {
            assert_close(row, &[mean; 2], 1e-5);
        }
    }
}

#[test]
fn bidirectional_gqa_does_not_evaluate_excluded_dot_products() {
    let mut backend = CpuBackend::new(16, limits());
    let segments = EncoderSegments::single(3).expect("segments");
    let shape = Shape::new(&[3, 1]).expect("shape");
    let query = backend
        .upload_f32(shape, &[f32::MAX, 0.0, 0.0])
        .expect("query");
    let key = backend
        .upload_f32(shape, &[0.0, 0.0, f32::MAX])
        .expect("key");
    let value = backend.upload_f32(shape, &[2.0, 4.0, 12.0]).expect("value");
    let mut output = backend.allocate_f32(shape).expect("output");
    let spec = GqaSpec::new(1, 1, 1)
        .expect("GQA")
        .with_window(2)
        .expect("window");
    backend
        .bidirectional_gqa(&mut output, &query, &key, &value, &segments, spec)
        .expect("masked product must not overflow");
    assert_close(output.as_slice(), &[3.0, 6.0, 8.0], 1e-6);
}

#[test]
fn sliding_window_causal_gqa_excludes_tokens_outside_window() {
    let base_spec = GqaSpec::new(2, 1, 4).expect("spec");
    assert_eq!(base_spec.window_size(), None);
    assert!(base_spec.with_window(0).is_err());
    let spec = base_spec.with_window(2).expect("windowed");
    assert_eq!(spec.window_size(), Some(2));

    let mut backend = CpuBackend::new(14, limits());
    // 4 tokens: token 0 has a huge key/value that would dominate if visible at token 2 or 3.
    let q_data = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, // t=0
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, // t=1
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, // t=2
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, // t=3
    ];
    let k_data = [
        20.0, 20.0, 0.0, 0.0, // t=0 (huge score, outside window for t>=2)
        1.0, 0.0, 0.0, 0.0, // t=1
        0.0, 1.0, 0.0, 0.0, // t=2
        0.5, 0.5, 0.0, 0.0, // t=3
    ];
    let v_data = [
        999.0, 999.0, 999.0, 999.0, // t=0
        1.0, 2.0, 3.0, 4.0, // t=1
        5.0, 6.0, 7.0, 8.0, // t=2
        9.0, 10.0, 11.0, 12.0, // t=3
    ];

    let q_pre = backend
        .upload_f32(Shape::new(&[3, 8]).expect("q"), &q_data[..24])
        .expect("q_pre");
    let k_pre = backend
        .upload_f32(Shape::new(&[3, 4]).expect("k"), &k_data[..12])
        .expect("k_pre");
    let v_pre = backend
        .upload_f32(Shape::new(&[3, 4]).expect("v"), &v_data[..12])
        .expect("v_pre");
    let mut kc = backend
        .allocate_f32(Shape::new(&[6, 4]).expect("kc"))
        .expect("kc");
    let mut vc = backend
        .allocate_f32(Shape::new(&[6, 4]).expect("vc"))
        .expect("vc");
    let mut out_pre = backend
        .allocate_f32(Shape::new(&[3, 8]).expect("out"))
        .expect("out_pre");
    let mut cache_len = 0_u64;
    backend
        .causal_gqa(
            &mut out_pre,
            &q_pre,
            &k_pre,
            &v_pre,
            &mut kc,
            &mut vc,
            &mut cache_len,
            spec,
        )
        .expect("prefill");
    assert_eq!(cache_len, 3);
    // Token 2 only sees tokens {1, 2}, so every output element must lie in [1, 8].
    for &val in &out_pre.as_slice()[16..24] {
        assert!((1.0..=8.0).contains(&val), "leaked token 0 into t=2: {val}");
    }

    // Incremental decode for token 3: only sees tokens {2, 3}, so every output lies in [5, 12].
    let q_dec = backend
        .upload_f32(Shape::new(&[1, 8]).expect("q"), &q_data[24..32])
        .expect("q_dec");
    let k_dec = backend
        .upload_f32(Shape::new(&[1, 4]).expect("k"), &k_data[12..16])
        .expect("k_dec");
    let v_dec = backend
        .upload_f32(Shape::new(&[1, 4]).expect("v"), &v_data[12..16])
        .expect("v_dec");
    let mut out_dec = backend
        .allocate_f32(Shape::new(&[1, 8]).expect("out"))
        .expect("out_dec");
    backend
        .causal_gqa(
            &mut out_dec,
            &q_dec,
            &k_dec,
            &v_dec,
            &mut kc,
            &mut vc,
            &mut cache_len,
            spec,
        )
        .expect("decode");
    assert_eq!(cache_len, 4);
    for &val in out_dec.as_slice() {
        assert!(
            (5.0..=12.0).contains(&val),
            "leaked older token into t=3: {val}"
        );
    }
}

#[test]
fn causal_gqa_long_rows_match_ordered_softmax_bits() -> minifield_engine_api::Result<()> {
    // Three new queries cross 511/512/513, move the window, or spill far into cached KV.
    let cases = [
        (510_usize, None),
        (514, Some(513_u32)),
        (1023, None),
        (4094, None),
    ];
    for (prefix, window) in cases {
        let rows = prefix + 3;
        let cache_bytes = rows as u64 * 4;
        let mut cpu = CpuBackend::new(
            1,
            ResourceLimits {
                max_allocation_bytes: cache_bytes,
                // K/V caches, appended K/V, query, output and only its staged copy.
                max_total_bytes: 2 * cache_bytes + (2 * 3 + 3 * 6) * 4,
                ..limits()
            },
        );
        let mut spec = GqaSpec::new(2, 1, 1)?;
        let mut keys: Vec<_> = [0.125, -0.25, 0.].into_iter().cycle().take(rows).collect();
        let mut values: Vec<_> = [1., -3., 0.5, 2.].into_iter().cycle().take(rows).collect();
        if let Some(size) = window {
            spec = spec.with_window(size)?;
            keys[..prefix + 1 - size as usize].fill(f32::MAX);
        }
        let cache = Shape::new(&[rows as u64, 1])?;
        let mut kc = cpu.upload_f32(cache, &keys)?;
        let mut vc = cpu.upload_f32(cache, &values)?;
        // The last key sets a new maximum for one head, not the other.
        keys[prefix..].copy_from_slice(&[-0.5, 0.25, 1.]);
        values[prefix..].copy_from_slice(&[4., -5., 6.]);
        let append = Shape::new(&[3, 1])?;
        let k = cpu.upload_f32(append, &keys[prefix..])?;
        let v = cpu.upload_f32(append, &values[prefix..])?;
        let shape = Shape::new(&[3, 2])?;
        let q = cpu.upload_f32(shape, &[2., -2., 1., -1., 2., -2.])?;
        let mut out = cpu.allocate_f32(shape)?;
        let mut len = prefix as u64;
        cpu.causal_gqa(&mut out, &q, &k, &v, &mut kc, &mut vc, &mut len, spec)?;
        assert_eq!(len, rows as u64);
        for (cache, expected) in [(&kc, &keys), (&vc, &values)] {
            for (actual, want) in cache.as_slice().iter().zip(expected) {
                assert_eq!(actual.to_bits(), want.to_bits());
            }
        }
        for (i, &query) in q.as_slice().iter().enumerate() {
            let end = prefix + i / 2 + 1;
            let start = window.map_or(0, |size| end.saturating_sub(size as usize));
            let scores = keys[start..end].iter().map(|key| query * key);
            let max = scores.clone().fold(f32::NEG_INFINITY, f32::max);
            let weights = scores.map(|score| (score - max).exp());
            let denom: f32 = weights.clone().sum();
            let expected = weights
                .zip(&values[start..end])
                .fold(0_f32, |sum, (w, v)| sum + (w / denom) * v);
            assert_eq!(out.as_slice()[i].to_bits(), expected.to_bits(), "{end}:{i}");
        }
    }
    Ok(())
}

#[test]
fn causal_gqa_window_straddles_cached_and_appended_heads() -> minifield_engine_api::Result<()> {
    let mut cpu = CpuBackend::new(1, limits());
    let spec = GqaSpec::new(4, 2, 5)?.with_window(2)?;
    let mut len = 2;
    let mut key_rows = [0.; 30];
    key_rows[..10].fill(f32::MAX); // A dot product with the masked row would overflow.
    let mut value_rows = [0.; 30];
    value_rows[10..20].copy_from_slice(&[1., 2., 3., 4., 5., 6., 7., 8., 9., 10.]);
    let mut keys = cpu.upload_f32(Shape::new(&[3, 10])?, &key_rows)?;
    let mut values = cpu.upload_f32(Shape::new(&[3, 10])?, &value_rows)?;
    let mut query = [0.; 20];
    query[0] = 2.;
    query[10] = -2.;
    let q = cpu.upload_f32(Shape::new(&[1, 20])?, &query)?;
    let k = cpu.upload_f32(Shape::new(&[1, 10])?, &[1000.; 10])?;
    let appended = [21., 22., 23., 24., 25., 26., 27., 28., 29., 30.];
    let v = cpu.upload_f32(Shape::new(&[1, 10])?, &appended)?;
    let mut out = cpu.allocate_f32(Shape::new(&[1, 20])?)?;
    cpu.causal_gqa(&mut out, &q, &k, &v, &mut keys, &mut values, &mut len, spec)?;

    // Score gaps underflow the smaller weight to zero; zero queries split it evenly.
    assert_eq!(&out.as_slice()[..5], &[21., 22., 23., 24., 25.]);
    assert_eq!(&out.as_slice()[5..10], &[11., 12., 13., 14., 15.]);
    assert_eq!(&out.as_slice()[10..15], &[6., 7., 8., 9., 10.]);
    assert_eq!(&out.as_slice()[15..], &[16., 17., 18., 19., 20.]);
    key_rows[20..].fill(1000.);
    value_rows[20..].copy_from_slice(&appended);
    assert_eq!(len, 3);
    assert_eq!(keys.as_slice(), &key_rows);
    assert_eq!(values.as_slice(), &value_rows);
    Ok(())
}

#[test]
#[allow(clippy::similar_names, clippy::too_many_lines)]
fn rms_norm_add_layer_norm_bias_gate_gelu_silu_and_conv2d() {
    let mut backend = CpuBackend::new(15, limits());

    // 1. rms_norm_add == residual + row_rms_norm(input, weight, eps)
    let res = backend
        .upload_f32(
            Shape::new(&[2, 4]).expect("s"),
            &[1.0, -2.0, 0.5, 3.0, -1.0, 0.0, 2.0, 4.0],
        )
        .expect("res");
    let inp = backend
        .upload_f32(
            Shape::new(&[2, 4]).expect("s"),
            &[0.5, 1.5, -1.0, 2.0, 3.0, -0.5, 1.0, -2.0],
        )
        .expect("inp");
    let w = backend
        .upload_f32(Shape::new(&[4]).expect("s"), &[1.2, 0.8, 1.5, 0.5])
        .expect("w");
    let mut norm_tmp = backend
        .allocate_f32(Shape::new(&[2, 4]).expect("s"))
        .expect("tmp");
    let mut ref_out = backend
        .allocate_f32(Shape::new(&[2, 4]).expect("s"))
        .expect("ref");
    let mut fused_out = backend
        .allocate_f32(Shape::new(&[2, 4]).expect("s"))
        .expect("fused");
    backend
        .row_rms_norm(&mut norm_tmp, &inp, &w, 1e-5)
        .expect("rms");
    backend.add(&mut ref_out, &res, &norm_tmp).expect("add");
    backend
        .rms_norm_add(&mut fused_out, &res, &inp, &w, 1e-5)
        .expect("rms_norm_add");
    assert_close(fused_out.as_slice(), ref_out.as_slice(), 1e-6);

    // 2. sigmoid_gate_heads
    let heads = PackedHeadSpec::new(2, 2).expect("heads");
    let gate = backend
        .upload_f32(Shape::new(&[2, 2]).expect("s"), &[0.0, 2.0, -2.0, 1.0])
        .expect("gate");
    let mut gated = backend
        .allocate_f32(Shape::new(&[2, 4]).expect("s"))
        .expect("gated");
    backend
        .sigmoid_gate_heads(&mut gated, &inp, &gate, heads)
        .expect("gate_heads");
    let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
    let expected_gated = [
        0.5 * sig(0.0),
        1.5 * sig(0.0),
        -sig(2.0),
        2.0 * sig(2.0),
        3.0 * sig(-2.0),
        -0.5 * sig(-2.0),
        1.0 * sig(1.0),
        -2.0 * sig(1.0),
    ];
    assert_close(gated.as_slice(), &expected_gated, 1e-6);

    // 3. layer_norm
    let bias = backend
        .upload_f32(Shape::new(&[4]).expect("s"), &[0.1, -0.2, 0.3, -0.4])
        .expect("bias");
    let ln_in = backend
        .upload_f32(Shape::new(&[1, 4]).expect("s"), &[1.0, 2.0, 3.0, 4.0])
        .expect("ln_in");
    let mut ln_out = backend
        .allocate_f32(Shape::new(&[1, 4]).expect("s"))
        .expect("ln_out");
    backend
        .layer_norm(&mut ln_out, &ln_in, &w, &bias, 1e-5)
        .expect("layer_norm");
    // mean = 2.5, var = 1.25
    let inv_std = (1.25_f32 + 1e-5_f32).sqrt().recip();
    let expected_ln = [
        (1.0 - 2.5) * inv_std * 1.2 + 0.1,
        (2.0 - 2.5) * inv_std * 0.8 - 0.2,
        (3.0 - 2.5) * inv_std * 1.5 + 0.3,
        (4.0 - 2.5) * inv_std * 0.5 - 0.4,
    ];
    assert_close(ln_out.as_slice(), &expected_ln, 1e-6);

    // 4. add_bias
    let mut biased = backend
        .allocate_f32(Shape::new(&[2, 4]).expect("s"))
        .expect("biased");
    backend
        .add_bias(&mut biased, &inp, &bias)
        .expect("add_bias");
    assert_close(
        biased.as_slice(),
        &[0.6, 1.3, -0.7, 1.6, 3.1, -0.7, 1.3, -2.4],
        1e-6,
    );

    // 5. gelu (covers Taylor |x|<=2, continued-fraction 2<|x|<6, and asymptotic |x|>=6)
    let gelu_xs = [-8.0_f32, -3.0, -1.0, 0.0, 0.5, 1.0, 3.0, 8.0];
    let gelu_in = backend
        .upload_f32(Shape::new(&[8]).expect("s"), &gelu_xs)
        .expect("gelu_in");
    let mut gelu_out = backend
        .allocate_f32(Shape::new(&[8]).expect("s"))
        .expect("gelu_out");
    backend.gelu(&mut gelu_out, &gelu_in).expect("gelu");
    let expected_gelu = [
        0.0_f32,
        -0.004_049_688_5,
        -0.158_655_26,
        0.0,
        0.345_731_23,
        0.841_344_7,
        2.995_950_2,
        8.0,
    ];
    assert_close(gelu_out.as_slice(), &expected_gelu, 1e-5);

    // 6. silu
    let mut silu_out = backend
        .allocate_f32(Shape::new(&[8]).expect("s"))
        .expect("silu_out");
    backend.silu(&mut silu_out, &gelu_in).expect("silu");
    let expected_silu: Vec<f32> = gelu_xs.iter().map(|&x| x / (1.0 + (-x).exp())).collect();
    assert_close(silu_out.as_slice(), &expected_silu, 1e-6);

    // 7. conv2d_3x3_stride2 (standard + SiLU and depthwise without SiLU)
    assert!(Conv2dStride2Spec::new(0, 1, 4, 4, false, false).is_err());
    assert!(Conv2dStride2Spec::new(2, 3, 4, 4, true, false).is_err());

    let std_spec = Conv2dStride2Spec::new(1, 1, 3, 3, false, true).expect("std_spec");
    assert_eq!(std_spec.out_height(), 2);
    assert_eq!(std_spec.out_width(), 2);
    let c_in = backend
        .upload_f32(
            std_spec.input_shape().expect("s"),
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        )
        .expect("c_in");
    let c_w = backend
        .upload_f32(std_spec.weight_shape().expect("s"), &[1.0; 9])
        .expect("c_w");
    let c_b = backend
        .upload_f32(Shape::new(&[1]).expect("s"), &[0.5])
        .expect("c_b");
    let mut c_out = backend
        .allocate_f32(std_spec.output_shape().expect("s"))
        .expect("c_out");
    backend
        .conv2d_3x3_stride2(&mut c_out, &c_in, &c_w, &c_b, std_spec)
        .expect("conv2d std");
    // (oh=0,ow=0): sum(1,2,4,5)+0.5=12.5; (0,1): sum(2,3,5,6)+0.5=16.5;
    // (1,0): sum(4,5,7,8)+0.5=24.5; (1,1): sum(5,6,8,9)+0.5=28.5
    let raw_std = [12.5_f32, 16.5, 24.5, 28.5];
    let want_std: Vec<f32> = raw_std.iter().map(|&x| x / (1.0 + (-x).exp())).collect();
    assert_close(c_out.as_slice(), &want_std, 1e-5);

    let dw_spec = Conv2dStride2Spec::new(2, 2, 2, 2, true, false).expect("dw_spec");
    assert_eq!(dw_spec.out_height(), 1);
    assert_eq!(dw_spec.out_width(), 1);
    let dw_in = backend
        .upload_f32(
            dw_spec.input_shape().expect("s"),
            &[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0],
        )
        .expect("dw_in");
    // Center tap (kh=1, kw=1) is 1.0 for ch0 and 2.0 for ch1, all others 0.
    let mut dw_w_vals = vec![0.0_f32; 18];
    dw_w_vals[4] = 1.0;
    dw_w_vals[9 + 4] = 2.0;
    let dw_w = backend
        .upload_f32(dw_spec.weight_shape().expect("s"), &dw_w_vals)
        .expect("dw_w");
    let dw_b = backend
        .upload_f32(Shape::new(&[2]).expect("s"), &[0.25, -1.0])
        .expect("dw_b");
    let mut dw_out = backend
        .allocate_f32(dw_spec.output_shape().expect("s"))
        .expect("dw_out");
    backend
        .conv2d_3x3_stride2(&mut dw_out, &dw_in, &dw_w, &dw_b, dw_spec)
        .expect("conv2d dw");
    // (oh=0,ow=0) center tap lands at (ih=0,iw=0): ch0 = 1.0*1.0 + 0.25 = 1.25; ch1 = 10.0*2.0 - 1.0 = 19.0
    assert_close(dw_out.as_slice(), &[1.25, 19.0], 1e-6);
}

#[test]
fn dense_linear_preserves_rounding_and_error_boundaries() -> minifield_engine_api::Result<()> {
    let mut cpu = CpuBackend::new(1, limits());
    let x = 1. + f32::EPSILON;
    let inputs = [[1., 1., x, 1.], [1., 1., x, 2.], [1., 1., x, -1.]];
    let input = cpu.upload_f32(Shape::new(&[3, 4])?, inputs.as_flattened())?;
    // Cancellation must precede the last add; (1 + eps) * (1 - eps) must round before adding -1.
    let cancel = [1e20, -1e20, 0., 1.];
    let product = [0., -1., 1. - f32::EPSILON, 0.];
    let scale = |s| [0., 0., 0., s];
    let weights = [
        cancel,
        product,
        scale(3.),
        scale(f32::MAX),
        scale(5.),
        scale(6.),
        scale(7.),
        scale(8.),
        cancel,
        product,
        scale(11.),
    ];
    let weight = cpu.upload_f32(Shape::new(&[11, 4])?, weights.as_flattened())?;
    let mut out = cpu.upload_f32(Shape::new(&[3, 11])?, &[-9.; 33])?;
    let error = cpu.linear(&mut out, &input, &weight).expect_err("overflow");
    let first = [1., 0., 3., f32::MAX, 5., 6., 7., 8., 1., 0., 11.];
    assert_eq!(&out.as_slice()[..11], &first);
    assert_eq!(&out.as_slice()[11..14], &[2., 0., 6.]);
    assert_eq!(&out.as_slice()[14..], &[-9.; 19]);

    let mut rows = VerificationStatus::independent(3);
    cpu.verify_linear(&mut out, &input, &weight, &mut rows)?;
    rows.check(0)?;
    assert_eq!(rows.check(1), Err(error));
    rows.check(2)?;
    let second = [2., 0., 6., 0., 10., 12., 14., 16., 2., 0., 22.];
    assert_eq!(&out.as_slice()[..11], &first);
    assert_eq!(&out.as_slice()[11..22], &second);
    assert_eq!(&out.as_slice()[22..], &first.map(|v| -v));
    Ok(())
}

#[test]
fn dense_linear_validates_empty_shapes_and_zeroes_empty_dots() -> minifield_engine_api::Result<()> {
    let mut cpu = CpuBackend::new(1, limits());
    for (rows, inner, columns) in [(0, 3, 9), (2, 3, 0), (2, 0, 9)] {
        let input = cpu.allocate_f32(Shape::new(&[rows, inner])?)?;
        let weight = cpu.allocate_f32(Shape::new(&[columns, inner])?)?;
        let mut wrong = cpu.allocate_f32(Shape::new(&[columns, rows])?)?;
        assert!(matches!(
            cpu.linear(&mut wrong, &input, &weight),
            Err(ExecutorError::InvalidShape(_))
        ));
        let values = if inner == 0 { &[7.; 18][..] } else { &[] };
        let mut out = cpu.upload_f32(Shape::new(&[rows, columns])?, values)?;
        cpu.linear(&mut out, &input, &weight)?;
        assert!(out.as_slice().iter().all(|v| v.to_bits() == 0));
    }
    Ok(())
}

#[test]
fn verification_dense_and_norm_preserve_first_error_per_token() -> minifield_engine_api::Result<()>
{
    let mut cpu = CpuBackend::new(1, limits());
    let shape = Shape::new(&[2, 4])?;
    let input = cpu.upload_f32(shape, &[0., 1., 0., 1., 0., 1., 1., 0.])?;
    let gain = cpu.upload_f32(Shape::new(&[2])?, &[f32::MAX, 1.])?;
    let heads = PackedHeadSpec::new(2, 2)?;
    let mut out = cpu.allocate_f32(shape)?;
    let mut status = VerificationStatus::default();
    let error = cpu
        .head_rms_norm(&mut out, &input, &gain, heads, 0.25)
        .expect_err("head overflow");
    cpu.verify_head_rms_norm(&mut out, &input, &gain, heads, 0.25, &mut status)?;
    status.check(0)?;
    assert_eq!(status.check(1), Err(error.clone()));
    let normalized = 0.75_f32.sqrt().recip();
    assert_close(
        &cpu.read_f32(&out)?[..4],
        &[0., normalized, 0., normalized],
        0.,
    );
    let weight = cpu.upload_f32(Shape::new(&[1, 4])?, &[0., 0., f32::MAX, 0.])?;
    let mut scores = cpu.allocate_f32(Shape::new(&[2, 1])?)?;
    let late = cpu.upload_f32(shape, &[0., 0., 0., 0., 0., 0., 2., 0.])?;
    cpu.verify_linear(&mut scores, &late, &weight, &mut status)?;
    assert_eq!(status.check(1), Err(error));
    let early = cpu.upload_f32(shape, &[0., 0., 2., 0., 0., 0., 0., 0.])?;
    let first = cpu
        .linear(&mut scores, &early, &weight)
        .expect_err("linear overflow");
    cpu.verify_linear(&mut scores, &early, &weight, &mut status)?;
    assert_eq!(status.check(0), Err(first.clone()));
    assert_eq!(status.check(1), Err(first));
    assert!(matches!(
        cpu.verify_linear(&mut scores, &early, &gain, &mut status),
        Err(ExecutorError::InvalidShape(_))
    ));
    cpu.linear(&mut scores, &input, &weight)?;
    assert_close(&cpu.read_f32(&scores)?, &[0., f32::MAX], 0.);
    Ok(())
}

#[test]
fn independent_rows_keep_serial_projection_and_cross_attention() -> minifield_engine_api::Result<()>
{
    let mut cpu = CpuBackend::new(2, limits());
    let shape = Shape::new(&[3, 1])?;
    let single = Shape::new(&[1, 1])?;
    let input = cpu.upload_f32(shape, &[f32::MAX, 1.25, -f32::MAX])?;
    let middle = cpu.upload_f32(single, &[1.25])?;
    let weight = cpu.upload_f32(single, &[2.])?;
    let mut out = cpu.allocate_f32(shape)?;
    let mut serial = cpu.allocate_f32(single)?;
    cpu.linear(&mut serial, &middle, &weight)?;
    let error = cpu.linear(&mut out, &input, &weight).expect_err("overflow");
    let mut rows = VerificationStatus::independent(3);
    cpu.verify_linear(&mut out, &input, &weight, &mut rows)?;
    assert_eq!(rows.check(0), Err(error.clone()));
    rows.check(1)?;
    assert_eq!(rows.check(2), Err(error.clone()));
    let scores = cpu.read_f32(&out)?;
    assert!(scores.iter().all(|score| score.is_finite()));
    assert_close(&scores[1..2], serial.as_slice(), 0.);
    let mut causal = VerificationStatus::default();
    cpu.verify_linear(&mut out, &input, &weight, &mut causal)?;
    assert_eq!(causal.check(1), Err(error.clone()));
    assert_eq!(causal.check(2), Err(error.clone()));

    let spec = GqaSpec::new(1, 1, 1)?;
    let cross = cpu
        .cross_gqa(&mut out, &input, &weight, &middle, spec)
        .expect_err("score overflow");
    let mut queries = VerificationStatus::independent(3);
    cpu.verify_cross_gqa(&mut out, &input, &weight, &middle, spec, &mut queries)?;
    assert_eq!(queries.check(0), Err(cross.clone()));
    queries.check(1)?;
    assert_eq!(queries.check(2), Err(cross.clone()));
    assert_close(&cpu.read_f32(&out)?, &[0., 1.25, 0.], 0.);
    rows.record(0, cross)?;
    assert_eq!(rows.check(0), Err(error));
    Ok(())
}

#[test]
fn independent_rows_validate_packed_pair_before_append() -> minifield_engine_api::Result<()> {
    use minifield_engine_api::{KvLayout, KvOps, KvOptions, KvPrecision, KvRead, KvWrite};
    let mut cpu = CpuBackend::new(
        2,
        ResourceLimits {
            max_allocation_bytes: 65536,
            max_total_bytes: 65536,
            ..limits()
        },
    );
    let layout = KvLayout::new(64, 2, 1, 64)?;
    let options = KvOptions {
        precision: KvPrecision::Int8G64,
        ..KvOptions::default()
    };
    let slot = cpu.reserve(layout, options)?;
    let other = cpu.reserve(layout, options)?;
    cpu.resize(&slot, 64)?;
    cpu.resize(&other, 64)?;
    let alias = slot.clone();
    let write = KvWrite {
        slot: &slot,
        layer: 0,
        start: 0,
        rows: 1,
        input_offset: 0,
    };
    let read = KvRead {
        slot: &alias,
        layer: 0,
        first_visible: 0,
        query_start: 0,
        rows: 1,
        query_offset: 0,
        output_offset: 0,
    };
    let shape = Shape::new(&[2, 64])?;
    let spec = GqaSpec::new(1, 1, 64)?;
    let query = cpu.upload_f32(shape, &[1.; 128])?;
    let key = cpu.upload_f32(shape, &[2.; 128])?;
    let value = cpu.upload_f32(shape, &[127.; 128])?;
    let mut out = cpu.upload_f32(shape, &[7.; 128])?;
    let qkv = [&query, &key, &value];
    let mut status = VerificationStatus::default();
    for (w, r) in [
        (KvWrite { rows: 2, ..write }, read),
        (write, KvRead { rows: 2, ..read }),
        (
            write,
            KvRead {
                query_start: 1,
                ..read
            },
        ),
        (write, KvRead { layer: 1, ..read }),
        (
            write,
            KvRead {
                slot: &other,
                ..read
            },
        ),
    ] {
        assert!(matches!(
            r.validate_decode_row(w),
            Err(ExecutorError::InvalidArgument(_))
        ));
        assert!(matches!(
            cpu.decode_int8_row(&mut out, qkv, w, r, spec, &mut status),
            Err(ExecutorError::InvalidArgument(_))
        ));
        status.check(0)?;
        assert!(read.validate(shape, shape, spec).is_err());
        assert_close(out.as_slice(), &[7.; 128], 0.);
    }
    read.validate_decode_row(write)?;
    cpu.decode_int8_row(&mut out, qkv, write, read, spec, &mut status)?;
    status.check(0)?;
    read.validate(shape, shape, spec)?;
    assert_close(&out.as_slice()[..64], &[127.; 64], 0.);
    assert_close(&out.as_slice()[64..], &[7.; 64], 0.);
    Ok(())
}

#[test]
fn independent_rows_packed_faults_clear_scratch_not_shape_errors()
-> minifield_engine_api::Result<()> {
    use minifield_engine_api::{KvLayout, KvOps, KvOptions, KvPrecision, KvRead, KvWrite};
    let mut cpu = CpuBackend::new(
        2,
        ResourceLimits {
            max_allocation_bytes: 65536,
            max_total_bytes: 65536,
            ..limits()
        },
    );
    let slot = cpu.reserve(
        KvLayout::new(64, 1, 1, 64)?,
        KvOptions {
            precision: KvPrecision::Int8G64,
            ..KvOptions::default()
        },
    )?;
    cpu.resize(&slot, 64)?;
    let write = KvWrite {
        slot: &slot,
        layer: 0,
        start: 0,
        rows: 1,
        input_offset: 0,
    };
    let read = KvRead {
        slot: &slot,
        layer: 0,
        first_visible: 0,
        query_start: 0,
        rows: 1,
        query_offset: 0,
        output_offset: 0,
    };
    let shape = Shape::new(&[1, 64])?;
    let spec = GqaSpec::new(1, 1, 64)?;
    let huge = cpu.upload_f32(shape, &[f32::MAX; 64])?;
    let key = cpu.upload_f32(shape, &[2.; 64])?;
    let value = cpu.upload_f32(shape, &[3.; 64])?;
    let mut out = cpu.upload_f32(shape, &[7.; 64])?;
    let mut status = VerificationStatus::default();
    let qkv = [&key, &huge, &value];
    let invalid = KvRead {
        output_offset: 1,
        ..read
    };
    assert!(
        cpu.decode_int8_row(&mut out, qkv, write, invalid, spec, &mut status)
            .is_err()
    );
    status.check(0)?;
    let scale_error = cpu
        .kv_append_int8(write, &huge, &value)
        .expect_err("scale overflow");
    cpu.decode_int8_row(&mut out, qkv, write, read, spec, &mut status)?;
    assert_eq!(status.check(0), Err(scale_error));
    assert_close(out.as_slice(), &[0.; 64], 0.);
    assert!(read.validate(shape, shape, spec).is_err());
    let mut status = VerificationStatus::default();
    cpu.decode_int8_row(
        &mut out,
        [&huge, &key, &value],
        write,
        read,
        spec,
        &mut status,
    )?;
    assert!(matches!(
        status.check(0),
        Err(ExecutorError::BackendFailure(_))
    ));
    assert_close(out.as_slice(), &[0.; 64], 0.);
    Ok(())
}

#[test]
fn verification_packed_projection_pair_and_fused_activation() -> minifield_engine_api::Result<()> {
    let mut cpu = CpuBackend::new(2, limits());
    let shape = Shape::new(&[2, 128])?;
    let mut data = [0.; 256];
    data[1] = 1.;
    data[128] = 2.;
    let input = cpu.upload_f32(shape, &data)?;
    let codes_shape = Shape::new(&[1, 128])?;
    let codes = cpu.upload_u8_classified(codes_shape, &[1; 128], AllocationClass::Weight)?;
    let scale = cpu.upload_f32(Shape::new(&[1, 1])?, &[f32::MAX])?;
    let unit = cpu.upload_f32(Shape::new(&[1, 1])?, &[1.])?;
    let mut a = cpu.allocate_f32(Shape::new(&[2, 1])?)?;
    let mut b = cpu.allocate_f32(Shape::new(&[2, 1])?)?;
    let error = cpu
        .packed_linear(&mut a, &input, &codes, &scale)
        .expect_err("packed overflow");
    let mut status = VerificationStatus::default();
    cpu.verify_packed_linear(&mut a, &input, &codes, &scale, &mut status)?;
    status.check(0)?;
    assert_eq!(status.check(1), Err(error.clone()));
    assert_eq!(cpu.read_f32(&a)?[0].to_bits(), f32::MAX.to_bits());
    let mut pair = VerificationStatus::default();
    cpu.verify_packed_linear_pair(
        &mut a, &mut b, &input, &codes, &scale, &codes, &unit, &mut pair,
    )?;
    pair.check(0)?;
    assert_eq!(pair.check(1), Err(error));
    assert_close(&cpu.read_f32(&b)?, &[1., 2.], 0.);
    let mut fused = VerificationStatus::default();
    cpu.verify_packed_swiglu_pair(&mut a, &input, &codes, &unit, &codes, &scale, &mut fused)?;
    fused.check(0)?;
    assert!(fused.check(1).is_err());
    let up = cpu.upload_f32(shape, &[f32::MAX; 256])?;
    for (values, scales) in [(&input, &scale), (&up, &unit)] {
        let mut down = VerificationStatus::default();
        let expected = cpu
            .packed_swiglu_linear(&mut a, &input, values, &codes, scales)
            .expect_err("down overflow");
        cpu.verify_packed_swiglu_linear(&mut a, &input, values, &codes, scales, &mut down)?;
        down.check(0)?;
        assert_eq!(down.check(1), Err(expected));
        assert!(cpu.read_f32(&a)?[0] > 0.);
    }
    let invalid = cpu.upload_u8_classified(codes_shape, &[128; 128], AllocationClass::Weight)?;
    assert!(matches!(
        cpu.verify_packed_linear(&mut a, &input, &invalid, &unit, &mut status),
        Err(ExecutorError::InvalidArgument(_))
    ));
    assert!(matches!(
        cpu.verify_packed_linear(&mut a, &input, &codes, &b, &mut status),
        Err(ExecutorError::InvalidShape(_))
    ));
    // Leave room for all operands, but not the 128-element activation scratch.
    let _held = cpu.allocate_f32(Shape::new(&[400])?)?;
    assert!(matches!(
        cpu.verify_packed_swiglu_linear(&mut a, &input, &up, &codes, &unit, &mut status),
        Err(ExecutorError::ResourceLimit(_))
    ));
    Ok(())
}

#[test]
fn verification_attention_error_uses_query_row_not_cache_offset() -> minifield_engine_api::Result<()>
{
    let mut cpu = CpuBackend::new(
        3,
        ResourceLimits {
            max_allocation_bytes: 8192,
            max_total_bytes: 16384,
            ..limits()
        },
    );
    let spec = GqaSpec::new(2, 1, 2)?;
    let shape = Shape::new(&[3, 4])?;
    let q = cpu.upload_f32(shape, &[1., 1., 1., 1., 1., 1., 2., 1., 1., 1., 1., 1.])?;
    let k = cpu.upload_f32(Shape::new(&[3, 2])?, &[0., 0., f32::MAX, 0., 0., 0.])?;
    let v = cpu.upload_f32(Shape::new(&[3, 2])?, &[2., 4., 6., 8., 9., 10.])?;
    let independent = VerificationStatus::independent(3);
    for mut status in [VerificationStatus::default(), independent] {
        let mut len = 511;
        let cache_shape = Shape::new(&[514, 2])?;
        let mut keys = cpu.upload_f32(cache_shape, &[-0.; 1028])?;
        let mut values = cpu.upload_f32(cache_shape, &[-0.; 1028])?;
        let mut out = cpu.upload_f32(shape, &[-1.; 12])?;
        let error = cpu
            .causal_gqa(&mut out, &q, &k, &v, &mut keys, &mut values, &mut len, spec)
            .expect_err("only the second head of row one overflows at key 513");
        assert!(matches!(error, ExecutorError::BackendFailure(_)));
        assert_eq!(len, 511);
        assert_eq!(out.as_slice(), &[-1.; 12]);
        for cache in [&keys, &values] {
            for x in cache.as_slice() {
                assert_eq!(x.to_bits(), (-0_f32).to_bits());
            }
        }
        cpu.verify_causal_gqa(
            &mut out,
            &q,
            &k,
            &v,
            &mut keys,
            &mut values,
            &mut len,
            spec,
            &mut status,
        )?;
        status.check(0)?;
        assert_eq!(status.check(1), Err(error.clone()));
        if status.is_independent() {
            status.check(2)?;
        } else {
            assert_eq!(status.check(2), Err(error));
        }
        let first = [2. / 512., 4. / 512.];
        assert_eq!(&out.as_slice()[..2], &first);
        assert_eq!(&out.as_slice()[2..4], &first);
        assert_eq!(&out.as_slice()[4..], &[6., 8., 0., 0., 6., 8., 6., 8.]);
    }
    Ok(())
}

#[test]
fn verification_convolution_stages_finite_gates_and_outputs() -> minifield_engine_api::Result<()> {
    let mut cpu = CpuBackend::new(4, limits());
    let spec = GatedShortConvSpec::new(1, 2)?;
    let kernel = cpu.upload_f32(Shape::new(&[1, 2])?, &[1., 1.])?;
    let mut out = cpu.allocate_f32(Shape::new(&[2, 1])?)?;
    for (gate, scale) in [(f32::MAX, 1.), (1., f32::MAX)] {
        let mut history = cpu.allocate_f32(Shape::new(&[1, 1])?)?;
        let input = cpu.upload_f32(Shape::new(&[2, 3])?, &[1., 2., 3., gate, scale, 2.])?;
        let mut status = VerificationStatus::default();
        let error = cpu
            .gated_short_convolution(&mut out, &input, &kernel, &mut history, spec)
            .expect_err("convolution overflow");
        cpu.verify_gated_short_convolution(
            &mut out,
            &input,
            &kernel,
            &mut history,
            spec,
            &mut status,
        )?;
        status.check(0)?;
        assert_eq!(status.check(1), Err(error));
        assert_eq!(cpu.read_f32(&out)?[0].to_bits(), 6_f32.to_bits());
        assert!(cpu.read_f32(&history)?[0].is_finite());
    }
    Ok(())
}
