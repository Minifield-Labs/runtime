use super::{WINDOWS, assert_close, limits};
use crate::CpuBackend;
use minifield_engine_api::{
    AllocationClass, CompletionPoll, DType, ExecutorError, HarmonicSource, HarmonicSpec,
    InferenceCompletion, InferenceOps, OperationKind, PreciseMode, PreciseTemporal,
    RangedWeightOps, Result, Shape, SignalActivation, TemporalWindowSpec, WeightChunk,
};

#[test]
fn opposite_pads_and_absolute_projection_keep_low_bits() -> Result<()> {
    let mut cpu = CpuBackend::new(7, limits());
    assert!(
        cpu.capabilities()
            .operations
            .contains(OperationKind::PreciseTemporal)
    );
    let input = cpu.upload_f32(Shape::new(&[2, 2])?, &[2., 1., -1., 3.])?;
    let direction = cpu.upload_f32(Shape::new(&[2, 4])?, &[1., 0., 0., 1., 0., 1., 1., 0.])?;
    let gains = cpu.upload_f32(Shape::new(&[2])?, &[2., -3.])?;
    let bias = cpu.upload_f32(Shape::new(&[2])?, &[0., -1.])?;
    let right = TemporalWindowSpec {
        kernel: 2,
        pad_left: 0,
        ..WINDOWS
    };
    let step = || PreciseTemporal {
        input: &input,
        weight: &direction,
        bias: &bias,
        mode: PreciseMode::NormalizedElu {
            gain: &gains,
            window: right,
        },
    };
    let shape = Shape::new(&[2, 16])?;
    let mut writer = cpu.begin_weight(shape, DType::U8)?;
    let mut fence = cpu.append_weight(&mut writer, 0, WeightChunk::U8(&[17; 32]))?;
    assert_eq!(fence.poll_step(), CompletionPoll::Ready(Ok(())));
    let mut frozen = cpu.finish_weight(writer)?;
    assert!(cpu.precise_temporal(&mut frozen, step()).is_err());
    assert_eq!(frozen.as_bytes(), &[17; 32]);
    let mut budget = limits();
    budget.max_allocation_bytes = 31;
    let mut limited = CpuBackend::new(8, budget);
    let scratch = AllocationClass::Scratch;
    assert!(InferenceOps::allocate_u8_classified(&mut limited, shape, scratch).is_err());
    assert_eq!(limited.resource_report().scratch_bytes, 0);
    let mut first = InferenceOps::allocate_u8_classified(&mut cpu, shape, scratch)?;
    cpu.precise_temporal(&mut first, step())?;
    let zero = cpu.upload_f32(Shape::new(&[2, 4])?, &[1., 0., 0., 0., 0., 0., 0., 0.])?;
    let invalid = PreciseTemporal {
        weight: &zero,
        ..step()
    };
    assert!(cpu.precise_temporal(&mut first, invalid).is_err());
    let root = std::f64::consts::SQRT_2;
    let expected = [
        5. * root,
        (-1_f64).exp_m1(),
        (-root).exp_m1(),
        (-9. / root - 1.).exp_m1(),
    ];
    for (&bytes, want) in first.as_bytes().as_chunks::<8>().0.iter().zip(expected) {
        assert!((f64::from_le_bytes(bytes) - want).abs() < 2e-15);
    }

    let scalar = Shape::new(&[1])?;
    let tiny = f32::EPSILON / 2.;
    let mut second = cpu.allocate_u8_classified(Shape::new(&[2, 8])?, AllocationClass::Scratch)?;
    let left = TemporalWindowSpec {
        pad_left: 1,
        pad_right: 0,
        ..right
    };
    let weight = cpu.upload_f32(Shape::new(&[1, 4])?, &[0., 1., 1., 0.])?;
    let scale = cpu.upload_f32(scalar, &[3.])?;
    let offset = cpu.upload_f32(scalar, &[tiny])?;
    cpu.precise_temporal(
        &mut second,
        PreciseTemporal {
            input: &first,
            weight: &weight,
            bias: &offset,
            mode: PreciseMode::NormalizedElu {
                gain: &scale,
                window: left,
            },
        },
    )?;
    let mut out = cpu.allocate_f32(Shape::new(&[2, 1])?)?;
    let projection = cpu.upload_f32(Shape::new(&[1, 1])?, &[-1.])?;
    let shift = cpu.upload_f32(scalar, &[15.])?;
    cpu.precise_temporal(
        &mut out,
        PreciseTemporal {
            input: &second,
            weight: &projection,
            bias: &shift,
            mode: PreciseMode::Absolute,
        },
    )?;
    // Rounding the intermediate to F32 before cancellation would give zero.
    assert!((out.as_slice()[0] - tiny).abs() < 1e-14);
    let last = ((expected[1] + expected[2]) * 3. / root + f64::from(tiny)).exp_m1();
    assert!((f64::from(out.as_slice()[1]) - (15. - last)).abs() < 5e-7);
    Ok(())
}

#[test]
fn threshold_phase_and_absolute_table_cursor_survive_replay() -> Result<()> {
    let mut cpu = CpuBackend::new(2, limits());
    assert!(
        cpu.capabilities()
            .operations
            .contains(OperationKind::HarmonicSource)
    );
    let spec = HarmonicSpec {
        sample_rate: 8,
        hop: 3,
        voiced_threshold: 2.,
        amplitude: 0.5,
        voiced_noise: 0.125,
        unvoiced_divisor: 2.,
    };
    let table = [1., -2., 3., -4., 5., -6., 7., -8.];
    let noise = cpu.upload_f32(Shape::new(&[4, 2])?, &table)?;
    let head = cpu.upload_f32(Shape::new(&[1, 1])?, &[2.])?;
    let phase = Shape::new(&[1, 16])?;
    let mut saved = cpu.upload_u8_classified(phase, &[255; 16], AllocationClass::Cache)?;
    let mut first = cpu.allocate_f32(Shape::new(&[3, 2])?)?;
    cpu.harmonic_source(
        &mut first,
        HarmonicSource {
            pitch: &head,
            noise: &noise,
            prior: None,
            next: &mut saved,
            frame_offset: 0,
        },
        spec,
    )?;
    assert_close(first.as_slice(), &[0.25, -0.5, 0.75, -1., 1.25, -1.5], 0.);
    let pitch = cpu.upload_f32(Shape::new(&[2, 1])?, &[2_f32.next_up(), 5.])?;
    let shape = Shape::new(&[6, 2])?;
    let mut output = cpu.upload_f32(shape, &[-3.; 12])?;
    let mut next = cpu.upload_u8_classified(phase, &[11; 16], AllocationClass::Branch)?;
    let run = |cpu: &CpuBackend, dst: &mut _, state: &mut _, frame_offset| {
        cpu.harmonic_source(
            dst,
            HarmonicSource {
                pitch: &pitch,
                noise: &noise,
                prior: Some(&saved),
                next: state,
                frame_offset,
            },
            spec,
        )
    };
    cpu.request_cancel();
    assert_eq!(
        run(&cpu, &mut output, &mut next, 1),
        Err(ExecutorError::Cancelled)
    );
    cpu.clear_cancel();
    assert!(run(&cpu, &mut output, &mut next, u64::MAX / 3).is_err());
    assert_close(output.as_slice(), &[-3.; 12], 0.);
    assert_eq!(next.as_bytes(), &[11; 16]);
    run(&cpu, &mut output, &mut next, 1)?;
    let delta = 3. * f64::from(f32::EPSILON) / 4.;
    let phases = [
        [0.5 + delta, 2. * delta],
        [0.375 + delta, 0.75 + 2. * delta],
    ];
    for (i, &actual) in output.as_slice().iter().enumerate() {
        let angle = phases[i / 6][i % 2] * std::f64::consts::TAU;
        let expected = 0.5 * angle.sin() + f64::from(table[(6 + i) % 8]) / 8.;
        assert!((f64::from(actual) - expected).abs() < 1e-7);
    }
    for (&bytes, want) in next.as_bytes().as_chunks::<8>().0.iter().zip(phases[1]) {
        assert_eq!(bytes, want.to_le_bytes());
    }
    let mut replay = cpu.allocate_f32(shape)?;
    let mut restored = cpu.allocate_u8_classified(phase, AllocationClass::Branch)?;
    run(&cpu, &mut replay, &mut restored, 1)?;
    assert_eq!(output.as_slice(), replay.as_slice());
    assert_eq!(next.as_bytes(), restored.as_bytes());
    cpu.signal_rows(&mut replay, &output, SignalActivation::Tanh)?;
    assert!((replay.as_slice()[0] - 0.703_905_46).abs() < 1e-6);
    Ok(())
}
