use super::{assert_close, limits};
use crate::CpuBackend;
use minifield_engine_api::{CenteredSpectrumSpec, InferenceOps, OperationKind, Result, Shape};

#[test]
fn reflected_impulses_and_periodic_dc() -> Result<()> {
    let mut cpu = CpuBackend::new(7, limits());
    let operations = cpu.capabilities().operations;
    assert!(operations.contains(OperationKind::CenteredSpectrum));
    let spec = CenteredSpectrumSpec {
        fft_size: 6,
        hop: 2,
    };
    let plan = cpu.upload_f32(Shape::new(&[6, 3])?, &spec.coefficients()?)?;
    let shape = Shape::new(&[6, 1])?;
    let input = cpu.upload_f32(shape, &[0., 1., 0., 0., -1., 0.])?;
    let mut out = cpu.allocate_f32(Shape::new(&[4, 8])?)?;
    cpu.centered_spectrum(&mut out, &input, &plan, spec)?;
    let r = 3_f32.sqrt() / 2.;
    let expected = [
        [1.5, -0.75, -0.75, 1.5, 0., 0., 0., 0.],
        [0.5, -0.5, -0.25, 1., 0., -r, r / 2., 0.],
        [-1.25, 0.875, -0.875, 1.25, 0., -r / 4., -r / 4., 0.],
        [-1.25, 0.875, -0.875, 1.25, 0., r / 4., r / 4., 0.],
    ];
    assert_close(out.as_slice(), expected.as_flattened(), 1e-6);
    let constant = cpu.upload_f32(shape, &[1.; 6])?;
    cpu.centered_spectrum(&mut out, &constant, &plan, spec)?;
    let dc = [3., -1.5, 0., 0., 0., 0., 0., 0.];
    let wrong = cpu.upload_f32(Shape::new(&[3, 6])?, &spec.coefficients()?)?;
    assert!(
        cpu.centered_spectrum(&mut out, &input, &wrong, spec)
            .is_err()
    );
    assert_close(out.as_slice(), [dc; 4].as_flattened(), 1e-6);
    Ok(())
}

#[test]
fn polar_overlap_and_center_crop() -> Result<()> {
    let mut cpu = CpuBackend::new(7, limits());
    let operations = cpu.capabilities().operations;
    assert!(operations.contains(OperationKind::CenteredWaveform));
    let spec = CenteredSpectrumSpec {
        fft_size: 6,
        hop: 4,
    };
    let shape = Shape::new(&[6, 3])?;
    let plan = cpu.upload_f32(shape, &spec.coefficients()?)?;
    let rows = [1_f32, 0.5, 2.].map(|dc| [dc.ln(), f32::MAX, -f32::MAX, 0., 0.3, 1.2, 0., 0.8]);
    let mut input = cpu.upload_f32(Shape::new(&[3, 8])?, rows.as_flattened())?;
    let mut out = cpu.allocate_f32(Shape::new(&[8, 1])?)?;
    let empty = cpu.allocate_f32(shape)?;
    assert!(
        cpu.centered_waveform(&mut out, &input, &empty, spec, 2.)
            .is_err()
    );
    cpu.centered_waveform(&mut out, &input, &plan, spec, 2.)?;
    // Interior bin and its mirror have magnitude two. Only real endpoint parts survive.
    let frame = |dc: f32, n: f32| {
        let angle = std::f32::consts::PI * n / 3.;
        (dc * 0.3_f32.sin().cos()
            + 4. * (angle + 1.2_f32.sin()).cos()
            + (3. * angle).cos() * 0.8_f32.sin().cos())
            / 6.
    };
    // The only two nonzero windows at a shared sample are both 1/4.
    let expected = [
        frame(1., 3.),
        frame(1., 4.) / 0.75,
        2. * (frame(1., 5.) + frame(0.5, 1.)),
        frame(0.5, 2.) / 0.75,
        frame(0.5, 3.),
        frame(0.5, 4.) / 0.75,
        2. * (frame(0.5, 5.) + frame(2., 1.)),
        frame(2., 2.) / 0.75,
    ];
    assert_close(out.as_slice(), &expected, 2e-6);
    input.values[0] = f32::MAX;
    input.values[23] = f32::INFINITY;
    assert!(
        cpu.centered_waveform(&mut out, &input, &plan, spec, 2.)
            .is_err()
    );
    assert_close(out.as_slice(), &expected, 2e-6);
    Ok(())
}
