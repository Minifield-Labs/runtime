//! Geometry and shared coefficients for centered real transforms.

use crate::{DType, ExecutorError, Result};

/// Even transform length `N` and frame spacing `0 < hop < N` in samples.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CenteredSpectrumSpec {
    pub fft_size: u32,
    pub hop: u32,
}

impl CenteredSpectrumSpec {
    /// Bound the direct transform's quadratic work per frame and keep the
    /// three-column F32 plan within 12 KiB.
    pub const MAX_FFT_SIZE: u32 = 1024;

    /// Shape of the periodic Hann and complex root table.
    pub fn plan_shape(self) -> Result<[u64; 2]> {
        if !(2..=Self::MAX_FFT_SIZE).contains(&self.fft_size)
            || !self.fft_size.is_multiple_of(2)
            || !(1..self.fft_size).contains(&self.hop)
        {
            return Err(ExecutorError::InvalidArgument(
                "invalid centered transform size or hop",
            ));
        }
        Ok([u64::from(self.fft_size), 3])
    }

    /// Build once for both operations. Row `n` contains the window, cosine
    /// and positive sine at `2*pi*n/N`. Bin `k` uses root row `(k*n) % N`.
    pub fn coefficients(self) -> Result<Vec<f32>> {
        let [size, columns] = self.plan_shape()?;
        let count = usize::try_from(size * columns)
            .map_err(|_| ExecutorError::Overflow("centered plan length"))?;
        let mut plan = Vec::new();
        plan.try_reserve_exact(count)
            .map_err(|_| ExecutorError::ResourceLimit("centered plan allocation"))?;
        for n in 0..self.fft_size {
            let angle = std::f64::consts::TAU * f64::from(n) / f64::from(self.fft_size);
            let (sin, cos) = angle.sin_cos();
            #[expect(
                clippy::cast_possible_truncation,
                reason = "round each bounded coefficient once to the F32 plan format"
            )]
            let row = [0.5 - 0.5 * cos, cos, sin].map(|value| value as f32);
            plan.extend_from_slice(&row);
        }
        Ok(plan)
    }

    /// Check the reflected `[samples,1]` input and return the Cartesian
    /// spectrum shape. Include the end frame when `hop` divides `samples`.
    pub fn spectrum_shape(self, samples: u64) -> Result<[u64; 2]> {
        let [size, _] = self.plan_shape()?;
        if samples <= size / 2 {
            return Err(ExecutorError::InvalidShape(
                "not enough samples for reflection",
            ));
        }
        let frames = (samples / u64::from(self.hop))
            .checked_add(1)
            .ok_or(ExecutorError::Overflow("centered frame count"))?;
        check_extents(samples, frames, size + 2)?;
        Ok([frames, size + 2])
    }

    /// Check log-magnitude/phase rows `[frames,N+2]` and return the shape
    /// after cropping half a window from each end of the overlap sum.
    pub fn waveform_shape(self, frames: u64, magnitude_limit: f32) -> Result<[u64; 2]> {
        let [size, _] = self.plan_shape()?;
        if frames < 2 {
            return Err(ExecutorError::InvalidShape(
                "centered synthesis needs at least two frames",
            ));
        }
        if !magnitude_limit.is_finite() || magnitude_limit <= 0.0 {
            return Err(ExecutorError::InvalidArgument("invalid magnitude limit"));
        }
        let samples = (frames - 1)
            .checked_mul(u64::from(self.hop))
            .ok_or(ExecutorError::Overflow("centered sample count"))?;
        check_extents(samples, frames, size + 2)?;
        Ok([samples, 1])
    }
}

fn check_extents(samples: u64, frames: u64, columns: u64) -> Result<()> {
    frames
        .checked_mul(columns)
        .and_then(|elements| elements.max(samples).checked_mul(DType::F32.byte_width()))
        .ok_or(ExecutorError::Overflow("centered transform byte extent"))?;
    Ok(())
}
