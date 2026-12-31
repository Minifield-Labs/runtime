//! Checked temporal projections and continuous phase state. Only these
//! operations interpret each eight-byte U8 lane as a little-endian f64.

use crate::{
    BufferDescriptor, DType, ExecutorError, Result, Shape, TemporalWindowSpec, TensorLayout,
};

/// Operands for [`precise_temporal`](crate::InferenceOps::precise_temporal).
/// Input rows are F32 `[R,C]` or opaque U8 `[R,8*C]`. Weights and bias are
/// F32 `[O,K*C]` and `[O]`, with channels contiguous within each tap.
pub struct PreciseTemporal<'a, T> {
    pub input: &'a T,
    pub weight: &'a T,
    pub bias: &'a T,
    pub mode: PreciseMode<'a, T>,
}

/// Calculation and storage boundary for a [`PreciseTemporal`] step.
pub enum PreciseMode<'a, T> {
    /// Scale each weight row by its F32 `[O]` gain divided by its nonzero
    /// L2 norm. Apply biased cross-correlation and ELU in f64, writing
    /// little-endian f64 lanes to U8 `[window.output_rows(R),8*O]`.
    NormalizedElu {
        gain: &'a T,
        window: TemporalWindowSpec,
    },
    /// Require opaque input. Apply a one-tap affine map and absolute value
    /// in f64 before rounding once to F32 `[R,O]`.
    Absolute,
}

/// Logical dimensions of a temporal projection, not byte widths.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PreciseGeometry {
    pub rows: u64,
    pub channels: u64,
    pub output_rows: u64,
    pub outputs: u64,
    pub input_dtype: DType,
}

fn matrix(layout: TensorLayout) -> Result<(u64, u64)> {
    let shape = layout.shape();
    if shape.rank() != 2 || shape.dim(0)? == 0 || shape.dim(1)? == 0 {
        return Err(ExecutorError::InvalidShape("expected a nonempty matrix"));
    }
    if !layout.is_contiguous()? {
        return Err(ExecutorError::InvalidLayout("expected contiguous rows"));
    }
    Ok((shape.dim(0)?, shape.dim(1)?))
}

fn require(layout: TensorLayout, dtype: DType, dims: &[u64]) -> Result<()> {
    if layout.dtype() != dtype {
        return Err(ExecutorError::InvalidDType("unexpected temporal dtype"));
    }
    if layout.shape() != Shape::new(dims)? {
        return Err(ExecutorError::InvalidShape("temporal shape mismatch"));
    }
    if !layout.is_contiguous()? {
        return Err(ExecutorError::InvalidLayout("expected contiguous storage"));
    }
    Ok(())
}

fn lane_bytes(width: u64) -> Result<u64> {
    width
        .checked_mul(8)
        .ok_or(ExecutorError::Overflow("temporal row byte width"))
}

impl<T> PreciseTemporal<'_, T> {
    /// Check storage layouts and window arithmetic. Backends also check
    /// ownership, access, aliasing and device limits before dispatch.
    pub fn validate(
        &self,
        output: &T,
        descriptor: impl Fn(&T) -> BufferDescriptor,
    ) -> Result<PreciseGeometry> {
        let input = descriptor(self.input).layout;
        let (rows, width) = matrix(input)?;
        let input_dtype = input.dtype();
        let channels = match input_dtype {
            DType::F32 if matches!(self.mode, PreciseMode::NormalizedElu { .. }) => width,
            DType::U8 if width % 8 == 0 => width / 8,
            DType::U8 => return Err(ExecutorError::InvalidShape("partial f64 lane")),
            _ => return Err(ExecutorError::InvalidDType("invalid temporal input")),
        };
        let weight = descriptor(self.weight).layout;
        let outputs = weight.shape().dim(0)?;
        if outputs == 0 {
            return Err(ExecutorError::InvalidShape("empty temporal projection"));
        }
        require(descriptor(self.bias).layout, DType::F32, &[outputs])?;
        let output = descriptor(output).layout;
        let (output_rows, columns) = match self.mode {
            PreciseMode::NormalizedElu { gain, window } => {
                let count = window.output_rows(rows)?;
                require(descriptor(gain).layout, DType::F32, &[outputs])?;
                require(output, DType::U8, &[count, lane_bytes(outputs)?])?;
                (count, window.output_columns(channels)?)
            }
            PreciseMode::Absolute => {
                require(output, DType::F32, &[rows, outputs])?;
                (rows, channels)
            }
        };
        require(weight, DType::F32, &[outputs, columns])?;
        Ok(PreciseGeometry {
            rows,
            channels,
            output_rows,
            outputs,
            input_dtype,
        })
    }
}

/// Positive sample rate and samples per frame. Floating parameters must be
/// finite and nonnegative, with a positive divisor and finite noise scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HarmonicSpec {
    pub sample_rate: u32,
    pub hop: u32,
    pub voiced_threshold: f32,
    pub amplitude: f32,
    pub voiced_noise: f32,
    pub unvoiced_divisor: f32,
}

impl HarmonicSpec {
    pub fn validate(self) -> Result<()> {
        if self.sample_rate == 0
            || self.hop == 0
            || !self.voiced_threshold.is_finite()
            || self.voiced_threshold < 0.0
            || !self.amplitude.is_finite()
            || self.amplitude < 0.0
            || !self.voiced_noise.is_finite()
            || self.voiced_noise < 0.0
            || !self.unvoiced_divisor.is_finite()
            || self.unvoiced_divisor <= 0.0
            || !(self.amplitude / self.unvoiced_divisor).is_finite()
        {
            return Err(ExecutorError::InvalidArgument(
                "invalid harmonic parameters",
            ));
        }
        Ok(())
    }
}

/// Operands for [`harmonic_source`](crate::InferenceOps::harmonic_source).
/// Supply nonnegative F32 pitch `[F,1]`, F32 noise `[N,H]` and separate
/// U8 `[1,8*H]` buffers of little-endian f64 phases in `[0,1)`. A missing
/// prior starts at zero without reading `next`.
pub struct HarmonicSource<'a, T> {
    pub pitch: &'a T,
    pub noise: &'a T,
    pub prior: Option<&'a T>,
    pub next: &'a mut T,
    /// Absolute frame index of the first fresh pitch row.
    pub frame_offset: u64,
}

/// Checked source dimensions and absolute (not wrapped) sample clock.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HarmonicGeometry {
    pub frames: u64,
    pub partials: u64,
    pub noise_rows: u64,
    pub samples: u64,
    pub sample_offset: u64,
}

impl<T> HarmonicSource<'_, T> {
    /// Check parameters, layouts and the exclusive end of the sample range.
    /// Backends also check ownership, access, aliasing and device limits.
    pub fn validate(
        &self,
        output: &T,
        spec: HarmonicSpec,
        descriptor: impl Fn(&T) -> BufferDescriptor,
    ) -> Result<HarmonicGeometry> {
        spec.validate()?;
        let pitch = descriptor(self.pitch).layout;
        let noise = descriptor(self.noise).layout;
        let (frames, width) = matrix(pitch)?;
        let (noise_rows, partials) = matrix(noise)?;
        if pitch.dtype() != DType::F32 || noise.dtype() != DType::F32 {
            return Err(ExecutorError::InvalidDType("expected F32 pitch and noise"));
        }
        if width != 1 || partials > 1 << f32::MANTISSA_DIGITS {
            return Err(ExecutorError::InvalidShape(
                "invalid pitch or partial count",
            ));
        }
        let hop = u64::from(spec.hop);
        let samples = frames
            .checked_mul(hop)
            .ok_or(ExecutorError::Overflow("harmonic sample count"))?;
        // Increments are below one cycle per sample. Keep even the largest
        // whole-cycle count in this block exactly representable in f64.
        if samples > 1 << f64::MANTISSA_DIGITS {
            return Err(ExecutorError::Overflow("harmonic phase range"));
        }
        let sample_offset = self
            .frame_offset
            .checked_mul(hop)
            .ok_or(ExecutorError::Overflow("harmonic sample offset"))?;
        sample_offset
            .checked_add(samples)
            .ok_or(ExecutorError::Overflow("harmonic sample end"))?;
        let phase = [1, lane_bytes(partials)?];
        if let Some(prior) = self.prior {
            require(descriptor(prior).layout, DType::U8, &phase)?;
        }
        require(descriptor(self.next).layout, DType::U8, &phase)?;
        require(descriptor(output).layout, DType::F32, &[samples, partials])?;
        Ok(HarmonicGeometry {
            frames,
            partials,
            noise_rows,
            samples,
            sample_offset,
        })
    }
}
