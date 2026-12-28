//! Finite operations for complete-sequence, segment-isolated encoders.

use crate::{ExecutorError, GatedShortConvSpec, GqaSpec, InferenceOps, Result, Shape};

/// A packed sequence's nonzero segment labels. Zero marks padding.
///
/// Each active label occupies one contiguous run. This makes restarting rotary
/// positions and independent-sequence convolution padding unambiguous.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EncoderSegments {
    ids: Vec<u32>,
    positions: Vec<u64>,
}

impl EncoderSegments {
    pub fn new(ids: Vec<u32>) -> Result<Self> {
        let mut seen = std::collections::BTreeSet::new();
        let mut previous = 0;
        let mut position = 0_u64;
        let mut positions = Vec::new();
        positions.try_reserve_exact(ids.len()).map_err(|_| {
            ExecutorError::ResourceLimit("encoder segment positions allocation failed")
        })?;
        for &id in &ids {
            if id != previous {
                if id != 0 && !seen.insert(id) {
                    return Err(ExecutorError::InvalidArgument(
                        "encoder segment labels must occupy contiguous runs",
                    ));
                }
                position = 0;
            }
            positions.push(position);
            position = if id == 0 {
                0
            } else {
                position.checked_add(1).ok_or(ExecutorError::Overflow(
                    "encoder segment position overflows u64",
                ))?
            };
            previous = id;
        }
        Ok(Self { ids, positions })
    }

    pub fn single(tokens: usize) -> Result<Self> {
        let mut ids = Vec::new();
        ids.try_reserve_exact(tokens).map_err(|_| {
            ExecutorError::ResourceLimit("encoder segment labels allocation failed")
        })?;
        ids.resize(tokens, 1);
        Self::new(ids)
    }

    #[must_use]
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    #[must_use]
    pub fn positions(&self) -> &[u64] {
        &self.positions
    }

    /// Check the channel dimensions shared by the two GLU lanes and the
    /// depthwise kernel. Return the unpadded time-major output shape.
    pub fn glu_convolution_shape(
        &self,
        projection: Shape,
        kernel: Shape,
        parameters: Shape,
        epsilon: f32,
    ) -> Result<Shape> {
        let channels = kernel.dim(0)?;
        let lanes = channels
            .checked_mul(2)
            .ok_or(ExecutorError::Overflow("GLU width"))?;
        let time = self.ids.len() as u64;
        if kernel.rank() != 2
            || channels == 0
            || kernel.dim(1)? == 0
            || !epsilon.is_finite()
            || epsilon <= 0.0
            || parameters != Shape::new(&[5, channels])?
            || projection != Shape::new(&[time, lanes])?
        {
            return Err(ExecutorError::InvalidShape(
                "invalid GLU convolution geometry",
            ));
        }
        Shape::new(&[time, channels])
    }

    pub fn validate_tokens(&self, tokens: u64) -> Result<()> {
        if u64::try_from(self.ids.len())
            .map_err(|_| ExecutorError::Overflow("encoder segment count exceeds u64"))?
            != tokens
        {
            return Err(ExecutorError::InvalidShape(
                "encoder segments must match the token count",
            ));
        }
        Ok(())
    }
}

/// Complete-sequence operations, separate from causal cache mutation.
pub trait EncoderOps: InferenceOps {
    /// Noncausal GQA, attending only within the query's active segment.
    /// A [`GqaSpec`] window `w` excludes keys at distance `w` or more in either
    /// direction. Excluded keys and values contribute nothing to the softmax
    /// or output. Inputs use packed head layouts; inactive query rows are zero.
    fn bidirectional_gqa(
        &self,
        output: &mut Self::Buffer,
        query: &Self::Buffer,
        key: &Self::Buffer,
        value: &Self::Buffer,
        segments: &EncoderSegments,
        spec: GqaSpec,
    ) -> Result<()>;

    /// Centered depthwise convolution of a GLU projection `[T,2C]`. The left
    /// half is gated by the sigmoid of the right half before convolution.
    /// Kernel `[C,K]` is in increasing time order. Parameters `[5,C]` contain
    /// convolution bias, running mean, running variance, gain and offset.
    /// Apply inference batch normalization, then `SiLU`. Masked rows are zero.
    fn centered_glu_convolution(
        &self,
        output: &mut Self::Buffer,
        projection: &Self::Buffer,
        kernel: &Self::Buffer,
        parameters: &Self::Buffer,
        segments: &EncoderSegments,
        epsilon: f32,
    ) -> Result<()> {
        let _ = (output, projection, kernel, parameters, segments, epsilon);
        Err(ExecutorError::Unsupported(
            "centered GLU convolution is unsupported",
        ))
    }

    /// `C[t] * sum_j kernel[j] * B[t+j-width/2] * V[t+j-width/2]`.
    /// Padding and other segments contribute zero. Even-width kernels use
    /// floor(width/2) left padding and crop the extra output row on the right.
    fn centered_gated_convolution(
        &self,
        output: &mut Self::Buffer,
        projection: &Self::Buffer,
        kernel: &Self::Buffer,
        segments: &EncoderSegments,
        spec: GatedShortConvSpec,
    ) -> Result<()>;
}
