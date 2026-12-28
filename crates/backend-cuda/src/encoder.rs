//! Complete-sequence attention and centered convolution on native CUDA.

use crate::{CudaBackend, CudaBuffer, kernels::Kernel, p, product};
use minifield_engine_api::{
    DType, EncoderOps, EncoderSegments, ExecutorError, GatedShortConvSpec, GqaSpec, Result, Shape,
};

impl EncoderOps for CudaBackend {
    fn bidirectional_gqa(
        &self,
        output: &mut CudaBuffer,
        query: &CudaBuffer,
        key: &CudaBuffer,
        value: &CudaBuffer,
        segments: &EncoderSegments,
        spec: GqaSpec,
    ) -> Result<()> {
        for b in [query, key, value] {
            self.check(b, DType::F32)?;
        }
        let tokens = spec
            .query_heads()
            .validate_packed(query.descriptor.layout.shape())?;
        for b in [key, value] {
            if spec
                .key_value_heads()
                .validate_packed(b.descriptor.layout.shape())?
                != tokens
            {
                return Err(ExecutorError::InvalidShape(
                    "CUDA encoder GQA token counts differ",
                ));
            }
        }
        segments.validate_tokens(tokens)?;
        self.output(output, query.descriptor.layout.shape())?;
        Self::distinct(output, &[query, key, value])?;
        let staged = self.stage_u32(segments.ids())?;
        self.attention(
            output,
            query,
            key,
            value,
            &staged,
            tokens,
            tokens,
            0,
            spec,
            crate::operations::AttentionMode::Segmented,
        )
    }

    fn centered_glu_convolution(
        &self,
        output: &mut CudaBuffer,
        projection: &CudaBuffer,
        kernel: &CudaBuffer,
        parameters: &CudaBuffer,
        segments: &EncoderSegments,
        epsilon: f32,
    ) -> Result<()> {
        for buf in [projection, kernel, parameters] {
            self.check(buf, DType::F32)?;
            p(buf.descriptor.layout.shape().element_count()?)?;
        }
        let filter = kernel.descriptor.layout.shape();
        let shape = segments.glu_convolution_shape(
            projection.descriptor.layout.shape(),
            filter,
            parameters.descriptor.layout.shape(),
            epsilon,
        )?;
        let taps = filter.dim(1)?;
        self.output(output, shape)?;
        let time = shape.dim(0)?;
        let h = shape.dim(1)?;
        Self::distinct(output, &[projection, kernel, parameters])?;
        if time == 0 {
            return Ok(());
        }
        let staged = self.stage_u32(segments.ids())?;
        self.device.dispatch(
            Kernel::CenteredGluConv,
            &[output, projection, kernel, parameters, &staged],
            &[p(time)?, p(h)?, p(taps)?, epsilon.to_bits()],
            product(time, h)?,
        )
    }

    fn centered_gated_convolution(
        &self,
        output: &mut CudaBuffer,
        projection: &CudaBuffer,
        kernel: &CudaBuffer,
        segments: &EncoderSegments,
        spec: GatedShortConvSpec,
    ) -> Result<()> {
        self.check(projection, DType::F32)?;
        self.check(kernel, DType::F32)?;
        let s = projection.descriptor.layout.shape();
        let h = u64::from(spec.hidden());
        let w = u64::from(spec.width());
        if s.rank() != 2
            || s.dim(1)? != product(h, 3)?
            || kernel.descriptor.layout.shape() != Shape::new(&[h, w])?
        {
            return Err(ExecutorError::InvalidShape(
                "CUDA centered convolution geometry differs",
            ));
        }
        if s.dim(0)?.checked_add(w).is_none_or(|n| n > i32::MAX as u64) {
            return Err(ExecutorError::ResourceLimit(
                "CUDA convolution signed tap range exceeded",
            ));
        }
        segments.validate_tokens(s.dim(0)?)?;
        self.output(output, Shape::new(&[s.dim(0)?, h])?)?;
        Self::distinct(output, &[projection, kernel])?;
        let staged = self.stage_u32(segments.ids())?;
        self.device.dispatch(
            Kernel::CenteredConv,
            &[output, projection, kernel, &staged],
            &[p(s.dim(0)?)?, spec.hidden(), spec.width()],
            product(s.dim(0)?, h)?,
        )
    }
}
