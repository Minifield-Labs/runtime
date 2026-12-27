//! Checked dispatch for post-normalization, gating, projection and spatial operations.

use super::{Kernel, WgpuBackend, WgpuBuffer, element_groups, flat_grid, param32, params};
use minifield_engine_api::{
    Conv2dStride2Spec, ExecutorError, OperationKind, PackedHeadSpec, Result, Shape,
};

impl WgpuBackend {
    fn check_row_vector(
        &self,
        output: &WgpuBuffer,
        input: &WgpuBuffer,
        vector: &WgpuBuffer,
    ) -> Result<Shape> {
        self.check_f32_buffer(input)?;
        self.check_f32_buffer(vector)?;
        let shape = input.descriptor.layout.shape();
        if shape.rank() != 2 || vector.descriptor.layout.shape() != Shape::new(&[shape.dim(1)?])? {
            return Err(ExecutorError::InvalidShape(
                "expected rank-two input and one parameter per column",
            ));
        }
        self.check_output_shape(output, shape)?;
        Ok(shape)
    }

    /// Normalize the input before adding the unnormalized residual.
    pub fn rms_norm_add(
        &self,
        output: &mut WgpuBuffer,
        residual: &WgpuBuffer,
        input: &WgpuBuffer,
        weight: &WgpuBuffer,
        epsilon: f32,
    ) -> Result<()> {
        self.check_operation(OperationKind::RmsNormAdd)?;
        self.normalize_rows(Kernel::RmsNormAdd, output, input, weight, residual, epsilon)
    }

    /// Normalize each row by its population variance, then apply weight and bias.
    pub fn layer_norm(
        &self,
        output: &mut WgpuBuffer,
        input: &WgpuBuffer,
        weight: &WgpuBuffer,
        bias: &WgpuBuffer,
        epsilon: f32,
    ) -> Result<()> {
        self.check_operation(OperationKind::LayerNorm)?;
        self.normalize_rows(Kernel::LayerNorm, output, input, weight, bias, epsilon)
    }

    fn normalize_rows(
        &self,
        kernel: Kernel,
        output: &mut WgpuBuffer,
        input: &WgpuBuffer,
        weight: &WgpuBuffer,
        offset: &WgpuBuffer,
        epsilon: f32,
    ) -> Result<()> {
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(ExecutorError::InvalidArgument(
                "normalization epsilon must be finite and positive",
            ));
        }
        let shape = self.check_row_vector(output, input, weight)?;
        self.check_f32_buffer(offset)?;
        let offset_shape = if kernel == Kernel::RmsNormAdd {
            shape
        } else {
            weight.descriptor.layout.shape()
        };
        if offset.descriptor.layout.shape() != offset_shape {
            return Err(ExecutorError::InvalidShape(
                "normalization residual or bias shape mismatch",
            ));
        }
        let rows = shape.dim(0)?;
        let width = shape.dim(1)?;
        if width > 1 << 24 {
            return Err(ExecutorError::Unsupported(
                "normalization width exceeds exact f32 divisor range",
            ));
        }
        if rows == 0 || width == 0 {
            return Ok(());
        }
        param32(shape.element_count()?)?;
        self.device.dispatch(
            kernel,
            &[
                input.wgpu_buffer()?,
                weight.wgpu_buffer()?,
                offset.wgpu_buffer()?,
                output.wgpu_buffer()?,
            ],
            &params(&[param32(width)?, param32(rows)?, epsilon.to_bits(), 0]),
            flat_grid(rows)?,
        )
    }

    /// Broadcast one sigmoid gate per packed token and head.
    pub fn sigmoid_gate_heads(
        &self,
        output: &mut WgpuBuffer,
        input: &WgpuBuffer,
        gate: &WgpuBuffer,
        heads: PackedHeadSpec,
    ) -> Result<()> {
        self.check_operation(OperationKind::SigmoidGateHeads)?;
        self.check_f32_buffer(input)?;
        self.check_f32_buffer(gate)?;
        let shape = input.descriptor.layout.shape();
        let tokens = heads.validate_packed(shape)?;
        if gate.descriptor.layout.shape() != Shape::new(&[tokens, u64::from(heads.heads())])? {
            return Err(ExecutorError::InvalidShape(
                "sigmoid gate must have shape [tokens, heads]",
            ));
        }
        self.check_output_shape(output, shape)?;
        let elements = shape.element_count()?;
        if elements == 0 {
            return Ok(());
        }
        self.device.dispatch(
            Kernel::SigmoidGateHeads,
            &[
                input.wgpu_buffer()?,
                gate.wgpu_buffer()?,
                output.wgpu_buffer()?,
            ],
            &params(&[param32(elements)?, heads.head_dim(), 0, 0]),
            flat_grid(element_groups(elements))?,
        )
    }

    /// Add a column bias to every row of a matrix.
    pub fn add_bias(
        &self,
        output: &mut WgpuBuffer,
        input: &WgpuBuffer,
        bias: &WgpuBuffer,
    ) -> Result<()> {
        self.check_operation(OperationKind::AddBias)?;
        let shape = self.check_row_vector(output, input, bias)?;
        let elements = shape.element_count()?;
        if elements == 0 {
            return Ok(());
        }
        self.device.dispatch(
            Kernel::AddBias,
            &[
                input.wgpu_buffer()?,
                bias.wgpu_buffer()?,
                output.wgpu_buffer()?,
            ],
            &params(&[param32(elements)?, param32(shape.dim(1)?)?, 0, 0]),
            flat_grid(element_groups(elements))?,
        )
    }

    /// Apply the error-function form of GELU elementwise.
    pub fn gelu(&self, output: &mut WgpuBuffer, input: &WgpuBuffer) -> Result<()> {
        self.activation(output, input, OperationKind::Gelu)
    }

    /// Apply `SiLU` elementwise.
    pub fn silu(&self, output: &mut WgpuBuffer, input: &WgpuBuffer) -> Result<()> {
        self.activation(output, input, OperationKind::Silu)
    }

    fn activation(
        &self,
        output: &mut WgpuBuffer,
        input: &WgpuBuffer,
        operation: OperationKind,
    ) -> Result<()> {
        self.check_operation(operation)?;
        self.check_f32_buffer(input)?;
        let shape = input.descriptor.layout.shape();
        self.check_output_shape(output, shape)?;
        let elements = shape.element_count()?;
        if elements == 0 {
            return Ok(());
        }
        let silu = u32::from(operation == OperationKind::Silu);
        self.device.dispatch(
            Kernel::Activation,
            &[input.wgpu_buffer()?, output.wgpu_buffer()?],
            &params(&[param32(elements)?, silu, 0, 0]),
            flat_grid(element_groups(elements))?,
        )
    }

    /// Biased regular or depthwise 3x3 convolution, stride two and one-cell padding.
    pub fn conv2d_3x3_stride2(
        &self,
        output: &mut WgpuBuffer,
        input: &WgpuBuffer,
        weight: &WgpuBuffer,
        bias: &WgpuBuffer,
        spec: Conv2dStride2Spec,
    ) -> Result<()> {
        self.check_operation(OperationKind::Conv2dStride2)?;
        for (buffer, shape) in [
            (input, spec.input_shape()?),
            (weight, spec.weight_shape()?),
            (bias, Shape::new(&[u64::from(spec.out_channels())])?),
        ] {
            self.check_f32_buffer(buffer)?;
            if buffer.descriptor.layout.shape() != shape {
                return Err(ExecutorError::InvalidShape(
                    "convolution operand shape differs from descriptor",
                ));
            }
            param32(shape.element_count()?)?;
        }
        let shape = spec.output_shape()?;
        self.check_output_shape(output, shape)?;
        let elements = shape.element_count()?;
        self.device.dispatch(
            Kernel::Conv2dStride2,
            &[
                input.wgpu_buffer()?,
                weight.wgpu_buffer()?,
                bias.wgpu_buffer()?,
                output.wgpu_buffer()?,
            ],
            &params(&[
                spec.in_channels(),
                spec.height(),
                spec.width(),
                u32::from(spec.depthwise()),
                spec.out_height(),
                spec.out_width(),
                param32(elements)?,
                u32::from(spec.silu()),
            ]),
            flat_grid(element_groups(elements))?,
        )
    }
}
