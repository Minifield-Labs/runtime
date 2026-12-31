//! Out-of-place streaming operations. Both destinations are checked before enqueue.

use crate::{CudaBackend, CudaBuffer, kernels::Kernel, p, product};
use minifield_engine_api::{DType, DeltaSpec, DeltaStep, ExecutorError, FilterStep, Result, Shape};

impl CudaBackend {
    fn streaming_inputs(
        &self,
        output: &CudaBuffer,
        next: &CudaBuffer,
        inputs: &[&CudaBuffer],
    ) -> Result<()> {
        for input in inputs {
            self.check(input, DType::F32)?;
            p(Self::shape(input).element_count()?)?;
        }
        Self::distinct(output, inputs)?;
        Self::distinct(next, inputs)?;
        Self::distinct(output, &[next])
    }

    pub(super) fn dispatch_causal_filter(
        &self,
        output: &mut CudaBuffer,
        op: FilterStep<'_, CudaBuffer>,
    ) -> Result<()> {
        let FilterStep {
            raw,
            taps,
            prior,
            next,
        } = op;
        let rows = Self::shape(raw);
        let channels = rows.dim(1)?;
        let width = Self::shape(taps).dim(1)?;
        if rows.rank() != 2
            || rows.dim(0)? == 0
            || channels == 0
            || width == 0
            || Self::shape(taps) != Shape::new(&[channels, width])?
            || Self::shape(prior) != Shape::new(&[width - 1, channels])?
        {
            return Err(ExecutorError::InvalidShape(
                "CUDA causal filter geometry differs",
            ));
        }
        self.output(output, rows)?;
        self.output(next, Self::shape(prior))?;
        self.streaming_inputs(output, next, &[raw, taps, prior])?;
        let count = rows.element_count()?;
        let history = Self::shape(prior).element_count()?;
        let params = [p(count)?, p(history)?, p(channels)?, p(width)?];
        self.device.dispatch(
            Kernel::CausalDepthwiseSilu,
            &[output, raw, taps, prior],
            &params,
            count,
        )?;
        self.device.dispatch(
            Kernel::CausalFilterHistory,
            &[next, raw, prior],
            &params,
            history,
        )
    }

    pub(super) fn dispatch_gated_delta(
        &self,
        output: &mut CudaBuffer,
        op: DeltaStep<'_, CudaBuffer>,
        spec: DeltaSpec,
    ) -> Result<()> {
        let DeltaStep {
            filtered,
            step,
            mix,
            log_rate,
            step_bias,
            prior,
            next,
        } = op;
        let key = spec.key();
        let value = spec.value();
        let heads = u64::from(value.heads());
        let rows = Self::shape(filtered).dim(0)?;
        let gates = Shape::new(&[rows, heads])?;
        let per_head = Shape::new(&[heads])?;
        let state_rows = product(heads, u64::from(key.head_dim()))?;
        if rows == 0
            || Self::shape(filtered) != Shape::new(&[rows, spec.channels()])?
            || Self::shape(step) != gates
            || Self::shape(mix) != gates
            || Self::shape(log_rate) != per_head
            || Self::shape(step_bias) != per_head
            || Self::shape(prior) != Shape::new(&[state_rows, u64::from(value.head_dim())])?
        {
            return Err(ExecutorError::InvalidShape(
                "CUDA gated delta geometry differs",
            ));
        }
        self.output(output, Shape::new(&[rows, value.packed_width()?])?)?;
        self.output(next, Self::shape(prior))?;
        self.streaming_inputs(
            output,
            next,
            &[filtered, step, mix, log_rate, step_bias, prior],
        )?;
        let tiles = value.head_dim().div_ceil(32);
        let blocks = product(heads, u64::from(tiles))?;
        if blocks > i32::MAX as u64 {
            return Err(ExecutorError::ResourceLimit(
                "CUDA delta grid exceeds limit",
            ));
        }
        self.device.launch(
            Kernel::GatedDelta,
            &[
                output, next, filtered, step, mix, log_rate, step_bias, prior,
            ],
            &[
                p(rows)?,
                p(spec.channels())?,
                key.heads(),
                key.head_dim(),
                value.heads(),
                value.head_dim(),
                spec.l2_epsilon().to_bits(),
                tiles,
            ],
            [p(blocks)?, 1, 1],
            [32, 1, 1],
            0,
        )
    }
}
