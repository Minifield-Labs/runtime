//! Device-only selection, indexed projections and reduction.

use super::Format;
use crate::{CudaBackend, CudaBuffer, kernels::Kernel, p, product};
use minifield_engine_api::{
    BankRef, DType, ExecutorError, IndexedRows, Result, RouterSpec, Routes, RoutesMut, Shape,
};

fn grid(blocks: u64) -> Result<[u32; 3]> {
    if blocks > i32::MAX as u64 {
        return Err(ExecutorError::ResourceLimit("CUDA routing grid"));
    }
    Ok([p(blocks)?, 1, 1])
}

impl CudaBackend {
    fn route_matrix(&self, buffer: &CudaBuffer) -> Result<(u32, u32)> {
        self.check(buffer, DType::F32)?;
        let shape = Self::shape(buffer);
        if shape.rank() != 2 || shape.dim(0)? == 0 || shape.dim(1)? == 0 {
            return Err(ExecutorError::InvalidShape(
                "CUDA routing requires nonempty matrices",
            ));
        }
        Ok((p(shape.dim(0)?)?, p(shape.dim(1)?)?))
    }

    fn route_outputs(
        &self,
        out: &CudaBuffer,
        fault: &CudaBuffer,
        inputs: &[&CudaBuffer],
    ) -> Result<()> {
        self.output(fault, Shape::new(&[1])?)?;
        Self::distinct(fault, inputs)?;
        Self::distinct(out, inputs)?;
        Self::distinct(out, &[fault])
    }

    pub(super) fn dispatch_softmax_topk(
        &self,
        dst: RoutesMut<'_, CudaBuffer>,
        logits: &CudaBuffer,
        spec: RouterSpec,
    ) -> Result<()> {
        let RoutesMut { ids, probs, fault } = dst;
        let (rows, experts) = self.route_matrix(logits)?;
        if experts != spec.experts() {
            return Err(ExecutorError::InvalidShape(
                "CUDA router logits width differs",
            ));
        }
        let shape = Shape::new(&[u64::from(rows), u64::from(spec.selected())])?;
        self.output(ids, shape)?;
        self.output(probs, shape)?;
        Self::distinct(probs, &[logits])?;
        self.route_outputs(ids, fault, &[logits, probs])?;
        self.device.launch(
            Kernel::SoftmaxTopk,
            &[ids, probs, fault, logits],
            &[experts, spec.selected()],
            grid(u64::from(rows))?,
            [32, 1, 1],
            0,
        )
    }

    pub(super) fn dispatch_indexed_linear(
        &self,
        out: &mut CudaBuffer,
        x: &CudaBuffer,
        routes: Routes<'_, CudaBuffer>,
        bank: &BankRef<'_, CudaBuffer>,
        rows: IndexedRows,
        spec: RouterSpec,
    ) -> Result<()> {
        let Routes { ids, fault } = routes;
        let (tokens, selected) = self.route_matrix(ids)?;
        let (inputs, width) = self.route_matrix(x)?;
        let (outputs, columns) = self.route_matrix(out)?;
        let count = product(u64::from(tokens), u64::from(selected))?;
        let (expected, intermediate, divisor) = match rows {
            IndexedRows::Broadcast => (tokens, columns, selected),
            IndexedRows::PerRoute => (outputs, width, 1),
        };
        if selected != spec.selected()
            || intermediate != spec.width()
            || inputs != expected
            || u64::from(outputs) != count
        {
            return Err(ExecutorError::InvalidShape(
                "CUDA indexed linear geometry differs",
            ));
        }
        self.output(out, Self::shape(out))?;
        // A warp owns one output column. Flatten tiles and routes onto the long axis.
        let tiles = columns.div_ceil(4);
        let blocks = grid(product(count, u64::from(tiles))?)?;
        let params = [spec.experts(), divisor, width, columns, tiles];
        let bank_rows = product(u64::from(spec.experts()), u64::from(columns))?;
        let geometry = (p(bank_rows)?, width);
        match bank {
            BankRef::Dense(weights) => {
                if self.route_matrix(weights)? != geometry {
                    return Err(ExecutorError::InvalidShape(
                        "CUDA dense bank geometry differs",
                    ));
                }
                self.route_outputs(out, fault, &[ids, x, weights])?;
                self.device.launch(
                    Kernel::IndexedLinearDense,
                    &[out, fault, ids, x, weights],
                    &params,
                    blocks,
                    [128, 1, 1],
                    0,
                )
            }
            BankRef::Nf4 { codes, scales } => {
                let (n, k, format) = self.packed(codes, scales)?;
                if !matches!(format, Format::Nf4) || (p(n)?, p(k)?) != geometry {
                    return Err(ExecutorError::InvalidShape("CUDA NF4 bank shape"));
                }
                self.route_outputs(out, fault, &[ids, x, codes, scales])?;
                self.device.launch(
                    Kernel::IndexedLinearNf4,
                    &[out, fault, ids, x, codes, scales],
                    &params,
                    blocks,
                    [128, 1, 1],
                    0,
                )
            }
        }
    }

    pub(super) fn dispatch_weighted_rows(
        &self,
        out: &mut CudaBuffer,
        values: &CudaBuffer,
        probs: &CudaBuffer,
        fault: &mut CudaBuffer,
    ) -> Result<()> {
        let (tokens, selected) = self.route_matrix(probs)?;
        let (rows, width) = self.route_matrix(values)?;
        if u64::from(rows) != product(u64::from(tokens), u64::from(selected))? {
            return Err(ExecutorError::InvalidShape(
                "CUDA weighted row count differs",
            ));
        }
        let shape = Shape::new(&[u64::from(tokens), u64::from(width)])?;
        self.output(out, shape)?;
        self.route_outputs(out, fault, &[values, probs])?;
        let count = shape.element_count()?;
        self.device.dispatch(
            Kernel::WeightedRows,
            &[out, fault, values, probs],
            &[p(count)?, selected, width],
            count,
        )
    }
}
