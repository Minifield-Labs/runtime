//! Device-selected rows share one submission fault across every routed layer.

use super::{
    ExecutorError, InferenceOps, Mode, PackedHeadSpec, Recorder, ResolvedWeight, Result, Role,
    Shape, compute, compute_pair, layer_role, shape,
};
use minifield_engine_api::{BankRef, IndexedRows, RouterSpec, Routes, RoutesMut};

impl<B: InferenceOps> Recorder<'_, B> {
    pub(super) fn routed(
        &mut self,
        index: usize,
        operand: usize,
        rows: u64,
        shared: usize,
        spec: RouterSpec,
    ) -> Result<usize> {
        let hidden = self.weights.config().hidden_size;
        let extent = shape(rows, u64::from(hidden))?;
        let shared = self.gate(
            operand,
            shared,
            extent,
            layer_role(index, Role::SharedGate),
            PackedHeadSpec::new(1, hidden)?,
        )?;
        let weighted = self.experts(index, operand, extent, spec)?;
        let output = compute(self.backend, self.scratch, extent, |b, out, s| {
            b.add(out, s.buffer(weighted)?, s.buffer(shared)?)
        })?;
        self.scratch.release(weighted)?;
        self.scratch.release(shared)?;
        Ok(output)
    }

    fn experts(
        &mut self,
        index: usize,
        operand: usize,
        extent: Shape,
        spec: RouterSpec,
    ) -> Result<usize> {
        let rows = extent.dim(0)?;
        let logits = self.project(
            operand,
            shape(rows, u64::from(spec.experts()))?,
            layer_role(index, Role::Router),
        )?;
        let Mode::Causal {
            fault: Some(fault), ..
        } = &mut self.mode
        else {
            return Err(ExecutorError::BackendFailure("missing routing fault flag"));
        };
        let selected = shape(rows, u64::from(spec.selected()))?;
        let (ids, probs) = compute_pair(
            self.backend,
            self.scratch,
            [selected; 2],
            |b, ids, probs, s| {
                b.softmax_topk(RoutesMut { ids, probs, fault }, s.buffer(logits)?, spec)
            },
        )?;
        self.scratch.release(logits)?;

        let count = rows
            .checked_mul(u64::from(spec.selected()))
            .ok_or(ExecutorError::Overflow("selected row count"))?;
        let expanded = shape(count, u64::from(spec.width()))?;
        // The inventory permits only dense or canonical NF4 expert matrices.
        let bank = |role| {
            Ok::<_, ExecutorError>(match self.weights.resolve(layer_role(index, role))? {
                ResolvedWeight::Dense(weight) => BankRef::Dense(weight),
                ResolvedWeight::Packed { codes, scales } => BankRef::Nf4 { codes, scales },
            })
        };
        let (gate, up) = compute_pair(
            self.backend,
            self.scratch,
            [expanded; 2],
            |b, gate, up, s| {
                let input = s.buffer(operand)?;
                let ids = s.buffer(ids)?;
                for (out, role) in [(gate, Role::ExpertsW1), (up, Role::ExpertsW3)] {
                    b.indexed_linear(
                        out,
                        input,
                        Routes { ids, fault },
                        bank(role)?,
                        IndexedRows::Broadcast,
                        spec,
                    )?;
                }
                Ok(())
            },
        )?;
        let activated = compute(self.backend, self.scratch, expanded, |b, out, s| {
            b.swiglu(out, s.buffer(gate)?, s.buffer(up)?)
        })?;
        self.scratch.release(gate)?;
        self.scratch.release(up)?;
        let contracted = shape(count, extent.dim(1)?)?;
        let down = compute(self.backend, self.scratch, contracted, |b, out, s| {
            b.indexed_linear(
                out,
                s.buffer(activated)?,
                Routes {
                    ids: s.buffer(ids)?,
                    fault,
                },
                bank(Role::ExpertsW2)?,
                IndexedRows::PerRoute,
                spec,
            )
        })?;
        self.scratch.release(activated)?;
        self.scratch.release(ids)?;
        let weighted = compute(self.backend, self.scratch, extent, |b, out, s| {
            b.weighted_rows(out, s.buffer(down)?, s.buffer(probs)?, fault)
        })?;
        self.scratch.release(down)?;
        self.scratch.release(probs)?;
        Ok(weighted)
    }
}
