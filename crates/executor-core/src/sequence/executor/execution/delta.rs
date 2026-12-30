//! A causal chunk reads one immutable generation and writes a private successor.

use super::{
    ExecutorError, InferenceOps, LayerCache, Mode, Rc, Recorder, Result, Role, Scratch, compute,
    layer_role, shape,
};
use minifield_engine_api::{DeltaSpec, DeltaStep, FilterStep};

enum Initial<'a, T> {
    Previous(&'a T),
    Zero(usize),
}

impl<T> Initial<'_, T> {
    fn buffer<'a>(&'a self, slots: &'a Scratch<T>) -> Result<&'a T> {
        match self {
            Self::Previous(buffer) => Ok(buffer),
            Self::Zero(slot) => slots.buffer(*slot),
        }
    }
}

impl<B: InferenceOps> Recorder<'_, B> {
    pub(super) fn delta(&mut self, index: usize, operand: usize, spec: DeltaSpec) -> Result<usize> {
        let channels = shape(self.rows, spec.channels())?;
        let values = shape(self.rows, spec.value().packed_width()?)?;
        let raw = self.project(operand, channels, layer_role(index, Role::DeltaQkv))?;
        let (step, mix) = self.project_pair(
            operand,
            shape(self.rows, u64::from(spec.value().heads()))?,
            [Role::DeltaStep, Role::DeltaMix].map(|role| layer_role(index, role)),
        )?;
        let Mode::Causal { layers, prior, .. } = &mut self.mode else {
            return Err(ExecutorError::Unsupported(
                "delta requires causal execution",
            ));
        };
        let LayerCache::Delta(destination) = &mut layers[index] else {
            return Err(ExecutorError::InvalidArgument("expected delta state"));
        };
        let next = Rc::get_mut(destination)
            .ok_or(ExecutorError::BackendFailure("shared delta destination"))?;
        let (history, matrix) = match prior.map(|p| p.delta(index)).transpose()? {
            Some(previous) => (
                Initial::Previous(&previous.history.buffer),
                Initial::Previous(&previous.matrix.buffer),
            ),
            None => (
                Initial::Zero(self.scratch.zeroed(self.backend, next.history.shape)?),
                Initial::Zero(self.scratch.zeroed(self.backend, next.matrix.shape)?),
            ),
        };
        let weight = |role| self.weights.buffer_for(layer_role(index, role));
        let filtered = compute(self.backend, self.scratch, channels, |b, out, s| {
            b.causal_depthwise_silu(
                out,
                FilterStep {
                    raw: s.buffer(raw)?,
                    taps: weight(Role::DeltaConv)?,
                    prior: history.buffer(s)?,
                    next: &mut next.history.buffer,
                },
            )
        })?;
        self.scratch.release(raw)?;
        let updated = compute(self.backend, self.scratch, values, |b, out, s| {
            b.gated_delta(
                out,
                DeltaStep {
                    filtered: s.buffer(filtered)?,
                    step: s.buffer(step)?,
                    mix: s.buffer(mix)?,
                    log_rate: weight(Role::DeltaLogRate)?,
                    step_bias: weight(Role::DeltaStepBias)?,
                    prior: matrix.buffer(s)?,
                    next: &mut next.matrix.buffer,
                },
                spec,
            )
        })?;
        for slot in [filtered, step, mix] {
            self.scratch.release(slot)?;
        }
        let config = self.weights.config();
        let normalized = compute(self.backend, self.scratch, values, |b, out, s| {
            b.head_rms_norm(
                out,
                s.buffer(updated)?,
                weight(Role::DeltaNorm)?,
                spec.value(),
                config.block_norm_epsilon,
            )
        })?;
        self.scratch.release(updated)?;
        let gate = self.project(operand, values, layer_role(index, Role::DeltaGate))?;
        let gated = compute(self.backend, self.scratch, values, |b, out, s| {
            b.swiglu(out, s.buffer(gate)?, s.buffer(normalized)?)
        })?;
        self.scratch.release(gate)?;
        self.scratch.release(normalized)?;
        let output = self.project(
            gated,
            shape(self.rows, u64::from(config.hidden_size))?,
            layer_role(index, Role::DeltaOut),
        )?;
        self.scratch.release(gated)?;
        Ok(output)
    }
}
