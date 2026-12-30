//! Immutable media operands and one cooperative submission boundary shared by the towers.

use super::schema::MediaPlan;
use crate::{ResolvedWeight, TypedWeights, WeightFormat};
use minifield_engine_api::{
    AllocationClass, BackendCapabilities, BackendLease, CompletionPoll, EncoderOps, ExecutorError,
    FenceRetirement, InferenceCompletion, Result, Shape, TokenIds,
};
use std::{
    cell::{Cell, RefCell, RefMut},
    collections::HashMap,
    rc::Rc,
};

struct Binding {
    data: usize,
    scales: Option<usize>,
    bias: Option<usize>,
    shape: Shape,
}

pub(crate) struct MediaWeights<B: EncoderOps> {
    weights: TypedWeights<B::Buffer>,
    bindings: HashMap<Box<str>, Binding>,
    backend: Rc<RefCell<B>>,
    lease: BackendLease,
    retirement: Rc<B::FenceRetirement>,
    // Bias intermediates and failed destinations join the caller's scratch at the fence.
    // If submission fails, all of that storage stays here and the context cannot record again.
    retained: RefCell<Vec<B::Buffer>>,
    quarantined: Cell<bool>,
}

impl<B: EncoderOps> MediaWeights<B> {
    pub(crate) fn bind(
        plan: MediaPlan,
        weights: TypedWeights<B::Buffer>,
        backend: Rc<RefCell<B>>,
    ) -> Result<Self> {
        let observed = backend
            .try_borrow()
            .map_err(|_| ExecutorError::BackendFailure("media backend is busy"))?;
        let lease = observed.lease();
        if !weights.matches_backend_lease(&lease) {
            return Err(ExecutorError::WrongBackend);
        }
        let retirement = observed.fence_retirement();
        drop(observed);

        let mut plan = plan;
        let mut formats = std::mem::take(&mut plan.quant_by_role);
        let requirements = &plan.generic_plan().requirements;
        let mut bindings = HashMap::with_capacity(requirements.len());
        for item in requirements {
            if item.role.strip_suffix(".scales").is_some() {
                continue;
            }
            let data = weights.index_for_role(&item.role)?;
            let packed = item.role.strip_suffix(".codes");
            let canonical = packed.unwrap_or(&item.role);
            let (name, format) = formats
                .remove_entry(canonical)
                .unwrap_or_else(|| (Box::from(canonical), WeightFormat::Dense));
            let (scales, shape) = if packed.is_some() {
                let per_byte = match format {
                    WeightFormat::TernaryV1 => 4,
                    WeightFormat::Nf4V1 => 2,
                    WeightFormat::Int8V1 => 1,
                    _ => {
                        return Err(ExecutorError::InvalidLayout(
                            "missing packed media encoding",
                        ));
                    }
                };
                let scales = weights.index_for_role(&format!("{name}.scales"))?;
                let width = item
                    .source_shape
                    .dim(1)?
                    .checked_mul(per_byte)
                    .ok_or(ExecutorError::Overflow("packed media width"))?;
                (
                    Some(scales),
                    Shape::new(&[item.source_shape.dim(0)?, width])?,
                )
            } else {
                (None, item.source_shape)
            };
            bindings.insert(
                name,
                Binding {
                    data,
                    scales,
                    shape,
                    bias: None,
                },
            );
        }
        // Resolve optional biases once, not by formatting a physical name on every projection.
        for item in requirements {
            if let Some(base) = item.role.strip_suffix(".bias") {
                let bias = bindings
                    .get(item.role.as_str())
                    .ok_or(ExecutorError::MissingRequiredTensor)?
                    .data;
                let weight = bindings
                    .get_mut(format!("{base}.weight").as_str())
                    .ok_or(ExecutorError::MissingRequiredTensor)?;
                weight.bias = Some(bias);
            }
        }
        Ok(Self {
            weights,
            bindings,
            backend,
            lease,
            retirement,
            retained: RefCell::new(Vec::new()),
            quarantined: Cell::new(false),
        })
    }

    pub(crate) fn owned_uploaded_bytes(&self) -> u64 {
        self.weights.owned_uploaded_bytes()
    }

    fn check(&self, backend: &B) -> Result<()> {
        if self.quarantined.get() {
            return Err(ExecutorError::BackendFailure(
                "media submission was not fenced",
            ));
        }
        let lease = backend.lease();
        if !self.lease.same_actual_instance(&lease) {
            return Err(ExecutorError::WrongBackend);
        }
        if self.lease.identity() != lease.identity() {
            return Err(ExecutorError::StaleBuffer);
        }
        Ok(())
    }

    fn backend(&self) -> Result<RefMut<'_, B>> {
        let backend = self
            .backend
            .try_borrow_mut()
            .map_err(|_| ExecutorError::BackendFailure("media backend is busy"))?;
        self.check(&backend)?;
        backend.poll_retired_fences()?;
        Ok(backend)
    }

    pub(crate) fn validate_live(&self) -> Result<()> {
        self.backend().map(drop)
    }

    pub(crate) fn capabilities(&self) -> Result<BackendCapabilities> {
        Ok(self.backend()?.capabilities())
    }

    fn binding(&self, name: &str) -> Result<&Binding> {
        self.bindings
            .get(name)
            .ok_or(ExecutorError::MissingRequiredTensor)
    }

    fn resolve(&self, binding: &Binding) -> ResolvedWeight<'_, B::Buffer> {
        let tensors = self.weights.tensors();
        let data = tensors[binding.data].buffer();
        match binding.scales {
            Some(scales) => ResolvedWeight::Packed {
                codes: data,
                scales: tensors[scales].buffer(),
            },
            None => ResolvedWeight::Dense(data),
        }
    }

    pub(crate) fn dense(&self, name: &str) -> Result<&B::Buffer> {
        match self.resolve(self.binding(name)?) {
            ResolvedWeight::Dense(value) => Ok(value),
            ResolvedWeight::Packed { .. } => {
                Err(ExecutorError::InvalidDType("media operand must be dense"))
            }
        }
    }

    pub(crate) fn matrix_shape(&self, name: &str) -> Result<[u64; 2]> {
        let shape = self.binding(name)?.shape;
        if shape.rank() != 2 {
            return Err(ExecutorError::InvalidShape("media matrix must be rank two"));
        }
        Ok([shape.dim(0)?, shape.dim(1)?])
    }

    pub(crate) fn written(&self, output: B::Buffer, result: Result<()>) -> Result<B::Buffer> {
        if let Err(error) = result {
            self.retained.borrow_mut().push(output);
            return Err(error);
        }
        Ok(output)
    }

    pub(crate) fn linear(
        &self,
        backend: &mut B,
        name: &str,
        input: &B::Buffer,
        rows: u64,
    ) -> Result<B::Buffer> {
        self.check(backend)?;
        let binding = self.binding(name)?;
        let shape = Shape::new(&[rows, binding.shape.dim(0)?])?;
        let mut output = backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
        let result = match self.resolve(binding) {
            ResolvedWeight::Dense(weight) => backend.linear(&mut output, input, weight),
            ResolvedWeight::Packed { codes, scales } => {
                backend.packed_linear(&mut output, input, codes, scales)
            }
        };
        let projected = self.written(output, result)?;
        let Some(bias) = binding.bias else {
            return Ok(projected);
        };
        let mut retained = self.retained.borrow_mut();
        let slot = retained.len();
        retained.push(projected);
        let mut biased = backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
        let result = backend.add_bias(
            &mut biased,
            &retained[slot],
            self.weights.tensors()[bias].buffer(),
        );
        drop(retained);
        self.written(biased, result)
    }

    pub(crate) fn gather(&self, backend: &mut B, name: &str, ids: &[u32]) -> Result<B::Buffer> {
        self.check(backend)?;
        let binding = self.binding(name)?;
        let rows =
            u64::try_from(ids.len()).map_err(|_| ExecutorError::Overflow("media gather rows"))?;
        let shape = Shape::new(&[rows, binding.shape.dim(1)?])?;
        let mut output = backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
        let result = match self.resolve(binding) {
            ResolvedWeight::Dense(table) => {
                backend.gather_rows(&mut output, table, TokenIds::Host(ids))
            }
            ResolvedWeight::Packed { codes, scales } => {
                backend.packed_gather_rows(&mut output, codes, scales, TokenIds::Host(ids))
            }
        };
        self.written(output, result)
    }

    /// Record once. Even on a partial failure, fence the operations already submitted before
    /// releasing their storage. No backend borrow survives this call.
    pub(crate) fn record(
        self: &Rc<Self>,
        expected: usize,
        submit: impl FnOnce(&mut B, &mut Vec<B::Buffer>) -> Result<B::Buffer>,
    ) -> Result<MediaTask<B>> {
        let mut backend = self.backend()?;
        let mut scratch = Vec::new();
        let result = submit(&mut backend, &mut scratch);
        scratch.append(&mut self.retained.borrow_mut());
        let fence = match backend.fence() {
            Ok(fence) => fence,
            Err(error) => {
                if let Ok(output) = result {
                    scratch.push(output);
                }
                self.quarantined.set(true);
                self.retained.replace(scratch);
                return Err(error);
            }
        };
        match result {
            Ok(output) => {
                scratch.push(output);
                Ok(MediaTask {
                    weights: Rc::clone(self),
                    phase: Phase::Fence(fence),
                    scratch,
                    expected,
                })
            }
            Err(error) => {
                self.retire(fence, scratch)?;
                Err(error)
            }
        }
    }

    fn retire(&self, fence: B::Fence, scratch: Vec<B::Buffer>) -> Result<()> {
        self.retirement.retire(fence, scratch).map_err(|rejected| {
            let cause = rejected.cause().clone();
            self.retirement.quarantine_rejected(rejected);
            cause
        })
    }
}

enum Phase<F, R> {
    Fence(F),
    Readback(R),
    Terminal,
}

impl<F: InferenceCompletion<Output = ()>, R: InferenceCompletion<Output = Vec<f32>>> Phase<F, R> {
    fn cancel(self, retire: impl FnOnce(F) -> Result<()>) -> Result<()> {
        let result = match self {
            Self::Fence(mut fence) => {
                let result = fence.cancel();
                if result.is_err() {
                    retire(fence)?;
                }
                result
            }
            // Readback storage remains backend-owned even when the handle is dropped.
            Self::Readback(mut readback) => readback.cancel(),
            Self::Terminal => return Err(ExecutorError::CompletionConsumed),
        };
        // An irrevocable submission can still be discarded logically. Never mask a
        // retirement rejection above, even if it too reports Unsupported.
        match result {
            Err(ExecutorError::Unsupported(_)) => Ok(()),
            other => other,
        }
    }
}

pub(crate) struct MediaTask<B: EncoderOps> {
    weights: Rc<MediaWeights<B>>,
    phase: Phase<B::Fence, B::Readback>,
    scratch: Vec<B::Buffer>,
    expected: usize,
}

impl<B: EncoderOps> MediaTask<B> {
    fn terminal(&mut self, result: Result<Vec<f32>>) -> CompletionPoll<Vec<f32>> {
        self.phase = Phase::Terminal;
        self.scratch.clear();
        CompletionPoll::Ready(result)
    }

    fn read(&mut self) -> Result<B::Readback> {
        let output = self
            .scratch
            .pop()
            .ok_or(ExecutorError::CompletionConsumed)?;
        self.scratch.clear();
        // After the fence only the readback is in flight. The backend owns its source
        // and staging storage until device completion, including abandonment.
        self.weights.backend()?.read_f32_async(&output)
    }

    fn finish(&self, values: Vec<f32>) -> Result<Vec<f32>> {
        self.weights.validate_live()?;
        if values.len() != self.expected || !values.iter().all(|v| v.is_finite()) {
            return Err(ExecutorError::BackendFailure("invalid media readback"));
        }
        Ok(values)
    }
}

impl<B: EncoderOps> InferenceCompletion for MediaTask<B> {
    type Output = Vec<f32>;

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        match &mut self.phase {
            Phase::Fence(fence) => match fence.poll_step() {
                CompletionPoll::Pending => CompletionPoll::Pending,
                CompletionPoll::Ready(Err(error)) => self.terminal(Err(error)),
                CompletionPoll::Ready(Ok(())) => match self.read() {
                    Ok(readback) => {
                        self.phase = Phase::Readback(readback);
                        CompletionPoll::Pending
                    }
                    Err(error) => self.terminal(Err(error)),
                },
            },
            Phase::Readback(readback) => match readback.poll_step() {
                CompletionPoll::Pending => CompletionPoll::Pending,
                CompletionPoll::Ready(result) => {
                    let result = result.and_then(|values| self.finish(values));
                    self.terminal(result)
                }
            },
            Phase::Terminal => CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed)),
        }
    }

    fn cancel(&mut self) -> Result<()> {
        let phase = std::mem::replace(&mut self.phase, Phase::Terminal);
        let result = phase.cancel(|fence| {
            self.weights
                .retire(fence, std::mem::take(&mut self.scratch))
        });
        self.scratch.clear();
        result
    }
}

impl<B: EncoderOps> Drop for MediaTask<B> {
    fn drop(&mut self) {
        if let Phase::Fence(fence) = std::mem::replace(&mut self.phase, Phase::Terminal) {
            let _ = self
                .weights
                .retire(fence, std::mem::take(&mut self.scratch));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{CompletionPoll, ExecutorError, InferenceCompletion, Phase, Result};
    use minifield_engine_api::ReadyCompletion;

    // Like a submitted device command: the result remains pollable after cancellation fails.
    struct Submitted<T>(ReadyCompletion<T>);

    impl<T> InferenceCompletion for Submitted<T> {
        type Output = T;

        fn poll_step(&mut self) -> CompletionPoll<T> {
            self.0.poll_step()
        }

        fn cancel(&mut self) -> Result<()> {
            Err(ExecutorError::Unsupported("already submitted"))
        }
    }

    type SubmittedPhase = Phase<Submitted<()>, Submitted<Vec<f32>>>;

    #[test]
    fn irrevocable_work_cancels_logically_only_after_safe_handoff() {
        let fence = || SubmittedPhase::Fence(Submitted(ReadyCompletion::new(Ok(()))));
        let mut retired = None;
        let result = fence().cancel(|pending| {
            retired = Some(pending);
            Ok(())
        });
        assert_eq!(result, Ok(()));
        assert_eq!(
            retired.as_mut().map(InferenceCompletion::poll_step),
            Some(CompletionPoll::Ready(Ok(())))
        );

        let rejection = ExecutorError::Unsupported("retirement rejected");
        assert_eq!(fence().cancel(|_| Err(rejection.clone())), Err(rejection));

        let readback = SubmittedPhase::Readback(Submitted(ReadyCompletion::new(Ok(vec![1.0]))));
        assert_eq!(
            readback.cancel(|_| Err(ExecutorError::WrongBackend)),
            Ok(())
        );
        assert_eq!(
            SubmittedPhase::Terminal.cancel(|_| Err(ExecutorError::WrongBackend)),
            Err(ExecutorError::CompletionConsumed)
        );
    }
}
