//! Fence-confirmed device handoffs. A recording never lends the backend across a poll.

use super::{Binding, MediaWeights, Phase};
use minifield_engine_api::{
    AllocationClass, CompletionPoll, EncoderOps, ExecutorError, InferenceCompletion, InferenceOps,
    RectCopy2d, Result, Shape, SignalActivation, TemporalWindowSpec,
};
use std::rc::Rc;

pub(crate) type Tensor<B> = Rc<<B as InferenceOps>::Buffer>;

pub(crate) struct Device<'a, B: EncoderOps> {
    pub(crate) backend: &'a mut B,
    pub(crate) weights: &'a MediaWeights<B>,
    // The unbiased intermediate is private, so the next projection can overwrite it in order.
    projection: Option<(Shape, usize)>,
}

pub(crate) struct DeviceTask<B: EncoderOps, T> {
    weights: Rc<MediaWeights<B>>,
    pending: Option<(B::Fence, T)>,
    scratch: Vec<B::Buffer>,
}

impl<B: EncoderOps> MediaWeights<B> {
    pub(crate) fn submit<T>(
        self: &Rc<Self>,
        issue: impl FnOnce(&mut Device<'_, B>) -> Result<T>,
    ) -> Result<DeviceTask<B, T>> {
        let mut backend = self.backend()?;
        let result = issue(&mut Device {
            backend: &mut backend,
            weights: self,
            projection: None,
        });
        // The backend pins all queued operands, including those in a discarded T.
        // Explicitly owned scratch follows the same retirement policy as host readbacks.
        let (fence, scratch, value) = self.fenced(&backend, self.retained.take(), result)?;
        Ok(DeviceTask {
            weights: Rc::clone(self),
            pending: Some((fence, value)),
            scratch,
        })
    }
}

impl<B: EncoderOps, T> InferenceCompletion for DeviceTask<B, T> {
    type Output = T;

    fn poll_step(&mut self) -> CompletionPoll<T> {
        let Some((fence, _)) = &mut self.pending else {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        };
        let CompletionPoll::Ready(result) = fence.poll_step() else {
            return CompletionPoll::Pending;
        };
        self.scratch.clear();
        let value = self.pending.take().map(|(_, value)| value);
        CompletionPoll::Ready(
            result
                .and_then(|()| self.weights.validate_live())
                .and(value.ok_or(ExecutorError::CompletionConsumed)),
        )
    }

    fn cancel(&mut self) -> Result<()> {
        let (fence, _) = self
            .pending
            .take()
            .ok_or(ExecutorError::CompletionConsumed)?;
        let scratch = std::mem::take(&mut self.scratch);
        Phase::<_, B::Readback>::Fence(fence).cancel(|fence| self.weights.retire(fence, scratch))
    }
}

impl<B: EncoderOps, T> Drop for DeviceTask<B, T> {
    fn drop(&mut self) {
        if let Some((fence, _)) = self.pending.take() {
            let _ = self
                .weights
                .retire(fence, std::mem::take(&mut self.scratch));
        }
    }
}

impl<B: EncoderOps> Device<'_, B> {
    pub(crate) fn linear(&mut self, name: &str, input: &B::Buffer, rows: u64) -> Result<Tensor<B>> {
        self.weights
            .project(
                self.backend,
                name,
                input,
                rows,
                AllocationClass::Scratch,
                &mut self.projection,
            )
            .map(Rc::new)
    }

    pub(crate) fn linear_cache(
        &mut self,
        name: &str,
        input: &B::Buffer,
        rows: u64,
    ) -> Result<Tensor<B>> {
        self.weights
            .project(
                self.backend,
                name,
                input,
                rows,
                AllocationClass::Cache,
                &mut self.projection,
            )
            .map(Rc::new)
    }

    pub(crate) fn gather(&mut self, name: &str, ids: &[u32]) -> Result<Tensor<B>> {
        self.weights.gather(self.backend, name, ids).map(Rc::new)
    }

    pub(crate) fn upload(
        &mut self,
        shape: &[u64],
        values: &[f32],
        class: AllocationClass,
    ) -> Result<Tensor<B>> {
        self.backend
            .upload_f32_classified(Shape::new(shape)?, values, class)
            .map(Rc::new)
    }

    pub(crate) fn zeros(&mut self, shape: &[u64], class: AllocationClass) -> Result<Tensor<B>> {
        self.backend
            .allocate_f32_classified(Shape::new(shape)?, class)
            .map(Rc::new)
    }

    /// The operation must write the whole destination before returning success.
    pub(crate) fn make(
        &mut self,
        shape: &[u64],
        class: AllocationClass,
        op: impl FnOnce(&B, &mut B::Buffer) -> Result<()>,
    ) -> Result<Tensor<B>> {
        self.write(Shape::new(shape)?, class, op)
    }

    fn write(
        &mut self,
        shape: Shape,
        class: AllocationClass,
        op: impl FnOnce(&B, &mut B::Buffer) -> Result<()>,
    ) -> Result<Tensor<B>> {
        let mut output = self.backend.allocate_f32_uninit(shape, class)?;
        let result = op(self.backend, &mut output);
        self.weights.written(output, result).map(Rc::new)
    }

    pub(crate) fn span(
        &mut self,
        input: &B::Buffer,
        offset: u64,
        shape: &[u64],
        class: AllocationClass,
    ) -> Result<Tensor<B>> {
        let shape = Shape::new(shape)?;
        let count = shape.element_count()?;
        self.write(shape, class, |backend, out| {
            backend.copy_f32_span(out, input, offset, count)
        })
    }

    pub(crate) fn norm(
        &mut self,
        stem: &str,
        input: &B::Buffer,
        rows: u64,
        width: u64,
        epsilon: f32,
    ) -> Result<Tensor<B>> {
        let weight = self.weights.dense(&format!("{stem}.weight"))?;
        let bias = self.weights.dense(&format!("{stem}.bias"))?;
        self.make(&[rows, width], AllocationClass::Scratch, |backend, out| {
            backend.layer_norm(out, input, weight, bias, epsilon)
        })
    }

    pub(crate) fn signal(
        &mut self,
        input: &B::Buffer,
        rows: u64,
        width: u64,
        mode: SignalActivation<'_, B::Buffer>,
    ) -> Result<Tensor<B>> {
        self.make(&[rows, width], AllocationClass::Scratch, |backend, out| {
            backend.signal_rows(out, input, mode)
        })
    }

    pub(crate) fn temporal(
        &mut self,
        stem: &str,
        input: &B::Buffer,
        rows: u64,
        width: u64,
        spec: TemporalWindowSpec,
    ) -> Result<Tensor<B>> {
        let projection = Projection::new(self.weights, stem, rows, width, spec)?;
        projection
            .record(self, input, None, 0, projection.rows)
            .map(Rc::new)
    }
}

const TILE: u64 = 64;
const ROWS_PER_SUBMISSION: u64 = 16 * TILE;

struct Projection {
    spec: TemporalWindowSpec,
    rows: u64,
    columns: u64,
    output: u64,
    weight: usize,
    bias: usize,
}

impl Projection {
    fn new<B: EncoderOps>(
        weights: &MediaWeights<B>,
        stem: &str,
        rows: u64,
        width: u64,
        spec: TemporalWindowSpec,
    ) -> Result<Self> {
        let Binding {
            data,
            scales,
            bias,
            shape,
        } = *weights.binding(&format!("{stem}.weight"))?;
        let columns = spec.output_columns(width)?;
        if scales.is_some() || shape.rank() != 2 || shape.dim(1)? != columns {
            return Err(ExecutorError::InvalidShape("temporal projection matrix"));
        }
        Ok(Self {
            spec,
            rows: spec.output_rows(rows)?,
            columns,
            output: shape.dim(0)?,
            weight: data,
            bias: bias.ok_or(ExecutorError::MissingRequiredTensor)?,
        })
    }

    fn record<B: EncoderOps>(
        &self,
        device: &mut Device<'_, B>,
        input: &B::Buffer,
        prior: Option<B::Buffer>,
        start: u64,
        end: u64,
    ) -> Result<B::Buffer> {
        let class = AllocationClass::Scratch;
        let backend = &mut *device.backend;
        let mut output = match prior {
            Some(output) => output,
            None => backend.allocate_f32_uninit(Shape::new(&[self.rows, self.output])?, class)?,
        };
        let tensors = device.weights.weights.tensors();
        let weight = tensors[self.weight].buffer();
        let bias = tensors[self.bias].buffer();
        let result = (|| {
            let mut first = start;
            let mut scratch = device.weights.retained.borrow_mut();
            // One set for every full tile in stream order and one for the shorter tail.
            while first < end {
                let count = TILE.min(end - first);
                let index = scratch.len();
                for width in [self.columns, self.output] {
                    scratch.push(backend.allocate_f32_uninit(Shape::new(&[count, width])?, class)?);
                }
                if count == self.rows {
                    let [windows, projected] = &mut scratch[index..].as_chunks_mut::<2>().0[0];
                    backend.temporal_windows(windows, input, self.spec, first)?;
                    backend.linear(projected, windows, weight)?;
                    return backend.add_bias(&mut output, projected, bias);
                }
                scratch
                    .push(backend.allocate_f32_uninit(Shape::new(&[count, self.output])?, class)?);
                let [windows, projected, biased] = &mut scratch[index..].as_chunks_mut::<3>().0[0];
                while end - first >= count {
                    backend.temporal_windows(windows, input, self.spec, first)?;
                    backend.linear(projected, windows, weight)?;
                    backend.add_bias(biased, projected, bias)?;
                    backend.copy_rect_2d(
                        &mut output,
                        biased,
                        RectCopy2d::new(0, 0, first, 0, count, self.output),
                    )?;
                    first += count;
                }
            }
            Ok(())
        })();
        device.weights.written(output, result)
    }
}

/// Long projections keep a private destination between bounded submissions.
pub(crate) struct TemporalTask<B: EncoderOps> {
    input: Tensor<B>,
    projection: Projection,
    end: u64,
    task: DeviceTask<B, B::Buffer>,
}

impl<B: EncoderOps> MediaWeights<B> {
    pub(crate) fn temporal(
        self: &Rc<Self>,
        stem: &str,
        input: Tensor<B>,
        rows: u64,
        width: u64,
        spec: TemporalWindowSpec,
    ) -> Result<TemporalTask<B>> {
        let projection = Projection::new(self, stem, rows, width, spec)?;
        let end = projection.rows.min(ROWS_PER_SUBMISSION);
        let task = self.submit(|device| projection.record(device, &input, None, 0, end))?;
        Ok(TemporalTask {
            input,
            projection,
            end,
            task,
        })
    }
}

impl<B: EncoderOps> InferenceCompletion for TemporalTask<B> {
    type Output = Tensor<B>;

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        let output = match self.task.poll_step() {
            CompletionPoll::Pending => return CompletionPoll::Pending,
            CompletionPoll::Ready(Err(error)) => return CompletionPoll::Ready(Err(error)),
            CompletionPoll::Ready(Ok(output)) => output,
        };
        if self.end == self.projection.rows {
            return CompletionPoll::Ready(Ok(Rc::new(output)));
        }
        let start = self.end;
        self.end += ROWS_PER_SUBMISSION.min(self.projection.rows - start);
        match self.task.weights.submit(|device| {
            self.projection
                .record(device, &self.input, Some(output), start, self.end)
        }) {
            Ok(task) => {
                self.task = task;
                CompletionPoll::Pending
            }
            Err(error) => CompletionPoll::Ready(Err(error)),
        }
    }

    fn cancel(&mut self) -> Result<()> {
        self.task.cancel()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::synthesis_fixture;

    fn complete<C: InferenceCompletion>(mut task: C) -> Result<C::Output> {
        for _ in 0..16 {
            if let CompletionPoll::Ready(result) = task.poll_step() {
                return result;
            }
        }
        panic!("media submission did not complete")
    }

    #[test]
    fn device_media_abandonment_retires_partial_and_unpublished_storage() -> Result<()> {
        let graph = synthesis_fixture();
        let weights = &graph.input.weights;
        let baseline = weights.backend()?.resource_report();
        let project = || {
            weights.submit(|d| {
                let input = d.zeros(&[2, 3], AllocationClass::Scratch)?;
                d.linear_cache("harmonic.mix.weight", &input, 2)
            })
        };
        let mut cancelled = project()?;
        cancelled.cancel()?;
        assert!(matches!(
            cancelled.poll_step(),
            CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
        ));
        drop(project()?);
        let failed = weights.submit(|d| {
            let x = d.zeros(&[1, 3], AllocationClass::Scratch)?;
            let y = d.linear("harmonic.mix.weight", &x, 1)?;
            d.span(&y, 1, &[1], AllocationClass::Cache)
        });
        assert!(failed.is_err());
        assert_eq!(weights.backend()?.resource_report(), baseline);
        let recovered = complete(project()?)?;
        let bias = complete(weights.read_dense("harmonic.mix.bias", 1)?)?[0];
        assert_eq!(complete(weights.read(recovered, 2)?)?, [bias; 2]);
        Ok(())
    }

    #[test]
    fn device_media_tiled_windows_preserve_neighbors_across_submissions() -> Result<()> {
        let graph = synthesis_fixture();
        let weights = &graph.input.weights;
        let values: Vec<_> = (0..1025_u16).map(|n| f32::from(n % 13)).collect();
        let input =
            complete(weights.submit(|d| d.upload(&[1025, 1], &values, AllocationClass::Scratch))?)?;
        let spec = TemporalWindowSpec {
            kernel: 3,
            stride: 1,
            dilation: 1,
            repeat: 1,
            pad_left: 1,
            pad_right: 1,
        };
        let mut task = weights.temporal("harmonic.mix", input, 1025, 1, spec)?;
        assert!(matches!(task.poll_step(), CompletionPoll::Pending));
        let actual = complete(weights.read(complete(task)?, values.len())?)?;
        let taps = complete(weights.read_dense("harmonic.mix.weight", 3)?)?;
        let bias = complete(weights.read_dense("harmonic.mix.bias", 1)?)?[0];
        let padded: Vec<_> = std::iter::once(0.0).chain(values).chain([0.0]).collect();
        let expected: Vec<_> = padded
            .windows(3)
            .map(|v| v[0] * taps[0] + v[1] * taps[1] + v[2] * taps[2] + bias)
            .collect();
        assert_eq!(actual, expected);
        Ok(())
    }
}
