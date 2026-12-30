use super::elements;
use crate::session::{
    media::{MediaTask, MediaWeights},
    schema::ProjectorConfig,
};
use minifield_engine_api::{AllocationClass, EncoderOps, ExecutorError, Result, Shape};
use std::rc::Rc;

#[derive(Clone, Copy)]
enum Transform {
    LayerNormGelu(f32),
    ReluPool(u64),
}

#[derive(Clone, Copy)]
pub(super) struct MlpProjector {
    input_width: u64,
    hidden_width: u64,
    output_width: u64,
    transform: Transform,
}

impl MlpProjector {
    pub(super) fn new<B: EncoderOps>(
        weights: &MediaWeights<B>,
        config: ProjectorConfig,
        pool: Option<u32>,
    ) -> Result<Self> {
        let [hidden_width, input_width] = weights.matrix_shape("audio.projector.linear1.weight")?;
        let [output_width, second_input] =
            weights.matrix_shape("audio.projector.linear2.weight")?;
        if hidden_width != second_input {
            return Err(ExecutorError::InvalidShape("projector width mismatch"));
        }
        let transform = match (config, pool) {
            (ProjectorConfig::LayerNormGelu { norm_eps }, None) => {
                Transform::LayerNormGelu(norm_eps)
            }
            (ProjectorConfig::Relu, Some(width)) if width > 0 => Transform::ReluPool(width.into()),
            _ => return Err(ExecutorError::InvalidArgument("invalid projector pooling")),
        };
        Ok(Self {
            input_width,
            hidden_width,
            output_width,
            transform,
        })
    }

    pub(super) fn block_rows(self, rows: u64, max_elements: u64) -> Result<u64> {
        let Transform::ReluPool(width) = self.transform else {
            return Err(ExecutorError::InvalidArgument("expected pooled projection"));
        };
        if rows < width {
            return Err(ExecutorError::InvalidShape("empty pooled audio block"));
        }
        if rows > max_elements / self.hidden_width.max(self.output_width) {
            return Err(ExecutorError::ResourceLimit("audio projection extent"));
        }
        Ok(rows / width)
    }

    pub(super) fn project<B: EncoderOps>(
        self,
        weights: &Rc<MediaWeights<B>>,
        rows: u64,
        input: &[f32],
    ) -> Result<MediaTask<B>> {
        let shape = Shape::new(&[rows, self.input_width])?;
        let hidden = Shape::new(&[rows, self.hidden_width])?;
        let output_rows = match self.transform {
            Transform::LayerNormGelu(_) => rows,
            Transform::ReluPool(width) => rows / width,
        };
        let output = Shape::new(&[output_rows, self.output_width])?;
        weights.record(elements(output)?, |backend, scratch| {
            scratch.push(backend.upload_f32(shape, input)?);
            if let Transform::LayerNormGelu(epsilon) = self.transform {
                let mut normalized =
                    backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
                let result = backend.layer_norm(
                    &mut normalized,
                    &scratch[0],
                    weights.dense("audio.projector.norm.weight")?,
                    weights.dense("audio.projector.norm.bias")?,
                    epsilon,
                );
                scratch.push(weights.written(normalized, result)?);
            }
            let first = weights.linear(
                backend,
                "audio.projector.linear1.weight",
                &scratch[scratch.len() - 1],
                rows,
            )?;
            scratch.push(first);
            let mut activated = backend.allocate_f32_uninit(hidden, AllocationClass::Scratch)?;
            let input = &scratch[scratch.len() - 1];
            let result = match self.transform {
                Transform::LayerNormGelu(_) => backend.gelu(&mut activated, input),
                Transform::ReluPool(_) => backend.relu(&mut activated, input),
            };
            scratch.push(weights.written(activated, result)?);
            let projected = weights.linear(
                backend,
                "audio.projector.linear2.weight",
                &scratch[scratch.len() - 1],
                rows,
            )?;
            let Transform::ReluPool(width) = self.transform else {
                return Ok(projected);
            };
            scratch.push(projected);
            let mut pooled = backend.allocate_f32_uninit(output, AllocationClass::Scratch)?;
            let result = backend.mean_pool_rows(&mut pooled, &scratch[scratch.len() - 1], width);
            weights.written(pooled, result)
        })
    }
}
