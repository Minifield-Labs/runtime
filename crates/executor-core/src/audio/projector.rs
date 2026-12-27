use super::elements;
use crate::session::media::{MediaTask, MediaWeights};
use minifield_engine_api::{AllocationClass, EncoderOps, Result, Shape};
use std::rc::Rc;

#[derive(Clone, Copy)]
pub(super) struct MlpProjector {
    input_width: u64,
    hidden_width: u64,
    output_width: u64,
    epsilon: f32,
}

impl MlpProjector {
    pub(super) fn new<B: EncoderOps>(weights: &MediaWeights<B>, epsilon: f32) -> Result<Self> {
        let [hidden_width, input_width] = weights.matrix_shape("audio.projector.linear1.weight")?;
        let [output_width, _] = weights.matrix_shape("audio.projector.linear2.weight")?;
        Ok(Self {
            input_width,
            hidden_width,
            output_width,
            epsilon,
        })
    }

    pub(super) fn project<B: EncoderOps>(
        self,
        weights: &Rc<MediaWeights<B>>,
        rows: u64,
        input: &[f32],
    ) -> Result<MediaTask<B>> {
        let shape = Shape::new(&[rows, self.input_width])?;
        let hidden = Shape::new(&[rows, self.hidden_width])?;
        let expected = elements(Shape::new(&[rows, self.output_width])?)?;
        weights.record(expected, |backend, scratch| {
            scratch.push(backend.upload_f32(shape, input)?);
            let mut normalized = backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
            backend.layer_norm(
                &mut normalized,
                &scratch[0],
                weights.dense("audio.projector.norm.weight")?,
                weights.dense("audio.projector.norm.bias")?,
                self.epsilon,
            )?;
            scratch.push(normalized);
            scratch.push(weights.linear(
                backend,
                "audio.projector.linear1.weight",
                &scratch[1],
                rows,
            )?);
            let mut activated = backend.allocate_f32_uninit(hidden, AllocationClass::Scratch)?;
            backend.gelu(&mut activated, &scratch[2])?;
            scratch.push(activated);
            weights.linear(backend, "audio.projector.linear2.weight", &scratch[3], rows)
        })
    }
}
