//! Per-step conditioning is shared by all chunks and both guidance lanes.

use minifield_engine_api::{
    AllocationClass::{Cache, Scratch},
    EncoderOps, Result, RowModulation,
};

use super::super::flow::index_f32;
use crate::session::{
    media::{Device, Tensor},
    schema::synthesis::FlowConfig,
};

pub(super) struct Adaptive<B: EncoderOps> {
    shift: Tensor<B>,
    scale: Tensor<B>,
}

impl<B: EncoderOps> Adaptive<B> {
    pub(super) fn normalize(&self, epsilon: f32) -> RowModulation<'_, B::Buffer> {
        RowModulation::Normalize {
            shift: &self.shift,
            scale: &self.scale,
            epsilon,
        }
    }
}

pub(super) struct Branch<B: EncoderOps> {
    pub(super) norm: Adaptive<B>,
    pub(super) gate: Tensor<B>,
}

pub(super) struct Block<B: EncoderOps> {
    pub(super) attention: Branch<B>,
    pub(super) feed_forward: Branch<B>,
    pub(super) convolution: Branch<B>,
}

pub(crate) struct Modulation<B: EncoderOps> {
    pub(super) layers: Vec<Block<B>>,
    pub(super) output: Adaptive<B>,
}

fn basis(size: u32, base: f32, time: f32) -> Vec<f32> {
    let half = size / 2;
    let denominator = index_f32(half);
    let exponent = -base.ln();
    let mut values = vec![0.0; size as usize];
    let (cosines, sines) = values.split_at_mut(half as usize);
    for i in 0..half {
        let frequency = (exponent * index_f32(i) / denominator).exp();
        (sines[i as usize], cosines[i as usize]) = (time * frequency).sin_cos();
    }
    values
}

pub(crate) fn project_time<B: EncoderOps>(
    d: &mut Device<'_, B>,
    cfg: &FlowConfig,
    t: f32,
) -> Result<Modulation<B>> {
    let e = &cfg.estimator;
    let width = u64::from(e.hidden_size);
    let values = basis(e.time_size, e.time_base, t * e.time_scale);
    let features = d.upload(&[1, e.time_size.into()], &values, Scratch)?;
    let mut activated = |name, input: &B::Buffer| {
        let projected = d.linear(name, input, 1)?;
        d.make(&[1, width], Scratch, |b, out| b.silu(out, &projected))
    };
    let hidden = activated("flow.estimator.time_in.weight", &features)?;
    let shared = activated("flow.estimator.time_out.weight", &hidden)?;
    let mut layers = Vec::with_capacity(e.num_hidden_layers as usize);
    for i in 0..e.num_hidden_layers {
        let name = format!("flow.estimator.layers.{i}.modulation.weight");
        let packed = d.linear(&name, &shared, 1)?;
        let mut branch = |start: u64| -> Result<Branch<B>> {
            Ok(Branch {
                norm: Adaptive {
                    shift: d.span(&packed, start, &[width], Cache)?,
                    scale: d.span(&packed, start + width, &[width], Cache)?,
                },
                gate: d.span(&packed, start + 2 * width, &[width], Cache)?,
            })
        };
        // Projection order differs from execution order.
        layers.push(Block {
            attention: branch(0)?,
            feed_forward: branch(3 * width)?,
            convolution: branch(6 * width)?,
        });
    }
    let packed = d.linear("flow.estimator.output_modulation.weight", &shared, 1)?;
    let output = Adaptive {
        shift: d.span(&packed, 0, &[width], Cache)?,
        scale: d.span(&packed, width, &[width], Cache)?,
    };
    Ok(Modulation { layers, output })
}

#[cfg(test)]
mod tests {
    #[test]
    fn guided_flow_time_basis_uses_half_width_and_separate_banks() {
        let values = super::basis(4, 16.0, std::f32::consts::TAU);
        for (actual, expected) in values.iter().zip([1.0, 0.0, 0.0, 1.0]) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }
}
