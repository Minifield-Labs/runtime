//! Additional pre-normalized residual branches for continuous encoders and conditioned decoders.

use super::{
    ExecutorError, Inventory, LayerWeightRole as Role, ModelWeightRole, NormStyle, PlannedRole,
    Result, SequenceModelConfig, WeightFormat, WeightLayout, push,
};
use minifield_engine_api::GqaSpec;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Branches {
    Standard,
    /// Absolute-position input, full visibility within each cached append.
    Append,
    Expanded {
        width: u32,
        epsilon: f32,
        ffn_scale: f32,
    },
    Cross {
        source_width: u32,
        kv_heads: u32,
    },
}

impl Branches {
    pub(in crate::sequence) fn validate(
        self,
        c: &SequenceModelConfig,
        format: WeightFormat,
    ) -> Result<()> {
        if self == Self::Append {
            if format != WeightFormat::Dense {
                return Err(ExecutorError::Unsupported(
                    "append attention requires dense weights",
                ));
            }
            return c.validate_append();
        }
        c.validate()?;
        if self == Self::Standard {
            return Ok(());
        }
        if format != WeightFormat::Dense
            || c.norm_style != NormStyle::PreNorm
            || c.is_composed()
            || !c.layers.iter().all(|kind| kind.is_attention())
        {
            return Err(ExecutorError::Unsupported(
                "additional branches require dense pre-normalized attention",
            ));
        }
        match self {
            Self::Expanded {
                width,
                epsilon,
                ffn_scale,
            } => {
                if width == 0
                    || !epsilon.is_finite()
                    || epsilon <= 0.0
                    || !ffn_scale.is_finite()
                    || ffn_scale <= 0.0
                    || c.vocab_size != 0
                {
                    return Err(ExecutorError::InvalidArgument(
                        "invalid expanded encoder block",
                    ));
                }
                c.hidden_size
                    .checked_mul(2)
                    .ok_or(ExecutorError::Overflow("GLU projection width"))?;
            }
            Self::Cross {
                source_width,
                kv_heads,
            } => {
                if source_width == 0 || c.vocab_size == 0 || c.num_labels.is_some() {
                    return Err(ExecutorError::InvalidArgument(
                        "cross attention needs a source and vocabulary head",
                    ));
                }
                GqaSpec::new(c.attention_heads, kv_heads, c.head_dim)?;
            }
            Self::Standard | Self::Append => {}
        }
        Ok(())
    }
}

impl Inventory<'_> {
    pub(super) fn branches(
        &mut self,
        config: &SequenceModelConfig,
        index: usize,
        branches: Branches,
    ) -> Result<()> {
        let h = u64::from(config.hidden_size);
        let f = u64::from(config.effective_intermediate_size);
        let mut dense = |role: Role, dims: &[u64]| {
            let binding = ModelWeightRole::Layer { index, role };
            let logical = binding.logical_name(self.prefix);
            let physical = format!("{}model.layers.{index}.{}", self.prefix, role.suffix());
            let first = self.requirements.len();
            push(
                &mut self.requirements,
                &logical,
                &physical,
                self.dtype,
                dims,
                WeightLayout::Identity,
                None,
            )?;
            self.roles.insert(
                binding,
                PlannedRole {
                    first,
                    format: WeightFormat::Dense,
                },
            );
            Ok::<_, ExecutorError>(())
        };
        match branches {
            Branches::Standard => {}
            Branches::Append => {
                let dim = u64::from(config.head_dim);
                dense(Role::QueryBias, &[u64::from(config.attention_heads) * dim])?;
                dense(Role::ValueBias, &[u64::from(config.key_value_heads) * dim])?;
                dense(Role::FfnBias1, &[f])?;
                for role in [
                    Role::OperatorNormBias,
                    Role::FfnNormBias,
                    Role::OutputBias,
                    Role::FfnBias2,
                ] {
                    dense(role, &[h])?;
                }
            }
            Branches::Expanded { width, .. } => {
                for role in [
                    Role::LeadingNorm,
                    Role::ConvNorm,
                    Role::OutputBias,
                    Role::LeadingBias2,
                    Role::FfnBias2,
                    Role::ConvOutBias,
                ] {
                    dense(role, &[h])?;
                }
                for role in [
                    Role::LeadingBias1,
                    Role::LeadingBias3,
                    Role::FfnBias1,
                    Role::FfnBias3,
                ] {
                    dense(role, &[f])?;
                }
                dense(Role::LeadingW1, &[f, h])?;
                dense(Role::LeadingW3, &[f, h])?;
                dense(Role::LeadingW2, &[h, f])?;
                dense(Role::ConvInBias, &[2 * h])?;
                dense(Role::ConvParameters, &[5, h])?;
                for (role, name, shape) in [
                    (Role::ConvInProjection, "conv.in_proj", vec![2 * h, h]),
                    (Role::ConvOutProjection, "conv.out_proj", vec![h, h]),
                    (Role::ConvKernel, "conv.conv", vec![h, 1, u64::from(width)]),
                ] {
                    self.add(
                        ModelWeightRole::Layer { index, role },
                        &format!("model.layers.{index}.{name}"),
                        &shape,
                    )?;
                }
            }
            Branches::Cross { kv_heads, .. } => {
                let dim = u64::from(config.head_dim);
                let q = u64::from(config.attention_heads) * dim;
                let kv = u64::from(kv_heads) * dim;
                dense(Role::CrossNorm, &[h])?;
                dense(Role::CrossQueryNorm, &[dim])?;
                dense(Role::CrossKeyNorm, &[dim])?;
                dense(Role::CrossQuery, &[q, h])?;
                dense(Role::CrossKey, &[kv, h])?;
                dense(Role::CrossValue, &[kv, h])?;
                dense(Role::CrossOutput, &[h, q])?;
            }
        }
        Ok(())
    }
}
