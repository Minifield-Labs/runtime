//! Restrict a checked sequence inventory without renaming any stored tensor.

use super::{
    Branches, EMBEDDING_ROLE, ExecutorError, ModelTypedWeights, ModelWeightPlan, ModelWeightRole,
    PlannedRole, Result, TIED_HEAD_ROLE, WeightFormat, WeightPlan, WeightRequirement,
};
use std::ops::Range;

impl ModelWeightPlan {
    /// Attribute endpoint operands to the nearest layer. Each split stream pair
    /// is visited together, in requirement order, regardless of payload order.
    fn visit_stage_roles<'a>(
        &'a self,
        mut visit: impl FnMut(usize, ModelWeightRole, PlannedRole, &'a [WeightRequirement]),
    ) -> Result<()> {
        use ModelWeightRole as Role;
        let layers = self.config.layers.len();
        let head = Role::lm_head(self.config.tie_embedding).0;
        if layers < 2
            || layers != self.global_layers
            || self.branches != Branches::Standard
            || !self.roles.contains_key(&Role::TokenEmbedding)
            || !self.roles.contains_key(&head)
        {
            return Err(ExecutorError::Unsupported(
                "sequence placement needs a complete backbone and a vocabulary head",
            ));
        }
        let mut roles: Vec<_> = self.roles.iter().collect();
        roles.sort_unstable_by_key(|(_, planned)| planned.first);
        let requirements = &self.plan.requirements;
        let mut next = 0;
        let mut embedding = None;
        for (&role, &planned) in roles {
            let layer = match role {
                Role::TokenEmbedding => 0,
                Role::Layer { index, .. } if index < layers => index,
                Role::EmbeddingNorm => layers - 1,
                role if role == head => layers - 1,
                _ => {
                    return Err(ExecutorError::Unsupported(
                        "unsupported sequence stage role",
                    ));
                }
            };
            let end = next + 1 + usize::from(planned.format.is_packed());
            if planned.first != next || end > requirements.len() {
                return Err(ExecutorError::InvalidLayout("invalid stage role coverage"));
            }
            let group = &requirements[next..end];
            if role == Role::TiedLmHead {
                let (format, source) = embedding.ok_or(ExecutorError::InvalidTie)?;
                if format != planned.format {
                    return Err(ExecutorError::InvalidTie);
                }
                validate_head_tie(source, group)?;
            } else if group.iter().any(|item| item.tied_to_role.is_some()) {
                return Err(ExecutorError::InvalidTie);
            } else if role == Role::TokenEmbedding {
                embedding = Some((planned.format, group));
            }
            visit(layer, role, planned, group);
            next = end;
        }
        if next != requirements.len() {
            return Err(ExecutorError::InvalidLayout("unclaimed stage operands"));
        }
        Ok(())
    }

    pub(in crate::sequence) fn stage_range(&self) -> Range<usize> {
        self.stage_start..self.stage_start + self.config.layers.len()
    }

    pub(in crate::sequence) fn global_layers(&self) -> usize {
        self.global_layers
    }

    pub(in crate::sequence) fn operand_format(
        &self,
        role: ModelWeightRole,
    ) -> Result<WeightFormat> {
        self.roles
            .get(&role)
            .map(|planned| planned.format)
            .ok_or(ExecutorError::MissingRequiredTensor)
    }

    pub(crate) fn stage_requirements(&self) -> Result<Vec<(usize, &WeightRequirement)>> {
        let mut owners = Vec::with_capacity(self.plan.requirements.len());
        self.visit_stage_roles(|layer, _, _, group| {
            owners.extend(group.iter().map(|item| (layer, item)));
        })?;
        Ok(owners)
    }

    pub(crate) fn stages(&self, cut: usize) -> Result<[Self; 2]> {
        let layers = self.config.layers.len();
        if !(1..layers).contains(&cut) {
            return Err(ExecutorError::OutOfBounds("empty sequence stage"));
        }
        let mut stages = [0..cut, cut..layers].map(|range| {
            let mut config = self.config.clone();
            config.layers.truncate(range.end);
            config.layers.drain(..range.start);
            if !config.has_attention() {
                config.attention_gate = false;
            }
            Self {
                branches: self.branches,
                config,
                stage_start: range.start,
                global_layers: layers,
                format: self.format,
                plan: WeightPlan {
                    config_name: self.plan.config_name.clone(),
                    requirements: Vec::new(),
                },
                roles: std::collections::HashMap::new(),
            }
        });
        self.visit_stage_roles(|layer, role, mut planned, group| {
            let stage = &mut stages[usize::from(layer >= cut)];
            // The recorder indexes a local cache. Keep global semantic names
            // in the physical plan used by publication and lease validation.
            let local = match role {
                ModelWeightRole::Layer { index, role } => ModelWeightRole::Layer {
                    index: index - stage.stage_start,
                    role,
                },
                endpoint => endpoint,
            };
            planned.first = stage.plan.requirements.len();
            // Only the merged inventory aliases the input. Each local role
            // binds its own upload, even when both read the same source.
            stage
                .plan
                .requirements
                .extend(group.iter().map(|item| WeightRequirement {
                    role: item.role.clone(),
                    tensor_name: item.tensor_name.clone(),
                    tied_to_role: None,
                    ..*item
                }));
            stage.roles.insert(local, planned);
        })?;
        for stage in &stages {
            stage.config.validate()?;
        }
        Ok(stages)
    }
}

fn validate_head_tie(source: &[WeightRequirement], head: &[WeightRequirement]) -> Result<()> {
    // Both groups have the same checked format and stream order.
    let suffixes: &[&str] = if source.len() == 1 {
        &[""]
    } else {
        &[".codes", ".scales"]
    };
    for ((input, output), &suffix) in source.iter().zip(head).zip(suffixes) {
        if input.role.strip_prefix(EMBEDDING_ROLE) != Some(suffix)
            || output.role.strip_prefix(TIED_HEAD_ROLE) != Some(suffix)
            || output.tied_to_role.as_ref() != Some(&input.role)
            || output.tensor_name != input.tensor_name
            || output.source_shape != input.source_shape
            || output.storage_dtype != input.storage_dtype
            || output.layout != input.layout
        {
            return Err(ExecutorError::InvalidTie);
        }
    }
    Ok(())
}

impl<Buffer> ModelTypedWeights<Buffer> {
    pub(crate) fn stage_start(&self) -> usize {
        self.stage_start
    }

    pub(crate) fn global_layers(&self) -> usize {
        self.global_layers
    }

    pub(crate) fn stage_range(&self) -> Range<usize> {
        self.stage_start..self.stage_start + self.config.layers.len()
    }

    pub(crate) fn is_terminal(&self) -> bool {
        self.stage_range().end == self.global_layers()
    }
}

#[cfg(test)]
#[test]
fn stage_placement_rejects_partial_crossed_and_non_head_aliases() -> Result<()> {
    let config = crate::parse_sequence_config(
        br#"{
        "hidden_size":128, "intermediate_size":128, "norm_eps":1e-5, "conv_width":3,
        "vocab_size":7, "tie_word_embeddings":true, "dtype":"f32",
        "num_hidden_layers":2, "layer_types":["conv","conv"]
    }"#,
    )?;
    let plan = ModelWeightPlan::from_config_with_format(config, WeightFormat::Nf4V1)?;
    let head = plan.roles[&ModelWeightRole::TiedLmHead].first;
    let norm = plan.roles[&ModelWeightRole::EmbeddingNorm].first;
    let reject = |change: &dyn Fn(&mut [WeightRequirement])| {
        let mut invalid = plan.clone();
        change(&mut invalid.plan.requirements);
        assert_eq!(invalid.stages(1), Err(ExecutorError::InvalidTie));
    };
    reject(&|items| items[head + 1].tied_to_role = None);
    reject(&|items| items[head + 1].tied_to_role = items[head].tied_to_role.clone());
    reject(&|items| items[head].tensor_name = items[norm].tensor_name.clone());
    reject(&|items| items[norm].tied_to_role = items[head].tied_to_role.clone());
    Ok(())
}
