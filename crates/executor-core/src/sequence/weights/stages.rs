//! Restrict a checked sequence inventory without renaming any stored tensor.

use super::{
    Branches, ExecutorError, ModelTypedWeights, ModelWeightPlan, ModelWeightRole, PlannedRole,
    Result, WeightFormat, WeightPlan, WeightRequirement,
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
        if layers < 2
            || layers != self.global_layers
            || self.branches != Branches::Standard
            || self.config.tie_embedding
            || !self.roles.contains_key(&Role::UntiedLmHead)
        {
            return Err(ExecutorError::Unsupported(
                "sequence placement needs a complete backbone and an independent vocabulary head",
            ));
        }
        let mut roles: Vec<_> = self.roles.iter().collect();
        roles.sort_unstable_by_key(|(_, planned)| planned.first);
        let requirements = &self.plan.requirements;
        let mut next = 0;
        for (&role, &planned) in roles {
            let layer = match role {
                Role::TokenEmbedding => 0,
                Role::Layer { index, .. } if index < layers => index,
                Role::EmbeddingNorm | Role::UntiedLmHead => layers - 1,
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
            if group.iter().any(|item| item.tied_to_role.is_some()) {
                return Err(ExecutorError::Unsupported("tied sequence stage weights"));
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
            stage.plan.requirements.extend_from_slice(group);
            stage.roles.insert(local, planned);
        })?;
        for stage in &stages {
            stage.config.validate()?;
        }
        Ok(stages)
    }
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
