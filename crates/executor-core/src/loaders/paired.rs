//! Route checked physical outputs, not container records. A format may produce
//! several outputs (for example codes and scales) from one source record.

use std::collections::HashMap;

use minifield_engine_api::{ExecutorError, InferenceOps, Result, TensorBinding};

use super::{LoaderPoll, TypedWeights, WeightPlan, publication::Publication};

/// One local physical slot per participating lane, indexed by lane.
type Route = [Option<usize>; 2];
type Pair<Buffer> = [TypedWeights<Buffer>; 2];

pub(super) struct PairedPublication<B: InferenceOps> {
    routes: Vec<Route>,
    pub(super) stages: [Publication<B::Fence, B::Buffer>; 2],
    first: Option<TypedWeights<B::Buffer>>,
}

impl<B: InferenceOps> PairedPublication<B> {
    pub(super) fn new() -> Self {
        Self {
            routes: Vec::new(),
            stages: [Publication::new(), Publication::new()],
            first: None,
        }
    }

    /// Bind both leases before staging and on every poll, including while the
    /// second publication is waiting and the first is already privately held.
    pub(super) fn bind(&mut self, backends: [&B; 2]) -> Result<()> {
        if let Some(first) = &self.first {
            if !first.matches_backend_lease(&backends[0].lease()) {
                return Err(ExecutorError::StaleBuffer);
            }
        } else {
            self.stages[0].bind_backend(backends[0])?;
        }
        self.stages[1].bind_backend(backends[1])
    }

    /// The adapter validates physical names, shapes and dtypes against the
    /// merged plan. Binding order need not match either plan or file order.
    pub(super) fn prepare(
        &mut self,
        merged: &WeightPlan,
        bindings: Vec<TensorBinding>,
        output_count: usize,
        plans: [&WeightPlan; 2],
    ) -> Result<()> {
        if output_count != merged.physical_count() || bindings.len() != merged.requirements.len() {
            return Err(ExecutorError::MissingRequiredTensor);
        }
        let mut physical = HashMap::with_capacity(bindings.len());
        for binding in bindings {
            if physical
                .insert(binding.role, binding.tensor_index)
                .is_some()
            {
                return Err(ExecutorError::DuplicateName);
            }
        }
        let mut destinations = HashMap::with_capacity(physical.len());
        for (lane, plan) in plans.iter().enumerate() {
            if plan.config_name != merged.config_name {
                return Err(ExecutorError::InvalidLayout(
                    "stage config differs from inventory",
                ));
            }
            for (slot, item) in plan.requirements.iter().enumerate() {
                if destinations
                    .insert(item.role.as_str(), (lane, slot))
                    .is_some()
                {
                    return Err(ExecutorError::DuplicateName);
                }
            }
        }
        let mut routes: Vec<Route> = vec![[None; 2]; output_count];
        let mut local = plans.map(|plan| Vec::with_capacity(plan.requirements.len()));
        // Walk the merged declaration so a direct alias must follow the sole
        // canonical role, even if the alias lane was listed first.
        for item in &merged.requirements {
            let (role, index) = physical
                .remove_entry(&item.role)
                .ok_or(ExecutorError::MissingRequiredTensor)?;
            let (lane, slot) = destinations
                .remove(role.as_str())
                .ok_or(ExecutorError::MissingRequiredTensor)?;
            let expected = &plans[lane].requirements[slot];
            if expected.tied_to_role.is_some() || !expected.same_storage(item) {
                return Err(ExecutorError::InvalidLayout(
                    "stage binding differs from the complete inventory",
                ));
            }
            let route = routes
                .get_mut(index)
                .ok_or(ExecutorError::MissingRequiredTensor)?;
            let other = 1 - lane;
            match (&item.tied_to_role, route[other]) {
                (None, None) => {}
                (Some(target), Some(canonical)) => {
                    let source = &plans[other].requirements[canonical];
                    if source.role != *target || !source.same_storage(item) {
                        return Err(ExecutorError::InvalidTie);
                    }
                }
                _ => return Err(ExecutorError::InvalidTie),
            }
            if route[lane].replace(slot).is_some() {
                return Err(ExecutorError::InvalidTie);
            }
            local[lane].push(TensorBinding {
                role,
                tensor_index: slot,
            });
        }
        if !destinations.is_empty() || routes.contains(&[None; 2]) {
            return Err(ExecutorError::UnexpectedTensor);
        }
        for (lane, bindings) in local.into_iter().enumerate() {
            self.stages[lane].prepare_promoted(
                plans[lane],
                bindings,
                plans[lane].requirements.len(),
            )?;
        }
        self.routes = routes;
        Ok(())
    }

    pub(super) fn route(&self, output: usize) -> Result<Route> {
        self.routes
            .get(output)
            .copied()
            .ok_or(ExecutorError::MissingRequiredTensor)
    }

    /// Call only after checking the adapter's complete source identity. Drop
    /// the transaction on any error to retire both publications independently.
    pub(super) fn poll_finish(
        &mut self,
        backends: &mut [&mut B; 2],
        config_hash: [u8; 32],
        asset_hash: [u8; 32],
    ) -> Result<Option<Pair<B::Buffer>>> {
        self.routes = Vec::new();
        let lane = usize::from(self.first.is_some());
        let LoaderPoll::Ready(result) =
            self.stages[lane].poll_step(backends[lane], config_hash, asset_hash)
        else {
            return Ok(None);
        };
        let weights = result.map_err(|e| e.cause)?;
        if let Some(first) = self.first.take() {
            Ok(Some([first, weights]))
        } else {
            self.first = Some(weights);
            Ok(None)
        }
    }
}
