//! Contiguous placement against independent live backend and device budgets.

use std::{cell::RefCell, rc::Rc};

use minifield_engine_api::{
    BackendCapabilities, BackendIdentity, ExecutorError, InferenceOps, ResourceLimits, Result,
};

use crate::ModelWeightPlan;

mod demand;
use demand::{Demand, Inventory};

#[cfg(test)]
mod tests;

/// Limits of one lane. The device floor is independent of backend accounting.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StageBudget {
    pub limits: ResourceLimits,
    pub safety_floor_bytes: u64,
}

impl StageBudget {
    /// Use the supplied backend limits without an additional driver reserve.
    #[must_use]
    pub const fn new(limits: ResourceLimits) -> Self {
        Self {
            limits,
            safety_floor_bytes: 0,
        }
    }
}

/// Bounds for one paired graph, in entry then continuation order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlacementPolicy {
    pub budgets: [StageBudget; 2],
    pub max_context_tokens: u64,
    pub max_step_rows: u64,
    /// First layer of the continuation, or minimize worst lane utilization.
    pub cut: Option<usize>,
}

/// Incremental high-water estimates, excluding storage already live at selection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StageReport {
    pub identity: BackendIdentity,
    /// Distinct uploaded tensor bytes, before any allocator padding.
    pub weight_bytes: u64,
    pub accounted_peak_bytes: u64,
    /// Device storage only; excludes host staging and completion results.
    pub device_peak_bytes: u64,
    pub largest_allocation_bytes: u64,
    /// One complete history at the declared capacity, including shared pages.
    pub history_bytes: u64,
    /// Maximum new history allocation in one append, including private tails.
    pub step_history_bytes: u64,
    pub scratch_bytes: u64,
    pub budget: StageBudget,
    transfer_bytes: u64,
}

/// One logical graph with ranges `0..cut` and `cut..layer_count`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StagePlan {
    pub cut: usize,
    pub layer_count: usize,
    pub max_context_tokens: u64,
    pub max_step_rows: u64,
    pub stages: [StageReport; 2],
}

fn add(left: u64, right: u64) -> Result<u64> {
    left.checked_add(right)
        .ok_or(ExecutorError::Overflow("stage byte sum"))
}

fn product(left: u64, right: u64) -> Result<u64> {
    left.checked_mul(right)
        .ok_or(ExecutorError::Overflow("stage extent"))
}

// Compare exact fractions, including ties near the u64 limit.
#[derive(Clone, Copy)]
struct Load(u64, u64);

impl Load {
    fn below(self, other: Self) -> bool {
        u128::from(self.0) * u128::from(other.1) < u128::from(other.0) * u128::from(self.1)
    }

    fn worst(self, other: Self) -> Self {
        if self.below(other) { other } else { self }
    }
}

struct Available {
    identity: BackendIdentity,
    caps: BackendCapabilities,
    budget: StageBudget,
    accounted: u64,
    device: Option<u64>,
}

impl Available {
    fn read<B: InferenceOps>(lane: &RefCell<B>, budget: StageBudget) -> Result<Self> {
        let backend = lane
            .try_borrow()
            .map_err(|_| ExecutorError::BackendFailure("stage backend is busy"))?;
        let free = backend.driver_free_bytes()?;
        let report = backend.admission_report()?;
        let limits = budget.limits;
        if report.pending_operations >= limits.max_pending_operations {
            return Err(ExecutorError::ResourceLimit("no pending stage slot"));
        }
        // Driver free already excludes live storage, including idle pools.
        let accounted = limits
            .max_total_bytes
            .checked_sub(report.total_owned_bytes()?)
            .ok_or(ExecutorError::ResourceLimit(
                "stage budget already exceeded",
            ))?;
        let device = match free {
            Some(free) => Some(free.saturating_sub(budget.safety_floor_bytes)),
            None if budget.safety_floor_bytes == 0 => None,
            None => return Err(ExecutorError::Unsupported("no independent device budget")),
        };
        Ok(Self {
            identity: backend.identity(),
            caps: backend.capabilities(),
            budget,
            accounted,
            device,
        })
    }

    fn reclaim<B: InferenceOps>(&mut self, lane: &RefCell<B>) -> Result<bool> {
        if !lane
            .try_borrow()
            .map_err(|_| ExecutorError::BackendFailure("stage backend is busy"))?
            .release_idle_device_scratch()?
        {
            return Ok(false);
        }
        let updated = Self::read(lane, self.budget)?;
        if updated.identity != self.identity {
            return Err(ExecutorError::StaleBuffer);
        }
        *self = updated;
        Ok(true)
    }

    fn load(&self, report: &StageReport) -> Option<Load> {
        let mut load = Load(report.accounted_peak_bytes, self.accounted);
        if let Some(free) = self.device {
            if report.device_peak_bytes > free {
                return None;
            }
            load = load.worst(Load(report.device_peak_bytes, free));
        }
        Some(load)
    }

    fn evaluate(&self, cost: Demand) -> Result<Option<StageReport>> {
        if cost.largest
            > self
                .budget
                .limits
                .max_allocation_bytes
                .min(self.caps.max_allocation_bytes)
            || cost.elements > self.caps.max_elements
            || cost.rank > self.caps.max_rank
        {
            return Ok(None);
        }
        // Atomic multi-quantum prefill can retain the committed generation,
        // the previous private quantum and its successor through one fence.
        let private = product(cost.history, 3)?;
        let pages = add(cost.kv, cost.kv_overlap)?;
        let working = add(add(private, pages)?, cost.scratch)?;
        let device = add(cost.resident, working)?;
        let accounted = add(cost.resident, cost.upload.max(add(working, cost.transfer)?))?;
        if accounted > self.accounted {
            return Ok(None);
        }
        Ok(Some(StageReport {
            identity: self.identity,
            weight_bytes: cost.weights,
            accounted_peak_bytes: accounted,
            device_peak_bytes: device,
            largest_allocation_bytes: cost.largest,
            history_bytes: add(cost.history, cost.kv)?,
            step_history_bytes: add(cost.history, cost.kv_step)?,
            scratch_bytes: cost.scratch,
            budget: self.budget,
            transfer_bytes: cost.transfer,
        }))
    }
}

impl StagePlan {
    pub(crate) fn select<B: InferenceOps>(
        model: &ModelWeightPlan,
        backends: &[Rc<RefCell<B>>; 2],
        policy: PlacementPolicy,
        window_bytes: u64,
    ) -> Result<Self> {
        let config = model.config();
        let layer_count = config.layers.len();
        let max_context_tokens = policy
            .max_context_tokens
            .min(config.max_position_embeddings.unwrap_or(u64::MAX));
        let max_step_rows = policy.max_step_rows.min(max_context_tokens);
        if max_step_rows == 0
            || layer_count < 2
            || policy.cut.is_some_and(|k| !(1..layer_count).contains(&k))
        {
            return Err(ExecutorError::InvalidArgument(
                "invalid stage bounds or cut",
            ));
        }
        let mut entry = Available::read(&backends[0], policy.budgets[0])?;
        let mut exit = Available::read(&backends[1], policy.budgets[1])?;
        let inventory = Inventory::new(model, window_bytes, max_context_tokens, max_step_rows)?;
        let mut suffix = inventory.stage(true, exit.device.is_some())?;
        let mut tails = Vec::with_capacity(layer_count - 1);
        for index in (1..layer_count).rev() {
            tails.push(suffix.include(index)?);
        }
        let mut reclaimed = false;
        loop {
            let mut prefix = inventory.stage(false, entry.device.is_some())?;
            let mut best = None;
            let mut pressure = [false; 2];
            for (index, &tail) in tails.iter().rev().enumerate() {
                let cut = index + 1;
                let head = prefix.include(index)?;
                if policy.cut.is_some_and(|required| cut != required) {
                    continue;
                }
                let (Some(first), Some(last)) = (entry.evaluate(head)?, exit.evaluate(tail)?)
                else {
                    continue;
                };
                let loads = (entry.load(&first), exit.load(&last));
                let (Some(a), Some(b)) = loads else {
                    pressure[0] |= loads.0.is_none();
                    pressure[1] |= loads.1.is_none();
                    continue;
                };
                let load = a.worst(b);
                if best.as_ref().is_none_or(|(prior, _)| load.below(*prior)) {
                    best = Some((
                        load,
                        Self {
                            cut,
                            layer_count,
                            max_context_tokens,
                            max_step_rows,
                            stages: [first, last],
                        },
                    ));
                }
            }
            if let Some((_, plan)) = best {
                return Ok(plan);
            }
            // Reclaim only if no cut fits and driver headroom alone blocked
            // an otherwise feasible cut. Never credit a predicted pool size.
            if !reclaimed {
                for (i, lane) in [&mut entry, &mut exit].into_iter().enumerate() {
                    if pressure[i] {
                        reclaimed |= lane.reclaim(&backends[i])?;
                    }
                }
                if reclaimed {
                    continue;
                }
            }
            return Err(ExecutorError::ResourceLimit("no feasible stage placement"));
        }
    }

    // The paired lane serializes staging. Already published histories, snapshots,
    // weights and abandoned work are live charges, not new reservations.
    pub(crate) fn admit<B: InferenceOps>(&self, backends: &[Rc<RefCell<B>>; 2]) -> Result<()> {
        for (stage, lane) in self.stages.iter().zip(backends) {
            let mut available = Available::read(lane, stage.budget)?;
            if available.identity != stage.identity {
                return Err(ExecutorError::StaleBuffer);
            }
            let device = add(stage.step_history_bytes, stage.scratch_bytes)?;
            let accounted = add(device, stage.transfer_bytes)?;
            if accounted <= available.accounted
                && available.device.is_some_and(|free| device > free)
            {
                available.reclaim(lane)?;
            }
            if accounted > available.accounted || available.device.is_some_and(|free| device > free)
            {
                return Err(ExecutorError::ResourceLimit(
                    "stage working set no longer fits",
                ));
            }
        }
        Ok(())
    }
}
