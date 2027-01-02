//! Contiguous placement against independent live backend and device budgets.

use std::{cell::RefCell, rc::Rc};

use minifield_engine_api::{
    BackendCapabilities, BackendIdentity, ExecutorError, InferenceOps, ResourceLimits, Result,
};

use crate::{ModelWeightPlan, WeightPlan, sequence::executor::PAGE_ROWS};

mod demand;
pub(in crate::sequence) use demand::merged_prefill_bytes;
pub(crate) use demand::nested;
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

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct StreamedCache {
    pub capacity: u64,
    pub row_bytes: u64,
}

impl StreamedCache {
    fn append_bytes(self, start: u64, end: u64) -> Result<u64> {
        if start >= end || end > self.capacity {
            return Err(ExecutorError::OutOfBounds("invalid streamed cache span"));
        }
        // A shared first page must be replaced in full. Only the last
        // physical page can be shorter than PAGE_ROWS.
        let first = start - start % PAGE_ROWS;
        let last = end - 1;
        let base = last - last % PAGE_ROWS;
        let limit = base + PAGE_ROWS.min(self.capacity - base);
        product(limit - first, self.row_bytes)
    }
}

/// Assigned, disjoint physical inventories and work above their upload costs.
#[derive(Default)]
pub(crate) struct StageExtras<'a> {
    pub plans: Vec<&'a WeightPlan>,
    /// Generated F32 constants have no source requirement or parameter count.
    pub generated_weight_bytes: u64,
    /// Root rows replaceable from the checkpoint preceding the mel edge.
    pub mel_replay_rows: u64,
    pub base_bytes: u64,
    pub history_bytes: u64,
    pub append_bytes: u64,
    pub streamed_cache: Option<StreamedCache>,
    pub scratch_bytes: u64,
    /// Increment over the device peak needed to cover simultaneous host use.
    pub host_bytes: u64,
    pub largest_allocation_bytes: u64,
}

#[derive(Clone, Copy)]
pub(crate) enum Admission {
    Prepare,
    Save,
    Block { start: u64, end: u64 },
    Operation { private_growth: u64 },
    Root { capture_bytes: u64 },
    Continuation,
}

/// Incremental high-water estimates, excluding storage already live at selection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StageReport {
    pub identity: BackendIdentity,
    /// All assigned weights, including generated constants and nested sequences,
    /// before allocator padding. Excludes immutable prepared state.
    pub weight_bytes: u64,
    /// Peak including host staging, prepared state, histories and working storage.
    pub accounted_peak_bytes: u64,
    /// Device storage only; excludes host staging and completion results.
    pub device_peak_bytes: u64,
    pub largest_allocation_bytes: u64,
    /// Root and endpoint histories at their own capacities, including shared pages.
    pub history_bytes: u64,
    /// New root and endpoint history allocations, including private tails.
    pub step_history_bytes: u64,
    /// Device working storage, excluding weights, prepared state and histories.
    pub scratch_bytes: u64,
    pub budget: StageBudget,
    pub(crate) root_weight_bytes: u64,
    base_bytes: u64,
    streamed_cache: Option<StreamedCache>,
    transfer_bytes: u64,
    root_step_bytes: u64,
    root_transfer_bytes: u64,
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
        if free.is_none() && budget.safety_floor_bytes != 0 {
            return Err(ExecutorError::Unsupported("no independent device budget"));
        }
        Ok(Self {
            identity: backend.identity(),
            caps: backend.capabilities(),
            budget,
            accounted,
            device: free,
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

    // Even a zero-growth save needs the full safety floor after reclamation.
    fn fits_device(&self, bytes: u64) -> bool {
        self.device.is_none_or(|free| {
            free.checked_sub(self.budget.safety_floor_bytes)
                .is_some_and(|headroom| bytes <= headroom)
        })
    }

    fn load(&self, report: &StageReport) -> Option<Load> {
        let mut load = Load(report.accounted_peak_bytes, self.accounted);
        if let Some(free) = self.device {
            let headroom = free.checked_sub(self.budget.safety_floor_bytes)?;
            if report.device_peak_bytes > headroom {
                return None;
            }
            load = load.worst(Load(report.device_peak_bytes, headroom));
        }
        Some(load)
    }

    fn evaluate(
        &self,
        mut cost: Demand,
        auxiliary: Demand,
        extras: &StageExtras<'_>,
    ) -> Result<Option<StageReport>> {
        let root_weight_bytes = cost.weights;
        cost.include_weights(auxiliary)?;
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
        // A revisable mel segment also pins the state before its first mutable row.
        let private = product(cost.history, 3 + u64::from(extras.mel_replay_rows != 0))?;
        let pages = add(cost.kv, cost.kv_overlap)?;
        // Endpoint demand already accounts for overlapping generations. Only
        // the root's recurrent state needs the three-generation multiplier.
        let root_step = add(cost.history, cost.kv_step)?;
        let endpoint = add(extras.history_bytes, extras.append_bytes)?;
        let scratch = add(cost.scratch, extras.scratch_bytes)?;
        let transfer = add(cost.transfer, extras.host_bytes)?;
        let state = add(add(private, pages)?, add(extras.base_bytes, endpoint)?)?;
        let working = add(state, scratch)?;
        let device = add(cost.resident, working)?;
        let accounted = add(cost.resident, cost.upload.max(add(working, transfer)?))?;
        if accounted > self.accounted {
            return Ok(None);
        }
        Ok(Some(StageReport {
            identity: self.identity,
            weight_bytes: cost.weights,
            accounted_peak_bytes: accounted,
            device_peak_bytes: device,
            largest_allocation_bytes: cost.largest,
            history_bytes: add(add(cost.history, cost.kv)?, extras.history_bytes)?,
            step_history_bytes: add(root_step, extras.append_bytes)?,
            scratch_bytes: scratch,
            budget: self.budget,
            root_weight_bytes,
            base_bytes: extras.base_bytes,
            streamed_cache: extras.streamed_cache,
            transfer_bytes: transfer,
            root_step_bytes: add(root_step, cost.scratch)?,
            root_transfer_bytes: cost.transfer,
        }))
    }
}

impl StagePlan {
    pub(crate) fn select<B: InferenceOps>(
        model: &ModelWeightPlan,
        backends: &[Rc<RefCell<B>>; 2],
        policy: PlacementPolicy,
        window_bytes: u64,
        extras: [StageExtras<'_>; 2],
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
        let inventory = Inventory::new(
            model,
            window_bytes,
            max_context_tokens,
            max_step_rows,
            extras[0].mel_replay_rows,
        )?;
        let [entry_extra, exit_extra] = extras;
        let first_weights = Demand::auxiliary(&entry_extra, window_bytes)?;
        let last_weights = Demand::auxiliary(&exit_extra, window_bytes)?;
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
                let (Some(first), Some(last)) = (
                    entry.evaluate(head, first_weights, &entry_extra)?,
                    exit.evaluate(tail, last_weights, &exit_extra)?,
                ) else {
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

    // Each wave can submit one step per device. Published histories, snapshots,
    // weights and abandoned work are live charges, not new reservations.
    pub(super) fn admit<B: InferenceOps>(
        &self,
        backends: &[Rc<RefCell<B>>; 2],
        admission: Admission,
    ) -> Result<()> {
        for (index, (stage, lane)) in self.stages.iter().zip(backends).enumerate() {
            let mut available = Available::read(lane, stage.budget)?;
            if available.identity != stage.identity {
                return Err(ExecutorError::StaleBuffer);
            }
            let (device, host) = match admission {
                Admission::Save => (0, 0),
                // On drain, the residual is ready and no new entry work runs.
                Admission::Continuation if index == 0 => (0, 0),
                Admission::Continuation => (stage.root_step_bytes, stage.root_transfer_bytes),
                // A completed encoder append or earlier captured rows can
                // already be live when the next root quantum gets its permit.
                Admission::Root { capture_bytes } => {
                    let capture = if index == 1 { capture_bytes } else { 0 };
                    (
                        add(stage.root_step_bytes, capture)?,
                        stage.root_transfer_bytes,
                    )
                }
                Admission::Block { start, end } if index == 0 => {
                    let cache = stage.streamed_cache.ok_or(ExecutorError::InvalidArgument(
                        "missing streamed cache geometry",
                    ))?;
                    let full = product(cache.capacity, cache.row_bytes)?;
                    let root = stage
                        .step_history_bytes
                        .checked_sub(full)
                        .ok_or(ExecutorError::Overflow("streamed append reservation"))?;
                    let history = add(root, cache.append_bytes(start, end)?)?;
                    (add(history, stage.scratch_bytes)?, stage.transfer_bytes)
                }
                Admission::Prepare | Admission::Operation { .. } | Admission::Block { .. } => {
                    let step = add(stage.step_history_bytes, stage.scratch_bytes)?;
                    let extra = match admission {
                        Admission::Prepare => stage.base_bytes,
                        Admission::Operation { private_growth } if index == 1 => private_growth,
                        _ => 0,
                    };
                    (add(step, extra)?, stage.transfer_bytes)
                }
            };
            let accounted = add(device, host)?;
            if accounted <= available.accounted && !available.fits_device(device) {
                available.reclaim(lane)?;
            }
            if accounted > available.accounted || !available.fits_device(device) {
                return Err(ExecutorError::ResourceLimit(
                    "stage working set no longer fits",
                ));
            }
        }
        Ok(())
    }
}
