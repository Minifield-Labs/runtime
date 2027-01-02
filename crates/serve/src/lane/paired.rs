//! Two physical devices owned by one worker, in execution order.

use super::{
    Device, Devices, ExecutorError, Fault, InferenceOps, KernelCacheConfig, Lane, LoadSource,
    Outcome, PairRoute, PairStats, Resident, ResidentModel, Stats, assets, backend_stats, limits,
    wire,
};
use minifield_backend_cuda::CudaBackend;
use minifield_engine_api::FenceRetirement;
use minifield_executor_core::session::{PlacementPolicy, StagePlan};
use minifield_native_bundle::{OpenError, PairAssets, cuda::CudaPair};
use serde::Serialize;
use std::io::{self, Write};

pub(super) fn initialize(
    device: Device,
    owner: u64,
    bytes: u64,
    continuation: (Device, u64, u64),
    cache: &KernelCacheConfig,
) -> Result<Lane<CudaBackend, CudaPair>, ExecutorError> {
    let (Device::Cuda(first), (Device::Cuda(second), other_owner, other_bytes)) =
        (device, continuation)
    else {
        return Err(ExecutorError::Unsupported("CUDA pair required"));
    };
    let pair = CudaPair::new(
        [owner, other_owner],
        [first, second],
        [limits(bytes), limits(other_bytes)],
        cache,
    )?;
    Ok(Lane::with_devices(pair))
}

impl Devices<CudaBackend> for CudaPair {
    type Load = PairAssets<CudaBackend>;
    const PAIRED: bool = true;

    fn load(&self, source: &LoadSource, route: Option<PairRoute>) -> Result<Self::Load, Fault> {
        let ordinal = self.handles()[1].borrow().device_info().ordinal;
        let (max_context_tokens, files) =
            assets::pair_source(source, route, Device::Cuda(ordinal))?;
        let policy = PlacementPolicy {
            budgets: self.budgets(source.free_vram_reserve_bytes)?,
            max_context_tokens,
            max_step_rows: if route.is_some() { 64 } else { 32 },
            cut: route.and_then(|policy| policy.cut),
        };
        match files {
            Some(files) => PairAssets::new_gguf(self.backends(), files, policy, None),
            None => PairAssets::new(self.backends(), &source.path, policy, None),
        }
        .map_err(|error| match error {
            OpenError::NotFound => Fault::NotFound,
            OpenError::Invalid(error) => error.into(),
        })
    }

    fn pending_load(task: &Self::Load) -> Outcome {
        if task.waiting_for_stage() {
            Outcome::WaitingForStage
        } else if task.host_ready() {
            Outcome::Yielded
        } else {
            Outcome::Pending
        }
    }

    fn poll_retired(&self) -> Result<(), ExecutorError> {
        for backend in self.handles() {
            backend.borrow().poll_retired_fences()?;
        }
        Ok(())
    }

    fn stats(&self) -> Result<(Stats, Option<Box<PairStats>>), ExecutorError> {
        let [first, second] = self.handles();
        let snapshot =
            |backend: &CudaBackend| backend_stats(backend, None, Some(backend.dispatch_total()));
        let first = first.borrow();
        let second = second.borrow();
        let primary = snapshot(&first)?;
        let continuation = snapshot(&second)?;
        let reserved = first.lease().is_reserved() || second.lease().is_reserved();
        // Detached copies can outlive their loader. A retired cursor can also
        // retain pages after the last device event was reaped by resource_report.
        let retire = primary.report.pending_operations != 0
            || continuation.report.pending_operations != 0
            || first.fence_retirement().has_unresolved()
            || second.fence_retirement().has_unresolved();
        let pair = PairStats {
            continuation,
            reserved,
            retire,
        };
        Ok((primary, Some(Box::new(pair))))
    }

    fn placement(
        &self,
        model: &ResidentModel<CudaBackend>,
        route: Option<PairRoute>,
    ) -> Result<Option<Box<wire::ModelPlacement>>, Fault> {
        let plan = model.placement().ok_or(Fault::BackendFailure)?;
        let placement = describe(model, plan);
        if let Some(route) = route {
            if model.capabilities().max_tokens != route.max_tokens
                || plan.max_context_tokens != route.max_tokens
            {
                return Err(Fault::ResourceLimit);
            }
            report(self, Event::Candidate, plan, &placement)?;
        }
        Ok(Some(Box::new(placement)))
    }

    fn remove(&self, resident: Resident<CudaBackend>) -> Result<(), ExecutorError> {
        if resident.routed {
            // Copy only immutable metadata. Pending transfers can still own
            // allocations after the last resident handle is gone.
            let plan = *resident
                .model
                .placement()
                .ok_or(ExecutorError::WrongBackend)?;
            let placement = describe(&resident.model, &plan);
            drop(resident);
            self.poll_retired()?;
            report(self, Event::Removed, &plan, &placement)?;
        }
        Ok(())
    }
}

fn describe(model: &ResidentModel<CudaBackend>, plan: &StagePlan) -> wire::ModelPlacement {
    let stages = std::array::from_fn(|index| {
        let stage = plan.stages[index];
        wire::StageSummary {
            device: Device::Cuda(stage.identity.ordinal),
            start: if index == 0 { 0 } else { plan.cut },
            end: if index == 0 {
                plan.cut
            } else {
                plan.layer_count
            },
            weight_bytes: stage.weight_bytes,
        }
    });
    wire::ModelPlacement {
        continuation_device: stages[1].device,
        stages,
        config_sha256: model.config_hash(),
        asset_sha256: model.weights_hash(),
    }
}

#[derive(Clone, Copy, Serialize)]
enum Event {
    #[serde(rename = "pair_candidate")]
    Candidate,
    #[serde(rename = "pair_removed")]
    Removed,
}

#[derive(Serialize)]
struct Report {
    event: Event,
    #[serde(serialize_with = "wire::digest")]
    config_sha256: [u8; 32],
    #[serde(serialize_with = "wire::digest")]
    asset_sha256: [u8; 32],
    cut: usize,
    max_step_rows: u64,
    stages: [Stage; 2],
}

#[derive(Serialize)]
struct Stage {
    #[serde(flatten)]
    placement: wire::StageSummary,
    limit_bytes: u64,
    accounted_bytes: u64,
    peak_bytes: u64,
    free_bytes: u64,
    pending_operations: u32,
    dispatches: u64,
}

fn report(
    pair: &CudaPair,
    event: Event,
    plan: &StagePlan,
    placement: &wire::ModelPlacement,
) -> Result<(), ExecutorError> {
    let snapshot = |index: usize| -> Result<Stage, ExecutorError> {
        let backend = pair.handles()[index].borrow();
        let stage = &plan.stages[index];
        if backend.identity() != stage.identity
            || backend.device_info().ordinal != stage.identity.ordinal
        {
            return Err(ExecutorError::WrongBackend);
        }
        let (free_bytes, _) = backend.memory_info()?;
        if matches!(event, Event::Candidate) && free_bytes < stage.budget.safety_floor_bytes {
            return Err(ExecutorError::ResourceLimit("CUDA stage memory reserve"));
        }
        let counters = backend.resource_report();
        counters.validate(stage.budget.limits)?;
        Ok(Stage {
            placement: placement.stages[index],
            limit_bytes: stage.budget.limits.max_total_bytes,
            accounted_bytes: counters.total_owned_bytes()?,
            peak_bytes: backend.peak_accounted_bytes()?,
            free_bytes,
            pending_operations: counters.pending_operations,
            dispatches: backend.dispatch_total(),
        })
    };
    let record = Report {
        event,
        config_sha256: placement.config_sha256,
        asset_sha256: placement.asset_sha256,
        cut: plan.cut,
        max_step_rows: plan.max_step_rows,
        stages: [snapshot(0)?, snapshot(1)?],
    };
    // Keep concurrent lanes' records separate. A closed diagnostic stream
    // must not turn a successful load or retirement into a worker panic.
    if let Ok(mut line) = serde_json::to_vec(&record) {
        line.push(b'\n');
        let _ = io::stderr().lock().write_all(&line);
    }
    Ok(())
}
