//! Two physical devices owned by one worker, in execution order.

use super::{
    Device, Devices, ExecutorError, Fault, InferenceOps, KernelCacheConfig, Lane, LoadSource,
    Outcome, PairStats, ResidentModel, Stats, backend_stats, limits, wire,
};
use minifield_backend_cuda::CudaBackend;
use minifield_engine_api::{FenceRetirement, KvPrecision};
use minifield_executor_core::session::PlacementPolicy;
use minifield_native_bundle::{OpenError, PairAssets, cuda::CudaPair};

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

    fn load(&self, source: &LoadSource) -> Result<Self::Load, Fault> {
        let placement = source.placement.as_ref().ok_or(Fault::InvalidRequest)?;
        let ordinal = self.handles()[1].borrow().device_info().ordinal;
        if placement.continuation_device != Device::Cuda(ordinal)
            || !(1..=wire::MAX_TOKENS).contains(&placement.max_tokens)
            || source.companion.is_some()
            || source.companion_config.is_some()
            || source.repack_int8.is_some()
            || source.kv_precision.unwrap_or_default() != KvPrecision::F32
        {
            return Err(Fault::InvalidRequest);
        }
        let policy = PlacementPolicy {
            budgets: self.budgets(source.free_vram_reserve_bytes)?,
            max_context_tokens: placement.max_tokens,
            // One session prefill quantum. Placement clamps to the selected context.
            max_step_rows: 32,
            cut: None,
        };
        PairAssets::new(self.backends(), &source.path, policy, None).map_err(|error| match error {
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
    ) -> Result<Option<Box<wire::ModelPlacement>>, Fault> {
        let plan = model.placement().ok_or(Fault::BackendFailure)?;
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
        Ok(Some(Box::new(wire::ModelPlacement {
            continuation_device: stages[1].device,
            stages,
            config_sha256: model.config_hash(),
            asset_sha256: model.weights_hash(),
        })))
    }
}
