//! One isolated prediction over a pair of verified CUDA leases.

use std::{io::Write, thread, time::Duration};

use minifield_backend_cuda::CudaBackend;
use minifield_engine_api::{
    CompletionPoll, ExecutorError, InferenceCompletion, InferenceOps, KernelCacheConfig,
    ResourceLimits,
};
use minifield_executor_core::session::{PlacementPolicy, ResidentModel};
use minifield_native_bundle::{GgufFiles, PairAssets, cuda::CudaPair};

use crate::{
    BACKEND_OWNER, CliError, CliOptions, MAX_PENDING_POLLS, ModelSource, Prediction, Request,
    cuda_hardware, infer_resident,
};

pub(super) fn infer(
    options: &CliOptions,
    ordinals: [u32; 2],
    limits: [ResourceLimits; 2],
    cache: &KernelCacheConfig,
    input: Request,
    diagnostics: &mut impl Write,
    report: impl FnMut(serde_json::Value),
) -> Result<Prediction, CliError> {
    let pair = CudaPair::new([BACKEND_OWNER, BACKEND_OWNER + 1], ordinals, limits, cache)?;
    let policy = PlacementPolicy {
        budgets: pair.budgets(None)?,
        max_context_tokens: u64::try_from(options.max_context_tokens)
            .map_err(|_| CliError::Limit("context exceeds executor capacity".into()))?,
        max_step_rows: 32,
        cut: None,
    };
    let limit = Some(options.max_asset_bytes);
    let gguf = |primary, companion, config| {
        PairAssets::new_gguf(
            pair.backends(),
            GgufFiles {
                primary,
                companion,
                config,
                repack_int8: options.repack_int8,
            },
            policy,
            limit,
        )
    };
    let mut task = match &options.source {
        ModelSource::Directory(directory) => {
            PairAssets::new(pair.backends(), directory, policy, limit)
        }
        ModelSource::Gguf(primary) => gguf(primary, None, None),
        ModelSource::GgufPair {
            primary,
            companion,
            config,
        } => gguf(primary, Some(companion), config.as_deref()),
    }
    .map_err(ExecutorError::from)?;
    let loaded = complete_placement(&mut task, PairAssets::source_progress, MAX_PENDING_POLLS);
    let source_peak = task.source_peak_bytes();
    drop(task);
    let resident = match loaded {
        Ok(model) => model,
        Err(error) => {
            retire(&pair, None)?;
            return Err(error);
        }
    };
    if resident.capabilities().max_tokens != policy.max_context_tokens {
        retire(&pair, Some(&resident))?;
        return Err(CliError::Limit(
            "requested paired context exceeds model capacity".into(),
        ));
    }
    let result = infer_resident(
        &resident,
        options,
        input,
        None,
        ("cuda", cuda_hardware()),
        report,
        MAX_PENDING_POLLS,
    );
    retire(&pair, Some(&resident))?;
    let prediction = result?;
    write_report(&pair, &resident, source_peak, diagnostics)?;
    Ok(prediction)
}

// Each pass reads a bounded source. Only a completed range renews the wait
// budget; phase transitions and repeated device event polls do not.
fn complete_placement<T: InferenceCompletion>(
    task: &mut T,
    source_progress: impl Fn(&T) -> u64,
    stall_limit: usize,
) -> Result<T::Output, CliError> {
    let mut progress = source_progress(task);
    let mut stalled = 0;
    loop {
        if let CompletionPoll::Ready(result) = task.poll_step() {
            return result.map_err(CliError::from);
        }
        let current = source_progress(task);
        if current > progress {
            progress = current;
            stalled = 0;
            continue;
        }
        stalled += 1;
        if stalled >= stall_limit {
            task.cancel()?;
            return Err(CliError::Limit(
                "paired model load exceeded consecutive stalled polls".into(),
            ));
        }
        // Yield alone can immediately reschedule this thread on an idle host.
        if stalled.is_multiple_of(64) {
            thread::sleep(Duration::from_micros(50));
        } else {
            thread::yield_now();
        }
    }
}

// A cancelled load has no published resident, but both backends can own fences.
fn retire(pair: &CudaPair, resident: Option<&ResidentModel<CudaBackend>>) -> Result<(), CliError> {
    for _ in 0..MAX_PENDING_POLLS {
        let [first, second] = pair.handles().each_ref().map(|handle| {
            let backend = handle
                .try_borrow()
                .map_err(|_| ExecutorError::BackendFailure("CUDA stage is busy"))?;
            backend.poll_retired_fences()?;
            Ok::<_, ExecutorError>(backend.admission_report()?.pending_operations)
        });
        if let Some(model) = resident {
            model.release_retired()?;
        }
        if (first?, second?) == (0, 0) {
            return Ok(());
        }
        std::thread::yield_now();
    }
    Err(CliError::Limit(
        "CUDA stage retirement limit exceeded".into(),
    ))
}

fn write_report(
    pair: &CudaPair,
    resident: &ResidentModel<CudaBackend>,
    source_peak: u64,
    output: &mut impl Write,
) -> Result<(), CliError> {
    let plan = resident
        .placement()
        .ok_or(CliError::Prediction("missing paired placement"))?;
    let write_error = |source| CliError::Io {
        context: "writing placement diagnostics".into(),
        source,
    };
    let edges = [0, plan.cut, plan.layer_count];
    for (i, handle) in pair.handles().iter().enumerate() {
        let backend = handle
            .try_borrow()
            .map_err(|_| CliError::Prediction("CUDA stage is busy"))?;
        let stage = plan.stages[i];
        if backend.identity() != stage.identity {
            return Err(ExecutorError::WrongBackend.into());
        }
        let report = backend.resource_report();
        writeln!(
            output,
            "stage={i} device=cuda:{} start={} end={} weight_bytes={} limit_bytes={} \
             accounted_bytes={} peak_bytes={} cache_bytes={} scratch_bytes={} branch_bytes={} \
             pending_bytes={} pending_operations={} free_bytes={} dispatches={}",
            backend.device_info().ordinal,
            edges[i],
            edges[i + 1],
            stage.weight_bytes,
            stage.budget.limits.max_total_bytes,
            report.total_owned_bytes()?,
            backend.peak_accounted_bytes()?,
            report.cache_bytes,
            report.scratch_bytes,
            report.staged_branch_bytes,
            report.pending_operation_bytes,
            report.pending_operations,
            backend.memory_info()?.0,
            backend.dispatch_total(),
        )
        .map_err(write_error)?;
    }
    // Only root forwards cross the cut. Encoder and synthesis work stays local.
    let work = resident
        .placement_work()
        .ok_or(CliError::Prediction("missing paired work counters"))?;
    let bytes =
        u128::from(work.token_positions_processed) * u128::from(resident.config().hidden_size) * 4;
    writeln!(
        output,
        "source_staging_peak_bytes={source_peak} transfers={} transfer_bytes={bytes}",
        work.forward_passes,
    )
    .map_err(write_error)?;
    output.flush().map_err(write_error)
}

#[cfg(test)]
mod tests {
    use super::{CliError, CompletionPoll, InferenceCompletion, complete_placement};

    #[derive(Default)]
    struct Windows {
        sizes: &'static [u64],
        bytes: u64,
        cancelled: bool,
    }

    impl InferenceCompletion for Windows {
        type Output = u64;

        fn poll_step(&mut self) -> CompletionPoll<u64> {
            let Some((size, rest)) = self.sizes.split_first() else {
                return CompletionPoll::Ready(Ok(self.bytes));
            };
            self.sizes = rest;
            self.bytes += size;
            CompletionPoll::Pending
        }

        fn cancel(&mut self) -> minifield_engine_api::Result<()> {
            self.cancelled = true;
            Ok(())
        }
    }

    #[test]
    fn paired_load_budget_counts_only_consecutive_stalls() {
        let run = |task: &mut Windows| complete_placement(task, |w| w.bytes, 2);
        let mut task = Windows {
            sizes: &[4, 0, 4, 0, 4, 0, 1, 0],
            ..Windows::default()
        };
        assert!(matches!(run(&mut task), Ok(13)));
        assert!(!task.cancelled);

        let mut stalled = Windows {
            sizes: &[4, 0, 0, 1],
            ..Windows::default()
        };
        assert!(matches!(run(&mut stalled), Err(CliError::Limit(_))));
        assert!(stalled.cancelled);
        assert_eq!(stalled.sizes, [1]);
    }
}
