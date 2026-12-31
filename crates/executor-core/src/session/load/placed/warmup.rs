use super::{Phase, PlacedLoadTask, PlacedSource, PlacementPolicy};
use crate::session::{
    BundleSource, StageBudget,
    fixtures::{Fixture, backend, options},
};
use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{
    CompletionPoll, ExecutorError, InferenceCompletion, InferenceOps, MemoryAssetProvider,
    ResourceLimits, ResourceReport, Result,
};
use serde_json::json;
use sha2::{Digest, Sha256};

type Load = PlacedLoadTask<CpuBackend, MemoryAssetProvider>;

fn warming() -> Result<Load> {
    let mut f = Fixture::text();
    f.config["tie_word_embeddings"] = json!(false);
    f.config["num_hidden_layers"] = json!(2);
    f.config["layer_types"] = json!(["full_attention", "full_attention"]);
    let head = f.tensors["model.embed_tokens.weight"].clone();
    f.tensors.insert("lm_head.weight".into(), head);
    let layer = f
        .tensors
        .iter()
        .filter_map(|(name, tensor)| {
            let role = name.strip_prefix("model.layers.0.")?;
            Some((format!("model.layers.1.{role}"), tensor.clone()))
        })
        .collect::<Vec<_>>();
    f.tensors.extend(layer);
    let BundleSource::Safetensors { config, weights } = f.synthesis().source() else {
        unreachable!()
    };
    let window_bytes = 16 << 10;
    let source = PlacedSource {
        config,
        asset_bytes: weights.len() as u64,
        expected_asset_sha256: Sha256::digest(&weights).into(),
        provider: MemoryAssetProvider::new(weights, window_bytes),
        window_bytes,
    };
    let policy = PlacementPolicy {
        budgets: [StageBudget::new(ResourceLimits {
            max_allocation_bytes: 32 << 20,
            max_total_bytes: 128 << 20,
            max_pending_operations: 4096,
        }); 2],
        max_context_tokens: 48,
        max_step_rows: 32,
        cut: Some(1),
    };
    let mut task = Load::new([backend(), backend()], source, options(), policy)?;
    for _ in 0..20_000 {
        assert!(matches!(task.poll_step(), CompletionPoll::Pending));
        if matches!(task.phase, Phase::Preparing { .. }) {
            assert!(matches!(task.poll_step(), CompletionPoll::Pending));
            for lane in &task.backends {
                assert!(lane.borrow().lease().is_reserved());
                assert!(lane.borrow().resource_report().resident_weight_bytes > 0);
            }
            return Ok(task);
        }
    }
    panic!("paired prompt preparation did not start");
}

fn released(task: &Load) -> Result<()> {
    for lane in &task.backends {
        let device = lane.borrow();
        assert!(!device.lease().is_reserved());
        device.poll_retired_fences()?;
        assert_eq!(device.resource_report(), ResourceReport::default());
    }
    Ok(())
}

#[test]
fn placed_load_cancel_during_prompt_releases_both_lanes() -> Result<()> {
    let mut task = warming()?;
    task.cancel()?;
    assert!(matches!(
        task.poll_step(),
        CompletionPoll::Ready(Err(ExecutorError::Cancelled))
    ));
    released(&task)
}

#[test]
fn placed_load_prompt_requires_both_original_leases() -> Result<()> {
    let mut task = warming()?;
    task.backends[0].borrow_mut().advance_generation()?;
    assert!(matches!(
        task.poll_step(),
        CompletionPoll::Ready(Err(ExecutorError::StaleBuffer))
    ));
    released(&task)?;

    let mut task = warming()?;
    let replacement = backend();
    task.backends[1].swap(&replacement);
    assert!(matches!(
        task.poll_step(),
        CompletionPoll::Ready(Err(ExecutorError::WrongBackend))
    ));
    task.backends[1].swap(&replacement);
    released(&task)
}
