use std::{cell::RefCell, rc::Rc};

use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{ResourceLimits, Result, RouterSpec};

use super::{PlacementPolicy, StageBudget, StagePlan};
use crate::{
    BlockSpec, FeedForward, LayerKind, ModelWeightPlan, StorageDType, WeightFormat,
    parse_sequence_config, sequence::executor::stage::PAGE_ROWS,
};

const LIMITS: ResourceLimits = ResourceLimits {
    max_allocation_bytes: 8 << 20,
    max_total_bytes: 16 << 20,
    max_pending_operations: 1,
};

fn model() -> Result<ModelWeightPlan> {
    let mut config = parse_sequence_config(
        br#"{
        "hidden_size":128, "intermediate_size":128, "num_attention_heads":4,
        "num_key_value_heads":2, "rope_theta":10000, "norm_eps":1e-5,
        "vocab_size":71, "tie_word_embeddings":false, "dtype":"bf16",
        "num_hidden_layers":4,
        "layer_types":["full_attention","full_attention","full_attention","full_attention"]
    }"#,
    )?;
    config.layers[3] = LayerKind::Composed(BlockSpec {
        mixer: config.block(3)?.mixer,
        ffn: FeedForward::RoutedShared(RouterSpec::new(8, 2, 128)?),
    });
    ModelWeightPlan::from_config_with_quantization(
        config,
        WeightFormat::MixedV1,
        &[("model.embed_tokens.weight".into(), WeightFormat::Nf4V1)].into(),
    )
}

fn place(model: &ModelWeightPlan, budgets: [StageBudget; 2], context: u64) -> Result<StagePlan> {
    let lanes = [1, 2].map(|owner| Rc::new(RefCell::new(CpuBackend::new(owner, LIMITS))));
    let policy = PlacementPolicy {
        budgets,
        max_context_tokens: context,
        max_step_rows: 2,
        cut: None,
    };
    StagePlan::select(model, &lanes, policy, 512)
}

#[test]
fn stage_placement_balances_whole_layers_and_admits_exact_peaks() -> Result<()> {
    let model = model()?;
    let plan = place(&model, [StageBudget::new(LIMITS); 2], 16)?;
    assert_eq!((plan.cut, plan.layer_count), (3, 4));
    let mut bytes = 0;
    for tensor in &model.generic_plan().requirements {
        let width = if tensor.storage_dtype == StorageDType::U8 {
            1
        } else {
            4
        };
        bytes += tensor.source_shape.element_count()? * width;
    }
    assert_eq!(
        plan.stages.iter().map(|s| s.weight_bytes).sum::<u64>(),
        bytes
    );
    let exact = plan.stages.map(|stage| {
        StageBudget::new(ResourceLimits {
            max_total_bytes: stage.accounted_peak_bytes,
            max_allocation_bytes: stage.largest_allocation_bytes,
            ..LIMITS
        })
    });
    assert_eq!(place(&model, exact, 16)?.cut, 3);
    for i in 0..2 {
        let mut short = exact;
        short[i].limits.max_total_bytes -= 1;
        assert!(place(&model, short, 16).is_err());
        let mut small = exact;
        small[i].limits.max_allocation_bytes -= 1;
        assert!(place(&model, small, 16).is_err());
    }
    Ok(())
}

#[test]
fn stage_placement_rejects_cross_cut_ties_and_unindexable_gathers() -> Result<()> {
    let model = model()?;
    let budgets = [StageBudget::new(LIMITS); 2];
    // A long prefill must fit without reserving three copies of every
    // attention page. Even a two-row append can straddle two private pages.
    let plan = place(&model, budgets, 4096)?;
    let config = model.config();
    let row_bytes = u64::from(config.key_value_heads) * u64::from(config.head_dim) * 8;
    let entry = plan.stages[0];
    let layers = plan.cut as u64;
    assert_eq!(entry.history_bytes, layers * 4096 * row_bytes);
    assert_eq!(entry.step_history_bytes, layers * 2 * PAGE_ROWS * row_bytes);
    assert!(matches!(
        place(&model, budgets, u64::from(u32::MAX)),
        Err(minifield_engine_api::ExecutorError::Overflow(_))
    ));
    let mut config = model.config().clone();
    config.tie_embedding = true;
    assert!(place(&ModelWeightPlan::from_config(config)?, budgets, 16).is_err());
    Ok(())
}
