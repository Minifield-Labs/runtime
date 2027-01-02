use std::{cell::RefCell, rc::Rc};

use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{ResourceLimits, Result, RouterSpec, Shape};

use super::{
    Admission, Available, PlacementPolicy, StageBudget, StageExtras, StagePlan, StreamedCache,
};
use crate::{
    BlockSpec, FeedForward, LayerKind, ModelWeightPlan, StorageDType, WeightFormat, WeightLayout,
    WeightPlan, WeightRequirement, parse_sequence_config, sequence::executor::stage::PAGE_ROWS,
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
    StagePlan::select(model, &lanes, policy, 512, <[StageExtras; 2]>::default())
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
fn stage_placement_moves_cut_for_auxiliary_weights_and_separates_live_work() -> Result<()> {
    let model = model()?;
    let lanes = [1, 2].map(|owner| Rc::new(RefCell::new(CpuBackend::new(owner, LIMITS))));
    let table = WeightPlan {
        config_name: "entry".into(),
        requirements: vec![WeightRequirement {
            role: "table".into(),
            tensor_name: "table".into(),
            storage_dtype: StorageDType::F16,
            source_shape: Shape::new(&[1024, 512])?,
            layout: WeightLayout::Identity,
            tied_to_role: None,
        }],
    };
    let mut policy = PlacementPolicy {
        budgets: [StageBudget::new(LIMITS); 2],
        max_context_tokens: 16,
        max_step_rows: 2,
        cut: None,
    };
    let select = |policy| {
        let entry = StageExtras {
            plans: vec![&table],
            history_bytes: 128 << 10,
            append_bytes: 64 << 10,
            scratch_bytes: 32 << 10,
            host_bytes: 16 << 10,
            ..StageExtras::default()
        };
        StagePlan::select(&model, &lanes, policy, 512, [entry, StageExtras::default()])
    };
    let plan = select(policy)?;
    assert!(plan.cut < place(&model, policy.budgets, 16)?.cut);
    policy.cut = Some(plan.cut);
    let bare = StagePlan::select(&model, &lanes, policy, 512, <[StageExtras; 2]>::default())?;
    let (entry, root) = (plan.stages[0], bare.stages[0]);
    assert_eq!(entry.weight_bytes - root.weight_bytes, 2 << 20);
    assert_eq!(
        entry.device_peak_bytes - root.device_peak_bytes,
        (2048 + 128 + 64 + 32) << 10
    );
    assert_eq!(
        entry.accounted_peak_bytes - entry.device_peak_bytes,
        root.accounted_peak_bytes - root.device_peak_bytes + (16 << 10)
    );
    policy.budgets[0].limits.max_total_bytes = entry.accounted_peak_bytes - 1;
    assert!(select(policy).is_err());
    policy.budgets[0].limits.max_total_bytes += 1;
    policy.budgets[0].limits.max_allocation_bytes = (2 << 20) - 1;
    assert!(select(policy).is_err());
    for lane in &lanes {
        assert_eq!(lane.borrow().peak_accounted_bytes(), 0);
    }

    // After an encoder append only a root step needs fresh capacity.
    policy.budgets[0].limits.max_allocation_bytes += 1;
    let exact = select(policy)?;
    let occupied = entry.device_peak_bytes - root.scratch_bytes - root.step_history_bytes;
    let live = lanes[0]
        .borrow_mut()
        .allocate_f32(Shape::new(&[occupied / 4])?)?;
    exact.admit(&lanes, Admission::Root { capture_bytes: 0 })?;
    // A completed entry can yield a final handoff without capacity for
    // another entry step. The continuation still needs its full allowance.
    let mut drain = exact;
    drain.stages[0].budget.limits.max_total_bytes = occupied;
    assert!(
        drain
            .admit(&lanes, Admission::Root { capture_bytes: 0 })
            .is_err()
    );
    drain.admit(&lanes, Admission::Continuation)?;
    let last = &mut drain.stages[1];
    last.budget.limits.max_total_bytes = last.root_step_bytes + last.root_transfer_bytes - 1;
    assert!(drain.admit(&lanes, Admission::Continuation).is_err());

    let operation = Admission::Operation { private_growth: 0 };
    assert!(exact.admit(&lanes, operation).is_err());
    drop(live);
    exact.admit(&lanes, operation)?;
    assert_eq!(lanes[0].borrow().resource_report().total_owned_bytes()?, 0);
    Ok(())
}

#[test]
fn stage_placement_save_accepts_exact_limits_but_not_a_deficit() -> Result<()> {
    let lane = RefCell::new(CpuBackend::new(1, LIMITS));
    let _live = lane.borrow_mut().allocate_f32(Shape::new(&[1])?)?;
    let mut budget = StageBudget::new(LIMITS);
    budget.limits.max_total_bytes = 4;
    let mut available = Available::read(&lane, budget)?;
    assert_eq!(available.accounted, 0);
    budget.limits.max_total_bytes -= 1;
    assert!(matches!(
        Available::read(&lane, budget),
        Err(minifield_engine_api::ExecutorError::ResourceLimit(_))
    ));

    available.budget.safety_floor_bytes = 1024;
    available.device = Some(1023);
    assert!(!available.fits_device(0));
    available.device = Some(1024);
    assert!(available.fits_device(0));
    assert!(!available.fits_device(1));
    Ok(())
}

#[test]
fn paired_endpoint_block_charges_only_private_pages() -> Result<()> {
    let cache = StreamedCache {
        capacity: 3 * PAGE_ROWS + 5,
        row_bytes: 24,
    };
    let page = PAGE_ROWS * cache.row_bytes;
    assert_eq!(cache.append_bytes(PAGE_ROWS, 2 * PAGE_ROWS)?, page);
    assert_eq!(
        cache.append_bytes(PAGE_ROWS - 1, 2 * PAGE_ROWS + 1)?,
        3 * page
    );
    assert_eq!(cache.append_bytes(3 * PAGE_ROWS, cache.capacity)?, 5 * 24);
    assert_eq!(cache.append_bytes(0, cache.capacity)?, 3 * page + 5 * 24);
    assert!(cache.append_bytes(0, cache.capacity + 1).is_err());
    let huge = StreamedCache {
        capacity: u64::MAX,
        row_bytes: 2,
    };
    assert!(matches!(
        huge.append_bytes(0, u64::MAX),
        Err(minifield_engine_api::ExecutorError::Overflow(_))
    ));
    Ok(())
}

#[test]
fn stage_placement_reserves_cumulative_private_pages_before_endpoint_writes() -> Result<()> {
    let model = model()?;
    let lanes = [1, 2].map(|owner| Rc::new(RefCell::new(CpuBackend::new(owner, LIMITS))));
    let mut policy = PlacementPolicy {
        budgets: [StageBudget::new(LIMITS); 2],
        max_context_tokens: 16,
        max_step_rows: 2,
        cut: Some(3),
    };
    let page = PAGE_ROWS * 8 * 64;
    let select = |policy| {
        let exit = StageExtras {
            base_bytes: 4 * page,
            history_bytes: 8 * page,
            append_bytes: 2 * page,
            ..StageExtras::default()
        };
        StagePlan::select(&model, &lanes, policy, 512, [StageExtras::default(), exit])
    };
    let bound = select(policy)?.stages[1];
    policy.budgets[1].limits.max_total_bytes = bound.accounted_peak_bytes;
    let plan = select(policy)?;
    // Existing state and a sibling leave the two reserved tails and exactly
    // one more page. A second page must fail before any endpoint allocation.
    let host = bound.accounted_peak_bytes - bound.device_peak_bytes;
    let step = bound.step_history_bytes + bound.scratch_bytes + host;
    let live = bound.accounted_peak_bytes - step - page;
    let held = lanes[1]
        .borrow_mut()
        .allocate_f32(Shape::new(&[live / 4])?)?;
    let admit = |private_growth| plan.admit(&lanes, Admission::Operation { private_growth });
    admit(page)?;
    assert!(matches!(
        admit(2 * page),
        Err(minifield_engine_api::ExecutorError::ResourceLimit(_))
    ));
    assert_eq!(lanes[1].borrow().peak_accounted_bytes(), live);
    assert_eq!(lanes[0].borrow().peak_accounted_bytes(), 0);
    drop(held);
    admit(2 * page)
}

#[test]
fn stage_placement_bounds_private_pages_and_rejects_unindexable_gathers() -> Result<()> {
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
    Ok(())
}

#[test]
fn stage_placement_keeps_replay_and_generated_weights_on_their_own_lanes() -> Result<()> {
    let model = model()?;
    let lanes = [1, 2].map(|owner| Rc::new(RefCell::new(CpuBackend::new(owner, LIMITS))));
    let mut policy = PlacementPolicy {
        budgets: [StageBudget::new(LIMITS); 2],
        max_context_tokens: 1024,
        max_step_rows: 2,
        cut: Some(2),
    };
    let select = |policy, replay, generated| {
        let extra = |generated_weight_bytes| StageExtras {
            generated_weight_bytes,
            mel_replay_rows: replay,
            ..StageExtras::default()
        };
        StagePlan::select(&model, &lanes, policy, 512, [extra(0), extra(generated)])
    };
    let edge = select(policy, 1, 0)?;
    let complete = select(policy, 1024, 0)?;
    let bytes = 1 << 20;
    let plan = select(policy, 1024, bytes)?;
    for lane in 0..2 {
        let stage = plan.stages[lane];
        assert!(complete.stages[lane].device_peak_bytes > edge.stages[lane].device_peak_bytes);
        let extra = if lane == 1 { bytes } else { 0 };
        assert_eq!(
            stage.weight_bytes,
            complete.stages[lane].weight_bytes + extra
        );
        assert_eq!(
            stage.device_peak_bytes,
            complete.stages[lane].device_peak_bytes + extra
        );
        policy.budgets[lane].limits.max_total_bytes = stage.accounted_peak_bytes;
        policy.budgets[lane].limits.max_allocation_bytes = stage.largest_allocation_bytes;
    }
    select(policy, 1024, bytes)?;
    for lane in 0..2 {
        let mut short = policy;
        short.budgets[lane].limits.max_total_bytes -= 1;
        assert!(select(short, 1024, bytes).is_err());
    }
    policy.budgets[1].limits.max_allocation_bytes = bytes - 1;
    assert!(select(policy, 1024, bytes).is_err());
    assert_eq!(
        lanes
            .each_ref()
            .map(|lane| lane.borrow().peak_accounted_bytes()),
        [0; 2]
    );
    Ok(())
}

#[test]
fn stage_placement_charges_tied_heads_like_independent_copies() -> Result<()> {
    let mut config = model()?.config().clone();
    let budgets = [StageBudget::new(LIMITS); 2];
    for format in [WeightFormat::Dense, WeightFormat::Nf4V1] {
        let mut overrides =
            std::collections::HashMap::from([("model.embed_tokens.weight".into(), format)]);
        config.tie_embedding = true;
        let tied = ModelWeightPlan::from_config_with_quantization(
            config.clone(),
            WeightFormat::MixedV1,
            &overrides,
        )?;
        let plan = place(&tied, budgets, 16)?;
        overrides.insert("lm_head.weight".into(), format);
        config.tie_embedding = false;
        let independent = ModelWeightPlan::from_config_with_quantization(
            config.clone(),
            WeightFormat::MixedV1,
            &overrides,
        )?;
        let control = place(&independent, budgets, 16)?;
        assert_eq!(plan.cut, control.cut);
        let streams = 1 + usize::from(format.is_packed());
        assert_eq!(
            tied.physical_tensor_count() + streams,
            independent.physical_tensor_count()
        );
        let stages = tied.stages(plan.cut)?;
        for ((local, report), expected) in stages.iter().zip(plan.stages).zip(control.stages) {
            assert_eq!(report.weight_bytes, expected.weight_bytes);
            assert_eq!(report.accounted_peak_bytes, expected.accounted_peak_bytes);
            assert_eq!(report.device_peak_bytes, expected.device_peak_bytes);
            assert!(
                local
                    .generic_plan()
                    .requirements
                    .iter()
                    .all(|r| r.tied_to_role.is_none())
            );
        }
        let merged = &tied.generic_plan().requirements;
        for i in 0..streams {
            let source = &merged[i];
            let alias = &merged[i + streams];
            assert_eq!(alias.tied_to_role.as_ref(), Some(&source.role));
            assert_eq!(&stages[0].generic_plan().requirements[i], source);
            let mut local = alias.clone();
            local.tied_to_role = None;
            assert_eq!(stages[1].generic_plan().requirements[i], local);
        }
    }
    Ok(())
}
