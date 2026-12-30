use super::{
    BundleLoadTask, ExecutorError, Inventory, StorageDType, check_inventory, fixtures, json,
};
use fixtures::Fixture;

#[test]
fn synthesis_inventory_binds_independent_sequences_and_all_physical_roles() {
    let fixture = Fixture::text().synthesis();
    let expected: Inventory = fixture
        .tensors
        .iter()
        .map(|(name, (shape, _))| {
            let dims = shape.iter().map(|&dim| dim as u64).collect();
            (name.clone(), (dims, StorageDType::F32))
        })
        .collect();
    let mut limits = fixtures::options().loader;
    // The largest stored role is a nine-way modulation matrix, not an embedding.
    limits.max_source_tensor_bytes = 54 * 6 * 4;
    let plan = fixture.clone().plan(limits).expect("complete inventory");
    check_inventory(&plan, &expected, 1);
    let synthesis = plan.synthesis.expect("causal synthesis");
    assert_eq!(synthesis.conditioning.text_vocab_size, 5);
    assert_eq!(synthesis.sequence.config().vocab_size, 8);
    assert!(!synthesis.sequence.config().tie_embedding);
    assert!(matches!(
        BundleLoadTask::new_with_kv_options(
            fixtures::backend(),
            fixture.clone().source(),
            fixtures::options(),
            crate::KvOptions {
                precision: crate::KvPrecision::Int8G64,
                ..crate::KvOptions::default()
            },
        ),
        Err(ExecutorError::Unsupported("synthesis requires F32 caches"))
    ));
    limits.max_source_tensor_bytes -= 1;
    assert!(matches!(
        fixture.plan(limits),
        Err(ExecutorError::ResourceLimit(_))
    ));

    let combined = Fixture::text()
        .streamed()
        .synthesis()
        .plan(fixtures::options().loader)
        .expect("independent streamed input and synthesis output");
    assert!(combined.audio.expect("input").streamed.is_some());
    assert!(combined.synthesis.is_some());
}

#[test]
fn synthesis_inventory_rejects_inconsistent_scopes_shapes_and_bounds() {
    let limits = fixtures::options().loader;
    let fixture = Fixture::text().synthesis();
    for (path, bad) in [
        ("/causal_synthesis/conditioning/text_eos_token_id", json!(5)),
        (
            "/causal_synthesis/sequence/tie_word_embeddings",
            json!(true),
        ),
        ("/causal_synthesis/sampling/eos_token_id", json!(6)),
        ("/causal_synthesis/stream/silence_code", json!(7)),
        ("/causal_synthesis/stream/chunk_codes", json!(0)),
        ("/condition/prompt_frames", json!(8)),
        ("/flow/encoder/block_norm_eps", json!(0)),
        ("/flow/encoder/code_layers", json!(u32::MAX)),
        ("/flow/estimator/cache_order", json!("old_first")),
        ("/flow/estimator/history_frames", json!(23)),
        ("/flow/solver/guidance", json!(1e100)),
        ("/flow/dtype", json!("float16")),
        ("/harmonic/input_size", json!(4)),
        ("/harmonic/stages/0/source_stride", json!(2)),
        ("/harmonic/stages/1/repeat", json!(u32::MAX)),
    ] {
        let mut invalid = fixture.clone();
        *invalid.config.pointer_mut(path).expect("configured field") = bad;
        assert!(invalid.plan(limits).is_err(), "{path}");
    }
    // Twelve fresh frames fit a normal chunk; the five-code final call needs fifteen.
    let mut short = fixture.clone();
    short.config["condition"]["flow_noise_frames"] = json!(47);
    let (shape, values) = short
        .tensors
        .get_mut("condition.flow_noise")
        .expect("noise");
    shape[0] = 47;
    values.truncate(47 * 3);
    assert!(short.plan(limits).is_err());

    for name in [
        "causal_synthesis.sequence.lm_head.weight",
        "condition.prompt_codes",
        "flow.encoder.frame.layers.0.attention.position_bias",
        "flow.estimator.layers.1.convolution.output.bias",
        "harmonic.pitch.layers.2.gain",
        "harmonic.stages.1.banks.1.pairs.1.second.alpha",
    ] {
        let mut missing = fixture.clone();
        missing.tensors.remove(name).expect("physical role");
        assert!(missing.plan(limits).is_err(), "{name}");
    }
    let mut swapped = fixture.clone();
    let mel = swapped.tensors.remove("condition.prompt_mel").expect("mel");
    let noise = swapped
        .tensors
        .insert("condition.flow_noise".into(), mel)
        .expect("noise");
    swapped.tensors.insert("condition.prompt_mel".into(), noise);
    assert!(swapped.plan(limits).is_err());
    let mut extra = fixture.clone();
    extra.tensors.insert(
        "flow.encoder.frame.layers.0.attention.position_proj.bias".into(),
        (vec![4], vec![1.; 4]),
    );
    assert!(extra.plan(limits).is_err());
    let mut unknown = fixture.clone();
    unknown.config["harmonic"]["spectral"]["normalize"] = json!(false);
    assert!(unknown.plan(limits).is_err());
    let mut partial = Fixture::text();
    partial.config["condition"] = fixture.config["condition"].clone();
    assert!(partial.plan(limits).is_err());
    assert!(fixture.clone().classifier().plan(limits).is_err());
    assert!(fixture.predictor().codec().plan(limits).is_err());
}
