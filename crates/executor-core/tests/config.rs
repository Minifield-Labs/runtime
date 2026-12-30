#![allow(clippy::expect_used)]

use minifield_engine_api::ExecutorError;
use minifield_executor_core::{
    FeedForward, Gate, LayerKind, Mixer, ModelWeightPlan, NormStyle, NumericalMode, RotaryBasis,
    SequenceModelConfig, SequenceStorageDType, parse_encoder_config, parse_sequence_config,
};
use serde_json::{Value, json};

const TINY_CONFIG: &[u8] = include_bytes!("fixtures/synthetic-hybrid-001/config.json");
const LARGE_CONFIG: &[u8] = include_bytes!("fixtures/synthetic-large-hybrid/config.json");

fn parsed(value: &Value) -> Result<SequenceModelConfig, ExecutorError> {
    parse_sequence_config(&serde_json::to_vec(value).expect("JSON encode"))
}

fn attention() -> Value {
    json!({
        "hidden_size": 12, "intermediate_size": 17, "num_heads": 2, "num_key_value_heads": 1,
        "head_dim": 4, "num_hidden_layers": 1, "layer_types": ["full_attention"],
        "rope_theta": 10000, "norm_eps": 0.00001, "block_norm_eps": 0.00002,
        "tie_word_embeddings": true, "vocab_size": 9, "bos_token_id": 0, "eos_token_id": 8
    })
}

#[test]
fn composed_geometry() {
    let mut root = attention();
    root["num_hidden_layers"] = json!(2);
    root["layer_types"] = json!(["gated_delta", "full_attention"]);
    root["gated_delta"] = json!({
        "key_heads": 2, "key_dim": 3, "value_heads": 4, "value_dim": 5,
        "kernel_size": 1, "l2_epsilon": 0.0001
    });
    root["attention_output"] = json!({"gate": "element", "rotary_basis": "prefix"});
    root["rope_dim"] = json!(2);
    root["feed_forward"] = json!({
        "kind": "routed_shared", "experts": 3, "selected": 2, "expert_width": 7
    });
    let config = parsed(&root).expect("composed sequence");
    let first = config.block(0).expect("recurrent layer");
    let second = config.block(1).expect("attention layer");
    let Mixer::GatedDelta(delta) = first.mixer else {
        panic!("missing recurrence")
    };
    assert_eq!(delta.channels(), 32);
    assert_eq!(delta.l2_epsilon().to_bits(), 0.0001_f32.to_bits());
    assert_eq!(
        second.mixer,
        Mixer::Full {
            gate: Gate::Element,
            basis: RotaryBasis::Prefix
        }
    );
    let FeedForward::RoutedShared(router) = first.ffn else {
        panic!("missing router")
    };
    assert_eq!(second.ffn, first.ffn);
    assert_eq!(
        (router.width(), config.effective_intermediate_size),
        (7, 17)
    );
    assert!(config.block(2).is_err());

    for (path, value) in [
        ("/gated_delta/key_heads", json!(0)),
        ("/gated_delta/value_heads", json!(3)),
        ("/gated_delta/kernel_size", json!(u32::MAX)),
        ("/gated_delta/l2_epsilon", json!(0)),
        ("/feed_forward/selected", json!(4)),
        ("/feed_forward/expert_width", json!(u32::MAX)),
        ("/attention_output/gate", json!(true)),
        ("/rope_dim", json!(3)),
        ("/layer_types/0", json!("full_attention")),
        ("/layer_types/1", json!("gated_delta")),
    ] {
        let mut bad = root.clone();
        *bad.pointer_mut(path).expect("existing field") = value;
        assert!(parsed(&bad).is_err(), "{path}");
    }
    for key in ["attention_gate", "use_attn_gate", "use_cache"] {
        let mut bad = root.clone();
        bad[key] = json!(false);
        assert!(parsed(&bad).is_err(), "{key}");
    }
    let duplicate = root
        .to_string()
        .replace("\"selected\":2", "\"selected\":1,\"selected\":2");
    assert!(parse_sequence_config(duplicate.as_bytes()).is_err());
    let mut recurrent = root.clone();
    recurrent["layer_types"] = json!(["gated_delta", "gated_delta"]);
    recurrent
        .as_object_mut()
        .expect("root")
        .remove("attention_output");
    let mut direct = parsed(&recurrent).expect("recurrent stack");
    direct.attention_gate = true;
    assert!(direct.validate().is_err());
    recurrent["use_attn_gate"] = json!(true);
    assert!(parsed(&recurrent).is_err());
    recurrent
        .as_object_mut()
        .expect("root")
        .remove("feed_forward");
    assert!(parsed(&recurrent).is_err());
    let mut bad = root.clone();
    bad["feed_forward"]["unknown"] = json!(1);
    assert!(parsed(&bad).is_err());
    root.as_object_mut().expect("root").remove("gated_delta");
    assert!(parsed(&root).is_err());
}

#[test]
fn tiny_and_large_hybrid_headers_parse_to_checked_math() {
    let tiny = parse_sequence_config(TINY_CONFIG).expect("tiny config");
    assert_eq!(tiny.hidden_size, 16);
    assert_eq!(tiny.raw_intermediate_size, 32);
    assert_eq!(tiny.effective_intermediate_size, 32);
    assert_eq!(tiny.attention_heads, 4);
    assert_eq!(tiny.key_value_heads, 2);
    assert_eq!(tiny.head_dim, 4);
    assert_eq!(tiny.conv_width, Some(3));
    assert_eq!(tiny.vocab_size, 32);
    assert_eq!(
        tiny.layers,
        [LayerKind::ShortConv, LayerKind::FullAttention]
    );
    assert_eq!(tiny.rope_theta.to_bits(), 1_000_000.0_f32.to_bits());
    assert!(tiny.tie_embedding);
    assert_eq!(tiny.max_position_embeddings, None);
    assert_eq!(
        tiny.numerical_mode,
        NumericalMode::F32ReciprocalSqrtMultiply
    );

    let large = parse_sequence_config(LARGE_CONFIG).expect("large config");
    assert_eq!(large.hidden_size, 1024);
    assert_eq!(large.raw_intermediate_size, 6656);
    assert_eq!(large.effective_intermediate_size, 4608);
    assert_eq!(large.attention_heads, 16);
    assert_eq!(large.key_value_heads, 8);
    assert_eq!(large.head_dim, 64);
    assert_eq!(large.conv_width, Some(3));
    assert_eq!(large.vocab_size, 65_536);
    assert_eq!(large.layers.len(), 16);
    assert_eq!(large.max_position_embeddings, Some(128_000));
    assert!(large.tie_embedding);
    assert_eq!(large.weight_storage_dtype, SequenceStorageDType::BF16);
    let plan = ModelWeightPlan::from_config(large).expect("large plan");
    assert_eq!(plan.physical_tensor_count(), 148);
    assert_eq!(plan.physical_parameter_count(), Ok(354_483_968));
}

#[test]
fn identity_is_observational_for_both_sequence_and_pointer_geometry() {
    let baseline = parsed(&attention()).expect("no identity");
    assert_eq!(baseline.architecture, None);
    for (metadata, expected) in [
        (json!({}), None),
        (
            json!({"model_type": "custom", "architectures": ["other"]}),
            Some("custom"),
        ),
        (
            json!({"architecture": "direct", "model_type": "custom"}),
            Some("direct"),
        ),
        (
            json!({"architecture": false, "model_type": 2, "architectures": ["other", "second"]}),
            Some("other"),
        ),
        (json!({"architectures": [null, "another"]}), None),
        (
            json!({"architecture": {}, "model_type": [], "architectures": false}),
            None,
        ),
    ] {
        let mut root = attention();
        let Value::Object(metadata) = metadata else {
            panic!("metadata object")
        };
        root.as_object_mut().expect("root").extend(metadata);
        let mut config = parsed(&root).expect("opaque identity");
        assert_eq!(config.architecture.take().as_deref(), expected);
        assert_eq!(config, baseline);

        root["use_cache"] = json!(false);
        root["pointer_head"] =
            json!({"format": "minifield.joint-pointer/1", "projection_dim": 4096});
        let mut pointer =
            parse_encoder_config(&serde_json::to_vec(&root).expect("JSON")).expect("pointer");
        assert_eq!(pointer.pointer_width, 4096);
        assert_eq!(pointer.backbone.architecture.take().as_deref(), expected);
        assert_eq!(pointer.backbone, baseline);
    }
}

#[test]
fn pointer_requires_a_complete_noncausal_descriptor() {
    let mut root = attention();
    let rejects = |value: &Value| {
        assert!(parse_encoder_config(&serde_json::to_vec(value).expect("JSON")).is_err());
    };
    rejects(&root);
    root["pointer_head"] = json!({"format": "minifield.joint-pointer/1", "projection_dim": 1});
    rejects(&root);
    root["use_cache"] = json!(true);
    rejects(&root);
    root["use_cache"] = json!(false);
    assert_eq!(
        parse_encoder_config(&serde_json::to_vec(&root).expect("JSON"))
            .expect("minimum")
            .pointer_width,
        1
    );
    for invalid in [json!(0), json!(4097), json!(1.5), json!("2")] {
        root["pointer_head"]["projection_dim"] = invalid;
        rejects(&root);
    }
    root["pointer_head"] = json!({"format": "other", "projection_dim": 1});
    rejects(&root);
    root.as_object_mut().expect("root").remove("pointer_head");
    rejects(&root);
}

#[test]
fn attention_only_supports_non_square_projections_and_distinct_epsilons() {
    let config = parsed(&attention()).expect("attention");
    assert_eq!(config.hidden_size, 12);
    assert_eq!(config.attention_heads * config.head_dim, 8);
    assert_eq!(config.key_value_heads, 1);
    assert_eq!(config.conv_width, None);
    assert_eq!(config.sliding_window, None);
    assert_eq!(config.norm_style, NormStyle::PreNorm);
    assert!(config.qk_norm);
    assert!(!config.attention_gate);
    assert_eq!(config.rope_dim, 4);
    assert_eq!(config.norm_epsilon.to_bits(), 0.00001_f32.to_bits());
    assert_eq!(config.block_norm_epsilon.to_bits(), 0.00002_f32.to_bits());
    assert_eq!(config.bos_token_id, Some(0));
    assert_eq!(config.eos_token_id, Some(8));
    let mut root = attention();
    root["norm_style"] = json!("pre_norm");
    root["use_sandwich_norm"] = json!(false);
    assert_eq!(parsed(&root).expect("explicit pre-normalization"), config);
    root["hidden_size"] = json!(11);
    assert_eq!(parsed(&root).expect("explicit dimension").head_dim, 4);
    root.as_object_mut().expect("root").remove("head_dim");
    assert!(parsed(&root).is_err());
}

#[test]
fn hybrid_layers_resolve_independent_rotary_settings_flags_and_aliases() {
    let mut root = attention();
    root["num_hidden_layers"] = json!(3);
    root["layer_types"] = json!(["short_conv", "sliding_attention", "full_attention"]);
    root["conv_width"] = json!(2);
    root["conv_L_cache"] = json!(2);
    root["sliding_window"] = json!(1);
    root["rope_dim"] = json!(2);
    root["full_attn_theta"] = json!(10000.0);
    root["full_attn_rotary_dim"] = json!(2);
    root["sliding_rope_theta"] = json!(200.0);
    root["sliding_rope_dim"] = json!(4);
    root["sliding_attn_theta"] = json!(200);
    root["sliding_attn_rotary_dim"] = json!(4);
    root["norm_style"] = json!("sandwich_norm");
    root["use_sandwich_norm"] = json!(true);
    root["qk_norm"] = json!(false);
    root["attention_gate"] = json!(true);
    root["use_attn_gate"] = json!(true);
    root["num_labels"] = json!(65536);
    let config = parsed(&root).expect("mixed geometry");
    assert_eq!(
        config.layers,
        [
            LayerKind::ShortConv,
            LayerKind::SlidingAttention,
            LayerKind::FullAttention
        ]
    );
    assert_eq!(config.conv_width, Some(2));
    assert_eq!(config.sliding_window, Some(1));
    assert_eq!(config.rope_dim, 2);
    assert_eq!(config.sliding_rope_dim, 4);
    assert_eq!(config.rope_theta.to_bits(), 10000_f32.to_bits());
    assert_eq!(config.sliding_rope_theta.to_bits(), 200_f32.to_bits());
    assert_eq!(config.norm_style, NormStyle::SandwichNorm);
    assert!(!config.qk_norm);
    assert!(config.attention_gate);
    assert_eq!(config.num_labels, Some(65536));
    for (key, value) in [
        ("conv_width", json!(3)),
        ("full_attn_theta", json!(200)),
        ("rope_dim", json!(4)),
        ("sliding_attn_theta", json!(10000)),
        ("sliding_attn_rotary_dim", json!(2)),
        ("use_sandwich_norm", json!(false)),
        ("use_attn_gate", json!(false)),
    ] {
        let mut bad = root.clone();
        bad[key] = value;
        assert!(
            matches!(parsed(&bad), Err(ExecutorError::InvalidArgument(_))),
            "{key}"
        );
    }
    for key in [
        "rope_theta",
        "rope_dim",
        "sliding_rope_theta",
        "sliding_rope_dim",
        "conv_width",
        "attention_gate",
        "norm_style",
    ] {
        root.as_object_mut().expect("root").remove(key);
    }
    assert_eq!(parsed(&root).expect("aliases alone"), config);
}

#[test]
fn convolution_only_continuous_tower_needs_no_token_or_attention_geometry() {
    let mut root = json!({
        "hidden_size": 5, "intermediate_size": 11, "num_hidden_layers": 1,
        "layer_types": ["conv"], "norm_eps": 0.00001, "predictor": {"vocab_size": 8}
    });
    assert!(parsed(&root).is_err());
    root["conv_width"] = json!(0);
    assert!(parsed(&root).is_err());
    root["conv_width"] = json!(1);
    let config = parsed(&root).expect("continuous tower");
    assert_eq!(config.layers, [LayerKind::ShortConv]);
    assert_eq!(config.vocab_size, 0);
    assert!(!config.tie_embedding);
    assert_eq!((config.bos_token_id, config.eos_token_id), (None, None));
    root["vocab_size"] = json!(0);
    root["tie_embedding"] = json!(false);
    assert_eq!(parsed(&root).expect("explicitly embedding-free"), config);
    root["bos_token_id"] = json!(0);
    assert!(parsed(&root).is_err());
    root.as_object_mut().expect("root").remove("bos_token_id");
    root["hidden_size"] = json!(u32::MAX);
    assert!(matches!(parsed(&root), Err(ExecutorError::Overflow(_))));
}

#[test]
fn sliding_attention_requires_a_window_and_can_inherit_or_override_rotation() {
    let mut root = attention();
    root["layer_types"] = json!(["sliding_attention"]);
    root["rope_dim"] = json!(2);
    assert!(parsed(&root).is_err());
    root["sliding_window"] = json!(0);
    assert!(parsed(&root).is_err());
    root["sliding_window"] = json!(3);
    let config = parsed(&root).expect("inherited rotation");
    assert_eq!(config.sliding_rope_dim, 2);
    assert_eq!(config.sliding_rope_theta.to_bits(), 10000_f32.to_bits());
    for (key, value) in [
        ("sliding_rope_dim", json!(1)),
        ("sliding_rope_dim", json!(6)),
        ("sliding_rope_theta", json!(-1)),
    ] {
        let mut bad = root.clone();
        bad[key] = value;
        assert!(parsed(&bad).is_err(), "{key}");
    }
    root.as_object_mut().expect("root").remove("rope_theta");
    assert!(parsed(&root).is_err());
    root["sliding_rope_theta"] = json!(900);
    assert_eq!(
        parsed(&root)
            .expect("sliding only")
            .sliding_rope_theta
            .to_bits(),
        900_f32.to_bits()
    );
}

#[test]
fn malformed_dimensions_capacity_and_token_declarations_are_rejected() {
    for (key, value) in [
        ("hidden_size", json!(0)),
        ("intermediate_size", json!(0)),
        ("num_heads", json!(0)),
        ("num_heads", json!(u32::MAX)),
        ("num_key_value_heads", json!(0)),
        ("num_key_value_heads", json!(3)),
        ("head_dim", json!(0)),
        ("head_dim", json!(3)),
        ("rope_dim", json!(0)),
        ("rope_dim", json!(3)),
        ("rope_dim", json!(6)),
        ("rope_theta", json!(0)),
        ("rope_theta", json!(1e100)),
        ("num_hidden_layers", json!(2)),
        ("layer_types", json!(["unknown"])),
        ("layer_types", json!([1])),
        ("norm_eps", json!(0)),
        ("block_norm_eps", json!(-1)),
        ("norm_style", json!("other")),
        ("qk_norm", json!("false")),
        ("max_position_embeddings", json!(0)),
        ("bos_token_id", json!(9)),
        ("eos_token_id", json!(10)),
        ("num_labels", json!(0)),
        ("num_labels", json!(65537)),
        ("dtype", json!(16)),
    ] {
        let mut bad = attention();
        bad[key] = value;
        assert!(parsed(&bad).is_err(), "{key}: {}", bad[key]);
    }
    for required in [
        "num_heads",
        "num_key_value_heads",
        "rope_theta",
        "tie_word_embeddings",
    ] {
        let mut bad = attention();
        bad.as_object_mut().expect("root").remove(required);
        assert!(parsed(&bad).is_err(), "{required}");
    }
    let mut root = attention();
    root["layer_types"] = json!([]);
    root["num_hidden_layers"] = json!(0);
    assert!(parsed(&root).is_err());
}

#[test]
fn typed_components_reject_invalid_geometry_even_without_json() {
    let mut config = parsed(&attention()).expect("attention");
    config.attention_heads = 3;
    config.key_value_heads = 2;
    assert!(config.validate().is_err());
    config.key_value_heads = 1;
    config.rope_theta = f32::NAN;
    assert!(config.validate().is_err());
    config.rope_theta = 10_000.0;
    config.block_norm_epsilon = f32::INFINITY;
    assert!(config.validate().is_err());
    config.block_norm_epsilon = 0.00001;
    config.norm_epsilon = f32::NEG_INFINITY;
    assert!(config.validate().is_err());
}

#[test]
fn dense_storage_spellings_resolve_to_the_same_source_types() {
    for (long, short, dtype) in [
        ("float32", "f32", SequenceStorageDType::F32),
        ("float16", "f16", SequenceStorageDType::F16),
        ("bfloat16", "bf16", SequenceStorageDType::BF16),
    ] {
        let mut root = attention();
        for spelling in [long, short] {
            root["dtype"] = json!(spelling);
            assert_eq!(
                parsed(&root)
                    .expect("storage spelling")
                    .weight_storage_dtype,
                dtype
            );
        }
    }
}

#[test]
fn matching_published_aliases_are_accepted_and_effective_ff_is_exact() {
    let mut value = json!({
        "hidden_size": 1024, "block_dim": 1024, "conv_dim": 1024,
        "intermediate_size": 6656, "block_ff_dim": 6656,
        "block_auto_adjust_ff_dim": true, "block_ffn_dim_multiplier": 1.0,
        "block_multiple_of": 256, "block_use_swiglu": true, "conv_bias": false,
        "conv_L_cache": 3, "num_attention_heads": 16, "num_heads": 16,
        "num_key_value_heads": 8, "num_hidden_layers": 2,
        "layer_types": ["conv", "full_attention"], "vocab_size": 65536,
        "rope_parameters": {"rope_type": "default", "rope_theta": 1_000_000.0},
        "rope_theta": 1_000_000.0, "tie_embedding": true, "tie_word_embeddings": true,
        "norm_eps": 0.00001, "block_norm_eps": 0.00001,
        "max_position_embeddings": 128_000
    });
    let config = parsed(&value).expect("matching aliases");
    assert_eq!(config.effective_intermediate_size, 4608);
    assert_eq!(config.head_dim, 64);
    value["intermediate_size"] = json!(11);
    value["block_ff_dim"] = json!(11);
    value["block_ffn_dim_multiplier"] = json!(1.25);
    value["block_multiple_of"] = json!(4);
    // Truncate 22/3 to 7, then 8.75 to 8 before rounding up to a multiple of 4.
    assert_eq!(
        parsed(&value)
            .expect("truncation")
            .effective_intermediate_size,
        8
    );
}

#[test]
fn conflicting_aliases_are_rejected_before_model_allocation() {
    for (key, value) in [
        ("block_dim", json!(1023)),
        ("conv_dim", json!(1023)),
        ("block_ff_dim", json!(6657)),
        ("num_heads", json!(17)),
        ("rope_theta", json!(1234.0)),
        ("tie_word_embeddings", json!(false)),
    ] {
        let mut root: Value = serde_json::from_slice(LARGE_CONFIG).expect("large JSON");
        root[key] = value;
        assert!(
            matches!(parsed(&root), Err(ExecutorError::InvalidArgument(_))),
            "{key}"
        );
    }
}

#[test]
fn untied_projection_adds_one_vocabulary_matrix_to_the_inventory() {
    let mut root = attention();
    let tied = ModelWeightPlan::from_config(parsed(&root).expect("tied")).expect("plan");
    root["tie_word_embeddings"] = json!(false);
    root["tie_embedding"] = json!(false);
    let config = parsed(&root).expect("matching untied declarations");
    let parameters = u64::from(config.vocab_size) * u64::from(config.hidden_size);
    let untied = ModelWeightPlan::from_config(config).expect("plan");
    assert_eq!(
        untied.physical_tensor_count(),
        tied.physical_tensor_count() + 1
    );
    assert_eq!(
        untied.physical_parameter_count().expect("untied count"),
        tied.physical_parameter_count().expect("tied count") + parameters
    );
}

#[test]
fn unsupported_or_ambiguous_math_declarations_are_rejected() {
    for (key, value, reason) in [
        (
            "dtype",
            json!("float64"),
            "configured source storage dtype is unsupported",
        ),
        (
            "rope_scaling",
            json!({"factor": 2.0}),
            "scaled RoPE is unsupported",
        ),
        (
            "rope_type",
            json!("linear"),
            "only default RoPE is supported",
        ),
        (
            "rope_parameters",
            json!({"rope_type": "default", "rope_theta": 100.0, "factor": 2}),
            "scaled RoPE is unsupported",
        ),
        (
            "rope_parameters",
            json!({"rope_type": "scaled", "rope_theta": 100.0}),
            "only default RoPE is supported",
        ),
        (
            "block_use_swiglu",
            json!(false),
            "only SwiGLU blocks are supported",
        ),
        ("conv_bias", json!(true), "convolution bias is unsupported"),
    ] {
        let mut root: Value = serde_json::from_slice(LARGE_CONFIG).expect("large JSON");
        root[key] = value;
        assert_eq!(parsed(&root), Err(ExecutorError::Unsupported(reason)));
    }
    let mut root: Value = serde_json::from_slice(LARGE_CONFIG).expect("large JSON");
    root["layer_types"] = json!(["conv", "unsupported"]);
    root["num_hidden_layers"] = json!(2);
    assert_eq!(
        parsed(&root),
        Err(ExecutorError::Unsupported("unsupported layer type"))
    );
}

#[test]
fn auto_adjust_requires_its_published_parameters() {
    for key in ["block_multiple_of", "block_ffn_dim_multiplier"] {
        let mut root: Value = serde_json::from_slice(LARGE_CONFIG).expect("large JSON");
        root.as_object_mut().expect("object").remove(key);
        assert!(matches!(
            parsed(&root),
            Err(ExecutorError::InvalidArgument(_))
        ));
    }
}
