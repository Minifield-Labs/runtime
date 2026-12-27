use minifield_executor_core::{
    ModelWeightPlan, SequenceModelConfig, StorageDType, WeightFormat, session::BundleInventory,
};
use serde::{Serialize, Serializer};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

fn architecture_label(value: Option<&str>) -> Option<&str> {
    value.filter(|label| {
        let mut bytes = label.bytes();
        label.len() <= 64
            && bytes.next().is_some_and(|b| b.is_ascii_alphanumeric())
            && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    })
}

// Serde passes the public field by reference, including for manually built records.
#[allow(clippy::ref_option)]
fn serialize_architecture<S: Serializer>(
    value: &Option<String>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    architecture_label(value.as_deref()).serialize(serializer)
}

fn floating_label(dtype: StorageDType) -> Option<&'static str> {
    match dtype {
        StorageDType::F32 => Some("fp32"),
        StorageDType::BF16 => Some("bf16"),
        StorageDType::F16 => Some("fp16"),
        StorageDType::U8 => None,
    }
}

/// The reported scheme and number of logical weights in each code byte.
fn packed_format(format: WeightFormat) -> Option<(&'static str, u64)> {
    match format {
        WeightFormat::TernaryV1 => Some(("ternary", 4)),
        WeightFormat::Nf4V1 => Some(("nf4", 2)),
        WeightFormat::Int8V1 => Some(("int8", 1)),
        WeightFormat::Dense | WeightFormat::MixedV1 => None,
    }
}

fn include_format(formats: &mut Vec<&'static str>, label: &'static str) {
    if let Err(index) = formats.binary_search(&label) {
        formats.insert(index, label);
    }
}

/// Artifact identity and admitted storage formats. No paths or model content.
#[derive(Clone, Debug, Serialize)]
pub struct Model {
    pub id: String,
    pub name: Option<String>,
    pub revision: String,
    pub bundle_sha256: String,
    #[serde(serialize_with = "serialize_architecture")]
    pub architecture: Option<String>,
    pub parameter_count: Option<u64>,
    pub weight_formats: Vec<&'static str>,
}

impl Model {
    /// Report a specialized single-sequence loader's plan and per-tensor overrides.
    /// Hashes are the config, weights and tokenizer SHA256s, in that order.
    #[must_use]
    #[allow(clippy::case_sensitive_file_extension_comparisons)] // Exact tensor roles, not paths.
    pub fn from_plan(
        plan: &ModelWeightPlan,
        quantization: &HashMap<String, WeightFormat>,
        hashes: [[u8; 32]; 3],
    ) -> Self {
        let mut formats = Vec::new();
        let mut parameter_count = Some(0_u64);
        for item in &plan.generic_plan().requirements {
            if item.tied_to_role.is_some() {
                continue;
            }
            let (label, factor) = if let Some(label) = floating_label(item.storage_dtype) {
                (label, 1)
            } else {
                let name = item
                    .tensor_name
                    .strip_suffix(".codes")
                    .unwrap_or(&item.tensor_name);
                let format = quantization.get(name).copied().unwrap_or(plan.format());
                let Some(packed) = packed_format(format) else {
                    // An unresolved mixed scheme gives no logical count for this byte stream.
                    parameter_count = None;
                    continue;
                };
                packed
            };
            include_format(&mut formats, label);
            // A scale contributes a storage format but is not a learned parameter.
            if !item.role.ends_with(".scales") {
                parameter_count = parameter_count.and_then(|total| {
                    let elements = item.source_shape.element_count().ok()?;
                    total.checked_add(elements.checked_mul(factor)?)
                });
            }
        }
        Self::from_inventory(plan.config(), parameter_count, formats, hashes)
    }

    /// Report the whole admitted graph, including any nested sequences and auxiliary weights.
    /// Hashes are the config, weights and tokenizer SHA256s, in that order.
    #[must_use]
    pub fn from_bundle(
        config: &SequenceModelConfig,
        inventory: &BundleInventory,
        hashes: [[u8; 32]; 3],
    ) -> Self {
        let mut formats = Vec::new();
        for &dtype in &inventory.formats {
            if let Some(label) = floating_label(dtype) {
                include_format(&mut formats, label);
            }
        }
        for &format in &inventory.packed {
            if let Some((label, _)) = packed_format(format) {
                include_format(&mut formats, label);
            }
        }
        Self::from_inventory(config, Some(inventory.parameter_count), formats, hashes)
    }

    fn from_inventory(
        config: &SequenceModelConfig,
        parameter_count: Option<u64>,
        weight_formats: Vec<&'static str>,
        hashes: [[u8; 32]; 3],
    ) -> Self {
        let mut digest = Sha256::new();
        digest.update(b"minifield.runtime-bundle/1\0");
        for hash in hashes {
            digest.update(hash);
        }
        let hash = format!("{:x}", digest.finalize());
        Self {
            id: format!("sha256:{hash}"),
            name: None,
            revision: hash.clone(),
            bundle_sha256: hash,
            architecture: architecture_label(config.architecture.as_deref()).map(str::to_owned),
            parameter_count,
            weight_formats,
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use crate::{Measurement, Mode};
    use minifield_executor_core::{InferenceWork, parse_sequence_config};
    use serde_json::json;

    const HASHES: [[u8; 32]; 3] = [[1; 32], [2; 32], [3; 32]];
    const ROOT_PARAMETERS: u64 = 32 * 128 + 128 // tied embedding and final norm
        + 4 * 128 * 128 + 128 * 3 // two short-convolution projections and kernel
        + 2 * 128 * (128 + 64) + 2 * 32 // grouped attention and Q/K norms
        + 2 * (3 * 128 * 128 + 2 * 128); // feed-forward and block norms

    fn config(label: Option<&str>) -> SequenceModelConfig {
        let mut config = json!({
            "hidden_size": 128, "intermediate_size": 128, "num_attention_heads": 4,
            "num_key_value_heads": 2, "conv_L_cache": 3, "vocab_size": 32,
            "num_hidden_layers": 2, "layer_types": ["conv", "full_attention"],
            "rope_theta": 1_000_000.0, "tie_word_embeddings": true, "norm_eps": 0.00001,
            "block_auto_adjust_ff_dim": false, "conv_bias": false, "dtype": "bfloat16"
        });
        if let Some(label) = label {
            config["architecture"] = json!(label);
            config["model_type"] = json!("not-a-fallback");
        }
        parse_sequence_config(&serde_json::to_vec(&config).expect("config bytes")).expect("config")
    }

    fn plain_inventory() -> BundleInventory {
        BundleInventory {
            parameter_count: ROOT_PARAMETERS,
            formats: vec![StorageDType::BF16],
            packed: vec![],
        }
    }

    #[test]
    fn mixed_formats_and_logical_parameters_come_from_the_admitted_inventory() {
        let config = config(Some("synthetic-hybrid"));
        let quantization = HashMap::from([
            ("model.embed_tokens.weight".into(), WeightFormat::Int8V1),
            (
                "model.layers.0.feed_forward.w1.weight".into(),
                WeightFormat::TernaryV1,
            ),
            (
                "model.layers.0.feed_forward.w2.weight".into(),
                WeightFormat::Nf4V1,
            ),
            (
                "model.layers.0.feed_forward.w3.weight".into(),
                WeightFormat::Int8V1,
            ),
        ]);
        let packed = ModelWeightPlan::from_config_with_quantization(
            config.clone(),
            WeightFormat::MixedV1,
            &quantization,
        )
        .expect("mixed plan");
        let dense = ModelWeightPlan::from_config(config).expect("dense plan");
        let model = Model::from_plan(&packed, &quantization, HASHES);
        assert_eq!(
            model.weight_formats,
            vec!["bf16", "fp16", "int8", "nf4", "ternary"]
        );
        assert_eq!(
            model.parameter_count,
            Some(dense.physical_parameter_count().expect("parameters"))
        );
        assert_eq!(model.parameter_count, Some(ROOT_PARAMETERS));
        let changed = Model::from_plan(&packed, &quantization, [[1; 32], [2; 32], [4; 32]]);
        assert_ne!(model.bundle_sha256, changed.bundle_sha256);
        assert_eq!(model.id, format!("sha256:{}", model.bundle_sha256));
        let equivalent = BundleInventory {
            parameter_count: ROOT_PARAMETERS,
            formats: vec![StorageDType::F16, StorageDType::BF16],
            packed: vec![
                WeightFormat::TernaryV1,
                WeightFormat::Nf4V1,
                WeightFormat::Int8V1,
            ],
        };
        assert_eq!(
            json!(model),
            json!(Model::from_bundle(packed.config(), &equivalent, HASHES))
        );
    }

    #[test]
    fn classifier_adds_its_own_projection_instead_of_the_tied_alias() {
        let plan = ModelWeightPlan::from_config_classifier_with_format(
            config(None),
            3,
            WeightFormat::TernaryV1,
        )
        .expect("packed classifier");
        let model = Model::from_plan(&plan, &HashMap::new(), HASHES);
        assert_eq!(model.parameter_count, Some(ROOT_PARAMETERS + 3 * 128));
        assert_eq!(model.weight_formats, ["bf16", "fp16", "ternary"]);
    }

    #[test]
    fn composed_inventory_includes_auxiliary_only_storage_and_parameters() {
        // Shared root decoder; only its auxiliary input projection is INT8.
        let inventory = BundleInventory {
            parameter_count: ROOT_PARAMETERS + 4 * 2 + 128 * 128 + 128 + 10 * 128 + 10,
            formats: vec![StorageDType::BF16, StorageDType::F16, StorageDType::F32],
            packed: vec![WeightFormat::Int8V1],
        };
        let model = Model::from_bundle(&config(None), &inventory, HASHES);
        // Learned lookup table, input and output projections and their biases, no scales.
        assert_eq!(model.parameter_count, Some(235_986));
        assert_eq!(model.weight_formats, ["bf16", "fp16", "fp32", "int8"]);
    }

    #[test]
    fn bundle_identity_uses_three_ordered_raw_digests() {
        let plan = ModelWeightPlan::from_config(config(None)).expect("dense plan");
        let inventory = plain_inventory();
        let model = Model::from_plan(&plan, &HashMap::new(), HASHES);
        let bytes = [
            b"minifield.runtime-bundle/1\0".as_slice(),
            &[1; 32],
            &[2; 32],
            &[3; 32],
        ]
        .concat();
        assert_eq!(model.bundle_sha256, format!("{:x}", Sha256::digest(bytes)));
        assert_eq!(model.revision, model.bundle_sha256);
        assert_eq!(model.id, format!("sha256:{}", model.bundle_sha256));
        assert_eq!(
            json!(model),
            json!(Model::from_bundle(plan.config(), &inventory, HASHES))
        );
        for index in 0..HASHES.len() {
            let mut changed = HASHES;
            changed[index] = [0; 32];
            let specialized = Model::from_plan(&plan, &HashMap::new(), changed);
            let bundle = Model::from_bundle(plan.config(), &inventory, changed);
            assert_ne!(model.bundle_sha256, specialized.bundle_sha256);
            assert_eq!(specialized.bundle_sha256, bundle.bundle_sha256);
        }
    }

    #[test]
    fn only_short_ascii_labels_reach_terminal_records() {
        let boundary = "A".repeat(64);
        let overlong = format!("Private{}", "x".repeat(58));
        let inventory = plain_inventory();
        let mut geometry = config(None);
        for (raw, valid) in [
            (Some("synthetic-hybrid"), true),
            (Some(boundary.as_str()), true),
            (Some("9"), true),
            (Some("2_Mode-3"), true),
            (None, false),
            (Some(""), false),
            (Some(overlong.as_str()), false),
            (
                Some("https://Private:secret@host.invalid/a?key=value"),
                false,
            ),
            (Some("/tmp/Private"), false),
            (Some("../Private"), false),
            (Some("folder/Private"), false),
            (Some(r"C:\Private\file"), false),
            (Some("Private@example.invalid"), false),
            (Some("  "), false),
            (Some(" Private"), false),
            (Some("Private space"), false),
            (Some("Private\nline"), false),
            (Some("Private\0data"), false),
            (Some("Privateé"), false),
            (Some("Private.txt"), false),
            (Some("-Private"), false),
            (Some("_Private"), false),
        ] {
            let expected = raw.filter(|_| valid);
            let plan = ModelWeightPlan::from_config(config(raw)).expect("valid geometry");
            let specialized = Model::from_plan(&plan, &HashMap::new(), HASHES);
            let bundle = Model::from_bundle(plan.config(), &inventory, HASHES);
            geometry.architecture = raw.map(str::to_owned);
            assert_eq!(plan.config(), &geometry);
            assert_eq!(specialized.architecture.as_deref(), expected);
            assert_eq!(bundle.architecture.as_deref(), expected);
            assert_eq!(specialized.parameter_count, Some(ROOT_PARAMETERS));
            assert_eq!(specialized.weight_formats, ["bf16"]);
            assert_eq!(json!(bundle), json!(specialized));
            let manual = Model {
                architecture: raw.map(str::to_owned),
                ..bundle.clone()
            };
            for model in [&specialized, &bundle, &manual] {
                assert_eq!(json!(model).get("architecture"), Some(&json!(expected)));
                let work = InferenceWork::default();
                let record =
                    Measurement::new(Mode::SingleStep, work).finish(model, work, true, "cpu");
                assert_eq!(record["model"].get("architecture"), Some(&json!(expected)));
                assert!(!record.to_string().contains("Private"));
            }
        }
    }
}
