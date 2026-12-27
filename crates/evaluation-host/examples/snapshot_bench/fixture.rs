//! Synthetic dense F32 bundle. Geometry is input data, never executor policy.
use super::{Options, Result, complete};
use minifield_engine_api::EncoderOps;
use minifield_executor_core::{
    LoaderLimits, ModelWeightPlan, SequenceExecutionOptions, WeightFormat, parse_sequence_config,
    session::{BundleLoadTask, BundleOptions, BundleSource, ResidentModel},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{cell::RefCell, collections::HashMap, rc::Rc};

pub const CONTEXT: u64 = 320;

pub struct Fixture<B: EncoderOps> {
    pub model: ResidentModel<B>,
    pub prompt: Vec<u32>,
    pub tails: Vec<u32>,
    pub evidence: Value,
}

pub fn load<B: EncoderOps>(backend: B, options: &Options) -> Result<Fixture<B>> {
    let context = if options.workload == "decode" {
        u64::from(options.prefix) + u64::from(options.steps)
    } else {
        CONTEXT
    };
    let geometry = json!({
        "hidden_size":32, "intermediate_size":32, "block_auto_adjust_ff_dim":false,
        "vocab_size":160, "tie_word_embeddings":true, "num_attention_heads":2,
        "num_key_value_heads":1, "head_dim":32, "conv_width":3,
        "sliding_window":67, "rope_theta":1_000_000.0, "rope_dim":16,
        "sliding_rope_theta":10000.0, "sliding_rope_dim":32, "norm_eps":0.00001,
        "norm_style":"sandwich_norm", "attention_gate":true, "qk_norm":true,
        "num_hidden_layers":3, "layer_types":["short_conv","full_attention","sliding_attention"],
        "max_position_embeddings":context, "dtype":"float32"
    });
    let config = serde_json::to_vec(&geometry)?;
    let plan = ModelWeightPlan::from_config_with_quantization(
        parse_sequence_config(&config)?,
        WeightFormat::Dense,
        &HashMap::new(),
    )?;
    let weights = dense_asset(&plan)?;
    let size = u64::try_from(weights.len())?;
    let prompt: Vec<_> = (0..options.prefix).map(|i| (i * 37 + 17) % 160).collect();
    let tails: Vec<_> = if options.workload == "decode" {
        Vec::new()
    } else {
        (1..=u32::try_from(options.slots)?).collect()
    };
    let inputs = serde_json::to_vec(&(&prompt, &tails))?;
    let evidence = json!({
        "geometry":geometry, "config_sha256":format!("{:x}",Sha256::digest(&config)),
        "weights_sha256":format!("{:x}",Sha256::digest(&weights)),
        "inputs_sha256":format!("{:x}",Sha256::digest(inputs)),
    });
    let loader = LoaderLimits {
        max_asset_bytes: size,
        max_header_bytes: size,
        max_source_tensor_bytes: size,
        max_retained_host_bytes: size.checked_mul(8).ok_or("loader budget overflow")?,
        max_tensor_name_bytes: 1024,
        max_tensors: 128,
        max_rank: 4,
    };
    let model = complete(BundleLoadTask::new(
        Rc::new(RefCell::new(backend)),
        BundleSource::Safetensors { config, weights },
        BundleOptions {
            loader,
            max_tokens: context,
            tokenizer_hash: [0; 32],
            execution: SequenceExecutionOptions::default(),
        },
    )?)?;
    Ok(Fixture {
        model,
        prompt,
        tails,
        evidence,
    })
}

fn dense_asset(plan: &ModelWeightPlan) -> Result<Vec<u8>> {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    let mut seed = 17_u32;
    for item in &plan.generic_plan().requirements {
        if item.tied_to_role.is_some() {
            continue;
        }
        let shape = item.source_shape;
        let dims = (0..shape.rank())
            .map(|axis| shape.dim(usize::from(axis)))
            .collect::<minifield_engine_api::Result<Vec<_>>>()?;
        let begin = data.len();
        for _ in 0..shape.element_count()? {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let value = if item.tensor_name.contains("norm") {
                1.0
            } else if item.tensor_name.ends_with("conv.conv.weight") {
                0.2
            } else {
                f32::from(i16::from_le_bytes([
                    seed.to_le_bytes()[2],
                    seed.to_le_bytes()[3],
                ])) / 262_144.0
            };
            data.extend(value.to_le_bytes());
        }
        header.insert(
            item.tensor_name.clone(),
            json!({
                "dtype":"F32","shape":dims,"data_offsets":[begin,data.len()]
            }),
        );
    }
    let header = serde_json::to_vec(&header)?;
    let mut bytes = u64::try_from(header.len())?.to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(data);
    Ok(bytes)
}
