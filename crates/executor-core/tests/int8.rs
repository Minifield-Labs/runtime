//! INT8 model admission uses an explicit byte contract before backend upload.
#![allow(clippy::unwrap_used)]
use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{
    CompletionPoll, ExecutorError, InferenceCompletion, MemoryAssetProvider, ResourceLimits, Shape,
    TokenChunk, TokenExecutor,
};
use minifield_executor_core::{
    LoadRequest, LoaderLimits, LoaderPoll, ModelLoadRequest, ModelWeightLoadTask, ModelWeightPlan,
    SequenceExecutionLimits, SequenceExecutor, SequenceStorageDType, StorageDType, WeightFormat,
    WeightLayout, WeightLoadTask, WeightPlan, WeightRequirement, parse_sequence_config,
};
use sha2::{Digest, Sha256};

fn limits() -> LoaderLimits {
    LoaderLimits {
        max_asset_bytes: 4096,
        max_header_bytes: 2048,
        max_source_tensor_bytes: 1024,
        max_retained_host_bytes: 4096,
        max_tensor_name_bytes: 128,
        max_tensors: 100,
        max_rank: 4,
    }
}
#[test]
fn signed_code_admission_rejects_reserved_value_before_upload() {
    let header = serde_json::to_vec(
        &serde_json::json!({"codes":{"dtype":"U8","shape":[1,128],"data_offsets":[0,128]}}),
    )
    .unwrap();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    let payload = bytes.len();
    bytes.resize(payload + 128, 0);
    bytes[payload + 53] = 128;
    let config = b"{}".to_vec();
    let request = LoadRequest {
        config_name: "fixture".to_owned(),
        expected_config_sha256: Sha256::digest(&config).into(),
        config_bytes: config,
        declared_asset_bytes: bytes.len() as u64,
        expected_asset_sha256: Sha256::digest(&bytes).into(),
        plan: WeightPlan {
            config_name: "fixture".into(),
            requirements: vec![WeightRequirement {
                role: "codes".into(),
                tensor_name: "codes".into(),
                storage_dtype: StorageDType::U8,
                source_shape: Shape::new(&[1, 128]).unwrap(),
                layout: WeightLayout::SignedInt8Codes,
                tied_to_role: None,
            }],
        },
        limits: limits(),
    };
    let mut provider = MemoryAssetProvider::new(bytes, 4096);
    let mut backend = CpuBackend::new(
        124,
        ResourceLimits {
            max_allocation_bytes: 4096,
            max_total_bytes: 16384,
            max_pending_operations: 16,
        },
    );
    let mut task = WeightLoadTask::begin(request).unwrap();
    loop {
        match task.poll_step(&mut provider, &mut backend) {
            LoaderPoll::Pending => {}
            LoaderPoll::Ready(Err(error)) => {
                assert_eq!(
                    error.cause,
                    ExecutorError::InvalidArgument("INT8 -128 code is reserved")
                );
                break;
            }
            LoaderPoll::Ready(Ok(_)) => panic!("reserved INT8 code was admitted"),
        }
    }
    assert_eq!(backend.resource_report().resident_weight_bytes, 0);
}
#[test]
fn f16_and_int8_role_plans_keep_protected_embedding_and_head_dense() {
    let config=serde_json::to_vec(&serde_json::json!({"model_type":"synthetic","hidden_size":128,"intermediate_size":128,"num_attention_heads":2,"num_key_value_heads":1,"conv_L_cache":3,"vocab_size":256,"num_hidden_layers":1,"rope_theta":10000.0,"layer_types":["conv"],"dtype":"float16","tie_word_embeddings":true,"norm_eps":0.00001,"block_norm_eps":0.00001})).unwrap();
    let config = parse_sequence_config(&config).unwrap();
    assert_eq!(config.weight_storage_dtype, SequenceStorageDType::F16);
    let overrides = std::collections::HashMap::from([(
        "model.layers.0.feed_forward.w1.weight".to_owned(),
        WeightFormat::Int8V1,
    )]);
    let plan = ModelWeightPlan::from_config_classifier_with_quantization(
        config,
        8,
        WeightFormat::MixedV1,
        &overrides,
    )
    .unwrap();
    let requirements = &plan.generic_plan().requirements;
    assert!(
        requirements
            .iter()
            .any(|r| r.role == "token_embedding" && r.storage_dtype == StorageDType::F16)
    );
    assert!(
        requirements
            .iter()
            .any(|r| r.role == "classification_head" && r.storage_dtype == StorageDType::F16)
    );
    let codes = requirements
        .iter()
        .find(|r| r.role == "layer.0.ffn.w1.codes")
        .unwrap();
    assert_eq!(codes.source_shape, Shape::new(&[128, 128]).unwrap());
    assert_eq!(codes.layout, WeightLayout::SignedInt8Codes);
}

fn mixed_fixture(dtype: &str) -> (Vec<u8>, Vec<u8>) {
    let config = serde_json::to_vec(&serde_json::json!({
        "hidden_size":128, "intermediate_size":32, "block_auto_adjust_ff_dim":false,
        "num_attention_heads":2, "num_key_value_heads":1, "head_dim":4,
        "vocab_size":32, "num_hidden_layers":1, "rope_theta":10000.0,
        "layer_types":["full_attention"], "dtype":dtype, "tie_word_embeddings":true,
        "norm_eps":0.00001, "block_norm_eps":0.00001
    }))
    .unwrap();
    let name = "model.layers.0.self_attn.k_proj.weight";
    let plan = ModelWeightPlan::from_config_with_quantization(
        parse_sequence_config(&config).unwrap(),
        WeightFormat::MixedV1,
        &std::collections::HashMap::from([(name.to_owned(), WeightFormat::Int8V1)]),
    )
    .unwrap();
    let mut header = serde_json::json!({"__metadata__":{
        "format":"minifield.mixed.v1",
        "tensor_quantization":serde_json::json!({(name):"int8-v1"}).to_string()
    }});
    let mut data = Vec::new();
    for tensor in &plan.generic_plan().requirements {
        if tensor.tied_to_role.is_some() {
            continue;
        }
        let shape = tensor.source_shape;
        let dims: Vec<_> = (0..shape.rank())
            .map(|i| shape.dim(usize::from(i)).unwrap())
            .collect();
        let first = data.len();
        for i in 0..shape.element_count().unwrap() {
            let negative = (i * 3 + i / 11) % 7 < 3;
            let sign = if negative { 0x8000_u16 } else { 0 };
            let norm = tensor.tensor_name.contains("norm");
            match tensor.storage_dtype {
                StorageDType::U8 => data.push(if negative { 0xfe } else { 3 }),
                StorageDType::F16 => {
                    let bits = if norm {
                        0x3c00
                    } else if tensor.tensor_name.ends_with(".scales") {
                        0x2400
                    } else {
                        sign | 0x2800
                    };
                    data.extend(bits.to_le_bytes());
                }
                StorageDType::BF16 => {
                    data.extend((if norm { 0x3f80 } else { sign | 0x3d00 }).to_le_bytes());
                }
                StorageDType::F32 => data.extend(1_f32.to_le_bytes()),
            }
        }
        let dtype = match tensor.storage_dtype {
            StorageDType::F16 => "F16",
            StorageDType::BF16 => "BF16",
            StorageDType::F32 => "F32",
            StorageDType::U8 => "U8",
        };
        header[&tensor.tensor_name] = serde_json::json!({
            "dtype":dtype, "shape":dims, "data_offsets":[first,data.len()]
        });
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(data);
    (config, bytes)
}

fn mixed_attention(dtype: &str) -> SequenceExecutor<CpuBackend> {
    let (config, bytes) = mixed_fixture(dtype);
    let size = bytes.len() as u64;
    let hash = Sha256::digest(&config).into();
    let request = ModelLoadRequest::discover(
        config,
        hash,
        &bytes,
        Sha256::digest(&bytes).into(),
        LoaderLimits {
            max_asset_bytes: size,
            max_header_bytes: size,
            max_source_tensor_bytes: size,
            max_retained_host_bytes: size * 8,
            ..limits()
        },
        None,
    )
    .unwrap();
    assert_eq!(request.plan().format(), WeightFormat::MixedV1);
    let mut task = ModelWeightLoadTask::begin(request).unwrap();
    let mut provider = MemoryAssetProvider::new(bytes, size);
    let mut backend = CpuBackend::new(
        1,
        ResourceLimits {
            max_allocation_bytes: 1 << 20,
            max_total_bytes: 1 << 24,
            max_pending_operations: 16,
        },
    );
    loop {
        if let LoaderPoll::Ready(weights) = task.poll_step(&mut provider, &mut backend) {
            return SequenceExecutor::new(
                backend,
                weights.unwrap(),
                SequenceExecutionLimits {
                    max_logical_tokens: 64,
                },
            )
            .unwrap();
        }
    }
}

fn ready<C: InferenceCompletion>(mut task: C) -> C::Output {
    for _ in 0..100 {
        if let CompletionPoll::Ready(result) = task.poll_step() {
            return result.unwrap();
        }
    }
    panic!("completion timeout")
}

#[test]
fn cow_signed_int8_keys_and_expanded_dense_weights_keep_f32_cache_and_replay_bits() {
    for dtype in ["float16", "bfloat16"] {
        let mut executor = mixed_attention(dtype);
        let ids: Vec<u32> = (1..=31).cycle().take(33).collect();
        let base = ready(executor.prefill(TokenChunk::all(&ids)).unwrap());
        let saved = executor.snapshot_state(&base).unwrap();
        let bytes = (64 * 2 * 4 + 32 + 1) * 4;
        assert_eq!(executor.resource_report().unwrap().cache_bytes, bytes);
        let fork = ready(executor.fork(&base).unwrap());
        let next = ready(executor.append_known(&fork, TokenChunk::all(&[4])).unwrap());
        assert_eq!(
            executor.resource_report().unwrap().cache_bytes,
            bytes + (32 * 2 * 4 + 33) * 4
        );
        let control = ready(executor.next_logits(&next).unwrap());
        let sibling = ready(executor.append_known(&base, TokenChunk::all(&[9])).unwrap());
        let other = ready(executor.next_logits(&sibling).unwrap());
        assert!(
            control
                .iter()
                .zip(other)
                .any(|(a, b)| a.to_bits() != b.to_bits())
        );
        let restored = executor.restore_state(&saved).unwrap();
        let replay = ready(
            executor
                .append_known(&restored, TokenChunk::all(&[4]))
                .unwrap(),
        );
        let logits = ready(executor.next_logits(&replay).unwrap());
        assert_eq!(logits.len(), 32);
        assert!(
            control
                .iter()
                .zip(logits)
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits())
        );
        assert_eq!(
            executor.sampled_token(&next).unwrap(),
            executor.sampled_token(&replay).unwrap()
        );
        drop((base, saved, fork, next, sibling, restored, replay));
        assert_eq!(executor.resource_report().unwrap().cache_bytes, 0);
    }
}
