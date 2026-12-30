//! A wide residual whose normalization depends on the reduction order.
#![cfg(target_os = "linux")]

use minifield_backend_cuda::CudaBackend;
use minifield_engine_api::{
    CompletionPoll, InferenceCompletion, InferenceOps, MemoryAssetProvider, ResourceLimits, Result,
};
use minifield_executor_core::{
    LoaderLimits, SequenceExecutionOptions,
    session::{
        BundleLoadTask, BundleOptions, BundleSource, GenerateParams, InputChunk, OutputChunk,
        OutputKind, PlacedLoadTask, PlacedSource, PlacementPolicy, ResidentModel, Sampling,
        SessionLimits, SessionStep, StageBudget,
    },
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{cell::RefCell, rc::Rc, time::Instant};

const WIDTH: usize = 4096;

fn bundle() -> (Vec<u8>, Vec<u8>) {
    let config = json!({
        "hidden_size": WIDTH, "intermediate_size": 1, "block_auto_adjust_ff_dim": false,
        "num_hidden_layers": 2, "layer_types": ["full_attention", "full_attention"],
        "num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": 4, "qk_norm": false,
        "rope_theta": 10000., "norm_eps": 1e-5, "vocab_size": 2, "tie_word_embeddings": false,
        "max_position_embeddings": 2, "dtype": "float32"
    });
    let mut header = json!({
        "__metadata__": {
            "format": "minifield.mixed.v1",
            "tensor_quantization": r#"{"lm_head.weight":"f16","model.layers.1.self_attn.v_proj.weight":"bf16"}"#
        }
    });
    let mut data = Vec::new();
    let mut put = |role: &str, shape: &[usize], unit: Option<usize>| {
        let (dtype, one): (&str, &[u8]) = match role {
            "lm_head" => ("F16", &[0x00, 0x3c]),
            "model.layers.1.self_attn.v_proj" => ("BF16", &[0x80, 0x3f]),
            _ => ("F32", &[0, 0, 0x80, 0x3f]),
        };
        let size = one.len();
        let start = data.len();
        let count: usize = shape.iter().product();
        data.resize(start + size * count, 0_u8);
        if shape.len() == 1 {
            for gain in data[start..].chunks_exact_mut(size) {
                gain.copy_from_slice(one);
            }
        } else if let Some(index) = unit {
            let offset = start + index * size;
            data[offset..offset + size].copy_from_slice(one);
        }
        header[format!("{role}.weight")] = json!({
            "dtype":dtype, "shape":shape, "data_offsets":[start, data.len()]
        });
    };
    put("model.embed_tokens", &[2, WIDTH], None);
    put("model.embedding_norm", &[WIDTH], None);
    put("lm_head", &[2, WIDTH], Some(1));
    for layer in 0..2 {
        let mut add = |role: &str, shape: &[usize], unit| {
            put(&format!("model.layers.{layer}.{role}"), shape, unit);
        };
        add("operator_norm", &[WIDTH], None);
        add("ffn_norm", &[WIDTH], None);
        add("feed_forward.w1", &[1, WIDTH], None);
        add("feed_forward.w3", &[1, WIDTH], None);
        add("feed_forward.w2", &[WIDTH, 1], None);
        add("self_attn.q_proj", &[4, WIDTH], None);
        add("self_attn.k_proj", &[4, WIDTH], None);
        // The entry is identity. Only the suffix copies normalized column 0
        // into residual column 1, the sole coordinate read by the head.
        add("self_attn.v_proj", &[4, WIDTH], (layer == 1).then_some(0));
        add("self_attn.out_proj", &[WIDTH, 4], (layer == 1).then_some(4));
    }
    let header = header.to_string();
    let mut weights = (header.len() as u64).to_le_bytes().to_vec();
    weights.extend(header.as_bytes());
    weights.extend(data);
    (config.to_string().into_bytes(), weights)
}

fn ready<T>(mut poll: impl FnMut() -> CompletionPoll<T>) -> Result<T> {
    let start = Instant::now();
    loop {
        if let CompletionPoll::Ready(result) = poll() {
            return result;
        }
        assert!(start.elapsed().as_secs() < 60, "stalled device operation");
        std::thread::yield_now();
    }
}

fn scores(model: &ResidentModel<CudaBackend>) -> Result<Vec<f32>> {
    let mut stream = model.open(SessionLimits { max_tokens: 2 })?;
    // Each extra square rounds away when added directly to 2^24, but
    // several survive when grouped before the cross-warp reduction.
    let mut row = vec![0.; WIDTH];
    for x in row.iter_mut().step_by(256) {
        *x = 1.;
    }
    row[0] = 4096.;
    stream.prefill(InputChunk::Embeddings(vec![row]))?;
    assert_eq!(ready(|| stream.poll())?, SessionStep::Prefilled);
    stream.generate(GenerateParams {
        output: OutputKind::Logits,
        max_steps: Some(1),
        sampling: Sampling::default(),
        advance: false,
        finish: false,
    })?;
    let SessionStep::Generated {
        chunk: Some(OutputChunk::Logits(values)),
        done: true,
    } = ready(|| stream.poll())?
    else {
        panic!("expected scores");
    };
    Ok(values)
}

#[test]
#[ignore = "requires two distinct native CUDA devices"]
fn stage_boundary_cuda() -> Result<()> {
    let limits = ResourceLimits {
        max_allocation_bytes: 32 << 20,
        max_total_bytes: 128 << 20,
        max_pending_operations: 4096,
    };
    let options = BundleOptions {
        loader: LoaderLimits {
            max_asset_bytes: 4 << 20,
            max_header_bytes: 64 << 10,
            max_source_tensor_bytes: 1 << 20,
            max_retained_host_bytes: 16 << 20,
            max_tensor_name_bytes: 128,
            max_tensors: 64,
            max_rank: 4,
        },
        max_tokens: 2,
        tokenizer_hash: [0; 32],
        execution: SequenceExecutionOptions::default(),
    };
    let lanes = [
        Rc::new(RefCell::new(CudaBackend::new_on_device(61, 0, limits)?)),
        Rc::new(RefCell::new(CudaBackend::new_on_device(62, 1, limits)?)),
    ];
    let (config, weights) = bundle();
    let mut single = BundleLoadTask::new(
        Rc::clone(&lanes[0]),
        BundleSource::Safetensors {
            config: config.clone(),
            weights: weights.clone(),
        },
        options,
    )?;
    let single_model = ready(|| single.poll_step())?;
    lanes[0].borrow().reset_dispatch_counts();
    let expected = scores(&single_model)?;
    assert!(expected[0] > 0. && expected[0].is_finite());
    assert!(
        lanes[0]
            .borrow()
            .dispatch_counts()
            .contains_key("dense16_linear_gemv")
    );
    let native_bytes = single_model.resident_bytes();
    drop(single_model);
    let window_bytes = 32 << 10;
    let mut pair = PlacedLoadTask::new(
        lanes.clone(),
        PlacedSource {
            config,
            asset_bytes: weights.len() as u64,
            expected_asset_sha256: Sha256::digest(&weights).into(),
            provider: MemoryAssetProvider::new(weights, window_bytes),
            window_bytes,
        },
        options,
        PlacementPolicy {
            budgets: [StageBudget::new(limits); 2],
            max_context_tokens: 2,
            max_step_rows: 1,
            cut: Some(1),
        },
    )?;
    let model = ready(|| pair.poll_step())?;
    let promoted_extra = (2 * (2 + 4) * WIDTH) as u64;
    assert_eq!(model.resident_bytes(), native_bytes + promoted_extra);
    let Some(plan) = model.placement() else {
        panic!("paired model missing its placement report");
    };
    for (stage, lane) in plan.stages.iter().zip(&lanes) {
        assert_eq!(
            stage.weight_bytes,
            lane.borrow().resource_report().resident_weight_bytes
        );
    }
    for lane in &lanes {
        lane.borrow().reset_dispatch_counts();
    }
    assert_eq!(scores(&model)?, expected);
    for lane in &lanes {
        let counts = lane.borrow().dispatch_counts();
        assert!(counts.contains_key("add_rms_norm_warp"));
        assert!(!counts.keys().any(|name| name.starts_with("dense16_")));
    }
    Ok(())
}
