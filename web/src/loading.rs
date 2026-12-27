//! Bundle loading into the browser's WebGPU backend.

use super::telemetry::BrowserTelemetry;
use minifield_backend_wgpu::{WgpuBackend, WgpuBuffer};
use minifield_engine_api::{MemoryAssetProvider, ResourceLimits};
use minifield_executor_core::{
    LoaderLimits, LoaderPoll, ModelLoadRequest, ModelTypedWeights, ModelWeightLoadTask,
    SequenceClassifier, SequenceExecutionLimits, SequenceExecutor, SequenceModelConfig,
    session::{ResidentModel, Session, SessionLimits},
};
use minifield_runtime_telemetry::Model;
use minifield_text_tokenizer::{Tokenizer, TokenizerLimits};
use sha2::{Digest, Sha256};
use wasm_bindgen::{JsValue, prelude::wasm_bindgen};

use super::{
    MAX_LOGICAL_TOKENS, WebClassifier, WebDemo,
    interop::{browser_yield, js_debug, js_error},
};

pub(super) const DEVICE_LIMITS: ResourceLimits = ResourceLimits {
    max_allocation_bytes: 1 << 30,
    max_total_bytes: 2 << 30,
    max_pending_operations: 512,
};

pub(super) fn loader_limits(bytes: u64) -> LoaderLimits {
    LoaderLimits {
        max_asset_bytes: bytes,
        max_header_bytes: 1 << 20,
        max_source_tensor_bytes: bytes,
        max_retained_host_bytes: bytes * 6,
        max_tensor_name_bytes: 1024,
        max_tensors: 4096,
        max_rank: 4,
    }
}

pub(super) fn context_limit(config: &SequenceModelConfig) -> u64 {
    let ceiling = MAX_LOGICAL_TOKENS as u64;
    config
        .max_position_embeddings
        .map_or(ceiling, |limit| limit.min(ceiling))
}

pub(super) fn open_session(
    resident: &ResidentModel<WgpuBackend>,
) -> Result<Session<WgpuBackend>, JsValue> {
    resident
        .open(SessionLimits {
            max_tokens: resident.capabilities().max_tokens,
        })
        .map_err(js_error)
}

/// Load a language-model bundle from bytes the page fetched.
#[wasm_bindgen]
pub async fn load(
    config: Vec<u8>,
    weights: Vec<u8>,
    tokenizer: Vec<u8>,
) -> Result<WebDemo, JsValue> {
    let (backend, typed, model) =
        load_weights(config, weights, Sha256::digest(&tokenizer).into(), None).await?;
    let telemetry = BrowserTelemetry::new(model, &backend);
    let limits = SequenceExecutionLimits {
        max_logical_tokens: context_limit(typed.config()),
    };
    let executor = SequenceExecutor::new(backend, typed, limits).map_err(js_error)?;
    let resident = ResidentModel::from_executor(executor).map_err(js_error)?;
    let tokenizer =
        Tokenizer::from_json_bytes(&tokenizer, TokenizerLimits::default()).map_err(js_error)?;
    Ok(WebDemo {
        telemetry,
        session: open_session(&resident)?,
        tokenizer,
        tool_prefix: None,
    })
}

async fn load_weights(
    config: Vec<u8>,
    weights: Vec<u8>,
    tokenizer_hash: [u8; 32],
    classes: Option<u32>,
) -> Result<(WgpuBackend, ModelTypedWeights<WgpuBuffer>, Model), JsValue> {
    let mut backend = WgpuBackend::new_async(0xE0_3C, DEVICE_LIMITS)
        .await
        .map_err(js_error)?;

    let weights_len = weights.len() as u64;
    let config_hash = Sha256::digest(&config).into();
    let weight_hash = Sha256::digest(&weights).into();
    let request = ModelLoadRequest::discover(
        config,
        config_hash,
        &weights,
        weight_hash,
        loader_limits(weights_len),
        classes,
    )
    .map_err(js_debug)?;
    let model = Model::from_plan(
        request.plan(),
        request.quantization(),
        [config_hash, weight_hash, tokenizer_hash],
    );
    let mut provider = MemoryAssetProvider::new(weights, weights_len);
    let mut task = ModelWeightLoadTask::begin(request).map_err(js_debug)?;
    let typed = loop {
        match task.poll_step(&mut provider, &mut backend) {
            LoaderPoll::Pending => browser_yield().await,
            LoaderPoll::Ready(result) => break result.map_err(js_debug)?,
        }
    };
    Ok((backend, typed, model))
}

#[wasm_bindgen]
pub async fn load_classifier(
    config: Vec<u8>,
    weights: Vec<u8>,
    tokenizer: Vec<u8>,
    classes: u32,
) -> Result<WebClassifier, JsValue> {
    let tokenizer_hash = Sha256::digest(&tokenizer).into();
    let tokenizer =
        Tokenizer::from_json_bytes(&tokenizer, TokenizerLimits::default()).map_err(js_error)?;
    let (backend, typed, model) =
        load_weights(config, weights, tokenizer_hash, Some(classes)).await?;
    let telemetry = BrowserTelemetry::new(model, &backend);
    let limits = SequenceExecutionLimits {
        max_logical_tokens: context_limit(typed.config()),
    };
    let classifier = SequenceClassifier::new(backend, typed, limits).map_err(js_error)?;
    let resident = ResidentModel::from_classifier(classifier).map_err(js_error)?;
    Ok(WebClassifier {
        telemetry,
        classes,
        session: open_session(&resident)?,
        tokenizer,
    })
}
