//! Complete-sequence pointer inference. Hosts supply joint layouts and wording.

use std::{cell::RefCell, rc::Rc};

use minifield_backend_wgpu::WgpuBackend;
use minifield_engine_api::{EncoderSegments, MemoryAssetProvider};
use minifield_executor_core::{
    EncoderInput, EncoderLimits, EncoderLoadRequest, EncoderWeightLoadTask, LoaderPoll,
    PointerAnswer, PointerQuestion, PointerQuestionKind, SequencePointerEncoder,
    session::{ResidentModel, Session},
};
use minifield_text_tokenizer::{EncodeOptions, Tokenizer, TokenizerLimits};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use wasm_bindgen::{JsValue, prelude::wasm_bindgen};

use super::{
    interop::{browser_yield, js_debug, js_error, pump},
    loading::{DEVICE_LIMITS, loader_limits, open_session},
};

/// Joint tokens per request unless the host asks for another bound.
const DEFAULT_MAX_TOKENS: u32 = 2048;
const MAX_QUESTIONS: u32 = 32;
/// JSON bytes allowed per joint token: room for an extract `selectable`
/// entry per question plus IDs and segments.
const INPUT_BYTES_PER_TOKEN: usize = 256;
/// Keep room for all 32 question descriptors even with a short context.
const MIN_INPUT_BYTES: usize = 512 * INPUT_BYTES_PER_TOKEN;

fn token_limit(requested: Option<u32>) -> Result<u32, &'static str> {
    let limit = requested.unwrap_or(DEFAULT_MAX_TOKENS);
    if !(1..=8192).contains(&limit) {
        return Err("max_tokens must be in 1..=8192");
    }
    Ok(limit)
}

#[wasm_bindgen]
pub struct WebPointerEncoder {
    session: Session<WgpuBackend>,
    tokenizer: Tokenizer,
    max_tokens: usize,
}

/// A tokenizer on its own, so hosts can lay out requests before a model loads.
#[wasm_bindgen]
pub struct WebTokenizer {
    tokenizer: Tokenizer,
}

/// Load a bundle's `tokenizer.json` without a model or GPU.
#[wasm_bindgen]
pub fn load_tokenizer(tokenizer: &[u8]) -> Result<WebTokenizer, JsValue> {
    Ok(WebTokenizer {
        tokenizer: Tokenizer::from_json_bytes(tokenizer, TokenizerLimits::default())
            .map_err(js_error)?,
    })
}

#[wasm_bindgen]
impl WebTokenizer {
    /// Exact IDs and half-open UTF-8 byte offsets into `text`, as `WebPointerEncoder::tokenize`.
    pub fn tokenize(&self, text: &str, bos: bool) -> Result<JsValue, JsValue> {
        tokenize(&self.tokenizer, text, bos)
    }
}

/// Load a bidirectional pointer bundle, independently of causal generation.
///
/// `max_tokens` bounds joint tokens per request (1..=8192, default 2048).
/// A shorter model context takes precedence.
#[wasm_bindgen]
pub async fn load_pointer_encoder(
    config: Vec<u8>,
    weights: Vec<u8>,
    tokenizer: Vec<u8>,
    max_tokens: Option<u32>,
) -> Result<WebPointerEncoder, JsValue> {
    let requested = u64::from(token_limit(max_tokens).map_err(js_error)?);
    let tokenizer =
        Tokenizer::from_json_bytes(&tokenizer, TokenizerLimits::default()).map_err(js_error)?;
    let mut backend = WgpuBackend::new_async(0xE0_3D, DEVICE_LIMITS)
        .await
        .map_err(js_error)?;
    let len = weights.len() as u64;
    let config_hash = Sha256::digest(&config).into();
    let request = EncoderLoadRequest::discover(
        config,
        config_hash,
        &weights,
        Sha256::digest(&weights).into(),
        loader_limits(len),
    )
    .map_err(js_error)?;
    let mut provider = MemoryAssetProvider::new(weights, len);
    let mut task = EncoderWeightLoadTask::begin(request).map_err(js_debug)?;
    let typed = loop {
        match task.poll_step(&mut provider, &mut backend) {
            LoaderPoll::Pending => browser_yield().await,
            LoaderPoll::Ready(result) => break result.map_err(js_debug)?,
        }
    };
    let max_tokens = typed
        .config()
        .backbone
        .max_position_embeddings
        .map_or(requested, |context| context.min(requested));
    let limits = EncoderLimits {
        max_tokens,
        max_questions: MAX_QUESTIONS,
    };
    let encoder =
        SequencePointerEncoder::new(Rc::new(RefCell::new(backend)), Rc::new(typed), limits)
            .map_err(js_error)?;
    let resident = ResidentModel::from_pointer(encoder).map_err(js_error)?;
    Ok(WebPointerEncoder {
        session: open_session(&resident)?,
        tokenizer,
        max_tokens: usize::try_from(max_tokens).map_err(js_error)?,
    })
}

#[wasm_bindgen]
impl WebPointerEncoder {
    /// Exact IDs and half-open UTF-8 byte offsets into `text`. Optional BOS has offset `[0,0]`.
    pub fn tokenize(&self, text: &str, bos: bool) -> Result<JsValue, JsValue> {
        tokenize(&self.tokenizer, text, bos)
    }

    /// Predict an explicit joint layout. Spans are half-open source-relative token offsets.
    pub async fn predict(&mut self, input: &str) -> Result<JsValue, JsValue> {
        let input = parse_input(input, self.max_tokens).map_err(js_error)?;
        let mut task = self
            .session
            .pointer_mut()
            .map_err(js_error)?
            .begin_predict(input)
            .map_err(js_error)?;
        let output = pump(&mut task).await?;
        let answers: Vec<Value> = output.answers.into_iter().map(|answer| match answer {
            PointerAnswer::Choice { index, probabilities } =>
                json!({"type": "choice", "index": index, "probabilities": probabilities}),
            PointerAnswer::Ordinal { value, probabilities } =>
                json!({"type": "ordinal", "value": value, "probabilities": probabilities}),
            PointerAnswer::Binary { probability, probabilities } =>
                json!({"type": "binary", "probability": probability, "probabilities": probabilities}),
            PointerAnswer::Span { span, presence } =>
                json!({"type": "extract", "span": span, "presence": presence}),
        }).collect();
        js_sys::JSON::parse(&json!({
            "tokens": output.tokens, "start": output.start, "end": output.end, "answers": answers,
        }).to_string())
    }
}

/// IDs and original-text byte offsets. The tokenizer encodes normalized
/// text, so offsets map back through its normalizer; a span covers every
/// original byte its normalized bytes came from.
fn tokenize(tokenizer: &Tokenizer, text: &str, bos: bool) -> Result<JsValue, JsValue> {
    let (ids, normalized) = tokenizer
        .encode_with_normalization(
            text,
            EncodeOptions {
                add_special_tokens: bos,
            },
        )
        .map_err(js_error)?;
    let mut cursor = 0;
    let mut offsets = Vec::with_capacity(ids.len());
    for (index, &id) in ids.iter().enumerate() {
        if bos && index == 0 {
            offsets.push([0, 0]);
            continue;
        }
        let bytes = tokenizer.token_bytes(id).map_err(js_error)?;
        let end = cursor + bytes.len();
        if normalized.text.as_bytes().get(cursor..end) != Some(bytes) {
            return Err(JsValue::from_str("token bytes differ from source text"));
        }
        let (start, stop) = normalized.original_span(cursor, end);
        offsets.push([start, stop]);
        cursor = end;
    }
    if cursor != normalized.text.len() {
        return Err(JsValue::from_str("token bytes don't cover source text"));
    }
    js_sys::JSON::parse(&json!({"ids": ids, "offsets": offsets}).to_string())
}

fn unsigned(value: &Value) -> Result<u32, &'static str> {
    value
        .as_u64()
        .and_then(|value| u32::try_from(value).ok())
        .ok_or("expected a u32 integer")
}

fn integers(value: &Value, limit: usize) -> Result<Vec<u32>, &'static str> {
    let values = value
        .as_array()
        .filter(|values| values.len() <= limit)
        .ok_or("expected a bounded integer array")?;
    values.iter().map(unsigned).collect()
}

fn parse_input(input: &str, max_tokens: usize) -> Result<EncoderInput, &'static str> {
    if input.len() > MIN_INPUT_BYTES.max(max_tokens * INPUT_BYTES_PER_TOKEN) {
        return Err("pointer input exceeds byte limit");
    }
    let value: Value = serde_json::from_str(input).map_err(|_| "invalid pointer input JSON")?;
    let token_ids = integers(&value["token_ids"], max_tokens)?;
    let segment_ids = match value.get("segment_ids") {
        Some(ids) => integers(ids, max_tokens)?,
        None => vec![1; token_ids.len()],
    };
    let segments = EncoderSegments::new(segment_ids).map_err(|_| "invalid encoder segments")?;
    let questions = value["questions"]
        .as_array()
        .filter(|questions| !questions.is_empty() && questions.len() <= MAX_QUESTIONS as usize)
        .ok_or("expected 1..=32 pointer questions")?;
    let questions = questions
        .iter()
        .map(|question| {
            let policy = &question["kind"];
            let kind = match policy["type"].as_str() {
                Some("choice") => PointerQuestionKind::Choice,
                Some("ordinal") => PointerQuestionKind::Ordinal,
                Some("binary") => PointerQuestionKind::Binary {
                    positive_option: unsigned(&policy["positive_option"])? as usize,
                },
                Some("extract") => {
                    let selectable = policy["selectable"]
                        .as_array()
                        .filter(|values| values.len() <= max_tokens)
                        .ok_or("expected a bounded selectable array")?
                        .iter()
                        .map(|value| value.as_bool().ok_or("selectable values must be boolean"))
                        .collect::<Result<Vec<_>, _>>()?;
                    PointerQuestionKind::Extract {
                        absent_index: unsigned(&policy["absent_index"])?,
                        source_start: unsigned(&policy["source_start"])?,
                        selectable,
                        presence_threshold: policy["presence_threshold"]
                            .as_f64()
                            .ok_or("expected a presence threshold")?,
                    }
                }
                _ => return Err("unsupported pointer question type"),
            };
            Ok(PointerQuestion {
                query_index: unsigned(&question["query_index"])?,
                option_indices: integers(&question["option_indices"], max_tokens)?,
                kind,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(EncoderInput {
        token_ids,
        segments,
        questions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admits_explicit_segments_and_extract_policy_without_coercion() {
        let input = json!({"token_ids": [1, 2, 3], "segment_ids": [1, 1, 1], "questions": [{
            "query_index": 0, "option_indices": [1], "kind": {
                "type": "extract", "absent_index": 1, "source_start": 2,
                "selectable": [true], "presence_threshold": 0.5,
            },
        }]});
        assert_eq!(
            parse_input(&input.to_string(), 512).map(|input| input.token_ids),
            Ok(vec![1, 2, 3])
        );
        let mut bad = input.clone();
        bad["questions"][0]["kind"]["selectable"][0] = json!(1);
        assert!(parse_input(&bad.to_string(), 512).is_err());
        let mut bad = input;
        bad["token_ids"][0] = json!(1.5);
        assert!(parse_input(&bad.to_string(), 512).is_err());
    }

    #[test]
    fn short_context_admits_all_extract_questions_without_relaxing_token_limits() {
        let mut selectable = vec![true; 32];
        selectable[0] = false;
        let question = json!({
            "query_index": 0, "option_indices": [], "kind": {
                "type": "extract", "absent_index": 0, "source_start": 0,
                "selectable": selectable, "presence_threshold": 0.5,
            },
        });
        let mut request = json!({"token_ids": vec![1; 32], "questions": vec![question; 32]});
        let mut input = request.to_string();
        assert_eq!(parse_input(&input, 32).map(|v| v.questions.len()), Ok(32));
        input.push_str(&" ".repeat(131_073 - input.len()));
        assert_eq!(
            parse_input(&input, 32),
            Err("pointer input exceeds byte limit")
        );
        request["token_ids"] = json!(vec![1; 33]);
        assert!(parse_input(&request.to_string(), 32).is_err());
    }

    #[test]
    fn request_limits_apply_to_tokens_questions_and_json_bytes() {
        let question = json!({"query_index":0,"option_indices":[1,2],"kind":{"type":"choice"}});
        let request = |tokens, questions| {
            json!({"token_ids": vec![1; tokens], "questions": vec![question.clone(); questions]})
                .to_string()
        };
        let cap = token_limit(None).unwrap_or_else(|error| panic!("{error}")) as usize;
        assert!(parse_input(&request(2048, 32), cap).is_ok());
        assert!(parse_input(&request(2049, 1), cap).is_err());
        assert!(parse_input(&request(513, 1), 512).is_err());
        assert!(parse_input(&request(513, 1), 513).is_ok());
        assert!(parse_input(&request(513, 33), cap).is_err());
        let mut padded = request(3, 1);
        padded.push_str(&" ".repeat(513 * INPUT_BYTES_PER_TOKEN - padded.len()));
        assert!(parse_input(&padded, 513).is_ok());
        padded.push(' ');
        assert_eq!(
            parse_input(&padded, 513),
            Err("pointer input exceeds byte limit")
        );
        assert!(token_limit(Some(0)).is_err());
        assert!(token_limit(Some(8193)).is_err());
    }

    #[test]
    fn rejects_unknown_question_type() {
        assert!(parse_input(r#"{"token_ids":[1],"questions":[{"query_index":0,"option_indices":[0],"kind":{"type":"unknown"}}]}"#, 512).is_err());
    }
}
