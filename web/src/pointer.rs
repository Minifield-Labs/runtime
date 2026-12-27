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
    MAX_LOGICAL_TOKENS as MAX_TOKENS,
    interop::{browser_yield, js_debug, js_error, pump},
    loading::{DEVICE_LIMITS, context_limit, loader_limits, open_session},
};

const MAX_QUESTIONS: u32 = 32;

#[wasm_bindgen]
pub struct WebPointerEncoder {
    session: Session<WgpuBackend>,
    tokenizer: Tokenizer,
}

/// Load a bidirectional pointer bundle, independently of causal generation.
#[wasm_bindgen]
pub async fn load_pointer_encoder(
    config: Vec<u8>,
    weights: Vec<u8>,
    tokenizer: Vec<u8>,
) -> Result<WebPointerEncoder, JsValue> {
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
    let limits = EncoderLimits {
        max_tokens: context_limit(&typed.config().backbone),
        max_questions: MAX_QUESTIONS,
    };
    let encoder =
        SequencePointerEncoder::new(Rc::new(RefCell::new(backend)), Rc::new(typed), limits)
            .map_err(js_error)?;
    let resident = ResidentModel::from_pointer(encoder).map_err(js_error)?;
    Ok(WebPointerEncoder {
        session: open_session(&resident)?,
        tokenizer,
    })
}

#[wasm_bindgen]
impl WebPointerEncoder {
    /// Exact IDs and half-open UTF-8 byte offsets. Optional BOS has offset `[0,0]`.
    pub fn tokenize(&self, text: &str, bos: bool) -> Result<JsValue, JsValue> {
        let ids = self
            .tokenizer
            .encode(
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
            let bytes = self.tokenizer.token_bytes(id).map_err(js_error)?;
            let end = cursor + bytes.len();
            if text.as_bytes().get(cursor..end) != Some(bytes) {
                return Err(JsValue::from_str("token bytes differ from source text"));
            }
            offsets.push([cursor, end]);
            cursor = end;
        }
        if cursor != text.len() {
            return Err(JsValue::from_str("token bytes don't cover source text"));
        }
        js_sys::JSON::parse(&json!({"ids": ids, "offsets": offsets}).to_string())
    }

    /// Predict an explicit joint layout. Spans are half-open source-relative token offsets.
    pub async fn predict(&mut self, input: &str) -> Result<JsValue, JsValue> {
        let input = parse_input(input).map_err(js_error)?;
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

fn parse_input(input: &str) -> Result<EncoderInput, &'static str> {
    if input.len() > 131_072 {
        return Err("pointer input exceeds byte limit");
    }
    let value: Value = serde_json::from_str(input).map_err(|_| "invalid pointer input JSON")?;
    let token_ids = integers(&value["token_ids"], MAX_TOKENS)?;
    let segment_ids = match value.get("segment_ids") {
        Some(ids) => integers(ids, MAX_TOKENS)?,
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
                        .filter(|values| values.len() <= MAX_TOKENS)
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
                option_indices: integers(&question["option_indices"], MAX_TOKENS)?,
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
            parse_input(&input.to_string()).map(|input| input.token_ids),
            Ok(vec![1, 2, 3])
        );
        let mut bad = input.clone();
        bad["questions"][0]["kind"]["selectable"][0] = json!(1);
        assert!(parse_input(&bad.to_string()).is_err());
        let mut bad = input;
        bad["token_ids"][0] = json!(1.5);
        assert!(parse_input(&bad.to_string()).is_err());
    }

    #[test]
    fn rejects_oversized_or_unknown_requests() {
        assert!(parse_input(&" ".repeat(131_073)).is_err());
        assert!(
            parse_input(&json!({"token_ids": vec![1; 513], "questions": []}).to_string()).is_err()
        );
        assert!(parse_input(r#"{"token_ids":[1],"questions":[{"query_index":0,"option_indices":[0],"kind":{"type":"unknown"}}]}"#).is_err());
    }
}
