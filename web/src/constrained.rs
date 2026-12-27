//! Cached tool prompts and grammar-constrained assistant generation.

use js_sys::Function;
use minifield_backend_wgpu::WgpuBackend;
use minifield_engine_api::{DecodeConstraint, TokenChunk, TokenExecutor, TokenId};
use minifield_executor_core::SequencePrefix;
use minifield_json_grammar::AssistantCallEnforcer;
use minifield_runtime_telemetry::{Measurement, Mode};
use minifield_text_generation::GenerationInput;
use minifield_text_tokenizer::{EncodeOptions, Tokenizer};
use wasm_bindgen::{JsValue, prelude::wasm_bindgen};

use super::{
    WebDemo,
    interop::{js_error, pump},
};

#[wasm_bindgen]
impl WebDemo {
    /// Prefill and cache the tool-call prompt's fixed system block so the
    /// first constrained run skips it too.
    pub async fn warm_tools(&mut self, system: String) -> Result<(), JsValue> {
        if system.is_empty() || matches!(&self.tool_prefix, Some((cached, _)) if *cached == system)
        {
            return Ok(());
        }
        let ids = self
            .tokenizer
            .encode(
                &system,
                EncodeOptions {
                    add_special_tokens: true,
                },
            )
            .map_err(js_error)?;
        let mut prefill = self
            .session
            .executor_mut()
            .map_err(js_error)?
            .prefill(TokenChunk::all(&ids))
            .map_err(js_error)?;
        let base = pump(&mut prefill).await?;
        self.tool_prefix = Some((system, base));
        Ok(())
    }

    /// Greedy-generate constrained to the serialized assistant body
    /// `{"content":<value>,"tool_calls":[{"arguments":<object>,"id":"<string>","name":"<name>"}]}`
    /// where `<name>` is one of the comma-separated `names`. A byte-level grammar
    /// enforcer gates every argmax, so only tokens that keep the document
    /// acceptable can win. Stops when the document completes, on EOS, or at
    /// `max_tokens`. Resolves to `{ text, tokens, stopped }`.
    ///
    /// `system` is the fixed tool-list block and `rest` the per-call
    /// user/assistant turns; concatenating them yields the full serialized
    /// prompt. The system block's KV state is cached between calls so each
    /// run only processes the short tail. The executor applies the grammar
    /// mask before publishing the tail's first sample.
    pub async fn generate_json(
        &mut self,
        system: String,
        rest: String,
        names: String,
        max_tokens: u32,
        on_token: Function,
    ) -> Result<JsValue, JsValue> {
        let mut measurement = Measurement::new(Mode::Autoregressive, self.session.inference_work());
        measurement.max_output_tokens = max_tokens as usize;
        measurement.constraint = "tool_call";
        let result = async {
            let system_ids = self
                .tokenizer
                .encode(
                    &system,
                    EncodeOptions {
                        add_special_tokens: true,
                    },
                )
                .map_err(js_error)?;
            let rest_ids = self
                .tokenizer
                .encode(
                    &rest,
                    EncodeOptions {
                        add_special_tokens: false,
                    },
                )
                .map_err(js_error)?;
            measurement.tokenized(system_ids.len() + rest_ids.len());
            let config = self.session.executor_mut().map_err(js_error)?.config();
            let mut enforcer = assistant_enforcer(
                &self.tokenizer,
                config.vocab_size,
                config.eos_token_id,
                &names,
            )
            .map_err(js_error)?;
            let mut prompt = system;
            let input = if max_tokens == 0 {
                // Only prompt input reads the text. A completed prefix already
                // contains both blocks, so it doesn't need a joined string.
                prompt.push_str(&rest);
                GenerationInput::Prompt
            } else {
                let prefix = self
                    .constrained_prefix(
                        &prompt,
                        &system_ids,
                        &rest_ids,
                        &mut enforcer,
                        &mut measurement,
                    )
                    .await?;
                GenerationInput::Prefix(prefix)
            };
            self.run_generation(
                &prompt,
                max_tokens,
                input,
                Some(&mut enforcer),
                &on_token,
                &mut measurement,
            )
            .await
        }
        .await;
        self.telemetry
            .finish(measurement, self.session.inference_work(), result.is_ok());
        result
    }
}

fn assistant_enforcer(
    tokenizer: &Tokenizer,
    vocab_size: u32,
    eos: Option<TokenId>,
    names: &str,
) -> Result<AssistantCallEnforcer, &'static str> {
    let names: Vec<Vec<u8>> = names
        .split(',')
        .map(|name| name.trim().as_bytes().to_vec())
        .filter(|name| !name.is_empty())
        .collect();
    if names.is_empty()
        || names.iter().any(|name| {
            !name
                .iter()
                .all(|b| (0x20..=0x7e).contains(b) && *b != b'"' && *b != b'\\')
        })
    {
        return Err("tool names must be nonempty printable ASCII without '\"' or '\\'");
    }
    let vocab = (0..vocab_size)
        .map(|id| {
            tokenizer
                .token_bytes(id)
                .map(<[u8]>::to_vec)
                .unwrap_or_default()
        })
        .collect();
    Ok(AssistantCallEnforcer::new(
        vocab,
        eos.unwrap_or(vocab_size),
        names,
    ))
}

impl WebDemo {
    async fn constrained_prefix(
        &mut self,
        system: &str,
        system_ids: &[TokenId],
        rest_ids: &[TokenId],
        enforcer: &mut AssistantCallEnforcer,
        measurement: &mut Measurement,
    ) -> Result<SequencePrefix<WgpuBackend>, JsValue> {
        let executor = self.session.executor_mut().map_err(js_error)?;
        let prefix = if system_ids.is_empty() {
            let mut prefill = executor
                .prefill_masked(TokenChunk::all(rest_ids), enforcer.allowed())
                .map_err(js_error)?;
            pump(&mut prefill).await?
        } else {
            let base = match &self.tool_prefix {
                Some((cached_system, prefix)) if *cached_system == system => prefix.clone(),
                _ => {
                    let mut prefill = executor
                        .prefill(TokenChunk::all(system_ids))
                        .map_err(js_error)?;
                    let base = pump(&mut prefill).await?;
                    self.tool_prefix = Some((system.to_owned(), base.clone()));
                    measurement.cache_rebuilds += 1;
                    base
                }
            };
            measurement.cache_reused += base.logical_length();
            let mut append = executor
                .append_known_masked(&base, TokenChunk::all(rest_ids), enforcer.allowed())
                .map_err(js_error)?;
            pump(&mut append).await?
        };
        Ok(prefix)
    }
}

#[cfg(test)]
mod tests {
    use super::assistant_enforcer;
    use minifield_engine_api::DecodeConstraint;
    use minifield_text_tokenizer::{Tokenizer, TokenizerLimits};
    use serde_json::json;

    #[test]
    fn tool_mask_reserves_only_the_declared_eos_in_the_admitted_head()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut asset: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../crates/text-generation/tests/compact_tokenizer.json"
        ))?;
        asset["added_tokens"][1]["content"] = json!("{");
        asset["model"]["vocab"]["{"] = json!(7);
        asset["model"]["vocab"]["{\""] = json!(8);
        let tokenizer =
            Tokenizer::from_json_bytes(&serde_json::to_vec(&asset)?, TokenizerLimits::default())?;

        let mut no_stop = assistant_enforcer(&tokenizer, 65, None, "example")?;
        assert_eq!(no_stop.allowed().as_ref(), &[(1 << 7) | (1 << 8), 0]);
        let mut with_stop = assistant_enforcer(&tokenizer, 9, Some(8), "example")?;
        assert_eq!(with_stop.allowed().as_ref(), &[1 << 7]);
        Ok(())
    }
}
