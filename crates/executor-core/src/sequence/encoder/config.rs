use crate::sequence::{
    SequenceModelConfig,
    config::{parse_sequence_object, standalone_object},
};
use minifield_engine_api::{ExecutorError, Result};
use serde_json::{Map, Value};

/// Backbone geometry and the shared width of the four pointer projections.
#[derive(Clone, Debug, PartialEq)]
pub struct EncoderConfig {
    pub backbone: SequenceModelConfig,
    pub pointer_width: u32,
}

/// Parse a complete-sequence token encoder with a joint pointer head.
pub fn parse_encoder_config(bytes: &[u8]) -> Result<EncoderConfig> {
    parse_encoder_object(&standalone_object(bytes)?)
}

pub(crate) fn parse_encoder_object(object: &Map<String, Value>) -> Result<EncoderConfig> {
    let pointer_width = parse_pointer_width(object)?;
    let backbone = parse_sequence_object(object)?;
    if backbone.vocab_size == 0 {
        return Err(ExecutorError::InvalidArgument(
            "pointer encoder requires token embeddings",
        ));
    }
    Ok(EncoderConfig {
        backbone,
        pointer_width,
    })
}

pub(crate) fn parse_pointer_width(object: &Map<String, Value>) -> Result<u32> {
    if object.get("use_cache").and_then(Value::as_bool) != Some(false) {
        return Err(ExecutorError::Unsupported(
            "bidirectional encoder must disable causal cache",
        ));
    }
    let pointer = object
        .get("pointer_head")
        .and_then(Value::as_object)
        .ok_or(ExecutorError::InvalidArgument(
            "pointer_head must be an object",
        ))?;
    if pointer.get("format").and_then(Value::as_str) != Some("minifield.joint-pointer/1") {
        return Err(ExecutorError::Unsupported(
            "encoder pointer metadata format is unsupported",
        ));
    }
    pointer
        .get("projection_dim")
        .and_then(Value::as_u64)
        .and_then(|width| u32::try_from(width).ok())
        .filter(|width| (1..=4096).contains(width))
        .ok_or(ExecutorError::InvalidArgument(
            "encoder pointer width must be in 1..=4096",
        ))
}
