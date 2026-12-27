//! A sidecar fills missing media settings only. Stream the small, closed object
//! grammar so repeated parent keys cannot silently discard earlier declarations.

use std::{collections::BTreeSet, fmt};

use minifield_engine_api::ExecutorError;
use serde::de::{DeserializeSeed, Deserializer, Error, MapAccess, SeqAccess, Visitor};
use serde_json::Value;

use super::{Gguf, LoaderLimits};

pub(super) fn merge(
    index: &mut Gguf,
    bytes: &[u8],
    limits: LoaderLimits,
) -> Result<(), ExecutorError> {
    if limits.config_size(bytes.len())? > limits.max_header_bytes.min(1 << 20) {
        return Err(ExecutorError::ResourceLimit(
            "GGUF companion configuration too large",
        ));
    }
    let mut json = serde_json::Deserializer::from_slice(bytes);
    Fields {
        index,
        prefix: "",
        limits,
    }
    .deserialize(&mut json)
    .and_then(|()| json.end())
    .map_err(|_| {
        ExecutorError::InvalidArgument("invalid or conflicting GGUF companion configuration")
    })
}

struct Fields<'a> {
    index: &'a mut Gguf,
    prefix: &'a str,
    limits: LoaderLimits,
}

impl<'de> DeserializeSeed<'de> for Fields<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, json: D) -> Result<(), D::Error> {
        json.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for Fields<'_> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a media configuration object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let mut seen = BTreeSet::new();
        let scope = self
            .prefix
            .split_once('.')
            .map_or(self.prefix, |(_, rest)| rest);
        while let Some(key) = map.next_key::<String>()? {
            let path = if self.prefix.is_empty() {
                key.clone()
            } else {
                format!("{}.{key}", self.prefix)
            };
            let field = key.as_str();
            let value = match (scope, field) {
                ("", "audio" | "predictor" | "codec")
                | ("audio", "projector" | "sequence")
                | ("predictor" | "codec", "sequence")
                | ("sequence", "attention" | "rope") => {
                    map.next_value_seed(Fields {
                        index: self.index,
                        prefix: &path,
                        limits: self.limits,
                    })?;
                    None
                }
                ("audio", "mel_bins")
                | ("predictor", "eos_code")
                | ("codec", "n_fft" | "frame_stack" | "hop_length" | "sample_rate")
                | ("sequence.attention", "sliding_window")
                | ("sequence.rope", "dimension_count" | "dimension_count_swa") => {
                    Some(Value::from(map.next_value::<u32>()?))
                }
                ("sequence", "context_length") => Some(Value::from(map.next_value::<u64>()?)),
                ("sequence", "use_cache") | ("sequence.attention", "sliding") => {
                    Some(Value::from(map.next_value::<bool>()?))
                }
                ("projector", "norm_eps")
                | ("sequence", "norm_eps" | "block_norm_eps")
                | ("sequence.rope", "freq_base" | "freq_base_swa") => {
                    Some(Value::from(map.next_value::<f64>()?))
                }
                ("codec", "spectrum") => Some(Value::from(map.next_value::<String>()?)),
                ("predictor", "reveal_schedule")
                | ("sequence.attention", "sliding_window_pattern") => {
                    Some(map.next_value_seed(Counts {
                        pattern: field == "sliding_window_pattern",
                        limits: self.limits,
                    })?)
                }
                _ => return Err(A::Error::custom("unknown media field")),
            };
            if !seen.insert(key) {
                return Err(A::Error::custom("duplicate media field"));
            }
            if let Some(value) = value {
                self.index
                    .insert_media_metadata(path, value)
                    .map_err(A::Error::custom)?;
            }
        }
        Ok(())
    }
}

struct Counts {
    pattern: bool,
    limits: LoaderLimits,
}

impl<'de> DeserializeSeed<'de> for Counts {
    type Value = Value;

    fn deserialize<D: Deserializer<'de>>(self, json: D) -> Result<Value, D::Error> {
        if self.pattern {
            json.deserialize_any(self)
        } else {
            json.deserialize_seq(self)
        }
    }
}

impl<'de> Visitor<'de> for Counts {
    type Value = Value;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a bounded array of counts or a sliding pattern")
    }

    fn visit_u64<E: Error>(self, period: u64) -> Result<Value, E> {
        Ok(Value::from(period))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let mut values = Vec::new();
        while let Some(value) = seq.next_element::<Value>()? {
            if values.len() >= self.limits.max_tensors
                || values.len() as u64
                    >= self.limits.max_retained_host_bytes / size_of::<Value>() as u64
                || !(value.is_u64() || (self.pattern && value.is_boolean()))
            {
                return Err(A::Error::custom("invalid media array"));
            }
            values.push(value);
        }
        Ok(Value::Array(values))
    }
}
