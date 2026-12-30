//! Validate a complete numeric request before opening devices, then check its
//! model-dependent bounds before committing even the first prefill.

use minifield_engine_api::EncoderOps;
use minifield_executor_core::session::{InputChunk, ResidentModel};
use minifield_runtime_telemetry::Measurement;

use crate::{Backend, CliError, CliOptions, InputKind, OutputFormat};

pub(super) enum Request {
    Raw(Vec<u8>),
    Numeric(NumericRequest),
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "lowercase")]
enum Chunk {
    Tokens(Vec<u32>),
    Embeddings(Vec<Vec<f32>>),
}

impl From<Chunk> for InputChunk {
    fn from(chunk: Chunk) -> Self {
        match chunk {
            Chunk::Tokens(ids) => Self::Tokens(ids),
            Chunk::Embeddings(rows) => Self::Embeddings(rows),
        }
    }
}

pub(super) struct NumericRequest {
    earlier: Vec<Chunk>,
    last: Chunk,
    required: usize,
    width: Option<usize>,
}

fn decode<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, CliError> {
    serde_json::from_slice(bytes).map_err(|_| CliError::Prediction("invalid numeric input"))
}

impl Request {
    pub(super) fn parse(options: &CliOptions, bytes: Vec<u8>) -> Result<Self, CliError> {
        let (earlier, last) = match options.input {
            InputKind::Tokens if matches!(options.backend, Backend::CudaPair(_)) => {
                (Vec::new(), Chunk::Tokens(decode(&bytes)?))
            }
            InputKind::Embeddings => (Vec::new(), Chunk::Embeddings(decode(&bytes)?)),
            InputKind::Chunks => {
                let mut chunks: Vec<Chunk> = decode(&bytes)?;
                let last = chunks
                    .pop()
                    .ok_or(CliError::Prediction("empty numeric chunk sequence"))?;
                (chunks, last)
            }
            _ => return Ok(Self::Raw(bytes)),
        };
        let mut required = if options.output == OutputFormat::Tokens {
            options.max_output_tokens
        } else {
            0
        };
        let mut width = None;
        for chunk in earlier.iter().chain([&last]) {
            let count = match chunk {
                Chunk::Tokens(ids) => ids.len(),
                Chunk::Embeddings(rows) => {
                    for row in rows {
                        if row.is_empty()
                            || row.len() != *width.get_or_insert(row.len())
                            || !row.iter().all(|value| value.is_finite())
                        {
                            return Err(CliError::Prediction("invalid embedding rows"));
                        }
                    }
                    rows.len()
                }
            };
            if count == 0 {
                return Err(CliError::Prediction("empty numeric prefill"));
            }
            required = required
                .checked_add(count)
                .filter(|&n| n <= options.max_context_tokens)
                .ok_or_else(|| CliError::Limit("request exceeds context limit".into()))?;
        }
        Ok(Self::Numeric(NumericRequest {
            earlier,
            last,
            required,
            width,
        }))
    }
}

impl NumericRequest {
    pub(super) fn admit<B: EncoderOps>(
        self,
        model: &ResidentModel<B>,
        measurement: &mut Measurement,
    ) -> Result<(impl Iterator<Item = InputChunk> + use<B>, InputChunk), CliError> {
        if self.required as u64 > model.capabilities().max_tokens {
            return Err(CliError::Limit("request exceeds model capacity".into()));
        }
        if self.width.is_some_and(|w| {
            w != model.config().hidden_size as usize
                || !model.capabilities().inputs.contains(&"embeddings")
        }) {
            return Err(CliError::Prediction("incompatible embedding rows"));
        }
        for chunk in self.earlier.iter().chain([&self.last]) {
            if let Chunk::Tokens(ids) = chunk {
                if ids.iter().any(|&id| id >= model.config().vocab_size) {
                    return Err(CliError::Prediction("token outside vocabulary"));
                }
                *measurement.input_tokens.get_or_insert(0) += ids.len();
            }
        }
        Ok((
            self.earlier.into_iter().map(InputChunk::from),
            self.last.into(),
        ))
    }
}
