//! Validate a complete numeric request before opening devices, then check its
//! model-dependent bounds before committing even the first prefill.

use minifield_engine_api::EncoderOps;
use minifield_executor_core::session::{InputChunk, ResidentModel};
use minifield_runtime_telemetry::Measurement;
use serde::{
    Deserialize, Deserializer,
    de::{MapAccess, Visitor, value::MapAccessDeserializer},
};

use crate::{Backend, CliError, CliOptions, InputKind, OutputFormat};

pub(super) enum Request {
    Raw(Vec<u8>),
    Numeric(NumericRequest),
    Media(Media),
}

pub(super) enum Media {
    Mel(Vec<Vec<f32>>, Option<Vec<u32>>),
    Codes(Vec<Vec<u32>>),
}

impl Media {
    pub(super) fn decode(kind: InputKind, bytes: &[u8]) -> Result<Self, CliError> {
        match kind {
            InputKind::Mel => Ok(Self::Mel(serde_json::from_slice(bytes)?, None)),
            InputKind::MelTokens => {
                let (frames, ids): (Vec<Vec<f32>>, Vec<u32>) = serde_json::from_slice(bytes)?;
                if ids.is_empty() {
                    return Err(CliError::Prediction("empty decoder prompt"));
                }
                Ok(Self::Mel(frames, Some(ids)))
            }
            InputKind::Codes => Ok(Self::Codes(serde_json::from_slice(bytes)?)),
            _ => Err(CliError::Prediction("expected mel or code frames")),
        }
    }

    fn check(&self, options: &CliOptions) -> Result<(), CliError> {
        match self {
            Self::Mel(frames, suffix) => {
                check_rows(frames, &mut None)?;
                // Even the shortest valid segment consumes one root row.
                check_context(1, suffix.as_deref(), options)?;
            }
            Self::Codes(rows) => {
                if rows.first().is_none_or(Vec::is_empty)
                    || rows.iter().any(|row| row.len() != rows[0].len())
                {
                    return Err(CliError::Prediction("invalid code frames"));
                }
            }
        }
        Ok(())
    }

    pub(super) fn prepare<B: EncoderOps>(
        self,
        model: &ResidentModel<B>,
        options: &CliOptions,
        measurement: &mut Measurement,
    ) -> Result<(InputChunk, Option<Vec<u32>>), CliError> {
        match self {
            Self::Mel(frames, suffix) => {
                if matches!(options.backend, Backend::CudaPair(_)) {
                    let bands = u32::try_from(frames[0].len())
                        .map_err(|_| CliError::Limit("feature width exceeds u32".into()))?;
                    let rows = model.mel_rows(frames.len() as u64, bands)?;
                    check_context(rows, suffix.as_deref(), options)?;
                }
                measurement.input_tokens = suffix.as_ref().map(Vec::len);
                Ok((InputChunk::Mel(frames), suffix))
            }
            Self::Codes(rows) => Ok((InputChunk::Codes(rows), None)),
        }
    }
}

fn check_context(rows: u64, suffix: Option<&[u32]>, options: &CliOptions) -> Result<(), CliError> {
    rows.checked_add(suffix.map_or(0, <[u32]>::len) as u64)
        .and_then(|n| n.checked_add(generated_rows(options) as u64))
        .filter(|&n| n <= options.max_context_tokens as u64)
        .ok_or_else(|| CliError::Limit("request exceeds context limit".into()))?;
    Ok(())
}

fn generated_rows(options: &CliOptions) -> usize {
    if options.mode() == minifield_runtime_telemetry::Mode::Autoregressive {
        options.max_output_tokens
    } else {
        0
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Chunk {
    Tokens(Vec<u32>),
    Embeddings(Vec<Vec<f32>>),
    MelBlock(#[serde(deserialize_with = "object")] MelBlock),
    ConditionedTokens(#[serde(deserialize_with = "object")] ConditionedTokens),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MelBlock {
    frames: Vec<Vec<f32>>,
    trim_left: u64,
    trim_right: u64,
    position: u64,
    reset: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ConditionedTokens {
    tokens: Vec<u32>,
    indices: Vec<u32>,
}

// Derived structs also accept positional arrays. Require a map before decoding fields.
fn object<'de, D: Deserializer<'de>, T: Deserialize<'de>>(input: D) -> Result<T, D::Error> {
    struct Object<T>(std::marker::PhantomData<T>);

    impl<'de, T: Deserialize<'de>> Visitor<'de> for Object<T> {
        type Value = T;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a numeric chunk object")
        }

        fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<T, A::Error> {
            T::deserialize(MapAccessDeserializer::new(map))
        }
    }

    input.deserialize_map(Object(std::marker::PhantomData))
}

impl From<Chunk> for InputChunk {
    fn from(chunk: Chunk) -> Self {
        match chunk {
            Chunk::Tokens(ids) => Self::Tokens(ids),
            Chunk::Embeddings(rows) => Self::Embeddings(rows),
            Chunk::MelBlock(block) => Self::MelBlock {
                frames: block.frames,
                trim_left: block.trim_left,
                trim_right: block.trim_right,
                position: block.position,
                reset: block.reset,
            },
            Chunk::ConditionedTokens(marked) => Self::ConditionedTokens {
                tokens: marked.tokens,
                indices: marked.indices,
            },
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
        let paired = matches!(options.backend, Backend::CudaPair(_));
        let (earlier, last) = match options.input {
            InputKind::Mel | InputKind::MelTokens | InputKind::Codes if paired => {
                let media = Media::decode(options.input, &bytes)?;
                media.check(options)?;
                return Ok(Self::Media(media));
            }
            InputKind::Tokens if paired => (Vec::new(), Chunk::Tokens(decode(&bytes)?)),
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
        let mut required = generated_rows(options);
        let mut width = None;
        let mut bands = None;
        let mut selected = false;
        for chunk in earlier.iter().chain([&last]) {
            let count = match chunk {
                Chunk::Tokens(ids) => ids.len(),
                Chunk::Embeddings(rows) => {
                    check_rows(rows, &mut width)?;
                    rows.len()
                }
                Chunk::ConditionedTokens(marked) => {
                    if !marked.indices.is_sorted_by(|a, b| a < b)
                        || marked
                            .indices
                            .last()
                            .is_some_and(|&i| i as usize >= marked.tokens.len())
                    {
                        return Err(CliError::Prediction("invalid conditioning indices"));
                    }
                    selected |= !marked.indices.is_empty();
                    marked.tokens.len()
                }
                Chunk::MelBlock(block) => {
                    if (bands.is_none() || block.reset) && block.position != 0 {
                        return Err(CliError::Prediction("invalid initial encoder position"));
                    }
                    check_rows(&block.frames, &mut bands)?;
                    // Each valid block contributes at least one pooled row.
                    1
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
        if options.input == InputKind::Chunks
            && matches!(options.output, OutputFormat::Pcm | OutputFormat::Wav)
            && !selected
        {
            return Err(CliError::Prediction("audio requires selected token rows"));
        }
        Ok(Self::Numeric(NumericRequest {
            earlier,
            last,
            required,
            width,
        }))
    }
}

fn check_rows(rows: &[Vec<f32>], width: &mut Option<usize>) -> Result<(), CliError> {
    if rows.is_empty()
        || rows.iter().any(|row| {
            row.is_empty()
                || row.len() != *width.get_or_insert(row.len())
                || !row.iter().all(|value| value.is_finite())
        })
    {
        return Err(CliError::Prediction("invalid numeric rows"));
    }
    Ok(())
}

impl NumericRequest {
    pub(super) fn admit<B: EncoderOps>(
        self,
        model: &ResidentModel<B>,
        measurement: &mut Measurement,
    ) -> Result<(impl Iterator<Item = InputChunk> + use<B>, InputChunk), CliError> {
        let capabilities = model.capabilities();
        let mut required = self.required as u64;
        if required > capabilities.max_tokens {
            return Err(CliError::Limit("request exceeds model capacity".into()));
        }
        if self
            .width
            .is_some_and(|w| w != model.config().hidden_size as usize)
        {
            return Err(CliError::Prediction("incompatible embedding rows"));
        }
        let mut encoder_end = 0;
        for chunk in self.earlier.iter().chain([&self.last]) {
            let (endpoint, tokens) = match chunk {
                Chunk::Tokens(ids) => ("tokens", Some(ids)),
                Chunk::ConditionedTokens(marked) => ("conditioned_tokens", Some(&marked.tokens)),
                Chunk::Embeddings(_) => ("embeddings", None),
                Chunk::MelBlock(block) => {
                    if !block.reset && block.position != encoder_end {
                        return Err(CliError::Prediction("unexpected encoder position"));
                    }
                    let bands = u32::try_from(block.frames[0].len())
                        .map_err(|_| CliError::Limit("feature width exceeds u32".into()))?;
                    let (end, rows) = model.mel_block_rows(
                        block.frames.len() as u64,
                        bands,
                        block.trim_left,
                        block.trim_right,
                        block.position,
                    )?;
                    encoder_end = end;
                    // Replace the one-row minimum charged at parse time.
                    required = (required - 1)
                        .checked_add(rows)
                        .filter(|&n| n <= capabilities.max_tokens)
                        .ok_or_else(|| CliError::Limit("request exceeds model capacity".into()))?;
                    ("mel_block", None)
                }
            };
            if !capabilities.inputs.contains(&endpoint) {
                return Err(CliError::Prediction("unsupported numeric input"));
            }
            if let Some(ids) = tokens {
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
