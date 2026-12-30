//! Closed JSON object shapes and the lossless conversion to and from session types.

use super::{
    Device, Fault, LoadSource, MAX_PAYLOAD, MAX_TOKENS, Op, Placement, Priority, SCORE_BYTES,
    Version,
};
use minifield_engine_api::EncoderSegments;
use minifield_executor_core::{
    EncoderInput, KvPrecision, PointerAnswer, PointerOutput, PointerQuestion, PointerQuestionKind,
    session::{GenerateParams, InputChunk, OutputChunk, OutputKind, Sampling},
};
use serde::{
    Deserialize, Deserializer, Serialize,
    de::{
        DeserializeOwned, IgnoredAny, MapAccess, SeqAccess, Visitor, value::MapAccessDeserializer,
    },
};
use std::{
    collections::BTreeSet,
    fmt,
    marker::PhantomData,
    num::{NonZeroU32, NonZeroU64},
    path::PathBuf,
};

// Derived struct deserializers also accept positional arrays. Require a map
// wherever the protocol specifies an object, including inside lists.
struct Object<T>(T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Object<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Fields<T>(PhantomData<T>);
        impl<'de, T: Deserialize<'de>> Visitor<'de> for Fields<T> {
            type Value = Object<T>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object")
            }

            fn visit_map<M: MapAccess<'de>>(self, map: M) -> Result<Self::Value, M::Error> {
                T::deserialize(MapAccessDeserializer::new(map)).map(Object)
            }
        }
        d.deserialize_map(Fields(PhantomData))
    }
}

fn object<T: DeserializeOwned>(body: &[u8]) -> Result<T, Fault> {
    serde_json::from_slice::<Object<T>>(body)
        .map(|v| v.0)
        .map_err(|_| Fault::InvalidRequest)
}

// Optional means omitted, not null.
fn present<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<Option<T>, D::Error> {
    T::deserialize(d).map(Some)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Empty {}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Load {
    model_id: String,
    path: String,
    device: String,
    #[serde(default, deserialize_with = "present")]
    continuation_device: Option<String>,
    #[serde(default, deserialize_with = "present")]
    max_tokens: Option<NonZeroU64>,
    #[serde(default, deserialize_with = "present")]
    companion: Option<String>,
    #[serde(default, deserialize_with = "present")]
    companion_config: Option<String>,
    #[serde(default, deserialize_with = "present")]
    repack_int8: Option<bool>,
    #[serde(default, deserialize_with = "present")]
    kv_precision: Option<String>,
    #[serde(default, deserialize_with = "present")]
    free_vram_reserve_bytes: Option<u64>,
}

fn source_path(path: String) -> Result<PathBuf, Fault> {
    if path.is_empty() || path.contains('\0') {
        Err(Fault::InvalidRequest)
    } else {
        Ok(path.into())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Unload {
    model_id: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Open {
    model_id: String,
    limits: Object<Limits>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Limits {
    #[serde(default, deserialize_with = "present")]
    max_tokens: Option<NonZeroU64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Restore {
    snapshot_id: NonZeroU64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fork {
    #[serde(default, deserialize_with = "present")]
    snapshot_id: Option<NonZeroU64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cancel {
    request_id: NonZeroU64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Credit {
    grants: Vec<Object<Grant>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Grant {
    request_id: NonZeroU64,
    credits: NonZeroU32,
}

fn identifier(id: String) -> Result<String, Fault> {
    if id.is_empty() {
        Err(Fault::InvalidRequest)
    } else {
        Ok(id)
    }
}

impl Load {
    fn into_op(self, version: Version) -> Result<Op, Fault> {
        if self.companion_config.is_some() && self.companion.is_none() {
            return Err(Fault::InvalidRequest);
        }
        let device = self.device.parse()?;
        let kv_precision = match self.kv_precision.as_deref() {
            None => None,
            Some("f32") => Some(KvPrecision::F32),
            Some("int8_g64") => Some(KvPrecision::Int8G64),
            Some(_) => return Err(Fault::InvalidRequest),
        };
        let placement = match (self.continuation_device, self.max_tokens) {
            (None, None) => {
                if self.free_vram_reserve_bytes.is_some()
                    && !matches!(
                        (device, kv_precision),
                        (Device::Cuda(_), Some(KvPrecision::Int8G64))
                    )
                {
                    return Err(Fault::InvalidRequest);
                }
                None
            }
            (Some(next), Some(limit)) if version == Version::V2 => {
                let continuation_device = next.parse()?;
                if !matches!(
                    (device, continuation_device),
                    (Device::Cuda(_), Device::Cuda(_))
                ) || device == continuation_device
                    || limit.get() > MAX_TOKENS
                    || self.companion.is_some()
                    || self.repack_int8.is_some()
                    || kv_precision == Some(KvPrecision::Int8G64)
                {
                    return Err(Fault::InvalidRequest);
                }
                Some(Placement {
                    continuation_device,
                    max_tokens: limit.get(),
                })
            }
            _ => return Err(Fault::InvalidRequest),
        };
        Ok(Op::Load {
            model_id: identifier(self.model_id)?,
            source: LoadSource {
                path: source_path(self.path)?,
                companion: self.companion.map(source_path).transpose()?,
                companion_config: self.companion_config.map(source_path).transpose()?,
                repack_int8: self.repack_int8,
                kv_precision,
                free_vram_reserve_bytes: self.free_vram_reserve_bytes,
                placement,
            },
            device,
        })
    }
}

pub(super) fn decode(version: Version, op: u8, body: &[u8]) -> Result<Op, Fault> {
    match op {
        1 => object::<Load>(body)?.into_op(version),
        2 => Ok(Op::Unload {
            model_id: identifier(object::<Unload>(body)?.model_id)?,
        }),
        3 => object::<Empty>(body).map(|_| Op::Inspect),
        4 => {
            let open: Open = object(body)?;
            Ok(Op::Open {
                model_id: identifier(open.model_id)?,
                max_tokens: open.limits.0.max_tokens.map(NonZeroU64::get),
            })
        }
        5 => {
            // Externally tagged: the object must have exactly one variant key.
            let prefill: Prefill =
                serde_json::from_slice(body).map_err(|_| Fault::InvalidRequest)?;
            prefill.into_input(version).map(Op::Prefill)
        }
        6 => object::<Generate>(body)?.into_op(version),
        7 => object::<Empty>(body).map(|_| Op::Snapshot),
        8 => Ok(Op::Restore {
            snapshot_id: object::<Restore>(body)?.snapshot_id.get(),
        }),
        9 => Ok(Op::Cancel {
            request_id: object::<Cancel>(body)?.request_id.get(),
        }),
        10 => object::<Empty>(body).map(|_| Op::Close),
        11 => {
            let Credit { grants } = object(body)?;
            if grants.is_empty() {
                return Err(Fault::InvalidRequest);
            }
            let mut seen = BTreeSet::new();
            let grants = grants
                .into_iter()
                .map(|Object(g)| {
                    if !seen.insert(g.request_id) {
                        return Err(Fault::InvalidRequest);
                    }
                    Ok((g.request_id.get(), g.credits.get()))
                })
                .collect::<Result<_, _>>()?;
            Ok(Op::Credit { grants })
        }
        12 => Ok(Op::Fork {
            snapshot_id: object::<Fork>(body)?.snapshot_id.map(NonZeroU64::get),
        }),
        _ => Err(Fault::Unsupported),
    }
}

// In particular, millions of tiny arrays must not be materialized before
// discovering that their row count cannot fit any session on this host.
struct Batch<T, const LIMIT: u64 = MAX_TOKENS>(Result<Vec<T>, Fault>);

impl<'de, T: Deserialize<'de>, const LIMIT: u64> Deserialize<'de> for Batch<T, LIMIT> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Items<T, const N: u64>(PhantomData<T>);
        impl<'de, T: Deserialize<'de>, const N: u64> Visitor<'de> for Items<T, N> {
            type Value = Batch<T, N>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a bounded array")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut items = Vec::new();
                while let Some(item) = seq.next_element()? {
                    if items.len() as u64 >= N || items.try_reserve(1).is_err() {
                        while seq.next_element::<IgnoredAny>()?.is_some() {}
                        return Ok(Batch(Err(Fault::ResourceLimit)));
                    }
                    items.push(item);
                }
                Ok(Batch(Ok(items)))
            }
        }
        d.deserialize_seq(Items::<T, LIMIT>(PhantomData))
    }
}

type MelFrames = Batch<Vec<f32>, 1_048_576>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MelBlock {
    frames: MelFrames,
    trim_left: u64,
    trim_right: u64,
    position: u64,
    reset: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ConditionedTokens {
    tokens: Batch<u32>,
    indices: Batch<u32>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Prefill {
    Tokens(Batch<u32>),
    ConditionedTokens(Object<ConditionedTokens>),
    Embeddings(Batch<Vec<f32>>),
    Mel(MelFrames),
    MelBlock(Object<MelBlock>),
    Codes(Batch<Vec<u32>>),
    Pointers(Object<PointerInput>),
}

fn rectangular<T>(rows: &[Vec<T>]) -> bool {
    rows.first()
        .is_some_and(|first| !first.is_empty() && rows.iter().all(|r| r.len() == first.len()))
}

fn features(rows: Vec<Vec<f32>>) -> Result<Vec<Vec<f32>>, Fault> {
    if !rectangular(&rows) || rows.iter().flatten().any(|v| !v.is_finite()) {
        return Err(Fault::InvalidRequest);
    }
    Ok(rows)
}

impl Prefill {
    fn into_input(self, version: Version) -> Result<InputChunk, Fault> {
        match self {
            Self::Tokens(Batch(tokens)) => {
                let tokens = tokens?;
                if tokens.is_empty() {
                    return Err(Fault::InvalidRequest);
                }
                Ok(InputChunk::Tokens(tokens))
            }
            Self::ConditionedTokens(Object(input)) => {
                if version != Version::V2 {
                    return Err(Fault::InvalidRequest);
                }
                let tokens = input.tokens.0?;
                let indices = input.indices.0?;
                if tokens.is_empty()
                    || indices
                        .last()
                        .is_some_and(|&i| u64::from(i) >= tokens.len() as u64)
                    || indices.windows(2).any(|pair| pair[0] >= pair[1])
                {
                    return Err(Fault::InvalidRequest);
                }
                Ok(InputChunk::ConditionedTokens { tokens, indices })
            }
            Self::Embeddings(Batch(rows)) => features(rows?).map(InputChunk::Embeddings),
            Self::Mel(Batch(rows)) => features(rows?).map(InputChunk::Mel),
            Self::MelBlock(Object(block)) => {
                if version != Version::V2
                    || (block.reset && block.position != 0)
                    || block.trim_left.checked_add(block.trim_right).is_none()
                {
                    return Err(Fault::InvalidRequest);
                }
                Ok(InputChunk::MelBlock {
                    frames: features(block.frames.0?)?,
                    trim_left: block.trim_left,
                    trim_right: block.trim_right,
                    position: block.position,
                    reset: block.reset,
                })
            }
            Self::Codes(Batch(rows)) => {
                let rows = rows?;
                if !rectangular(&rows) {
                    return Err(Fault::InvalidRequest);
                }
                Ok(InputChunk::Codes(rows))
            }
            Self::Pointers(Object(p)) => p.into_input().map(InputChunk::Pointer),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PointerInput {
    token_ids: Batch<u32>,
    #[serde(default, deserialize_with = "present")]
    segments: Option<Batch<u32>>,
    questions: Batch<Object<Question>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Question {
    query_index: u32,
    option_indices: Vec<u32>,
    kind: Object<Kind>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum Kind {
    Choice {},
    Ordinal {},
    Binary {
        positive_option: usize,
    },
    Extract {
        absent_index: u32,
        source_start: u32,
        selectable: Vec<bool>,
        presence_threshold: f64,
    },
}

impl PointerInput {
    fn into_input(self) -> Result<EncoderInput, Fault> {
        let token_ids = self.token_ids.0?;
        let questions = self.questions.0?;
        if token_ids.is_empty() || questions.is_empty() {
            return Err(Fault::InvalidRequest);
        }
        check_pointer_size(token_ids.len(), &questions)?;
        let segments = if let Some(Batch(ids)) = self.segments {
            let ids = ids?;
            if ids.len() != token_ids.len() {
                return Err(Fault::InvalidRequest);
            }
            EncoderSegments::new(ids)?
        } else {
            EncoderSegments::single(token_ids.len())?
        };
        let questions = questions
            .into_iter()
            .map(|Object(q)| q.normalize(segments.ids()))
            .collect::<Result<_, _>>()?;
        Ok(EncoderInput {
            token_ids,
            segments,
            questions,
        })
    }
}

// Two f32 planes, one answer per query, at most one f64 probability
// (24 bytes + separator) per option. 96 covers the longest answer envelope,
// including its scalar or span, and the outer keys and lists separately.
fn check_pointer_size(tokens: usize, questions: &[Object<Question>]) -> Result<(), Fault> {
    const ENVELOPE: usize = 96;
    let scores = tokens
        .checked_mul(2 * SCORE_BYTES)
        .ok_or(Fault::ResourceLimit)?;
    let mut remaining = MAX_PAYLOAD - ENVELOPE;
    for Object(question) in questions {
        let count = if matches!(question.kind.0, Kind::Extract { .. }) {
            0
        } else {
            question.option_indices.len()
        };
        remaining = remaining
            .checked_sub(scores)
            .and_then(|n| n.checked_sub(ENVELOPE))
            .and_then(|n| n.checked_sub(count.checked_mul(25)?))
            .ok_or(Fault::ResourceLimit)?;
    }
    Ok(())
}

impl Question {
    fn normalize(self, ids: &[u32]) -> Result<PointerQuestion, Fault> {
        let index = |i: u32| usize::try_from(i).map_err(|_| Fault::InvalidRequest);
        let segment = ids
            .get(index(self.query_index)?)
            .filter(|&&s| s != 0)
            .ok_or(Fault::InvalidRequest)?;
        let mut seen = BTreeSet::new();
        if self.option_indices.len() > ids.len() {
            return Err(Fault::InvalidRequest);
        }
        for &i in &self.option_indices {
            if ids.get(index(i)?) != Some(segment) || !seen.insert(i) {
                return Err(Fault::InvalidRequest);
            }
        }
        let kind = match self.kind.0 {
            Kind::Extract {
                absent_index,
                source_start,
                selectable,
                presence_threshold,
            } => {
                let source = index(source_start)?;
                let absent = index(absent_index)?;
                let end = source
                    .checked_add(selectable.len())
                    .ok_or(Fault::InvalidRequest)?;
                let region = ids.get(source..end).ok_or(Fault::InvalidRequest)?;
                if !(0.0..=1.0).contains(&presence_threshold)
                    || ids.get(absent) != Some(segment)
                    || region
                        .iter()
                        .zip(&selectable)
                        .enumerate()
                        .any(|(i, (id, &yes))| yes && (id != segment || source + i == absent))
                {
                    return Err(Fault::InvalidRequest);
                }
                PointerQuestionKind::Extract {
                    absent_index,
                    source_start,
                    selectable,
                    presence_threshold,
                }
            }
            _ if self.option_indices.is_empty() => return Err(Fault::InvalidRequest),
            Kind::Choice {} => PointerQuestionKind::Choice,
            Kind::Ordinal {} => PointerQuestionKind::Ordinal,
            Kind::Binary { positive_option } => {
                if self.option_indices.len() != 2 || positive_option >= 2 {
                    return Err(Fault::InvalidRequest);
                }
                PointerQuestionKind::Binary { positive_option }
            }
        };
        Ok(PointerQuestion {
            query_index: self.query_index,
            option_indices: self.option_indices,
            kind,
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Generate {
    output: String,
    priority: String,
    credits: u32,
    #[serde(default, deserialize_with = "present")]
    max_steps: Option<u64>,
    #[serde(default, deserialize_with = "present")]
    min_steps: Option<u32>,
    #[serde(default, deserialize_with = "present")]
    seed: Option<u64>,
    #[serde(default, deserialize_with = "present")]
    sampling: Option<Object<Distribution>>,
    #[serde(default, deserialize_with = "present")]
    finish: Option<bool>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Distribution {
    #[serde(default)]
    temperature: f32,
    #[serde(default)]
    top_k: usize,
    #[serde(default = "default_penalty")]
    rep_penalty: f32,
    #[serde(default)]
    rep_window: usize,
    #[serde(default, deserialize_with = "present")]
    seed: Option<u64>,
}

fn default_penalty() -> f32 {
    Sampling::default().rep_penalty
}

impl Generate {
    fn into_op(self, version: Version) -> Result<Op, Fault> {
        let priority = match self.priority.as_str() {
            "Live" => Priority::Live,
            "Speculative" => Priority::Speculative,
            "Warmup" => Priority::Warmup,
            _ => return Err(Fault::InvalidRequest),
        };
        let credits = self.credits;
        let params = if self.output == "conditioned_pcm" && version == Version::V2 {
            self.conditioned_pcm()?
        } else {
            self.standard(version)?
        };
        Ok(Op::Generate {
            params,
            priority,
            credits,
        })
    }

    fn conditioned_pcm(&self) -> Result<GenerateParams, Fault> {
        let (Some(max), Some(min_steps), Some(seed), Some(finish)) =
            (self.max_steps, self.min_steps, self.seed, self.finish)
        else {
            return Err(Fault::InvalidRequest);
        };
        if self.sampling.is_some()
            || u32::try_from(max).is_err()
            || (max == 0 && !finish)
            || (min_steps != 0 && (finish || u64::from(min_steps) != max))
        {
            return Err(Fault::InvalidRequest);
        }
        Ok(GenerateParams {
            output: OutputKind::ConditionedPcm { min_steps },
            max_steps: Some(max),
            sampling: Sampling {
                seed: Some(seed),
                ..Sampling::default()
            },
            advance: true,
            finish,
        })
    }

    fn standard(self, version: Version) -> Result<GenerateParams, Fault> {
        let max_steps = self.max_steps;
        if max_steps == Some(0) || self.min_steps.is_some() || self.seed.is_some() {
            return Err(Fault::InvalidRequest);
        }
        let advance = max_steps.is_some();
        let output = match self.output.as_str() {
            "tokens" if advance => OutputKind::Tokens,
            "logits" if advance || version == Version::V2 => OutputKind::Logits,
            "codes" if advance => OutputKind::Codes,
            "classes" if !advance => OutputKind::Classes,
            "pointers" if !advance => OutputKind::Pointers,
            "pcm" => OutputKind::Pcm,
            _ => return Err(Fault::InvalidRequest),
        };
        if (self.finish.is_some() && output != OutputKind::Pcm)
            || (!advance && self.sampling.is_some())
        {
            return Err(Fault::InvalidRequest);
        }
        let sampling = if let Some(Object(Distribution {
            temperature,
            top_k,
            rep_penalty,
            rep_window,
            seed,
        })) = self.sampling
        {
            if !temperature.is_finite()
                || temperature < 0.0
                || !rep_penalty.is_finite()
                || rep_penalty <= 0.0
            {
                return Err(Fault::InvalidRequest);
            }
            Sampling {
                temperature,
                top_k,
                rep_penalty,
                rep_window,
                seed,
            }
        } else {
            Sampling::default()
        };
        // The session API bounds even a nonadvancing score read to one row.
        let max_steps = if output == OutputKind::Logits && !advance {
            Some(1)
        } else {
            max_steps
        };
        Ok(GenerateParams {
            output,
            max_steps,
            sampling,
            advance,
            finish: self.finish.unwrap_or(false),
        })
    }
}

#[derive(Serialize)]
#[serde(untagged)]
pub(super) enum Chunk {
    Token { token: u32 },
    Logits { logits: Vec<f32> },
    Classes { classes: Vec<f32> },
    Pointers { pointers: Pointers },
    Codes { codes: Vec<u32> },
    Pcm { pcm: Vec<i16>, sample_rate: u32 },
}

#[derive(Serialize)]
pub(super) struct Pointers {
    start: Vec<f32>,
    end: Vec<f32>,
    answers: Vec<Answer>,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Answer {
    Choice {
        index: usize,
        probabilities: Vec<f64>,
    },
    Ordinal {
        value: f64,
        probabilities: Vec<f64>,
    },
    Binary {
        probability: f64,
        probabilities: Vec<f64>,
    },
    Extract {
        span: Option<[u32; 2]>,
        presence: f64,
    },
}

impl TryFrom<PointerAnswer> for Answer {
    type Error = Fault;

    fn try_from(answer: PointerAnswer) -> Result<Self, Fault> {
        let finite = |v: &[f64]| v.iter().all(|n| n.is_finite());
        match answer {
            PointerAnswer::Choice {
                index,
                probabilities,
            } if finite(&probabilities) => Ok(Self::Choice {
                index,
                probabilities,
            }),
            PointerAnswer::Ordinal {
                value,
                probabilities,
            } if value.is_finite() && finite(&probabilities) => Ok(Self::Ordinal {
                value,
                probabilities,
            }),
            PointerAnswer::Binary {
                probability,
                probabilities,
            } if probability.is_finite() && finite(&probabilities) => Ok(Self::Binary {
                probability,
                probabilities,
            }),
            PointerAnswer::Span { span, presence } if presence.is_finite() => {
                Ok(Self::Extract { span, presence })
            }
            _ => Err(Fault::BackendFailure),
        }
    }
}

impl TryFrom<OutputChunk> for Chunk {
    type Error = Fault;

    fn try_from(output: OutputChunk) -> Result<Self, Fault> {
        let finite = |v: &[f32]| v.iter().all(|n| n.is_finite());
        match output {
            OutputChunk::Token(token) => Ok(Self::Token { token }),
            OutputChunk::Logits(logits) if finite(&logits) => Ok(Self::Logits { logits }),
            OutputChunk::Classes(classes) if finite(&classes) => Ok(Self::Classes { classes }),
            OutputChunk::Pointers(PointerOutput {
                start,
                end,
                answers,
                ..
            }) if finite(&start) && finite(&end) => {
                let answers = answers
                    .into_iter()
                    .map(Answer::try_from)
                    .collect::<Result<_, _>>()?;
                Ok(Self::Pointers {
                    pointers: Pointers {
                        start,
                        end,
                        answers,
                    },
                })
            }
            OutputChunk::Codes(codes) => Ok(Self::Codes { codes }),
            OutputChunk::Pcm { pcm, sample_rate } => Ok(Self::Pcm { pcm, sample_rate }),
            _ => Err(Fault::BackendFailure),
        }
    }
}
