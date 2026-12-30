//! A causal code sequence and its independently clocked feature and waveform stages.

use std::collections::HashMap;

use minifield_engine_api::{DType, ExecutorError, InferenceOps, OperationKind, Result};
use serde::Deserialize;
use serde_json::Value;

use super::{
    BundlePlan, Object, Planner, RootPlan, Source, cache_mode, check_context, exact_fields,
    integer, positive, required_object, role_limit, width_product, workspace,
};
use crate::{
    LayerKind, ModelWeightPlan, SequenceModelConfig, StorageDType, WeightFormat,
    sequence::config::{SYNTHESIS_COMPONENTS, parse_sequence_object},
};

mod demand;
mod flow;
mod harmonic;

pub(crate) use flow::FlowConfig;
pub(crate) use harmonic::HarmonicConfig;

pub(crate) struct SynthesisPlan {
    pub(crate) sequence: ModelWeightPlan,
    pub(crate) conditioning: Conditioning,
    pub(crate) sampling: CodeSampling,
    pub(crate) stream: StreamConfig,
    pub(crate) flow: FlowConfig,
    pub(crate) harmonic: HarmonicConfig,
    pub(crate) condition: ConditionConfig,
}

#[derive(Clone, Copy)]
pub(crate) struct Conditioning {
    pub(crate) input_width: u32,
    pub(crate) intermediate_size: u32,
    pub(crate) text_vocab_size: u32,
    pub(crate) audio_bos_token_id: u32,
    pub(crate) text_eos_token_id: u32,
    pub(crate) l2_epsilon: f32,
}

#[derive(Clone, Copy)]
pub(crate) struct CodeSampling {
    pub(crate) eos_token_id: u32,
    pub(crate) max_draws: u32,
    pub(crate) repetition_penalty: f32,
    pub(crate) repetition_window: u32,
    pub(crate) temperature: f32,
}

#[derive(Clone, Copy)]
pub(crate) struct StreamConfig {
    pub(crate) chunk_codes: u32,
    pub(crate) floor_frames: u32,
    pub(crate) notch_center_frames: u32,
    pub(crate) notch_half_samples: u32,
    pub(crate) pad_first_nonfinal: bool,
    pub(crate) prefix_codes: u32,
    pub(crate) silence_code: u32,
}

#[derive(Clone, Copy)]
pub(crate) struct ConditionConfig {
    pub(crate) bands: u32,
    pub(crate) flow_noise_frames: u32,
    pub(crate) harmonics: u32,
    pub(crate) prompt_codes: u32,
    pub(crate) prompt_frames: u32,
    pub(crate) source_noise_samples: u32,
    pub(crate) speaker_width: u32,
}

pub(super) fn declared(object: &Object) -> Result<bool> {
    if object.keys().any(|name| {
        name.split_once('.')
            .is_some_and(|(scope, _)| SYNTHESIS_COMPONENTS.contains(&scope))
    }) {
        return Err(ExecutorError::InvalidArgument(
            "synthesis declarations require nested objects",
        ));
    }
    Ok(SYNTHESIS_COMPONENTS
        .iter()
        .any(|&key| object.contains_key(key)))
}

fn choice(fields: &Object, name: &'static str, expected: &str) -> Result<()> {
    if fields.get(name).and_then(Value::as_str) != Some(expected) {
        return Err(ExecutorError::InvalidArgument(name));
    }
    Ok(())
}

fn scalar(fields: &Object, name: &'static str) -> Result<f32> {
    fields
        .get(name)
        .and_then(|value| f32::deserialize(value).ok())
        .filter(|value| value.is_finite())
        .ok_or(ExecutorError::InvalidArgument(name))
}

fn positive_scalar(fields: &Object, name: &'static str) -> Result<f32> {
    let value = scalar(fields, name)?;
    if value <= 0.0 {
        return Err(ExecutorError::InvalidArgument(name));
    }
    Ok(value)
}

fn affine(planner: &mut Planner<'_>, stem: &str, output: u32, input: u32) -> Result<()> {
    planner.dense(&format!("{stem}.weight"), [output, input])?;
    planner.dense(&format!("{stem}.bias"), [output])
}

fn sequence(planner: &Planner<'_>, fields: &Object) -> Result<ModelWeightPlan> {
    exact_fields(
        fields,
        &[
            "block_auto_adjust_ff_dim",
            "block_norm_eps",
            "dtype",
            "head_dim",
            "hidden_size",
            "intermediate_size",
            "layer_types",
            "max_position_embeddings",
            "norm_eps",
            "norm_style",
            "num_attention_heads",
            "num_hidden_layers",
            "num_key_value_heads",
            "qk_norm",
            "rope_dim",
            "rope_theta",
            "tie_word_embeddings",
            "vocab_size",
        ],
    )?;
    if positive(fields, "num_hidden_layers")? as usize > role_limit(planner.limits) / 9 {
        return Err(ExecutorError::ResourceLimit("code sequence role count"));
    }
    choice(fields, "norm_style", "pre_norm")?;
    let config = parse_sequence_object(fields)?;
    if fields["block_auto_adjust_ff_dim"] != false
        || config.tie_embedding
        || config.qk_norm
        || config.rope_dim != config.head_dim
        || !(2..=1 << 24).contains(&config.vocab_size)
        || StorageDType::from(config.weight_storage_dtype) != StorageDType::F32
        || config
            .layers
            .iter()
            .any(|&layer| layer != LayerKind::FullAttention)
    {
        return Err(ExecutorError::Unsupported(
            "code sequence requires dense F32 full attention and an independent head",
        ));
    }
    ModelWeightPlan::for_component(
        config,
        "causal_synthesis.sequence.",
        WeightFormat::Dense,
        &HashMap::new(),
    )
}

impl Conditioning {
    fn plan(
        planner: &mut Planner<'_>,
        fields: &Object,
        root_width: u32,
        width: u32,
    ) -> Result<Self> {
        exact_fields(
            fields,
            &[
                "activation",
                "audio_bos_token_id",
                "input_width",
                "intermediate_size",
                "l2_epsilon",
                "text_eos_token_id",
                "text_vocab_size",
            ],
        )?;
        choice(fields, "activation", "relu")?;
        let config = Self {
            input_width: positive(fields, "input_width")?,
            intermediate_size: positive(fields, "intermediate_size")?,
            text_vocab_size: positive(fields, "text_vocab_size")?,
            audio_bos_token_id: integer(fields, "audio_bos_token_id")?,
            text_eos_token_id: integer(fields, "text_eos_token_id")?,
            l2_epsilon: scalar(fields, "l2_epsilon")?,
        };
        if config.input_width != root_width
            || config.audio_bos_token_id >= config.text_vocab_size
            || config.text_eos_token_id >= config.text_vocab_size
            || config.l2_epsilon <= 0.0
        {
            return Err(ExecutorError::InvalidArgument("invalid row conditioning"));
        }
        affine(
            planner,
            "causal_synthesis.conditioning.input",
            config.intermediate_size,
            root_width,
        )?;
        affine(
            planner,
            "causal_synthesis.conditioning.output",
            width,
            config.intermediate_size,
        )?;
        planner.dense(
            "causal_synthesis.conditioning.text.weight",
            [config.text_vocab_size, width],
        )?;
        Ok(config)
    }
}

impl CodeSampling {
    fn parse(fields: &Object, sequence: &SequenceModelConfig) -> Result<Self> {
        exact_fields(
            fields,
            &[
                "discard_last_draw",
                "eos_allowed",
                "eos_token_id",
                "max_draws",
                "repetition_penalty",
                "repetition_window",
                "temperature",
            ],
        )?;
        choice(fields, "eos_allowed", "first_or_final")?;
        let config = Self {
            eos_token_id: integer(fields, "eos_token_id")?,
            max_draws: positive(fields, "max_draws")?,
            repetition_penalty: scalar(fields, "repetition_penalty")?,
            repetition_window: integer(fields, "repetition_window")?,
            temperature: scalar(fields, "temperature")?,
        };
        if fields["discard_last_draw"] != true
            || config.eos_token_id != sequence.vocab_size - 1
            || config.max_draws < 2
            || config.temperature <= 0.0
            || config.repetition_penalty <= 0.0
        {
            return Err(ExecutorError::InvalidArgument("invalid code distribution"));
        }
        // A final unit can contain just the two plain markers. The last draw
        // advances the random stream but never occupies a sequence position.
        let minimum = config
            .max_draws
            .checked_add(1)
            .ok_or(ExecutorError::Overflow("code context"))?;
        check_context(sequence, minimum.max(config.repetition_window))?;
        Ok(config)
    }
}

impl StreamConfig {
    fn parse(fields: &Object) -> Result<Self> {
        exact_fields(
            fields,
            &[
                "chunk_codes",
                "floor_frames",
                "notch_center_frames",
                "notch_half_samples",
                "pad_first_nonfinal",
                "prefix_codes",
                "silence_code",
            ],
        )?;
        Ok(Self {
            chunk_codes: positive(fields, "chunk_codes")?,
            floor_frames: integer(fields, "floor_frames")?,
            notch_center_frames: integer(fields, "notch_center_frames")?,
            notch_half_samples: positive(fields, "notch_half_samples")?,
            pad_first_nonfinal: fields["pad_first_nonfinal"]
                .as_bool()
                .ok_or(ExecutorError::InvalidArgument("pad_first_nonfinal"))?,
            prefix_codes: integer(fields, "prefix_codes")?,
            silence_code: integer(fields, "silence_code")?,
        })
    }
}

impl ConditionConfig {
    fn parse(fields: &Object) -> Result<Self> {
        exact_fields(
            fields,
            &[
                "bands",
                "flow_noise_frames",
                "harmonics",
                "prompt_codes",
                "prompt_frames",
                "source_noise_samples",
                "speaker_width",
            ],
        )?;
        Ok(Self {
            bands: positive(fields, "bands")?,
            flow_noise_frames: positive(fields, "flow_noise_frames")?,
            harmonics: positive(fields, "harmonics")?,
            prompt_codes: positive(fields, "prompt_codes")?,
            prompt_frames: positive(fields, "prompt_frames")?,
            source_noise_samples: positive(fields, "source_noise_samples")?,
            speaker_width: positive(fields, "speaker_width")?,
        })
    }

    fn bind(self, planner: &mut Planner<'_>) -> Result<()> {
        planner.dense("condition.speaker", [self.speaker_width])?;
        planner.dense("condition.prompt_codes", [self.prompt_codes])?;
        planner.dense("condition.prompt_mel", [self.prompt_frames, self.bands])?;
        planner.dense("condition.flow_noise", [self.flow_noise_frames, self.bands])?;
        planner.dense(
            "condition.source_noise",
            [self.source_noise_samples, self.harmonics],
        )
    }
}

pub(super) fn plan(
    planner: &mut Planner<'_>,
    object: &Object,
    root: &RootPlan,
) -> Result<Option<Box<SynthesisPlan>>> {
    if !declared(object)? {
        return Ok(None);
    }
    let RootPlan::Sequence(root) = root else {
        return Err(ExecutorError::Unsupported(
            "synthesis requires a causal root",
        ));
    };
    if !matches!(planner.source, Source::Safe(_))
        || planner.format.is_packed()
        || root.config().vocab_size == 0
        || root.config().num_labels.is_some()
        || cache_mode(object)? == Some(false)
        || ["predictor", "codec", "cross_attention"]
            .iter()
            .any(|&key| object.contains_key(key))
    {
        return Err(ExecutorError::Unsupported(
            "synthesis requires a causal vocabulary root without other media outputs",
        ));
    }
    // The root's per-role formats don't select the storage of an independent
    // append encoder in the same mixed inventory.
    if object.contains_key("streamed_encoder") {
        planner.format = WeightFormat::Dense;
    }
    SynthesisPlan::build(planner, object, root.config()).map(|plan| Some(Box::new(plan)))
}

impl SynthesisPlan {
    fn build(
        planner: &mut Planner<'_>,
        object: &Object,
        root: &SequenceModelConfig,
    ) -> Result<Self> {
        let fields = required_object(object, "causal_synthesis")?;
        exact_fields(fields, &["conditioning", "sampling", "sequence", "stream"])?;
        let sequence = sequence(planner, required_object(fields, "sequence")?)?;
        let sampling =
            CodeSampling::parse(required_object(fields, "sampling")?, sequence.config())?;
        let stream = StreamConfig::parse(required_object(fields, "stream")?)?;
        let condition = ConditionConfig::parse(required_object(object, "condition")?)?;
        let first = planner.media.plan.requirements.len();
        let conditioning = Conditioning::plan(
            planner,
            required_object(fields, "conditioning")?,
            root.hidden_size,
            sequence.config().hidden_size,
        )?;
        let flow = FlowConfig::plan(planner, required_object(object, "flow")?)?;
        let harmonic = HarmonicConfig::plan(planner, required_object(object, "harmonic")?)?;
        let plan = Self {
            sequence,
            conditioning,
            sampling,
            stream,
            flow,
            harmonic,
            condition,
        };
        plan.validate(planner)?;
        condition.bind(planner)?;
        for role in &planner.media.plan.requirements[first..] {
            if role.storage_dtype != StorageDType::F32 {
                return Err(ExecutorError::InvalidDType(
                    "synthesis requires F32 weights",
                ));
            }
        }
        if planner.overrides.iter().any(|(name, format)| {
            *format != WeightFormat::Dense
                && name
                    .split_once('.')
                    .is_some_and(|(scope, _)| SYNTHESIS_COMPONENTS.contains(&scope))
        }) {
            return Err(ExecutorError::InvalidLayout("packed synthesis role"));
        }
        Ok(plan)
    }

    fn validate(&self, planner: &Planner<'_>) -> Result<()> {
        let flow = &self.flow;
        let wave = &self.harmonic;
        let data = self.condition;
        let stream = self.stream;
        let samples_per_code = width_product(wave.frame_hop, flow.frames_per_code)?;
        if flow.vocab_size != self.sampling.eos_token_id
            || stream.silence_code >= flow.vocab_size
            || data.prompt_codes < flow.lookahead
            || data.prompt_frames != width_product(data.prompt_codes, flow.frames_per_code)?
            || data.speaker_width != flow.speaker_size
            || data.bands != flow.feature_size
            || data.bands != wave.input_size
            || data.harmonics != wave.oscillator.partials
            || !wave.sample_rate.is_multiple_of(samples_per_code)
        {
            return Err(ExecutorError::InvalidShape("incompatible synthesis stages"));
        }
        let threshold = stream
            .chunk_codes
            .checked_add(flow.lookahead)
            .ok_or(ExecutorError::Overflow("code queue threshold"))?;
        if stream.prefix_codes >= threshold
            || stream.floor_frames > width_product(stream.prefix_codes, flow.frames_per_code)?
        {
            return Err(ExecutorError::InvalidArgument(
                "invalid synthesis stream geometry",
            ));
        }
        // Noise starts at the retained estimator length, not elapsed time. A
        // final call may consume every queued code just below the threshold.
        let frames = width_product(threshold - 1, flow.frames_per_code)?;
        let noise_end = data
            .prompt_frames
            .checked_add(flow.estimator.history_frames)
            .and_then(|offset| offset.checked_add(frames))
            .ok_or(ExecutorError::Overflow("flow noise extent"))?;
        if data.flow_noise_frames < noise_end {
            return Err(ExecutorError::InvalidShape("flow noise table too short"));
        }
        let center = u64::from(stream.notch_center_frames) * u64::from(wave.frame_hop);
        if center > (1_u64 << 53) - u64::from(stream.notch_half_samples) {
            return Err(ExecutorError::Overflow("inexact notch sample position"));
        }
        // One queue dispatch may also release the delayed suffix. Initial
        // alignment padding is outside the real-sample clock.
        let mut pcm_frames = u64::from(frames) + u64::from(wave.delay);
        if stream.pad_first_nonfinal {
            pcm_frames += u64::from(wave.delay);
        }
        workspace(
            planner.limits,
            &[
                (u64::from(self.sequence.config().vocab_size), 4),
                (u64::from(self.sampling.max_draws) + u64::from(threshold), 4),
                (pcm_frames, u64::from(wave.frame_hop) * 2),
            ],
        )?;
        self.demand()?;
        Ok(())
    }
}

impl BundlePlan {
    pub(in crate::session) fn preflight_synthesis(
        &self,
        plan: &SynthesisPlan,
        device: &impl InferenceOps,
        max_tokens: u64,
    ) -> Result<()> {
        let RootPlan::Sequence(root) = &self.root else {
            return Err(ExecutorError::Unsupported(
                "synthesis requires a causal root",
            ));
        };
        let root_limit = root
            .config()
            .max_position_embeddings
            .map_or(max_tokens, |limit| limit.min(max_tokens));
        root.validate_stage_kernels(device, root_limit)?;
        let positions = plan
            .sequence
            .config()
            .max_position_embeddings
            .ok_or(ExecutorError::InvalidArgument("missing code context"))?;
        plan.sequence.validate_stage_kernels(device, positions)?;
        let caps = device.capabilities();
        plan.validate_device(caps)?;
        let mut bytes = plan.demand()?.total_bytes()?;
        for weight in self.plans().flat_map(|p| &p.requirements) {
            if weight.tied_to_role.is_some() {
                continue;
            }
            let shape = weight.source_shape;
            let elements = shape.element_count()?;
            let dtype = if weight.storage_dtype == StorageDType::U8 {
                DType::U8
            } else {
                DType::F32
            };
            let size = elements
                .checked_mul(dtype.byte_width())
                .ok_or(ExecutorError::Overflow("synthesis weight bytes"))?;
            caps.validate(dtype, OperationKind::Copy, shape.rank(), elements, size)?;
            bytes = bytes
                .checked_add(size)
                .ok_or(ExecutorError::Overflow("synthesis allocation peak"))?;
        }
        // Driver free space already excludes allocations held by other models.
        if device.driver_free_bytes()?.is_some_and(|free| bytes > free) {
            return Err(ExecutorError::ResourceLimit(
                "insufficient synthesis memory",
            ));
        }
        Ok(())
    }
}
