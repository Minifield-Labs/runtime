//! Structural admission for one sequence bundle. All components use the same
//! canonical names, representation policy and physical publication transaction.

use std::collections::{HashMap, HashSet};

use minifield_engine_api::{
    DType, ExecutorError, InferenceOps, MAX_TENSOR_REQUIREMENTS, OperationKind as Op, Result, Shape,
};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::{
    EncoderConfig, EncoderWeightPlan, LoaderLimits, ModelWeightPlan, ParsedAsset, ParsedTensor,
    SequenceModelConfig, StorageDType, WeightFormat, WeightLayout, WeightPlan, WeightRequirement,
    loaders::gguf::{Gguf, GgufOptions},
    sequence::{
        config::{SYNTHESIS_COMPONENTS, config_object, parse_append_object, parse_sequence_object},
        encoder::{parse_encoder_object, parse_pointer_width},
        push, push_matmul,
        weights::Branches,
    },
};

mod gguf;
pub(super) mod placed;
mod streamed_demand;
pub(crate) mod synthesis;
#[cfg(test)]
mod tests;

type Object = Map<String, Value>;
const CLASSIFIER: &str = "classification_head.weight";

pub(crate) enum RootPlan {
    Sequence(ModelWeightPlan),
    Pointer(EncoderWeightPlan),
}

pub(crate) struct BundlePlan {
    pub(crate) root: RootPlan,
    // A serial root needn't use a cache. Placement requires causal execution.
    allows_causal_root: bool,
    pub(crate) audio: Option<AudioConfig>,
    pub(crate) predictor: Option<PredictorConfig>,
    pub(crate) codec: Option<CodecConfig>,
    pub(crate) synthesis: Option<Box<synthesis::SynthesisPlan>>,
    pub(crate) media: MediaPlan,
    pub(crate) quantization: HashMap<String, WeightFormat>,
}

pub(crate) struct AudioConfig {
    pub(crate) mel_bins: u32,
    pub(crate) downsampler: Option<DownsamplerConfig>,
    pub(crate) streamed: Option<StreamedConfig>,
    pub(crate) sequence: Option<ModelWeightPlan>,
    pub(crate) causal: bool,
    pub(crate) projector: Option<ProjectorConfig>,
}

#[derive(Clone, Copy)]
pub(crate) struct DownsamplerConfig {
    pub(crate) stem_channels: u32,
    pub(crate) output_size: u32,
}

pub(crate) struct StreamedConfig {
    pub(crate) temporal_stem: Vec<TemporalStage>,
    pub(crate) mean_pool: u32,
    pub(crate) max_positions: u32,
    pub(crate) projector_hidden: u32,
    pub(crate) projector_output: u32,
}

#[derive(Clone, Copy)]
pub(crate) struct TemporalStage {
    pub(crate) output_size: u32,
    pub(crate) kernel_size: u32,
    pub(crate) stride: u32,
    pub(crate) padding: u32,
}

#[derive(Clone, Copy)]
pub(crate) enum ProjectorConfig {
    LayerNormGelu { norm_eps: f32 },
    Relu,
}

pub(crate) struct PredictorConfig {
    pub(crate) root_width: u32,
    pub(crate) codebook_count: u32,
    pub(crate) vocab_size: u32,
    pub(crate) eos_code: u32,
    pub(crate) reveal_schedule: Vec<u32>,
    pub(crate) sequence: ModelWeightPlan,
}

pub(crate) struct CodecConfig {
    pub(crate) codebook_count: u32,
    pub(crate) codebook_size: u32,
    pub(crate) fsq_dim: u32,
    pub(crate) frame_stack: u32,
    pub(crate) n_fft: u32,
    pub(crate) hop_length: u32,
    pub(crate) sample_rate: u32,
    pub(crate) hidden_size: u32,
    pub(crate) projection_size: Option<u32>,
    /// None selects the admitted learned codebook instead of implicit coordinates.
    pub(crate) levels: Option<Vec<u32>>,
    pub(crate) spectrum: Spectrum,
    pub(crate) sequence: Option<ModelWeightPlan>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Spectrum {
    Cartesian,
    Polar,
}

pub(crate) struct MediaPlan {
    plan: WeightPlan,
    pub(crate) quant_by_role: HashMap<Box<str>, WeightFormat>,
}

impl MediaPlan {
    pub(crate) fn generic_plan(&self) -> &WeightPlan {
        &self.plan
    }
}

impl AudioConfig {
    pub(in crate::session) fn preflight_streamed(
        &self,
        device: &impl InferenceOps,
    ) -> Result<&ModelWeightPlan> {
        let streamed = self
            .streamed
            .as_ref()
            .ok_or(ExecutorError::MissingRequiredTensor)?;
        // Append kernels also cover dense projection, bias, GELU, add and copy.
        let sequence = self
            .sequence
            .as_ref()
            .ok_or(ExecutorError::MissingRequiredTensor)?;
        sequence.validate_stage_kernels(device, u64::from(streamed.max_positions))?;
        let caps = device.capabilities();
        for op in [Op::TemporalWindows, Op::Relu, Op::MeanPoolRows] {
            caps.validate(DType::F32, op, 2, 0, 0)?;
        }
        Ok(sequence)
    }
}

impl BundlePlan {
    #[cfg(test)]
    pub(crate) fn safetensors(
        config: &[u8],
        parsed: &ParsedAsset,
        format: WeightFormat,
        overrides: HashMap<String, WeightFormat>,
        limits: LoaderLimits,
    ) -> Result<Self> {
        Self::safetensors_with_dtypes(config, parsed, format, overrides, &HashMap::new(), limits)
    }

    pub(crate) fn safetensors_with_dtypes(
        config: &[u8],
        parsed: &ParsedAsset,
        format: WeightFormat,
        overrides: HashMap<String, WeightFormat>,
        dense_dtypes: &HashMap<String, StorageDType>,
        limits: LoaderLimits,
    ) -> Result<Self> {
        limits.validate()?;
        if config.len() as u64 > limits.max_retained_host_bytes
            || parsed.tensors.len() > role_limit(limits)
        {
            return Err(ExecutorError::ResourceLimit(
                "bundle metadata exceeds loader limits",
            ));
        }
        let object = config_object(config)?;
        Planner::safe(parsed, format, overrides, dense_dtypes, limits)?.build(&object)
    }

    // Never discard declarations for components that aren't bound to either stage.
    fn placed_sequence_fields(object: &Object, root: bool) -> Result<()> {
        const SEQUENCE_FIELDS: &[&str] = &[
            "architecture",
            "architectures",
            "model_type",
            "dtype",
            "use_cache",
            "vocab_size",
            "tie_embedding",
            "tie_word_embeddings",
            "bos_token_id",
            "eos_token_id",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "layer_types",
            "max_position_embeddings",
            "norm_eps",
            "block_norm_eps",
            "norm_style",
            "use_sandwich_norm",
            "block_use_swiglu",
            "block_dim",
            "block_ff_dim",
            "block_auto_adjust_ff_dim",
            "block_ffn_dim_multiplier",
            "block_multiple_of",
            "conv_bias",
            "conv_dim",
            "conv_width",
            "conv_L_cache",
            "gated_delta",
            "feed_forward",
            "attention_output",
            "attention_gate",
            "use_attn_gate",
            "num_attention_heads",
            "num_heads",
            "num_key_value_heads",
            "head_dim",
            "qk_norm",
            "sliding_window",
            "rope_theta",
            "rope_dim",
            "rope_parameters",
            "rope_type",
            "rope_scaling",
            "full_attn_theta",
            "full_attn_rotary_dim",
            "sliding_attn_theta",
            "sliding_attn_rotary_dim",
            "sliding_rope_theta",
            "sliding_rope_dim",
        ];
        if object.keys().any(|key| {
            let name = key.as_str();
            let component = if root {
                matches!(name, "audio" | "streamed_encoder" | "predictor" | "codec")
                    || SYNTHESIS_COMPONENTS.contains(&name)
            } else {
                name == "expanded_block"
            };
            !component && !SEQUENCE_FIELDS.contains(&name)
        }) || (root && cache_mode(object)? == Some(false))
            || optional_object(object, "rope_parameters")?.is_some_and(|fields| {
                fields
                    .keys()
                    .any(|key| !matches!(key.as_str(), "rope_type" | "rope_theta"))
            })
        {
            return Err(ExecutorError::Unsupported(
                "unsupported placed sequence declaration",
            ));
        }
        if let Some(block) = optional_object(object, "expanded_block")? {
            exact_fields(
                block,
                &["kernel_size", "batch_norm_eps", "ffn_residual_scale"],
            )?;
        }
        Ok(())
    }

    fn placed_config(config: &[u8]) -> Result<Object> {
        fn fields(object: &Object, allowed: &[&str]) -> Result<()> {
            if object.keys().any(|key| !allowed.contains(&key.as_str())) {
                return Err(ExecutorError::Unsupported("unknown placed media field"));
            }
            Ok(())
        }

        let object = config_object(config)?;
        Self::placed_sequence_fields(&object, true)?;
        let audio = optional_object(&object, "audio")?;
        let predictor = optional_object(&object, "predictor")?;
        let codec = optional_object(&object, "codec")?;
        if let Some(audio) = audio {
            fields(audio, &["mel_bins", "downsampler", "sequence", "projector"])?;
            if let Some(down) = optional_object(audio, "downsampler")? {
                exact_fields(down, &["stem_channels", "output_size"])?;
            }
            if let Some(projector) = optional_object(audio, "projector")? {
                fields(
                    projector,
                    &["hidden_size", "norm_eps", "normalization", "activation"],
                )?;
            }
        }
        if let Some(predictor) = predictor {
            exact_fields(
                predictor,
                &[
                    "codebook_count",
                    "vocab_size",
                    "eos_code",
                    "reveal_schedule",
                    "sequence",
                ],
            )?;
        }
        if let Some(codec) = codec {
            fields(
                codec,
                &[
                    "codebook_count",
                    "codebook_size",
                    "fsq_dim",
                    "frame_stack",
                    "n_fft",
                    "hop_length",
                    "sample_rate",
                    "spectrum",
                    "projection_size",
                    "levels",
                    "sequence",
                ],
            )?;
        }
        for component in [audio, predictor, codec].into_iter().flatten() {
            if let Some(sequence) = optional_object(component, "sequence")? {
                Self::placed_sequence_fields(sequence, false)?;
            }
        }
        Ok(object)
    }

    pub(super) fn placed_safetensors(
        config: &[u8],
        parsed: &ParsedAsset,
        format: WeightFormat,
        overrides: HashMap<String, WeightFormat>,
        dense_dtypes: &HashMap<String, StorageDType>,
        limits: LoaderLimits,
    ) -> Result<(Self, WeightPlan)> {
        let object = Self::placed_config(config)?;
        let bundle =
            Planner::safe(parsed, format, overrides, dense_dtypes, limits)?.build(&object)?;
        bundle.placed_inventory()
    }

    pub(super) fn placed_inventory(self) -> Result<(Self, WeightPlan)> {
        let RootPlan::Sequence(root) = &self.root else {
            return Err(ExecutorError::Unsupported("placed sequence root required"));
        };
        if !self.allows_causal_root || !matches!(root.branches, Branches::Standard) {
            return Err(ExecutorError::Unsupported("placed causal root required"));
        }
        if root.classes().is_some()
            || root.config().vocab_size == 0
            || root.config().layers.len() < 2
        {
            return Err(ExecutorError::Unsupported(
                "placement requires at least two layers and a vocabulary head",
            ));
        }
        let merged = self.merged()?;
        Ok((self, merged))
    }

    fn plans(&self) -> impl Iterator<Item = &WeightPlan> {
        [
            Some(match &self.root {
                RootPlan::Sequence(plan) => plan.generic_plan(),
                RootPlan::Pointer(plan) => plan.generic_plan(),
            }),
            self.audio
                .as_ref()
                .and_then(|a| a.sequence.as_ref())
                .map(ModelWeightPlan::generic_plan),
            self.predictor.as_ref().map(|p| p.sequence.generic_plan()),
            self.codec
                .as_ref()
                .and_then(|c| c.sequence.as_ref())
                .map(ModelWeightPlan::generic_plan),
            self.synthesis.as_ref().map(|s| s.sequence.generic_plan()),
            Some(self.media.generic_plan()),
        ]
        .into_iter()
        .flatten()
    }

    // Check once over the whole graph, not component-by-component: a stored
    // tensor may occur twice only as an explicit direct tie to an earlier role.
    fn validate(&self, source: &Source<'_>, limits: LoaderLimits) -> Result<()> {
        let mut roles = HashSet::new();
        let mut physical = HashMap::<&str, &WeightRequirement>::new();
        let mut total = 0_u64;
        for item in self.plans().flat_map(|plan| &plan.requirements) {
            if roles.len() >= MAX_TENSOR_REQUIREMENTS {
                return Err(ExecutorError::ResourceLimit(
                    "bundle role count exceeds loader limit",
                ));
            }
            if !roles.insert(item.role.as_str()) {
                return Err(ExecutorError::DuplicateName);
            }
            if let Some(target) = &item.tied_to_role {
                let original = physical
                    .get(item.tensor_name.as_str())
                    .ok_or(ExecutorError::InvalidTie)?;
                if original.role != *target
                    || original.source_shape != item.source_shape
                    || original.storage_dtype != item.storage_dtype
                    || original.layout != item.layout
                {
                    return Err(ExecutorError::InvalidTie);
                }
                continue;
            }
            if physical.len() >= limits.max_tensors {
                return Err(ExecutorError::ResourceLimit(
                    "bundle tensor count exceeds loader limit",
                ));
            }
            if physical.insert(&item.tensor_name, item).is_some() {
                return Err(ExecutorError::DuplicateName);
            }
            let bytes = item
                .source_shape
                .element_count()?
                .checked_mul(item.storage_dtype.uploaded_byte_width())
                .ok_or(ExecutorError::Overflow("decoded tensor size"))?;
            total = total
                .checked_add(bytes)
                .ok_or(ExecutorError::Overflow("bundle weight bytes"))?;
            if bytes > isize::MAX as u64 {
                return Err(ExecutorError::ResourceLimit(
                    "tensor exceeds addressable memory",
                ));
            }
            if let Source::Safe { inventory, .. } = source {
                let tensor = inventory
                    .get(item.tensor_name.as_str())
                    .ok_or(ExecutorError::MissingRequiredTensor)?;
                if tensor.source_shape != item.source_shape
                    || tensor.storage_dtype != item.storage_dtype
                {
                    return Err(ExecutorError::InvalidShape(
                        "stored tensor differs from its declared role",
                    ));
                }
            }
        }
        if let Source::Safe { inventory, .. } = source
            && physical.len() != inventory.len()
        {
            return Err(ExecutorError::UnexpectedTensor);
        }
        // GGUF checks exhaustion against original names, including stack slices
        // and non-weight metadata tensors, in GgufLoadTask::begin.
        Ok(())
    }

    pub(crate) fn merged(&self) -> Result<WeightPlan> {
        let mut requirements = Vec::new();
        requirements
            .try_reserve_exact(self.plans().map(|p| p.requirements.len()).sum())
            .map_err(|_| ExecutorError::ResourceLimit("cannot reserve bundle inventory"))?;
        for plan in self.plans() {
            requirements.extend_from_slice(&plan.requirements);
        }
        let plan = WeightPlan {
            config_name: "sequence".into(),
            requirements,
        };
        plan.validate_quantization(&self.quantization)?;
        Ok(plan)
    }
}

enum Source<'a> {
    Safe {
        inventory: HashMap<&'a str, &'a ParsedTensor>,
        dense_dtypes: &'a HashMap<String, StorageDType>,
    },
    Gguf(&'a Gguf),
}

impl Source<'_> {
    fn shape(&self, name: &str) -> Option<Shape> {
        match self {
            Self::Safe { inventory, .. } => inventory.get(name).map(|tensor| tensor.source_shape),
            Self::Gguf(index) => index.tensor_shape(name),
        }
    }

    fn sequence(&self, object: &Object, prefix: &str) -> Result<SequenceModelConfig> {
        match self {
            Self::Safe { .. } => parse_sequence_object(object),
            Self::Gguf(index) => index.sequence_config(prefix),
        }
    }

    fn dense_dtype(&self, name: &str) -> Option<StorageDType> {
        match self {
            Self::Safe {
                inventory,
                dense_dtypes,
            } => dense_dtypes.get(name).copied().or_else(|| {
                // A dense role may inherit the config's float dtype, but not
                // reinterpret a bare byte tensor as a floating-point weight.
                inventory
                    .get(name)
                    .filter(|tensor| tensor.storage_dtype == StorageDType::U8)
                    .map(|tensor| tensor.storage_dtype)
            }),
            Self::Gguf(index) => index.tensor_storage_dtype(name),
        }
    }

    fn media_dtype(&self, name: &str, dims: &[u64]) -> Result<StorageDType> {
        match self {
            Self::Safe { inventory, .. } => {
                match inventory.get(name).map(|tensor| tensor.storage_dtype) {
                    Some(StorageDType::U8) => Err(ExecutorError::InvalidDType(
                        "dense media role requires floating storage",
                    )),
                    // For split matrices only the suffixed codes and scales exist.
                    dtype => Ok(dtype.unwrap_or(StorageDType::F32)),
                }
            }
            Self::Gguf(index) => {
                if index.tensor_shape(name) != Some(Shape::new(dims)?) {
                    return Err(ExecutorError::InvalidShape(
                        "GGUF media tensor missing or transposed",
                    ));
                }
                Ok(index
                    .tensor_storage_dtype(name)
                    .unwrap_or(StorageDType::F32))
            }
        }
    }
}

struct Planner<'a> {
    source: Source<'a>,
    format: WeightFormat,
    overrides: HashMap<String, WeightFormat>,
    limits: LoaderLimits,
    media: MediaPlan,
}

impl<'a> Planner<'a> {
    fn safe(
        parsed: &'a ParsedAsset,
        format: WeightFormat,
        overrides: HashMap<String, WeightFormat>,
        dense_dtypes: &'a HashMap<String, StorageDType>,
        limits: LoaderLimits,
    ) -> Result<Self> {
        let mut inventory = HashMap::with_capacity(parsed.tensors.len());
        for tensor in &parsed.tensors {
            if inventory.insert(tensor.name.as_str(), tensor).is_some() {
                return Err(ExecutorError::DuplicateName);
            }
        }
        Ok(Self::new(
            Source::Safe {
                inventory,
                dense_dtypes,
            },
            format,
            overrides,
            limits,
        ))
    }

    fn new(
        source: Source<'a>,
        format: WeightFormat,
        overrides: HashMap<String, WeightFormat>,
        limits: LoaderLimits,
    ) -> Self {
        Self {
            source,
            format,
            overrides,
            limits,
            media: MediaPlan {
                plan: WeightPlan {
                    config_name: "sequence".into(),
                    requirements: Vec::new(),
                },
                quant_by_role: HashMap::new(),
            },
        }
    }

    fn build(mut self, object: &Object) -> Result<BundlePlan> {
        let predictor = optional_object(object, "predictor")?;
        let codec = optional_object(object, "codec")?;
        let cross = object.contains_key("cross_attention");
        if object.contains_key("expanded_block")
            || cross && (predictor.is_some() || codec.is_some())
        {
            return Err(ExecutorError::InvalidArgument(
                "invalid additional sequence branches",
            ));
        }
        let root = if object.contains_key("pointer_head") {
            if cross
                || object.contains_key("audio")
                || object.contains_key("streamed_encoder")
                || predictor.is_some()
                || codec.is_some()
            {
                return Err(ExecutorError::InvalidArgument(
                    "pointer input cannot feed media components",
                ));
            }
            let config = match &self.source {
                Source::Safe { .. } => parse_encoder_object(object)?,
                Source::Gguf(index) => EncoderConfig {
                    backbone: index.sequence_config("")?,
                    pointer_width: parse_pointer_width(object)?,
                },
            };
            if config.backbone.vocab_size == 0
                || config.backbone.num_labels.is_some()
                || self.source.shape(CLASSIFIER).is_some()
            {
                return Err(ExecutorError::InvalidArgument(
                    "pointer requires token input and its own output head",
                ));
            }
            self.check_layers(&config.backbone)?;
            RootPlan::Pointer(EncoderWeightPlan::from_config_with_quantization_and_dtype(
                config,
                self.format,
                &self.overrides,
                Some(&|name| self.source.dense_dtype(name)),
            )?)
        } else {
            RootPlan::Sequence(self.root(object)?)
        };
        self.preflight_streamed_format(object)?;
        let synthesis = synthesis::plan(&mut self, object, &root)?;
        let (audio, predictor, codec) = if let RootPlan::Sequence(plan) = &root {
            let config = plan.config();
            let audio = self.plan_audio(object, plan)?;
            let predictor = predictor
                .map(|fields| self.predictor(fields, config.hidden_size))
                .transpose()?;
            let codec = codec.map(|fields| self.codec(fields, config)).transpose()?;
            if config.vocab_size == 0
                && config.num_labels.is_none()
                && predictor.is_none()
                && (audio.is_some() || codec.as_ref().is_none_or(|c| c.sequence.is_some()))
            {
                return Err(ExecutorError::InvalidArgument(
                    "sequence has no output consumer",
                ));
            }
            if let (Some(predictor), Some(codec)) = (&predictor, &codec) {
                let last = predictor.vocab_size - 1;
                let max_code = if predictor.eos_code == last {
                    last.checked_sub(1)
                } else {
                    Some(last)
                };
                if predictor.codebook_count != codec.codebook_count
                    || max_code.is_some_and(|id| id >= codec.codebook_size)
                {
                    return Err(ExecutorError::InvalidArgument(
                        "predictor codes exceed decoder inventory",
                    ));
                }
            }
            (audio, predictor, codec)
        } else {
            (None, None, None)
        };
        let plan = BundlePlan {
            root,
            allows_causal_root: matches!(object.get("use_cache"), None | Some(Value::Bool(true))),
            audio,
            predictor,
            codec,
            synthesis,
            media: self.media,
            quantization: self.overrides,
        };
        plan.validate(&self.source, self.limits)?;
        Ok(plan)
    }

    fn preflight_streamed_format(&mut self, object: &Object) -> Result<()> {
        if object.contains_key("streamed_encoder") {
            if self
                .overrides
                .iter()
                .any(|(name, encoding)| name.starts_with("audio.") && encoding.is_packed())
            {
                return Err(ExecutorError::InvalidLayout("packed streamed encoder role"));
            }
            // A mixed root does not make the streamed encoder a packed component.
            if self.format == WeightFormat::MixedV1 {
                self.format = WeightFormat::Dense;
            }
        }
        Ok(())
    }

    fn check_layers(&self, config: &SequenceModelConfig) -> Result<()> {
        // Each layer consumes at least eight weights before any split streams.
        if config.layers.len() > role_limit(self.limits) / 8 {
            return Err(ExecutorError::ResourceLimit(
                "layer inventory exceeds loader limit",
            ));
        }
        Ok(())
    }

    fn root(&self, object: &Object) -> Result<ModelWeightPlan> {
        let mut config = self.source.sequence(object, "")?;
        self.check_layers(&config)?;
        if let Some(shape) = self.source.shape(CLASSIFIER) {
            let classes =
                u32::try_from(shape.dim(0)?).map_err(|_| ExecutorError::Overflow("class count"))?;
            if shape.rank() != 2
                || shape.dim(1)? != u64::from(config.hidden_size)
                || config.num_labels.is_some_and(|labels| labels != classes)
            {
                return Err(ExecutorError::InvalidShape(
                    "classification head width or class count mismatch",
                ));
            }
            config.num_labels = Some(classes);
        } else if config.num_labels.is_some() {
            return Err(ExecutorError::MissingRequiredTensor);
        }
        let branches = match optional_object(object, "cross_attention")? {
            None => Branches::Standard,
            Some(fields) => Branches::Cross {
                source_width: positive(fields, "source_width")?,
                kv_heads: positive(fields, "num_key_value_heads")?,
            },
        };
        ModelWeightPlan::build_with_dtype(
            config,
            "",
            self.format,
            &self.overrides,
            true,
            branches,
            Some(&|name| self.source.dense_dtype(name)),
        )
    }

    fn nested(&self, object: &Object, prefix: &str) -> Result<ModelWeightPlan> {
        if object.contains_key("streamed_encoder") || synthesis::declared(object)? {
            return Err(ExecutorError::Unsupported("nested media component"));
        }
        if object.contains_key("attention_visibility") {
            if prefix != "audio.sequence." || !matches!(self.source, Source::Safe { .. }) {
                return Err(ExecutorError::Unsupported(
                    "append attention requires a nested SafeTensors encoder",
                ));
            }
            let config = parse_append_object(object)?;
            self.check_layers(&config)?;
            return ModelWeightPlan::build(
                config,
                prefix,
                self.format,
                &self.overrides,
                true,
                Branches::Append,
            );
        }
        let config = self.source.sequence(object, prefix)?;
        self.check_layers(&config)?;
        if config.vocab_size != 0
            || config.num_labels.is_some()
            || object.contains_key("pointer_head")
        {
            return Err(ExecutorError::InvalidArgument(
                "media sequences consume and produce continuous rows only",
            ));
        }
        if object.contains_key("cross_attention") {
            return Err(ExecutorError::InvalidArgument("nested cross attention"));
        }
        let branches = match optional_object(object, "expanded_block")? {
            None => Branches::Standard,
            Some(fields) if prefix == "audio.sequence." && cache_mode(object)? == Some(false) => {
                let scalar = |name| {
                    fields
                        .get(name)
                        .and_then(|value| f32::deserialize(value).ok())
                        .ok_or(ExecutorError::InvalidArgument(name))
                };
                Branches::Expanded {
                    width: positive(fields, "kernel_size")?,
                    epsilon: scalar("batch_norm_eps")?,
                    ffn_scale: scalar("ffn_residual_scale")?,
                }
            }
            Some(_) => {
                return Err(ExecutorError::InvalidArgument(
                    "expanded blocks require a complete encoder",
                ));
            }
        };
        ModelWeightPlan::build_with_dtype(
            config,
            prefix,
            self.format,
            &self.overrides,
            true,
            branches,
            Some(&|name| self.source.dense_dtype(name)),
        )
    }

    fn dense<const N: usize>(&mut self, name: &str, shape: [u32; N]) -> Result<()> {
        let dimensions = shape.map(u64::from);
        let dtype = self.source.media_dtype(name, &dimensions)?;
        push(
            &mut self.media.plan.requirements,
            name,
            name,
            dtype,
            &dimensions,
            WeightLayout::Identity,
            None,
        )
    }

    fn matrix(&mut self, name: &str, rows: u32, cols: u32) -> Result<()> {
        let dimensions = [u64::from(rows), u64::from(cols)];
        let dtype = self.source.media_dtype(name, &dimensions)?;
        push_matmul(
            &mut self.media.plan.requirements,
            self.format,
            &self.overrides,
            &mut self.media.quant_by_role,
            name,
            name,
            dtype,
            &dimensions,
            None,
        )
    }

    fn table(&mut self, name: &str, rows: u32, cols: u32) -> Result<()> {
        let dimensions = [u64::from(rows), u64::from(cols)];
        let dtype = self.source.media_dtype(name, &dimensions)?;
        let layout = if matches!(dtype, StorageDType::F16 | StorageDType::BF16) {
            WeightLayout::Dense16
        } else {
            WeightLayout::Identity
        };
        push(
            &mut self.media.plan.requirements,
            name,
            name,
            dtype,
            &dimensions,
            layout,
            None,
        )
    }

    fn linear(&mut self, stem: &str, output: u32, input: u32, bias_required: bool) -> Result<()> {
        self.matrix(&format!("{stem}.weight"), output, input)?;
        let bias = format!("{stem}.bias");
        if bias_required || self.source.shape(&bias).is_some() {
            self.dense(&bias, [output])?;
        }
        Ok(())
    }

    fn plan_audio(
        &mut self,
        object: &Object,
        plan: &ModelWeightPlan,
    ) -> Result<Option<AudioConfig>> {
        let audio = optional_object(object, "audio")?;
        if let Some(fields) = optional_object(object, "streamed_encoder")? {
            if !matches!(self.source, Source::Safe { .. })
                || audio.is_some()
                || !matches!(plan.branches, Branches::Standard)
                || cache_mode(object)? == Some(false)
            {
                return Err(ExecutorError::Unsupported(
                    "streamed encoder requires an independent cached SafeTensors root",
                ));
            }
            return self
                .streamed_encoder(fields, plan.config().hidden_size)
                .map(Some);
        }
        let Branches::Cross { source_width, .. } = plan.branches else {
            return audio
                .map(|fields| self.audio(fields, plan.config().hidden_size))
                .transpose();
        };
        let source = audio.ok_or(ExecutorError::InvalidArgument(
            "missing cross attention source",
        ))?;
        let config = self.audio(source, source_width)?;
        if config.causal || config.sequence.is_none() {
            return Err(ExecutorError::InvalidArgument(
                "cross attention requires a complete audio sequence",
            ));
        }
        Ok(Some(config))
    }

    fn audio(&mut self, fields: &Object, root_width: u32) -> Result<AudioConfig> {
        if fields.contains_key("temporal_stem")
            || fields.contains_key("mean_pool")
            || fields.contains_key("streamed_encoder")
        {
            return Err(ExecutorError::Unsupported(
                "temporal stem and pooling require a streamed encoder",
            ));
        }
        let mel_bins = positive(fields, "mel_bins")?;
        let downsampler = optional_object(fields, "downsampler")?
            .map(|down| self.downsampler(down, mel_bins))
            .transpose()?;
        let width = downsampler.map_or(mel_bins, |down| down.output_size);
        let nested = optional_object(fields, "sequence")?;
        if nested.is_some_and(|object| object.contains_key("attention_visibility")) {
            return Err(ExecutorError::Unsupported(
                "ordinary audio input does not supply absolute positions",
            ));
        }
        let causal = nested
            .map(cache_mode)
            .transpose()?
            .flatten()
            .unwrap_or(true);
        let sequence = nested
            .map(|object| self.nested(object, "audio.sequence."))
            .transpose()?;
        if sequence
            .as_ref()
            .is_some_and(|plan| plan.config().hidden_size != width)
        {
            return Err(ExecutorError::InvalidShape(
                "audio sequence input width mismatch",
            ));
        }
        let projector = if let Some(proj) = optional_object(fields, "projector")? {
            if proj.get("normalization").is_some_and(|v| v != "layer_norm")
                || proj.get("activation").is_some_and(|v| v != "gelu")
            {
                return Err(ExecutorError::Unsupported(
                    "ordinary audio projector requires LayerNorm and GELU",
                ));
            }
            let norm_eps = proj
                .get("norm_eps")
                .and_then(|value| f32::deserialize(value).ok())
                .filter(|eps| eps.is_finite() && *eps > 0.0)
                .ok_or(ExecutorError::InvalidArgument(
                    "projector norm epsilon must be finite and positive",
                ))?;
            self.dense("audio.projector.norm.weight", [width])?;
            self.dense("audio.projector.norm.bias", [width])?;
            self.projector_layers(proj, width, root_width)?;
            Some(ProjectorConfig::LayerNormGelu { norm_eps })
        } else {
            if width != root_width {
                return Err(ExecutorError::InvalidShape(
                    "audio output must match root hidden width",
                ));
            }
            None
        };
        workspace(
            self.limits,
            &[(u64::from(mel_bins), 4), (u64::from(width), 4)],
        )?;
        Ok(AudioConfig {
            mel_bins,
            downsampler,
            streamed: None,
            sequence,
            causal,
            projector,
        })
    }

    fn projector_layers(&mut self, fields: &Object, width: u32, root_width: u32) -> Result<u32> {
        let hidden = positive(fields, "hidden_size")?;
        self.linear("audio.projector.linear1", hidden, width, true)?;
        self.linear("audio.projector.linear2", root_width, hidden, true)?;
        workspace(
            self.limits,
            &[(u64::from(hidden), 4), (u64::from(root_width), 4)],
        )?;
        Ok(hidden)
    }

    fn streamed_encoder(&mut self, fields: &Object, root_width: u32) -> Result<AudioConfig> {
        exact_fields(
            fields,
            &[
                "input_size",
                "temporal_stem",
                "sequence",
                "projector",
                "mean_pool",
            ],
        )?;
        let mel_bins = positive(fields, "input_size")?;
        let mean_pool = positive(fields, "mean_pool")?;
        let encoder = required_object(fields, "sequence")?;
        let max_positions = positive(encoder, "max_position_embeddings")?;
        if !encoder.contains_key("attention_visibility") || mean_pool > max_positions {
            return Err(ExecutorError::InvalidArgument(
                "streamed encoder requires append visibility and at least one pool window",
            ));
        }
        let projector = required_object(fields, "projector")?;
        exact_fields(projector, &["normalization", "activation", "hidden_size"])?;
        if projector["normalization"] != "none" || projector["activation"] != "relu" {
            return Err(ExecutorError::Unsupported(
                "streamed projector requires ReLU without normalization",
            ));
        }
        let sequence = self.nested(encoder, "audio.sequence.")?;
        let width = sequence.config().hidden_size;
        let temporal_stem = self.temporal_stem(fields, mel_bins, width)?;
        workspace(
            self.limits,
            &[(u64::from(mel_bins), 4), (u64::from(width), 4)],
        )?;
        self.dense("audio.position.weight", [max_positions, width])?;
        let projector_hidden = self.projector_layers(projector, width, root_width)?;
        Ok(AudioConfig {
            mel_bins,
            downsampler: None,
            streamed: Some(StreamedConfig {
                temporal_stem,
                mean_pool,
                max_positions,
                projector_hidden,
                projector_output: root_width,
            }),
            sequence: Some(sequence),
            causal: true,
            projector: Some(ProjectorConfig::Relu),
        })
    }

    fn temporal_stem(
        &mut self,
        fields: &Object,
        mel_bins: u32,
        width: u32,
    ) -> Result<Vec<TemporalStage>> {
        let stages = fields["temporal_stem"]
            .as_array()
            .filter(|items| !items.is_empty())
            .ok_or(ExecutorError::InvalidArgument(
                "empty or invalid temporal stem",
            ))?;
        if stages.len() > role_limit(self.limits) / 2 {
            return Err(ExecutorError::ResourceLimit(
                "temporal stem exceeds role limit",
            ));
        }
        let mut temporal_stem = Vec::with_capacity(stages.len());
        let mut input = mel_bins;
        for (index, value) in stages.iter().enumerate() {
            let fields = value
                .as_object()
                .ok_or(ExecutorError::InvalidArgument("invalid temporal stage"))?;
            exact_fields(
                fields,
                &[
                    "output_size",
                    "kernel_size",
                    "stride",
                    "padding",
                    "activation",
                ],
            )?;
            if fields["activation"] != "gelu" {
                return Err(ExecutorError::Unsupported("temporal stage requires GELU"));
            }
            let stage = TemporalStage {
                output_size: positive(fields, "output_size")?,
                kernel_size: positive(fields, "kernel_size")?,
                stride: positive(fields, "stride")?,
                padding: integer(fields, "padding")?,
            };
            self.linear(
                &format!("audio.temporal_stem.{index}"),
                stage.output_size,
                width_product(stage.kernel_size, input)?,
                true,
            )?;
            input = stage.output_size;
            temporal_stem.push(stage);
        }
        if input != width {
            return Err(ExecutorError::InvalidShape(
                "temporal stem and sequence widths differ",
            ));
        }
        Ok(temporal_stem)
    }

    fn downsampler(&mut self, fields: &Object, mel_bins: u32) -> Result<DownsamplerConfig> {
        let stem_channels = positive(fields, "stem_channels")?;
        let output_size = positive(fields, "output_size")?;
        let flattened = width_product(stem_channels, mel_bins.div_ceil(8))?;
        workspace(
            self.limits,
            &[(
                u64::from(stem_channels) * u64::from(mel_bins.div_ceil(2)),
                4,
            )],
        )?;
        for name in ["conv_in", "conv_mid", "conv_end"] {
            self.dense(
                &format!("audio.downsampler.{name}.weight"),
                [stem_channels, 1, 3, 3],
            )?;
            self.dense(&format!("audio.downsampler.{name}.bias"), [stem_channels])?;
        }
        self.linear(
            "audio.downsampler.lin_mid",
            stem_channels,
            stem_channels,
            true,
        )?;
        self.linear(
            "audio.downsampler.lin_end",
            stem_channels,
            stem_channels,
            true,
        )?;
        self.linear("audio.downsampler.lin_out", output_size, flattened, true)?;
        Ok(DownsamplerConfig {
            stem_channels,
            output_size,
        })
    }

    fn predictor(&mut self, fields: &Object, root_width: u32) -> Result<PredictorConfig> {
        let codebook_count = predictor_books(fields, self.limits)?;
        let vocab_size = positive(fields, "vocab_size")?;
        let eos_code = integer(fields, "eos_code")?;
        if eos_code >= vocab_size {
            return Err(ExecutorError::InvalidArgument(
                "predictor EOS is outside its vocabulary",
            ));
        }
        let nested = optional_object(fields, "sequence")?.ok_or(ExecutorError::InvalidArgument(
            "predictor requires a complete sequence",
        ))?;
        if cache_mode(nested)? == Some(true) {
            return Err(ExecutorError::InvalidArgument(
                "predictor cannot use causal attention",
            ));
        }
        let sequence = self.nested(nested, "predictor.sequence.")?;
        if sequence.config().is_composed() {
            return Err(ExecutorError::Unsupported(
                "predictor requires complete sequence blocks",
            ));
        }
        check_context(sequence.config(), codebook_count)?;
        let width = sequence.config().hidden_size;
        let projected = width_product(codebook_count, width)?;
        let books = u64::from(codebook_count);
        workspace(
            self.limits,
            &[
                (books, 16),
                (u64::from(projected), 8),
                (books * u64::from(vocab_size), 4),
                (books * u64::from(root_width), 4),
            ],
        )?;
        let reveal_schedule = array(fields, "reveal_schedule", codebook_count)?;
        if reveal_schedule
            .iter()
            .try_fold(0_u32, |n, count| n.checked_add(*count))
            != Some(codebook_count)
        {
            return Err(ExecutorError::InvalidArgument(
                "reveal counts must sum to the codebook count",
            ));
        }
        self.linear("predictor.proj_in", projected, root_width, true)?;
        self.dense("predictor.mask_embd.weight", [1, width])?;
        self.dense("predictor.head_norm.weight", [codebook_count, width])?;
        for book in 0..codebook_count {
            self.matrix(
                &format!("predictor.codebook_embds.{book}.weight"),
                vocab_size,
                width,
            )?;
            self.matrix(
                &format!("predictor.out_embds.{book}.weight"),
                vocab_size,
                root_width,
            )?;
        }
        Ok(PredictorConfig {
            root_width,
            codebook_count,
            vocab_size,
            eos_code,
            reveal_schedule,
            sequence,
        })
    }

    fn codec(&mut self, fields: &Object, root: &SequenceModelConfig) -> Result<CodecConfig> {
        let codebook_count = positive(fields, "codebook_count")?;
        let codebook_size = positive(fields, "codebook_size")?;
        let fsq_dim = positive(fields, "fsq_dim")?;
        let frame_stack = positive(fields, "frame_stack")?;
        let n_fft = positive(fields, "n_fft")?;
        let hop_length = positive(fields, "hop_length")?;
        let sample_rate = positive(fields, "sample_rate")?;
        if codebook_size < 2 || n_fft < 2 || hop_length > n_fft {
            return Err(ExecutorError::InvalidArgument(
                "invalid codebook or spectral geometry",
            ));
        }
        sample_rate
            .checked_mul(2)
            .ok_or(ExecutorError::Overflow("PCM byte rate"))?;
        let spectrum = match fields.get("spectrum").map(Value::as_str) {
            None | Some(Some("cartesian")) => Spectrum::Cartesian,
            Some(Some("polar")) => Spectrum::Polar,
            _ => {
                return Err(ExecutorError::InvalidArgument(
                    "unknown spectrum representation",
                ));
            }
        };
        let nested = optional_object(fields, "sequence")?;
        if nested.map(cache_mode).transpose()?.flatten() == Some(false) {
            return Err(ExecutorError::InvalidArgument(
                "decoder sequence must be causal",
            ));
        }
        let sequence = nested
            .map(|object| self.nested(object, "codec.sequence."))
            .transpose()?;
        let backbone = sequence.as_ref().map_or(root, ModelWeightPlan::config);
        check_context(backbone, frame_stack)?;
        let hidden_size = backbone.hidden_size;
        let input = width_product(codebook_count, fsq_dim)?;
        let projection_size = fields
            .get("projection_size")
            .map(|_| positive(fields, "projection_size"))
            .transpose()?;
        let spectral_width = width_product(n_fft / 2 + 1, 2)?;
        let rows = u64::from(frame_stack);
        // Per transform point: tables (20), complex scratch (32), overlap
        // state (16), and a possible final PCM tail (2). Count the expanded
        // hidden and spectrum rows, decoded coordinates and PCM independently.
        workspace(
            self.limits,
            &[
                (u64::from(n_fft), 70),
                (rows * u64::from(hop_length), 2),
                (rows * u64::from(hidden_size), 4),
                (rows * u64::from(spectral_width), 4),
                (u64::from(input), 4),
                (u64::from(projection_size.unwrap_or(0)), 4),
            ],
        )?;
        let levels = if self.source.shape("codec.codebook.weight").is_some() {
            if fields.contains_key("levels") {
                return Err(ExecutorError::InvalidArgument(
                    "learned codebook conflicts with FSQ levels",
                ));
            }
            self.table("codec.codebook.weight", codebook_size, fsq_dim)?;
            None
        } else {
            Some(fsq_levels(fields, codebook_size, fsq_dim)?)
        };
        if let Some(output) = projection_size {
            self.linear("codec.quant_proj", output, input, false)?;
        }
        self.linear(
            "codec.input_proj",
            hidden_size,
            projection_size.unwrap_or(input),
            false,
        )?;
        self.linear("codec.output_proj", spectral_width, hidden_size, false)?;
        Ok(CodecConfig {
            codebook_count,
            codebook_size,
            fsq_dim,
            frame_stack,
            n_fft,
            hop_length,
            sample_rate,
            hidden_size,
            projection_size,
            levels,
            spectrum,
            sequence,
        })
    }
}

fn role_limit(limits: LoaderLimits) -> usize {
    limits.max_tensors.min(MAX_TENSOR_REQUIREMENTS)
}

fn predictor_books(fields: &Object, limits: LoaderLimits) -> Result<u32> {
    let books = positive(fields, "codebook_count")?;
    // Every book must bind a distinct pair of tables, including stacked GGUF.
    if books as usize > role_limit(limits) / 2 {
        return Err(ExecutorError::ResourceLimit(
            "predictor table count exceeds loader limit",
        ));
    }
    Ok(books)
}

fn check_context(config: &SequenceModelConfig, rows: u32) -> Result<()> {
    if config
        .max_position_embeddings
        .is_some_and(|max| u64::from(rows) > max)
    {
        return Err(ExecutorError::ResourceLimit(
            "one media frame exceeds sequence context",
        ));
    }
    Ok(())
}

fn workspace(limits: LoaderLimits, buffers: &[(u64, u64)]) -> Result<()> {
    let bytes = buffers.iter().try_fold(0_u64, |total, &(count, width)| {
        count
            .checked_mul(width)
            .and_then(|size| total.checked_add(size))
            .ok_or(ExecutorError::Overflow("media workspace size"))
    })?;
    if bytes > limits.max_retained_host_bytes.min(isize::MAX as u64) {
        return Err(ExecutorError::ResourceLimit(
            "media workspace exceeds host limit",
        ));
    }
    Ok(())
}

fn width_product(left: u32, right: u32) -> Result<u32> {
    left.checked_mul(right)
        .ok_or(ExecutorError::Overflow("media projection width"))
}

fn exact_fields(object: &Object, required: &[&str]) -> Result<()> {
    if object.len() != required.len() || required.iter().any(|key| !object.contains_key(*key)) {
        return Err(ExecutorError::InvalidArgument(
            "missing or unknown media field",
        ));
    }
    Ok(())
}

fn required_object<'a>(parent: &'a Object, name: &'static str) -> Result<&'a Object> {
    optional_object(parent, name)?.ok_or(ExecutorError::InvalidArgument(name))
}

fn optional_object<'a>(parent: &'a Object, name: &'static str) -> Result<Option<&'a Object>> {
    parent
        .get(name)
        .map(|value| {
            value
                .as_object()
                .ok_or(ExecutorError::InvalidArgument(name))
        })
        .transpose()
}

fn cache_mode(object: &Object) -> Result<Option<bool>> {
    object
        .get("use_cache")
        .map(|flag| {
            flag.as_bool()
                .ok_or(ExecutorError::InvalidArgument("invalid use_cache"))
        })
        .transpose()
}

fn integer(object: &Object, name: &'static str) -> Result<u32> {
    object
        .get(name)
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or(ExecutorError::InvalidArgument(name))
}

fn positive(object: &Object, name: &'static str) -> Result<u32> {
    match integer(object, name)? {
        0 => Err(ExecutorError::InvalidArgument(name)),
        value => Ok(value),
    }
}

fn array(object: &Object, name: &'static str, maximum: u32) -> Result<Vec<u32>> {
    let values = object
        .get(name)
        .and_then(Value::as_array)
        .filter(|values| !values.is_empty() && values.len() <= maximum as usize)
        .ok_or(ExecutorError::InvalidArgument(name))?;
    values
        .iter()
        .map(|value| {
            value
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|n| *n > 0)
                .ok_or(ExecutorError::InvalidArgument(name))
        })
        .collect()
}

fn fsq_levels(fields: &Object, size: u32, dim: u32) -> Result<Vec<u32>> {
    // A product of dim radices >= 2 must be at least 2^dim. Bound the
    // vector before constructing it, even for a hostile dimension field.
    if dim > size.ilog2() {
        return Err(ExecutorError::InvalidArgument(
            "too many FSQ radices for the codebook",
        ));
    }
    if fields.contains_key("levels") {
        let levels = array(fields, "levels", dim)?;
        if levels.len() == dim as usize
            && levels.iter().all(|level| *level >= 2)
            && levels
                .iter()
                .try_fold(1_u32, |n, level| n.checked_mul(*level))
                == Some(size)
        {
            return Ok(levels);
        }
    } else {
        // Integer bisection avoids accepting a rounded floating-point root.
        let (mut lo, mut hi) = (2, size);
        while lo <= hi {
            let radix = lo + (hi - lo) / 2;
            match radix.checked_pow(dim) {
                Some(power) if power == size => return Ok(vec![radix; dim as usize]),
                Some(power) if power < size => lo = radix + 1,
                _ => hi = radix - 1,
            }
        }
    }
    Err(ExecutorError::InvalidArgument(
        "FSQ levels must multiply to the codebook size",
    ))
}
