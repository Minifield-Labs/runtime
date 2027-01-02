//! Configuration-derived inventories and prebound sequence weight operands.

use crate::{
    BitplaneHeadPolicy,
    loaders::bitplane::{HeadPart, HeadRequest},
};
use minifield_engine_api::{BitplaneHeadRef, BitplaneSpec, Shape};
use std::collections::HashMap;

use minifield_engine_api::{
    AssetLimits, ExecutorError, InferenceCompletion, InferenceOps, MAX_TENSOR_REQUIREMENTS, Result,
    TensorBinding, validate_asset_manifest,
};

use super::{
    FeedForward, Gate, Mixer, NormStyle, SequenceModelConfig, SequenceStorageDType,
    parse_sequence_config,
};
use crate::{
    LoadRequest, LoaderError, LoaderLimits, LoaderPoll, LoaderResourceReport, LoaderStage,
    ParsedAsset, StorageDType, TypedWeights, WeightLayout, WeightLoadTask, WeightPlan,
    WeightRequirement,
    loaders::safetensors::{CheckedHeader, inspect},
};

pub use crate::loaders::safetensors::{detect_weight_format, parse_tensor_quantization};

mod branches;
mod stages;
pub(crate) use branches::Branches;

const CONFIG_NAME: &str = "sequence";
const TOKEN_EMBEDDING: &str = "model.embed_tokens";
const EMBEDDING_ROLE: &str = "token_embedding";
const TIED_HEAD_ROLE: &str = "tied_lm_head";

/// Stored weight representation for a sequence asset.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WeightFormat {
    /// Dense F32/BF16/F16 storage.
    Dense,
    /// `minifield.ternary.v1` split streams: every matrix weight is a
    /// `<tensor>.codes` U8 [rows, k/4] tensor plus a `<tensor>.scales` F16
    /// [rows, k/128] tensor. Norm and convolution-kernel roles stay dense.
    TernaryV1,
    /// `minifield.nf4.v1` split streams: every matrix weight is a
    /// `<tensor>.codes` U8 [rows, k/2] tensor (two NF4 level indices per byte,
    /// low nibble first) plus a `<tensor>.scales` F16 [rows, k/128] tensor.
    /// Norm and convolution-kernel roles stay dense.
    Nf4V1,
    /// Signed byte codes U8 [rows, k] in two's-complement order, with
    /// F16 [rows, k/128] scales. The value -128 is reserved.
    Int8V1,
    /// `minifield.mixed.v1`: per-tensor quantization declared in the
    /// `tensor_quantization` metadata map. Listed tensors carry their named
    /// scheme (`ternary-v1`, `nf4-v1`); unlisted matmul roles stay dense.
    MixedV1,
}

impl WeightFormat {
    /// Whether matmul roles are stored as packed code/scale split streams.
    /// Mixed bundles answer per role instead; see
    /// [`ModelWeightPlan::role_quant`].
    #[must_use]
    pub const fn is_packed(self) -> bool {
        matches!(self, Self::TernaryV1 | Self::Nf4V1 | Self::Int8V1)
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ModelWeightRole {
    TokenEmbedding,
    TiedLmHead,
    UntiedLmHead,
    ClassificationHead,
    EmbeddingNorm,
    EmbeddingNormBias,
    MemoryProjection,
    Layer { index: usize, role: LayerWeightRole },
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum LayerWeightRole {
    ConvKernel,
    ConvInProjection,
    ConvOutProjection,
    QueryNorm,
    KeyNorm,
    QueryProjection,
    KeyProjection,
    ValueProjection,
    OutputProjection,
    FfnW1,
    FfnW2,
    FfnW3,
    FfnNorm,
    OperatorNorm,
    PostOperatorNorm,
    PostFfnNorm,
    AttentionGate,
    DeltaQkv,
    DeltaGate,
    DeltaStep,
    DeltaMix,
    DeltaOut,
    DeltaConv,
    DeltaNorm,
    DeltaLogRate,
    DeltaStepBias,
    Router,
    SharedGate,
    ExpertsW1,
    ExpertsW3,
    ExpertsW2,
    LeadingNorm,
    LeadingW1,
    LeadingW2,
    LeadingW3,
    LeadingBias1,
    LeadingBias2,
    LeadingBias3,
    FfnBias1,
    FfnBias2,
    FfnBias3,
    OperatorNormBias,
    FfnNormBias,
    QueryBias,
    ValueBias,
    OutputBias,
    ConvNorm,
    ConvInBias,
    ConvOutBias,
    ConvParameters,
    CrossNorm,
    CrossQueryNorm,
    CrossKeyNorm,
    CrossQuery,
    CrossKey,
    CrossValue,
    CrossOutput,
}

impl LayerWeightRole {
    fn suffix(self) -> &'static str {
        match self {
            LayerWeightRole::ConvKernel => "conv.kernel",
            LayerWeightRole::ConvInProjection => "conv.in_projection",
            LayerWeightRole::ConvOutProjection => "conv.out_projection",
            LayerWeightRole::QueryNorm => "attention.q_norm",
            LayerWeightRole::KeyNorm => "attention.k_norm",
            LayerWeightRole::QueryProjection => "attention.q_projection",
            LayerWeightRole::KeyProjection => "attention.k_projection",
            LayerWeightRole::ValueProjection => "attention.v_projection",
            LayerWeightRole::OutputProjection => "attention.out_projection",
            LayerWeightRole::AttentionGate => "attention.gate_projection",
            LayerWeightRole::DeltaQkv => "delta.qkv",
            LayerWeightRole::DeltaGate => "delta.gate",
            LayerWeightRole::DeltaStep => "delta.step",
            LayerWeightRole::DeltaMix => "delta.mix",
            LayerWeightRole::DeltaOut => "delta.out",
            LayerWeightRole::DeltaConv => "delta.conv",
            LayerWeightRole::DeltaNorm => "delta.norm",
            LayerWeightRole::DeltaLogRate => "delta.log_rate",
            LayerWeightRole::DeltaStepBias => "delta.step_bias",
            LayerWeightRole::Router => "feed_forward.router",
            LayerWeightRole::SharedGate => "feed_forward.shared_gate",
            LayerWeightRole::ExpertsW1 => "feed_forward.experts.w1",
            LayerWeightRole::ExpertsW3 => "feed_forward.experts.w3",
            LayerWeightRole::ExpertsW2 => "feed_forward.experts.w2",
            LayerWeightRole::LeadingNorm => "leading_norm.weight",
            LayerWeightRole::LeadingW1 => "leading_ffn.w1.weight",
            LayerWeightRole::LeadingW2 => "leading_ffn.w2.weight",
            LayerWeightRole::LeadingW3 => "leading_ffn.w3.weight",
            LayerWeightRole::LeadingBias1 => "leading_ffn.w1.bias",
            LayerWeightRole::LeadingBias2 => "leading_ffn.w2.bias",
            LayerWeightRole::LeadingBias3 => "leading_ffn.w3.bias",
            LayerWeightRole::FfnBias1 => "feed_forward.w1.bias",
            LayerWeightRole::FfnBias2 => "feed_forward.w2.bias",
            LayerWeightRole::FfnBias3 => "feed_forward.w3.bias",
            LayerWeightRole::OperatorNormBias => "operator_norm.bias",
            LayerWeightRole::FfnNormBias => "ffn_norm.bias",
            LayerWeightRole::QueryBias => "self_attn.q_proj.bias",
            LayerWeightRole::ValueBias => "self_attn.v_proj.bias",
            LayerWeightRole::OutputBias => "self_attn.out_proj.bias",
            LayerWeightRole::ConvNorm => "conv_norm.weight",
            LayerWeightRole::ConvInBias => "conv.in_proj.bias",
            LayerWeightRole::ConvOutBias => "conv.out_proj.bias",
            LayerWeightRole::ConvParameters => "conv.parameters",
            LayerWeightRole::CrossNorm => "cross_norm.weight",
            LayerWeightRole::CrossQueryNorm => "cross_attn.q_norm.weight",
            LayerWeightRole::CrossKeyNorm => "cross_attn.k_norm.weight",
            LayerWeightRole::CrossQuery => "cross_attn.q_proj.weight",
            LayerWeightRole::CrossKey => "cross_attn.k_proj.weight",
            LayerWeightRole::CrossValue => "cross_attn.v_proj.weight",
            LayerWeightRole::CrossOutput => "cross_attn.out_proj.weight",
            LayerWeightRole::FfnW1 => "ffn.w1",
            LayerWeightRole::FfnW2 => "ffn.w2",
            LayerWeightRole::FfnW3 => "ffn.w3",
            LayerWeightRole::FfnNorm => "ffn_norm",
            LayerWeightRole::OperatorNorm => "operator_norm",
            LayerWeightRole::PostOperatorNorm => "post_operator_norm",
            LayerWeightRole::PostFfnNorm => "post_ffn_norm",
        }
    }
}

impl LayerWeightRole {
    fn allows_native_dense(self) -> bool {
        matches!(
            self,
            Self::ConvInProjection
                | Self::ConvOutProjection
                | Self::QueryProjection
                | Self::KeyProjection
                | Self::ValueProjection
                | Self::OutputProjection
                | Self::AttentionGate
                | Self::DeltaQkv
                | Self::DeltaGate
                | Self::DeltaOut
                | Self::FfnW1
                | Self::FfnW2
                | Self::FfnW3
                | Self::LeadingW1
                | Self::LeadingW2
                | Self::LeadingW3
                | Self::CrossQuery
                | Self::CrossKey
                | Self::CrossValue
                | Self::CrossOutput
        )
    }
}

impl ModelWeightRole {
    fn allows_native_dense(self) -> bool {
        match self {
            Self::TokenEmbedding
            | Self::TiedLmHead
            | Self::UntiedLmHead
            | Self::ClassificationHead
            | Self::MemoryProjection => true,
            Self::EmbeddingNorm | Self::EmbeddingNormBias => false,
            Self::Layer { role, .. } => role.allows_native_dense(),
        }
    }

    fn dense_layout(self, storage: StorageDType) -> WeightLayout {
        if matches!(
            self,
            Self::Layer {
                role: LayerWeightRole::ConvKernel | LayerWeightRole::DeltaConv,
                ..
            }
        ) {
            WeightLayout::ConvHiddenSingletonWidth
        } else if self.allows_native_dense()
            && matches!(storage, StorageDType::F16 | StorageDType::BF16)
        {
            WeightLayout::Dense16
        } else {
            WeightLayout::Identity
        }
    }

    fn lm_head(tied: bool) -> (Self, &'static str) {
        if tied {
            (Self::TiedLmHead, TOKEN_EMBEDDING)
        } else {
            (Self::UntiedLmHead, "lm_head")
        }
    }

    /// Logical spelling is used only during planning, never in the recorder.
    fn logical_name(self, prefix: &str) -> String {
        let suffix = match self {
            Self::TokenEmbedding => EMBEDDING_ROLE,
            Self::TiedLmHead => TIED_HEAD_ROLE,
            Self::UntiedLmHead => "untied_lm_head",
            Self::ClassificationHead => "classification_head",
            Self::EmbeddingNorm => "embedding_norm",
            Self::EmbeddingNormBias => "embedding_norm.bias",
            Self::MemoryProjection => "memory_projection",
            Self::Layer { index, role } => {
                let suffix = role.suffix();
                return format!("{prefix}layer.{index}.{suffix}");
            }
        };
        format!("{prefix}{suffix}")
    }
}

impl From<SequenceStorageDType> for StorageDType {
    fn from(dtype: SequenceStorageDType) -> Self {
        match dtype {
            SequenceStorageDType::F32 => Self::F32,
            SequenceStorageDType::BF16 => Self::BF16,
            SequenceStorageDType::F16 => Self::F16,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PlannedRole {
    first: usize,
    format: WeightFormat,
}

/// Exact physical inventory derived from one validated component.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelWeightPlan {
    pub(crate) branches: Branches,
    stage_start: usize,
    global_layers: usize,
    config: SequenceModelConfig,
    format: WeightFormat,
    plan: WeightPlan,
    roles: HashMap<ModelWeightRole, PlannedRole>,
}

pub(super) type DenseDtypeResolver<'a> = &'a dyn Fn(&str) -> Option<StorageDType>;

struct Inventory<'a> {
    prefix: &'a str,
    dtype: StorageDType,
    format: WeightFormat,
    overrides: &'a HashMap<String, WeightFormat>,
    dense_dtype: Option<DenseDtypeResolver<'a>>,
    branches: Branches,
    requirements: Vec<WeightRequirement>,
    roles: HashMap<ModelWeightRole, PlannedRole>,
}

impl Inventory<'_> {
    fn resolved_storage(&self, physical: &str) -> Result<StorageDType> {
        let storage = self
            .dense_dtype
            .and_then(|resolve| resolve(physical))
            .unwrap_or(self.dtype);
        if storage == StorageDType::U8 {
            return Err(ExecutorError::InvalidDType(
                "dense weight requires floating storage",
            ));
        }
        if self.branches == Branches::Append && storage != StorageDType::F32 {
            return Err(ExecutorError::InvalidDType(
                "append attention requires F32 weights",
            ));
        }
        Ok(storage)
    }

    fn add_dense(&mut self, role: ModelWeightRole, physical: &str, shape: &[u64]) -> Result<()> {
        let storage = self.resolved_storage(physical)?;
        let first = self.requirements.len();
        push(
            &mut self.requirements,
            &role.logical_name(self.prefix),
            physical,
            storage,
            shape,
            role.dense_layout(storage),
            None,
        )?;
        self.roles.insert(
            role,
            PlannedRole {
                first,
                format: WeightFormat::Dense,
            },
        );
        Ok(())
    }

    fn matrix_format(&self, role: ModelWeightRole, name: &str) -> Result<WeightFormat> {
        use LayerWeightRole as R;
        if let ModelWeightRole::Layer {
            role: R::DeltaStep | R::DeltaMix | R::Router | R::SharedGate,
            ..
        } = role
        {
            if self
                .overrides
                .get(name)
                .is_some_and(|&f| f != WeightFormat::Dense)
            {
                return Err(ExecutorError::InvalidLayout(
                    "control weights must be dense",
                ));
            }
            return Ok(WeightFormat::Dense);
        }
        let format = matmul_format(self.format, self.overrides, name);
        if let ModelWeightRole::Layer {
            role: R::ExpertsW1 | R::ExpertsW3 | R::ExpertsW2,
            ..
        } = role
            && !matches!(format, WeightFormat::Dense | WeightFormat::Nf4V1)
        {
            return Err(ExecutorError::Unsupported(
                "expert banks require dense or NF4 weights",
            ));
        }
        Ok(format)
    }

    fn add(&mut self, role: ModelWeightRole, name: &str, shape: &[u64]) -> Result<()> {
        let suffix = if role == ModelWeightRole::EmbeddingNormBias {
            "bias"
        } else {
            "weight"
        };
        let physical = format!("{}{name}.{suffix}", self.prefix);
        if shape.len() != 2 || role == ModelWeightRole::ClassificationHead {
            return self.add_dense(role, &physical, shape);
        }

        let first = self.requirements.len();
        let format = self.matrix_format(role, &physical)?;
        let tied = (role == ModelWeightRole::TiedLmHead)
            .then(|| ModelWeightRole::TokenEmbedding.logical_name(self.prefix));
        let (storage, layout) = if format != WeightFormat::Dense {
            // Packed requirements use their own code and scale storage.
            (self.dtype, WeightLayout::Identity)
        } else if tied.is_some() {
            let embedding = &self.requirements[self.roles[&ModelWeightRole::TokenEmbedding].first];
            (embedding.storage_dtype, embedding.layout)
        } else {
            let storage = self.resolved_storage(&physical)?;
            (storage, role.dense_layout(storage))
        };
        emit_matmul(
            &mut self.requirements,
            format,
            &role.logical_name(self.prefix),
            &physical,
            storage,
            shape,
            tied.as_deref(),
            layout,
        )?;
        self.roles.insert(role, PlannedRole { first, format });
        Ok(())
    }

    fn layer(
        &mut self,
        config: &SequenceModelConfig,
        index: usize,
        branches: Branches,
    ) -> Result<()> {
        use LayerWeightRole as R;

        let hidden = u64::from(config.hidden_size);
        let intermediate = u64::from(config.effective_intermediate_size);
        let mut add = |role, suffix: &str, shape: &[u64]| {
            self.add(
                ModelWeightRole::Layer { index, role },
                &format!("model.layers.{index}.{suffix}"),
                shape,
            )
        };
        let block = config.block(index)?;
        match block.mixer {
            Mixer::ShortConv => {
                let width = config
                    .conv_width
                    .ok_or(ExecutorError::InvalidShape("missing convolution width"))?;
                add(R::ConvKernel, "conv.conv", &[hidden, 1, u64::from(width)])?;
                add(R::ConvInProjection, "conv.in_proj", &[3 * hidden, hidden])?;
                add(R::ConvOutProjection, "conv.out_proj", &[hidden, hidden])?;
            }
            Mixer::GatedDelta(spec) => {
                let channels = spec.channels();
                let values = spec.value().packed_width()?;
                let heads = u64::from(spec.value().heads());
                let mut delta = |role: R, shape: &[u64]| add(role, role.suffix(), shape);
                delta(R::DeltaQkv, &[channels, hidden])?;
                delta(R::DeltaGate, &[values, hidden])?;
                delta(R::DeltaStep, &[heads, hidden])?;
                delta(R::DeltaMix, &[heads, hidden])?;
                delta(R::DeltaOut, &[hidden, values])?;
                delta(R::DeltaConv, &[channels, 1, u64::from(spec.taps())])?;
                delta(R::DeltaNorm, &[u64::from(spec.value().head_dim())])?;
                delta(R::DeltaLogRate, &[heads])?;
                delta(R::DeltaStepBias, &[heads])?;
            }
            Mixer::Full { gate, .. } | Mixer::Sliding { gate, .. } => {
                let heads = u64::from(config.attention_heads);
                let dim = u64::from(config.head_dim);
                let query = heads * dim;
                let kv = u64::from(config.key_value_heads) * dim;
                if config.qk_norm {
                    add(R::QueryNorm, "self_attn.q_layernorm", &[dim])?;
                    add(R::KeyNorm, "self_attn.k_layernorm", &[dim])?;
                }
                add(R::QueryProjection, "self_attn.q_proj", &[query, hidden])?;
                add(R::KeyProjection, "self_attn.k_proj", &[kv, hidden])?;
                add(R::ValueProjection, "self_attn.v_proj", &[kv, hidden])?;
                add(R::OutputProjection, "self_attn.out_proj", &[hidden, query])?;
                if gate != Gate::None {
                    let width = if gate == Gate::Head { heads } else { query };
                    add(R::AttentionGate, "self_attn.gate_proj", &[width, hidden])?;
                }
            }
        }
        add(R::FfnW1, "feed_forward.w1", &[intermediate, hidden])?;
        add(R::FfnW2, "feed_forward.w2", &[hidden, intermediate])?;
        if branches != Branches::Append {
            add(R::FfnW3, "feed_forward.w3", &[intermediate, hidden])?;
        }
        if let FeedForward::RoutedShared(spec) = block.ffn {
            let experts = u64::from(spec.experts());
            let width = u64::from(spec.width());
            let mut routed = |role: R, shape: &[u64]| add(role, role.suffix(), shape);
            routed(R::Router, &[experts, hidden])?;
            routed(R::SharedGate, &[1, hidden])?;
            routed(R::ExpertsW1, &[experts * width, hidden])?;
            routed(R::ExpertsW3, &[experts * width, hidden])?;
            routed(R::ExpertsW2, &[experts * hidden, width])?;
        }
        add(R::FfnNorm, "ffn_norm", &[hidden])?;
        add(R::OperatorNorm, "operator_norm", &[hidden])?;
        if config.norm_style == NormStyle::SandwichNorm {
            add(R::PostOperatorNorm, "post_operator_norm", &[hidden])?;
            add(R::PostFfnNorm, "post_ffn_norm", &[hidden])?;
        }
        Ok(())
    }
}

impl ModelWeightPlan {
    pub(crate) fn bitplane_request(&self, policy: BitplaneHeadPolicy) -> Option<HeadRequest> {
        let BitplaneHeadPolicy::Auto { expected_rows } = policy else {
            return None;
        };
        if !BitplaneSpec::eligible(
            u64::from(self.config.vocab_size),
            u64::from(self.config.hidden_size),
        ) {
            return None;
        }
        let role = ModelWeightRole::lm_head(self.config.tie_embedding).0;
        let binding = self.roles.get(&role)?;
        if self.role_quant(role) != WeightFormat::Int8V1 {
            return None;
        }
        let requirements = &self.plan.requirements;
        Some(HeadRequest {
            roles: [
                requirements[binding.first].role.clone(),
                requirements[binding.first + 1].role.clone(),
            ],
            expected_rows,
        })
    }

    pub fn from_config(config: SequenceModelConfig) -> Result<Self> {
        Self::from_config_with_format(config, WeightFormat::Dense)
    }

    pub fn from_config_with_format(
        config: SequenceModelConfig,
        format: WeightFormat,
    ) -> Result<Self> {
        Self::from_config_with_quantization(config, format, &HashMap::new())
    }

    pub fn from_config_with_quantization(
        config: SequenceModelConfig,
        format: WeightFormat,
        overrides: &HashMap<String, WeightFormat>,
    ) -> Result<Self> {
        Self::from_config_with_quantization_and_dtype(config, format, overrides, None)
    }

    fn from_config_with_quantization_and_dtype(
        config: SequenceModelConfig,
        format: WeightFormat,
        overrides: &HashMap<String, WeightFormat>,
        dense_dtype: Option<DenseDtypeResolver<'_>>,
    ) -> Result<Self> {
        let plan = Self::build_with_dtype(
            config,
            "",
            format,
            overrides,
            true,
            Branches::Standard,
            dense_dtype,
        )?;
        plan.plan.validate_quantization(overrides)?;
        Ok(plan)
    }

    /// Construct a scoped plan. Declarations for siblings are checked against the
    /// combined inventory by the loader, not against this component in isolation.
    pub fn for_component(
        config: SequenceModelConfig,
        prefix: &str,
        format: WeightFormat,
        overrides: &HashMap<String, WeightFormat>,
    ) -> Result<Self> {
        Self::build(config, prefix, format, overrides, true, Branches::Standard)
    }

    pub(crate) fn build(
        config: SequenceModelConfig,
        prefix: &str,
        format: WeightFormat,
        overrides: &HashMap<String, WeightFormat>,
        with_output: bool,
        branches: Branches,
    ) -> Result<Self> {
        Self::build_with_dtype(
            config,
            prefix,
            format,
            overrides,
            with_output,
            branches,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_with_dtype(
        config: SequenceModelConfig,
        prefix: &str,
        format: WeightFormat,
        overrides: &HashMap<String, WeightFormat>,
        with_output: bool,
        branches: Branches,
        dense_dtype: Option<DenseDtypeResolver<'_>>,
    ) -> Result<Self> {
        branches.validate(&config, format)?;
        if !prefix.is_empty() && !prefix.ends_with('.') {
            return Err(ExecutorError::InvalidArgument(
                "component prefix must end with a dot",
            ));
        }
        let dtype = StorageDType::from(config.weight_storage_dtype);
        let mut inventory = Inventory {
            prefix,
            dtype,
            format,
            overrides,
            dense_dtype,
            branches,
            requirements: Vec::new(),
            roles: HashMap::new(),
        };
        let hidden = u64::from(config.hidden_size);
        let vocab = u64::from(config.vocab_size);
        if vocab != 0 {
            let shape = [vocab, hidden];
            inventory.add(ModelWeightRole::TokenEmbedding, TOKEN_EMBEDDING, &shape)?;
            if with_output && config.num_labels.is_none() {
                let (role, name) = ModelWeightRole::lm_head(config.tie_embedding);
                inventory.add(role, name, &shape)?;
            }
        }
        inventory.add(
            ModelWeightRole::EmbeddingNorm,
            "model.embedding_norm",
            &[hidden],
        )?;
        if branches == Branches::Append {
            inventory.add(
                ModelWeightRole::EmbeddingNormBias,
                "model.embedding_norm",
                &[hidden],
            )?;
        }
        for index in 0..config.layers.len() {
            inventory.layer(&config, index, branches)?;
            inventory.branches(&config, index, branches)?;
        }
        if let Branches::Cross { source_width, .. } = branches {
            inventory.add(
                ModelWeightRole::MemoryProjection,
                "model.memory_proj",
                &[hidden, u64::from(source_width)],
            )?;
        }
        if let Some(classes) = config.num_labels {
            inventory.add(
                ModelWeightRole::ClassificationHead,
                "classification_head",
                &[u64::from(classes), hidden],
            )?;
        }
        if branches != Branches::Standard && inventory.roles.values().any(|r| r.format.is_packed())
        {
            return Err(ExecutorError::Unsupported(
                "additional branches require dense weights",
            ));
        }
        Ok(Self {
            branches,
            stage_start: 0,
            global_layers: config.layers.len(),
            config,
            format,
            plan: WeightPlan {
                config_name: CONFIG_NAME.to_owned(),
                requirements: inventory.requirements,
            },
            roles: inventory.roles,
        })
    }

    pub(crate) fn pointer_backbone(
        config: SequenceModelConfig,
        format: WeightFormat,
        overrides: &HashMap<String, WeightFormat>,
    ) -> Result<Self> {
        Self::pointer_backbone_with_dtype(config, format, overrides, None)
    }

    pub(super) fn pointer_backbone_with_dtype(
        config: SequenceModelConfig,
        format: WeightFormat,
        overrides: &HashMap<String, WeightFormat>,
        dense_dtype: Option<DenseDtypeResolver<'_>>,
    ) -> Result<Self> {
        if config.num_labels.is_some() || config.vocab_size == 0 {
            return Err(ExecutorError::InvalidArgument(
                "pointer backbone requires token embeddings and no classifier",
            ));
        }
        Self::build_with_dtype(
            config,
            "",
            format,
            overrides,
            false,
            Branches::Standard,
            dense_dtype,
        )
    }

    pub(super) fn add_pointer_projection(
        &mut self,
        role: &str,
        width: u32,
        dense_dtype: Option<DenseDtypeResolver<'_>>,
    ) -> Result<()> {
        let tensor_name = format!("{role}.weight");
        let dtype = dense_dtype
            .and_then(|resolve| resolve(&tensor_name))
            .unwrap_or_else(|| StorageDType::from(self.config.weight_storage_dtype));
        let layout = match dtype {
            StorageDType::F16 | StorageDType::BF16 => WeightLayout::Dense16,
            StorageDType::F32 => WeightLayout::Identity,
            StorageDType::U8 => {
                return Err(ExecutorError::InvalidDType(
                    "pointer projection requires floating storage",
                ));
            }
        };
        push(
            &mut self.plan.requirements,
            role,
            &tensor_name,
            dtype,
            &[u64::from(width), u64::from(self.config.hidden_size)],
            layout,
            None,
        )
    }

    pub fn from_config_classifier(config: SequenceModelConfig, classes: u32) -> Result<Self> {
        Self::from_config_classifier_with_format(config, classes, WeightFormat::Dense)
    }

    pub fn from_config_classifier_with_format(
        config: SequenceModelConfig,
        classes: u32,
        format: WeightFormat,
    ) -> Result<Self> {
        Self::from_config_classifier_with_quantization(config, classes, format, &HashMap::new())
    }

    pub fn from_config_classifier_with_quantization(
        config: SequenceModelConfig,
        classes: u32,
        format: WeightFormat,
        overrides: &HashMap<String, WeightFormat>,
    ) -> Result<Self> {
        Self::from_config_classifier_with_quantization_and_dtype(
            config, classes, format, overrides, None,
        )
    }

    fn from_config_classifier_with_quantization_and_dtype(
        mut config: SequenceModelConfig,
        classes: u32,
        format: WeightFormat,
        overrides: &HashMap<String, WeightFormat>,
        dense_dtype: Option<DenseDtypeResolver<'_>>,
    ) -> Result<Self> {
        if config
            .num_labels
            .is_some_and(|declared| declared != classes)
        {
            return Err(ExecutorError::InvalidShape(
                "classifier width differs from num_labels",
            ));
        }
        config.num_labels = Some(classes);
        Self::from_config_with_quantization_and_dtype(config, format, overrides, dense_dtype)
    }

    #[must_use]
    pub fn config(&self) -> &SequenceModelConfig {
        &self.config
    }

    #[must_use]
    pub const fn classes(&self) -> Option<u32> {
        self.config.num_labels
    }

    #[must_use]
    pub const fn format(&self) -> WeightFormat {
        self.format
    }

    #[must_use]
    pub fn role_quant(&self, role: ModelWeightRole) -> WeightFormat {
        self.roles
            .get(&role)
            .map_or(WeightFormat::Dense, |role| role.format)
    }

    #[must_use]
    pub fn has_packed(&self) -> bool {
        self.roles.values().any(|role| role.format.is_packed())
    }

    #[must_use]
    pub fn generic_plan(&self) -> &WeightPlan {
        &self.plan
    }

    #[must_use]
    pub fn physical_tensor_count(&self) -> usize {
        self.plan.physical_count()
    }

    pub fn physical_parameter_count(&self) -> Result<u64> {
        self.plan.physical_parameter_count()
    }

    pub fn validate_parsed_asset(
        &self,
        parsed: &ParsedAsset,
        limits: LoaderLimits,
    ) -> Result<Vec<TensorBinding>> {
        validate_asset_manifest(
            &parsed.as_manifest(CONFIG_NAME),
            CONFIG_NAME,
            &self.plan.manifest_requirements(),
            AssetLimits {
                max_asset_bytes: limits.max_asset_bytes,
                max_tensor_bytes: limits.max_source_tensor_bytes,
                max_tensors: limits.max_tensors,
            },
        )
    }

    pub(crate) fn bind<Buffer>(
        &self,
        inner: TypedWeights<Buffer>,
    ) -> Result<ModelTypedWeights<Buffer>> {
        inner.validate_plan(&self.plan)?;
        let mut roles = HashMap::with_capacity(self.roles.len());
        let index = |offset: usize| inner.index_for_role(&self.plan.requirements[offset].role);
        for (&role, planned) in &self.roles {
            let first = index(planned.first)?;
            let scales = if planned.format.is_packed() {
                Some(index(planned.first + 1)?)
            } else {
                None
            };
            roles.insert(
                role,
                BoundRole {
                    first,
                    scales,
                    format: planned.format,
                },
            );
        }
        Ok(ModelTypedWeights {
            branches: self.branches,
            stage_start: self.stage_start,
            global_layers: self.global_layers,
            config: self.config.clone(),
            format: self.format,
            has_packed: self.has_packed(),
            roles,
            inner,
        })
    }
}

pub(crate) fn push(
    requirements: &mut Vec<WeightRequirement>,
    role: &str,
    tensor_name: &str,
    storage_dtype: StorageDType,
    dimensions: &[u64],
    layout: WeightLayout,
    tied_to_role: Option<&str>,
) -> Result<()> {
    if requirements.len() >= MAX_TENSOR_REQUIREMENTS {
        return Err(ExecutorError::ResourceLimit(
            "weight plan exceeds portable role limit",
        ));
    }
    let shape = minifield_engine_api::Shape::new(dimensions)?;
    let bytes = shape
        .element_count()?
        .checked_mul(storage_dtype.uploaded_byte_width())
        .ok_or(ExecutorError::Overflow(
            "uploaded tensor size overflows u64",
        ))?;
    usize::try_from(bytes)
        .map_err(|_| ExecutorError::Overflow("uploaded tensor size exceeds usize"))?;
    requirements.push(WeightRequirement {
        role: role.to_owned(),
        tensor_name: tensor_name.to_owned(),
        storage_dtype,
        source_shape: shape,
        layout,
        tied_to_role: tied_to_role.map(str::to_owned),
    });
    Ok(())
}

fn matmul_format(
    format: WeightFormat,
    overrides: &HashMap<String, WeightFormat>,
    name: &str,
) -> WeightFormat {
    overrides
        .get(name)
        .copied()
        .unwrap_or(if format == WeightFormat::MixedV1 {
            WeightFormat::Dense
        } else {
            format
        })
}

/// Emit one dense requirement or the packed split-stream pair for the plan's
/// stored format. Packed roles keep the base name as a prefix: `<role>.codes`
/// is U8 `[rows, k/weights_per_byte]` (four ternary weights per byte for
/// `minifield.ternary.v1`, two NF4 weights per byte for `minifield.nf4.v1`)
/// and `<role>.scales` is F16 `[rows, k/128]`, where `[rows, k]` is the dense
/// operator shape.
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_matmul(
    requirements: &mut Vec<WeightRequirement>,
    format: WeightFormat,
    overrides: &HashMap<String, WeightFormat>,
    quant_by_role: &mut HashMap<Box<str>, WeightFormat>,
    role: &str,
    tensor_name: &str,
    storage_dtype: StorageDType,
    dimensions: &[u64],
    tied_to_role: Option<&str>,
) -> Result<()> {
    let quant = matmul_format(format, overrides, tensor_name);
    let dense_layout = if quant == WeightFormat::Dense
        && matches!(storage_dtype, StorageDType::F16 | StorageDType::BF16)
    {
        WeightLayout::Dense16
    } else {
        WeightLayout::Identity
    };
    emit_matmul(
        requirements,
        quant,
        role,
        tensor_name,
        storage_dtype,
        dimensions,
        tied_to_role,
        dense_layout,
    )?;
    quant_by_role.insert(role.into(), quant);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_matmul(
    requirements: &mut Vec<WeightRequirement>,
    quant: WeightFormat,
    role: &str,
    tensor_name: &str,
    storage_dtype: StorageDType,
    dimensions: &[u64],
    tied_to_role: Option<&str>,
    dense_layout: WeightLayout,
) -> Result<()> {
    if dimensions.len() != 2 || dimensions.contains(&0) {
        return Err(ExecutorError::InvalidShape(
            "matrix weights require two positive dimensions",
        ));
    }
    if quant == WeightFormat::Dense {
        return push(
            requirements,
            role,
            tensor_name,
            storage_dtype,
            dimensions,
            dense_layout,
            tied_to_role,
        );
    }
    let (layout, group_bytes) = WeightLayout::for_codes(quant)?;
    let (rows, columns) = (dimensions[0], dimensions[1]);
    if !columns.is_multiple_of(128) {
        return Err(ExecutorError::InvalidShape(
            "packed weight input width must be a multiple of 128",
        ));
    }
    let tied_codes = tied_to_role.map(|tied| format!("{tied}.codes"));
    let tied_scales = tied_to_role.map(|tied| format!("{tied}.scales"));
    push(
        requirements,
        &format!("{role}.codes"),
        &format!("{tensor_name}.codes"),
        StorageDType::U8,
        &[rows, (columns / 128) * group_bytes],
        layout,
        tied_codes.as_deref(),
    )?;
    push(
        requirements,
        &format!("{role}.scales"),
        &format!("{tensor_name}.scales"),
        StorageDType::F16,
        &[rows, columns / 128],
        WeightLayout::Identity,
        tied_scales.as_deref(),
    )
}

#[derive(Clone, Debug, PartialEq)]
pub struct ModelLoadRequest {
    request: LoadRequest,
    plan: ModelWeightPlan,
    checked_header: Option<CheckedHeader>,
    quantization: HashMap<String, WeightFormat>,
}

impl ModelLoadRequest {
    /// Discover storage and any independent classifier from one checked header.
    /// An explicit output width must agree with both the header and the configuration.
    /// The supplied bytes determine the asset length. Loading still checks the
    /// provider's header and complete asset against the expected identities.
    pub fn discover(
        config_bytes: Vec<u8>,
        expected_config_sha256: [u8; 32],
        asset: &[u8],
        expected_asset_sha256: [u8; 32],
        limits: LoaderLimits,
        classes: Option<u32>,
    ) -> Result<Self> {
        let stored = inspect(config_bytes.len(), asset, limits)?;
        let size = stored.header.parsed.asset_bytes;
        let classifier = stored
            .header
            .parsed
            .tensors
            .iter()
            .find(|tensor| tensor.name == "classification_head.weight");
        let classes = if let Some(head) = classifier {
            let rows = u32::try_from(head.source_shape.dim(0)?)
                .map_err(|_| ExecutorError::InvalidShape("classifier width exceeds u32"))?;
            if head.source_shape.rank() != 2 || classes.is_some_and(|declared| declared != rows) {
                return Err(ExecutorError::InvalidShape(
                    "classifier shape conflicts with declared output width",
                ));
            }
            Some(rows)
        } else {
            classes
        };
        limits.config_size(config_bytes.len())?;
        let config = parse_sequence_config(&config_bytes)?;
        let resolve = |name: &str| stored.dense_dtypes.get(name).copied();
        let plan = match classes {
            Some(classes) => ModelWeightPlan::from_config_classifier_with_quantization_and_dtype(
                config,
                classes,
                stored.format,
                &stored.quantization,
                Some(&resolve),
            )?,
            None => ModelWeightPlan::from_config_with_quantization_and_dtype(
                config,
                stored.format,
                &stored.quantization,
                Some(&resolve),
            )?,
        };
        let mut request = Self {
            request: LoadRequest {
                config_name: CONFIG_NAME.to_owned(),
                config_bytes,
                expected_config_sha256,
                declared_asset_bytes: size,
                expected_asset_sha256,
                plan: plan.plan.clone(),
                limits,
            },
            plan,
            checked_header: None,
            quantization: stored.quantization.clone(),
        };
        if let Some(head) = classifier
            && head.source_shape.dim(1)? != u64::from(request.plan.config.hidden_size)
        {
            return Err(ExecutorError::InvalidShape(
                "classifier input width differs from hidden size",
            ));
        }
        request.checked_header = Some(stored.header);
        Ok(request)
    }

    /// Per-tensor storage declarations used to construct this request's plan.
    #[must_use]
    pub fn quantization(&self) -> &HashMap<String, WeightFormat> {
        &self.quantization
    }

    /// Build a request for a dense F32/BF16 asset.
    pub fn new(
        config_bytes: Vec<u8>,
        expected_config_sha256: [u8; 32],
        declared_asset_bytes: u64,
        expected_asset_sha256: [u8; 32],
        limits: LoaderLimits,
    ) -> Result<Self> {
        Self::new_with_format(
            config_bytes,
            expected_config_sha256,
            declared_asset_bytes,
            expected_asset_sha256,
            limits,
            WeightFormat::Dense,
        )
    }

    /// Build a request whose requirement inventory matches the asset's stored
    /// format (dense or `minifield.ternary.v1` split streams).
    pub fn new_with_format(
        config_bytes: Vec<u8>,
        expected_config_sha256: [u8; 32],
        declared_asset_bytes: u64,
        expected_asset_sha256: [u8; 32],
        limits: LoaderLimits,
        format: WeightFormat,
    ) -> Result<Self> {
        Self::new_with_quantization(
            config_bytes,
            expected_config_sha256,
            declared_asset_bytes,
            expected_asset_sha256,
            limits,
            format,
            &HashMap::new(),
        )
    }

    /// Build a request whose inventory matches the asset's stored format plus
    /// its `tensor_quantization` overrides.
    pub fn new_with_quantization(
        config_bytes: Vec<u8>,
        expected_config_sha256: [u8; 32],
        declared_asset_bytes: u64,
        expected_asset_sha256: [u8; 32],
        limits: LoaderLimits,
        format: WeightFormat,
        quantization: &HashMap<String, WeightFormat>,
    ) -> Result<Self> {
        limits.config_size(config_bytes.len())?;
        let config = parse_sequence_config(&config_bytes)?;
        let plan = ModelWeightPlan::from_config_with_quantization(config, format, quantization)?;
        Ok(Self {
            request: LoadRequest {
                config_name: CONFIG_NAME.to_owned(),
                config_bytes,
                expected_config_sha256,
                declared_asset_bytes,
                expected_asset_sha256,
                plan: plan.plan.clone(),
                limits,
            },
            plan,
            checked_header: None,
            quantization: quantization.clone(),
        })
    }

    /// Load classifier weights without changing the input vocabulary.
    pub fn new_classifier(
        config_bytes: Vec<u8>,
        expected_config_sha256: [u8; 32],
        declared_asset_bytes: u64,
        expected_asset_sha256: [u8; 32],
        limits: LoaderLimits,
        classes: u32,
    ) -> Result<Self> {
        Self::new_classifier_with_format(
            config_bytes,
            expected_config_sha256,
            declared_asset_bytes,
            expected_asset_sha256,
            limits,
            classes,
            WeightFormat::Dense,
        )
    }

    /// Load classifier weights in the given stored format.
    pub fn new_classifier_with_format(
        config_bytes: Vec<u8>,
        expected_config_sha256: [u8; 32],
        declared_asset_bytes: u64,
        expected_asset_sha256: [u8; 32],
        limits: LoaderLimits,
        classes: u32,
        format: WeightFormat,
    ) -> Result<Self> {
        Self::new_classifier_with_quantization(
            config_bytes,
            expected_config_sha256,
            declared_asset_bytes,
            expected_asset_sha256,
            limits,
            classes,
            format,
            &HashMap::new(),
        )
    }

    /// Load classifier weights matching the asset's stored format plus
    /// `tensor_quantization` overrides.
    #[allow(clippy::too_many_arguments)]
    pub fn new_classifier_with_quantization(
        config_bytes: Vec<u8>,
        expected_config_sha256: [u8; 32],
        declared_asset_bytes: u64,
        expected_asset_sha256: [u8; 32],
        limits: LoaderLimits,
        classes: u32,
        format: WeightFormat,
        quantization: &HashMap<String, WeightFormat>,
    ) -> Result<Self> {
        limits.config_size(config_bytes.len())?;
        let config = parse_sequence_config(&config_bytes)?;
        let plan = ModelWeightPlan::from_config_classifier_with_quantization(
            config,
            classes,
            format,
            quantization,
        )?;
        Ok(Self {
            request: LoadRequest {
                config_name: CONFIG_NAME.to_owned(),
                config_bytes,
                expected_config_sha256,
                declared_asset_bytes,
                expected_asset_sha256,
                plan: plan.plan.clone(),
                limits,
            },
            plan,
            checked_header: None,
            quantization: quantization.clone(),
        })
    }

    #[must_use]
    pub fn plan(&self) -> &ModelWeightPlan {
        &self.plan
    }
}

pub struct ModelWeightLoadTask<Read, Fence, Buffer> {
    task: WeightLoadTask<Read, Fence, Buffer>,
    plan: ModelWeightPlan,
}

impl<Read, Fence, Buffer> ModelWeightLoadTask<Read, Fence, Buffer>
where
    Read: InferenceCompletion<Output = minifield_engine_api::AssetBytes>,
    Fence: InferenceCompletion<Output = ()>,
{
    pub fn begin(request: ModelLoadRequest) -> core::result::Result<Self, LoaderError> {
        Self::begin_with_bitplane_head(request, BitplaneHeadPolicy::Disabled)
    }

    /// Opt into a checked split INT8 vocabulary head on a supporting backend.
    /// Sequence decoding projects one row. Specify a wider batch only for
    /// direct batched use of the executor's borrowed head.
    pub fn begin_with_bitplane_head(
        request: ModelLoadRequest,
        policy: BitplaneHeadPolicy,
    ) -> core::result::Result<Self, LoaderError> {
        let plan = request.plan;
        let mut task = WeightLoadTask::begin_checked(request.request, request.checked_header)?;
        task.select_head(plan.bitplane_request(policy));
        Ok(Self { task, plan })
    }

    #[must_use]
    pub const fn resource_report(&self) -> LoaderResourceReport {
        self.task.resource_report()
    }

    pub fn cancel(&mut self) -> core::result::Result<(), LoaderError> {
        self.task.cancel()
    }

    pub fn poll_step<P, Backend>(
        &mut self,
        provider: &mut P,
        backend: &mut Backend,
    ) -> LoaderPoll<ModelTypedWeights<Buffer>>
    where
        P: minifield_engine_api::AssetProvider<Read = Read>,
        Backend: InferenceOps<Buffer = Buffer, Fence = Fence>,
    {
        match self.task.poll_step(provider, backend) {
            LoaderPoll::Pending => LoaderPoll::Pending,
            LoaderPoll::Ready(Err(error)) => LoaderPoll::Ready(Err(error)),
            LoaderPoll::Ready(Ok(inner)) => {
                LoaderPoll::Ready(self.plan.bind(inner).map_err(|cause| LoaderError {
                    stage: LoaderStage::FinalFence,
                    cause,
                }))
            }
        }
    }
}

#[derive(Debug)]
struct BoundRole {
    first: usize,
    scales: Option<usize>,
    format: WeightFormat,
}

#[derive(Debug)]
pub struct ModelTypedWeights<Buffer> {
    pub(crate) branches: Branches,
    stage_start: usize,
    global_layers: usize,
    config: SequenceModelConfig,
    format: WeightFormat,
    has_packed: bool,
    roles: HashMap<ModelWeightRole, BoundRole>,
    inner: TypedWeights<Buffer>,
}

impl<Buffer> ModelTypedWeights<Buffer> {
    #[must_use]
    pub const fn classes(&self) -> Option<u32> {
        self.config.num_labels
    }

    pub(crate) fn output_width(&self) -> u32 {
        self.classes().unwrap_or(self.config.vocab_size)
    }

    pub(crate) fn output_role(&self) -> ModelWeightRole {
        if self.classes().is_some() {
            ModelWeightRole::ClassificationHead
        } else {
            ModelWeightRole::lm_head(self.config.tie_embedding).0
        }
    }

    #[must_use]
    pub fn config(&self) -> &SequenceModelConfig {
        &self.config
    }

    #[must_use]
    pub fn physical_tensor_count(&self) -> usize {
        self.inner.tensors().len()
    }

    #[must_use]
    pub fn inner(&self) -> &TypedWeights<Buffer> {
        &self.inner
    }

    /// Dense-only lookup. Use `resolve` for storage-independent dispatch.
    pub fn buffer_for(&self, role: ModelWeightRole) -> Result<&Buffer> {
        match self.resolve(role)? {
            ResolvedWeight::Dense(buffer) => Ok(buffer),
            ResolvedWeight::Packed { .. } => Err(ExecutorError::InvalidLayout(
                "dense buffer requested for a packed role",
            )),
        }
    }

    #[must_use]
    pub const fn format(&self) -> WeightFormat {
        self.format
    }

    #[must_use]
    pub fn role_quant(&self, role: ModelWeightRole) -> WeightFormat {
        self.roles
            .get(&role)
            .map_or(WeightFormat::Dense, |bound| bound.format)
    }

    #[must_use]
    pub fn has_packed(&self) -> bool {
        self.has_packed
    }

    /// Used only after constructor admission. Prefix storage may be validated
    /// while the caller already holds the backend's mutable recording borrow.
    pub(crate) fn has_prepared_head(&self) -> bool {
        self.roles
            .get(&self.output_role())
            .is_some_and(|binding| self.inner.tensors()[binding.first].head.is_some())
    }

    pub(crate) fn prepared_head<B: InferenceOps<Buffer = Buffer>>(
        &self,
        backend: &B,
        role: ModelWeightRole,
    ) -> Result<Option<BitplaneHeadRef<'_, Buffer>>> {
        let binding = self
            .roles
            .get(&role)
            .ok_or(ExecutorError::MissingRequiredTensor)?;
        let tensors = self.inner.tensors();
        let first = &tensors[binding.first];
        let second = binding.scales.map(|index| &tensors[index]);
        let (planes, metadata) = match (&first.head, second.and_then(|s| s.head.as_ref())) {
            (None, None) => return Ok(None),
            (Some(HeadPart::Planes(planes)), Some(HeadPart::Metadata(metadata))) => {
                (planes, metadata)
            }
            _ => {
                return Err(ExecutorError::InvalidLayout(
                    "incomplete prepared INT8 vocabulary pair",
                ));
            }
        };
        let spec = **planes;
        let output = self.output_role();
        let same_binding = |other| {
            self.roles.get(&other).is_some_and(|alias| {
                alias.first == binding.first
                    && alias.scales == binding.scales
                    && alias.format == WeightFormat::Int8V1
            })
        };
        if !std::rc::Rc::ptr_eq(planes, metadata)
            || binding.format != WeightFormat::Int8V1
            || !matches!(
                output,
                ModelWeightRole::TiedLmHead | ModelWeightRole::UntiedLmHead
            )
            || !(role == output
                || (role == ModelWeightRole::TokenEmbedding
                    && output == ModelWeightRole::TiedLmHead))
            || !same_binding(output)
            || (output == ModelWeightRole::TiedLmHead
                && !same_binding(ModelWeightRole::TokenEmbedding))
            || spec.vocab() != u64::from(self.config.vocab_size)
            || spec.width() != u64::from(self.config.hidden_size)
            || Some(spec.layout()) != backend.bitplane_head_layout()
            || first.operator_shape != Shape::new(&[spec.vocab(), spec.width()])?
        {
            return Err(ExecutorError::InvalidLayout(
                "incompatible prepared INT8 vocabulary binding",
            ));
        }
        let scales = second.ok_or(ExecutorError::MissingRequiredTensor)?;
        if scales.operator_shape != Shape::new(&[spec.vocab(), spec.width() / 128])? {
            return Err(ExecutorError::InvalidShape(
                "prepared vocabulary scale extent",
            ));
        }
        Ok(Some(BitplaneHeadRef::new(
            spec,
            first.buffer(),
            scales.buffer(),
        )))
    }

    fn canonical_role(&self, role: ModelWeightRole) -> Result<&BoundRole> {
        let binding = self
            .roles
            .get(&role)
            .ok_or(ExecutorError::MissingRequiredTensor)?;
        let tensors = self.inner.tensors();
        if tensors[binding.first].head.is_some()
            || binding
                .scales
                .is_some_and(|index| tensors[index].head.is_some())
        {
            return Err(ExecutorError::InvalidLayout(
                "prepared INT8 bytes are not canonical packed operands",
            ));
        }
        Ok(binding)
    }

    pub(super) fn operand_format(&self, role: ModelWeightRole) -> Result<WeightFormat> {
        Ok(self.canonical_role(role)?.format)
    }

    pub fn resolve(&self, role: ModelWeightRole) -> Result<ResolvedWeight<'_, Buffer>> {
        let binding = self.canonical_role(role)?;
        let tensors = self.inner.tensors();
        let first = tensors[binding.first].buffer();
        Ok(match binding.scales {
            None => ResolvedWeight::Dense(first),
            Some(index) => ResolvedWeight::Packed {
                codes: first,
                scales: tensors[index].buffer(),
            },
        })
    }
}

/// Stored operand set for one weight role.
pub enum ResolvedWeight<'a, Buffer> {
    /// One dense floating-point weight buffer used by `linear`/`gather_rows`.
    Dense(&'a Buffer),
    /// Packed split streams used by `packed_linear`/`packed_gather_rows`;
    /// the code width selects the decode (`minifield.ternary.v1` vs
    /// `minifield.nf4.v1`).
    Packed {
        codes: &'a Buffer,
        scales: &'a Buffer,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composed_half_storage_preserves_control_and_expert_upload_layouts() -> Result<()> {
        let config = parse_sequence_config(
            br#"{
                "hidden_size":128,"intermediate_size":5,"block_auto_adjust_ff_dim":false,
                "num_hidden_layers":1,"layer_types":["gated_delta"],
                "gated_delta":{"key_heads":1,"key_dim":3,"value_heads":2,"value_dim":4,
                               "kernel_size":2,"l2_epsilon":1e-6},
                "feed_forward":{"kind":"routed_shared","experts":2,"selected":1,"expert_width":3},
                "vocab_size":3,"tie_word_embeddings":true,"norm_eps":1e-5,"dtype":"float16"
            }"#,
        )?;
        let overrides = [(
            "model.layers.0.feed_forward.experts.w1.weight".to_owned(),
            WeightFormat::Nf4V1,
        )]
        .into();
        let plan = ModelWeightPlan::from_config_with_quantization(
            config,
            WeightFormat::MixedV1,
            &overrides,
        )?;
        let requirement = |role: &str| {
            plan.generic_plan()
                .requirements
                .iter()
                .find(|item| item.role == role)
                .ok_or(ExecutorError::MissingRequiredTensor)
        };
        let table = requirement("token_embedding")?;
        let head = requirement("tied_lm_head")?;
        assert_eq!(table.layout, WeightLayout::Dense16);
        assert_eq!(
            (
                head.tied_to_role.as_deref(),
                head.storage_dtype,
                head.layout
            ),
            (Some(table.role.as_str()), table.storage_dtype, table.layout)
        );
        assert_eq!(
            requirement("layer.0.delta.qkv")?.layout,
            WeightLayout::Dense16
        );
        for role in [
            "layer.0.delta.step",
            "layer.0.delta.mix",
            "layer.0.feed_forward.router",
            "layer.0.feed_forward.shared_gate",
            "layer.0.feed_forward.experts.w2",
        ] {
            let item = requirement(role)?;
            assert_eq!(item.storage_dtype, StorageDType::F16);
            assert_eq!(item.layout, WeightLayout::Identity);
        }
        let packed = requirement("layer.0.feed_forward.experts.w1.codes")?;
        assert_eq!(packed.layout.code_format(), Some(WeightFormat::Nf4V1));
        let conv = requirement("layer.0.delta.conv")?;
        assert_eq!(
            conv.layout.output_shape(conv.source_shape)?,
            Shape::new(&[14, 2])?
        );
        Ok(())
    }
}
