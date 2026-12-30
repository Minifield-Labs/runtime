//! Normalize sequence geometry before constructing a weight inventory. Producer identity is
//! descriptive metadata only; operators and dimensions come from the component itself.

use minifield_engine_api::{ExecutorError, GatedShortConvSpec, GqaSpec, Result, RotarySpec};
use serde::de::DeserializeSeed;
use serde_json::{Map, Value};

mod blocks;
mod json;
pub use blocks::{BlockSpec, FeedForward, Gate, Mixer, RotaryBasis};

/// Mixing operator in one sequence block, in execution order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LayerKind {
    ShortConv,
    FullAttention,
    SlidingAttention,
    /// Explicit causal composition. Exhaustive consumers can use [`SequenceModelConfig::block`]
    /// to handle both flat and composed declarations.
    Composed(BlockSpec),
}

/// Placement of normalization relative to the two residual branches in a block.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NormStyle {
    PreNorm,
    SandwichNorm,
}

/// Rounding sequence for RMS normalization.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NumericalMode {
    /// f32 sum, f32 mean, reciprocal-square-root, then multiply input and gamma.
    F32ReciprocalSqrtMultiply,
}

/// Source storage for dense weights. Backends without native 16-bit dense
/// weight support expand them to F32 during loading.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SequenceStorageDType {
    F32,
    BF16,
    F16,
}

/// Checked geometry for a token or continuous sequence component.
/// Attention and rotary dimensions may be zero when the corresponding operator is absent.
#[derive(Clone, Debug, PartialEq)]
pub struct SequenceModelConfig {
    /// Opaque producer metadata, never a selector for geometry or execution.
    pub architecture: Option<String>,
    pub hidden_size: u32,
    pub raw_intermediate_size: u32,
    pub effective_intermediate_size: u32,
    pub attention_heads: u32,
    pub key_value_heads: u32,
    pub head_dim: u32,
    pub conv_width: Option<u32>,
    pub sliding_window: Option<u32>,
    /// Zero for an embedding-free component that consumes continuous rows.
    pub vocab_size: u32,
    pub layers: Vec<LayerKind>,
    pub rope_theta: f32,
    pub rope_dim: u32,
    pub sliding_rope_theta: f32,
    pub sliding_rope_dim: u32,
    pub attention_gate: bool,
    pub qk_norm: bool,
    /// Whether a vocabulary projection shares the input embedding matrix.
    pub tie_embedding: bool,
    pub norm_style: NormStyle,
    pub norm_epsilon: f32,
    pub block_norm_epsilon: f32,
    pub max_position_embeddings: Option<u64>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub num_labels: Option<u32>,
    pub numerical_mode: NumericalMode,
    pub weight_storage_dtype: SequenceStorageDType,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PositionEmbedding {
    Rotary,
    Absolute,
}

impl SequenceModelConfig {
    /// Check the same geometry for JSON, other format adapters and programmatic callers.
    pub fn validate(&self) -> Result<()> {
        self.validate_for(PositionEmbedding::Rotary)
    }

    pub(super) fn validate_append(&self) -> Result<()> {
        if self
            .layers
            .iter()
            .any(|&kind| kind != LayerKind::FullAttention)
            || self.norm_style != NormStyle::PreNorm
            || self.qk_norm
            || self.attention_gate
            || self.vocab_size != 0
            || self.num_labels.is_some()
            || self.conv_width.is_some()
            || self.sliding_window.is_some()
            || self.rope_theta != 0.0
            || self.rope_dim != 0
            || self.sliding_rope_theta != 0.0
            || self.sliding_rope_dim != 0
            || self.weight_storage_dtype != SequenceStorageDType::F32
            || self.effective_intermediate_size != self.raw_intermediate_size
        {
            return Err(ExecutorError::InvalidArgument(
                "append attention requires a continuous pre-norm F32 stack without rotary or gates",
            ));
        }
        self.validate_for(PositionEmbedding::Absolute)
    }

    fn validate_for(&self, position: PositionEmbedding) -> Result<()> {
        if self.hidden_size == 0
            || self.raw_intermediate_size == 0
            || self.effective_intermediate_size == 0
            || self.layers.is_empty()
        {
            return Err(ExecutorError::InvalidArgument(
                "sequence widths and layer count must be nonzero",
            ));
        }
        if !self.norm_epsilon.is_finite()
            || self.norm_epsilon <= 0.0
            || !self.block_norm_epsilon.is_finite()
            || self.block_norm_epsilon <= 0.0
        {
            return Err(ExecutorError::InvalidArgument(
                "normalization epsilons must be finite and positive",
            ));
        }
        if self.max_position_embeddings == Some(0) {
            return Err(ExecutorError::InvalidArgument(
                "context capacity must be nonzero",
            ));
        }
        if self
            .num_labels
            .is_some_and(|count| !(1..=65_536).contains(&count))
        {
            return Err(ExecutorError::InvalidArgument(
                "num_labels must be in 1..=65536",
            ));
        }
        if self.vocab_size == 0 && self.tie_embedding {
            return Err(ExecutorError::InvalidArgument(
                "an embedding-free sequence cannot tie a token head",
            ));
        }
        if self.bos_token_id.is_some_and(|id| id >= self.vocab_size)
            || self.eos_token_id.is_some_and(|id| id >= self.vocab_size)
        {
            return Err(ExecutorError::InvalidArgument(
                "token ID outside vocabulary",
            ));
        }
        self.validate_layers(position)
    }

    fn validate_layers(&self, position: PositionEmbedding) -> Result<()> {
        if self.attention_gate && self.is_composed() && !self.has_attention() {
            return Err(ExecutorError::InvalidArgument("unused attention gate"));
        }
        for &layer in &self.layers {
            if let LayerKind::Composed(block) = layer {
                self.validate_composition(block)?;
            }
        }
        if self.layers.iter().copied().any(LayerKind::is_conv) {
            let width = self.conv_width.ok_or(ExecutorError::InvalidArgument(
                "short convolution requires conv_width",
            ))?;
            GatedShortConvSpec::new(self.hidden_size, width)?;
            self.hidden_size
                .checked_mul(3)
                .ok_or(ExecutorError::Overflow(
                    "short convolution projection width exceeds u32",
                ))?;
        }
        let full = self.blocks().any(|block| block.mixer.is_full());
        let sliding = self.layers.iter().copied().any(LayerKind::is_sliding);
        if full || sliding {
            let attention =
                GqaSpec::new(self.attention_heads, self.key_value_heads, self.head_dim)?;
            for heads in [self.attention_heads, self.key_value_heads] {
                heads
                    .checked_mul(self.head_dim)
                    .ok_or(ExecutorError::Overflow(
                        "attention projection width exceeds u32",
                    ))?;
            }
            if full && position == PositionEmbedding::Rotary {
                RotarySpec::new_partial(attention.query_heads(), self.rope_theta, self.rope_dim)?;
            }
            if sliding {
                let window = self.sliding_window.ok_or(ExecutorError::InvalidArgument(
                    "sliding attention requires sliding_window",
                ))?;
                attention.with_window(window)?;
                RotarySpec::new_partial(
                    attention.query_heads(),
                    self.sliding_rope_theta,
                    self.sliding_rope_dim,
                )?;
            }
        }
        Ok(())
    }
}

/// Parse the numerical configuration of one JSON sequence component.
pub fn parse_sequence_config(bytes: &[u8]) -> Result<SequenceModelConfig> {
    parse_sequence_object(&standalone_object(bytes)?)
}

pub(crate) const SYNTHESIS_COMPONENTS: [&str; 4] =
    ["causal_synthesis", "flow", "harmonic", "condition"];

pub(super) fn standalone_object(bytes: &[u8]) -> Result<Map<String, Value>> {
    let object = config_object(bytes)?;
    if object.keys().any(|key| {
        let scope = key.split_once('.').map_or(key.as_str(), |(scope, _)| scope);
        SYNTHESIS_COMPONENTS.contains(&scope)
    }) {
        return Err(ExecutorError::Unsupported(
            "synthesis requires a complete bundle loader",
        ));
    }
    if object.contains_key("streamed_encoder") {
        return Err(ExecutorError::Unsupported(
            "streamed encoder requires a complete bundle loader",
        ));
    }
    Ok(object)
}

pub(crate) fn config_object(bytes: &[u8]) -> Result<Map<String, Value>> {
    let mut input = serde_json::Deserializer::from_slice(bytes);
    match json::Unique.deserialize(&mut input) {
        Ok(Value::Object(object)) if input.end().is_ok() => Ok(object),
        _ => Err(ExecutorError::InvalidArgument(
            "configuration must be a JSON object with unique keys",
        )),
    }
}

const APPEND_FIELDS: &[&str] = &[
    "attention_visibility",
    "position_embedding",
    "normalization",
    "feed_forward_activation",
    "attention_bias",
    "feed_forward_bias",
];

/// Normalize an already parsed component, including nested towers and pointer backbones.
pub(crate) fn parse_sequence_object(object: &Map<String, Value>) -> Result<SequenceModelConfig> {
    if APPEND_FIELDS.iter().any(|key| object.contains_key(*key)) {
        return Err(ExecutorError::Unsupported(
            "append equations require a positioned continuous input",
        ));
    }
    let config = parse_geometry(object, PositionEmbedding::Rotary)?;
    config.validate()?;
    Ok(config)
}

pub(crate) fn parse_append_object(object: &Map<String, Value>) -> Result<SequenceModelConfig> {
    // Use a closed schema: even an explicit zero rotary width is a conflicting declaration.
    const GEOMETRY: &[&str] = &[
        "architecture",
        "architectures",
        "model_type",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "layer_types",
        "num_attention_heads",
        "num_heads",
        "num_key_value_heads",
        "head_dim",
        "max_position_embeddings",
        "norm_eps",
        "block_norm_eps",
        "norm_style",
        "block_auto_adjust_ff_dim",
        "qk_norm",
        "use_cache",
        "dtype",
    ];
    let valid_keys = object
        .keys()
        .all(|key| GEOMETRY.contains(&key.as_str()) || APPEND_FIELDS.contains(&key.as_str()));
    let equations = [
        ("attention_visibility", "append"),
        ("position_embedding", "absolute"),
        ("normalization", "layer_norm"),
        ("feed_forward_activation", "gelu"),
    ];
    let biases = object.get("attention_bias").and_then(Value::as_array);
    let valid_biases = biases.is_some_and(|items| {
        items.len() == 3
            && ["q", "v", "out"]
                .into_iter()
                .all(|key| items.iter().any(|item| item.as_str() == Some(key)))
    });
    if !valid_keys
        || !valid_biases
        || equations
            .into_iter()
            .any(|(key, value)| object.get(key).and_then(Value::as_str) != Some(value))
        || optional_bool(object, "feed_forward_bias")? != Some(true)
        || optional_bool(object, "use_cache")? != Some(true)
        || optional_bool(object, "block_auto_adjust_ff_dim")? == Some(true)
    {
        return Err(ExecutorError::InvalidArgument(
            "invalid append attention declaration",
        ));
    }
    let config = parse_geometry(object, PositionEmbedding::Absolute)?;
    config.validate_append()?;
    Ok(config)
}

fn parse_geometry(
    object: &Map<String, Value>,
    position: PositionEmbedding,
) -> Result<SequenceModelConfig> {
    if optional_bool(object, "block_use_swiglu")? == Some(false) {
        return Err(ExecutorError::Unsupported(
            "only SwiGLU blocks are supported",
        ));
    }
    if optional_bool(object, "conv_bias")? == Some(true) {
        return Err(ExecutorError::Unsupported(
            "convolution bias is unsupported",
        ));
    }
    let hidden_size = required_u32(object, "hidden_size")?;
    let raw_intermediate_size = required_u32(object, "intermediate_size")?;
    for (key, expected) in [
        ("block_dim", hidden_size),
        ("conv_dim", hidden_size),
        ("block_ff_dim", raw_intermediate_size),
    ] {
        if optional_u32(object, key)?.is_some_and(|value| value != expected) {
            return Err(ExecutorError::InvalidArgument(
                "conflicting block dimension aliases",
            ));
        }
    }
    let attention_heads = u32_alias(object, "num_attention_heads", "num_heads")?.unwrap_or(0);
    // Zero denotes an omitted, inapplicable dimension. GQA rejects it on attention layers.
    let head_dim = match optional_u32(object, "head_dim")? {
        Some(explicit) => explicit,
        None if attention_heads != 0 && hidden_size % attention_heads == 0 => {
            hidden_size / attention_heads
        }
        None => 0,
    };
    let (rope_theta, rope_dim) = match position {
        PositionEmbedding::Rotary => (
            resolve_rope_theta(object)?.unwrap_or(0.0),
            u32_alias(object, "rope_dim", "full_attn_rotary_dim")?.unwrap_or(head_dim),
        ),
        PositionEmbedding::Absolute => (0.0, 0),
    };
    let vocab_size = optional_u32(object, "vocab_size")?.unwrap_or(0);
    let tie_embedding = bool_alias(object, "tie_embedding", "tie_word_embeddings")?;
    if vocab_size != 0 && tie_embedding.is_none() {
        return Err(ExecutorError::InvalidArgument(
            "embedding tie declaration is missing",
        ));
    }
    let norm_epsilon = required_f32(object, "norm_eps")?;
    let attention_gate = bool_alias(object, "attention_gate", "use_attn_gate")?;
    let config = SequenceModelConfig {
        architecture: architecture(object).map(str::to_owned),
        hidden_size,
        raw_intermediate_size,
        effective_intermediate_size: effective_ff_dim(object, raw_intermediate_size)?,
        attention_heads,
        key_value_heads: optional_u32(object, "num_key_value_heads")?.unwrap_or(0),
        head_dim,
        conv_width: u32_alias(object, "conv_width", "conv_L_cache")?,
        sliding_window: optional_u32(object, "sliding_window")?,
        vocab_size,
        layers: parse_layers(object, attention_gate)?,
        rope_theta,
        rope_dim,
        sliding_rope_theta: aliases(
            optional_f32(object, "sliding_rope_theta")?,
            optional_f32(object, "sliding_attn_theta")?,
            "sliding_rope_theta",
        )?
        .unwrap_or(rope_theta),
        sliding_rope_dim: u32_alias(object, "sliding_rope_dim", "sliding_attn_rotary_dim")?
            .unwrap_or(rope_dim),
        // Routed blocks have already lowered any legacy gate into their mixer.
        attention_gate: !object.contains_key("feed_forward") && attention_gate.unwrap_or(false),
        qk_norm: optional_bool(object, "qk_norm")?.unwrap_or(true),
        tie_embedding: tie_embedding.unwrap_or(false),
        norm_style: norm_style(object)?,
        norm_epsilon,
        block_norm_epsilon: optional_f32(object, "block_norm_eps")?.unwrap_or(norm_epsilon),
        max_position_embeddings: optional_u64(object, "max_position_embeddings")?,
        bos_token_id: optional_u32(object, "bos_token_id")?,
        eos_token_id: optional_u32(object, "eos_token_id")?,
        num_labels: optional_u32(object, "num_labels")?,
        numerical_mode: NumericalMode::F32ReciprocalSqrtMultiply,
        weight_storage_dtype: parse_weight_storage_dtype(object)?,
    };
    if config.is_composed()
        && (optional_bool(object, "use_cache")? == Some(false)
            || object.contains_key("expanded_block")
            || object.contains_key("cross_attention")
            || object.contains_key("pointer_head"))
    {
        return Err(ExecutorError::Unsupported(
            "composed blocks require standard causal execution",
        ));
    }
    Ok(config)
}

fn architecture(object: &Map<String, Value>) -> Option<&str> {
    object
        .get("architecture")
        .and_then(Value::as_str)
        .or_else(|| object.get("model_type").and_then(Value::as_str))
        .or_else(|| object.get("architectures")?.as_array()?.first()?.as_str())
}

fn parse_layers(object: &Map<String, Value>, gate: Option<bool>) -> Result<Vec<LayerKind>> {
    let count = required_u32(object, "num_hidden_layers")?;
    let values = object
        .get("layer_types")
        .and_then(Value::as_array)
        .ok_or(ExecutorError::InvalidArgument("layer_types"))?;
    if values.len()
        != usize::try_from(count)
            .map_err(|_| ExecutorError::Overflow("layer count exceeds usize"))?
    {
        return Err(ExecutorError::InvalidShape(
            "layer_types length differs from num_hidden_layers",
        ));
    }
    blocks::compose(object, values, gate)
}

fn norm_style(object: &Map<String, Value>) -> Result<NormStyle> {
    let explicit = match object.get("norm_style") {
        None => None,
        Some(value) => Some(match value.as_str() {
            Some("pre_norm") => NormStyle::PreNorm,
            Some("sandwich_norm") => NormStyle::SandwichNorm,
            _ => return Err(ExecutorError::InvalidArgument("norm_style")),
        }),
    };
    let flag = optional_bool(object, "use_sandwich_norm")?.map(|enabled| {
        if enabled {
            NormStyle::SandwichNorm
        } else {
            NormStyle::PreNorm
        }
    });
    Ok(aliases(explicit, flag, "norm_style")?.unwrap_or(NormStyle::PreNorm))
}

fn parse_weight_storage_dtype(object: &Map<String, Value>) -> Result<SequenceStorageDType> {
    match object.get("dtype") {
        None => Ok(SequenceStorageDType::F32),
        Some(Value::String(text)) => match text.as_str() {
            "float32" | "f32" => Ok(SequenceStorageDType::F32),
            "bfloat16" | "bf16" => Ok(SequenceStorageDType::BF16),
            "float16" | "f16" => Ok(SequenceStorageDType::F16),
            _ => Err(ExecutorError::Unsupported(
                "configured source storage dtype is unsupported",
            )),
        },
        Some(_) => Err(ExecutorError::InvalidArgument(
            "dtype must be a supported string",
        )),
    }
}

fn effective_ff_dim(object: &Map<String, Value>, raw: u32) -> Result<u32> {
    if !optional_bool(object, "block_auto_adjust_ff_dim")?.unwrap_or(false) {
        return Ok(raw);
    }
    let multiplier = object
        .get("block_ffn_dim_multiplier")
        .and_then(Value::as_f64)
        .filter(|n| n.is_finite() && *n > 0.0)
        .ok_or(ExecutorError::InvalidArgument(
            "block_ffn_dim_multiplier must be finite and positive",
        ))?;
    let multiple_of = required_u32(object, "block_multiple_of")?;
    if multiple_of == 0 {
        return Err(ExecutorError::InvalidArgument(
            "block_multiple_of must be nonzero",
        ));
    }
    // The integer division and the truncation after scaling are distinct rounding steps.
    let adjusted = raw.checked_mul(2).ok_or(ExecutorError::Overflow(
        "FF dimension adjustment overflows u32",
    ))? / 3;
    let scaled_ff = f64::from(adjusted) * multiplier;
    if !scaled_ff.is_finite() || scaled_ff > f64::from(u32::MAX) {
        return Err(ExecutorError::Overflow(
            "FF dimension multiplier exceeds u32",
        ));
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let truncated = scaled_ff.trunc() as u32;
    truncated
        .checked_next_multiple_of(multiple_of)
        .ok_or(ExecutorError::Overflow(
            "effective FF dimension exceeds u32",
        ))
}

fn check_rope_type(object: &Map<String, Value>) -> Result<()> {
    if let Some(kind) = object.get("rope_type")
        && kind.as_str() != Some("default")
    {
        return Err(ExecutorError::Unsupported("only default RoPE is supported"));
    }
    Ok(())
}

fn resolve_rope_theta(object: &Map<String, Value>) -> Result<Option<f32>> {
    if object
        .get("rope_scaling")
        .is_some_and(|value| !value.is_null())
    {
        return Err(ExecutorError::Unsupported("scaled RoPE is unsupported"));
    }
    check_rope_type(object)?;
    let nested = match object.get("rope_parameters") {
        None => None,
        Some(value) => {
            let parameters = value.as_object().ok_or(ExecutorError::InvalidArgument(
                "rope_parameters must be an object",
            ))?;
            if parameters.contains_key("factor") || parameters.contains_key("rope_scaling") {
                return Err(ExecutorError::Unsupported("scaled RoPE is unsupported"));
            }
            check_rope_type(parameters)?;
            Some(required_f32(parameters, "rope_theta")?)
        }
    };
    let theta = aliases(optional_f32(object, "rope_theta")?, nested, "rope_theta")?;
    aliases(
        theta,
        optional_f32(object, "full_attn_theta")?,
        "full_attn_theta",
    )
}

fn aliases<T: PartialEq>(
    primary: Option<T>,
    alias: Option<T>,
    name: &'static str,
) -> Result<Option<T>> {
    if let (Some(left), Some(right)) = (&primary, &alias)
        && left != right
    {
        return Err(ExecutorError::InvalidArgument(name));
    }
    Ok(primary.or(alias))
}

fn u32_alias(
    object: &Map<String, Value>,
    primary: &'static str,
    alias: &'static str,
) -> Result<Option<u32>> {
    aliases(
        optional_u32(object, primary)?,
        optional_u32(object, alias)?,
        primary,
    )
}

fn bool_alias(
    object: &Map<String, Value>,
    primary: &'static str,
    alias: &'static str,
) -> Result<Option<bool>> {
    aliases(
        optional_bool(object, primary)?,
        optional_bool(object, alias)?,
        primary,
    )
}

fn optional_bool(object: &Map<String, Value>, name: &'static str) -> Result<Option<bool>> {
    object
        .get(name)
        .map(|value| value.as_bool().ok_or(ExecutorError::InvalidArgument(name)))
        .transpose()
}

fn optional_u64(object: &Map<String, Value>, name: &'static str) -> Result<Option<u64>> {
    object
        .get(name)
        .map(|value| value.as_u64().ok_or(ExecutorError::InvalidArgument(name)))
        .transpose()
}

fn optional_u32(object: &Map<String, Value>, name: &'static str) -> Result<Option<u32>> {
    optional_u64(object, name)?
        .map(|raw| u32::try_from(raw).map_err(|_| ExecutorError::Overflow(name)))
        .transpose()
}

fn required_u32(object: &Map<String, Value>, name: &'static str) -> Result<u32> {
    optional_u32(object, name)?.ok_or(ExecutorError::InvalidArgument(name))
}

fn required_f32(object: &Map<String, Value>, name: &'static str) -> Result<f32> {
    optional_f32(object, name)?.ok_or(ExecutorError::InvalidArgument(name))
}

#[allow(clippy::cast_possible_truncation)]
fn optional_f32(object: &Map<String, Value>, name: &'static str) -> Result<Option<f32>> {
    object
        .get(name)
        .map(|value| {
            let number = value.as_f64().ok_or(ExecutorError::InvalidArgument(name))? as f32;
            if !number.is_finite() {
                return Err(ExecutorError::InvalidArgument(name));
            }
            Ok(number)
        })
        .transpose()
}
