use super::{LayerKind, SequenceModelConfig, required_f32, required_u32};
use minifield_engine_api::{DeltaSpec, ExecutorError, PackedHeadSpec, Result, RouterSpec};
use serde_json::{Map, Value};

/// Sigmoid gate applied to attention before the output projection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Gate {
    None,
    Head,
    Element,
}

/// Extent used for both split-half pairing and frequency scaling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RotaryBasis {
    Head,
    Prefix,
}

/// Mixing operation and its state geometry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mixer {
    ShortConv,
    Full { gate: Gate, basis: RotaryBasis },
    Sliding { gate: Gate, basis: RotaryBasis },
    GatedDelta(DeltaSpec),
}

impl Mixer {
    #[must_use]
    pub const fn is_full(self) -> bool {
        matches!(self, Self::Full { .. })
    }

    #[must_use]
    pub const fn is_sliding(self) -> bool {
        matches!(self, Self::Sliding { .. })
    }

    #[must_use]
    pub const fn is_attention(self) -> bool {
        self.is_full() || self.is_sliding()
    }

    #[must_use]
    pub const fn is_conv(self) -> bool {
        matches!(self, Self::ShortConv)
    }
}

/// Feed-forward branch following the mixer residual.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FeedForward {
    Dense,
    RoutedShared(RouterSpec),
}

/// Normalized operations of one sequence layer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BlockSpec {
    pub mixer: Mixer,
    pub ffn: FeedForward,
}

impl LayerKind {
    const fn lower(self, attention_gate: bool) -> BlockSpec {
        let gate = if attention_gate {
            Gate::Head
        } else {
            Gate::None
        };
        let basis = RotaryBasis::Head;
        let mixer = match self {
            Self::ShortConv => Mixer::ShortConv,
            Self::FullAttention => Mixer::Full { gate, basis },
            Self::SlidingAttention => Mixer::Sliding { gate, basis },
            Self::Composed(block) => return block,
        };
        BlockSpec {
            mixer,
            ffn: FeedForward::Dense,
        }
    }

    #[must_use]
    pub const fn is_attention(self) -> bool {
        self.lower(false).mixer.is_attention()
    }

    #[must_use]
    pub const fn is_sliding(self) -> bool {
        self.lower(false).mixer.is_sliding()
    }

    #[must_use]
    pub const fn is_conv(self) -> bool {
        self.lower(false).mixer.is_conv()
    }
}

impl SequenceModelConfig {
    /// Resolve legacy gates and rotary pairing, or return the explicit composition.
    pub fn block(&self, index: usize) -> Result<BlockSpec> {
        self.layers
            .get(index)
            .map(|layer| layer.lower(self.attention_gate))
            .ok_or(ExecutorError::OutOfBounds("sequence layer index"))
    }

    pub(crate) fn blocks(&self) -> impl Iterator<Item = BlockSpec> + '_ {
        self.layers
            .iter()
            .map(|layer| layer.lower(self.attention_gate))
    }

    #[must_use]
    pub fn is_composed(&self) -> bool {
        self.layers
            .iter()
            .any(|layer| matches!(layer, LayerKind::Composed(_)))
    }

    #[must_use]
    pub fn has_attention(&self) -> bool {
        self.layers.iter().copied().any(LayerKind::is_attention)
    }

    pub(super) fn validate_composition(&self, block: BlockSpec) -> Result<()> {
        let hidden = self.hidden_size;
        matrix(hidden, self.effective_intermediate_size)?;
        match block.mixer {
            Mixer::GatedDelta(spec) => {
                let channels = indexed(spec.channels())?;
                let values = indexed(spec.value().packed_width()?)?;
                for (width, rows) in [(channels, spec.taps()), (values, spec.key().head_dim())] {
                    indexed(u64::from(width) * u64::from(rows))?;
                    matrix(width, rows)?;
                }
                matrix(channels, hidden)?;
            }
            Mixer::Full { .. } | Mixer::Sliding { .. } => {
                if self.attention_gate {
                    return Err(ExecutorError::InvalidArgument(
                        "conflicting attention gates",
                    ));
                }
                let width = indexed(u64::from(self.attention_heads) * u64::from(self.head_dim))?;
                matrix(width, hidden)?;
            }
            Mixer::ShortConv => {
                matrix(indexed(3 * u64::from(hidden))?, hidden)?;
            }
        }
        if let FeedForward::RoutedShared(spec) = block.ffn {
            let experts = u64::from(spec.experts());
            let rows = indexed(experts * u64::from(spec.width()))?;
            indexed(experts * u64::from(hidden))?;
            matrix(rows, hidden)?;
        }
        Ok(())
    }
}

fn indexed(count: u64) -> Result<u32> {
    u32::try_from(count).map_err(|_| ExecutorError::Overflow("block index exceeds u32"))
}

fn matrix(rows: u32, columns: u32) -> Result<()> {
    (u64::from(rows) * u64::from(columns))
        .checked_mul(4)
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or(ExecutorError::Overflow("block matrix byte extent"))?;
    Ok(())
}

type Object = Map<String, Value>;

// Each declaration has exactly the required fields. The typed readers check their names.
fn fields(value: &Value, count: usize) -> Result<&Object> {
    value
        .as_object()
        .filter(|object| object.len() == count)
        .ok_or(ExecutorError::InvalidArgument("invalid block fields"))
}

fn delta(value: &Value) -> Result<DeltaSpec> {
    let object = fields(value, 6)?;
    let heads =
        |count, dim| PackedHeadSpec::new(required_u32(object, count)?, required_u32(object, dim)?);
    DeltaSpec::new(
        heads("key_heads", "key_dim")?,
        heads("value_heads", "value_dim")?,
        required_u32(object, "kernel_size")?,
        required_f32(object, "l2_epsilon")?,
    )
}

fn routed(value: &Value) -> Result<FeedForward> {
    let object = fields(value, 4)?;
    if object.get("kind").and_then(Value::as_str) != Some("routed_shared") {
        return Err(ExecutorError::Unsupported("unsupported feed-forward kind"));
    }
    Ok(FeedForward::RoutedShared(RouterSpec::new(
        required_u32(object, "experts")?,
        required_u32(object, "selected")?,
        required_u32(object, "expert_width")?,
    )?))
}

fn attention(value: &Value) -> Result<(Gate, RotaryBasis)> {
    let object = fields(value, 2)?;
    let gate = match object.get("gate").and_then(Value::as_str) {
        Some("none") => Gate::None,
        Some("head") => Gate::Head,
        Some("element") => Gate::Element,
        _ => return Err(ExecutorError::InvalidArgument("attention output gate")),
    };
    let basis = match object.get("rotary_basis").and_then(Value::as_str) {
        Some("head") => RotaryBasis::Head,
        Some("prefix") => RotaryBasis::Prefix,
        _ => return Err(ExecutorError::InvalidArgument("rotary basis")),
    };
    Ok((gate, basis))
}

pub(super) fn compose(
    object: &Object,
    values: &[Value],
    legacy_gate: Option<bool>,
) -> Result<Vec<LayerKind>> {
    let delta = object.get("gated_delta").map(delta).transpose()?;
    let attention = object.get("attention_output").map(attention).transpose()?;
    let ffn = object
        .get("feed_forward")
        .map(routed)
        .transpose()?
        .unwrap_or(FeedForward::Dense);
    if attention.is_some() && legacy_gate.is_some() {
        return Err(ExecutorError::InvalidArgument(
            "conflicting attention gates",
        ));
    }
    let mut layers = Vec::with_capacity(values.len());
    let mut uses_delta = false;
    let mut uses_attention = false;
    for value in values {
        let kind = match value.as_str() {
            Some("conv" | "short_conv") => LayerKind::ShortConv,
            Some("full_attention") => LayerKind::FullAttention,
            Some("sliding_attention") => LayerKind::SlidingAttention,
            Some("gated_delta") => {
                uses_delta = true;
                let spec = delta.ok_or(ExecutorError::InvalidArgument("missing gated_delta"))?;
                layers.push(LayerKind::Composed(BlockSpec {
                    mixer: Mixer::GatedDelta(spec),
                    ffn,
                }));
                continue;
            }
            _ => return Err(ExecutorError::Unsupported("unsupported layer type")),
        };
        uses_attention |= kind.is_attention();
        let mixer = match (kind, attention) {
            (LayerKind::FullAttention, Some((gate, basis))) => Mixer::Full { gate, basis },
            (LayerKind::SlidingAttention, Some((gate, basis))) => Mixer::Sliding { gate, basis },
            _ if ffn == FeedForward::Dense => {
                layers.push(kind);
                continue;
            }
            _ => kind.lower(legacy_gate.unwrap_or(false)).mixer,
        };
        layers.push(LayerKind::Composed(BlockSpec { mixer, ffn }));
    }
    if legacy_gate == Some(true) && ffn != FeedForward::Dense && !uses_attention {
        return Err(ExecutorError::InvalidArgument("unused attention gate"));
    }
    if delta.is_some() != uses_delta || attention.is_some() && !uses_attention {
        return Err(ExecutorError::InvalidArgument("unused block declaration"));
    }
    Ok(layers)
}
