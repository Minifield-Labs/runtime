//! GGUF key/value decoding, scoped suffix resolution and geometry inference.

use super::{
    BTreeMap, BTreeSet, Cursor, Encoding, ExecutorError, Gguf, HashMap, LayerKind, LoaderLimits,
    ModelWeightPlan, NormStyle, NumericalMode, Result, SequenceModelConfig, SequenceStorageDType,
    Shape, StorageDType, Value, WeightFormat, reserved,
};
use crate::sequence::config::SYNTHESIS_COMPONENTS;
use serde_json::{Map, Number};

fn finite(value: f64) -> Result<Value> {
    Number::from_f64(value)
        .map(Value::Number)
        .ok_or(ExecutorError::InvalidLayout("non-finite GGUF metadata"))
}

fn minimum_size(kind: u32) -> Result<usize> {
    match kind {
        0 | 1 | 7 => Ok(1),
        2 | 3 => Ok(2),
        4..=6 => Ok(4),
        8 | 10..=12 => Ok(8),
        _ => Err(ExecutorError::InvalidLayout(
            "invalid or nested GGUF metadata type",
        )),
    }
}

impl Cursor<'_> {
    fn scalar(&mut self, kind: u32, retain: bool) -> Result<Value> {
        Ok(match kind {
            0 => Value::from(u8::from_le_bytes(self.read()?)),
            1 => Value::from(i8::from_le_bytes(self.read()?)),
            2 => Value::from(u16::from_le_bytes(self.read()?)),
            3 => Value::from(i16::from_le_bytes(self.read()?)),
            4 => Value::from(self.u32()?),
            5 => Value::from(i32::from_le_bytes(self.read()?)),
            6 => finite(f64::from(f32::from_le_bytes(self.read()?)))?,
            7 => match self.take(1)?[0] {
                0 => Value::Bool(false),
                1 => Value::Bool(true),
                _ => return Err(ExecutorError::InvalidLayout("invalid GGUF boolean")),
            },
            8 => {
                let text = self.text(self.limit)?;
                if retain {
                    Value::from(text)
                } else {
                    Value::Null
                }
            }
            10 => Value::from(self.u64()?),
            11 => Value::from(i64::from_le_bytes(self.read()?)),
            12 => finite(f64::from_le_bytes(self.read()?))?,
            _ => return Err(ExecutorError::InvalidLayout("unknown GGUF metadata type")),
        })
    }

    fn value(&mut self, retain: bool, budget: &mut u64) -> Result<Value> {
        let kind = self.u32()?;
        if kind != 9 {
            return self.scalar(kind, retain);
        }
        let element = self.u32()?;
        let count = self.size()?;
        let bytes = count
            .checked_mul(minimum_size(element)?)
            .ok_or(ExecutorError::Overflow("GGUF array size"))?;
        self.check(bytes)?;
        if !retain {
            // Skip fixed-width tokenizer arrays in one step. String lengths and
            // UTF-8 (and boolean encodings) are still checked without any copies.
            if matches!(element, 7 | 8) {
                for _ in 0..count {
                    self.scalar(element, false)?;
                }
            } else {
                self.take(bytes)?;
            }
            return Ok(Value::Null);
        }
        let allocated = count
            .checked_mul(size_of::<Value>())
            .ok_or(ExecutorError::Overflow("GGUF array allocation"))?;
        *budget = budget
            .checked_sub(allocated as u64)
            .ok_or(ExecutorError::ResourceLimit(
                "GGUF metadata arrays exceed limit",
            ))?;
        let mut entries = reserved(count)?;
        for _ in 0..count {
            entries.push(self.scalar(element, true)?);
        }
        Ok(Value::Array(entries))
    }
}

// Match only complete suffix segments, never a producer's architecture label.
// More specific spellings precede their shorter aliases.
const FIELDS: &[&str] = &[
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.head_dim",
    "attention.value_length",
    "attention.layer_norm_rms_epsilon",
    "attention.sliding_window",
    "attention.sliding_window_pattern",
    "attention.qk_norm",
    "attention.gate",
    "attention.sliding",
    "rope.freq_base",
    "rope.freq_base_swa",
    "rope.scaling.type",
    "rope.scaling.factor",
    "rope.scale_linear",
    "rope.dimension_count",
    "rope.dimension_count_swa",
    "rope.freqs",
    "rope.freqs_swa",
    "rope.inv_freq",
    "rope.inv_freq_swa",
    "shortconv.l_cache",
    "block_count",
    "embedding_length",
    "context_length",
    "feed_forward_length",
    "head_dim",
    "vocab_size",
    "bos_token_id",
    "eos_token_id",
    "num_labels",
    "model_type",
    "use_cache",
    "norm_style",
    "use_sandwich_norm",
    "attention_gate",
    "use_attn_gate",
    "qk_norm",
    "use_qk_norm",
    "norm_eps",
    "block_norm_eps",
    "tie_word_embeddings",
    "tie_embedding",
];
const COMPONENTS: [&str; 4] = ["audio.", "predictor.", "codec.", "pointer_head."];

fn suffix(key: &str) -> Option<&str> {
    FIELDS.iter().copied().find(|&field| {
        key.strip_suffix(field)
            .is_some_and(|before| before.is_empty() || before.ends_with('.'))
    })
}

// Companion headers may put sequence geometry directly under the encoder
// or generation scope. Keep media-specific fields out of the backbone.
fn media_key(component: &str, local: &str, field: Option<&str>) -> Option<String> {
    let target = if component == "gen.audio." {
        "predictor."
    } else {
        component
    };
    if component == "audio." && local == "num_mel_bins" {
        return Some("audio.mel_bins".to_owned());
    }
    if let Some(field) = field
        && local.starts_with("sequence.")
    {
        return Some(format!("{target}sequence.{field}"));
    }
    if field.is_none() && local.split('.').any(|segment| segment == "tokenizer") {
        return None;
    }
    if matches!(component, "audio." | "gen.audio.") {
        if local == "attention.layer_norm_epsilon" {
            return Some(format!("{target}sequence.attention.layer_norm_rms_epsilon"));
        }
        if field == Some(local)
            && (matches!(
                local,
                "block_count" | "embedding_length" | "feed_forward_length"
            ) || local.starts_with("attention.")
                || local.starts_with("rope."))
        {
            return Some(format!("{target}sequence.{local}"));
        }
    }
    Some(format!("{target}{local}"))
}

fn normalized(key: &str) -> Result<Option<String>> {
    if matches!(key, "general.alignment" | "general.architecture") {
        return Ok(Some(key.to_owned()));
    }
    // Check complete scopes before a recognized suffix can be promoted to root geometry.
    if key
        .split('.')
        .any(|part| SYNTHESIS_COMPONENTS.contains(&part))
    {
        return Err(ExecutorError::Unsupported(
            "synthesis requires JSON and SafeTensors",
        ));
    }
    let field = suffix(key);
    let mut path = key;
    loop {
        if path == "streamed_encoder" || path.starts_with("streamed_encoder.") {
            return Err(ExecutorError::Unsupported(
                "streamed encoder requires JSON and SafeTensors",
            ));
        }
        match path {
            "has_audio_encoder" => return Ok(Some("audio.enabled".to_owned())),
            "has_gen_audio_encoder" => return Ok(Some("predictor.enabled".to_owned())),
            _ => {}
        }
        if let Some(component) = COMPONENTS
            .into_iter()
            .chain(["gen.audio."])
            .find(|prefix| path.starts_with(*prefix))
        {
            if path.split('.').count() > 16 {
                return Err(ExecutorError::InvalidLayout(
                    "GGUF metadata nesting is too deep",
                ));
            }
            return Ok(media_key(component, &path[component.len()..], field));
        }
        let Some((_, next)) = path.split_once('.') else {
            break;
        };
        path = next;
    }
    Ok(field.map(str::to_owned))
}

pub(super) fn read(
    cursor: &mut Cursor<'_>,
    count: usize,
    limits: LoaderLimits,
    budget: &mut u64,
) -> Result<(BTreeMap<String, Value>, usize)> {
    let mut values = BTreeMap::new();
    let mut keys = BTreeSet::new();
    for _ in 0..count {
        let key = cursor.name(limits.max_tensor_name_bytes)?;
        if !keys.insert(key) {
            return Err(ExecutorError::DuplicateName);
        }
        let field = normalized(key)?;
        let value = cursor.value(field.is_some(), budget)?;
        if let Some(field) = field
            && values.insert(field, value).is_some()
        {
            return Err(ExecutorError::InvalidLayout(
                "ambiguous GGUF metadata suffix",
            ));
        }
    }
    let alignment = match values.get("general.alignment") {
        None => 32,
        Some(value) => usize::try_from(unsigned(value)?)
            .map_err(|_| ExecutorError::Overflow("GGUF alignment"))?,
    };
    if !alignment.is_power_of_two() {
        return Err(ExecutorError::InvalidLayout(
            "GGUF alignment must be a nonzero power of two",
        ));
    }
    Ok((values, alignment))
}

fn unsigned(value: &Value) -> Result<u64> {
    value.as_u64().ok_or(ExecutorError::InvalidArgument(
        "expected nonnegative integer GGUF metadata",
    ))
}

fn dimension(value: &Value) -> Result<u32> {
    u32::try_from(unsigned(value)?)
        .map_err(|_| ExecutorError::Overflow("GGUF dimension exceeds u32"))
}

#[allow(clippy::cast_possible_truncation)]
fn positive(value: &Value) -> Result<f32> {
    let scalar = value.as_f64().ok_or(ExecutorError::InvalidArgument(
        "expected numeric GGUF metadata",
    ))? as f32;
    if !scalar.is_finite() || scalar <= 0.0 {
        return Err(ExecutorError::InvalidArgument(
            "expected finite positive GGUF scalar",
        ));
    }
    Ok(scalar)
}

fn flag(value: &Value) -> Result<bool> {
    if let Some(enabled) = value.as_bool() {
        return Ok(enabled);
    }
    match unsigned(value)? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(ExecutorError::InvalidArgument(
            "expected boolean or 0/1 GGUF metadata",
        )),
    }
}

fn agree<T: Copy + PartialEq>(slot: &mut Option<T>, observed: T) -> Result<()> {
    if slot.is_some_and(|expected| expected != observed) {
        return Err(ExecutorError::InvalidShape(
            "conflicting GGUF declarations or tensor geometry",
        ));
    }
    *slot = Some(observed);
    Ok(())
}

fn dim(shape: Shape, axis: usize) -> Result<u32> {
    u32::try_from(shape.dim(axis)?)
        .map_err(|_| ExecutorError::Overflow("GGUF tensor dimension exceeds u32"))
}

fn divide(width: u32, heads: u32) -> Result<u32> {
    if heads == 0 || width % heads != 0 {
        return Err(ExecutorError::InvalidShape(
            "GGUF attention projection is not head-aligned",
        ));
    }
    Ok(width / heads)
}

struct Scope<'a> {
    file: &'a Gguf,
    prefix: &'a str,
    // Only the initial parse needs access to frequency payloads.
    bytes: Option<&'a [u8]>,
}

pub(super) struct RotaryGeometry {
    width: u32,
    head_dim: u32,
    theta: f32,
}

impl<'a> Scope<'a> {
    fn value(&self, key: &str) -> Option<&'a Value> {
        if self.prefix.is_empty() {
            self.file.metadata.get(key)
        } else {
            self.file.metadata.get(&format!("{}{key}", self.prefix))
        }
    }

    fn scalar<T: Copy + PartialEq>(
        &self,
        names: &[&str],
        parse: fn(&Value) -> Result<T>,
    ) -> Result<Option<T>> {
        let mut result = None;
        for name in names {
            if let Some(value) = self.value(name) {
                agree(&mut result, parse(value)?)?;
            }
        }
        Ok(result)
    }

    fn number(&self, name: &str) -> Result<Option<u32>> {
        self.value(name).map(dimension).transpose()
    }

    fn check<T: Copy + PartialEq>(
        &self,
        names: &[&str],
        parse: fn(&Value) -> Result<T>,
        actual: T,
    ) -> Result<()> {
        agree(&mut self.scalar(names, parse)?, actual)
    }

    fn shape(&self, name: &str) -> Option<Shape> {
        self.file.tensor_shape(&format!("{}{name}", self.prefix))
    }

    fn required(&self, name: &str) -> Result<Shape> {
        self.shape(name).ok_or(ExecutorError::MissingRequiredTensor)
    }

    fn layer_count(&self) -> Result<usize> {
        let start = format!("{}model.layers.", self.prefix);
        let mut indexes = BTreeSet::new();
        for name in self.file.tensors.keys() {
            if let Some(local) = name.strip_prefix(&start) {
                let (index, _) = local
                    .split_once('.')
                    .ok_or(ExecutorError::InvalidLayout("GGUF layer name"))?;
                indexes.insert(
                    index
                        .parse::<usize>()
                        .map_err(|_| ExecutorError::InvalidLayout("GGUF layer index"))?,
                );
            }
        }
        if indexes.is_empty() || indexes.iter().copied().ne(0..indexes.len()) {
            return Err(ExecutorError::InvalidShape(
                "GGUF requires contiguous blocks starting at zero",
            ));
        }
        self.check(&["block_count"], unsigned, indexes.len() as u64)?;
        Ok(indexes.len())
    }

    fn inventory(&self) -> Result<Inventory> {
        let count = self.layer_count()?;
        let mut layers = reserved(count)?;
        let mut conv_width = self.number("shortconv.l_cache")?;
        let mut sandwich = None;
        let mut qk_norm = None;
        let mut gate = None;
        let mut projections = None;
        for index in 0..count {
            let prefix = format!("{}model.layers.{index}.", self.prefix);
            let role = |key: &str| self.file.tensor_shape(&format!("{prefix}{key}.weight"));
            let pre = role("post_operator_norm").is_some();
            let post = role("post_ffn_norm").is_some();
            agree(&mut sandwich, pre)?;
            agree(&mut sandwich, post)?;
            let has_conv = ["conv.in_proj", "conv.conv", "conv.out_proj"]
                .iter()
                .any(|key| role(key).is_some());
            if has_conv {
                let kernel = role("conv.conv").ok_or(ExecutorError::MissingRequiredTensor)?;
                let width = match kernel.rank() {
                    2 => dim(kernel, 1)?,
                    3 if kernel.dim(1)? == 1 => dim(kernel, 2)?,
                    _ => return Err(ExecutorError::InvalidShape("GGUF convolution kernel shape")),
                };
                agree(&mut conv_width, width)?;
                let start = format!("{prefix}self_attn.");
                if self
                    .file
                    .tensors
                    .range::<str, _>((
                        std::ops::Bound::Included(start.as_str()),
                        std::ops::Bound::Unbounded,
                    ))
                    .next()
                    .is_some_and(|(name, _)| name.starts_with(&start))
                {
                    return Err(ExecutorError::UnexpectedTensor);
                }
                layers.push(LayerKind::ShortConv);
            } else {
                let query_norm_shape = role("self_attn.q_layernorm");
                agree(&mut qk_norm, query_norm_shape.is_some())?;
                agree(&mut qk_norm, role("self_attn.k_layernorm").is_some())?;
                let projection = role("self_attn.gate_proj");
                agree(&mut gate, projection.is_some())?;
                if projections.is_none() {
                    projections = Some((
                        role("self_attn.q_proj").ok_or(ExecutorError::MissingRequiredTensor)?,
                        role("self_attn.k_proj").ok_or(ExecutorError::MissingRequiredTensor)?,
                        query_norm_shape,
                        projection,
                    ));
                }
                layers.push(LayerKind::FullAttention);
            }
        }
        let sliding_window = self.apply_pattern(&mut layers)?;
        let kv_heads = self.kv_heads(&layers)?;
        let attention = match projections {
            Some((q, k, norm, gate)) => self.attention(q, k, norm, gate, kv_heads)?,
            None => Attention::default(),
        };
        let sandwich = sandwich.unwrap_or(false);
        let qk_norm = qk_norm.unwrap_or(false);
        let gate = gate.unwrap_or(false);
        self.check(&["use_sandwich_norm"], flag, sandwich)?;
        self.check(
            &["attention.qk_norm", "qk_norm", "use_qk_norm"],
            flag,
            qk_norm,
        )?;
        self.check(
            &["attention.gate", "attention_gate", "use_attn_gate"],
            flag,
            gate,
        )?;
        Ok(Inventory {
            layers,
            conv_width,
            sliding_window,
            norm_style: self.norm_style(sandwich)?,
            qk_norm,
            gate,
            attention,
        })
    }

    fn norm_style(&self, sandwich: bool) -> Result<NormStyle> {
        let norm_style = if sandwich {
            NormStyle::SandwichNorm
        } else {
            NormStyle::PreNorm
        };
        if let Some(style) = self.value("norm_style") {
            let expected = if sandwich {
                "sandwich_norm"
            } else {
                "pre_norm"
            };
            if style.as_str() != Some(expected) {
                return Err(ExecutorError::InvalidArgument(
                    "GGUF norm style disagrees with weights",
                ));
            }
        }
        Ok(norm_style)
    }

    fn kv_heads(&self, layers: &[LayerKind]) -> Result<Option<u32>> {
        let counts = match self.value("attention.head_count_kv") {
            Some(Value::Array(counts)) => counts,
            scalar => return scalar.map(dimension).transpose(),
        };
        if counts.len() != layers.len() {
            return Err(ExecutorError::InvalidShape(
                "GGUF KV head counts must cover all blocks",
            ));
        }
        let mut heads = None;
        for (count, layer) in counts.iter().zip(layers) {
            let count = dimension(count)?;
            if (count == 0) != (*layer == LayerKind::ShortConv) {
                return Err(ExecutorError::InvalidShape(
                    "GGUF KV head counts must be zero exactly on convolution blocks",
                ));
            }
            if count != 0 {
                agree(&mut heads, count)?;
            }
        }
        Ok(heads)
    }

    fn attention(
        &self,
        query: Shape,
        key: Shape,
        norm: Option<Shape>,
        gate: Option<Shape>,
        kv_heads: Option<u32>,
    ) -> Result<Attention> {
        let q = dim(query, 0)?;
        let k = dim(key, 0)?;
        let mut size = self.scalar(
            &[
                "attention.key_length",
                "attention.value_length",
                "attention.head_dim",
                "head_dim",
            ],
            dimension,
        )?;
        if let Some(norm) = norm {
            agree(&mut size, dim(norm, 0)?)?;
        }
        if let Some(gate) = gate {
            agree(&mut size, divide(q, dim(gate, 0)?)?)?;
        }
        if let Some(heads) = self.number("attention.head_count")? {
            agree(&mut size, divide(q, heads)?)?;
        }
        if let Some(heads) = kv_heads {
            agree(&mut size, divide(k, heads)?)?;
        }
        let size = size.ok_or(ExecutorError::InvalidShape(
            "ambiguous GGUF attention head geometry",
        ))?;
        Ok(Attention {
            heads: divide(q, size)?,
            kv_heads: divide(k, size)?,
            size,
        })
    }

    fn apply_pattern(&self, layers: &mut [LayerKind]) -> Result<Option<u32>> {
        let mut declaration = self.value("attention.sliding").map(flag).transpose()?;
        let pattern = self.value("attention.sliding_window_pattern");
        let mut window = self.number("attention.sliding_window")?;
        // An encoder window applies to every attention block. Resolve it here
        // both for initial rotary validation and after companion metadata merges.
        if self.prefix == "audio.sequence."
            && let Some(size) = self.file.metadata.get("audio.window_size")
        {
            if declaration.is_some() || pattern.is_some() || window.is_some() {
                return Err(ExecutorError::InvalidArgument(
                    "ambiguous audio window declaration",
                ));
            }
            declaration = Some(true);
            window = Some(dimension(size)?);
        }
        let mut ordinal = 0;
        if let Some(Value::Array(values)) = pattern
            && values.len() != layers.len()
        {
            return Err(ExecutorError::InvalidShape(
                "GGUF sliding pattern must cover all blocks",
            ));
        }
        for (index, kind) in layers.iter_mut().enumerate() {
            let conv = *kind == LayerKind::ShortConv;
            if !conv {
                ordinal += 1;
            }
            let sliding = match pattern {
                Some(Value::Array(values)) => flag(&values[index])?,
                Some(value) => {
                    let period = dimension(value)?;
                    if period == 0 {
                        return Err(ExecutorError::InvalidArgument("zero GGUF sliding period"));
                    }
                    ordinal % period != 0
                }
                None => declaration.unwrap_or(false),
            };
            if !conv && sliding {
                *kind = LayerKind::SlidingAttention;
            }
        }
        if declaration
            .is_some_and(|enabled| enabled != layers.contains(&LayerKind::SlidingAttention))
        {
            return Err(ExecutorError::InvalidArgument(
                "conflicting GGUF sliding declaration",
            ));
        }
        Ok(window)
    }

    fn table_width(
        &self,
        key: &str,
        alias: &str,
        head_dim: u32,
        theta: f32,
        extent: &mut Option<u32>,
    ) -> Result<()> {
        if self.file.frequencies.is_empty() {
            return Ok(());
        }
        let mut found = false;
        for field in [key, alias] {
            let name = format!("{}{field}", self.prefix);
            let Some(&tensor) = self.file.frequencies.get(&name) else {
                continue;
            };
            if found {
                return Err(ExecutorError::DuplicateName);
            }
            found = true;
            if tensor.shape.rank() != 1 || tensor.encoding != Encoding::F32 {
                return Err(ExecutorError::InvalidShape(
                    "GGUF rotary frequencies require an F32 vector",
                ));
            }
            let raw = twice(dim(tensor.shape, 0)?)?;
            if raw > head_dim {
                return Err(ExecutorError::InvalidShape(
                    "GGUF rotary table exceeds head width",
                ));
            }
            let active = if let Some(geometry) = self.file.rotary_widths.get(&name) {
                if geometry.head_dim != head_dim || geometry.theta.to_bits() != theta.to_bits() {
                    return Err(ExecutorError::InvalidShape("GGUF rotary geometry changed"));
                }
                geometry.width
            } else {
                let bytes = self.bytes.ok_or(ExecutorError::MissingRequiredTensor)?;
                active_width(tensor.bytes(bytes)?, head_dim, theta, field == key)?
            };
            // A mask can be accompanied by the physical table width or by
            // its active width. Only the latter controls execution.
            if *extent == Some(raw) {
                *extent = Some(active);
            } else {
                agree(extent, active)?;
            }
        }
        Ok(())
    }

    fn rotary_dim(&self, sliding: bool, head_dim: u32, theta: f32) -> Result<u32> {
        let (dimension_key, key, alias) = if sliding {
            (
                "rope.dimension_count_swa",
                "rope.freqs_swa",
                "rope.inv_freq_swa",
            )
        } else {
            ("rope.dimension_count", "rope.freqs", "rope.inv_freq")
        };
        let mut extent = self.number(dimension_key)?;
        self.table_width(key, alias, head_dim, theta, &mut extent)?;
        for name in [key, alias] {
            if let Some(value) = self.value(name) {
                let vector = value.as_array().ok_or(ExecutorError::InvalidShape(
                    "expected GGUF rotary frequency vector",
                ))?;
                let pairs = u32::try_from(vector.len())
                    .map_err(|_| ExecutorError::Overflow("GGUF rotary pairs"))?;
                agree(&mut extent, twice(pairs)?)?;
                for (index, value) in vector.iter().enumerate() {
                    check_frequency(index, f64::from(positive(value)?), head_dim, theta)?;
                }
            }
        }
        let extent = extent.unwrap_or(head_dim);
        if extent > head_dim || extent % 2 != 0 || (head_dim != 0 && extent == 0) {
            return Err(ExecutorError::InvalidShape(
                "GGUF rotary extent must be even and fit the head",
            ));
        }
        Ok(extent)
    }

    fn dense_storage_dtype(&self) -> SequenceStorageDType {
        let mut common = None;
        for (name, tensor) in &self.file.tensors {
            let in_scope = if self.prefix.is_empty() {
                !["audio.", "predictor.", "codec."]
                    .iter()
                    .any(|scope| name.starts_with(scope))
            } else {
                name.starts_with(self.prefix)
            };
            if !in_scope {
                continue;
            }
            let dtype = match tensor.storage_dtype() {
                StorageDType::F32 | StorageDType::U8 => SequenceStorageDType::F32,
                StorageDType::F16 => SequenceStorageDType::F16,
                StorageDType::BF16 => SequenceStorageDType::BF16,
            };
            match common {
                None => common = Some(dtype),
                Some(previous) if previous != dtype => return SequenceStorageDType::F32,
                Some(_) => {}
            }
        }
        common.unwrap_or(SequenceStorageDType::F32)
    }

    fn architecture(&self) -> Option<&str> {
        self.file
            .metadata
            .get("general.architecture")
            .and_then(Value::as_str)
            .or_else(|| self.value("model_type").and_then(Value::as_str))
    }

    fn check_rope_scaling(&self) -> Result<()> {
        if self.value("rope.scaling.factor").is_some()
            || self.value("rope.scale_linear").is_some()
            || self
                .value("rope.scaling.type")
                .is_some_and(|kind| !matches!(kind.as_str(), Some("none" | "default")))
        {
            return Err(ExecutorError::Unsupported("scaled RoPE is unsupported"));
        }
        Ok(())
    }

    fn embedding_tied(&self, vocab: u32, replacement: bool) -> Result<bool> {
        let separate = self.shape("lm_head.weight").is_some();
        if separate && (vocab == 0 || replacement) {
            return Err(ExecutorError::UnexpectedTensor);
        }
        let mut declared = self.scalar(&["tie_embedding", "tie_word_embeddings"], flag)?;
        if replacement && vocab != 0 {
            // A classifier or pointer uses the table for input only.
            return Ok(declared.unwrap_or(true));
        }
        let tied = vocab != 0 && !separate;
        agree(&mut declared, tied)?;
        Ok(tied)
    }

    fn config(&self) -> Result<SequenceModelConfig> {
        self.check_rope_scaling()?;
        let Inventory {
            layers,
            conv_width,
            sliding_window,
            norm_style,
            qk_norm,
            gate,
            attention,
        } = self.inventory()?;
        let hidden = dim(self.required("model.embedding_norm.weight")?, 0)?;
        let intermediate = dim(self.required("model.layers.0.feed_forward.w1.weight")?, 0)?;
        let vocab = self
            .shape("model.embed_tokens.weight")
            .map(|shape| dim(shape, 0))
            .transpose()?
            .unwrap_or(0);
        let labels = self
            .shape("classification_head.weight")
            .map(|shape| dim(shape, 0))
            .transpose()?;
        self.check(&["embedding_length"], dimension, hidden)?;
        self.check(&["feed_forward_length"], dimension, intermediate)?;
        self.check(&["vocab_size"], dimension, vocab)?;
        let pointer = self.prefix.is_empty() && self.value("pointer_head.projection_dim").is_some();
        let tie_embedding = self.embedding_tied(vocab, pointer || labels.is_some())?;
        if let Some(declared) = self.number("num_labels")?
            && labels != Some(declared)
        {
            return Err(ExecutorError::InvalidShape(
                "GGUF classifier width disagrees with weights",
            ));
        }
        let norm_epsilon = self
            .scalar(&["attention.layer_norm_rms_epsilon", "norm_eps"], positive)?
            .ok_or(ExecutorError::InvalidArgument(
                "GGUF normalization epsilon missing",
            ))?;
        let theta = self.scalar(&["rope.freq_base"], positive)?;
        let sliding_theta = self.scalar(&["rope.freq_base_swa"], positive)?.or(theta);
        if (layers.contains(&LayerKind::FullAttention) && theta.is_none())
            || (layers.contains(&LayerKind::SlidingAttention) && sliding_theta.is_none())
        {
            return Err(ExecutorError::InvalidArgument("GGUF rotary base missing"));
        }
        let rope_theta = theta.or(sliding_theta).unwrap_or(0.0);
        let sliding_rope_theta = sliding_theta.unwrap_or(rope_theta);
        let config = SequenceModelConfig {
            architecture: self.architecture().map(str::to_owned),
            hidden_size: hidden,
            raw_intermediate_size: intermediate,
            effective_intermediate_size: intermediate,
            attention_heads: attention.heads,
            key_value_heads: attention.kv_heads,
            head_dim: attention.size,
            conv_width,
            vocab_size: vocab,
            layers,
            norm_style,
            qk_norm,
            attention_gate: gate,
            rope_theta,
            sliding_rope_theta,
            rope_dim: self.rotary_dim(false, attention.size, rope_theta)?,
            sliding_rope_dim: self.rotary_dim(true, attention.size, sliding_rope_theta)?,
            sliding_window,
            tie_embedding,
            norm_epsilon,
            block_norm_epsilon: self
                .scalar(&["block_norm_eps"], positive)?
                .unwrap_or(norm_epsilon),
            max_position_embeddings: self.value("context_length").map(unsigned).transpose()?,
            bos_token_id: self.number("bos_token_id")?,
            eos_token_id: self.number("eos_token_id")?,
            num_labels: labels,
            numerical_mode: NumericalMode::F32ReciprocalSqrtMultiply,
            weight_storage_dtype: self.dense_storage_dtype(),
        };
        self.validate_plan(&config, pointer)?;
        Ok(config)
    }

    fn validate_plan(&self, config: &SequenceModelConfig, pointer: bool) -> Result<()> {
        // Reuse the shared role inventory to validate every projection, kernel
        // and vector, even those not used to infer a dimension above.
        let plan = if pointer {
            ModelWeightPlan::pointer_backbone(config.clone(), WeightFormat::Dense, &HashMap::new())?
        } else {
            ModelWeightPlan::for_component(
                config.clone(),
                self.prefix,
                WeightFormat::Dense,
                &HashMap::new(),
            )?
        };
        for requirement in &plan.generic_plan().requirements {
            let tensor = self
                .file
                .tensors
                .get(&requirement.tensor_name)
                .ok_or(ExecutorError::MissingRequiredTensor)?;
            if !tensor.matches(requirement)? {
                return Err(ExecutorError::InvalidShape(
                    "GGUF shape differs from sequence requirement",
                ));
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct Attention {
    heads: u32,
    kv_heads: u32,
    size: u32,
}

struct Inventory {
    layers: Vec<LayerKind>,
    conv_width: Option<u32>,
    sliding_window: Option<u32>,
    norm_style: NormStyle,
    qk_norm: bool,
    gate: bool,
    attention: Attention,
}

fn twice(pairs: u32) -> Result<u32> {
    pairs
        .checked_mul(2)
        .ok_or(ExecutorError::Overflow("GGUF rotary extent"))
}

fn check_frequency(index: usize, value: f64, head_dim: u32, theta: f32) -> Result<()> {
    let pair = u32::try_from(index).map_err(|_| ExecutorError::Overflow("GGUF rotary pair"))?;
    // Partial rotation preserves the full split-half denominator.
    let expected = f64::from(theta).powf(-2.0 * f64::from(pair) / f64::from(head_dim));
    if !value.is_finite()
        || value <= 0.0
        || !expected.is_finite()
        || (value - expected).abs() > expected * 1e-5
    {
        return Err(ExecutorError::InvalidArgument(
            "GGUF frequencies disagree with split-half rotary geometry",
        ));
    }
    Ok(())
}

fn check_prefix(prefix: &str) -> Result<()> {
    if prefix.is_empty()
        || prefix
            .strip_suffix('.')
            .is_some_and(|path| path.split('.').all(|part| !part.is_empty()))
    {
        return Ok(());
    }
    Err(ExecutorError::InvalidArgument(
        "GGUF component prefix must end on a path boundary",
    ))
}

impl Gguf {
    pub fn sequence_config(&self, prefix: &str) -> Result<SequenceModelConfig> {
        check_prefix(prefix)?;
        Scope {
            file: self,
            prefix,
            bytes: None,
        }
        .config()
    }

    pub(crate) fn insert_media_metadata(&mut self, key: String, value: Value) -> Result<()> {
        if !COMPONENTS[..3].iter().any(|prefix| key.starts_with(prefix))
            || key.split('.').any(str::is_empty)
        {
            return Err(ExecutorError::InvalidLayout(
                "expected scoped GGUF media metadata",
            ));
        }
        match self.metadata.entry(key) {
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(value);
                Ok(())
            }
            std::collections::btree_map::Entry::Occupied(_) => Err(ExecutorError::DuplicateName),
        }
    }

    /// Materialize just this component. A missing component is an empty object.
    pub fn component_json(&self, prefix: &str) -> Result<Value> {
        check_prefix(prefix)?;
        let mut result = Map::new();
        for (key, value) in &self.metadata {
            if prefix.is_empty() && COMPONENTS[..3].iter().any(|&scope| key.starts_with(scope)) {
                continue;
            }
            let Some(path) = key.strip_prefix(prefix) else {
                continue;
            };
            let mut destination = &mut result;
            let mut path = path.split('.').peekable();
            while let Some(field) = path.next() {
                if path.peek().is_none() {
                    if destination
                        .insert(field.to_owned(), value.clone())
                        .is_some()
                    {
                        return Err(ExecutorError::DuplicateName);
                    }
                } else {
                    destination = destination
                        .entry(field)
                        .or_insert_with(|| Value::Object(Map::new()))
                        .as_object_mut()
                        .ok_or(ExecutorError::InvalidLayout(
                            "GGUF component metadata path conflict",
                        ))?;
                }
            }
        }
        Ok(Value::Object(result))
    }

    pub(super) fn validate_frequencies(&mut self, bytes: &[u8]) -> Result<()> {
        for name in self.frequencies.keys() {
            let (prefix, field) = name
                .rsplit_once("rope.")
                .ok_or(ExecutorError::InvalidLayout("GGUF frequency scope"))?;
            let config = Scope {
                file: self,
                prefix,
                bytes: Some(bytes),
            }
            .config()?;
            let (width, theta) = if field.ends_with("_swa") {
                (config.sliding_rope_dim, config.sliding_rope_theta)
            } else {
                (config.rope_dim, config.rope_theta)
            };
            self.rotary_widths.insert(
                name.clone(),
                RotaryGeometry {
                    width,
                    head_dim: config.head_dim,
                    theta,
                },
            );
        }
        Ok(())
    }
}

fn active_width(bytes: &[u8], head_dim: u32, theta: f32, allow_divisors: bool) -> Result<u32> {
    let words = bytes.as_chunks::<4>().0;
    if allow_divisors {
        // Unit divisors retain the unscaled base. Only a contiguous suffix
        // may suppress pairs; a table of arbitrary scales is not a mask.
        let active = words
            .iter()
            .take_while(|word| **word == 1_f32.to_le_bytes())
            .count();
        if active != 0
            && words[active..].iter().all(|word| {
                let divisor = f32::from_le_bytes(*word);
                divisor.is_finite() && divisor >= 1e10
            })
        {
            return twice(
                u32::try_from(active).map_err(|_| ExecutorError::Overflow("GGUF active pairs"))?,
            );
        }
    }
    for (index, word) in words.iter().enumerate() {
        check_frequency(index, f64::from(f32::from_le_bytes(*word)), head_dim, theta)?;
    }
    twice(u32::try_from(words.len()).map_err(|_| ExecutorError::Overflow("GGUF rotary pairs"))?)
}
