//! Physical spelling, alias partitioning and exact plan admission.

use super::super::paired::PairedPublication;
use super::{
    BTreeMap, BTreeSet, Destination, Encoding, ExecutorError, GROUP, Gguf, GgufOptions, HashMap,
    Publication, Result, Shape, StorageDType, Tensor, Upload, WeightFormat, WeightLayout,
    WeightPlan, WeightRequirement, reserved,
};
use minifield_engine_api::{InferenceCompletion, RangedWeightOps, TensorBinding};

const SCOPES: [&str; 3] = ["audio.sequence.", "predictor.sequence.", "codec.sequence."];

fn scope(name: &str) -> (&'static str, &str) {
    for prefix in SCOPES {
        if let Some(rest) = name.strip_prefix(prefix) {
            return (prefix, rest);
        }
    }
    if let Some(rest) = name.strip_prefix("a.gen.code.") {
        return ("predictor.sequence.", rest);
    }
    if let Some(rest) = name.strip_prefix("a.gen.wav.tfm.") {
        return ("codec.sequence.", rest);
    }
    if let Some(rest) = name.strip_prefix("a.") {
        return ("audio.sequence.", rest);
    }
    ("", name)
}

pub(super) fn is_media(name: &str) -> bool {
    name.starts_with("audio.")
        || name.starts_with("predictor.")
        || name.starts_with("codec.")
        || matches!(
            name,
            "a.gen.code.embd.weight" | "a.gen.code.out_embd.weight"
        )
}

// The physical adapter handles only documented singleton axes of these
// particular roles. The planner still checks every remaining dimension.
fn media(name: &str, tensor: &mut Tensor) -> Result<Option<String>> {
    if name == "a.gen.code.mask_embd" {
        if tensor.shape.rank() == 1 {
            tensor.shape = Shape::new(&[1, tensor.shape.dim(0)?])?;
        }
        return Ok(Some("predictor.mask_embd.weight".into()));
    }
    let Some((stem, suffix @ ("weight" | "bias"))) = name.rsplit_once('.') else {
        return Ok(None);
    };
    let target = match stem {
        "a.conv1d.0" => "audio.downsampler.conv_in",
        "a.conv1d.2" => "audio.downsampler.conv_mid",
        "a.conv1d.3" => "audio.downsampler.lin_mid",
        "a.conv1d.5" => "audio.downsampler.conv_end",
        "a.conv1d.6" => "audio.downsampler.lin_end",
        "a.pre_encode.out" => "audio.downsampler.lin_out",
        "mm.a.mlp.0" => "audio.projector.norm",
        "mm.a.mlp.1" => "audio.projector.linear1",
        "mm.a.mlp.3" => "audio.projector.linear2",
        "a.gen.code.proj_in" => "predictor.proj_in",
        "a.gen.code.head_norm" if suffix == "weight" => "predictor.head_norm",
        "a.gen.wav.quant.first.codebook" if suffix == "weight" => "codec.codebook",
        "a.gen.wav.quant.first.out_proj" => "codec.quant_proj",
        "a.gen.wav.tfm.in_proj" => "codec.input_proj",
        "a.gen.wav.tfm.out_proj" => "codec.output_proj",
        _ => return Ok(None),
    };
    let shape = tensor.shape;
    if stem.starts_with("a.conv1d.")
        && suffix == "bias"
        && shape.rank() == 3
        && shape.dim(1)? == 1
        && shape.dim(2)? == 1
    {
        tensor.shape = Shape::new(&[shape.dim(0)?])?;
    } else if matches!(stem, "a.conv1d.3" | "a.conv1d.6")
        && suffix == "weight"
        && shape.rank() == 4
        && shape.dim(2)? == 1
        && shape.dim(3)? == 1
    {
        tensor.shape = Shape::new(&[shape.dim(0)?, shape.dim(1)?])?;
    }
    Ok(Some(format!("{target}.{suffix}")))
}

pub(super) fn canonical(name: &str, tensor: &mut Tensor) -> Result<(String, bool)> {
    if let Some(canonical) = media(name, tensor)? {
        return Ok((canonical, false));
    }
    let (prefix, local) = scope(name);
    let simple = match local {
        "token_embd.weight" => "model.embed_tokens.weight",
        "output.weight" => "lm_head.weight",
        "output_norm.weight" => "model.embedding_norm.weight",
        "post_ln.weight" if name == "a.post_ln.weight" => "model.embedding_norm.weight",
        "classification_head.weight" => "classification_head.weight",
        "rope.inv_freq" | "rope.inv_freq_swa" => {
            return Ok((format!("{prefix}{local}"), true));
        }
        "rope_freqs.weight" | "rope_freqs" | "rope.freqs" => {
            return Ok((format!("{prefix}rope.freqs"), true));
        }
        "rope_freqs_swa.weight" | "rope_freqs_swa" | "rope.freqs_swa" => {
            return Ok((format!("{prefix}rope.freqs_swa"), true));
        }
        _ => {
            let Some(block) = local.strip_prefix("blk.") else {
                // Leave canonical names and unsplit tables intact.
                return Ok((name.to_owned(), false));
            };
            let (index, role) = block
                .split_once('.')
                .ok_or(ExecutorError::InvalidLayout("malformed GGUF block name"))?;
            if !index.bytes().all(|b| b.is_ascii_digit())
                || (index.starts_with('0') && index.len() > 1)
            {
                return Err(ExecutorError::InvalidLayout(
                    "non-canonical GGUF block index",
                ));
            }
            let role = match role.strip_suffix(".weight") {
                Some("attn_norm" | "ln1") => "operator_norm",
                Some("ffn_norm" | "ln2") => "ffn_norm",
                Some("post_attention_norm" | "attn_post_norm") => "post_operator_norm",
                Some("post_ffw_norm" | "ffn_post_norm") => "post_ffn_norm",
                Some("attn_q_norm") => "self_attn.q_layernorm",
                Some("attn_k_norm") => "self_attn.k_layernorm",
                Some("attn_gate") => "self_attn.gate_proj",
                Some("attn_q") => "self_attn.q_proj",
                Some("attn_k") => "self_attn.k_proj",
                Some("attn_v") => "self_attn.v_proj",
                Some("attn_output" | "attn_out") => "self_attn.out_proj",
                Some("ffn_gate") => "feed_forward.w1",
                Some("ffn_down") => "feed_forward.w2",
                Some("ffn_up") => "feed_forward.w3",
                Some("shortconv.in_proj" | "conv_pw1") => "conv.in_proj",
                Some("shortconv.conv" | "conv_dw") => "conv.conv",
                Some("shortconv.out_proj" | "conv_pw2") => "conv.out_proj",
                _ => return Err(ExecutorError::UnexpectedTensor),
            };
            return Ok((format!("{prefix}model.layers.{index}.{role}.weight"), false));
        }
    };
    Ok((format!("{prefix}{simple}"), false))
}

pub(super) struct Stack {
    source: Tensor,
    slices: BTreeSet<u32>,
}

impl Tensor {
    fn slice(self, index: u32) -> Result<Self> {
        if self.shape.rank() != 3 || u64::from(index) >= self.shape.dim(0)? {
            return Err(ExecutorError::InvalidShape(
                "GGUF stack requires a valid leading matrix index",
            ));
        }
        let count = usize::try_from(self.shape.dim(0)?)
            .map_err(|_| ExecutorError::Overflow("GGUF stack count"))?;
        if !self.len.is_multiple_of(count) {
            return Err(ExecutorError::InvalidShape("incomplete GGUF stack"));
        }
        let len = self.len / count;
        // Leading-axis slices preserve both row boundaries and source block alignment.
        let shape = Shape::new(&[self.shape.dim(1)?, self.shape.dim(2)?])?;
        let offset = usize::try_from(index)
            .ok()
            .and_then(|i| i.checked_mul(len))
            .and_then(|start| self.offset.checked_add(start))
            .ok_or(ExecutorError::Overflow("GGUF stack offset"))?;
        Ok(Self {
            shape,
            offset,
            len,
            ..self
        })
    }

    pub(super) fn matches(self, requirement: &WeightRequirement) -> Result<bool> {
        Ok(self.shape == requirement.source_shape
            || (requirement.layout == WeightLayout::ConvHiddenSingletonWidth
                && self.shape == requirement.layout.output_shape(requirement.source_shape)?))
    }

    fn packed(self, name: &str, options: GgufOptions) -> Result<bool> {
        if !options.repack_int8
            || self.encoding != Encoding::Q8
            || self.shape.rank() != 2
            || self.shape.dim(1)? % GROUP as u64 != 0
        {
            return Ok(false);
        }
        let local = scope(name).1;
        Ok(!matches!(
            local,
            "classification_head.weight"
                | "codec.codebook.weight"
                | "predictor.head_norm.weight"
                | "predictor.mask_embd.weight"
        ) && !local.starts_with("pointer.")
            && !local.ends_with(".conv.conv.weight")
            && !local.ends_with("norm.weight"))
    }
}

impl Gguf {
    #[must_use]
    pub fn has_tensor(&self, canonical: &str) -> bool {
        self.tensor_shape(canonical).is_some()
    }

    pub(crate) fn tensor_shape(&self, name: &str) -> Option<Shape> {
        self.tensors
            .get(name)
            .map(|tensor| tensor.shape)
            .or_else(|| self.stacks.get(name).map(|stack| stack.source.shape))
    }

    pub(crate) fn tensor_storage_dtype(&self, name: &str) -> Option<StorageDType> {
        self.tensors
            .get(name)
            .map(|tensor| tensor.storage_dtype())
            .or_else(|| {
                self.stacks
                    .get(name)
                    .map(|stack| stack.source.storage_dtype())
            })
    }

    /// Partition a stack without copying its payload. A flattened stack has
    /// exactly `books * rows` complete rows; no padding or unused tail is legal.
    pub(crate) fn alias_stack(
        &mut self,
        stem: &str,
        source: &str,
        books: u32,
        rows: u32,
    ) -> Result<()> {
        let count = u64::from(books);
        let rows = u64::from(rows);
        let tensor = self
            .tensors
            .get_mut(source)
            .ok_or(ExecutorError::MissingRequiredTensor)?;
        let shape = tensor.shape;
        match shape.rank() {
            3 if shape.dim(0)? == count && shape.dim(1)? == rows => {}
            2 if shape.dim(0)? == count * rows => {
                // Only the outer axes change; the contiguous GGML block axis
                // and the original encoded byte range are unchanged.
                tensor.shape = Shape::new(&[count, rows, shape.dim(1)?])?;
            }
            _ => {
                return Err(ExecutorError::InvalidShape(
                    "invalid stacked predictor table",
                ));
            }
        }
        for index in 0..books {
            self.alias(&format!("{stem}.{index}.weight"), source, Some(index))?;
        }
        Ok(())
    }

    /// Move a source spelling, or register one contiguous leading-axis matrix.
    /// Once a stack is split, no whole-source claim or repeated slice is legal.
    pub fn alias(&mut self, canonical: &str, source: &str, slice: Option<u32>) -> Result<()> {
        if canonical.is_empty() || canonical.len() > self.limits.max_tensor_name_bytes {
            return Err(ExecutorError::InvalidArgument("invalid GGUF alias name"));
        }
        if self.has_tensor(canonical) || self.frequencies.contains_key(canonical) {
            return Err(ExecutorError::DuplicateName);
        }
        let tensor = if let Some(index) = slice {
            let original = self
                .stacks
                .get(source)
                .map(|stack| stack.source)
                .or_else(|| self.tensors.get(source).copied())
                .ok_or(ExecutorError::MissingRequiredTensor)?;
            let matrix = original.slice(index)?;
            if original.shape.dim(0)? > self.limits.max_tensors as u64
                || (self.stacks.contains_key(source)
                    && self.tensors.len() >= self.limits.max_tensors)
            {
                return Err(ExecutorError::ResourceLimit(
                    "GGUF slice count exceeds loader limit",
                ));
            }
            let stack = if let Some(stack) = self.stacks.get_mut(source) {
                stack
            } else {
                let (name, source) = self
                    .tensors
                    .remove_entry(source)
                    .ok_or(ExecutorError::MissingRequiredTensor)?;
                self.stacks.entry(name).or_insert_with(|| Stack {
                    source,
                    slices: BTreeSet::new(),
                })
            };
            if !stack.slices.insert(index) {
                return Err(ExecutorError::DuplicateName);
            }
            matrix
        } else {
            self.tensors
                .remove(source)
                .ok_or(ExecutorError::MissingRequiredTensor)?
        };
        self.tensors.insert(canonical.to_owned(), tensor);
        Ok(())
    }

    fn check_stacks(&self) -> Result<()> {
        for stack in self.stacks.values() {
            if stack.slices.len() as u64 != stack.source.shape.dim(0)? {
                return Err(ExecutorError::MissingRequiredTensor);
            }
        }
        Ok(())
    }

    /// Per-matrix overrides after all physical companion aliases have been applied.
    pub fn quantization(&self, options: GgufOptions) -> Result<HashMap<String, WeightFormat>> {
        self.check_stacks()?;
        let mut overrides = HashMap::new();
        for (name, tensor) in &self.tensors {
            if tensor.packed(name, options)? {
                overrides.insert(name.clone(), WeightFormat::Int8V1);
            }
        }
        Ok(overrides)
    }

    pub(super) fn prepare<Fence: InferenceCompletion<Output = ()>, Buffer>(
        self,
        plan: WeightPlan,
        options: GgufOptions,
        retained_sources: u64,
        publication: &mut Publication<Fence, Buffer>,
        supports_native: &dyn Fn(StorageDType, Shape) -> bool,
    ) -> Result<Vec<Upload>> {
        let bindings = self.validate_plan(&plan)?;
        publication.prepare_with(&plan, bindings, plan.physical_count(), supports_native)?;
        let limit = self.limits.max_retained_host_bytes;
        let mut uploads = self.uploads(plan, options)?;
        for upload in &mut uploads {
            // Single-lane uploads stage one matrix (or codes + F32 scales),
            // never a whole decoded stack. Ranged writers budget by window.
            let elements = upload.tensor.shape.element_count()?;
            let decoded = if upload.scales.is_some() {
                elements.checked_add((elements / GROUP as u64) * 4)
            } else {
                upload.target.upload = publication.upload_dtype(upload.target.index)?;
                elements.checked_mul(upload.target.upload.byte_width())
            }
            .ok_or(ExecutorError::Overflow("GGUF decoded byte count"))?;
            let retained = decoded
                .checked_add(retained_sources)
                .ok_or(ExecutorError::Overflow("GGUF staging byte count"))?;
            if retained > limit || isize::try_from(decoded).is_err() {
                return Err(ExecutorError::ResourceLimit(
                    "GGUF source and decoded staging exceed limit",
                ));
            }
        }
        Ok(uploads)
    }

    pub(super) fn prepare_paired<B: RangedWeightOps>(
        self,
        plan: WeightPlan,
        options: GgufOptions,
        publication: &mut PairedPublication<B>,
        stages: [&WeightPlan; 2],
    ) -> Result<Vec<Upload>> {
        let bindings = self.validate_plan(&plan)?;
        publication.prepare(&plan, bindings, plan.physical_count(), stages)?;
        self.uploads(plan, options)
    }

    fn validate_plan(&self, plan: &WeightPlan) -> Result<Vec<TensorBinding>> {
        self.check_stacks()?;
        plan.validate(self.limits)?;
        if plan.config_name != "sequence" {
            return Err(ExecutorError::InvalidArgument(
                "GGUF requires a sequence weight plan",
            ));
        }
        role_bindings(plan)
    }

    fn uploads(self, plan: WeightPlan, options: GgufOptions) -> Result<Vec<Upload>> {
        let mut remaining = Targets::new(plan)?;
        let mut uploads = reserved(self.tensors.len())?;
        for (name, tensor) in self.tensors {
            let (target, scales) = if tensor.packed(&name, options)? {
                let (codes, scales) = remaining.split(&name, tensor.shape)?;
                (codes, Some(scales))
            } else {
                let (target, layout) = remaining.take(&name)?;
                let actual = tensor.storage_dtype();
                if target.storage != actual
                    || !matches!(
                        layout,
                        WeightLayout::Identity
                            | WeightLayout::Dense16
                            | WeightLayout::ConvHiddenSingletonWidth
                    )
                    || (tensor.shape != target.source && tensor.shape != target.operator)
                {
                    return Err(ExecutorError::InvalidShape(
                        "GGUF tensor does not match dense requirement",
                    ));
                }
                (target, None)
            };
            uploads.push(Upload {
                tensor,
                target,
                scales,
            });
        }
        if !remaining.physical.is_empty() {
            return Err(ExecutorError::MissingRequiredTensor);
        }
        Ok(uploads)
    }
}

struct Targets {
    physical: BTreeMap<String, (usize, Shape, StorageDType, WeightLayout)>,
}

impl Targets {
    fn new(plan: WeightPlan) -> Result<Self> {
        let mut physical = BTreeMap::new();
        for (index, req) in plan
            .requirements
            .into_iter()
            .filter(|req| req.tied_to_role.is_none())
            .enumerate()
        {
            let spec = (index, req.source_shape, req.storage_dtype, req.layout);
            if physical.insert(req.tensor_name, spec).is_some() {
                return Err(ExecutorError::InvalidTie);
            }
        }
        Ok(Self { physical })
    }

    fn take(&mut self, name: &str) -> Result<(Destination, WeightLayout)> {
        let (name, (index, source, storage, layout)) = self
            .physical
            .remove_entry(name)
            .ok_or(ExecutorError::UnexpectedTensor)?;
        let operator = layout.output_shape(source)?;
        Ok((
            Destination {
                index,
                name,
                storage,
                upload: storage.promoted_upload(),
                source,
                operator,
            },
            layout,
        ))
    }

    fn split(&mut self, name: &str, shape: Shape) -> Result<(Destination, Destination)> {
        let (codes, code_layout) = self.take(&format!("{name}.codes"))?;
        let (scales, scale_layout) = self.take(&format!("{name}.scales"))?;
        if code_layout != WeightLayout::SignedInt8Codes
            || codes.storage != StorageDType::U8
            || scales.storage != StorageDType::F16
            || scale_layout != WeightLayout::Identity
            || codes.source != shape
            || scales.source != Shape::new(&[shape.dim(0)?, shape.dim(1)? / GROUP as u64])?
        {
            return Err(ExecutorError::InvalidShape(
                "GGUF INT8 split does not match matrix",
            ));
        }
        Ok((codes, scales))
    }
}

// Unlike an imported dense manifest, a single GGUF byte range can produce
// two physical resident tensors. Assign indices to outputs, not source ranges.
fn role_bindings(plan: &WeightPlan) -> Result<Vec<TensorBinding>> {
    let mut physical = BTreeMap::new();
    let mut bindings = reserved(plan.requirements.len())?;
    for requirement in &plan.requirements {
        let tensor_index = if let Some(tie) = &requirement.tied_to_role {
            *physical
                .get(tie.as_str())
                .ok_or(ExecutorError::InvalidTie)?
        } else {
            let index = physical.len();
            physical.insert(requirement.role.as_str(), index);
            index
        };
        bindings.push(TensorBinding {
            role: requirement.role.clone(),
            tensor_index,
        });
    }
    Ok(bindings)
}
