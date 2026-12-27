//! Media names only. Transformer aliases, layout reversal, slice bounds and
//! the final physical source accounting belong to the common GGUF adapter.

use minifield_engine_api::{ExecutorError, Result};
use serde_json::Value;

use super::{
    BundlePlan, Gguf, GgufOptions, LoaderLimits, Object, Planner, Source, WeightFormat,
    optional_object, positive, predictor_books,
};

impl BundlePlan {
    pub(crate) fn gguf(
        index: &mut Gguf,
        options: GgufOptions,
        limits: LoaderLimits,
    ) -> Result<Self> {
        limits.validate()?;
        let Value::Object(mut root) = index.component_json("")? else {
            return Err(ExecutorError::InvalidArgument("invalid GGUF root metadata"));
        };
        for name in ["audio", "predictor", "codec"] {
            let Value::Object(mut fields) = index.component_json(&format!("{name}."))? else {
                return Err(ExecutorError::InvalidArgument(
                    "invalid GGUF component metadata",
                ));
            };
            if !fields.is_empty() {
                normalize_array(&mut fields, "levels")?;
                normalize_array(&mut fields, "reveal_schedule")?;
                if root.insert(name.into(), Value::Object(fields)).is_some() {
                    return Err(ExecutorError::DuplicateName);
                }
            }
        }
        companion_aliases(index, &root, limits)?;
        let overrides = index.quantization(options)?;
        let format = if overrides.values().any(|scheme| scheme.is_packed()) {
            WeightFormat::MixedV1
        } else {
            WeightFormat::Dense
        };
        Planner::new(Source::Gguf(index), format, overrides, limits).build(&root)
    }
}

// GGUF metadata arrays can use string entries for the decimal integers.
// JSON bundles, in contrast, must contain actual integer values.
fn normalize_array(fields: &mut Object, name: &'static str) -> Result<()> {
    if let Some(Value::Array(values)) = fields.get_mut(name) {
        for value in values {
            if let Value::String(digits) = value {
                if !digits.bytes().all(|digit| digit.is_ascii_digit()) {
                    return Err(ExecutorError::InvalidArgument(name));
                }
                let n: u32 = digits
                    .parse()
                    .map_err(|_| ExecutorError::InvalidArgument(name))?;
                *value = n.into();
            }
        }
    }
    Ok(())
}

fn companion_aliases(index: &mut Gguf, root: &Object, limits: LoaderLimits) -> Result<()> {
    for (canonical, source) in [
        ("predictor.proj_in.weight", "a.gen.code.proj_in.weight"),
        ("predictor.proj_in.bias", "a.gen.code.proj_in.bias"),
        ("predictor.mask_embd.weight", "a.gen.code.mask_embd"),
        ("predictor.head_norm.weight", "a.gen.code.head_norm.weight"),
        (
            "codec.codebook.weight",
            "a.gen.wav.quant.first.codebook.weight",
        ),
        (
            "codec.quant_proj.weight",
            "a.gen.wav.quant.first.out_proj.weight",
        ),
        (
            "codec.quant_proj.bias",
            "a.gen.wav.quant.first.out_proj.bias",
        ),
        ("codec.input_proj.weight", "a.gen.wav.tfm.in_proj.weight"),
        ("codec.input_proj.bias", "a.gen.wav.tfm.in_proj.bias"),
        ("codec.output_proj.weight", "a.gen.wav.tfm.out_proj.weight"),
        ("codec.output_proj.bias", "a.gen.wav.tfm.out_proj.bias"),
    ] {
        if index.has_tensor(source) {
            index.alias(canonical, source, None)?;
        }
    }
    for (stem, source) in [
        ("codebook_embds", "a.gen.code.embd.weight"),
        ("out_embds", "a.gen.code.out_embd.weight"),
    ] {
        let Some(shape) = index.tensor_shape(source) else {
            continue;
        };
        let fields = optional_object(root, "predictor")?.ok_or(ExecutorError::UnexpectedTensor)?;
        let count = predictor_books(fields, limits)?;
        let vocab = positive(fields, "vocab_size")?;
        // Each slice's final width is checked against the inferred sequence
        // geometry in media_dtype, after all aliases have been registered.
        if shape.rank() != 3
            || shape.dim(0)? != u64::from(count)
            || shape.dim(1)? != u64::from(vocab)
            || shape.dim(2)? == 0
        {
            return Err(ExecutorError::InvalidShape(
                "invalid stacked predictor table",
            ));
        }
        for book in 0..count {
            index.alias(
                &format!("predictor.{stem}.{book}.weight"),
                source,
                Some(book),
            )?;
        }
    }
    Ok(())
}
