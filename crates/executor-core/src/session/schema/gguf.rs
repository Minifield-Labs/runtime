//! Adapt scoped GGUF metadata and checked physical roles to the common graph.

use minifield_engine_api::{ExecutorError, Result, Shape};
use serde_json::Value;

use super::{
    BundlePlan, Gguf, GgufOptions, LoaderLimits, Object, Planner, Source, WeightFormat,
    optional_object, positive, predictor_books,
};

mod sidecar;

impl BundlePlan {
    pub(crate) fn gguf(
        index: &mut Gguf,
        options: GgufOptions,
        limits: LoaderLimits,
        config: Option<&[u8]>,
    ) -> Result<Self> {
        limits.validate()?;
        if let Some(bytes) = config {
            sidecar::merge(index, bytes, limits)?;
        }
        let Value::Object(mut root) = index.component_json("")? else {
            return Err(ExecutorError::InvalidArgument("invalid GGUF root metadata"));
        };
        for name in ["audio", "predictor", "codec"] {
            let Value::Object(mut fields) = index.component_json(&format!("{name}."))? else {
                return Err(ExecutorError::InvalidArgument(
                    "invalid GGUF component metadata",
                ));
            };
            if let Some(enabled) = fields.remove("enabled") {
                match enabled {
                    Value::Bool(false) if fields.is_empty() => continue,
                    Value::Bool(true) => {
                        child(&mut fields, "sequence")?;
                    }
                    _ => {
                        return Err(ExecutorError::InvalidArgument(
                            "conflicting GGUF encoder declaration",
                        ));
                    }
                }
            }
            if index.has_tensor(&format!("{name}.sequence.model.embedding_norm.weight")) {
                child(&mut fields, "sequence")?;
            }
            if let Some(sequence) = optional_object(&fields, "sequence")?
                && sequence.contains_key("norm_eps")
                && optional_object(sequence, "attention")?
                    .is_some_and(|attention| attention.contains_key("layer_norm_rms_epsilon"))
            {
                return Err(ExecutorError::DuplicateName);
            }
            match name {
                "audio" => audio(index, &mut fields)?,
                "predictor" => predictor(index, &mut fields, limits)?,
                _ => codec(index, &mut fields)?,
            }
            if !fields.is_empty() {
                if fields.contains_key("projection_dim") {
                    let root_norm = index
                        .tensor_shape("model.embedding_norm.weight")
                        .ok_or(ExecutorError::MissingRequiredTensor)?;
                    declare(&mut fields, "projection_dim", root_norm.dim(0)?)?;
                }
                normalize_array(&mut fields, "levels")?;
                normalize_array(&mut fields, "reveal_schedule")?;
                if root.insert(name.into(), Value::Object(fields)).is_some() {
                    return Err(ExecutorError::DuplicateName);
                }
            }
        }
        let overrides = index.quantization(options)?;
        let format = if overrides.values().any(|scheme| scheme.is_packed()) {
            WeightFormat::MixedV1
        } else {
            WeightFormat::Dense
        };
        Planner::new(Source::Gguf(index), format, overrides, limits).build(&root)
    }
}

fn child<'a>(fields: &'a mut Object, key: &'static str) -> Result<&'a mut Object> {
    fields
        .entry(key)
        .or_insert_with(|| Value::Object(Object::new()))
        .as_object_mut()
        .ok_or(ExecutorError::InvalidArgument(key))
}

// A declared dimension is a constraint, never a replacement for physical shape.
fn declare(fields: &mut Object, key: &'static str, observed: u64) -> Result<()> {
    if fields
        .entry(key)
        .or_insert_with(|| observed.into())
        .as_u64()
        != Some(observed)
    {
        return Err(ExecutorError::InvalidShape(
            "GGUF media dimensions disagree",
        ));
    }
    Ok(())
}

fn ranked(shape: Shape, rank: u8) -> Result<Shape> {
    if shape.rank() != rank {
        return Err(ExecutorError::InvalidShape(
            "invalid GGUF media tensor rank",
        ));
    }
    Ok(shape)
}

fn audio(index: &Gguf, fields: &mut Object) -> Result<()> {
    if fields.contains_key("window_size") {
        child(fields, "sequence")?;
    }
    if let Some(shape) = index.tensor_shape("audio.downsampler.conv_in.weight") {
        let down = child(fields, "downsampler")?;
        declare(down, "stem_channels", ranked(shape, 4)?.dim(0)?)?;
        let out = index
            .tensor_shape("audio.downsampler.lin_out.weight")
            .ok_or(ExecutorError::MissingRequiredTensor)?;
        declare(down, "output_size", ranked(out, 2)?.dim(0)?)?;
    }
    if let Some(shape) = index.tensor_shape("audio.projector.linear1.weight") {
        declare(
            child(fields, "projector")?,
            "hidden_size",
            ranked(shape, 2)?.dim(0)?,
        )?;
    }
    Ok(())
}

fn predictor(index: &mut Gguf, fields: &mut Object, limits: LoaderLimits) -> Result<()> {
    const INPUT: &str = "a.gen.code.embd.weight";
    const OUTPUT: &str = "a.gen.code.out_embd.weight";
    if let Some(shape) = index.tensor_shape(INPUT) {
        declare(fields, "codebook_count", ranked(shape, 3)?.dim(0)?)?;
        declare(fields, "vocab_size", shape.dim(1)?)?;
    } else if let Some(shape) = index.tensor_shape("predictor.codebook_embds.0.weight") {
        declare(fields, "vocab_size", ranked(shape, 2)?.dim(0)?)?;
    }
    if let Some(shape) = index.tensor_shape("predictor.head_norm.weight") {
        declare(fields, "codebook_count", ranked(shape, 2)?.dim(0)?)?;
    }
    for (stem, source) in [("codebook_embds", INPUT), ("out_embds", OUTPUT)] {
        if index.has_tensor(source) {
            let count = predictor_books(fields, limits)?;
            let vocab = positive(fields, "vocab_size")?;
            index.alias_stack(&format!("predictor.{stem}"), source, count, vocab)?;
        }
    }
    Ok(())
}

fn codec(index: &Gguf, fields: &mut Object) -> Result<()> {
    if let Some(table) = index.tensor_shape("codec.codebook.weight") {
        declare(fields, "codebook_size", ranked(table, 2)?.dim(0)?)?;
        declare(fields, "fsq_dim", table.dim(1)?)?;
    }
    let input = if let Some(projection) = index.tensor_shape("codec.quant_proj.weight") {
        declare(fields, "projection_size", ranked(projection, 2)?.dim(0)?)?;
        Some(projection)
    } else {
        index.tensor_shape("codec.input_proj.weight")
    };
    if let Some(shape) = input
        && fields.contains_key("fsq_dim")
    {
        let width = ranked(shape, 2)?.dim(1)?;
        let dim = u64::from(positive(fields, "fsq_dim")?);
        if !width.is_multiple_of(dim) {
            return Err(ExecutorError::InvalidShape(
                "unaligned GGUF codebook projection",
            ));
        }
        declare(fields, "codebook_count", width / dim)?;
    }
    // Output rows determine the bin count but cannot distinguish odd from even FFTs.
    Ok(())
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
