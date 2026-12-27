//! Immutable prefix publication and independent branch storage.

use super::{
    AllocationClass, ExecutorError, InferenceOps, LayerCache, LayerKind, ModelContext,
    PrefixStorage, Rc, RectCopy2d, Result, SequencePrefix, Shape, Tensor, shape,
};

pub(super) fn allocate<B: InferenceOps>(
    backend: &mut B,
    shape: Shape,
    class: AllocationClass,
) -> Result<Tensor<B>> {
    let buffer = if class == AllocationClass::Scratch {
        backend.allocate_f32_uninit(shape, class)?
    } else {
        backend.allocate_f32_classified(shape, class)?
    };
    Ok(Tensor { buffer, shape })
}

pub(super) fn overwrite_cache<B: InferenceOps>(backend: &mut B, shape: Shape) -> Result<Tensor<B>> {
    Ok(Tensor {
        buffer: backend.allocate_f32_uninit(shape, AllocationClass::Cache)?,
        shape,
    })
}

pub(super) fn validate_storage<B: InferenceOps>(
    context: &ModelContext<B>,
    state: &PrefixStorage<B>,
) -> Result<()> {
    let config = context.config();
    let tokens = u64::try_from(state.history.len())
        .map_err(|_| ExecutorError::Overflow("prefix history exceeds u64"))?;
    if state.length > context.limits.max_logical_tokens
        || tokens > state.length
        || state.continuous != (tokens != state.length)
        || state.layers.len() != config.layers.len()
        || state.sampled.is_some() != state.sampled_id.is_some()
        || state
            .sampled_id
            .is_some_and(|id| state.next_logits.is_none() || id >= config.vocab_size)
    {
        return Err(ExecutorError::InvalidArgument(
            "prefix metadata differs from logical history",
        ));
    }
    let width = u64::from(config.key_value_heads) * u64::from(config.head_dim);
    for (layer, kind) in state.layers.iter().zip(&config.layers) {
        let valid = match (layer, kind) {
            (LayerCache::Packed(layer), LayerKind::FullAttention | LayerKind::SlidingAttention) => {
                layer.valid(*kind, state.length)
            }
            (LayerCache::Conv { history }, LayerKind::ShortConv) => {
                history.shape
                    == shape(
                        u64::from(config.conv_width.unwrap_or_default().saturating_sub(1)),
                        u64::from(config.hidden_size),
                    )?
            }
            (
                LayerCache::Attention { key, value, length },
                LayerKind::FullAttention | LayerKind::SlidingAttention,
            ) => {
                let cap = attention_capacity(context, *kind);
                let active = if *kind == LayerKind::SlidingAttention {
                    state.length.min(u64::from(
                        config.sliding_window.unwrap_or_default().saturating_sub(1),
                    ))
                } else {
                    state.length
                };
                *length == active && key.shape == shape(cap, width)? && key.shape == value.shape
            }
            _ => false,
        };
        if !valid {
            return Err(ExecutorError::InvalidArgument(
                "prefix layer layout or active length differs from model",
            ));
        }
    }
    Ok(())
}

fn attention_capacity<B: InferenceOps>(context: &ModelContext<B>, kind: LayerKind) -> u64 {
    let cap = context.limits.max_logical_tokens;
    if kind == LayerKind::SlidingAttention {
        cap.min(u64::from(
            context.config().sliding_window.unwrap_or_default(),
        ))
    } else {
        cap
    }
}

pub(super) fn publish<B: InferenceOps>(
    context: &ModelContext<B>,
    storage: PrefixStorage<B>,
) -> Result<SequencePrefix<B>> {
    context.validate_backend()?;
    validate_storage(context, &storage)?;
    for layer in &storage.layers {
        if let LayerCache::Packed(layer) = layer {
            layer.publish();
        }
    }
    Ok(SequencePrefix {
        owner: Rc::clone(&context.owner),
        lease: context.lease.clone(),
        config_sha256: context.weights.inner().config_sha256(),
        asset_sha256: context.weights.inner().asset_sha256(),
        numerical_mode: context.config().numerical_mode,
        storage: Rc::new(storage),
    })
}

pub(super) fn allocate_empty<B: InferenceOps>(
    context: &ModelContext<B>,
    backend: &mut B,
    rows: u64,
) -> Result<PrefixStorage<B>> {
    let config = context.config();
    let mut layers = Vec::new();
    layers
        .try_reserve_exact(config.layers.len())
        .map_err(|_| ExecutorError::ResourceLimit("prefix layer-state allocation failed"))?;
    let kv_width = u64::from(config.key_value_heads) * u64::from(config.head_dim);
    let mut groups = super::kv::Groups::new();
    for &kind in &config.layers {
        match kind {
            LayerKind::ShortConv => {
                let width = config
                    .conv_width
                    .ok_or(ExecutorError::InvalidShape("missing convolution width"))?;
                layers.push(LayerCache::Conv {
                    history: allocate(
                        backend,
                        shape(u64::from(width - 1), u64::from(config.hidden_size))?,
                        AllocationClass::Cache,
                    )?,
                });
            }
            _ if context.kv.precision == crate::KvPrecision::Int8G64 => {
                layers.push(LayerCache::Packed(
                    groups.stage(context, backend, kind, None, rows)?,
                ));
            }
            LayerKind::FullAttention | LayerKind::SlidingAttention => {
                let extent = shape(attention_capacity(context, kind), kv_width)?;
                layers.push(LayerCache::Attention {
                    key: allocate(backend, extent, AllocationClass::Cache)?,
                    value: allocate(backend, extent, AllocationClass::Cache)?,
                    length: 0,
                });
            }
        }
    }
    Ok(PrefixStorage {
        length: 0,
        history: Vec::new(),
        continuous: false,
        layers,
        next_logits: None,
        sampled: None,
        sampled_id: None,
    })
}

/// Allocate first so resource rejection cannot strand a partially recorded copy.
/// Only an active token history is copied. Unused cache rows are never copied.
pub(super) fn allocate_branch_storage<B: InferenceOps>(
    context: &ModelContext<B>,
    backend: &mut B,
    source: &PrefixStorage<B>,
    rows: u64,
    fork: bool,
) -> Result<PrefixStorage<B>> {
    validate_storage(context, source)?;
    let mut history = Vec::new();
    history
        .try_reserve_exact(source.history.len())
        .map_err(|_| ExecutorError::ResourceLimit("branch token-history allocation failed"))?;
    history.extend_from_slice(&source.history);
    let mut layers = Vec::new();
    layers
        .try_reserve_exact(source.layers.len())
        .map_err(|_| ExecutorError::ResourceLimit("branch layer-state allocation failed"))?;
    let mut groups = super::kv::Groups::new();
    for (layer, &kind) in source.layers.iter().zip(&context.config().layers) {
        layers.push(match layer {
            LayerCache::Packed(prior) => LayerCache::Packed(groups.stage(
                context,
                backend,
                kind,
                Some((prior, fork)),
                rows,
            )?),
            LayerCache::Conv { history } => LayerCache::Conv {
                history: overwrite_cache(backend, history.shape)?,
            },
            LayerCache::Attention { key, value, length } => LayerCache::Attention {
                key: allocate(backend, key.shape, AllocationClass::Cache)?,
                value: allocate(backend, value.shape, AllocationClass::Cache)?,
                length: *length,
            },
        });
    }
    Ok(PrefixStorage {
        length: source.length,
        history,
        continuous: source.continuous,
        layers,
        next_logits: None,
        sampled: None,
        sampled_id: None,
    })
}

/// Both source and target are already owned by the pending submission. Deep forks
/// stage logits and sample too, while appends stage only operands they consume.
pub(super) fn copy_branch_storage<B: InferenceOps>(
    backend: &B,
    source: &PrefixStorage<B>,
    destination: &mut PrefixStorage<B>,
) -> Result<()> {
    if source.layers.len() != destination.layers.len() || source.length != destination.length {
        return Err(ExecutorError::InvalidArgument(
            "branch layout differs from source prefix",
        ));
    }
    for (layer, target) in source.layers.iter().zip(&mut destination.layers) {
        match (layer, target) {
            (LayerCache::Packed(old), LayerCache::Packed(new)) => new.copy_from(backend, old)?,
            (LayerCache::Conv { history }, LayerCache::Conv { history: dest }) => {
                if history.shape.dim(0)? != 0 {
                    backend.copy(&mut dest.buffer, &history.buffer)?;
                }
            }
            (
                LayerCache::Attention { key, value, length },
                LayerCache::Attention {
                    key: dest_key,
                    value: dest_value,
                    ..
                },
            ) => {
                if *length != 0 {
                    let live = RectCopy2d::new(0, 0, 0, 0, *length, key.shape.dim(1)?);
                    backend.copy_rect_2d(&mut dest_key.buffer, &key.buffer, live)?;
                    backend.copy_rect_2d(&mut dest_value.buffer, &value.buffer, live)?;
                }
            }
            _ => {
                return Err(ExecutorError::InvalidArgument(
                    "branch layer differs from source prefix",
                ));
            }
        }
    }
    for (src, dest) in [
        (&source.next_logits, &mut destination.next_logits),
        (&source.sampled, &mut destination.sampled),
    ] {
        if let (Some(src), Some(dest)) = (src, dest) {
            backend.copy(&mut dest.buffer, &src.buffer)?;
        }
    }
    Ok(())
}
