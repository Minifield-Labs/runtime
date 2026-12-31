//! Immutable prefix publication and independent branch storage.

use super::{
    AllocationClass, DeltaCache, ExecutorError, InferenceOps, LayerCache, LayerKind, ModelContext,
    PrefixStorage, Rc, Result, SequencePrefix, Shape, Tensor, TokenId, pages::Pages, shape,
};
use crate::sequence::Mixer;
use minifield_engine_api::DeltaSpec;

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

pub(super) fn delta_shapes(spec: DeltaSpec) -> Result<[Shape; 2]> {
    let rows = u64::from(spec.value().heads()) * u64::from(spec.key().head_dim());
    Ok([
        shape(u64::from(spec.taps() - 1), spec.channels())?,
        shape(rows, u64::from(spec.value().head_dim()))?,
    ])
}

pub(super) fn allocate_delta<B: InferenceOps>(
    backend: &mut B,
    spec: DeltaSpec,
) -> Result<Rc<DeltaCache<B>>> {
    overwrite_delta(backend, delta_shapes(spec)?)
}

fn overwrite_delta<B: InferenceOps>(
    backend: &mut B,
    [history, matrix]: [Shape; 2],
) -> Result<Rc<DeltaCache<B>>> {
    Ok(Rc::new(DeltaCache {
        history: overwrite_cache(backend, history)?,
        matrix: overwrite_cache(backend, matrix)?,
    }))
}

pub(super) fn validate_storage<B: InferenceOps>(
    context: &ModelContext<B>,
    state: &PrefixStorage<B>,
) -> Result<()> {
    let config = context.config();
    state.next_logits.validate(context)?;
    if let crate::sequence::weights::Branches::Cross { kv_heads, .. } = context.weights.branches {
        let width = u64::from(kv_heads) * u64::from(config.head_dim);
        let rows = state
            .memory
            .first()
            .ok_or(ExecutorError::InvalidShape("missing source memory"))?[0]
            .shape
            .dim(0)?;
        let expected = shape(rows, width)?;
        if rows == 0
            || rows > context.limits.max_logical_tokens
            || state.memory.len() != config.layers.len()
            || state
                .memory
                .iter()
                .flatten()
                .any(|tensor| tensor.shape != expected)
        {
            return Err(ExecutorError::InvalidShape("invalid source memory"));
        }
    }
    let tokens = u64::try_from(state.history.len())
        .map_err(|_| ExecutorError::Overflow("prefix history exceeds u64"))?;
    if state.length > context.limits.max_logical_tokens
        || tokens > state.length
        || state.continuous != (tokens != state.length)
        || state.layers.len() != config.layers.len()
        || state.sampled.is_some() != state.sampled_id.is_some()
        || state
            .sampled
            .as_ref()
            .is_some_and(|sample| sample.shape.rank() != 1 || sample.shape.dim(0) != Ok(1))
        || state
            .sampled_id
            .is_some_and(|id| state.next_logits.is_empty() || id >= config.vocab_size)
    {
        return Err(ExecutorError::InvalidArgument(
            "prefix metadata differs from logical history",
        ));
    }
    let width = u64::from(config.key_value_heads) * u64::from(config.head_dim);
    for (index, (layer, &kind)) in state.layers.iter().zip(&config.layers).enumerate() {
        let valid = match (layer, config.block(index)?.mixer) {
            (LayerCache::Delta(delta), Mixer::GatedDelta(spec)) => {
                [delta.history.shape, delta.matrix.shape] == delta_shapes(spec)?
            }
            (LayerCache::Packed(layer), Mixer::Full { .. } | Mixer::Sliding { .. }) => {
                context.kv.precision == crate::KvPrecision::Int8G64
                    && layer.valid(kind, state.length)
            }
            (LayerCache::Conv { history }, Mixer::ShortConv) => {
                history.shape
                    == shape(
                        u64::from(config.conv_width.unwrap_or_default().saturating_sub(1)),
                        u64::from(config.hidden_size),
                    )?
            }
            (
                LayerCache::Attention { pages, length },
                Mixer::Full { .. } | Mixer::Sliding { .. },
            ) => {
                let cap = attention_capacity(context, kind);
                let active = if kind.is_sliding() {
                    state.length.min(u64::from(
                        config.sliding_window.unwrap_or_default().saturating_sub(1),
                    ))
                } else {
                    state.length
                };
                context.kv.precision == crate::KvPrecision::F32
                    && *length == active
                    && pages.valid(cap, width, state.length, active)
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
    if kind.is_sliding() {
        cap.min(u64::from(
            context.config().sliding_window.unwrap_or_default(),
        ))
    } else {
        cap
    }
}

pub(super) fn publish<B: InferenceOps>(
    context: &ModelContext<B>,
    mut storage: PrefixStorage<B>,
) -> Result<SequencePrefix<B>> {
    context.validate_backend()?;
    for layer in &mut storage.layers {
        if let LayerCache::Attention { pages, .. } = layer {
            pages.confirmed();
        }
    }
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
    for (index, &kind) in config.layers.iter().enumerate() {
        match config.block(index)?.mixer {
            Mixer::GatedDelta(spec) => {
                // Empty prefills publish without recording a mixer. Only that
                // path needs zero-filled destinations rather than overwrites.
                let delta = if rows == 0 {
                    let [history, matrix] = delta_shapes(spec)?;
                    Rc::new(DeltaCache {
                        history: allocate(backend, history, AllocationClass::Cache)?,
                        matrix: allocate(backend, matrix, AllocationClass::Cache)?,
                    })
                } else {
                    allocate_delta(backend, spec)?
                };
                layers.push(LayerCache::Delta(delta));
            }
            Mixer::ShortConv => {
                let width = config
                    .conv_width
                    .ok_or(ExecutorError::InvalidShape("missing convolution width"))?;
                layers.push(LayerCache::Conv {
                    history: Rc::new(allocate(
                        backend,
                        shape(u64::from(width - 1), u64::from(config.hidden_size))?,
                        AllocationClass::Cache,
                    )?),
                });
            }
            _ if context.kv.precision == crate::KvPrecision::Int8G64 => {
                layers.push(LayerCache::Packed(
                    groups.stage(context, backend, kind, None, rows)?,
                ));
            }
            Mixer::Full { .. } | Mixer::Sliding { .. } => {
                layers.push(LayerCache::Attention {
                    pages: Pages::new(attention_capacity(context, kind), kv_width),
                    length: 0,
                });
            }
        }
    }
    Ok(PrefixStorage {
        memory: Vec::new(),
        length: 0,
        history: Rc::default(),
        continuous: false,
        layers,
        next_logits: super::bitplane::ScoreBoundary::Empty,
        sampled: None,
        sampled_id: None,
    })
}

/// Stage private recurrent state and reserve packed writes. F32 page
/// tables detach on demand; resampling keeps logits and token history shared.
pub(super) fn allocate_branch_storage<B: InferenceOps>(
    context: &ModelContext<B>,
    backend: &mut B,
    source: &PrefixStorage<B>,
    rows: u64,
    resample: bool,
) -> Result<PrefixStorage<B>> {
    let mut layers = Vec::new();
    layers
        .try_reserve_exact(source.layers.len())
        .map_err(|_| ExecutorError::ResourceLimit("branch layer-state allocation failed"))?;
    let mut groups = super::kv::Groups::new();
    for (layer, &kind) in source.layers.iter().zip(&context.config().layers) {
        layers.push(match layer {
            LayerCache::Delta(delta) => LayerCache::Delta(if resample {
                Rc::clone(delta)
            } else {
                overwrite_delta(backend, [delta.history.shape, delta.matrix.shape])?
            }),
            LayerCache::Packed(prior) => {
                LayerCache::Packed(groups.stage(context, backend, kind, Some(prior), rows)?)
            }
            LayerCache::Conv { history } => LayerCache::Conv {
                history: if resample {
                    Rc::clone(history)
                } else {
                    Rc::new(overwrite_cache(backend, history.shape)?)
                },
            },
            LayerCache::Attention { pages, length } => LayerCache::Attention {
                pages: pages.branch(),
                length: *length,
            },
        });
    }
    Ok(PrefixStorage {
        memory: source.memory.clone(),
        length: source.length,
        history: Rc::clone(&source.history),
        continuous: source.continuous,
        layers,
        next_logits: if resample {
            source.next_logits.shared()
        } else {
            super::bitplane::ScoreBoundary::Empty
        },
        sampled: None,
        sampled_id: None,
    })
}

pub(super) fn copy_convolution<B: InferenceOps>(
    backend: &B,
    source: &PrefixStorage<B>,
    destination: &mut PrefixStorage<B>,
) -> Result<()> {
    for (layer, target) in source.layers.iter().zip(&mut destination.layers) {
        if let (LayerCache::Packed(old), LayerCache::Packed(new)) = (layer, &*target) {
            new.copy_from(backend, old)?;
        } else if let (LayerCache::Conv { history }, LayerCache::Conv { history: dest }) =
            (layer, target)
            && history.shape.dim(0)? != 0
        {
            let dest = Rc::get_mut(dest).ok_or(ExecutorError::BackendFailure(
                "shared convolution destination",
            ))?;
            backend.copy(&mut dest.buffer, &history.buffer)?;
        }
    }
    Ok(())
}

impl<B: InferenceOps> PrefixStorage<B> {
    pub(super) fn reserve_tokens(&mut self, additional: usize) -> Result<()> {
        let allocation = |_| ExecutorError::ResourceLimit("token history allocation failed");
        if let Some(history) = Rc::get_mut(&mut self.history) {
            history.try_reserve(additional).map_err(allocation)?;
        } else {
            let count = self
                .history
                .len()
                .checked_add(additional)
                .ok_or(ExecutorError::Overflow("token history exceeds usize"))?;
            let mut history = Vec::new();
            history.try_reserve_exact(count).map_err(allocation)?;
            history.extend_from_slice(&self.history);
            #[cfg(test)]
            super::pages::detached_history();
            self.history = Rc::new(history);
        }
        Ok(())
    }

    pub(super) fn tokens_mut(&mut self) -> Result<&mut Vec<TokenId>> {
        Rc::get_mut(&mut self.history)
            .ok_or(ExecutorError::BackendFailure("shared history destination"))
    }
}
