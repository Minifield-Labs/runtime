//! Adapt both format readers to the same checked publication and resident graph.

use super::{
    BundleInventory, BundleOptions, BundleSource, ResidentModel,
    schema::{BundlePlan, RootPlan},
};
use crate::BitplaneHeadPolicy;
use crate::{
    LoadRequest, LoaderError, LoaderLimits, LoaderPoll, StorageDType, TypedWeights, WeightFormat,
    WeightLoadTask, WeightPlan,
    loaders::{
        gguf::{GgufLoadTask, GgufOptions},
        safetensors,
    },
};
use minifield_engine_api::{
    BackendLease, CompletionPoll, DType, EncoderOps, ExecutorError, InferenceCompletion,
    MemoryAssetProvider, MemoryAssetRead, OperationKind as Op, Result,
};
use sha2::{Digest, Sha256};
use std::{cell::RefCell, rc::Rc};

mod placed;
mod synthesis;
#[cfg(test)]
mod tests;

pub use placed::{PlacedLoadTask, PlacedSource};

impl BundleInventory {
    fn collect(bundle: &BundlePlan, merged: &WeightPlan) -> Result<Self> {
        let default = match &bundle.root {
            RootPlan::Sequence(plan) => plan.format(),
            RootPlan::Pointer(plan) => plan.format(),
        };
        let mut inventory = Self {
            parameter_count: 0,
            formats: Vec::new(),
            packed: Vec::new(),
        };
        for item in &merged.requirements {
            if item.tied_to_role.is_some() {
                continue;
            }
            let mut count = item.source_shape.element_count()?;
            if item.storage_dtype == StorageDType::U8 {
                let name =
                    item.tensor_name
                        .strip_suffix(".codes")
                        .ok_or(ExecutorError::InvalidLayout(
                            "unrecognized byte stream in model inventory",
                        ))?;
                let scheme = bundle.quantization.get(name).copied().unwrap_or(default);
                let per_byte = match scheme {
                    WeightFormat::TernaryV1 => 4,
                    WeightFormat::Nf4V1 => 2,
                    WeightFormat::Int8V1 => 1,
                    WeightFormat::Dense | WeightFormat::MixedV1 => {
                        return Err(ExecutorError::InvalidLayout(
                            "unresolved packed tensor encoding",
                        ));
                    }
                };
                count = count
                    .checked_mul(per_byte)
                    .ok_or(ExecutorError::Overflow("packed parameter count"))?;
                if !inventory.packed.contains(&scheme) {
                    inventory.packed.push(scheme);
                }
            } else {
                if !inventory.formats.contains(&item.storage_dtype) {
                    inventory.formats.push(item.storage_dtype);
                }
                if item.tensor_name.strip_suffix(".scales").is_some() {
                    continue;
                }
            }
            inventory.parameter_count = inventory
                .parameter_count
                .checked_add(count)
                .ok_or(ExecutorError::Overflow("bundle parameter count"))?;
        }
        Ok(inventory)
    }
}

struct Publication<Buffer> {
    bundle: BundlePlan,
    inventory: BundleInventory,
    preflight: Option<BackendLease>,
    predictor_scale: Option<Buffer>,
}

impl<Buffer> Publication<Buffer> {
    fn head_request(
        &self,
        policy: BitplaneHeadPolicy,
    ) -> Option<crate::loaders::bitplane::HeadRequest> {
        match &self.bundle.root {
            RootPlan::Sequence(plan) => plan.bitplane_request(policy),
            RootPlan::Pointer(_) => None,
        }
    }

    fn prepare(mut bundle: BundlePlan) -> Result<(Box<Self>, WeightPlan)> {
        let merged = bundle.merged()?;
        let inventory = BundleInventory::collect(&bundle, &merged)?;
        // Component plans already carry the resolved encodings. Do not keep a second
        // per-name lookup table alive for the duration of the upload.
        bundle.quantization = std::collections::HashMap::new();
        Ok((
            Box::new(Self {
                bundle,
                inventory,
                preflight: None,
                predictor_scale: None,
            }),
            merged,
        ))
    }
}

enum Reader<B: EncoderOps> {
    Safe {
        provider: MemoryAssetProvider,
        task: Box<WeightLoadTask<MemoryAssetRead, B::Fence, B::Buffer>>,
    },
    Gguf(Box<GgufLoadTask<B>>),
}

impl<B: EncoderOps> Reader<B> {
    fn begin(
        source: BundleSource,
        limits: LoaderLimits,
    ) -> Result<(Self, Box<Publication<B::Buffer>>)> {
        let (bytes, companion, config, repack_int8) = match source {
            BundleSource::Safetensors { config, weights } => {
                let stored = safetensors::inspect(config.len(), &weights, limits)?;
                let bundle = BundlePlan::safetensors(
                    &config,
                    &stored.header.parsed,
                    stored.format,
                    stored.quantization,
                    limits,
                )?;
                let (publication, plan) = Publication::prepare(bundle)?;
                let request = LoadRequest {
                    config_name: plan.config_name.clone(),
                    expected_config_sha256: Sha256::digest(&config).into(),
                    config_bytes: config,
                    declared_asset_bytes: stored.header.parsed.asset_bytes,
                    expected_asset_sha256: Sha256::digest(&weights).into(),
                    plan,
                    limits,
                };
                let task = WeightLoadTask::begin_checked(request, Some(stored.header))
                    .map_err(|e| e.cause)?;
                let read_limit = limits
                    .max_header_bytes
                    .max(limits.max_source_tensor_bytes)
                    .max(8);
                let provider = MemoryAssetProvider::new(weights, read_limit);
                return Ok((
                    Self::Safe {
                        provider,
                        task: Box::new(task),
                    },
                    publication,
                ));
            }
            BundleSource::Gguf { bytes, repack_int8 } => (bytes, None, None, repack_int8),
            BundleSource::GgufPair {
                bytes,
                companion,
                config,
                repack_int8,
            } => (bytes, Some(companion), config, repack_int8),
        };
        let options = GgufOptions { repack_int8 };
        let (task, publication) = GgufLoadTask::begin_owned(
            bytes,
            companion,
            config.as_ref(),
            limits,
            options,
            |index| {
                let bundle = BundlePlan::gguf(index, options, limits, config.as_deref())?;
                Publication::prepare(bundle)
            },
        )?;
        Ok((Self::Gguf(Box::new(task)), publication))
    }

    fn poll(
        &mut self,
        lane: &RefCell<B>,
        publication: &mut Publication<B::Buffer>,
    ) -> Result<LoaderPoll<TypedWeights<B::Buffer>>> {
        let mut backend = lane
            .try_borrow_mut()
            .map_err(|_| ExecutorError::BackendFailure("bundle backend is busy"))?;
        // Both readers bind this same backend below and check it on later polls.
        if let Some(checked) = publication.preflight.take() {
            let observed = backend.lease();
            if !checked.same_actual_instance(&observed) {
                return Err(ExecutorError::WrongBackend);
            }
            if checked.identity() != observed.identity() {
                return Err(ExecutorError::StaleBuffer);
            }
        }
        // Stage the constant under the same borrow that binds the reader's lease.
        // Its upload then shares the final weight fence, without a per-frame transfer.
        if publication.predictor_scale.is_none()
            && let Some(config) = &publication.bundle.predictor
        {
            publication.predictor_scale = Some(
                crate::codec::MaskedCodePredictor::upload_unit_scale(&mut *backend, config)?,
            );
        }
        Ok(match self {
            Self::Safe { provider, task } => task.poll_step(provider, &mut *backend),
            Self::Gguf(task) => task.poll_step(&mut *backend),
        })
    }

    fn cancel(&mut self) -> core::result::Result<(), LoaderError> {
        match self {
            Self::Safe { task, .. } => task.cancel(),
            Self::Gguf(task) => task.cancel(),
        }
    }
}

enum Phase<B: EncoderOps> {
    Reading(Reader<B>, Box<Publication<B::Buffer>>),
    Preparing(Box<synthesis::Preparing<B>>),
    Cancelled,
    Finished,
}

/// An unpublished graph. Each poll advances the reader or prompt preparation
/// by at most one step.
pub struct BundleLoadTask<B: EncoderOps> {
    // Drop the reader (including any unresolved submission) before the lane handle.
    phase: Phase<B>,
    kv: crate::KvOptions,
    backend: Rc<RefCell<B>>,
    options: BundleOptions,
}

impl<B: EncoderOps> BundleLoadTask<B> {
    pub fn new(
        backend: Rc<RefCell<B>>,
        source: BundleSource,
        options: BundleOptions,
    ) -> Result<Self> {
        Self::new_with_kv_options(backend, source, options, crate::KvOptions::default())
    }

    /// Apply the selected KV policy to every causal component in this bundle.
    pub fn new_with_kv_options(
        backend: Rc<RefCell<B>>,
        source: BundleSource,
        options: BundleOptions,
        kv: crate::KvOptions,
    ) -> Result<Self> {
        Self::new_with_kv_and_bitplane_head(
            backend,
            source,
            options,
            kv,
            BitplaneHeadPolicy::Disabled,
        )
    }

    /// Choose the physical vocabulary representation before any weight upload.
    /// Use one expected row for last-position decoding, even with long prompts.
    pub fn new_with_bitplane_head(
        backend: Rc<RefCell<B>>,
        source: BundleSource,
        options: BundleOptions,
        policy: BitplaneHeadPolicy,
    ) -> Result<Self> {
        Self::new_with_kv_and_bitplane_head(
            backend,
            source,
            options,
            crate::KvOptions::default(),
            policy,
        )
    }

    /// Select causal cache storage and the vocabulary representation independently.
    pub fn new_with_kv_and_bitplane_head(
        backend: Rc<RefCell<B>>,
        source: BundleSource,
        options: BundleOptions,
        kv: crate::KvOptions,
        policy: BitplaneHeadPolicy,
    ) -> Result<Self> {
        options.loader.validate()?;
        if options.max_tokens == 0 {
            return Err(ExecutorError::InvalidArgument(
                "bundle requires a positive token ceiling",
            ));
        }
        backend
            .try_borrow()
            .map_err(|_| ExecutorError::BackendFailure("bundle backend is busy"))?
            .poll_retired_fences()?;
        let (mut reader, mut publication) = Reader::begin(source, options.loader)?;
        if let Some(audio) = &publication.bundle.audio
            && let Some(streamed) = &audio.streamed
        {
            let device = backend
                .try_borrow()
                .map_err(|_| ExecutorError::BackendFailure("bundle backend is busy"))?;
            // The append stack also requires the dense, bias, GELU, add and copy
            // operations used by the stem, position table and projector.
            audio
                .sequence
                .as_ref()
                .ok_or(ExecutorError::MissingRequiredTensor)?
                .validate_stage_kernels(&*device, u64::from(streamed.max_positions))?;
            let caps = device.capabilities();
            for op in [Op::TemporalWindows, Op::Relu, Op::MeanPoolRows] {
                caps.validate(DType::F32, op, 2, 0, 0)?;
            }
            publication.preflight = Some(device.lease());
        }
        if let Some(plan) = &publication.bundle.synthesis {
            if kv.precision != crate::KvPrecision::F32 {
                return Err(ExecutorError::Unsupported("synthesis requires F32 caches"));
            }
            let device = backend
                .try_borrow()
                .map_err(|_| ExecutorError::BackendFailure("bundle backend is busy"))?;
            publication
                .bundle
                .preflight_synthesis(plan, &*device, options.max_tokens)?;
            publication.preflight = Some(device.lease());
        }
        if let Some(head) = publication.head_request(policy) {
            match &mut reader {
                Reader::Safe { task, .. } => task.select_head(Some(head)),
                Reader::Gguf(task) => task.select_head(head)?,
            }
        }
        Ok(Self {
            backend,
            options,
            phase: Phase::Reading(reader, publication),
            kv,
        })
    }
}

impl<B: EncoderOps> InferenceCompletion for BundleLoadTask<B> {
    type Output = ResidentModel<B>;

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        let (mut reader, mut publication) =
            match std::mem::replace(&mut self.phase, Phase::Finished) {
                Phase::Reading(reader, publication) => (reader, publication),
                Phase::Preparing(mut task) => {
                    let result = task.poll_step();
                    if matches!(result, CompletionPoll::Pending) {
                        self.phase = Phase::Preparing(task);
                    }
                    return result;
                }
                Phase::Cancelled => return CompletionPoll::Ready(Err(ExecutorError::Cancelled)),
                Phase::Finished => {
                    return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
                }
            };
        let weights = match reader.poll(&self.backend, &mut publication) {
            Err(error) => return CompletionPoll::Ready(Err(error)),
            Ok(LoaderPoll::Pending) => {
                self.phase = Phase::Reading(reader, publication);
                return CompletionPoll::Pending;
            }
            Ok(LoaderPoll::Ready(Err(error))) => return CompletionPoll::Ready(Err(error.cause)),
            Ok(LoaderPoll::Ready(Ok(weights))) => weights,
        };
        // Release the provider and the merged manifest before constructing runtime views.
        drop(reader);
        let Publication {
            bundle,
            inventory,
            predictor_scale,
            ..
        } = *publication;
        let model = match ResidentModel::bind(
            Rc::clone(&self.backend),
            bundle,
            weights,
            predictor_scale,
            inventory,
            self.options,
            self.kv,
        ) {
            Ok(model) => model,
            Err(error) => return CompletionPoll::Ready(Err(error)),
        };
        let Some(component) = &model.graph.synthesis else {
            return CompletionPoll::Ready(Ok(model));
        };
        match component.prepare() {
            Ok(task) => {
                self.phase = Phase::Preparing(synthesis::Preparing::new(task, model));
                CompletionPoll::Pending
            }
            Err(error) => CompletionPoll::Ready(Err(error)),
        }
    }

    fn cancel(&mut self) -> Result<()> {
        let result = match &mut self.phase {
            Phase::Reading(reader, _) => reader.cancel().map_err(|error| error.cause),
            Phase::Preparing(task) => task.cancel(),
            Phase::Cancelled | Phase::Finished => return Err(ExecutorError::CompletionConsumed),
        };
        // Drop retires any fence whose cancellation wasn't confirmed.
        self.phase = Phase::Cancelled;
        result
    }
}
