//! Bind one authenticated inventory to two independent backend leases.

use std::cell::RefMut;

use minifield_engine_api::{
    AssetProvider, BackendKind, BackendLease, MAX_TENSOR_REQUIREMENTS, RangedWeightOps,
};

use super::{
    BundleInventory, BundleOptions, BundlePlan, BundleSource, CompletionPoll, EncoderOps,
    ExecutorError, GgufOptions, InferenceCompletion, LoaderLimits, MemoryAssetProvider, Rc,
    RefCell, ResidentModel, Result, TypedWeights, WeightPlan, safetensors, synthesis::Preparing,
};
use crate::{
    ModelWeightPlan, SequenceExecutionLimits, SequenceLut2Mode, SequenceModelConfig,
    codec::MaskedCodePredictor,
    loaders::{
        gguf::{OwnedIndex, paired::PairedGguf},
        safetensors::ranged::PairedReader,
    },
    sequence::stage::{
        StageWeights,
        continuation::{PairedSequence, StagePermit},
        placement::{PlacementPolicy, StagePlan},
    },
    session::{Graph, schema::placed::PlacedEnds},
};

/// One bounded configuration and an independently identified `SafeTensors` source.
/// The host must keep the provider bound to the same immutable asset and check
/// its length and identity before making the result available to clients.
pub struct PlacedSource<P: AssetProvider> {
    pub config: Vec<u8>,
    pub provider: P,
    pub asset_bytes: u64,
    /// Digest of the original prefix, header and payload in file order.
    pub expected_asset_sha256: [u8; 32],
    /// Maximum source bytes per request, including header reads.
    pub window_bytes: u64,
}

type Lanes<B> = [Rc<RefCell<B>>; 2];

fn borrow<B>(backends: &Lanes<B>) -> Result<[RefMut<'_, B>; 2]> {
    let [first, second] = backends.each_ref().map(|backend| {
        backend
            .try_borrow_mut()
            .map_err(|_| ExecutorError::BackendFailure("placed backend is busy"))
    });
    Ok([first?, second?])
}

fn distinct(first: &BackendLease, second: &BackendLease) -> Result<()> {
    let a = first.identity();
    let b = second.identity();
    // CPU lanes have independent allocators but no distinct device ordinals.
    if first.same_actual_instance(second)
        || a.kind != b.kind
        || (a.kind != BackendKind::Cpu && a.ordinal == b.ordinal)
    {
        return Err(ExecutorError::WrongBackend);
    }
    Ok(())
}

struct Request {
    policy: PlacementPolicy,
    window: u64,
}

struct SafeInput<B: RangedWeightOps, P: AssetProvider> {
    reader: PairedReader<B, P>,
    config: Vec<u8>,
    header: Option<safetensors::StoredRepresentation>,
}

struct GgufInput<B: RangedWeightOps> {
    reader: PairedGguf<B>,
    bundle: Option<BundlePlan>,
}

enum Reader<B: RangedWeightOps, P: AssetProvider> {
    Safe(Box<SafeInput<B, P>>),
    Gguf(Box<GgufInput<B>>),
}

impl<B: RangedWeightOps, P: AssetProvider> Reader<B, P> {
    fn bind(&mut self, backends: [&B; 2]) -> Result<()> {
        match self {
            Self::Safe(input) => input.reader.bind(backends),
            Self::Gguf(input) => input.reader.bind(backends),
        }
    }

    fn poll_source(&mut self) -> Result<bool> {
        match self {
            Self::Safe(input) => {
                input.header = input.reader.poll_header()?;
                Ok(input.header.is_some())
            }
            Self::Gguf(input) => input.reader.poll_hash(),
        }
    }

    fn prepare(
        &mut self,
        backends: &Lanes<B>,
        request: &Request,
        limits: LoaderLimits,
    ) -> Result<Candidate> {
        let place =
            |bundle, merged: &WeightPlan| Candidate::prepare(backends, request, bundle, merged);
        match self {
            Self::Safe(input) => {
                let stored = input
                    .header
                    .take()
                    .ok_or(ExecutorError::CompletionConsumed)?;
                let parsed = stored.header.parsed;
                let (bundle, merged) = BundlePlan::placed_safetensors(
                    &input.config,
                    &parsed,
                    stored.format,
                    stored.quantization,
                    &stored.dense_dtypes,
                    limits,
                )?;
                input.config = Vec::new();
                let (candidate, routes) = place(bundle, &merged)?;
                input.reader.prepare(parsed, &merged, routes.each_ref())?;
                Ok(candidate)
            }
            Self::Gguf(input) => {
                let bundle = input
                    .bundle
                    .take()
                    .ok_or(ExecutorError::CompletionConsumed)?;
                let (bundle, merged) = bundle.placed_inventory()?;
                let (candidate, routes) = place(bundle, &merged)?;
                input.reader.prepare(merged, routes.each_ref())?;
                Ok(candidate)
            }
        }
    }

    fn poll_weights(
        &mut self,
        backends: &mut [&mut B; 2],
    ) -> Result<Option<[TypedWeights<B::Buffer>; 2]>> {
        match self {
            Self::Safe(input) => input.reader.poll_weights(backends),
            Self::Gguf(input) => input.reader.poll_weights(backends),
        }
    }
}

struct Candidate {
    inventory: BundleInventory,
    config: SequenceModelConfig,
    plans: [ModelWeightPlan; 2],
    placement: StagePlan,
    ends: PlacedEnds,
}

impl Candidate {
    fn prepare<B: RangedWeightOps>(
        backends: &Lanes<B>,
        request: &Request,
        bundle: BundlePlan,
        merged: &WeightPlan,
    ) -> Result<(Self, [WeightPlan; 2])> {
        let inventory = BundleInventory::collect(&bundle, merged)?;
        let (root, ends) = bundle.split_placed()?;
        let max_tokens = request
            .policy
            .max_context_tokens
            .min(root.config().max_position_embeddings.unwrap_or(u64::MAX));
        let placement = StagePlan::select(
            &root,
            backends,
            request.policy,
            request.window,
            ends.extras(backends, max_tokens)?,
        )?;
        let plans = root.stages(placement.cut)?;
        for (plan, backend) in plans.iter().zip(borrow(backends)?) {
            plan.validate_stage_kernels(&*backend, placement.max_context_tokens)?;
        }
        let routes = ends.routes(&plans)?;
        let candidate = Self {
            inventory,
            config: root.config().clone(),
            plans,
            placement,
            ends,
        };
        Ok((candidate, routes))
    }

    fn bind<B: EncoderOps>(
        self,
        backends: &Lanes<B>,
        mut weights: [TypedWeights<B::Buffer>; 2],
        predictor_scale: Option<B::Buffer>,
        options: BundleOptions,
        permit: &StagePermit,
    ) -> Result<ResidentModel<B>> {
        let limits = SequenceExecutionLimits {
            max_logical_tokens: self.placement.max_context_tokens,
        };
        let mut stage = |index: usize| {
            let plan = &self.plans[index];
            let root = weights[index].take_plan(plan.generic_plan())?;
            plan.bind(root)
        };
        let stages = StageWeights::pair(
            backends,
            [stage(0)?, stage(1)?],
            limits,
            self.placement.max_step_rows,
        )?;
        let sequence = PairedSequence::new(stages, self.config, &self.placement, permit)?;
        ResidentModel::bind_placed(
            sequence,
            self.inventory,
            options,
            self.ends,
            backends,
            weights,
            predictor_scale,
        )
    }
}

struct Loading<B: RangedWeightOps, P: AssetProvider> {
    // Retire incomplete uploads before releasing the candidate's lane permit.
    reader: Reader<B, P>,
    predictor_scale: Option<B::Buffer>,
    request: Request,
    source_ready: bool,
    candidate: Option<(Candidate, StagePermit)>,
    waiting_for_stage: bool,
}

impl<B: EncoderOps + RangedWeightOps, P: AssetProvider> Loading<B, P> {
    fn advance(
        &mut self,
        backends: &Lanes<B>,
        limits: LoaderLimits,
    ) -> Result<Option<[TypedWeights<B::Buffer>; 2]>> {
        let [mut first, mut second] = borrow(backends)?;
        self.reader.bind([&first, &second])?;
        if self.candidate.is_some() {
            return self.reader.poll_weights(&mut [&mut first, &mut second]);
        }
        if !self.source_ready {
            drop((first, second));
            self.source_ready = self.reader.poll_source()?;
            return Ok(None);
        }
        let Some(permit) = StagePermit::acquire(&first.lease(), &second.lease()) else {
            self.waiting_for_stage = true;
            return Ok(None);
        };
        self.waiting_for_stage = false;
        drop((first, second));
        let plan = self.reader.prepare(backends, &self.request, limits)?;
        if let Some(config) = &plan.ends.predictor {
            // Recheck both leases under the upload borrow after preflight.
            // The constant shares the exit publication fence with the file weights.
            let [first, mut second] = borrow(backends)?;
            self.reader.bind([&first, &second])?;
            self.predictor_scale = Some(MaskedCodePredictor::upload_unit_scale(
                &mut *second,
                config,
            )?);
        }
        self.candidate = Some((plan, permit));
        Ok(None)
    }
}

enum Phase<B: EncoderOps + RangedWeightOps, P: AssetProvider> {
    Reading(Box<Loading<B, P>>),
    Preparing {
        // Retire prompt work and release the unpublished graph before either lane.
        task: Box<Preparing<B>>,
        graph: Rc<Graph<B>>,
        _permit: StagePermit,
    },
    Cancelled,
    Finished,
}

/// Cooperative load of a single causal vocabulary model across two lanes.
/// Only a complete, jointly fenced resident can be returned. Cancellation and
/// drop retire outstanding uploads and prompt work on their originating lanes.
pub struct PlacedLoadTask<B: EncoderOps + RangedWeightOps, P: AssetProvider> {
    phase: Phase<B, P>,
    backends: Lanes<B>,
    options: BundleOptions,
}

impl<B: EncoderOps + RangedWeightOps> PlacedLoadTask<B, MemoryAssetProvider> {
    /// Load one GGUF or an explicit GGUF pair. The window bounds each source
    /// range and each promoted or repacked upload on either lane.
    pub fn new_gguf(
        backends: [Rc<RefCell<B>>; 2],
        source: BundleSource,
        options: BundleOptions,
        policy: PlacementPolicy,
        window_bytes: u64,
    ) -> Result<Self> {
        Self::begin(backends, options, policy, window_bytes, |limits| {
            let (bytes, companion, config, repack_int8) = match source {
                BundleSource::Gguf { bytes, repack_int8 } => (bytes, None, None, repack_int8),
                BundleSource::GgufPair {
                    bytes,
                    companion,
                    config,
                    repack_int8,
                } => (bytes, Some(companion), config, repack_int8),
                BundleSource::Safetensors { .. } => {
                    return Err(ExecutorError::InvalidArgument("expected GGUF source"));
                }
            };
            let options = GgufOptions { repack_int8 };
            let mut owned = OwnedIndex::new(bytes, companion, config.as_ref(), limits)?;
            let bundle = BundlePlan::gguf(&mut owned.index, options, limits, config.as_deref())?;
            Ok(Reader::Gguf(Box::new(GgufInput {
                reader: PairedGguf::new(owned, options, window_bytes)?,
                bundle: Some(bundle),
            })))
        })
    }
}

impl<B: EncoderOps + RangedWeightOps, P: AssetProvider> PlacedLoadTask<B, P> {
    /// Backends are in execution order. Placement uses F32 caches and canonical
    /// weights; automatic optional repacking admits no duplicate streams.
    ///
    /// # Numerical limits
    ///
    /// Successful placement, replay from an immutable checkpoint and agreement
    /// between native hosts don't establish reference equivalence. When expert
    /// scores are nearly tied, streamed encoder drift can change which experts
    /// are selected and amplify downstream differences. Even identical supplied
    /// codes can yield different waveform samples if pitch or phase differs.
    /// Before release, verify each bundle against an independent reference
    /// using numerical tolerances agreed in advance.
    pub fn new(
        backends: [Rc<RefCell<B>>; 2],
        source: PlacedSource<P>,
        mut options: BundleOptions,
        policy: PlacementPolicy,
    ) -> Result<Self> {
        // A GGUF directory may also contain non-weight records. Only SafeTensors
        // has a one-to-one correspondence between records and physical roles.
        options.loader.max_tensors = options.loader.max_tensors.min(MAX_TENSOR_REQUIREMENTS);
        Self::begin(backends, options, policy, source.window_bytes, |limits| {
            let reader = PairedReader::new(
                source.provider,
                &source.config,
                source.asset_bytes,
                source.expected_asset_sha256,
                source.window_bytes,
                limits,
            )?;
            Ok(Reader::Safe(Box::new(SafeInput {
                reader,
                config: source.config,
                header: None,
            })))
        })
    }

    fn begin(
        backends: Lanes<B>,
        options: BundleOptions,
        mut policy: PlacementPolicy,
        window: u64,
        open: impl FnOnce(LoaderLimits) -> Result<Reader<B, P>>,
    ) -> Result<Self> {
        if options.max_tokens == 0 {
            return Err(ExecutorError::InvalidArgument("positive context required"));
        }
        if options.execution.lut2_mode == SequenceLut2Mode::DownOnly {
            return Err(ExecutorError::Unsupported("placed LUT2 repacking"));
        }
        if Rc::ptr_eq(&backends[0], &backends[1]) {
            return Err(ExecutorError::WrongBackend);
        }
        policy.max_context_tokens = policy.max_context_tokens.min(options.max_tokens);
        let mut reader = open(options.loader)?;
        {
            let [first, second] = borrow(&backends)?;
            distinct(&first.lease(), &second.lease())?;
            first.poll_retired_fences()?;
            second.poll_retired_fences()?;
            reader.bind([&*first, &*second])?;
        }
        Ok(Self {
            phase: Phase::Reading(Box::new(Loading {
                reader,
                predictor_scale: None,
                request: Request { policy, window },
                source_ready: false,
                candidate: None,
                waiting_for_stage: false,
            })),
            backends,
            options,
        })
    }

    /// The last poll yielded because another operation holds a required lane.
    /// Give that operation a turn before retrying this load.
    #[must_use]
    pub fn waiting_for_stage(&self) -> bool {
        matches!(&self.phase, Phase::Reading(load) if load.waiting_for_stage)
    }

    fn advance(&mut self) -> Result<Option<ResidentModel<B>>> {
        let (plan, permit, weights, predictor_scale) = match &mut self.phase {
            Phase::Reading(load) => {
                let Some(weights) = load.advance(&self.backends, self.options.loader)? else {
                    return Ok(None);
                };
                let (plan, permit) = load
                    .candidate
                    .take()
                    .ok_or(ExecutorError::CompletionConsumed)?;
                (plan, permit, weights, load.predictor_scale.take())
            }
            Phase::Preparing { task, graph, .. } => {
                // The prompt runs only on the exit lane. Check the entry lease too,
                // even on polls that yield before the final publication check.
                graph.validate_live()?;
                return match task.poll_step() {
                    CompletionPoll::Pending => Ok(None),
                    CompletionPoll::Ready(result) => result.map(Some),
                };
            }
            Phase::Cancelled => return Err(ExecutorError::Cancelled),
            Phase::Finished => return Err(ExecutorError::CompletionConsumed),
        };
        // Release the source before building device views, still under the joint permit.
        self.phase = Phase::Finished;
        let model = plan.bind(
            &self.backends,
            weights,
            predictor_scale,
            self.options,
            &permit,
        )?;
        let Some(component) = &model.graph.synthesis else {
            return Ok(Some(model));
        };
        let task = component.prepare()?;
        self.phase = Phase::Preparing {
            graph: Rc::clone(&model.graph),
            task: Preparing::new(task, model),
            _permit: permit,
        };
        Ok(None)
    }
}

impl<B: EncoderOps + RangedWeightOps, P: AssetProvider> InferenceCompletion
    for PlacedLoadTask<B, P>
{
    type Output = ResidentModel<B>;

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        let result = match self.advance() {
            Ok(None) => return CompletionPoll::Pending,
            Ok(Some(model)) => Ok(model),
            Err(error) => Err(error),
        };
        self.phase = Phase::Finished;
        CompletionPoll::Ready(result)
    }

    fn cancel(&mut self) -> Result<()> {
        let result = match &mut self.phase {
            Phase::Reading(load) => match &mut load.reader {
                Reader::Safe(input) => input.reader.cancel(),
                // Owned GGUF has no outstanding provider read. Dropping the
                // reader below retires both lanes before releasing the permit.
                Reader::Gguf(_) => Ok(()),
            },
            Phase::Preparing { task, .. } => task.cancel(),
            Phase::Cancelled | Phase::Finished => return Err(ExecutorError::CompletionConsumed),
        };
        self.phase = Phase::Cancelled;
        result
    }
}

#[cfg(test)]
mod warmup;

#[cfg(test)]
mod tests {
    use super::{BackendKind, BackendLease, ExecutorError, distinct};
    use minifield_engine_api::BackendIdentity;

    #[test]
    fn placed_load_requires_distinct_device_ordinals() {
        let device = |owner, ordinal| {
            BackendLease::new(BackendIdentity {
                kind: BackendKind::Other(1),
                ordinal,
                owner,
                generation: 0,
            })
        };
        let first = device(1, 0);
        assert_eq!(
            distinct(&first, &device(2, 0)),
            Err(ExecutorError::WrongBackend)
        );
        assert_eq!(distinct(&first, &device(1, 1)), Ok(()));
    }
}
