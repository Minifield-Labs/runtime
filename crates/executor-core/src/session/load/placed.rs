//! Bind one authenticated inventory to two independent backend leases.

use std::cell::RefMut;

use minifield_engine_api::{
    AssetProvider, BackendKind, BackendLease, MAX_TENSOR_REQUIREMENTS, RangedWeightOps,
};

use super::{
    BundleInventory, BundleOptions, BundlePlan, CompletionPoll, EncoderOps, ExecutorError,
    InferenceCompletion, Rc, RefCell, ResidentModel, Result, TypedWeights, safetensors,
    synthesis::Preparing,
};
use crate::{
    ModelWeightPlan, SequenceExecutionLimits, SequenceLut2Mode, SequenceModelConfig,
    codec::MaskedCodePredictor,
    loaders::safetensors::ranged::PairedReader,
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
    config: Vec<u8>,
    policy: PlacementPolicy,
    window: u64,
}

struct Candidate {
    inventory: BundleInventory,
    config: SequenceModelConfig,
    plans: [ModelWeightPlan; 2],
    placement: StagePlan,
    ends: PlacedEnds,
}

impl Candidate {
    fn prepare<B: RangedWeightOps, P: AssetProvider>(
        reader: &mut PairedReader<B, P>,
        backends: &Lanes<B>,
        request: &Request,
        stored: safetensors::StoredRepresentation,
        limits: crate::LoaderLimits,
    ) -> Result<Self> {
        let parsed = stored.header.parsed;
        let (bundle, merged) = BundlePlan::placed_safetensors(
            &request.config,
            &parsed,
            stored.format,
            stored.quantization,
            &stored.dense_dtypes,
            limits,
        )?;
        let inventory = BundleInventory::collect(&bundle, &merged)?;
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
        reader.prepare(parsed, &merged, routes.each_ref())?;
        Ok(Self {
            inventory,
            config: root.config().clone(),
            plans,
            placement,
            ends,
        })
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
            StageWeights::new(Rc::clone(&backends[index]), plan.bind(root)?, limits)
        };
        let stages = [stage(0)?, stage(1)?];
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
    reader: PairedReader<B, P>,
    predictor_scale: Option<B::Buffer>,
    request: Request,
    header: Option<safetensors::StoredRepresentation>,
    candidate: Option<(Candidate, StagePermit)>,
    waiting_for_stage: bool,
}

impl<B: EncoderOps + RangedWeightOps, P: AssetProvider> Loading<B, P> {
    fn advance(
        &mut self,
        backends: &Lanes<B>,
        limits: crate::LoaderLimits,
    ) -> Result<Option<[TypedWeights<B::Buffer>; 2]>> {
        let [mut first, mut second] = borrow(backends)?;
        self.reader.bind([&first, &second])?;
        if self.candidate.is_some() {
            return self.reader.poll_weights(&mut [&mut first, &mut second]);
        }
        let Some(stored) = self.header.take() else {
            drop((first, second));
            self.header = self.reader.poll_header()?;
            return Ok(None);
        };
        let Some(permit) = StagePermit::acquire(&first.lease(), &second.lease()) else {
            self.header = Some(stored);
            self.waiting_for_stage = true;
            return Ok(None);
        };
        self.waiting_for_stage = false;
        drop((first, second));
        let plan = Candidate::prepare(&mut self.reader, backends, &self.request, stored, limits)?;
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
        self.request.config = Vec::new();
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
        mut policy: PlacementPolicy,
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
        options.loader.max_tensors = options.loader.max_tensors.min(MAX_TENSOR_REQUIREMENTS);
        let mut reader = PairedReader::new(
            source.provider,
            &source.config,
            source.asset_bytes,
            source.expected_asset_sha256,
            source.window_bytes,
            options.loader,
        )?;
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
                request: Request {
                    config: source.config,
                    policy,
                    window: source.window_bytes,
                },
                header: None,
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
            Phase::Reading(load) => load.reader.cancel(),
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
