//! Immutable execution views share checked operands; cursor state lives in `Session`.

use super::{
    BundleInventory, BundleOptions, ModelCapabilities, PrefixSharing, Session, SessionLimits,
    StagePlan,
    media::MediaWeights,
    schema::{
        AudioConfig, BundlePlan, CodecConfig, MediaPlan, PredictorConfig, RootPlan,
        placed::PlacedEnds, synthesis::SynthesisPlan,
    },
    shared_prefix::Domains,
};
use crate::{
    EncoderLimits, InferenceWork, ModelWeightPlan, SequenceClassifier, SequenceExecutionLimits,
    SequenceExecutionOptions, SequenceExecutor, SequenceModelConfig, SequencePointerEncoder,
    TypedWeights, WeightFormat,
    audio::AudioEncoder,
    codec::{FsqWaveformDecoder, MaskedCodePredictor, synthesis::Synthesis},
    sequence::stage::{continuation::PairedSequence, placement::Admission},
};
use minifield_engine_api::{EncoderOps, ExecutorError, Result};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

enum Root<B: EncoderOps> {
    Sequence(SequenceExecutor<B>),
    Paired(PairedSequence<B>),
    Pointer(SequencePointerEncoder<B>),
}

type RootInfo<'a> = (
    &'a SequenceModelConfig,
    WeightFormat,
    [u8; 32],
    [u8; 32],
    u64,
    u64,
);

impl<B: EncoderOps> Root<B> {
    fn info(&self) -> RootInfo<'_> {
        match self {
            Self::Sequence(executor) => executor.session_info(),
            Self::Paired(sequence) => sequence.session_info(),
            Self::Pointer(encoder) => encoder.session_info(),
        }
    }

    fn bind(
        backend: Rc<RefCell<B>>,
        plan: &RootPlan,
        weights: &mut TypedWeights<B::Buffer>,
        options: BundleOptions,
        shared_stack: Option<u32>,
        kv: crate::KvOptions,
    ) -> Result<(Self, Option<SequenceExecutor<B>>)> {
        match plan {
            RootPlan::Pointer(plan) => {
                let limits = EncoderLimits {
                    max_tokens: capacity(&plan.config().backbone, options.max_tokens.min(8192)),
                    max_questions: 4096,
                };
                let part = weights.take_plan(plan.generic_plan())?;
                let encoder =
                    SequencePointerEncoder::new(backend, Rc::new(plan.bind(part)?), limits)?;
                Ok((Self::Pointer(encoder), None))
            }
            RootPlan::Sequence(plan) => {
                let max_tokens = capacity(plan.config(), options.max_tokens);
                // One context must cover both kinds of row. Do not let an explicit
                // text-prefix view borrow the larger spectral allowance.
                let rows = spectral_capacity(max_tokens, shared_stack.unwrap_or(1))?;
                let executor = sequence(backend, weights, plan, rows, options.execution, kv)?;
                let decoder = shared_stack.map(|_| executor.fork_view());
                let root = if executor.limits().max_logical_tokens > max_tokens {
                    executor.limited_view(max_tokens)?
                } else {
                    executor
                };
                Ok((Self::Sequence(root), decoder))
            }
        }
    }

    fn backend(&self) -> Result<Rc<RefCell<B>>> {
        match self {
            Self::Sequence(executor) => Ok(executor.backend_handle()),
            Self::Pointer(encoder) => Ok(encoder.backend_handle()),
            Self::Paired(_) => Err(ExecutorError::InvalidArgument(
                "placed sequence has no single backend",
            )),
        }
    }

    fn capabilities(&self) -> ModelCapabilities {
        let (config, _, _, _, max_tokens, _) = self.info();
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        match self {
            Self::Pointer(_) => {
                inputs.push("pointers");
                outputs.push("pointers");
            }
            Self::Sequence(_) | Self::Paired(_) => {
                if config.vocab_size != 0 {
                    inputs.push("tokens");
                }
                if !matches!(self, Self::Sequence(root) if root.uses_source_memory()) {
                    inputs.push("embeddings");
                }
                if config.num_labels.is_some() {
                    outputs.push("classes");
                } else if config.vocab_size != 0 {
                    outputs.extend(["tokens", "logits"]);
                }
            }
        }
        ModelCapabilities {
            inputs,
            outputs,
            max_tokens,
            sample_rate: None,
        }
    }
}

pub(crate) struct Graph<B: EncoderOps> {
    primary: Root<B>,
    pub(super) audio: Option<AudioEncoder<B>>,
    pub(crate) predictor: Option<MaskedCodePredictor<B>>,
    pub(super) decoder: Option<FsqWaveformDecoder<B>>,
    pub(super) synthesis: Option<Rc<Synthesis<B>>>,
    // One set per participating backend, shared by all components on that lane.
    media: [Option<Rc<MediaWeights<B>>>; 2],
    shared_decoder: bool,
    capabilities: Rc<ModelCapabilities>,
}

impl<B: EncoderOps> Graph<B> {
    fn new(primary: Root<B>) -> Self {
        Self {
            capabilities: Rc::new(primary.capabilities()),
            primary,
            audio: None,
            predictor: None,
            decoder: None,
            synthesis: None,
            media: [None, None],
            shared_decoder: false,
        }
    }

    // Bind once per open: every append and checkpoint must use the same prefix
    // owner and cache geometry. Complete pointer requests have no causal cache.
    pub(super) fn session_view(self: &Rc<Self>, max_tokens: u64) -> Result<Rc<Self>> {
        if max_tokens == self.capabilities.max_tokens {
            return Ok(Rc::clone(self));
        }
        let primary = match &self.primary {
            Root::Sequence(root) => Root::Sequence(root.limited_view(max_tokens)?),
            Root::Paired(root) => Root::Paired(root.limited_view(max_tokens)?),
            Root::Pointer(_) => return Ok(Rc::clone(self)),
        };
        let decoder = self
            .decoder
            .as_ref()
            .map(|decoder| {
                let rows = spectral_capacity(max_tokens, decoder.config().frame_stack)?;
                decoder.limited_view(rows)
            })
            .transpose()?;
        Ok(Rc::new(Self {
            primary,
            audio: self
                .audio
                .as_ref()
                .map(|encoder| encoder.limited_view(max_tokens))
                .transpose()?,
            // Each prediction still processes a complete segment of codebooks.
            predictor: self.predictor.as_ref().map(MaskedCodePredictor::fork_view),
            decoder,
            // Code positions have an independent context and immutable prompt.
            synthesis: self.synthesis.clone(),
            media: self.media.clone(),
            shared_decoder: self.shared_decoder,
            capabilities: Rc::clone(&self.capabilities),
        }))
    }

    pub(super) fn root(&self) -> Option<&SequenceExecutor<B>> {
        match &self.primary {
            Root::Sequence(executor) => Some(executor),
            Root::Pointer(_) | Root::Paired(_) => None,
        }
    }

    pub(super) fn paired(&self) -> Option<&PairedSequence<B>> {
        match &self.primary {
            Root::Paired(sequence) => Some(sequence),
            Root::Sequence(_) | Root::Pointer(_) => None,
        }
    }

    pub(super) fn sequence_config(&self) -> Result<&SequenceModelConfig> {
        match &self.primary {
            Root::Sequence(root) => Ok(root.config()),
            Root::Paired(root) => Ok(root.session_info().0),
            Root::Pointer(_) => Err(super::step::UNAVAILABLE),
        }
    }

    pub(super) fn pointer(&self) -> Option<&SequencePointerEncoder<B>> {
        match &self.primary {
            Root::Pointer(encoder) => Some(encoder),
            Root::Sequence(_) | Root::Paired(_) => None,
        }
    }

    pub(super) fn capabilities(&self) -> &ModelCapabilities {
        &self.capabilities
    }

    // Executor views of the root share its buffers and counters, not its cursor. Visit
    // that context only once, even when the decoder has its own spectral position.
    fn sequences(&self) -> impl Iterator<Item = &SequenceExecutor<B>> {
        [
            self.root(),
            self.audio.as_ref().and_then(AudioEncoder::sequence),
            self.predictor.as_ref().map(MaskedCodePredictor::executor),
            self.decoder
                .as_ref()
                .filter(|_| !self.shared_decoder)
                .map(FsqWaveformDecoder::executor),
            self.synthesis.as_ref().map(|s| s.sequence()),
        ]
        .into_iter()
        .flatten()
    }

    pub(super) fn validate_live(&self) -> Result<()> {
        if let Some(sequence) = self.paired() {
            sequence.validate()?;
        }
        if let Some(pointer) = self.pointer() {
            pointer.validate_live()?;
        }
        for executor in self.sequences() {
            executor.validate_live()?;
        }
        for weights in self.media.iter().flatten() {
            weights.validate_live()?;
        }
        Ok(())
    }

    fn predictor_scale_bytes(&self) -> u64 {
        self.predictor
            .as_ref()
            .map_or(0, MaskedCodePredictor::unit_scale_bytes)
    }

    fn owned_bytes(&self) -> Result<u64> {
        let primary = match &self.primary {
            Root::Sequence(_) => 0, // Counted in sequences() below.
            Root::Pointer(_) | Root::Paired(_) => self.primary.info().5,
        };
        let media = self
            .media
            .iter()
            .flatten()
            .map(|w| w.owned_uploaded_bytes());
        let base = self.synthesis.as_ref().map_or(Ok(0), |s| s.base_bytes())?;
        self.sequences()
            .map(|executor| executor.session_info().5)
            .chain(media)
            .chain([self.predictor_scale_bytes(), base])
            .try_fold(primary, |sum, bytes| {
                sum.checked_add(bytes)
                    .ok_or(ExecutorError::Overflow("resident weight bytes"))
            })
    }

    pub(super) fn inference_work(&self) -> InferenceWork {
        let mut total = match &self.primary {
            Root::Sequence(_) => InferenceWork::default(),
            Root::Paired(sequence) => sequence.inference_work(),
            Root::Pointer(pointer) => pointer.inference_work(),
        };
        for executor in self.sequences() {
            let work = executor.inference_work();
            total.forward_passes = total.forward_passes.saturating_add(work.forward_passes);
            total.token_positions_processed = total
                .token_positions_processed
                .saturating_add(work.token_positions_processed);
            total.estimated_flops = total.estimated_flops.saturating_add(work.estimated_flops);
        }
        total
    }
}

fn capacity(config: &SequenceModelConfig, ceiling: u64) -> u64 {
    config
        .max_position_embeddings
        .map_or(ceiling, |limit| limit.min(ceiling))
}

fn spectral_capacity(max_tokens: u64, frame_stack: u32) -> Result<u64> {
    max_tokens
        .checked_mul(u64::from(frame_stack))
        .ok_or(ExecutorError::Overflow("decoder spectral position limit"))
}

fn sequence<B: EncoderOps>(
    backend: Rc<RefCell<B>>,
    weights: &mut TypedWeights<B::Buffer>,
    plan: &ModelWeightPlan,
    ceiling: u64,
    options: SequenceExecutionOptions,
    kv: crate::KvOptions,
) -> Result<SequenceExecutor<B>> {
    let limits = SequenceExecutionLimits {
        max_logical_tokens: capacity(plan.config(), ceiling),
    };
    let part = weights.take_plan(plan.generic_plan())?;
    SequenceExecutor::shared_with_kv(backend, plan.bind(part)?, limits, options, kv)
}

fn bind_media<B: EncoderOps>(
    plan: MediaPlan,
    weights: &mut TypedWeights<B::Buffer>,
    backend: &Rc<RefCell<B>>,
) -> Result<Rc<MediaWeights<B>>> {
    let part = weights.take_plan(plan.generic_plan())?;
    MediaWeights::bind(plan, part, Rc::clone(backend)).map(Rc::new)
}

struct OutputPlan<B: EncoderOps> {
    predictor: Option<PredictorConfig>,
    predictor_scale: Option<B::Buffer>,
    codec: Option<CodecConfig>,
    shared_decoder: Option<SequenceExecutor<B>>,
    synthesis: Option<Box<SynthesisPlan>>,
}

impl<B: EncoderOps> Graph<B> {
    fn bind(
        backend: Rc<RefCell<B>>,
        bundle: BundlePlan,
        mut weights: TypedWeights<B::Buffer>,
        predictor_scale: Option<B::Buffer>,
        options: BundleOptions,
        kv: crate::KvOptions,
    ) -> Result<Self> {
        let BundlePlan {
            root,
            audio,
            predictor,
            codec,
            synthesis,
            media,
            ..
        } = bundle;
        let shared_stack = codec
            .as_ref()
            .filter(|c| c.sequence.is_none())
            .map(|c| c.frame_stack);
        let (primary, shared_decoder) =
            Root::bind(backend, &root, &mut weights, options, shared_stack, kv)?;
        let mut graph = Self::new(primary);
        if audio.is_some() || predictor.is_some() || codec.is_some() || synthesis.is_some() {
            let lane = graph.primary.backend()?;
            let operands = bind_media(media, &mut weights, &lane)?;
            if let Some(config) = audio {
                graph.bind_audio(
                    config,
                    &operands,
                    Rc::clone(&lane),
                    &mut weights,
                    options.execution,
                    kv,
                )?;
            }
            graph.bind_outputs(
                OutputPlan {
                    predictor,
                    predictor_scale,
                    codec,
                    shared_decoder,
                    synthesis,
                },
                &operands,
                lane,
                &mut weights,
                options.execution,
                kv,
            )?;
            graph.media[0] = Some(operands);
        }
        if !weights.tensors().is_empty() {
            return Err(ExecutorError::UnexpectedTensor);
        }
        Ok(graph)
    }

    fn bind_audio(
        &mut self,
        mut config: AudioConfig,
        operands: &Rc<MediaWeights<B>>,
        backend: Rc<RefCell<B>>,
        weights: &mut TypedWeights<B::Buffer>,
        options: SequenceExecutionOptions,
        kv: crate::KvOptions,
    ) -> Result<()> {
        // Block positions count unpooled rows. Neither the root cursor
        // ceiling nor its causal cache precision applies to this stack.
        let (limit, use_root_kv) = match &config.streamed {
            Some(streamed) => (u64::from(streamed.max_positions), false),
            None => (self.capabilities.max_tokens, config.causal),
        };
        let precision = if use_root_kv {
            kv
        } else {
            crate::KvOptions::default()
        };
        let executor = config
            .sequence
            .take()
            .map(|plan| sequence(backend, weights, &plan, limit, options, precision))
            .transpose()?;
        let encoder = if self.paired().is_some() {
            AudioEncoder::new_placed(config, executor, Rc::clone(operands))?
        } else {
            AudioEncoder::new(config, executor, Rc::clone(operands))?
        };
        let input = if encoder.is_streamed() {
            "mel_block"
        } else {
            "mel"
        };
        Rc::make_mut(&mut self.capabilities).inputs.push(input);
        self.audio = Some(encoder);
        Ok(())
    }

    fn bind_outputs(
        &mut self,
        outputs: OutputPlan<B>,
        operands: &Rc<MediaWeights<B>>,
        backend: Rc<RefCell<B>>,
        weights: &mut TypedWeights<B::Buffer>,
        options: SequenceExecutionOptions,
        kv: crate::KvOptions,
    ) -> Result<()> {
        let capabilities = Rc::make_mut(&mut self.capabilities);
        if let Some(config) = outputs.predictor {
            // Each prediction covers all books, independently of the frame limit.
            let executor = sequence(
                Rc::clone(&backend),
                weights,
                &config.sequence,
                u64::from(config.codebook_count),
                options,
                crate::KvOptions::default(),
            )?;
            self.predictor = Some(MaskedCodePredictor::new(
                config,
                executor,
                Rc::clone(operands),
                outputs
                    .predictor_scale
                    .ok_or(ExecutorError::MissingRequiredTensor)?,
            )?);
            capabilities.outputs.push("codes");
        }
        if let Some(mut config) = outputs.codec {
            let executor = if let Some(plan) = config.sequence.take() {
                sequence(
                    Rc::clone(&backend),
                    weights,
                    &plan,
                    spectral_capacity(capabilities.max_tokens, config.frame_stack)?,
                    options,
                    kv,
                )?
            } else {
                self.shared_decoder = true;
                outputs
                    .shared_decoder
                    .ok_or(ExecutorError::InvalidArgument(
                        "decoder needs a causal sequence",
                    ))?
            };
            capabilities.inputs.push("codes");
            capabilities.outputs.push("pcm");
            capabilities.sample_rate = Some(config.sample_rate);
            self.decoder = Some(FsqWaveformDecoder::new(
                config,
                executor,
                Rc::clone(operands),
            )?);
        }
        if let Some(plan) = outputs.synthesis {
            self.bind_synthesis(plan, operands, backend, weights, options)?;
        }
        Ok(())
    }

    fn bind_synthesis(
        &mut self,
        plan: Box<SynthesisPlan>,
        operands: &Rc<MediaWeights<B>>,
        backend: Rc<RefCell<B>>,
        weights: &mut TypedWeights<B::Buffer>,
        options: SequenceExecutionOptions,
    ) -> Result<()> {
        let limit = plan
            .sequence
            .config()
            .max_position_embeddings
            .ok_or(ExecutorError::InvalidArgument("missing code context"))?;
        let executor = sequence(
            backend,
            weights,
            &plan.sequence,
            limit,
            options,
            crate::KvOptions::default(),
        )?;
        let capabilities = Rc::make_mut(&mut self.capabilities);
        capabilities.inputs.push("conditioned_tokens");
        capabilities.outputs.push("conditioned_pcm");
        capabilities.sample_rate = Some(plan.harmonic.sample_rate);
        self.synthesis = Some(Synthesis::new(plan, Rc::clone(operands), executor));
        Ok(())
    }
}

/// Checked, immutable resources shared by any number of sessions on their creating lane.
pub struct ResidentModel<B: EncoderOps> {
    pub(crate) graph: Rc<Graph<B>>,
    domains: Domains<B>,
    inventory: Option<BundleInventory>,
    tokenizer_hash: [u8; 32],
    resident_bytes: u64,
}

impl<B: EncoderOps> ResidentModel<B> {
    fn publish(
        graph: Graph<B>,
        inventory: Option<BundleInventory>,
        tokenizer_hash: [u8; 32],
    ) -> Result<Self> {
        graph.validate_live()?;
        if graph.capabilities.outputs.is_empty() {
            return Err(ExecutorError::InvalidArgument(
                "model has no prediction output",
            ));
        }
        Ok(Self {
            resident_bytes: graph.owned_bytes()?,
            graph: Rc::new(graph),
            domains: Domains::new(),
            inventory,
            tokenizer_hash,
        })
    }

    pub(super) fn bind(
        backend: Rc<RefCell<B>>,
        bundle: BundlePlan,
        weights: TypedWeights<B::Buffer>,
        predictor_scale: Option<B::Buffer>,
        inventory: BundleInventory,
        options: BundleOptions,
        kv: crate::KvOptions,
    ) -> Result<Self> {
        let graph = Graph::bind(backend, bundle, weights, predictor_scale, options, kv)?;
        Self::publish(graph, Some(inventory), options.tokenizer_hash)
    }

    pub(super) fn bind_placed(
        sequence: PairedSequence<B>,
        inventory: BundleInventory,
        options: BundleOptions,
        ends: PlacedEnds,
        backends: &[Rc<RefCell<B>>; 2],
        weights: [TypedWeights<B::Buffer>; 2],
        predictor_scale: Option<B::Buffer>,
    ) -> Result<Self> {
        let mut generated = [0; 2];
        for (index, stage) in sequence.plan().stages.iter().enumerate() {
            if !Rc::ptr_eq(&sequence.backends()[index], &backends[index]) {
                return Err(ExecutorError::WrongBackend);
            }
            generated[index] = stage
                .weight_bytes
                .checked_sub(stage.root_weight_bytes)
                .and_then(|n| n.checked_sub(weights[index].owned_uploaded_bytes()))
                .ok_or(ExecutorError::InvalidLayout(
                    "placed auxiliary weight bytes",
                ))?;
        }
        let mut graph = Graph::new(Root::Paired(sequence));
        let [mut entry, mut exit] = weights;
        let [input, output] = ends.media;
        if let Some(config) = ends.audio {
            let operands = bind_media(input, &mut entry, &backends[0])?;
            graph.bind_audio(
                config,
                &operands,
                Rc::clone(&backends[0]),
                &mut entry,
                options.execution,
                crate::KvOptions::default(),
            )?;
            graph.media[0] = Some(operands);
        }
        if ends.predictor.is_some() || ends.codec.is_some() || ends.synthesis.is_some() {
            let operands = bind_media(output, &mut exit, &backends[1])?;
            graph.bind_outputs(
                OutputPlan {
                    predictor: ends.predictor,
                    predictor_scale,
                    codec: ends.codec,
                    shared_decoder: None,
                    synthesis: ends.synthesis,
                },
                &operands,
                Rc::clone(&backends[1]),
                &mut exit,
                options.execution,
                crate::KvOptions::default(),
            )?;
            graph.media[1] = Some(operands);
        }
        if generated != [0, graph.predictor_scale_bytes()] {
            return Err(ExecutorError::InvalidLayout(
                "placed auxiliary weight bytes",
            ));
        }
        if !entry.tensors().is_empty() || !exit.tensors().is_empty() {
            return Err(ExecutorError::UnexpectedTensor);
        }
        Self::publish(graph, Some(inventory), options.tokenizer_hash)
    }

    /// Admission report for both stages in execution order, including device
    /// identities and generations. A single-backend graph has no placement.
    #[must_use]
    pub fn placement(&self) -> Option<&StagePlan> {
        self.graph.paired().map(PairedSequence::plan)
    }

    /// Cumulative work recorded by the paired root stages across all sessions,
    /// excluding the encoder and synthesis sequences. A single backend has no
    /// placement. Recorded work includes operations later cancelled or discarded.
    #[must_use]
    pub fn placement_work(&self) -> Option<InferenceWork> {
        self.graph.paired().map(PairedSequence::inference_work)
    }

    /// Adopt a preloaded sequence. Its host retains the original inventory evidence.
    pub fn from_executor(executor: SequenceExecutor<B>) -> Result<Self> {
        Self::publish(Graph::new(Root::Sequence(executor)), None, [0; 32])
    }

    /// Adopt the immutable classifier weights, not a caller's cached prefix.
    pub fn from_classifier(classifier: SequenceClassifier<B>) -> Result<Self> {
        Self::from_executor(classifier.into_executor())
    }

    pub fn from_pointer(encoder: SequencePointerEncoder<B>) -> Result<Self> {
        Self::publish(Graph::new(Root::Pointer(encoder)), None, [0; 32])
    }

    #[must_use]
    pub fn config(&self) -> &SequenceModelConfig {
        self.graph.primary.info().0
    }
    #[must_use]
    pub fn format(&self) -> WeightFormat {
        self.graph.primary.info().1
    }
    #[must_use]
    pub fn config_hash(&self) -> [u8; 32] {
        self.graph.primary.info().2
    }
    #[must_use]
    pub fn weights_hash(&self) -> [u8; 32] {
        self.graph.primary.info().3
    }
    #[must_use]
    pub fn tokenizer_hash(&self) -> [u8; 32] {
        self.tokenizer_hash
    }
    #[must_use]
    pub fn inventory(&self) -> Option<&BundleInventory> {
        self.inventory.as_ref()
    }
    /// Resident bytes for this graph only, including constants, immutable prompt
    /// state and admitted backend repacks. Excludes per-session storage.
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }
    #[must_use]
    pub fn capabilities(&self) -> &ModelCapabilities {
        self.graph.capabilities()
    }

    /// Return the logical rows for a fresh ordinary mel segment, checking the
    /// encoder context. The caller must budget these rows and any later input
    /// or generation against the session limit.
    pub fn mel_rows(&self, frames: u64, bands: u32) -> Result<u64> {
        let encoder = self.graph.audio.as_ref().ok_or(super::step::UNAVAILABLE)?;
        if encoder.is_streamed() {
            return Err(super::step::UNAVAILABLE);
        }
        if frames == 0 || bands != encoder.mel_bins() {
            return Err(ExecutorError::InvalidShape(
                "expected nonempty time-major mel rows",
            ));
        }
        let rows = frames.div_ceil(encoder.stride() as u64);
        if encoder
            .sequence()
            .is_some_and(|s| rows > s.limits().max_logical_tokens)
        {
            return Err(ExecutorError::ResourceLimit(
                "audio sequence exceeds context",
            ));
        }
        Ok(rows)
    }

    /// Check streamed feature geometry and return `(encoder_end, root_rows)`.
    /// Both trims count stem output rows. Supply position zero on reset.
    /// The caller must check position continuity and the remaining root budget.
    pub fn mel_block_rows(
        &self,
        frame_count: u64,
        bands: u32,
        trim_left: u64,
        trim_right: u64,
        position: u64,
    ) -> Result<(u64, u64)> {
        let encoder = self.graph.audio.as_ref().ok_or(super::step::UNAVAILABLE)?;
        if bands != encoder.mel_bins() {
            return Err(ExecutorError::InvalidShape("audio block width mismatch"));
        }
        encoder.block_extent(frame_count, trim_left, trim_right, position)
    }

    /// Shared backbone dispatches of two or more independent decode rows.
    #[must_use]
    pub fn decode_batches(&self) -> u64 {
        self.graph
            .root()
            .map_or(0, SequenceExecutor::decode_batches)
    }

    /// Release abandoned sequence storage after the host polls retired fences
    /// on every participating backend. Visit every resident on the lane, even if
    /// its last session closed while a submission was in flight.
    pub fn release_retired(&self) -> Result<()> {
        let mut result = self
            .graph
            .paired()
            .map_or(Ok(()), PairedSequence::release_retired);
        // A stale lane must not prevent retirement on the other lane.
        for executor in self.graph.sequences() {
            result = result.and(executor.release_retired());
        }
        result
    }

    /// Open an isolated cursor without consulting other sessions' prefills.
    pub fn open(&self, limits: SessionLimits) -> Result<Session<B>> {
        self.open_with_prefix_sharing(limits, PrefixSharing::Isolated)
    }

    /// Choose token-prefill sharing for the lifetime of this stepped session.
    /// Explicit prefix operations do not participate in automatic sharing.
    pub fn open_with_prefix_sharing(
        &self,
        limits: SessionLimits,
        sharing: PrefixSharing,
    ) -> Result<Session<B>> {
        if limits.max_tokens == 0 {
            return Err(ExecutorError::InvalidArgument(
                "session requires a positive token limit",
            ));
        }
        if limits.max_tokens > self.capabilities().max_tokens {
            return Err(ExecutorError::ResourceLimit(
                "session exceeds resident capacity",
            ));
        }
        if let Some(sequence) = self.graph.paired() {
            if sharing != PrefixSharing::Isolated {
                return Err(ExecutorError::InvalidArgument(
                    "placed sequences require isolated prefix sharing",
                ));
            }
            sequence.admit(Admission::Operation { private_growth: 0 })?;
        }
        self.graph.validate_live()?;
        match sharing {
            PrefixSharing::Isolated => {
                Session::new(self.graph.session_view(limits.max_tokens)?, limits, None)
            }
            PrefixSharing::Resident => {
                let domain = self.domains.acquire(&self.graph, limits.max_tokens)?;
                Session::new(Rc::clone(&domain.graph), limits, Some(domain))
            }
        }
    }
}

// Explicit host prefix operations are an alternative to stepped session state. In
// particular the classifier's mutable shared-head cache belongs to just one open.
enum View<B: EncoderOps> {
    SteppedOnly,
    Executor(SequenceExecutor<B>),
    Classifier(SequenceClassifier<B>),
    Pointer(SequencePointerEncoder<B>),
}

pub(super) struct Views<B: EncoderOps> {
    view: View<B>,
    selected: Cell<bool>,
}

impl<B: EncoderOps> Views<B> {
    pub(super) fn stepped_only() -> Self {
        Self {
            view: View::SteppedOnly,
            selected: Cell::new(false),
        }
    }

    pub(super) fn new(graph: &Graph<B>, limits: SessionLimits) -> Result<Self> {
        let view = match &graph.primary {
            // A restricted session never needs explicit views or classifier selectors.
            _ if limits.max_tokens < graph.capabilities.max_tokens => {
                return Ok(Self::stepped_only());
            }
            Root::Paired(_) => return Ok(Self::stepped_only()),
            // A root-only view can't carry source memory, encoder or synthesis state.
            Root::Sequence(executor)
                if graph.synthesis.is_some()
                    || executor.uses_source_memory()
                    || graph.audio.as_ref().is_some_and(AudioEncoder::is_streamed) =>
            {
                return Ok(Self::stepped_only());
            }
            Root::Sequence(executor) if executor.config().num_labels.is_some() => {
                View::Classifier(SequenceClassifier::from_executor(executor.fork_view())?)
            }
            Root::Sequence(executor) => View::Executor(executor.fork_view()),
            Root::Pointer(encoder) => View::Pointer(encoder.fork_view()),
        };
        Ok(Self {
            view,
            selected: Cell::new(false),
        })
    }

    pub(super) fn selected(&self) -> bool {
        self.selected.get()
    }
}

impl<B: EncoderOps> Session<B> {
    /// Cumulative recorded work on this graph, including work later discarded.
    #[must_use]
    pub fn inference_work(&self) -> InferenceWork {
        self.graph.inference_work()
    }

    pub fn executor_mut(&mut self) -> Result<&mut SequenceExecutor<B>> {
        self.check_view()?;
        let View::Executor(executor) = &mut self.views.view else {
            return Err(ExecutorError::InvalidArgument(
                "model has no plain sequence view",
            ));
        };
        self.views.selected.set(true);
        Ok(executor)
    }

    pub fn classifier(&self) -> Result<&SequenceClassifier<B>> {
        self.check_view()?;
        let View::Classifier(classifier) = &self.views.view else {
            return Err(ExecutorError::InvalidArgument("model has no classifier"));
        };
        self.views.selected.set(true);
        Ok(classifier)
    }

    pub fn classifier_mut(&mut self) -> Result<&mut SequenceClassifier<B>> {
        self.check_view()?;
        let View::Classifier(classifier) = &mut self.views.view else {
            return Err(ExecutorError::InvalidArgument("model has no classifier"));
        };
        self.views.selected.set(true);
        Ok(classifier)
    }

    pub fn pointer_mut(&mut self) -> Result<&mut SequencePointerEncoder<B>> {
        self.check_view()?;
        let View::Pointer(pointer) = &mut self.views.view else {
            return Err(ExecutorError::InvalidArgument(
                "model has no pointer encoder",
            ));
        };
        self.views.selected.set(true);
        Ok(pointer)
    }
}
