//! Cooperative transactions. Starting a request admits all of its input; only a
//! successful terminal prefill or an emission boundary publishes staged changes.

use super::{
    GenerateParams, Graph, InputChunk, OutputChunk, OutputKind, Session, SessionStep,
    shared_prefix::{Domain, Record},
    state::{MelSegment, RootOutput, RootPrefix, State, Transfer},
};
use crate::{
    PointerTask, SequenceExecutor, SequenceModelConfig, SequenceOutput, SequencePrefix,
    audio::{AudioRows, AudioTask},
    codec::{
        DecodeTask, DecoderState, FsqWaveformDecoder, PredictedFrame,
        pipeline::{AudioGenerationPipeline, Frame},
        synthesis::SynthesisTask,
    },
    sequence::{
        executor::PREFILL_QUANTUM as QUANTUM,
        stage::{
            continuation::{Group, Input, StagePermit},
            placement::Admission,
        },
    },
};
use minifield_engine_api::{
    CompletionPoll, EncoderOps, ExecutorError, InferenceCompletion, Result,
};
use std::{rc::Rc, sync::Arc, vec::IntoIter};

mod batch;
mod conditioned;
mod root;
use batch::Joined;
use conditioned::Selection;
use root::RootForward;

const CAPACITY: ExecutorError = ExecutorError::ResourceLimit("session context capacity exceeded");
const CONDITIONING: ExecutorError =
    ExecutorError::InvalidArgument("output needs compatible conditioning");
pub(super) const UNAVAILABLE: ExecutorError =
    ExecutorError::InvalidArgument("modality unavailable for this model");
const PARAMETERS: ExecutorError = ExecutorError::InvalidArgument("invalid generation parameters");
const FINALIZED: ExecutorError = ExecutorError::InvalidArgument("decoder stream is finalized");
const MEDIA: Admission = Admission::Operation { private_growth: 0 };

fn checked_end(start: u64, rows: u64, max: u64) -> Result<u64> {
    start
        .checked_add(rows)
        .filter(|&end| end <= max)
        .ok_or(CAPACITY)
}

fn checked_rows(rows: &[Vec<f32>], width: usize) -> Result<()> {
    if rows.is_empty() || rows.iter().any(|row| row.len() != width) {
        return Err(ExecutorError::InvalidShape(
            "expected nonempty time-major rows with the declared width",
        ));
    }
    if rows.iter().flatten().any(|value| !value.is_finite()) {
        return Err(ExecutorError::InvalidArgument("nonfinite conditioning"));
    }
    rows.len()
        .checked_mul(width)
        .filter(|&n| n <= isize::MAX as usize / size_of::<f32>())
        .ok_or(CAPACITY)?;
    Ok(())
}

fn root_output<B: EncoderOps>(graph: &Graph<B>) -> SequenceOutput {
    let outputs = &graph.capabilities().outputs;
    if !outputs.contains(&"logits") && !outputs.contains(&"classes") {
        SequenceOutput::Hidden
    } else if graph.predictor.is_some() {
        SequenceOutput::ScoresAndHidden
    } else {
        SequenceOutput::Scores
    }
}

fn decoder_capacity<B: EncoderOps>(
    decoder: &FsqWaveformDecoder<B>,
    state: &State<B>,
    frames: u64,
) -> Result<()> {
    if state
        .decoder
        .as_ref()
        .is_some_and(DecoderState::is_finished)
    {
        return Err(FINALIZED);
    }
    let pos = state.decoder.as_ref().map_or(0, DecoderState::position);
    let rows = frames
        .checked_mul(u64::from(decoder.config().frame_stack))
        .ok_or(CAPACITY)?;
    let end = checked_end(pos, rows, decoder.executor().limits().max_logical_tokens)?;
    end.checked_mul(u64::from(decoder.config().hop_length))
        .ok_or(CAPACITY)?;
    Ok(())
}

fn poll_once<C: InferenceCompletion>(task: &mut C) -> Result<Option<C::Output>> {
    match task.poll_step() {
        CompletionPoll::Pending => Ok(None),
        CompletionPoll::Ready(result) => result.map(Some),
    }
}

// An endpoint can span many submissions, including polls with empty queues.
// Drop its task before releasing the pair, so abandoned work retires first.
struct Endpoint<T> {
    task: T,
    admission: Admission,
    permit: Option<StagePermit>,
    waiting: bool,
}

impl<T> Endpoint<T> {
    fn new(task: T, admission: Admission) -> Self {
        Self {
            task,
            admission,
            permit: None,
            waiting: false,
        }
    }

    fn reserve<B: EncoderOps>(&mut self, graph: &Graph<B>) -> Result<bool> {
        if self.permit.is_none()
            && let Some(pair) = graph.paired()
        {
            self.permit = pair.reserve_for(self.admission)?;
            self.waiting = self.permit.is_none();
        }
        Ok(!self.waiting)
    }

    fn poll<B: EncoderOps>(&mut self, graph: &Graph<B>) -> Result<Option<T::Output>>
    where
        T: InferenceCompletion,
    {
        if !self.reserve(graph)? {
            return Ok(None);
        }
        poll_once(&mut self.task)
    }
}

enum Source<B: EncoderOps> {
    Tokens(IntoIter<u32>),
    Marked(Box<Selection<B>>),
    Shared {
        domain: Rc<Domain<B>>,
        ids: Vec<u32>,
        epoch: Rc<()>,
        offset: usize,
    },
    Rows(IntoIter<Vec<f32>>),
    Embeddings {
        values: IntoIter<f32>,
        block_prefix: Option<SequencePrefix<B>>,
    },
    Mel {
        frames: Vec<Vec<f32>>,
        skip: usize,
    },
    Encoding(Box<Endpoint<AudioTask<B>>>),
}

impl<B: EncoderOps> Source<B> {
    fn known_rows(&self, width: usize) -> Option<usize> {
        match self {
            Self::Tokens(ids) => Some(ids.len()),
            Self::Rows(rows) => Some(rows.len()),
            Self::Embeddings { values, .. } => Some(values.len() / width),
            _ => None,
        }
    }

    fn group(&mut self, count: usize, width: usize) -> Result<Input> {
        Ok(match self {
            Self::Tokens(ids) => Input::Tokens(take(ids, count)),
            Self::Rows(rows) if count == 1 => Input::Embeddings(rows.next().ok_or(CONDITIONING)?),
            Self::Rows(rows) => {
                let mut flat = Vec::with_capacity(count * width);
                flat.extend(rows.by_ref().take(count).flatten());
                Input::Embeddings(flat)
            }
            Self::Embeddings { values, .. } => Input::Embeddings(take(values, count * width)),
            _ => return Err(UNAVAILABLE),
        })
    }
}

// Single-device joins need a fresh budget check. Paired joins are covered
// by the placement's per-wave admission under both reservations.
#[derive(Clone, Copy)]
enum Merge {
    Never,
    Single(u64),
    Paired,
}

// Leave the final quantum and its requested output unchanged. A pending
// stable edge needs an exact prefix, even when it falls beyond this group.
fn group_rows(rows: usize, max_rows: usize, stable: usize, join: bool) -> usize {
    let bound = rows.min(max_rows);
    if stable > 0 {
        bound.min(QUANTUM).min(stable)
    } else if join && max_rows >= 2 * QUANTUM && rows > 2 * QUANTUM {
        2 * QUANTUM
    } else {
        bound.min(QUANTUM)
    }
}

struct Prefill<B: EncoderOps> {
    source: Source<B>,
    prefix: Option<RootPrefix<B>>,
    position: u64,
    mel: Option<MelSegment<B>>,
    retained_frames: Option<Arc<Vec<Vec<f32>>>>,
    stable: usize,
    save_edge: bool,
    merge: Merge,
    task: Option<RootForward<B>>,
}

impl<B: EncoderOps> Prefill<B> {
    fn new(source: Source<B>, prefix: Option<RootPrefix<B>>, position: u64) -> Self {
        Self {
            source,
            prefix,
            position,
            mel: None,
            retained_frames: None,
            stable: 0,
            save_edge: false,
            merge: Merge::Never,
            task: None,
        }
    }

    fn mel(graph: &Graph<B>, state: &State<B>, max: u64, frames: Vec<Vec<f32>>) -> Result<Self> {
        let encoder = graph.audio.as_ref().ok_or(UNAVAILABLE)?;
        if encoder.is_streamed() {
            return Err(UNAVAILABLE);
        }
        if graph
            .root()
            .is_some_and(SequenceExecutor::uses_source_memory)
            && state.prefix.is_some()
        {
            return Err(ExecutorError::InvalidArgument(
                "cannot change source after decoder prompt",
            ));
        }
        checked_rows(&frames, encoder.mel_bins() as usize)?;
        if encoder.is_direct() {
            let end = checked_end(state.position, frames.len() as u64, max)?;
            return Ok(Self::new(
                Source::Rows(frames.into_iter()),
                state.prefix.clone(),
                end,
            ));
        }
        let stride = encoder.stride();
        let previous = state.mel.as_ref();
        let old = previous.map_or(0, |p| p.total);
        let total = old.checked_add(frames.len()).ok_or(CAPACITY)?;
        let count = total.div_ceil(stride);
        if let Some(nested) = encoder.sequence() {
            checked_end(0, count as u64, nested.limits().max_logical_tokens)?;
        }
        let position = checked_end(
            state.position - old.div_ceil(stride) as u64,
            count as u64,
            max,
        )?;
        let complete = encoder.complete();
        let skip = usize::from(!complete && stride > 1 && old >= stride);
        // Retain a single aligned left stride and the unresolved right edge.
        // Complete attention instead invalidates the whole contiguous segment.
        let frames = if let Some(prior) = &state.payload.mel_frames {
            let mut joined = Vec::new();
            joined
                .try_reserve_exact(prior.len() + frames.len())
                .map_err(|_| CAPACITY)?;
            joined.extend(prior.iter().cloned());
            joined.extend(frames);
            joined
        } else {
            frames
        };
        let keep = if complete {
            total
        } else if stride == 1 {
            0
        } else {
            total.min(stride + total % stride)
        };
        let prefix = previous.map_or_else(|| state.prefix.clone(), |p| p.root_edge.clone());
        let retained = (keep > 0).then(|| Arc::new(frames[frames.len() - keep..].to_vec()));
        let segment = MelSegment {
            total,
            root_edge: prefix.clone(),
            audio_edge: previous.and_then(|p| p.audio_edge.clone()),
            audio_final: None,
        };
        let mut prefill = Self::new(Source::Mel { frames, skip }, prefix, position);
        prefill.mel = Some(segment);
        prefill.retained_frames = retained;
        Ok(prefill)
    }

    fn projected(&mut self, output: AudioRows<B>) -> Result<()> {
        let block_prefix = if let Some(segment) = &mut self.mel {
            segment.audio_edge = output.pre_edge;
            segment.audio_final = output.prefix;
            self.stable = output.stable_rows;
            None
        } else {
            // Keep the encoder result private through every root quantum.
            Some(output.prefix.ok_or(CONDITIONING)?)
        };
        self.source = Source::Embeddings {
            values: output.rows.into_iter(),
            block_prefix,
        };
        Ok(())
    }

    fn issue(&mut self, graph: &Graph<B>) -> Result<()> {
        let width = graph.sequence_config()?.hidden_size as usize;
        if let Some(pair) = graph.paired()
            && self.source.known_rows(width).is_some()
        {
            // Transfer, rather than retain, any private prefix from an
            // earlier drain. It must not pin an extra generation for the run.
            self.task = Some(RootForward::prefill(pair, self.prefix.take())?);
            return Ok(());
        }
        let quantum = graph
            .paired()
            .map_or(QUANTUM, |root| root.max_rows().min(QUANTUM));
        let bound = if self.stable == 0 {
            quantum
        } else {
            quantum.min(self.stable)
        };
        let select = |count| {
            if count > bound {
                SequenceOutput::Hidden
            } else {
                root_output(graph)
            }
        };
        let start = |input, output| RootForward::begin(graph, self.prefix.as_ref(), input, output);
        match &mut self.source {
            Source::Mel { frames, skip } => {
                let encoder = graph.audio.as_ref().ok_or(UNAVAILABLE)?;
                let previous = self.mel.as_ref().and_then(|m| m.audio_edge.as_ref());
                let task = encoder.begin(previous, std::mem::take(frames), *skip)?;
                self.source = Source::Encoding(Box::new(Endpoint::new(task, MEDIA)));
            }
            Source::Encoding(task) => {
                if let Some(output) = task.poll(graph)? {
                    // Replacing the source releases the pair before the first root quantum.
                    self.projected(output)?;
                }
            }
            Source::Tokens(_) | Source::Rows(_) | Source::Embeddings { .. } => {
                let rows = self.source.known_rows(width).ok_or(UNAVAILABLE)?;
                let mut count = group_rows(
                    rows,
                    2 * QUANTUM,
                    self.stable,
                    matches!(self.merge, Merge::Single(_)),
                );
                if count > QUANTUM
                    && let Merge::Single(bytes) = self.merge
                    && !graph.root().ok_or(UNAVAILABLE)?.can_merge_prefill(bytes)?
                {
                    count = QUANTUM;
                }
                self.save_edge = self.stable > 0 && count == self.stable;
                self.stable = self.stable.saturating_sub(count);
                self.task = Some(start(self.source.group(count, width)?, select(rows))?);
            }
            Source::Marked(selection) => {
                let output = select(selection.remaining());
                self.task = Some(selection.issue(graph, self.prefix.as_ref(), bound, output)?);
            }
            Source::Shared { ids, offset, .. } => {
                // Keep the admitted allocation for exact matching. The executor
                // owns only this bounded quantum, as on an isolated prefill.
                let remaining = &ids[*offset..];
                let count = remaining.len().min(bound);
                self.task = Some(start(
                    Input::Tokens(remaining[..count].to_vec()),
                    select(remaining.len()),
                )?);
                *offset += count;
            }
        }
        Ok(())
    }

    // Pull one known group only after reserving both devices. Drain at a
    // stable edge so the next prefill can use its exact matched prefix.
    fn next_group(
        graph: &Graph<B>,
        source: &mut Source<B>,
        merge: Merge,
        stable: &mut usize,
        save_edge: &mut bool,
    ) -> Result<Group> {
        let pair = graph.paired().ok_or(UNAVAILABLE)?;
        let width = graph.sequence_config()?.hidden_size as usize;
        let rows = source.known_rows(width).ok_or(UNAVAILABLE)?;
        let count = group_rows(
            rows,
            pair.max_rows(),
            *stable,
            matches!(merge, Merge::Paired),
        );
        if *stable > 0 {
            *stable -= count;
            *save_edge = *stable == 0;
        }
        let output = if rows > count {
            SequenceOutput::Hidden
        } else {
            root_output(graph)
        };
        Ok(Group {
            input: source.group(count, width)?,
            output,
            more: rows > count && !*save_edge,
        })
    }

    fn step(&mut self, graph: &Graph<B>, state: &mut State<B>) -> Result<Option<SessionStep>> {
        let Some(task) = &mut self.task else {
            self.issue(graph)?;
            if graph
                .root()
                .is_some_and(SequenceExecutor::uses_source_memory)
                && let Source::Embeddings {
                    values: rows,
                    block_prefix: None,
                } = &mut self.source
            {
                // Unlike concatenated features these rows never enter causal attention.
                // Commit only after the complete encoder and any projection have finished.
                let payload = Arc::make_mut(&mut state.payload);
                payload.source_rows = Some(Arc::new(std::mem::take(rows).collect()));
                payload.mel_frames = self.retained_frames.take();
                state.mel = self.mel.take();
                state.position = self.position;
                return Ok(Some(SessionStep::Prefilled));
            }
            if matches!(
                self.source,
                Source::Tokens(_) | Source::Marked(_) | Source::Shared { .. }
            ) && let Some(RootForward::Single(task)) = &mut self.task
            {
                // Queued code frames advance the session but not the root KV cursor.
                let start = state
                    .prefix
                    .as_ref()
                    .map(RootPrefix::single)
                    .transpose()?
                    .map_or(0, SequencePrefix::logical_length);
                if self.prefix.is_none()
                    && let Some(rows) = &state.payload.source_rows
                {
                    task.condition(Arc::clone(rows))?;
                }
                task.set_prefill_start(start);
            }
            return Ok(None);
        };
        let Some(result) = task.poll_with(|| {
            Self::next_group(
                graph,
                &mut self.source,
                self.merge,
                &mut self.stable,
                &mut self.save_edge,
            )
        })?
        else {
            return Ok(None);
        };
        let remaining = match &mut self.source {
            Source::Tokens(ids) => ids.len(),
            Source::Marked(selection) => {
                selection.capture(task)?;
                selection.remaining()
            }
            Source::Shared { ids, offset, .. } => ids.len() - *offset,
            Source::Rows(rows) => rows.len(),
            Source::Embeddings { values, .. } => values.len(),
            _ => return Err(UNAVAILABLE),
        };
        self.task = None;
        if self.save_edge
            && let Some(segment) = &mut self.mel
        {
            segment.root_edge.clone_from(&result.prefix);
        }
        self.save_edge = false;
        if remaining > 0 {
            self.prefix = result.prefix;
            return Ok(None);
        }
        // A request spanning a policy change still commits privately, but its
        // intermediate work may have used different kernels across quanta.
        if let Source::Shared {
            domain, ids, epoch, ..
        } = &mut self.source
            && let Some(root) = graph.root()
            && Rc::ptr_eq(epoch, &root.policy_epoch())
        {
            domain.publish(state, root, std::mem::take(ids), self.position, result)?;
        } else {
            let width = graph.sequence_config()?.hidden_size as usize;
            if let Source::Marked(selection) = &mut self.source {
                selection.commit(state)?;
            }
            state.set_root(result, width);
            state.position = self.position;
            state.mel = self.mel.take();
            if let Source::Embeddings { block_prefix, .. } = &mut self.source {
                state.block_prefix = block_prefix.take();
            }
            if let Some(frames) = self.retained_frames.take() {
                Arc::make_mut(&mut state.payload).mel_frames = Some(frames);
            }
        }
        Ok(Some(SessionStep::Prefilled))
    }

    fn cancel(&mut self) -> Result<()> {
        if let Some(task) = &mut self.task {
            task.cancel()
        } else if let Source::Encoding(endpoint) = &mut self.source {
            endpoint.task.cancel()
        } else {
            Ok(())
        }
    }
}

// Reuse the source allocation when it is the last (usually only) quantum.
fn take<T>(source: &mut IntoIter<T>, count: usize) -> Vec<T> {
    if source.len() <= count {
        std::mem::take(source).collect()
    } else {
        source.by_ref().take(count).collect()
    }
}

// The media endpoint retires and releases its pair before feedback competes
// for the same lanes. The frame remains private through the entire append.
struct Prediction<B: EncoderOps> {
    media: Option<Endpoint<AudioGenerationPipeline<B>>>,
    frame: Option<Frame<B>>,
    feedback: Option<RootForward<B>>,
}

impl<B: EncoderOps> Prediction<B> {
    fn take_feedback(&mut self) -> Result<Vec<f32>> {
        self.frame
            .as_mut()
            .and_then(|frame| frame.prediction.feedback.take())
            .ok_or(CONDITIONING)
    }

    fn start_feedback(
        &mut self,
        graph: &Graph<B>,
        prefix: Option<&RootPrefix<B>>,
        row: Vec<f32>,
    ) -> Result<()> {
        self.feedback = Some(RootForward::begin(
            graph,
            prefix,
            Input::Embeddings(row),
            root_output(graph),
        )?);
        Ok(())
    }
}

// Allocate the selected task slot once per request, not once per emitted step.
// An empty slot marks the boundary immediately before starting another child.
enum Child<B: EncoderOps> {
    Immediate,
    Token(Box<Option<(u32, RootForward<B>)>>),
    Frame(Box<Prediction<B>>),
    Decode(Box<Endpoint<Option<DecodeTask<B>>>>),
}

struct Generate<B: EncoderOps> {
    request: GenerateParams,
    remaining: u64,
    rng: u64,
    child: Child<B>,
    joined: Option<Joined<B>>,
    projection: Option<Box<crate::LogitsTask<B>>>,
    projected: Option<Vec<f32>>,
    // Allocated only for frames wholly consumed by the initial left trim.
    unpublished: Option<Box<State<B>>>,
}

fn generated(chunk: Option<OutputChunk>, done: bool) -> SessionStep {
    SessionStep::Generated { chunk, done }
}

fn samples(pcm: Vec<i16>, sample_rate: u32) -> Option<OutputChunk> {
    (!pcm.is_empty()).then_some(OutputChunk::Pcm { pcm, sample_rate })
}

impl<B: EncoderOps> Generate<B> {
    fn admit(
        graph: &Graph<B>,
        state: &State<B>,
        max: u64,
        request: GenerateParams,
    ) -> Result<Job<B>> {
        let GenerateParams {
            output,
            max_steps,
            sampling,
            advance,
            finish,
        } = request;
        let steps = max_steps.unwrap_or(0);
        let outputs = &graph.capabilities().outputs;
        let (remaining, child) = match output {
            OutputKind::ConditionedPcm { min_steps } => {
                return conditioned::admit(graph, state, request, min_steps);
            }
            OutputKind::Classes | OutputKind::Pointers => {
                if advance || max_steps.is_some() {
                    return Err(PARAMETERS);
                }
                if (output == OutputKind::Classes
                    && (!outputs.contains(&"classes") || state.payload.scores.is_empty()))
                    || (output == OutputKind::Pointers && state.payload.pointer.is_none())
                {
                    return Err(CONDITIONING);
                }
                (1, Child::Immediate)
            }
            OutputKind::Tokens | OutputKind::Logits => {
                if !outputs.contains(&"logits")
                    || (state.payload.scores.is_empty()
                        && (state.prefix.is_none() || state.payload.hidden.is_empty()))
                {
                    return Err(CONDITIONING);
                }
                if steps == 0 || (!advance && (output != OutputKind::Logits || steps != 1)) {
                    return Err(PARAMETERS);
                }
                sampling.validate(graph.sequence_config()?.vocab_size as usize, max)?;
                if advance && !state.token_eos {
                    checked_end(state.position, steps, max)?;
                }
                let child = if advance {
                    Child::Token(Box::default())
                } else {
                    Child::Immediate
                };
                (steps, child)
            }
            OutputKind::Pcm if max_steps.is_none() => {
                let decoder = graph.decoder.as_ref().ok_or(UNAVAILABLE)?;
                let queued = (state.payload.queue.len() - state.cursor) as u64;
                if queued == 0 && (!finish || state.decoder.is_none()) {
                    return Err(CONDITIONING);
                }
                decoder_capacity(decoder, state, queued)?;
                (queued, Child::Decode(Box::new(Endpoint::new(None, MEDIA))))
            }
            OutputKind::Codes | OutputKind::Pcm => {
                let predictor = graph.predictor.as_ref().ok_or(UNAVAILABLE)?;
                if steps == 0 || !advance {
                    return Err(PARAMETERS);
                }
                if state.payload.hidden.is_empty() {
                    return Err(CONDITIONING);
                }
                sampling.validate(predictor.vocab_size(), max)?;
                if !state.frame_eos {
                    checked_end(state.position, steps, max)?;
                }
                if output == OutputKind::Pcm {
                    if state.cursor != state.payload.queue.len() {
                        return Err(ExecutorError::InvalidArgument(
                            "drain queued codes before prediction",
                        ));
                    }
                    decoder_capacity(graph.decoder.as_ref().ok_or(UNAVAILABLE)?, state, steps)?;
                } else if state.decoder.as_ref().is_some_and(|d| !d.is_finished()) {
                    // A codes-only EOS cannot publish the waveform tail.
                    return Err(ExecutorError::InvalidArgument(
                        "finish the PCM stream before predicting codes",
                    ));
                }
                (
                    steps,
                    Child::Frame(Box::new(Prediction {
                        media: None,
                        frame: None,
                        feedback: None,
                    })),
                )
            }
        };
        Ok(Job::Generate(Self {
            request,
            remaining,
            rng: sampling.seed.unwrap_or(state.rng),
            child,
            joined: None,
            projection: None,
            projected: None,
            unpublished: None,
        }))
    }

    fn sample(&mut self, committed: &State<B>) -> Result<u32> {
        let state = self.unpublished.as_deref().unwrap_or(committed);
        let prefix = state.prefix.as_ref().ok_or(CONDITIONING)?;
        self.request.sampling.sample(
            self.projected.as_deref().unwrap_or(&state.payload.scores),
            prefix.token_history().iter().copied(),
            &mut self.rng,
        )
    }

    fn begin(&mut self, graph: &Graph<B>, state: &mut State<B>) -> Result<Option<SessionStep>> {
        let sampling = self.request.sampling;
        match &mut self.child {
            Child::Immediate => {
                let chunk = match self.request.output {
                    OutputKind::Classes => {
                        OutputChunk::Classes(state.payload.scores.as_ref().clone())
                    }
                    OutputKind::Pointers => OutputChunk::Pointers(
                        state
                            .payload
                            .pointer
                            .as_deref()
                            .ok_or(CONDITIONING)?
                            .clone(),
                    ),
                    OutputKind::Logits => OutputChunk::Logits(
                        self.projected
                            .take()
                            .unwrap_or_else(|| state.payload.scores.as_ref().clone()),
                    ),
                    _ => return Err(PARAMETERS),
                };
                return Ok(Some(generated(Some(chunk), true)));
            }
            Child::Token(_) => {
                if state.token_eos {
                    return Ok(Some(generated(None, true)));
                }
                let id = self.sample(state)?;
                self.start_single(
                    graph,
                    state,
                    crate::sequence::executor::BatchInput::Token(id),
                )?;
            }
            Child::Decode(slot) => {
                let decoder = graph.decoder.as_ref().ok_or(UNAVAILABLE)?;
                if self.remaining == 0 {
                    return finish_stream(state, decoder);
                }
                // Unlike predictor construction, decoder.begin records the
                // first projection immediately.
                if !slot.reserve(graph)? {
                    return Ok(None);
                }
                let codes = state.payload.queue.get(state.cursor).ok_or(CONDITIONING)?;
                slot.task = Some(match &state.decoder {
                    Some(previous) => decoder.begin(previous, codes),
                    None => decoder.begin(&decoder.initial_state(), codes),
                }?);
            }
            Child::Frame(slot) => {
                if state.frame_eos {
                    return Ok(Some(generated(None, true)));
                }
                let predictor = graph.predictor.as_ref().ok_or(UNAVAILABLE)?;
                let task = predictor.begin(
                    state.payload.hidden.clone(),
                    Arc::clone(&state.payload.history),
                    sampling,
                    self.rng,
                )?;
                slot.media = Some(Endpoint::new(AudioGenerationPipeline::new(task), MEDIA));
            }
        }
        Ok(None)
    }

    fn step(&mut self, graph: &Graph<B>, committed: &mut State<B>) -> Result<Option<SessionStep>> {
        let state = self.unpublished.as_deref().unwrap_or(committed);
        if let Some(joined) = &self.joined {
            if !joined.advance() {
                return Ok(None);
            }
        } else if matches!(self.request.output, OutputKind::Tokens | OutputKind::Logits)
            && state.payload.scores.is_empty()
            && self.projected.is_none()
            && (!self.request.advance || !state.token_eos)
        {
            // Media feedback can leave a normalized row without host logits.
            // Resolve them privately, yielding before issuing the next append.
            if self.projection.is_none() {
                let root = graph.root().ok_or(UNAVAILABLE)?;
                let prefix = state.prefix.as_ref().ok_or(CONDITIONING)?.single()?;
                self.projection = Some(Box::new(root.deferred_logits(prefix)?));
            }
            let task = self.projection.as_deref_mut().ok_or(CONDITIONING)?;
            if let Some(scores) = poll_once(task)? {
                self.projected = Some(scores);
                self.projection = None;
            }
            return Ok(None);
        }
        self.finish_child(graph, committed)
    }

    fn finish_token(
        &mut self,
        config: &SequenceModelConfig,
        state: &mut State<B>,
        id: u32,
        result: RootOutput<B>,
    ) -> SessionStep {
        // Keep old scores through set_root so an unshared vector can be moved
        // into the emission rather than cloned. Lazy scores are already private.
        let projected = self.projected.take();
        let previous = (self.request.output == OutputKind::Logits && projected.is_none())
            .then(|| Arc::clone(&state.payload.scores));
        state.set_root(result, config.hidden_size as usize);
        state.position += 1;
        state.rng = self.rng;
        state.token_eos = Some(id) == config.eos_token_id;
        self.remaining -= 1;
        let chunk = match (previous, projected) {
            (Some(scores), _) => OutputChunk::Logits(Arc::unwrap_or_clone(scores)),
            (_, Some(scores)) if self.request.output == OutputKind::Logits => {
                OutputChunk::Logits(scores)
            }
            _ => OutputChunk::Token(id),
        };
        generated(Some(chunk), self.remaining == 0 || state.token_eos)
    }

    fn finish_child(
        &mut self,
        graph: &Graph<B>,
        committed: &mut State<B>,
    ) -> Result<Option<SessionStep>> {
        let row = self.joined.take().map(Joined::take).transpose()?;
        // The hidden trim transaction, when present, supplies all conditioning
        // until a visible or terminal result makes the whole transaction public.
        let mut staged = self.unpublished.take();
        let state = staged.as_deref_mut().unwrap_or(committed);
        let result = match &mut self.child {
            Child::Token(slot) if slot.is_some() || row.is_some() => {
                let (id, result) = if let Some((id, result)) = row {
                    (id.ok_or(CONDITIONING)?, result.into())
                } else {
                    let (id, task) = slot.as_mut().as_mut().ok_or(CONDITIONING)?;
                    let Some(result) = task.poll()? else {
                        return Ok(None);
                    };
                    (*id, result)
                };
                **slot = None;
                Some(self.finish_token(graph.sequence_config()?, state, id, result))
            }
            Child::Decode(slot) if slot.task.is_some() => {
                let task = slot.task.as_mut().ok_or(CONDITIONING)?;
                if let Some(waveform) = poll_once(task)? {
                    slot.task = None;
                    slot.permit = None;
                    self.audio(graph, committed, &mut staged, None, Some(waveform))?
                } else {
                    None
                }
            }
            Child::Frame(slot) if slot.media.is_some() => {
                let media = slot.media.as_mut().ok_or(CONDITIONING)?;
                let decoder = if self.request.output == OutputKind::Pcm {
                    graph.decoder.as_ref()
                } else {
                    None
                };
                if media.reserve(graph)?
                    && let Some(frame) = media.task.step(decoder, state.decoder.as_ref())?
                {
                    slot.media = None;
                    if frame.prediction.eos {
                        let terminal = if let Some(decoder) = decoder {
                            finish_stream(state, decoder)?
                        } else {
                            Some(generated(None, true))
                        };
                        state.frame_eos = true;
                        state.rng = frame.prediction.rng;
                        state.record = None;
                        state.mel = None;
                        Arc::make_mut(&mut state.payload).mel_frames = None;
                        terminal
                    } else {
                        slot.frame = Some(frame);
                        None
                    }
                } else {
                    None
                }
            }
            Child::Frame(slot) if slot.frame.is_some() => {
                let output = if let Some((_, result)) = row {
                    Some(result.into())
                } else if let Some(task) = &mut slot.feedback {
                    task.poll()?
                } else {
                    let feedback = slot.take_feedback()?;
                    slot.start_feedback(graph, state.prefix.as_ref(), feedback)?;
                    None
                };
                if let Some(output) = output {
                    slot.feedback = None;
                    let frame = slot.frame.take().ok_or(CONDITIONING)?;
                    self.audio(
                        graph,
                        committed,
                        &mut staged,
                        Some((frame.prediction, output)),
                        frame.decoded,
                    )?
                } else {
                    None
                }
            }
            _ => self.begin(graph, state)?,
        };
        if result.is_some() {
            if let Some(staged) = staged {
                *committed = *staged;
            }
        } else {
            self.unpublished = staged;
        }
        Ok(result)
    }

    fn audio(
        &mut self,
        graph: &Graph<B>,
        committed: &mut State<B>,
        staged: &mut Option<Box<State<B>>>,
        frame: Option<(PredictedFrame, RootOutput<B>)>,
        decoded: Option<(DecoderState<B>, Vec<i16>)>,
    ) -> Result<Option<SessionStep>> {
        self.remaining -= 1;
        let done = self.remaining == 0;
        let mut chunk = None;
        let mut synthesis = None;
        if let Some((mut next, mut pcm)) = decoded {
            if done && self.request.finish {
                pcm.extend(next.finish()?);
            }
            chunk = samples(
                pcm,
                graph
                    .decoder
                    .as_ref()
                    .ok_or(UNAVAILABLE)?
                    .config()
                    .sample_rate,
            );
            synthesis = Some(next);
        }
        let invisible = !done && chunk.is_none() && self.request.output == OutputKind::Pcm;
        if invisible && staged.is_none() {
            *staged = Some(Box::new(committed.checkpoint(graph, Transfer::Save)?));
        }
        let target = staged.as_deref_mut().unwrap_or(committed);
        if let Some((prediction, result)) = frame {
            let width = graph.sequence_config()?.hidden_size as usize;
            if self.request.output == OutputKind::Codes {
                chunk = Some(OutputChunk::Codes(prediction.codes.clone()));
            }
            target.set_root(result, width);
            target.position += 1;
            self.rng = prediction.rng;
            target.rng = self.rng;
            Arc::make_mut(&mut Arc::make_mut(&mut target.payload).history).push(prediction.codes);
        } else {
            target.mel = None;
            Arc::make_mut(&mut target.payload).mel_frames = None;
            target.cursor += 1;
            if target.cursor == target.payload.queue.len() {
                target.cursor = 0;
                Arc::make_mut(&mut target.payload).queue = Arc::default();
            }
        }
        if let Some(next) = synthesis {
            target.decoder = Some(next);
        }
        Ok((!invisible).then_some(generated(chunk, done)))
    }

    fn cancel(&mut self) -> Result<()> {
        if let Some(joined) = self.joined.take() {
            return joined.cancel();
        }
        if let Some(task) = &mut self.projection {
            return task.cancel();
        }
        match &mut self.child {
            Child::Immediate => Ok(()),
            Child::Token(slot) => slot
                .as_mut()
                .as_mut()
                .map_or(Ok(()), |(_, task)| task.cancel()),
            Child::Frame(slot) => {
                if let Some(media) = &mut slot.media {
                    media.task.cancel()
                } else {
                    slot.feedback.as_mut().map_or(Ok(()), RootForward::cancel)
                }
            }
            Child::Decode(slot) => slot
                .task
                .as_mut()
                .map_or(Ok(()), InferenceCompletion::cancel),
        }
    }
}

fn finish_stream<B: EncoderOps>(
    state: &mut State<B>,
    decoder: &FsqWaveformDecoder<B>,
) -> Result<Option<SessionStep>> {
    let mut tail = state
        .decoder
        .clone()
        .unwrap_or_else(|| decoder.initial_state());
    let pcm = tail.finish()?;
    state.decoder = Some(tail);
    Ok(Some(generated(
        samples(pcm, decoder.config().sample_rate),
        true,
    )))
}

enum Job<B: EncoderOps> {
    Root(Box<Prefill<B>>),
    Hit {
        record: Rc<Record<B>>,
        ids: Vec<u32>,
        end: u64,
    },
    Pointer(Box<PointerTask<B>>),
    Codes(Vec<Vec<u32>>),
    Generate(Generate<B>),
    Conditioned(Box<Endpoint<SynthesisTask<B>>>),
}

pub(super) struct Operation<B: EncoderOps>(Job<B>);

impl<B: EncoderOps> Operation<B> {
    pub fn cancel(&mut self) -> Result<()> {
        match &mut self.0 {
            Job::Root(task) => task.cancel(),
            Job::Pointer(task) => task.cancel(),
            Job::Generate(task) => task.cancel(),
            Job::Conditioned(endpoint) => endpoint.task.cancel(),
            Job::Codes(_) | Job::Hit { .. } => Ok(()),
        }
    }

    fn step(&mut self, graph: &Graph<B>, state: &mut State<B>) -> Result<Option<SessionStep>> {
        graph.validate_live()?;
        match &mut self.0 {
            Job::Hit { record, ids, end } => {
                let root = graph.root().ok_or(UNAVAILABLE)?;
                if record.matches_policy(&root.policy_epoch()) {
                    record.install(state, root)?;
                    return Ok(Some(SessionStep::Prefilled));
                }
                // The dispatch policy changed since admission. Execute the
                // admitted input normally without reusing the stale result.
                let source = Source::Tokens(std::mem::take(ids).into_iter());
                self.0 = Job::Root(Box::new(Prefill::new(source, state.prefix.clone(), *end)));
                Ok(None)
            }
            Job::Root(task) => task.step(graph, state),
            Job::Generate(task) => task.step(graph, state),
            Job::Conditioned(task) => conditioned::step(graph, state, task),
            Job::Pointer(task) => {
                let Some(output) = poll_once(task.as_mut())? else {
                    return Ok(None);
                };
                state.position = output.tokens as u64;
                Arc::make_mut(&mut state.payload).pointer = Some(Arc::new(output));
                Ok(Some(SessionStep::Prefilled))
            }
            Job::Codes(rows) => {
                state.position += rows.len() as u64;
                state.code_rows += rows.len() as u64;
                state.record = None;
                state.mel = None;
                let payload = Arc::make_mut(&mut state.payload);
                payload.mel_frames = None;
                if payload.queue.is_empty() {
                    payload.queue = Arc::new(std::mem::take(rows));
                } else {
                    Arc::make_mut(&mut payload.queue).append(rows);
                }
                Ok(Some(SessionStep::Prefilled))
            }
        }
    }
}

impl<B: EncoderOps> Session<B> {
    fn token_prefill(&self, ids: Vec<u32>, indices: Option<Vec<u32>>) -> Result<Job<B>> {
        let vocab = self.graph.sequence_config()?.vocab_size;
        if ids.is_empty() || vocab == 0 {
            return Err(CONDITIONING);
        }
        let position = self.position();
        let end = checked_end(position, ids.len() as u64, self.limits.max_tokens)?;
        if ids.iter().any(|&id| id >= vocab) {
            return Err(ExecutorError::OutOfBounds("token outside vocabulary"));
        }
        let root = self.graph.root();
        if root.is_some_and(SequenceExecutor::uses_source_memory)
            && self.state.prefix.is_none()
            && self.state.payload.source_rows.is_none()
        {
            return Err(CONDITIONING);
        }
        if let Some(indices) = indices {
            let source = Selection::admit(&self.graph, &self.state, ids, indices)?;
            return Ok(Job::Root(Box::new(Prefill::new(
                source,
                self.state.prefix.clone(),
                end,
            ))));
        }
        // Matching prompt IDs alone say nothing about encoded source content.
        let sharing = self
            .domain
            .as_ref()
            .zip(root)
            .filter(|(_, root)| !root.uses_source_memory() && self.state.block_prefix.is_none())
            .and_then(|(domain, root)| {
                let epoch = root.policy_epoch();
                let eligible = position == 0
                    || self
                        .state
                        .record
                        .as_ref()
                        .is_some_and(|r| r.matches_policy(&epoch));
                eligible.then_some((domain, epoch))
            });
        Ok(if let Some((domain, epoch)) = sharing {
            if let Some(record) = domain.lookup(&self.state, &ids, &epoch) {
                Job::Hit { record, ids, end }
            } else {
                let source = Source::Shared {
                    domain: Rc::clone(domain),
                    ids,
                    epoch,
                    offset: 0,
                };
                Job::Root(Box::new(Prefill::new(
                    source,
                    self.state.prefix.clone(),
                    end,
                )))
            }
        } else {
            let mut prefill = Prefill::new(
                Source::Tokens(ids.into_iter()),
                self.state.prefix.clone(),
                end,
            );
            if end - position > (2 * QUANTUM) as u64
                && self.domain.is_none()
                && self.state.block_prefix.is_none()
            {
                if let Some(root) = root {
                    prefill.merge = root
                        .merged_prefill_bytes(end)?
                        .map_or(Merge::Never, Merge::Single);
                } else if self.state.marks.is_none()
                    && let Some(pair) = self.graph.paired()
                    && pair.joins_token_prefill()
                {
                    prefill.merge = Merge::Paired;
                }
            }
            Job::Root(Box::new(prefill))
        })
    }

    /// Admit one atomic prefill. No model work is recorded before the first poll.
    pub fn prefill(&mut self, input: InputChunk) -> Result<()> {
        self.check_idle()?;
        let graph = &self.graph;
        let max = self.limits.max_tokens;
        let position = self.position();
        let job = match input {
            InputChunk::Tokens(ids) => self.token_prefill(ids, None)?,
            InputChunk::ConditionedTokens { tokens, indices } => {
                self.token_prefill(tokens, Some(indices))?
            }
            InputChunk::Embeddings(rows) => {
                let config = graph.sequence_config()?;
                if graph
                    .root()
                    .is_some_and(SequenceExecutor::uses_source_memory)
                {
                    return Err(UNAVAILABLE);
                }
                let end = checked_end(position, rows.len() as u64, max)?;
                checked_rows(&rows, config.hidden_size as usize)?;
                Job::Root(Box::new(Prefill::new(
                    Source::Rows(rows.into_iter()),
                    self.state.prefix.clone(),
                    end,
                )))
            }
            InputChunk::Mel(rows) => {
                Job::Root(Box::new(Prefill::mel(graph, &self.state, max, rows)?))
            }
            InputChunk::MelBlock {
                frames,
                trim_left,
                trim_right,
                position: start,
                reset,
            } => {
                let encoder = graph.audio.as_ref().ok_or(UNAVAILABLE)?;
                if !encoder.is_streamed() {
                    return Err(UNAVAILABLE);
                }
                let source = if reset {
                    None
                } else {
                    self.state.block_prefix.as_ref()
                };
                if start != source.map_or(0, SequencePrefix::logical_length) {
                    return Err(ExecutorError::InvalidArgument("stale encoder position"));
                }
                let (end, pooled) =
                    encoder.block_extent(frames.len() as u64, trim_left, trim_right, start)?;
                let admission = Admission::Block { start, end };
                let end = checked_end(position, pooled, max)?;
                let task = encoder.begin_block(source, frames, trim_left, trim_right, start)?;
                Job::Root(Box::new(Prefill::new(
                    Source::Encoding(Box::new(Endpoint::new(task, admission))),
                    self.state.prefix.clone(),
                    end,
                )))
            }
            InputChunk::Pointer(input) => {
                checked_end(0, input.token_ids.len() as u64, max)?;
                Job::Pointer(Box::new(
                    graph.pointer().ok_or(UNAVAILABLE)?.begin_predict(input)?,
                ))
            }
            InputChunk::Codes(rows) => {
                let decoder = graph.decoder.as_ref().ok_or(UNAVAILABLE)?;
                let config = decoder.config();
                if rows.is_empty()
                    || rows
                        .iter()
                        .any(|row| row.len() != config.codebook_count as usize)
                {
                    return Err(ExecutorError::InvalidShape("expected complete code frames"));
                }
                if rows
                    .iter()
                    .flatten()
                    .any(|&code| code >= config.codebook_size)
                {
                    return Err(ExecutorError::OutOfBounds("code outside codebook"));
                }
                checked_end(position, rows.len() as u64, max)?;
                let queued = self.state.payload.queue.len() - self.state.cursor;
                decoder_capacity(decoder, &self.state, (queued + rows.len()) as u64)?;
                Job::Codes(rows)
            }
        };
        self.start(Operation(job));
        Ok(())
    }

    /// Admit an emission request. Sampling, decoding and prefix mutation are deferred.
    pub fn generate(&mut self, request: GenerateParams) -> Result<()> {
        self.check_idle()?;
        let job = Generate::admit(&self.graph, &self.state, self.limits.max_tokens, request)?;
        self.start(Operation(job));
        Ok(())
    }

    /// Whether the last poll yielded because another operation held a stage
    /// reservation. Let the owner progress before retrying, even if both
    /// devices currently have empty submission queues.
    #[must_use]
    pub fn waiting_for_stage(&self) -> bool {
        let task = match &self.pending {
            Some(Operation(Job::Conditioned(endpoint))) => return endpoint.waiting,
            Some(Operation(Job::Root(prefill))) => match &prefill.source {
                Source::Encoding(endpoint) => return endpoint.waiting,
                _ => prefill.task.as_ref(),
            },
            Some(Operation(Job::Generate(generate))) => match &generate.child {
                Child::Token(slot) => slot.as_ref().as_ref().map(|(_, task)| task),
                Child::Decode(slot) => return slot.waiting,
                Child::Frame(slot) => {
                    if let Some(media) = &slot.media {
                        return media.waiting;
                    }
                    slot.feedback.as_ref()
                }
                Child::Immediate => None,
            },
            _ => None,
        };
        matches!(task, Some(RootForward::Paired(forward)) if forward.waiting_for_stage())
    }

    /// Advance one scheduling quantum and publish at most one visible result.
    pub fn poll(&mut self) -> CompletionPoll<SessionStep> {
        let Some(operation) = &mut self.pending else {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        };
        let result = operation.step(&self.graph, &mut self.state);
        self.finish_poll(result)
    }

    fn finish_poll(&mut self, result: Result<Option<SessionStep>>) -> CompletionPoll<SessionStep> {
        match result {
            Ok(None) => CompletionPoll::Pending,
            Ok(Some(step)) => {
                if !matches!(step, SessionStep::Generated { done: false, .. }) {
                    self.pending = None;
                }
                CompletionPoll::Ready(Ok(step))
            }
            Err(error) => {
                self.pending = None;
                CompletionPoll::Ready(Err(error))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::group_rows;

    #[test]
    fn paired_token_prefill_keeps_the_terminal_quantum() {
        let cases: &[(usize, &[usize])] = &[
            (63, &[32, 31]),
            (64, &[32, 32]),
            (65, &[64, 1]),
            (96, &[64, 32]),
            (97, &[64, 32, 1]),
            (128, &[64, 32, 32]),
            (129, &[64, 64, 1]),
        ];
        for &(mut remaining, expected) in cases {
            for &rows in expected {
                assert_eq!(group_rows(remaining, 64, 0, true), rows);
                remaining -= rows;
            }
            assert_eq!(remaining, 0);
        }
    }

    #[test]
    fn paired_token_prefill_respects_qualification_capacity_and_edges() {
        assert_eq!(group_rows(129, 128, 0, true), 64);
        assert_eq!(group_rows(129, 128, 0, false), 32);
        for limit in [1, 17, 32, 33, 63] {
            assert_eq!(group_rows(129, limit, 0, true), limit.min(32));
        }
        for stable in [1, 31, 32, 33, 64, 96] {
            assert_eq!(group_rows(129, 64, stable, true), stable.min(32));
        }
    }
}
