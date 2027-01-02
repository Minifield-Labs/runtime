//! One causal transaction over two independent local submissions. Only a
//! confirmed, contiguous residual and its logical coordinates cross the cut.

use super::{
    StageWeights,
    placement::{Admission, StagePlan},
};
use crate::sequence::{
    ForwardOutput, ForwardTask, InferenceWork, SequenceModelConfig, SequenceOutput, SequencePrefix,
    executor::SessionInfo,
};
use minifield_engine_api::{
    BackendLease, BackendReservation, CompletionPoll, ExecutorError, InferenceCompletion,
    InferenceOps, Result, TokenId,
};
use std::{cell::RefCell, rc::Rc};

const MISMATCH: ExecutorError = ExecutorError::InvalidArgument("inconsistent sequence placement");
const DISCONTINUITY: ExecutorError =
    ExecutorError::BackendFailure("inconsistent sequence stage position");

// Loads and forwards must reserve both working sets before measuring free
// capacity. Never keep the first reservation while waiting for the second.
pub(crate) struct StagePermit([BackendReservation; 2]);

impl StagePermit {
    pub(crate) fn acquire(first: &BackendLease, second: &BackendLease) -> Option<Self> {
        let entry = first.try_reserve()?;
        let terminal = second.try_reserve()?;
        Some(Self([entry, terminal]))
    }

    fn is_contended(&self) -> bool {
        self.0.iter().any(BackendReservation::is_contended)
    }
}

struct Placement<B: InferenceOps> {
    config: SequenceModelConfig,
    plan: StagePlan,
    backends: [Rc<RefCell<B>>; 2],
    weight_bytes: u64,
    max_rows: usize,
}

pub(crate) struct PairedSequence<B: InferenceOps> {
    stages: Rc<[StageWeights<B>; 2]>,
    placement: Rc<Placement<B>>,
}

pub(crate) struct PairedPrefix<B: InferenceOps> {
    entry: SequencePrefix<B>,
    terminal: SequencePrefix<B>,
}

impl<B: InferenceOps> Clone for PairedPrefix<B> {
    fn clone(&self) -> Self {
        Self {
            entry: self.entry.clone(),
            terminal: self.terminal.clone(),
        }
    }
}

impl<B: InferenceOps> PairedPrefix<B> {
    pub(crate) fn position(&self) -> u64 {
        self.entry.logical_length()
    }

    pub(crate) fn token_history(&self) -> &[TokenId] {
        self.entry.token_history()
    }
}

impl<B: InferenceOps> PairedSequence<B> {
    pub(crate) fn new(
        stages: [StageWeights<B>; 2],
        config: SequenceModelConfig,
        plan: &StagePlan,
        permit: &StagePermit,
    ) -> Result<Self> {
        let layers = config.layers.len();
        if plan.layer_count != layers
            || plan.cut == 0
            || plan.cut >= layers
            || plan.max_step_rows == 0
        {
            return Err(MISMATCH);
        }
        if stages[0].lease().same_actual_instance(stages[1].lease()) {
            return Err(ExecutorError::WrongBackend);
        }
        let (_, format, config_hash, asset_hash, _, _) = stages[0].session_info();
        let mut weight_bytes = 0_u64;
        for (i, range) in [0..plan.cut, plan.cut..layers].into_iter().enumerate() {
            let stage = &stages[i];
            stage.validate_live()?;
            if !permit.0[i].covers(stage.lease())
                || stage.lease().identity() != plan.stages[i].identity
            {
                return Err(ExecutorError::WrongBackend);
            }
            let (local, storage, geometry, asset, limit, bytes) = stage.session_info();
            if stage.range() != range
                || stage.global_layers() != layers
                || local.layers != config.layers[range]
                || local.hidden_size != config.hidden_size
                || local.vocab_size != config.vocab_size
                || storage != format
                || geometry != config_hash
                || asset != asset_hash
                || limit != plan.max_context_tokens
                || bytes != plan.stages[i].root_weight_bytes
            {
                return Err(MISMATCH);
            }
            weight_bytes = weight_bytes
                .checked_add(bytes)
                .ok_or(ExecutorError::Overflow(
                    "combined sequence storage overflows u64",
                ))?;
        }
        let max_rows = usize::try_from(plan.max_step_rows)
            .map_err(|_| ExecutorError::Overflow("step rows exceed usize"))?;
        let backends = stages.each_ref().map(StageWeights::backend_handle);
        plan.admit(&backends, Admission::Prepare)?;
        Ok(Self {
            stages: Rc::new(stages),
            placement: Rc::new(Placement {
                config,
                plan: *plan,
                backends,
                weight_bytes,
                max_rows,
            }),
        })
    }

    pub(crate) fn limited_view(&self, max_tokens: u64) -> Result<Self> {
        Ok(Self {
            stages: Rc::new([
                self.stages[0].limited(max_tokens)?,
                self.stages[1].limited(max_tokens)?,
            ]),
            placement: Rc::clone(&self.placement),
        })
    }

    pub(crate) fn session_info(&self) -> SessionInfo<'_> {
        let (_, format, config, asset, limit, _) = self.stages[0].session_info();
        (
            &self.placement.config,
            format,
            config,
            asset,
            limit,
            self.placement.weight_bytes,
        )
    }

    pub(crate) fn plan(&self) -> &StagePlan {
        &self.placement.plan
    }

    pub(crate) fn max_rows(&self) -> usize {
        self.placement.max_rows
    }

    pub(crate) fn joins_token_prefill(&self) -> bool {
        self.stages[0].joins_token_prefill()
    }

    pub(crate) fn inference_work(&self) -> InferenceWork {
        let [a, b] = self.stages.each_ref().map(StageWeights::inference_work);
        InferenceWork {
            forward_passes: a.forward_passes.saturating_add(b.forward_passes),
            token_positions_processed: a
                .token_positions_processed
                .saturating_add(b.token_positions_processed),
            estimated_flops: a.estimated_flops.saturating_add(b.estimated_flops),
        }
    }

    pub(crate) fn release_retired(&self) -> Result<()> {
        // Always service the other lane, even when the first reports failure.
        self.stages[0]
            .release_retired()
            .and(self.stages[1].release_retired())
    }

    pub(crate) fn validate(&self) -> Result<()> {
        self.stages[0]
            .validate_live()
            .and(self.stages[1].validate_live())
    }

    pub(crate) fn backends(&self) -> &[Rc<RefCell<B>>; 2] {
        &self.placement.backends
    }

    pub(crate) fn reserve_for(&self, admission: Admission) -> Result<Option<StagePermit>> {
        self.validate()?;
        let permit = StagePermit::acquire(self.stages[0].lease(), self.stages[1].lease());
        if permit.is_some() {
            self.plan().admit(self.backends(), admission)?;
        }
        Ok(permit)
    }

    pub(crate) fn admit(&self, admission: Admission) -> Result<()> {
        self.reserve_for(admission)?
            .ok_or(ExecutorError::ResourceLimit("sequence placement is busy"))?;
        Ok(())
    }

    pub(crate) fn validate_prefix(&self, prefix: &PairedPrefix<B>) -> Result<()> {
        self.stages[0].validate_prefix(&prefix.entry)?;
        self.stages[1].validate_prefix(&prefix.terminal)?;
        if prefix.position() != prefix.terminal.logical_length() {
            return Err(DISCONTINUITY);
        }
        Ok(())
    }

    pub(crate) fn forward_tokens(
        &self,
        prefix: Option<&PairedPrefix<B>>,
        ids: Vec<TokenId>,
        output: SequenceOutput,
    ) -> Result<PairedForward<B>> {
        self.begin(prefix, Input::Tokens(ids), output)
    }

    pub(crate) fn forward_embeddings(
        &self,
        prefix: Option<&PairedPrefix<B>>,
        values: Vec<f32>,
        output: SequenceOutput,
    ) -> Result<PairedForward<B>> {
        self.begin(prefix, Input::Embeddings(values), output)
    }

    fn begin(
        &self,
        prefix: Option<&PairedPrefix<B>>,
        input: Input,
        output: SequenceOutput,
    ) -> Result<PairedForward<B>> {
        let mut quantum = self.quantum(prefix.cloned());
        quantum.start(Group {
            input,
            output,
            more: false,
        })?;
        Ok(PairedForward {
            quantum: Some(quantum),
            marked: None,
        })
    }

    // Unlike a single explicit span, a prefill pulls its first group only
    // after admission. The caller retains the unconsumed input while queued.
    pub(crate) fn prefill(&self, prefix: Option<PairedPrefix<B>>) -> PairedForward<B> {
        PairedForward {
            quantum: Some(self.quantum(prefix)),
            marked: None,
        }
    }

    fn quantum(&self, prefix: Option<PairedPrefix<B>>) -> Quantum<B> {
        Quantum {
            sequence: Self {
                stages: Rc::clone(&self.stages),
                placement: Rc::clone(&self.placement),
            },
            primary: Primary::Queued(prefix),
            ahead: None,
            span: None,
            selection: None,
            waiting: false,
            permit: None,
        }
    }
}

pub(crate) enum Input {
    Tokens(Vec<TokenId>),
    Embeddings(Vec<f32>),
}

pub(crate) struct Group {
    pub(crate) input: Input,
    pub(crate) output: SequenceOutput,
    // Another known group follows before the next publication/edge.
    pub(crate) more: bool,
}

pub(crate) struct PairedOutput<B: InferenceOps> {
    pub(crate) prefix: PairedPrefix<B>,
    pub(crate) hidden: Vec<f32>,
    pub(crate) scores: Vec<f32>,
}

pub(crate) struct PairedForward<B: InferenceOps> {
    quantum: Option<Quantum<B>>,
    marked: Option<Rc<B::Buffer>>,
}

impl<B: InferenceOps> PairedForward<B> {
    pub(crate) fn select_hidden(&mut self, indices: Vec<u32>) -> Result<()> {
        let quantum = self
            .quantum
            .as_mut()
            .ok_or(ExecutorError::CompletionConsumed)?;
        quantum.selection = Some(indices.into_boxed_slice());
        Ok(())
    }

    pub(crate) fn take_marked(&mut self) -> Option<Rc<B::Buffer>> {
        self.marked.take()
    }

    pub(crate) fn waiting_for_stage(&self) -> bool {
        self.quantum.as_ref().is_some_and(|quantum| quantum.waiting)
    }

    pub(crate) fn poll_with(
        &mut self,
        next: impl FnOnce() -> Result<Group>,
    ) -> CompletionPoll<PairedOutput<B>> {
        let Some(quantum) = self.quantum.as_mut() else {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        };
        let result = match quantum.advance(next) {
            Ok(None) => return CompletionPoll::Pending,
            Ok(Some(output)) => {
                self.marked = quantum.primary.task().and_then(ForwardTask::take_marked);
                Ok(output)
            }
            Err(error) => Err(error),
        };
        self.quantum = None;
        CompletionPoll::Ready(result)
    }
}

#[derive(Clone, Copy)]
struct Span {
    end: u64,
    output: SequenceOutput,
    more: bool,
}

// Reuse this second submission slot across all interior waves. Whichever
// lane finishes first parks only its confirmed result until its peer finishes.
struct Ahead<B: InferenceOps> {
    task: Option<ForwardTask<B>>,
    span: Option<Span>,
    result: Option<ForwardOutput<B>>,
}

// A submitted pass owns its input. Retain only the other lane's prefix
// beside it, without growing the common single-device task or boxing decode.
enum Primary<B: InferenceOps> {
    Queued(Option<PairedPrefix<B>>),
    Entry {
        terminal: Option<SequencePrefix<B>>,
        task: ForwardTask<B>,
    },
    Continuation {
        entry: Option<SequencePrefix<B>>,
        task: ForwardTask<B>,
    },
    Waiting(SequencePrefix<B>),
}

impl<B: InferenceOps> Primary<B> {
    fn task(&mut self) -> Option<&mut ForwardTask<B>> {
        match self {
            Self::Entry { task, .. } | Self::Continuation { task, .. } => Some(task),
            Self::Queued(_) | Self::Waiting(_) => None,
        }
    }
}

struct Quantum<B: InferenceOps> {
    sequence: PairedSequence<B>,
    primary: Primary<B>,
    ahead: Option<Box<Ahead<B>>>,
    span: Option<Span>,
    selection: Option<Box<[u32]>>,
    waiting: bool,
    // Both submissions retire before another request can acquire the pair.
    permit: Option<StagePermit>,
}

impl<B: InferenceOps> Quantum<B> {
    fn issue(&self, group: Group) -> Result<(ForwardTask<B>, Span)> {
        let Group {
            input,
            output,
            more,
        } = group;
        let pair = &self.sequence;
        let entry = match &self.primary {
            Primary::Queued(prefix) => prefix.as_ref().map(|p| &p.entry),
            Primary::Continuation { entry, .. } => entry.as_ref(),
            _ => return Err(DISCONTINUITY),
        };
        let start = entry.map_or(0, SequencePrefix::logical_length);
        let rows = match &input {
            Input::Tokens(ids) => ids.len(),
            Input::Embeddings(values) => values.len() / pair.placement.config.hidden_size as usize,
        } as u64;
        let end = start.checked_add(rows).ok_or(ExecutorError::Overflow(
            "sequence stage position overflows u64",
        ))?;
        if rows > pair.plan().max_step_rows || end > pair.session_info().4 {
            return Err(ExecutorError::ResourceLimit(
                "sequence span exceeds placement",
            ));
        }
        if let Primary::Queued(prefix) = &self.primary {
            let terminal = prefix.as_ref().map(|p| &p.terminal);
            pair.stages[1].validate_span(terminal, start, rows, output)?;
        } else if self.span.is_none_or(|prior| prior.end != start) {
            return Err(DISCONTINUITY);
        }
        let task = match input {
            Input::Tokens(ids) => pair.stages[0].forward_tokens(entry, ids)?,
            Input::Embeddings(values) => pair.stages[0].forward_embeddings(entry, values)?,
        };
        Ok((task, Span { end, output, more }))
    }

    fn start(&mut self, group: Group) -> Result<()> {
        let (task, span) = self.issue(group)?;
        let Primary::Queued(prefix) = &mut self.primary else {
            return Err(DISCONTINUITY);
        };
        self.primary = Primary::Entry {
            terminal: prefix.take().map(|p| p.terminal),
            task,
        };
        self.span = Some(span);
        Ok(())
    }

    fn handoff(&mut self, span: Span, mut result: ForwardOutput<B>) -> Result<()> {
        let entry = result.prefix.take().ok_or(DISCONTINUITY)?;
        if entry.logical_length() != span.end {
            return Err(DISCONTINUITY);
        }
        self.sequence.stages[0].validate_prefix(&entry)?;
        // The entry fence, routing checks and finite readback succeeded.
        // Move the sole residual into the receiving task, never clone it.
        let terminal = match &self.primary {
            Primary::Entry { terminal, .. } => terminal.as_ref(),
            Primary::Waiting(prefix) => Some(prefix),
            _ => return Err(DISCONTINUITY),
        };
        let start = terminal.map_or(0, SequencePrefix::logical_length);
        let rows = span.end.checked_sub(start).ok_or(DISCONTINUITY)?;
        let mut task =
            self.sequence.stages[1].resume(terminal, start, rows, result.hidden, span.output)?;
        if let Some(indices) = self.selection.take() {
            task.select_hidden(indices.into_vec());
        }
        self.primary = Primary::Continuation {
            entry: Some(entry),
            task,
        };
        self.span = Some(span);
        Ok(())
    }

    fn advance(&mut self, next: impl FnOnce() -> Result<Group>) -> Result<Option<PairedOutput<B>>> {
        if let Some(permit) = &self.permit {
            let pair = &self.sequence;
            pair.validate()?;
            // A confirmed residual stays covered until the receiving pass
            // consumes it. Recheck live capacity once for the new wave, not
            // on every poll of its submissions. Drain on contention so a
            // waiter gets a turn at the next matched prefix.
            if matches!(self.primary, Primary::Continuation { .. })
                && self.ahead.as_ref().is_some_and(|a| a.span.is_none())
            {
                if self.span.is_some_and(|s| s.more) && !permit.is_contended() {
                    pair.plan()
                        .admit(pair.backends(), Admission::Root { capture_bytes: 0 })?;
                    let (task, span) = self.issue(next()?)?;
                    let slot = self.ahead.as_mut().ok_or(DISCONTINUITY)?;
                    slot.task = Some(task);
                    slot.span = Some(span);
                } else {
                    pair.plan()
                        .admit(pair.backends(), Admission::Continuation)?;
                    self.ahead = None;
                }
            }
        } else {
            let capture_bytes = self.selection.as_ref().map_or(0, |indices| {
                indices.len() as u64 * u64::from(self.sequence.placement.config.hidden_size) * 4
            });
            self.permit = self
                .sequence
                .reserve_for(Admission::Root { capture_bytes })?;
            self.waiting = self.permit.is_none();
            if self.waiting {
                return Ok(None);
            }
            if self.span.is_none() {
                let group = next()?;
                if group.more {
                    self.ahead = Some(Box::new(Ahead {
                        task: None,
                        span: None,
                        result: None,
                    }));
                }
                self.start(group)?;
            }
        }
        let span = self.span.ok_or(DISCONTINUITY)?;
        if let Some(task) = self.primary.task()
            && let CompletionPoll::Ready(result) = task.poll_step()
        {
            let result = result?;
            let Primary::Continuation { entry, .. } = &mut self.primary else {
                self.handoff(span, result)?;
                return Ok(None);
            };
            let entry = entry.take().ok_or(DISCONTINUITY)?;
            let terminal = result.prefix.ok_or(DISCONTINUITY)?;
            if terminal.logical_length() != span.end {
                return Err(DISCONTINUITY);
            }
            let prefix = PairedPrefix { entry, terminal };
            self.sequence.validate_prefix(&prefix)?;
            if self.ahead.is_none() {
                return Ok(Some(PairedOutput {
                    prefix,
                    hidden: result.hidden,
                    scores: result.scores,
                }));
            }
            self.primary = Primary::Waiting(prefix.terminal);
        }
        if let Some(ahead) = &mut self.ahead {
            if let Some(task) = &mut ahead.task
                && let CompletionPoll::Ready(result) = task.poll_step()
            {
                ahead.result = Some(result?);
                ahead.task = None;
            }
            if matches!(self.primary, Primary::Waiting(_))
                && let Some(result) = ahead.result.take()
            {
                let span = ahead.span.take().ok_or(DISCONTINUITY)?;
                self.handoff(span, result)?;
            }
        }
        Ok(None)
    }
}

impl<B: InferenceOps> InferenceCompletion for PairedForward<B> {
    type Output = PairedOutput<B>;

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        self.poll_with(|| Err(DISCONTINUITY))
    }

    fn cancel(&mut self) -> Result<()> {
        let mut quantum = self
            .quantum
            .take()
            .ok_or(ExecutorError::CompletionConsumed)?;
        let primary = quantum
            .primary
            .task()
            .map_or(Ok(()), InferenceCompletion::cancel);
        let entry = quantum.ahead.as_mut().and_then(|slot| slot.task.as_mut());
        primary.and(entry.map_or(Ok(()), InferenceCompletion::cancel))
    }
}
