//! One lane-local completion. Each ticket owns only its own publication right.

use super::{
    CONDITIONING, Child, Generate, Graph, Input, Job, Operation, OutputKind, RootForward,
    RootPrefix, Session, SessionStep, State, UNAVAILABLE, root_output,
};
use crate::{
    ForwardOutput,
    sequence::executor::{BatchInput, BatchReadout, BatchSlot, DecodeBatch, MAX_DECODE_BATCH},
};
use minifield_engine_api::{
    CompletionPoll, DecodeBatchOps, EncoderOps, ExecutorError, InferenceCompletion, Result,
};
use std::{cell::RefCell, rc::Rc};

const INCOMPATIBLE: ExecutorError =
    ExecutorError::InvalidArgument("incompatible backbone decode batch");

struct Shared<B: EncoderOps> {
    task: Option<DecodeBatch<B>>,
    attached: [bool; MAX_DECODE_BATCH],
    rows: [Option<Result<ForwardOutput<B>>>; MAX_DECODE_BATCH],
}

pub(super) struct Joined<B: EncoderOps> {
    shared: Rc<RefCell<Shared<B>>>,
    index: usize,
    token: Option<u32>,
}

impl<B: EncoderOps> Joined<B> {
    pub(super) fn advance(&self) -> bool {
        let mut shared = self.shared.borrow_mut();
        let Some(task) = &mut shared.task else {
            return true;
        };
        let CompletionPoll::Ready(result) = task.poll_step() else {
            return false;
        };
        shared.task = None;
        match result {
            Ok(rows) => {
                for (index, row) in rows.into_iter().enumerate() {
                    if shared.attached[index] {
                        shared.rows[index] = Some(row);
                    }
                }
            }
            Err(error) => {
                for index in 0..MAX_DECODE_BATCH {
                    if shared.attached[index] {
                        shared.rows[index] = Some(Err(error.clone()));
                    }
                }
            }
        }
        true
    }

    pub(super) fn take(self) -> Result<(Option<u32>, ForwardOutput<B>)> {
        let row = self.shared.borrow_mut().rows[self.index]
            .take()
            .ok_or(ExecutorError::CompletionConsumed)??;
        Ok((self.token, row))
    }

    pub(super) fn cancel(mut self) -> Result<()> {
        self.cancel_last()
    }

    fn cancel_last(&mut self) -> Result<()> {
        if let Some(shared) = Rc::get_mut(&mut self.shared)
            && let Some(mut task) = shared.get_mut().task.take()
        {
            task.cancel()?;
        }
        Ok(())
    }
}

impl<B: EncoderOps> Drop for Joined<B> {
    fn drop(&mut self) {
        // Also reached on lease errors, which discard the operation directly.
        let _ = self.cancel_last();
        let mut shared = self.shared.borrow_mut();
        shared.attached[self.index] = false;
        shared.rows[self.index] = None;
    }
}

impl<B: EncoderOps> Generate<B> {
    fn ready(&self, committed: &State<B>) -> bool {
        if self.joined.is_some() || self.projection.is_some() {
            return false;
        }
        let state = self.unpublished.as_deref().unwrap_or(committed);
        match &self.child {
            Child::Token(slot) => {
                slot.is_none()
                    && self.request.advance
                    && !state.token_eos
                    && (self.projected.is_some() || !state.payload.scores.is_empty())
            }
            Child::Frame(slot) => slot.as_ref().as_ref().is_some_and(|pipeline| {
                pipeline.feedback_ready(self.request.output == OutputKind::Pcm)
            }),
            Child::Immediate | Child::Decode(_) => false,
        }
    }

    fn prepare(&mut self, committed: &State<B>) -> Result<BatchInput> {
        match &mut self.child {
            Child::Token(_) => self.sample(committed).map(BatchInput::Token),
            Child::Frame(slot) => slot
                .as_mut()
                .as_mut()
                .ok_or(CONDITIONING)?
                .take_feedback()
                .map(BatchInput::Embedding),
            Child::Immediate | Child::Decode(_) => Err(INCOMPATIBLE),
        }
    }

    // The same input has already been sampled or removed from the frame. A
    // singleton surviving preparation must not repeat either operation.
    pub(super) fn start_single(
        &mut self,
        graph: &Graph<B>,
        committed: &State<B>,
        input: BatchInput,
    ) -> Result<()> {
        let prefix = self
            .unpublished
            .as_deref()
            .unwrap_or(committed)
            .prefix
            .as_ref();
        match (&mut self.child, input) {
            (Child::Token(slot), BatchInput::Token(id)) => {
                let task =
                    RootForward::begin(graph, prefix, Input::Tokens(vec![id]), root_output(graph))?;
                **slot = Some((id, task));
            }
            (Child::Frame(slot), BatchInput::Embedding(row)) => {
                let pipeline = slot.as_mut().as_mut().ok_or(CONDITIONING)?;
                let root = graph.root().ok_or(UNAVAILABLE)?;
                pipeline.start_feedback(root.forward_embeddings(
                    prefix.map(RootPrefix::single).transpose()?,
                    row,
                    root_output(graph),
                )?);
            }
            _ => return Err(INCOMPATIBLE),
        }
        Ok(())
    }
}

impl<B: EncoderOps> Session<B> {
    fn generation(&self) -> Option<&Generate<B>> {
        match self.pending.as_ref()? {
            Operation(Job::Generate(task)) => Some(task),
            _ => None,
        }
    }

    fn ticket(&self) -> Option<&Joined<B>> {
        self.generation()?.joined.as_ref()
    }

    /// Whether the very next quantum can start an independent root append.
    #[must_use]
    pub fn ready_for_backbone_batch(&self) -> bool {
        self.generation()
            .is_some_and(|task| task.ready(&self.state))
            && self.graph.root().is_some_and(|root| !root.is_composed())
    }

    /// Whether this cursor still owns a row in a shared completion.
    #[must_use]
    pub fn in_backbone_batch(&self) -> bool {
        self.ticket().is_some()
    }

    /// Start a compatible group or advance a subset of the same flight once.
    /// Only invalid membership is an outer error. Results are in caller order;
    /// a lone remaining member can continue via [`Self::poll`].
    pub fn poll_decode_batch(sessions: &mut [&mut Self]) -> Result<Vec<CompletionPoll<SessionStep>>>
    where
        B: DecodeBatchOps,
    {
        if !(2..=MAX_DECODE_BATCH).contains(&sessions.len()) {
            return Err(INCOMPATIBLE);
        }
        let first = &sessions[0];
        let root = first.graph.root().ok_or(INCOMPATIBLE)?;
        let ticket = first.ticket();
        for session in sessions.iter() {
            let other = session.graph.root().ok_or(INCOMPATIBLE)?;
            let compatible = match ticket {
                Some(lead) => session
                    .ticket()
                    .is_some_and(|row| Rc::ptr_eq(&lead.shared, &row.shared)),
                None => session.ready_for_backbone_batch(),
            };
            if !compatible || !root.shares_decode_model(other) {
                return Err(INCOMPATIBLE);
            }
        }
        let fresh = ticket.is_none();
        let mut results: Vec<_> = (0..sessions.len())
            .map(|_| CompletionPoll::Pending)
            .collect();
        for (session, result) in sessions.iter_mut().zip(&mut results) {
            if let Err(error) = session.graph.validate_live() {
                *result = session.finish_poll(Err(error));
            }
        }
        if fresh {
            Self::start_group(sessions, &mut results)?;
        }
        if sessions
            .iter()
            .find_map(|session| session.ticket())
            .is_some_and(Joined::advance)
        {
            for (session, result) in sessions.iter_mut().zip(&mut results) {
                if let Some(Operation(Job::Generate(task))) = &mut session.pending {
                    let step = task.finish_child(&session.graph, &mut session.state);
                    *result = session.finish_poll(step);
                }
            }
        }
        Ok(results)
    }

    fn start_group(
        sessions: &mut [&mut Self],
        results: &mut [CompletionPoll<SessionStep>],
    ) -> Result<()>
    where
        B: DecodeBatchOps,
    {
        let mut slots = Vec::with_capacity(sessions.len());
        let mut members = [(0, None); MAX_DECODE_BATCH];
        for (index, session) in sessions.iter_mut().enumerate() {
            let Some(Operation(Job::Generate(task))) = &mut session.pending else {
                continue;
            };
            let input = match task.prepare(&session.state) {
                Ok(input) => input,
                Err(error) => {
                    results[index] = session.finish_poll(Err(error));
                    continue;
                }
            };
            // Membership already validated this immutable root before preparation.
            // Keep each limited view paired with its own prefix, not the lead's.
            let executor = session.graph.root().ok_or(INCOMPATIBLE)?;
            let (token, readout) = match &input {
                BatchInput::Token(id) if session.graph.predictor.is_some() => {
                    (Some(*id), BatchReadout::LogitsAndHidden)
                }
                BatchInput::Token(id) => (Some(*id), BatchReadout::Logits),
                BatchInput::Embedding(_) if executor.config().num_labels.is_some() => {
                    (None, BatchReadout::LogitsAndHidden)
                }
                BatchInput::Embedding(_) => (None, BatchReadout::Hidden),
            };
            members[slots.len()] = (index, token);
            let state = session
                .generation()
                .and_then(|task| task.unpublished.as_deref())
                .unwrap_or(&session.state);
            slots.push(BatchSlot {
                executor,
                prefix: state.prefix.as_ref().map(RootPrefix::single).transpose()?,
                input,
                readout,
            });
        }
        let members = &members[..slots.len()];
        if slots.len() < 2 {
            if let Some(BatchSlot { input, .. }) = slots.pop() {
                drop(slots);
                let index = members[0].0;
                let session = &mut *sessions[index];
                if let Some(Operation(Job::Generate(task))) = &mut session.pending {
                    let step = task
                        .start_single(&session.graph, &session.state, input)
                        .map(|()| None);
                    results[index] = session.finish_poll(step);
                }
            }
            return Ok(());
        }
        let task = match DecodeBatch::start(slots) {
            Ok(task) => task,
            Err(error) => {
                for &(index, _) in members {
                    results[index] = sessions[index].finish_poll(Err(error.clone()));
                }
                return Ok(());
            }
        };
        let shared = Rc::new(RefCell::new(Shared {
            task: Some(task),
            attached: std::array::from_fn(|i| i < members.len()),
            rows: std::array::from_fn(|_| None),
        }));
        for (index, &(member, token)) in members.iter().enumerate() {
            if let Some(Operation(Job::Generate(task))) = &mut sessions[member].pending {
                task.joined = Some(Joined {
                    shared: Rc::clone(&shared),
                    index,
                    token,
                });
            }
        }
        Ok(())
    }
}
