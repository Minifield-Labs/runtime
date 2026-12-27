//! Session-private committed state. A checkpoint owns immutable prefix handles, never
//! a list of instructions to replay on a mutable model.

use super::{Graph, SessionLimits, SnapshotId, Views, step::Operation};
use crate::{
    ForwardOutput, PointerOutput, SequenceExecutor, SequencePrefix,
    audio::AudioEncoder,
    codec::{DecoderState, FsqWaveformDecoder},
};
use minifield_engine_api::{EncoderOps, ExecutorError, Result};
use std::{cell::Cell, collections::HashMap, rc::Rc};

thread_local! {
    // The creating lane owns every graph, task and session. IDs are never recycled,
    // including across different models and sessions that have already closed.
    static LAST_SNAPSHOT: Cell<u64> = const { Cell::new(0) };
}

pub(super) struct MelSegment<B: EncoderOps> {
    pub frames: Rc<Vec<Vec<f32>>>,
    pub total: usize,
    pub root_edge: Option<SequencePrefix<B>>,
    pub audio_edge: Option<SequencePrefix<B>>,
    pub audio_final: Option<SequencePrefix<B>>,
}

pub(super) struct State<B: EncoderOps> {
    pub position: u64,
    pub prefix: Option<SequencePrefix<B>>,
    pub hidden: Rc<[f32]>,
    pub scores: Rc<Vec<f32>>,
    pub mel: Option<MelSegment<B>>,
    pub pointer: Option<Rc<PointerOutput>>,
    pub history: Rc<Vec<Vec<u32>>>,
    pub queue: Rc<Vec<Vec<u32>>>,
    pub cursor: usize,
    pub decoder: Option<DecoderState<B>>,
    pub rng: u64,
    pub token_eos: bool,
    pub frame_eos: bool,
}

#[derive(Clone, Copy)]
pub(super) enum Transfer {
    Save,
    Restore,
}

impl Transfer {
    fn prefix<B: EncoderOps>(
        self,
        executor: Option<&SequenceExecutor<B>>,
        prefix: Option<&SequencePrefix<B>>,
    ) -> Result<Option<SequencePrefix<B>>> {
        let Some(prefix) = prefix else {
            return Ok(None);
        };
        let executor = executor.ok_or(ExecutorError::InvalidArgument(
            "prefix has no owning sequence",
        ))?;
        match self {
            Self::Save => executor.snapshot_state(prefix),
            Self::Restore => executor.restore_state(prefix),
        }
        .map(Some)
    }
}

impl<B: EncoderOps> State<B> {
    fn empty() -> Self {
        Self {
            position: 0,
            prefix: None,
            hidden: Rc::default(),
            scores: Rc::default(),
            mel: None,
            pointer: None,
            history: Rc::default(),
            queue: Rc::default(),
            cursor: 0,
            decoder: None,
            rng: 0,
            token_eos: false,
            frame_eos: false,
        }
    }

    pub fn checkpoint(&self, graph: &Graph<B>, transfer: Transfer) -> Result<Self> {
        let root = graph.root();
        let prefix = transfer.prefix(root, self.prefix.as_ref())?;
        let mel = if let Some(segment) = &self.mel {
            let nested = graph.audio.as_ref().and_then(AudioEncoder::sequence);
            Some(MelSegment {
                frames: Rc::clone(&segment.frames),
                total: segment.total,
                root_edge: transfer.prefix(root, segment.root_edge.as_ref())?,
                audio_edge: transfer.prefix(nested, segment.audio_edge.as_ref())?,
                audio_final: transfer.prefix(nested, segment.audio_final.as_ref())?,
            })
        } else {
            None
        };
        let mut decoder = self.decoder.clone();
        if let Some(state) = &mut decoder {
            let executor = graph.decoder.as_ref().map(FsqWaveformDecoder::executor);
            state.prefix = transfer.prefix(executor, state.prefix.as_ref())?;
        }
        Ok(Self {
            position: self.position,
            prefix,
            hidden: Rc::clone(&self.hidden),
            scores: Rc::clone(&self.scores),
            mel,
            pointer: self.pointer.clone(),
            history: Rc::clone(&self.history),
            queue: Rc::clone(&self.queue),
            cursor: self.cursor,
            decoder,
            rng: self.rng,
            token_eos: self.token_eos,
            frame_eos: self.frame_eos,
        })
    }

    pub fn set_root(&mut self, result: ForwardOutput<B>, width: usize) {
        self.prefix = result.prefix;
        // The immutable root's output selection is the same at every boundary.
        if !result.scores.is_empty() {
            self.scores = Rc::new(result.scores);
        }
        if !result.hidden.is_empty() {
            let start = result.hidden.len().saturating_sub(width);
            self.hidden = Rc::from(&result.hidden[start..]);
        }
        self.mel = None;
        self.token_eos = false;
        self.frame_eos = false;
    }
}

/// An independent cursor over a resident model. Explicit host-managed prefix tasks
/// and the stepped interface are mutually exclusive within a session.
pub struct Session<B: EncoderOps> {
    pub(super) graph: Rc<Graph<B>>,
    pub(super) views: Views<B>,
    pub(super) limits: SessionLimits,
    pub(super) state: State<B>,
    pub(super) pending: Option<Operation<B>>,
    snapshots: HashMap<SnapshotId, State<B>>,
    stepped: bool,
}

impl<B: EncoderOps> Session<B> {
    pub(super) fn new(graph: Rc<Graph<B>>, limits: SessionLimits) -> Result<Self> {
        Ok(Self {
            views: Views::new(&graph, limits)?,
            graph,
            limits,
            state: State::empty(),
            pending: None,
            snapshots: HashMap::new(),
            stepped: false,
        })
    }

    pub(super) fn check_view(&self) -> Result<()> {
        if self.stepped
            || self.pending.is_some()
            || self.limits.max_tokens != self.graph.capabilities().max_tokens
        {
            return Err(ExecutorError::InvalidArgument(
                "explicit prefix tasks require an idle, full-capacity, unstepped session",
            ));
        }
        self.graph.validate_live()
    }

    pub(super) fn check_idle(&self) -> Result<()> {
        if self.pending.is_some() || self.views.selected() {
            return Err(ExecutorError::InvalidArgument(
                "session is busy or using explicit prefixes",
            ));
        }
        self.graph.validate_live()
    }

    pub(super) fn start(&mut self, operation: Operation<B>) {
        self.stepped = true;
        self.pending = Some(operation);
    }

    /// Logical committed rows. Decoder spectral hops are counted separately.
    #[must_use]
    pub fn position(&self) -> u64 {
        self.state.position
    }

    /// Save an immutable, reusable branch point for this session only.
    pub fn snapshot(&mut self) -> Result<SnapshotId> {
        self.check_idle()?;
        let state = self.state.checkpoint(&self.graph, Transfer::Save)?;
        self.snapshots
            .try_reserve(1)
            .map_err(|_| ExecutorError::ResourceLimit("snapshot storage exhausted"))?;
        let id = LAST_SNAPSHOT
            .with(|last| {
                let id = last.get().checked_add(1)?;
                last.set(id);
                Some(id)
            })
            .ok_or(ExecutorError::ResourceLimit("snapshot IDs exhausted"))?;
        self.snapshots.insert(id, state);
        self.stepped = true;
        Ok(id)
    }

    /// Validate all component leases and stage the entire replacement before swapping.
    pub fn restore(&mut self, id: SnapshotId) -> Result<()> {
        self.check_idle()?;
        let snapshot = self
            .snapshots
            .get(&id)
            .ok_or(ExecutorError::InvalidArgument("unknown session snapshot"))?;
        let replacement = snapshot.checkpoint(&self.graph, Transfer::Restore)?;
        self.state = replacement;
        Ok(())
    }

    /// Abandon only work that hasn't been published to the caller yet.
    pub fn cancel(&mut self) -> Result<()> {
        if let Some(mut operation) = self.pending.take() {
            operation.cancel()?;
        }
        Ok(())
    }

    /// Release this cursor and its branches, without invalidating other model users.
    pub fn close(mut self) -> Result<()> {
        self.cancel()
    }
}

impl<B: EncoderOps> Drop for Session<B> {
    fn drop(&mut self) {
        // Child drops retain or quarantine any unresolved device submissions.
        let _ = self.cancel();
    }
}
