//! Session-private committed state. A checkpoint owns immutable prefix handles, never
//! a list of instructions to replay on a mutable model.

use super::{
    Graph, SessionLimits, SnapshotId, Views,
    checkpoint::{FrozenStatePayload, HiddenRow},
    shared_prefix::{Domain, Record},
    step::Operation,
};
use crate::{
    ForwardOutput, SequenceExecutor, SequencePrefix,
    audio::AudioEncoder,
    codec::{
        DecoderState, FsqWaveformDecoder,
        synthesis::{Mark, Turn},
    },
    sequence::stage::{continuation::PairedPrefix, placement::Admission},
};
use minifield_engine_api::{EncoderOps, ExecutorError, Result};
use std::{cell::Cell, collections::HashMap, rc::Rc, sync::Arc};

thread_local! {
    // The creating lane owns every graph, task and session. IDs are never recycled,
    // including across different models and sessions that have already closed.
    static LAST_SNAPSHOT: Cell<u64> = const { Cell::new(0) };
}

// Keep the whole commit together. In particular, a paired prefix can never
// supply just one half to a local view, batch, or prompt directory.
pub(super) enum RootPrefix<B: EncoderOps> {
    Single(SequencePrefix<B>),
    Paired(PairedPrefix<B>),
}

impl<B: EncoderOps> Clone for RootPrefix<B> {
    fn clone(&self) -> Self {
        match self {
            Self::Single(prefix) => Self::Single(prefix.clone()),
            Self::Paired(prefix) => Self::Paired(prefix.clone()),
        }
    }
}

impl<B: EncoderOps> RootPrefix<B> {
    pub fn single(&self) -> Result<&SequencePrefix<B>> {
        match self {
            Self::Single(prefix) => Ok(prefix),
            Self::Paired(_) => Err(ExecutorError::InvalidArgument("expected local prefix")),
        }
    }

    pub fn token_history(&self) -> &[u32] {
        match self {
            Self::Single(prefix) => prefix.token_history(),
            Self::Paired(prefix) => prefix.token_history(),
        }
    }
}

pub(super) struct RootOutput<B: EncoderOps> {
    pub prefix: Option<RootPrefix<B>>,
    pub hidden: Vec<f32>,
    pub scores: Vec<f32>,
}

impl<B: EncoderOps> From<ForwardOutput<B>> for RootOutput<B> {
    fn from(output: ForwardOutput<B>) -> Self {
        Self {
            prefix: output.prefix.map(RootPrefix::Single),
            hidden: output.hidden,
            scores: output.scores,
        }
    }
}

pub(super) struct MelSegment<B: EncoderOps> {
    pub total: usize,
    pub root_edge: Option<RootPrefix<B>>,
    pub audio_edge: Option<SequencePrefix<B>>,
    pub audio_final: Option<SequencePrefix<B>>,
}

// Shared by idle branches; only a committed marked append extends the queue.
pub(super) struct Marks<B: EncoderOps> {
    pub rows: u64,
    pub groups: Vec<Rc<Mark<B>>>,
}

impl<B: EncoderOps> Clone for Marks<B> {
    fn clone(&self) -> Self {
        Self {
            rows: self.rows,
            groups: self.groups.clone(),
        }
    }
}

pub(super) struct State<B: EncoderOps> {
    pub position: u64,
    // Supplied code frames count toward the session limit, never the root KV
    // cursor. Draining the queue doesn't undo their logical positions.
    pub code_rows: u64,
    pub prefix: Option<RootPrefix<B>>,
    pub payload: Arc<FrozenStatePayload>,
    pub record: Option<Rc<Record<B>>>,
    pub mel: Option<MelSegment<B>>,
    // Unlike a contiguous mel segment, this history survives root-only appends.
    pub block_prefix: Option<SequencePrefix<B>>,
    pub marks: Option<Rc<Marks<B>>>,
    pub turn: Option<Rc<Turn<B>>>,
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
    fn root<B: EncoderOps>(
        self,
        graph: &Graph<B>,
        prefix: Option<&RootPrefix<B>>,
    ) -> Result<Option<RootPrefix<B>>> {
        match prefix {
            None => Ok(None),
            Some(RootPrefix::Single(prefix)) => Ok(self
                .prefix(graph.root(), Some(prefix))?
                .map(RootPrefix::Single)),
            Some(RootPrefix::Paired(prefix)) => {
                let root = graph.paired().ok_or(ExecutorError::InvalidArgument(
                    "prefix has no owning placement",
                ))?;
                root.validate_prefix(prefix)?;
                Ok(Some(RootPrefix::Paired(prefix.clone())))
            }
        }
    }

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
            code_rows: 0,
            prefix: None,
            payload: Arc::default(),
            record: None,
            mel: None,
            block_prefix: None,
            marks: None,
            turn: None,
            cursor: 0,
            decoder: None,
            rng: 0,
            token_eos: false,
            frame_eos: false,
        }
    }

    pub fn checkpoint(&self, graph: &Graph<B>, transfer: Transfer) -> Result<Self> {
        if let Some(root) = graph.paired() {
            if matches!(transfer, Transfer::Save) {
                root.admit(Admission::Save)?;
            }
            let position = match &self.prefix {
                Some(RootPrefix::Paired(prefix)) => prefix.position(),
                Some(RootPrefix::Single(_)) => {
                    return Err(ExecutorError::InvalidArgument("expected paired prefix"));
                }
                None => 0,
            };
            if position.checked_add(self.code_rows) != Some(self.position) {
                return Err(ExecutorError::InvalidArgument(
                    "inconsistent prefix position",
                ));
            }
        }
        let prefix = transfer.root(graph, self.prefix.as_ref())?;
        let nested = graph.audio.as_ref().and_then(AudioEncoder::sequence);
        let mel = if let Some(segment) = &self.mel {
            Some(MelSegment {
                total: segment.total,
                root_edge: transfer.root(graph, segment.root_edge.as_ref())?,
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
            code_rows: self.code_rows,
            prefix,
            payload: Arc::clone(&self.payload),
            record: self.record.clone(),
            mel,
            block_prefix: transfer.prefix(nested, self.block_prefix.as_ref())?,
            marks: self.marks.clone(),
            turn: self.turn.clone(),
            cursor: self.cursor,
            decoder,
            rng: self.rng,
            token_eos: self.token_eos,
            frame_eos: self.frame_eos,
        })
    }

    pub fn set_root(&mut self, result: RootOutput<B>, width: usize) {
        self.prefix = result.prefix;
        self.record = None;
        self.mel = None;
        let payload = Arc::make_mut(&mut self.payload);
        payload.mel_frames = None;
        payload.source_rows = None;
        // A hidden-only append invalidates the previous row's scores.
        if !result.scores.is_empty() || !payload.scores.is_empty() {
            payload.scores = Arc::new(result.scores);
        }
        if !result.hidden.is_empty() {
            payload.hidden = HiddenRow::last(result.hidden, width);
        }
        self.token_eos = false;
        self.frame_eos = false;
    }
}

/// An independent cursor over a resident model. Explicit host-managed prefix tasks
/// and the stepped interface are mutually exclusive within a session.
pub struct Session<B: EncoderOps> {
    pub(super) graph: Rc<Graph<B>>,
    pub(super) domain: Option<Rc<Domain<B>>>,
    pub(super) views: Views<B>,
    pub(super) limits: SessionLimits,
    pub(super) state: State<B>,
    pub(super) pending: Option<Operation<B>>,
    snapshots: HashMap<SnapshotId, State<B>>,
    stepped: bool,
}

impl<B: EncoderOps> Session<B> {
    pub(super) fn new(
        graph: Rc<Graph<B>>,
        limits: SessionLimits,
        domain: Option<Rc<Domain<B>>>,
    ) -> Result<Self> {
        Ok(Self {
            views: Views::new(&graph, limits)?,
            graph,
            domain,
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

    /// Branch this idle session's committed state without replaying its inputs.
    /// The child inherits the limit and prefix-sharing policy, but uses only the
    /// stepped interface and owns its own snapshot IDs. Either cursor can close first.
    pub fn fork(&self) -> Result<Session<B>> {
        self.check_idle()?;
        self.fork_state(&self.state)
    }

    /// Branch a reusable snapshot owned by this idle session without restoring it
    /// into the parent. As with [`Self::fork`], the child starts without snapshots.
    pub fn fork_from_snapshot(&self, id: SnapshotId) -> Result<Session<B>> {
        self.check_idle()?;
        let snapshot = self
            .snapshots
            .get(&id)
            .ok_or(ExecutorError::InvalidArgument("unknown session snapshot"))?;
        self.fork_state(snapshot)
    }

    fn fork_state(&self, source: &State<B>) -> Result<Self> {
        let saved = source.checkpoint(&self.graph, Transfer::Save)?;
        let state = saved.checkpoint(&self.graph, Transfer::Restore)?;
        Ok(Self {
            graph: Rc::clone(&self.graph),
            domain: self.domain.clone(),
            views: Views::stepped_only(),
            limits: self.limits,
            state,
            pending: None,
            snapshots: HashMap::new(),
            stepped: true,
        })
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
