//! One causal transaction over two independent local submissions. Only a
//! confirmed, contiguous residual and its logical coordinates cross the cut.

use super::{
    StageWeights,
    placement::{Admission, StagePlan},
};
use crate::sequence::{
    ForwardTask, InferenceWork, SequenceModelConfig, SequenceOutput, SequencePrefix,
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

    // The endpoint holds one permit across all submissions. On the continuation
    // reserve cumulative new pages beyond the private tails in the step bound.
    pub(crate) fn reserve_endpoint(&self, private_growth: u64) -> Result<Option<StagePermit>> {
        self.reserve_for(Admission::Operation { private_growth })
    }

    fn reserve_for(&self, admission: Admission) -> Result<Option<StagePermit>> {
        self.validate()?;
        let permit = StagePermit::acquire(self.stages[0].lease(), self.stages[1].lease());
        if permit.is_some() {
            self.plan().admit(self.backends(), admission)?;
        }
        Ok(permit)
    }

    pub(crate) fn admit(&self) -> Result<()> {
        self.reserve_endpoint(0)?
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
        let rows = ids.len() as u64;
        self.begin(prefix, rows, output, |entry| {
            self.stages[0].forward_tokens(entry, ids)
        })
    }

    pub(crate) fn forward_embeddings(
        &self,
        prefix: Option<&PairedPrefix<B>>,
        values: Vec<f32>,
        output: SequenceOutput,
    ) -> Result<PairedForward<B>> {
        let rows = values.len() / self.placement.config.hidden_size as usize;
        self.begin(prefix, rows as u64, output, |entry| {
            self.stages[0].forward_embeddings(entry, values)
        })
    }

    fn begin(
        &self,
        prefix: Option<&PairedPrefix<B>>,
        rows: u64,
        output: SequenceOutput,
        entry: impl FnOnce(Option<&SequencePrefix<B>>) -> Result<ForwardTask<B>>,
    ) -> Result<PairedForward<B>> {
        let start = prefix.map_or(0, PairedPrefix::position);
        let end = start.checked_add(rows).ok_or(ExecutorError::Overflow(
            "sequence stage position overflows u64",
        ))?;
        if rows > self.plan().max_step_rows || end > self.session_info().4 {
            return Err(ExecutorError::ResourceLimit(
                "sequence span exceeds placement",
            ));
        }
        let terminal = prefix.map(|state| &state.terminal);
        self.stages[1].validate_span(terminal, start, rows, output)?;
        let task = entry(prefix.map(|state| &state.entry))?;
        let quantum = Quantum {
            selection: None,
            task,
            boundary: Some(Boundary::Entry(terminal.cloned())),
            rows,
            end,
            output,
            sequence: Self {
                stages: Rc::clone(&self.stages),
                placement: Rc::clone(&self.placement),
            },
            waiting: false,
            permit: None,
        };
        Ok(PairedForward {
            quantum: Some(quantum),
            marked: None,
        })
    }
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
}

// Keep only the inactive lane's prefix here. The active lane's submission
// owns its source and candidate through retirement.
enum Boundary<B: InferenceOps> {
    Entry(Option<SequencePrefix<B>>),
    Terminal(SequencePrefix<B>),
}

struct Quantum<B: InferenceOps> {
    task: ForwardTask<B>,
    boundary: Option<Boundary<B>>,
    selection: Option<Box<[u32]>>,
    rows: u64,
    end: u64,
    output: SequenceOutput,
    sequence: PairedSequence<B>,
    // An unpolled quantum has no permit but is still runnable.
    waiting: bool,
    // Drop the local submission first. Its retirement queue owns and charges
    // any unconfirmed work before another request can acquire the allowance.
    permit: Option<StagePermit>,
}

impl<B: InferenceOps> Quantum<B> {
    fn advance(&mut self) -> Result<Option<PairedOutput<B>>> {
        let pair = &self.sequence;
        if self.permit.is_some() {
            pair.validate()?;
        } else {
            let capture_bytes = self.selection.as_ref().map_or(0, |indices| {
                // At most max_step_rows (u16), each row has u32 width.
                indices.len() as u64 * u64::from(pair.placement.config.hidden_size) * 4
            });
            self.permit = pair.reserve_for(Admission::Root { capture_bytes })?;
            self.waiting = self.permit.is_none();
            if self.waiting {
                return Ok(None);
            }
        }
        let result = match self.task.poll_step() {
            CompletionPoll::Pending => return Ok(None),
            CompletionPoll::Ready(result) => result?,
        };
        let prefix = result.prefix.ok_or(DISCONTINUITY)?;
        if prefix.logical_length() != self.end {
            return Err(DISCONTINUITY);
        }
        match self
            .boundary
            .take()
            .ok_or(ExecutorError::CompletionConsumed)?
        {
            Boundary::Entry(terminal) => {
                // Local completion has checked routing and every F32 value.
                // Move the entire readback into the other lane's private task.
                pair.stages[0].validate_prefix(&prefix)?;
                self.task = pair.stages[1].resume(
                    terminal.as_ref(),
                    self.end - self.rows,
                    self.rows,
                    result.hidden,
                    self.output,
                )?;
                if let Some(indices) = self.selection.take() {
                    self.task.select_hidden(indices.into_vec());
                }
                self.boundary = Some(Boundary::Terminal(prefix));
                Ok(None)
            }
            Boundary::Terminal(entry) => {
                let prefix = PairedPrefix {
                    entry,
                    terminal: prefix,
                };
                pair.validate_prefix(&prefix)?;
                Ok(Some(PairedOutput {
                    prefix,
                    hidden: result.hidden,
                    scores: result.scores,
                }))
            }
        }
    }
}

impl<B: InferenceOps> InferenceCompletion for PairedForward<B> {
    type Output = PairedOutput<B>;

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        let Some(quantum) = self.quantum.as_mut() else {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        };
        let result = match quantum.advance() {
            Ok(None) => return CompletionPoll::Pending,
            Ok(Some(output)) => {
                self.marked = quantum.task.take_marked();
                Ok(output)
            }
            Err(error) => Err(error),
        };
        self.quantum = None;
        CompletionPoll::Ready(result)
    }

    fn cancel(&mut self) -> Result<()> {
        let mut quantum = self
            .quantum
            .take()
            .ok_or(ExecutorError::CompletionConsumed)?;
        quantum.task.cancel()
    }
}
