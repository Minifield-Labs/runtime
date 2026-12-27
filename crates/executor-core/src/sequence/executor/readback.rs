//! Bounded logit and choice readback tasks.

use super::{
    CompletionPoll, ExecutorError, InferenceCompletion, InferenceOps, ModelContext, Rc, Result,
    SequencePrefix, Tensor, TokenId, TokenIds, append_tokens,
    prefix_task::{CopyState, Submission},
    shape,
};

/// Nonblocking host-visible final logits. The prefix remains retained until readback is terminal.
pub struct LogitsTask<B: InferenceOps> {
    context: Rc<ModelContext<B>>,
    projected: Option<Tensor<B>>,
    prefix: Option<SequencePrefix<B>>,
    readback: Option<B::Readback>,
    terminal: bool,
}

impl<B: InferenceOps> LogitsTask<B> {
    pub(super) fn new(context: Rc<ModelContext<B>>, prefix: SequencePrefix<B>) -> Self {
        Self {
            context,
            prefix: Some(prefix),
            projected: None,
            readback: None,
            terminal: false,
        }
    }
    fn finish(&mut self, result: Result<Vec<f32>>) -> CompletionPoll<Vec<f32>> {
        self.prefix = None;
        self.projected = None;
        self.readback = None;
        self.terminal = true;
        CompletionPoll::Ready(result)
    }
}

impl<B: InferenceOps> InferenceCompletion for LogitsTask<B> {
    type Output = Vec<f32>;
    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        if self.terminal {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        }
        if self.readback.is_none() {
            let Some(prefix) = self.prefix.as_ref() else {
                return self.finish(Err(ExecutorError::CompletionConsumed));
            };
            if let Err(error) = self.context.validate_prefix(prefix) {
                return self.finish(Err(error));
            }
            let readback =
                match self
                    .context
                    .read_scores(prefix, None, &mut self.projected, &mut None)
                {
                    Ok(readback) => readback,
                    Err(error) => return self.finish(Err(error)),
                };
            self.readback = Some(readback);
            return CompletionPoll::Pending;
        }
        let Some(readback) = self.readback.as_mut() else {
            return self.finish(Err(ExecutorError::CompletionConsumed));
        };
        match readback.poll_step() {
            CompletionPoll::Pending => CompletionPoll::Pending,
            CompletionPoll::Ready(Err(error)) => self.finish(Err(error)),
            CompletionPoll::Ready(Ok(values)) if values.iter().all(|value| value.is_finite()) => {
                let Some(prefix) = self.prefix.as_ref() else {
                    return self.finish(Err(ExecutorError::CompletionConsumed));
                };
                if let Err(error) = self.context.validate_prefix(prefix) {
                    return self.finish(Err(error));
                }
                if values.len() != self.context.weights.output_width() as usize {
                    return self.finish(Err(ExecutorError::BackendFailure(
                        "score readback width differs from head",
                    )));
                }
                self.finish(Ok(values))
            }
            CompletionPoll::Ready(Ok(_)) => self.finish(Err(ExecutorError::BackendFailure(
                "final sequence logits contain a non-finite value",
            ))),
        }
    }
    fn cancel(&mut self) -> Result<()> {
        if self.terminal {
            return Err(ExecutorError::CompletionConsumed);
        }
        if let Some(readback) = self.readback.as_mut() {
            readback.cancel()?;
        }
        self.prefix = None;
        self.projected = None;
        self.readback = None;
        self.terminal = true;
        Ok(())
    }
}

/// Nonblocking host readback of caller-selected logits columns. The prefix
/// and the `[1, K]` gathered buffer stay retained until the readback is
/// terminal, so only K f32 values ever cross to the host.
pub struct ChoiceLogitsTask<B: InferenceOps> {
    context: Rc<ModelContext<B>>,
    projected: Option<Tensor<B>>,
    prefix: Option<SequencePrefix<B>>,
    gathered: Option<Tensor<B>>,
    readback: Option<B::Readback>,
    terminal: bool,
}

impl<B: InferenceOps> ChoiceLogitsTask<B> {
    pub(super) fn new(
        context: Rc<ModelContext<B>>,
        prefix: SequencePrefix<B>,
        gathered: Tensor<B>,
        projected: Option<Tensor<B>>,
        readback: B::Readback,
    ) -> Self {
        Self {
            context,
            prefix: Some(prefix),
            projected,
            gathered: Some(gathered),
            readback: Some(readback),
            terminal: false,
        }
    }
    fn finish(&mut self, result: Result<Vec<f32>>) -> CompletionPoll<Vec<f32>> {
        self.prefix = None;
        self.projected = None;
        drop(self.gathered.take());
        self.readback = None;
        self.terminal = true;
        CompletionPoll::Ready(result)
    }
}

impl<B: InferenceOps> InferenceCompletion for ChoiceLogitsTask<B> {
    type Output = Vec<f32>;
    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        if self.terminal {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        }
        let Some(readback) = self.readback.as_mut() else {
            return self.finish(Err(ExecutorError::CompletionConsumed));
        };
        match readback.poll_step() {
            CompletionPoll::Pending => CompletionPoll::Pending,
            CompletionPoll::Ready(Err(error)) => self.finish(Err(error)),
            CompletionPoll::Ready(Ok(values)) if values.iter().all(|value| value.is_finite()) => {
                let Some(prefix) = self.prefix.as_ref() else {
                    return self.finish(Err(ExecutorError::CompletionConsumed));
                };
                if let Err(error) = self.context.validate_prefix(prefix) {
                    return self.finish(Err(error));
                }
                if self
                    .gathered
                    .as_ref()
                    .is_none_or(|output| output.shape.dim(1) != Ok(values.len() as u64))
                {
                    return self.finish(Err(ExecutorError::BackendFailure(
                        "choice readback returned the wrong value count",
                    )));
                }
                self.finish(Ok(values))
            }
            CompletionPoll::Ready(Ok(_)) => self.finish(Err(ExecutorError::BackendFailure(
                "selected sequence logits contain a non-finite value",
            ))),
        }
    }
    fn cancel(&mut self) -> Result<()> {
        if self.terminal {
            return Err(ExecutorError::CompletionConsumed);
        }
        if let Some(readback) = self.readback.as_mut() {
            readback.cancel()?;
        }
        self.prefix = None;
        self.projected = None;
        drop(self.gathered.take());
        self.readback = None;
        self.terminal = true;
        Ok(())
    }
}

/// Nonblocking one-pass prefill plus caller-selected logits readback.
///
/// The whole prompt runs as one `[T, ...]` model pass over freshly staged
/// prefix storage; only the selected columns of its final `[1, V]` logits row
/// are gathered into `[1, K]` and read back. The staged storage, gathered
/// buffer, and scratch stay retained until the readback is terminal, so only
/// K f32 values ever cross to the host. No prefix is published and no greedy
/// sample is computed.
pub struct PrefillChoiceTask<B: InferenceOps> {
    // Fields drop in declaration order. Free the pending readback slot before
    // submission abandonment requests its retirement fence.
    readback: Option<B::Readback>,
    submission: Submission<B>,
    expected: usize,
}

impl<B: InferenceOps> PrefillChoiceTask<B> {
    pub(super) fn record(
        context: Rc<ModelContext<B>>,
        source: Option<SequencePrefix<B>>,
        tokens: &[TokenId],
        selectors: &[TokenId],
    ) -> Result<Self> {
        let count = u64::try_from(selectors.len())
            .map_err(|_| ExecutorError::Overflow("choice token count exceeds u64"))?;
        let extent = shape(1, count)?;
        let mut task = Submission::new(context, source);
        task.scratch.discard_cache = true;
        // Duplicate selectors can make the output wider than the vocabulary.
        // Reserve against both per-buffer and aggregate limits before recording.
        let gathered = task
            .scratch
            .reserve_output(&mut *task.context.borrow_backend()?, extent)?;
        let recorded = (|| -> Result<B::Readback> {
            task.prepare(CopyState::Cache, tokens.len() as u64)?;
            task.recording();
            let mut backend = task.context.borrow_backend()?;
            let state = task
                .staged
                .as_mut()
                .ok_or(ExecutorError::CompletionConsumed)?;
            append_tokens(
                &task.context,
                &mut *backend,
                state,
                tokens,
                TokenIds::Host(tokens),
                super::bitplane::TokenOutput::Scores,
                &mut task.scratch,
            )?;
            let logits = state
                .next_logits
                .as_ref()
                .ok_or(ExecutorError::BackendFailure(
                    "choice pass produced no logits boundary",
                ))?;
            let output = task.scratch.output_mut(gathered)?;
            backend.gather_columns(output, &logits.buffer, selectors)?;
            backend.read_f32_async(output)
        })();
        match recorded {
            Ok(readback) => Ok(Self {
                readback: Some(readback),
                submission: task,
                expected: selectors.len(),
            }),
            Err(error) => {
                task.quarantine_recording();
                Err(error)
            }
        }
    }
}

impl<B: InferenceOps> InferenceCompletion for PrefillChoiceTask<B> {
    type Output = Vec<f32>;

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        let Some(readback) = self.readback.as_mut() else {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        };
        let CompletionPoll::Ready(result) = readback.poll_step() else {
            return CompletionPoll::Pending;
        };
        self.readback = None;
        // The terminal readback confirms all preceding work. Until then the
        // submission is recording, so abandonment fences every input and slot.
        self.submission.choice_completed();
        let result = result.and_then(|values| {
            self.submission.context.validate_backend()?;
            if values.len() != self.expected {
                return Err(ExecutorError::BackendFailure(
                    "choice readback returned the wrong value count",
                ));
            }
            if !values.iter().all(|value| value.is_finite()) {
                return Err(ExecutorError::BackendFailure(
                    "selected sequence logits contain a non-finite value",
                ));
            }
            Ok(values)
        });
        self.submission.finish(result)
    }

    fn cancel(&mut self) -> Result<()> {
        let readback = self
            .readback
            .as_mut()
            .ok_or(ExecutorError::CompletionConsumed)?;
        readback.cancel()?;
        self.readback = None;
        self.submission.cancel()
    }
}

/// A single-pass choice tail borrows the immutable base until readback completes.
/// No changed attention pages, token history or greedy sample are published.
pub struct AppendChoiceTask<B: InferenceOps>(pub(super) PrefillChoiceTask<B>);

impl<B: InferenceOps> InferenceCompletion for AppendChoiceTask<B> {
    type Output = Vec<f32>;

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        self.0.poll_step()
    }

    fn cancel(&mut self) -> Result<()> {
        self.0.cancel()
    }
}
