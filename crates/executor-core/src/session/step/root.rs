//! Adapt local and joint completions to the same prefill and emission boundaries.

use super::{Graph, Group, Input, RootOutput, RootPrefix, SequenceOutput, UNAVAILABLE, poll_once};
use crate::{
    ForwardTask,
    sequence::stage::continuation::{PairedForward, PairedSequence},
    session::media::Tensor,
};
use minifield_engine_api::{
    CompletionPoll, EncoderOps, ExecutorError, InferenceCompletion, Result,
};

const EXPECTED_PAIR: ExecutorError = ExecutorError::InvalidArgument("expected paired prefix");

pub(super) enum RootForward<B: EncoderOps> {
    Single(ForwardTask<B>),
    Paired(PairedForward<B>),
}

impl<B: EncoderOps> RootForward<B> {
    pub(super) fn prefill(root: &PairedSequence<B>, prefix: Option<RootPrefix<B>>) -> Result<Self> {
        let prefix = match prefix {
            Some(RootPrefix::Paired(prefix)) => Some(prefix),
            Some(RootPrefix::Single(_)) => return Err(EXPECTED_PAIR),
            None => None,
        };
        Ok(Self::Paired(root.prefill(prefix)))
    }

    pub(super) fn begin(
        graph: &Graph<B>,
        prefix: Option<&RootPrefix<B>>,
        input: Input,
        output: SequenceOutput,
    ) -> Result<Self> {
        if let Some(root) = graph.paired() {
            let prefix = match prefix {
                Some(RootPrefix::Paired(prefix)) => Some(prefix),
                Some(RootPrefix::Single(_)) => return Err(EXPECTED_PAIR),
                None => None,
            };
            return Ok(Self::Paired(match input {
                Input::Tokens(ids) => root.forward_tokens(prefix, ids, output)?,
                Input::Embeddings(rows) => root.forward_embeddings(prefix, rows, output)?,
            }));
        }
        let root = graph.root().ok_or(UNAVAILABLE)?;
        let prefix = prefix.map(RootPrefix::single).transpose()?;
        Ok(Self::Single(match input {
            Input::Tokens(ids) => root.forward_tokens(prefix, ids, output)?,
            Input::Embeddings(rows) => root.forward_embeddings(prefix, rows, output)?,
        }))
    }

    pub(super) fn begin_marked(
        graph: &Graph<B>,
        prefix: Option<&RootPrefix<B>>,
        ids: Vec<u32>,
        indices: Vec<u32>,
    ) -> Result<Self> {
        if indices
            .last()
            .is_none_or(|&last| last as usize >= ids.len())
            || indices.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(ExecutorError::InvalidArgument(
                "expected increasing hidden indices within the token span",
            ));
        }
        let mut task = Self::begin(
            graph,
            prefix,
            Input::Tokens(ids),
            SequenceOutput::ScoresAndHidden,
        )?;
        match &mut task {
            Self::Single(task) => task.select_hidden(indices),
            Self::Paired(task) => task.select_hidden(indices)?,
        }
        Ok(task)
    }

    pub(super) fn take_marked(&mut self) -> Result<Tensor<B>> {
        match self {
            Self::Single(task) => task.take_marked(),
            Self::Paired(task) => task.take_marked(),
        }
        .ok_or(ExecutorError::CompletionConsumed)
    }

    pub(super) fn poll(&mut self) -> Result<Option<RootOutput<B>>> {
        self.poll_with(|| Err(UNAVAILABLE))
    }

    pub(super) fn poll_with(
        &mut self,
        next: impl FnOnce() -> Result<Group>,
    ) -> Result<Option<RootOutput<B>>> {
        match self {
            Self::Single(task) => Ok(poll_once(task)?.map(Into::into)),
            Self::Paired(task) => match task.poll_with(next) {
                CompletionPoll::Pending => Ok(None),
                CompletionPoll::Ready(result) => result.map(|output| {
                    Some(RootOutput {
                        prefix: Some(RootPrefix::Paired(output.prefix)),
                        hidden: output.hidden,
                        scores: output.scores,
                    })
                }),
            },
        }
    }

    pub(super) fn cancel(&mut self) -> Result<()> {
        match self {
            Self::Single(task) => task.cancel(),
            Self::Paired(task) => task.cancel(),
        }
    }
}
