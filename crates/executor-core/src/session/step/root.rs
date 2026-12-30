//! Adapt local and joint completions to the same prefill and emission boundaries.

use super::{Graph, RootOutput, RootPrefix, SequenceOutput, UNAVAILABLE, poll_once};
use crate::{ForwardTask, sequence::stage::continuation::PairedForward};
use minifield_engine_api::{EncoderOps, ExecutorError, InferenceCompletion, Result};

pub(super) enum Input {
    Tokens(Vec<u32>),
    Embeddings(Vec<f32>),
}

pub(super) enum RootForward<B: EncoderOps> {
    Single(ForwardTask<B>),
    Paired(PairedForward<B>),
}

impl<B: EncoderOps> RootForward<B> {
    pub(super) fn begin(
        graph: &Graph<B>,
        prefix: Option<&RootPrefix<B>>,
        input: Input,
        output: SequenceOutput,
    ) -> Result<Self> {
        if let Some(root) = graph.paired() {
            let prefix = match prefix {
                Some(RootPrefix::Paired(prefix)) => Some(prefix),
                Some(RootPrefix::Single(_)) => {
                    return Err(ExecutorError::InvalidArgument("expected paired prefix"));
                }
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

    pub(super) fn poll(&mut self) -> Result<Option<RootOutput<B>>> {
        match self {
            Self::Single(task) => Ok(poll_once(task)?.map(Into::into)),
            Self::Paired(task) => Ok(poll_once(task)?.map(|output| RootOutput {
                prefix: Some(RootPrefix::Paired(output.prefix)),
                hidden: output.hidden,
                scores: output.scores,
            })),
        }
    }

    pub(super) fn cancel(&mut self) -> Result<()> {
        match self {
            Self::Single(task) => task.cancel(),
            Self::Paired(task) => task.cancel(),
        }
    }
}
