//! Marked root rows stay private until the entire append has succeeded. A
//! separate operation consumes the queue without changing the root cursor.

use super::{
    Admission, CAPACITY, Endpoint, GenerateParams, Graph, Input, Job, PARAMETERS, RootForward,
    RootPrefix, SequenceOutput, SessionStep, Source, State, UNAVAILABLE, checked_end, generated,
    samples, take,
};
use crate::{
    codec::synthesis::{Mark, SynthesisTask},
    sequence::executor::PAGE_ROWS,
    session::{Sampling, Session, state::Marks},
};
use minifield_engine_api::{EncoderOps, ExecutorError, Result};
use std::{rc::Rc, vec::IntoIter};

impl<B: EncoderOps> Session<B> {
    /// Bound the number of mono `i16` samples in the next conditioned PCM
    /// result using the committed turn and the requested draw limit. Pass
    /// zero for a drain. This checks the model's draw cap, not whether the
    /// pending selections, seed or finish flag form a valid generation request.
    pub fn conditioned_pcm_limit(&self, max_steps: u32) -> Result<usize> {
        if self.pending.is_some() {
            return Err(ExecutorError::InvalidArgument("session is busy"));
        }
        self.graph
            .synthesis
            .as_ref()
            .ok_or(UNAVAILABLE)?
            .pcm_limit(self.state.turn.as_deref(), max_steps)
    }
}

pub(super) struct Selection<B: EncoderOps> {
    tokens: IntoIter<u32>,
    indices: IntoIter<u32>,
    offset: usize,
    selected: Vec<u32>,
    staged: Marks<B>,
}

impl<B: EncoderOps> Selection<B> {
    pub(super) fn admit(
        graph: &Graph<B>,
        state: &State<B>,
        tokens: Vec<u32>,
        indices: Vec<u32>,
    ) -> Result<Source<B>> {
        let synthesis = graph.synthesis.as_ref().ok_or(UNAVAILABLE)?;
        if indices.is_empty() {
            return Ok(Source::Tokens(tokens.into_iter()));
        }
        // Every unit also needs a start row, even without a final text row.
        let limit = synthesis.sequence().limits().max_logical_tokens;
        let used = state.turn.as_ref().map_or(0, |turn| turn.position());
        let rows = checked_end(
            state.marks.as_ref().map_or(0, |marks| marks.rows),
            indices.len() as u64,
            limit.saturating_sub(used).saturating_sub(1),
        )?;
        let vocab = synthesis.plan().conditioning.text_vocab_size;
        if !indices.is_sorted_by(|a, b| a < b) {
            return Err(ExecutorError::InvalidArgument(
                "conditioning indices must be strictly increasing",
            ));
        }
        for &index in &indices {
            let id = tokens
                .get(index as usize)
                .ok_or(ExecutorError::OutOfBounds(
                    "conditioning index outside token input",
                ))?;
            if *id >= vocab {
                return Err(ExecutorError::OutOfBounds(
                    "selected token outside conditioning table",
                ));
            }
        }
        Ok(Source::Marked(Box::new(Self {
            tokens: tokens.into_iter(),
            indices: indices.into_iter(),
            offset: 0,
            selected: Vec::new(),
            staged: Marks {
                rows,
                groups: Vec::new(),
            },
        })))
    }

    pub(super) fn remaining(&self) -> usize {
        self.tokens.len()
    }

    pub(super) fn issue(
        &mut self,
        graph: &Graph<B>,
        prefix: Option<&RootPrefix<B>>,
        bound: usize,
        output: SequenceOutput,
    ) -> Result<RootForward<B>> {
        let tokens = take(&mut self.tokens, bound);
        let start = self.offset;
        self.offset += tokens.len();
        let count = self
            .indices
            .as_slice()
            .partition_point(|&index| (index as usize) < self.offset);
        if count == 0 {
            return RootForward::begin(graph, prefix, Input::Tokens(tokens), output);
        }
        let mut indices = take(&mut self.indices, count);
        self.selected
            .try_reserve_exact(count)
            .map_err(|_| CAPACITY)?;
        for index in &mut indices {
            let local = *index as usize - start;
            self.selected.push(tokens[local]);
            *index = u32::try_from(local).map_err(|_| CAPACITY)?;
        }
        RootForward::begin_marked(graph, prefix, tokens, indices)
    }

    pub(super) fn capture(&mut self, task: &mut RootForward<B>) -> Result<()> {
        if !self.selected.is_empty() {
            self.staged.groups.try_reserve(1).map_err(|_| CAPACITY)?;
            self.staged.groups.push(Rc::new(Mark {
                ids: std::mem::take(&mut self.selected),
                rows: task.take_marked()?,
            }));
        }
        Ok(())
    }

    pub(super) fn commit(&mut self, state: &mut State<B>) -> Result<()> {
        let groups = &mut self.staged.groups;
        if let Some(prior) = &mut state.marks {
            let marks = Rc::make_mut(prior);
            marks
                .groups
                .try_reserve(groups.len())
                .map_err(|_| CAPACITY)?;
            marks.groups.append(groups);
            marks.rows = self.staged.rows;
        } else {
            state.marks = Some(Rc::new(Marks {
                rows: self.staged.rows,
                groups: std::mem::take(groups),
            }));
        }
        Ok(())
    }
}

// The fixed append allowance covers the active tail and its displaced copy.
// Every earlier page touched by this unit can remain private until publication.
fn private_growth(
    position: u64,
    selected: u64,
    max_steps: u32,
    finish: bool,
    depth: u64,
    kv: u64,
) -> Result<u64> {
    const OVERFLOW: ExecutorError = ExecutorError::Overflow("synthesis private cache growth");
    if max_steps == 0 {
        return Ok(0);
    }
    // One start row replaces the final draw, which is never fed back.
    let span = (position % PAGE_ROWS)
        .checked_add(selected)
        .and_then(|n| n.checked_add(u64::from(max_steps) + u64::from(finish)))
        .ok_or(OVERFLOW)?;
    let pages = span.div_ceil(PAGE_ROWS) - 1;
    pages
        .checked_mul(PAGE_ROWS)
        .and_then(|rows| rows.checked_mul(depth))
        .and_then(|rows| rows.checked_mul(kv))
        .and_then(|elements| elements.checked_mul(2 * size_of::<f32>() as u64))
        .ok_or(OVERFLOW)
}

pub(super) fn admit<B: EncoderOps>(
    graph: &Graph<B>,
    state: &State<B>,
    request: GenerateParams,
    min_steps: u32,
) -> Result<Job<B>> {
    let synthesis = graph.synthesis.as_ref().ok_or(UNAVAILABLE)?;
    let seed = request.sampling.seed.ok_or(PARAMETERS)?;
    let sampling = Sampling {
        seed: Some(seed),
        ..Sampling::default()
    };
    if !request.advance || request.sampling != sampling {
        return Err(PARAMETERS);
    }
    let max_steps = u32::try_from(request.max_steps.ok_or(PARAMETERS)?).map_err(|_| PARAMETERS)?;
    let marks = state
        .marks
        .as_ref()
        .map_or_else(Vec::new, |marks| marks.groups.clone());
    let task = synthesis.begin(
        state.turn.clone(),
        marks,
        max_steps,
        min_steps,
        seed,
        request.finish,
    )?;
    let growth = if graph.paired().is_some() {
        let config = synthesis.sequence().config();
        private_growth(
            state.turn.as_ref().map_or(0, |turn| turn.position()),
            state.marks.as_ref().map_or(0, |marks| marks.rows),
            max_steps,
            request.finish,
            config.layers.len() as u64,
            u64::from(config.head_dim) * u64::from(config.key_value_heads),
        )?
    } else {
        0
    };
    let admission = Admission::Operation {
        private_growth: growth,
    };
    Ok(Job::Conditioned(Box::new(Endpoint::new(task, admission))))
}

pub(super) fn step<B: EncoderOps>(
    graph: &Graph<B>,
    state: &mut State<B>,
    task: &mut Endpoint<SynthesisTask<B>>,
) -> Result<Option<SessionStep>> {
    let Some((turn, pcm)) = task.poll(graph)? else {
        return Ok(None);
    };
    let rate = graph.capabilities().sample_rate.ok_or(UNAVAILABLE)?;
    state.marks = None;
    state.turn = turn;
    Ok(Some(generated(samples(pcm, rate), true)))
}

#[test]
fn paired_synthesis_reserves_private_pages_across_a_unit() -> Result<()> {
    let growth =
        |start, selected, steps, finish| private_growth(start, selected, steps, finish, 3, 8);
    let page = PAGE_ROWS * 3 * 2 * 8 * 4;
    assert_eq!(growth(0, PAGE_ROWS - 2, 2, false)?, 0);
    assert_eq!(growth(0, PAGE_ROWS - 2, 2, true)?, page);
    assert_eq!(growth(PAGE_ROWS - 1, PAGE_ROWS * 2, 2, false)?, 3 * page);
    assert_eq!(growth(PAGE_ROWS - 1, 0, 0, true)?, 0);
    Ok(())
}
