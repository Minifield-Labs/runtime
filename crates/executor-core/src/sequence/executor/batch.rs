//! One cooperative flight, one fence and one reader for independent causal appends.

use super::{
    CompletionPoll, ExecutorError, ForwardOutput, InferenceCompletion, InferenceOps, ModelContext,
    PrefixStorage, Rc, RectCopy2d, Result, SequenceExecutor, SequencePrefix, Shape,
    bitplane::ScoreBoundary,
    execution::{Input, LAYERS_PER_STEP, LayerCursor, Recorder},
    prefix_task::{Boundary, CopyState, INVALID_SAMPLE, Submission},
    sample_epilogue,
    scratch::compute,
    shape,
    storage::overwrite_cache,
};
use crate::sequence::{weights::Branches, work::Pass};
use minifield_engine_api::{DecodeBatchOps, VerificationStatus};

#[cfg(test)]
#[path = "tests/decode_faults.rs"]
mod faults;

pub const MAX_DECODE_BATCH: usize = 4;

/// Exactly one new logical position.
#[derive(Debug)]
pub enum BatchInput {
    Token(u32),
    Embedding(Vec<f32>),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BatchReadout {
    Hidden,
    Logits,
    LogitsAndHidden,
    /// Retain scores on the device and return the greedy ID via the prefix.
    GreedyToken,
}

impl BatchReadout {
    fn hidden(self) -> bool {
        matches!(self, Self::Hidden | Self::LogitsAndHidden)
    }
}

pub struct BatchSlot<'a, B: InferenceOps> {
    pub executor: &'a SequenceExecutor<B>,
    pub prefix: Option<&'a SequencePrefix<B>>,
    pub input: BatchInput,
    pub readout: BatchReadout,
}

impl<B: InferenceOps> SequenceExecutor<B> {
    #[must_use]
    pub fn shares_decode_model(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.context.model, &other.context.model)
    }

    /// Shared multi-row recordings, across all limited views of this model.
    #[must_use]
    pub fn decode_batches(&self) -> u64 {
        self.context.decode_batches.get()
    }
}

impl<B: InferenceOps> BatchSlot<'_, B> {
    fn validate(&self) -> Result<()> {
        self.executor.validate_live()?;
        let context = &self.executor.context;
        if let Some(prefix) = self.prefix {
            context.validate_prefix(prefix)?;
        } else if matches!(context.weights.branches, Branches::Cross { .. }) {
            return Err(ExecutorError::InvalidArgument("missing source memory"));
        }
        let base = self.prefix.map_or(0, SequencePrefix::logical_length);
        context.checked_length(base, 1)?;
        context.validate_rows(1, Some(base), true)?;
        match &self.input {
            BatchInput::Token(id) if *id >= context.config().vocab_size => {
                return Err(ExecutorError::OutOfBounds("token ID exceeds vocabulary"));
            }
            BatchInput::Embedding(values) => {
                if values.len() != context.config().hidden_size as usize {
                    return Err(ExecutorError::InvalidShape("expected one hidden row"));
                }
                if values.iter().any(|value| !value.is_finite()) {
                    return Err(ExecutorError::InvalidArgument("non-finite embedding"));
                }
            }
            BatchInput::Token(_) => {}
        }
        if self.readout == BatchReadout::GreedyToken {
            context.require_generation()?;
        } else if self.readout != BatchReadout::Hidden && context.weights.output_width() == 0 {
            return Err(ExecutorError::InvalidArgument(
                "component has no output head",
            ));
        }
        Ok(())
    }
}

pub(super) struct Row<B: InferenceOps> {
    original: usize,
    context: Rc<ModelContext<B>>,
    prefix: Option<SequencePrefix<B>>,
    pub(super) input: BatchInput,
    readout: BatchReadout,
    hidden: Vec<f32>,
    scores: Vec<f32>,
}

impl<B: InferenceOps> Row<B> {
    fn reserve(&self, member: &mut Submission<B>) -> Result<()> {
        member.reserve(CopyState::Cache, 1)?;
        let state = staged(member)?;
        if matches!(self.input, BatchInput::Token(_)) {
            state.reserve_tokens(1)?;
        }
        let context = &self.context;
        let mut backend = context.borrow_backend()?;
        if self.readout != BatchReadout::Hidden {
            state
                .next_logits
                .logits_mut(&mut *backend, u64::from(context.weights.output_width()))?;
            if context.weights.classes().is_none() {
                state.sampled = Some(overwrite_cache(&mut *backend, Shape::new(&[1])?)?);
            }
        } else if context.weights.classes().is_none() && context.config().vocab_size != 0 {
            state
                .next_logits
                .deferred_mut(&mut *backend, u64::from(context.config().hidden_size))?;
        }
        Ok(())
    }

    fn finish(
        &self,
        state: &mut PrefixStorage<B>,
        backend: &mut B,
        normalized: &B::Buffer,
        i: usize,
    ) -> Result<()> {
        let context = &self.context;
        if state.sampled.is_some() {
            sample_epilogue(backend, state, None)?;
        } else if matches!(state.next_logits, ScoreBoundary::Deferred(_)) {
            let width = u64::from(context.config().hidden_size);
            let target = state.next_logits.deferred_mut(backend, width)?;
            backend.copy_rect_2d(
                &mut target.buffer,
                normalized,
                RectCopy2d::new(i as u64, 0, 0, 0, 1, width),
            )?;
        }
        match self.input {
            BatchInput::Token(id) => state.tokens_mut()?.push(id),
            BatchInput::Embedding(_) => state.continuous = true,
        }
        state.length = context.checked_length(state.length, 1)?;
        Ok(())
    }
}

fn staged<B: InferenceOps>(member: &mut Submission<B>) -> Result<&mut PrefixStorage<B>> {
    member
        .staged
        .as_mut()
        .ok_or(ExecutorError::CompletionConsumed)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Field {
    Hidden,
    Scores,
    Sample,
}

struct Read {
    field: Field,
    rows: Vec<usize>,
    matrix: Option<usize>,
    width: usize,
}

impl Read {
    fn elements(&self) -> usize {
        self.width * self.rows.len()
    }
}

/// Owns all rows until the last confirmed readback. Construction captures the
/// qualified recorder so a session ticket only needs the ordinary backend bound.
pub struct DecodeBatch<B: InferenceOps> {
    lead: Submission<B>,
    rows: Vec<Row<B>>,
    waiting: Vec<Vec<Row<B>>>,
    results: Vec<Option<Result<ForwardOutput<B>>>>,
    status: VerificationStatus,
    cursor: Option<LayerCursor>,
    record: fn(&mut Self) -> Result<()>,
    reads: Vec<Read>,
    retry: Option<ExecutorError>,
    #[cfg(test)]
    reject_cache_copy: bool,
    #[cfg(test)]
    pause_reader: Option<()>,
    complete: bool,
    terminal: bool,
}

impl<B: DecodeBatchOps> DecodeBatch<B> {
    pub fn start(slots: Vec<BatchSlot<'_, B>>) -> Result<Self> {
        if !(2..=MAX_DECODE_BATCH).contains(&slots.len()) {
            return Err(ExecutorError::InvalidArgument(
                "expected two to four decode slots",
            ));
        }
        let first = slots[0].executor;
        if !slots.iter().all(|s| first.shares_decode_model(s.executor)) {
            return Err(ExecutorError::InvalidArgument(
                "decode slots require one loaded model",
            ));
        }
        if first.context.weights.branches == Branches::Append {
            return Err(ExecutorError::Unsupported(
                "full-block attention cannot batch causal decode rows",
            ));
        }
        if first.is_composed() {
            return Err(ExecutorError::Unsupported(
                "composed blocks require independent eager appends",
            ));
        }
        let mut rows = Vec::with_capacity(slots.len());
        let mut results = Vec::with_capacity(slots.len());
        for (original, slot) in slots.into_iter().enumerate() {
            if let Err(error) = slot.validate() {
                results.push(Some(Err(error)));
                continue;
            }
            results.push(None);
            rows.push(Row {
                original,
                context: Rc::clone(&slot.executor.context),
                prefix: slot.prefix.cloned(),
                input: slot.input,
                readout: slot.readout,
                hidden: Vec::new(),
                scores: Vec::new(),
            });
        }
        Ok(Self {
            lead: Submission::new(Rc::clone(&first.context), None),
            status: VerificationStatus::independent(rows.len()),
            rows,
            results,
            waiting: Vec::new(),
            cursor: None,
            record: Self::slice,
            reads: Vec::new(),
            retry: None,
            #[cfg(test)]
            reject_cache_copy: false,
            #[cfg(test)]
            pause_reader: None,
            complete: false,
            terminal: false,
        })
    }

    fn slice(&mut self) -> Result<()> {
        let task = &mut self.lead;
        let context = &task.context;
        context.validate_backend()?;
        let mut positions = [0; MAX_DECODE_BATCH];
        for (i, member) in task.members.iter().enumerate() {
            positions[i] = member
                .source
                .as_ref()
                .map_or(0, SequencePrefix::logical_length);
        }
        let positions = &positions[..self.rows.len()];
        let mut backend = context.borrow_backend()?;
        let first = self.cursor.is_none();
        let normalized = Recorder::batched(
            context,
            &mut *backend,
            &mut task.scratch,
            &mut task.members,
            positions,
            &mut self.status,
        )
        .advance(
            &mut self.cursor,
            Input::Mixed(&self.rows),
            true,
            LAYERS_PER_STEP,
        )?;
        if first && self.rows.len() > 1 {
            context
                .decode_batches
                .set(context.decode_batches.get().saturating_add(1));
        }
        let Some(normalized) = normalized else {
            return Ok(());
        };
        let recipients: Vec<_> = self
            .rows
            .iter()
            .enumerate()
            .filter_map(|(i, row)| {
                (row.readout != BatchReadout::Hidden && self.status.check(i).is_ok()).then_some(i)
            })
            .collect();
        let mut head_status = VerificationStatus::independent(recipients.len());
        let scores = Recorder::batched(
            context,
            &mut *backend,
            &mut task.scratch,
            &mut task.members,
            positions,
            &mut head_status,
        )
        .batch_scores(normalized, &recipients)?;
        for (j, &i) in recipients.iter().enumerate() {
            if let Err(error) = head_status.check(j) {
                self.status.record(i, error)?;
            }
        }
        let mut work = context.work.get();
        for (i, (row, member)) in self.rows.iter().zip(&mut task.members).enumerate() {
            let state = staged(member)?;
            work.record(
                &context.weights,
                1,
                Pass::Causal {
                    base: state.length,
                    source_rows: state.source_length()?,
                    all_rows: true,
                    scores: recipients
                        .contains(&i)
                        .then(|| context.weights.output_width()),
                },
            );
            if self.status.check(i).is_ok() {
                row.finish(state, &mut *backend, task.scratch.buffer(normalized)?, i)?;
            }
        }
        context.work.set(work);
        drop(backend);
        self.queue_reads(normalized, scores, &recipients)?;
        self.complete = true;
        Ok(())
    }
}

impl<B: InferenceOps> DecodeBatch<B> {
    fn reserve(&mut self) -> Result<()> {
        let task = &mut self.lead;
        task.context
            .validate_rows(self.rows.len() as u64, None, true)?;
        for row in &self.rows {
            let mut member = Submission::new(Rc::clone(&row.context), row.prefix.clone());
            row.reserve(&mut member)?;
            let base = row
                .prefix
                .as_ref()
                .map_or(0, SequencePrefix::logical_length);
            task.scratch.attention_rows = task
                .scratch
                .attention_rows
                .max(row.context.attention_rows(base + 1, 1));
            task.members.push(member);
        }
        Ok(())
    }

    fn queue_reads(
        &mut self,
        normalized: usize,
        scores: Option<usize>,
        recipients: &[usize],
    ) -> Result<()> {
        let hidden = self.lead.context.config().hidden_size as usize;
        let width = self.lead.context.weights.output_width() as usize;
        let hidden_rows: Vec<_> = self
            .rows
            .iter()
            .enumerate()
            .filter_map(|(i, row)| {
                (row.readout.hidden() && self.status.check(i).is_ok()).then_some(i)
            })
            .collect();
        if hidden_rows.len() == self.rows.len() {
            self.reads.push(Read {
                field: Field::Hidden,
                rows: hidden_rows,
                matrix: Some(normalized),
                width: hidden,
            });
        } else {
            for i in hidden_rows {
                self.hidden_read(normalized, i, hidden)?;
            }
        }
        if scores.is_some()
            && recipients.iter().all(|&i| {
                self.rows[i].readout != BatchReadout::GreedyToken && self.status.check(i).is_ok()
            })
        {
            self.reads.push(Read {
                field: Field::Scores,
                rows: recipients.to_vec(),
                matrix: scores,
                width,
            });
        } else {
            for &i in recipients {
                if self.status.check(i).is_err() {
                    continue;
                }
                let (field, width) = if self.rows[i].readout == BatchReadout::GreedyToken {
                    (Field::Sample, 1)
                } else {
                    (Field::Scores, width)
                };
                self.reads.push(Read {
                    field,
                    rows: vec![i],
                    matrix: None,
                    width,
                });
            }
        }
        self.reads.sort_unstable_by_key(Read::elements);
        Ok(())
    }

    fn hidden_read(&mut self, normalized: usize, index: usize, width: usize) -> Result<()> {
        let task = &mut self.lead;
        let state = staged(&mut task.members[index])?;
        let matrix = if matches!(state.next_logits, ScoreBoundary::Deferred(_)) {
            None
        } else {
            let width = width as u64;
            Some(compute(
                &mut *task.context.borrow_backend()?,
                &mut task.scratch,
                shape(1, width)?,
                |b, out, s| {
                    b.copy_rect_2d(
                        out,
                        s.buffer(normalized)?,
                        RectCopy2d::new(index as u64, 0, 0, 0, 1, width),
                    )
                },
            )?)
        };
        self.reads.push(Read {
            field: Field::Hidden,
            rows: vec![index],
            matrix,
            width,
        });
        Ok(())
    }

    fn reader(&self, read: &Read) -> Result<B::Readback> {
        let task = &self.lead;
        let buffer = if let Some(matrix) = read.matrix {
            task.scratch.buffer(matrix)?
        } else {
            let state = task.members[read.rows[0]]
                .staged
                .as_ref()
                .ok_or(ExecutorError::CompletionConsumed)?;
            let source = match read.field {
                Field::Scores => state.next_logits.as_ref(),
                Field::Sample => state.sampled.as_ref(),
                Field::Hidden => match &state.next_logits {
                    ScoreBoundary::Deferred(row) => Some(row.as_ref()),
                    _ => None,
                },
            };
            &source.ok_or(ExecutorError::MissingRequiredTensor)?.buffer
        };
        task.context.borrow_backend()?.read_f32_async(buffer)
    }

    // Whether rejected on admission or at completion, this descriptor no
    // longer has an active reader. Only hidden slices may queue new copies.
    fn read_pressure(&mut self, error: ExecutorError) -> Result<bool> {
        let read = self.reads.pop().ok_or(ExecutorError::CompletionConsumed)?;
        if let [i] = read.rows[..] {
            self.status.record(i, error)?;
            return Ok(false);
        }
        if read.field == Field::Hidden {
            self.lead.recording();
        }
        for i in read.rows {
            if read.field == Field::Hidden {
                let normalized = read.matrix.ok_or(ExecutorError::MissingRequiredTensor)?;
                match self.hidden_read(normalized, i, read.width) {
                    Err(error @ ExecutorError::ResourceLimit(_)) => self.status.record(i, error)?,
                    result => result?,
                }
            } else {
                self.reads.push(Read {
                    rows: vec![i],
                    field: read.field,
                    width: read.width,
                    matrix: None,
                });
            }
        }
        self.reads.sort_unstable_by_key(Read::elements);
        if read.field == Field::Hidden {
            self.lead.submit()?;
            return Ok(true);
        }
        Ok(false)
    }

    fn start_read(&mut self) -> Result<bool> {
        while !self.reads.is_empty() {
            // Only reached after a confirmed fence or terminal reader. In
            // particular, drop redundant compact scores before individual reads.
            self.lead.scratch.retain_confirmed(|old, new| {
                let mut keep = false;
                for read in &mut self.reads {
                    if read.matrix == Some(old) {
                        read.matrix = Some(new);
                        keep = true;
                    }
                }
                keep
            });
            let read = self.reads.last().ok_or(ExecutorError::CompletionConsumed)?;
            match self.reader(read) {
                Ok(reader) => {
                    self.lead.read(reader);
                    return Ok(true);
                }
                Err(error @ ExecutorError::ResourceLimit(_)) => {
                    if self.read_pressure(error)? {
                        return Ok(true);
                    }
                }
                Err(error) => return Err(error),
            }
        }
        Ok(false)
    }

    fn receive(&mut self, mut values: Vec<f32>) -> Result<()> {
        let read = self.reads.pop().ok_or(ExecutorError::CompletionConsumed)?;
        if values.len() != read.elements() {
            return Err(ExecutorError::BackendFailure(
                "wrong decode readback extent",
            ));
        }
        for i in read.rows.into_iter().rev() {
            let data = if values.len() == read.width {
                std::mem::take(&mut values)
            } else {
                values.split_off(values.len() - read.width)
            };
            if data.iter().any(|v| !v.is_finite()) {
                self.status.record(
                    i,
                    ExecutorError::BackendFailure("non-finite decode readback"),
                )?;
                continue;
            }
            let state = staged(&mut self.lead.members[i])?;
            match read.field {
                Field::Hidden => self.rows[i].hidden = data,
                Field::Scores => {
                    if state.sampled.is_some() {
                        let mut best = (0, f32::NEG_INFINITY);
                        for (id, &value) in (0_u32..).zip(&data) {
                            if value > best.1 {
                                best = (id, value);
                            }
                        }
                        state.sampled_id = Some(best.0);
                    }
                    self.rows[i].scores = data;
                }
                Field::Sample => {
                    let sample = data[0];
                    if sample < 0.0
                        || sample.fract() != 0.0
                        || f64::from(sample) >= f64::from(self.rows[i].context.config().vocab_size)
                    {
                        self.status.record(i, INVALID_SAMPLE)?;
                    } else {
                        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                        {
                            state.sampled_id = Some(sample as u32);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn publish(&mut self) -> bool {
        for (i, (row, member)) in self.rows.drain(..).zip(&mut self.lead.members).enumerate() {
            self.results[row.original] = Some(self.status.check(i).and_then(|()| {
                Ok(ForwardOutput {
                    prefix: Some(member.publish()?),
                    hidden: row.hidden,
                    scores: row.scores,
                })
            }));
        }
        self.next()
    }

    fn next(&mut self) -> bool {
        if self.rows.is_empty() {
            let Some(rows) = self.waiting.pop() else {
                return true;
            };
            self.rows = rows;
        }
        self.lead = Submission::new(Rc::clone(&self.rows[0].context), None);
        self.status = VerificationStatus::independent(self.rows.len());
        self.cursor = None;
        self.complete = false;
        self.reads.clear();
        false
    }

    // Only allocation pressure permits a narrower flight. A recording retry
    // reaches here only after its fence completed, so no page can be reused early.
    fn split(&mut self, error: ExecutorError) -> bool {
        if self.rows.len() == 1 {
            self.results[self.rows[0].original] = Some(Err(error));
            self.rows.clear();
        } else {
            self.waiting
                .push(self.rows.split_off(self.rows.len().div_ceil(2)));
        }
        self.next()
    }

    fn record_operations(&mut self) -> Result<()> {
        if self.cursor.is_none() {
            for member in &mut self.lead.members {
                member.copy_cache()?;
                #[cfg(test)]
                if std::mem::take(&mut self.reject_cache_copy) {
                    return Err(ExecutorError::ResourceLimit("cache copy allocation"));
                }
            }
        }
        (self.record)(self)
    }

    fn record_slice(&mut self) -> Result<()> {
        self.lead.recording();
        match self.record_operations() {
            Err(error @ ExecutorError::ResourceLimit(_)) => self.retry = Some(error),
            result => result?,
        }
        self.lead.submit()
    }

    #[cfg(test)]
    pub(in crate::sequence::executor) fn pause_first_reader(&mut self) {
        self.pause_reader = Some(());
    }

    fn advance(&mut self) -> Result<bool> {
        if self.rows.is_empty() {
            return Ok(true);
        }
        loop {
            let reading = self.lead.reading();
            let boundary = match self.lead.poll() {
                Err(error @ ExecutorError::ResourceLimit(_)) if reading => {
                    self.lead.context.validate_backend()?;
                    if self.read_pressure(error)? {
                        return Ok(false);
                    }
                    if !self.start_read()? {
                        return Ok(self.publish());
                    }
                    if self.lead.reading() {
                        continue;
                    }
                    return Ok(false);
                }
                result => result?,
            };
            match boundary {
                Boundary::Start => {
                    match self.reserve() {
                        Err(error @ ExecutorError::ResourceLimit(_)) => {
                            return Ok(self.split(error));
                        }
                        result => result?,
                    }
                    self.record_slice()?;
                }
                Boundary::Fenced => {
                    if let Some(error) = self.retry.take() {
                        return Ok(self.split(error));
                    }
                    if !self.complete {
                        self.record_slice()?;
                    } else if !self.start_read()? {
                        return Ok(self.publish());
                    }
                }
                Boundary::Data(values) => {
                    self.receive(values)?;
                    if !self.start_read()? {
                        return Ok(self.publish());
                    }
                }
                Boundary::Pending => return Ok(false),
                Boundary::Record => {
                    return Err(ExecutorError::BackendFailure("decode lacks fence"));
                }
            }
            // Only a freshly started reader gets an immediate poll. A pending
            // reader or a newly submitted layer/copy fence always yields.
            if self.lead.reading() {
                #[cfg(test)]
                if self.pause_reader.take().is_some() {
                    return Ok(false);
                }
                continue;
            }
            return Ok(false);
        }
    }

    fn clear(&mut self) {
        self.rows.clear();
        self.waiting.clear();
        self.results.clear();
        self.reads.clear();
        self.terminal = true;
    }
}

impl<B: InferenceOps> InferenceCompletion for DecodeBatch<B> {
    type Output = Vec<Result<ForwardOutput<B>>>;

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        if self.terminal {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        }
        let result = match self.advance() {
            Ok(false) => return CompletionPoll::Pending,
            Ok(true) => self
                .results
                .drain(..)
                .map(|row| row.ok_or(ExecutorError::CompletionConsumed))
                .collect(),
            Err(error) => Err(error),
        };
        self.clear();
        self.lead.finish(result)
    }

    fn cancel(&mut self) -> Result<()> {
        if self.terminal {
            return Err(ExecutorError::CompletionConsumed);
        }
        self.clear();
        self.lead.cancel()
    }
}
