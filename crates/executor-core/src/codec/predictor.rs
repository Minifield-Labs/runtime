//! Complete-segment code prediction. Each task owns all mutable state for one frame.

use super::{Sampling, sampling::shuffle};
use crate::{
    ForwardTask, SequenceExecutor,
    session::{
        checkpoint::HiddenRow,
        media::{MediaTask, MediaWeights},
        schema::PredictorConfig,
    },
};
use minifield_engine_api::{
    AllocationClass, CompletionPoll, DType, EncoderOps, ExecutorError, InferenceCompletion,
    RectCopy2d, Result, Shape,
};
use std::{ops::Range, rc::Rc, sync::Arc};

#[cfg(test)]
mod tests;

pub(crate) struct MaskedCodePredictor<B: EncoderOps> {
    model: Rc<Model<B>>,
}

struct Book {
    table: String,
    feedback: String,
    row: u64,
    projection_offset: u64,
    scores: Range<usize>,
}

struct Model<B: EncoderOps> {
    sequence: SequenceExecutor<B>,
    weights: Rc<MediaWeights<B>>,
    books: Vec<Book>,
    ascending: Rc<[usize]>,
    count: u32,
    vocab: usize,
    eos: u32,
    schedule: Vec<u32>,
    root_width: u32,
    width: u64,
    rows: Shape,
    elements: usize,
    logits: usize,
    unit_scale: B::Buffer,
}

impl<B: EncoderOps> MaskedCodePredictor<B> {
    // The learned gain varies by book, so the shared row normalization needs a unit gain.
    pub(crate) fn upload_unit_scale(
        backend: &mut B,
        config: &PredictorConfig,
    ) -> Result<B::Buffer> {
        let width = config.sequence.config().hidden_size;
        backend.upload_f32_classified(
            Shape::new(&[u64::from(width)])?,
            &vec![1.; width as usize],
            AllocationClass::Weight,
        )
    }

    pub(crate) fn new(
        config: PredictorConfig,
        sequence: SequenceExecutor<B>,
        weights: Rc<MediaWeights<B>>,
        unit_scale: B::Buffer,
    ) -> Result<Self> {
        sequence.validate_live()?;
        weights.validate_live()?;
        let count = config.codebook_count;
        let width = u64::from(sequence.config().hidden_size);
        let vocab = config.vocab_size as usize;
        let rows = Shape::new(&[u64::from(count), width])?;
        let elements = usize::try_from(rows.element_count()?)
            .map_err(|_| ExecutorError::Overflow("predictor embedding extent"))?;
        let logits = (count as usize)
            .checked_mul(vocab)
            .ok_or(ExecutorError::Overflow("predictor score extent"))?;
        let mut books = Vec::with_capacity(count as usize);
        for i in 0..count {
            let row = u64::from(i);
            let projection_offset = row
                .checked_mul(width)
                .ok_or(ExecutorError::Overflow("projected book offset"))?;
            let start = i as usize * vocab;
            books.push(Book {
                table: format!("predictor.codebook_embds.{i}.weight"),
                feedback: format!("predictor.out_embds.{i}.weight"),
                row,
                projection_offset,
                scores: start..start + vocab,
            });
        }
        Ok(Self {
            model: Rc::new(Model {
                sequence,
                weights,
                books,
                ascending: (0..count as usize).collect(),
                count,
                vocab,
                eos: config.eos_code,
                schedule: config.reveal_schedule,
                root_width: config.root_width,
                width,
                rows,
                elements,
                logits,
                unit_scale,
            }),
        })
    }

    pub(crate) fn fork_view(&self) -> Self {
        Self {
            model: Rc::clone(&self.model),
        }
    }

    pub(crate) fn executor(&self) -> &SequenceExecutor<B> {
        &self.model.sequence
    }

    pub(crate) fn unit_scale_bytes(&self) -> u64 {
        self.model.width * DType::F32.byte_width()
    }

    pub(crate) fn vocab_size(&self) -> usize {
        self.model.vocab
    }

    pub(crate) fn begin(
        &self,
        hidden: HiddenRow,
        history: Arc<Vec<Vec<u32>>>,
        sampling: Sampling,
        mut rng: u64,
    ) -> Result<PredictTask<B>> {
        if hidden.len() != self.model.root_width as usize {
            return Err(ExecutorError::InvalidShape(
                "predictor requires one root hidden row",
            ));
        }
        if !hidden.iter().all(|v| v.is_finite()) {
            return Err(ExecutorError::InvalidArgument("nonfinite predictor input"));
        }
        // The session checks the repetition window against its own retained context. The
        // complete sequence's capacity bounds the number of books, not the number of frames.
        sampling.validate_distribution(self.vocab_size())?;
        self.executor().validate_live()?;
        let mut order = Rc::clone(&self.model.ascending);
        if sampling.temperature > 0. {
            shuffle(Rc::make_mut(&mut order), &mut rng);
        }
        Ok(PredictTask {
            model: Rc::clone(&self.model),
            history,
            sampling,
            rng,
            codes: vec![0; order.len()],
            order,
            revealed: 0,
            pass: 0,
            prepared: None,
            stage: Stage::Project(hidden),
        })
    }
}

/// Device scratch shared by the passes of one frame only. Unknown rows contain the
/// learned mask; code zero, like any other reveal, replaces the row with a table lookup.
struct Prepared<B: EncoderOps> {
    projection: B::Buffer,
    embeddings: B::Buffer,
    // Reuse one slot for every reveal pass instead of boxing each forward request.
    forward: Option<ForwardTask<B>>,
}

impl<B: EncoderOps> Model<B> {
    fn project(
        &self,
        hidden: &[f32],
        prepared: &mut Option<Box<Prepared<B>>>,
    ) -> Result<MediaTask<B>> {
        self.weights.record(self.elements, |backend, scratch| {
            let root = backend.upload_f32(Shape::new(&[1, u64::from(self.root_width)])?, hidden)?;
            let flat = self
                .weights
                .linear(backend, "predictor.proj_in.weight", &root, 1)?;
            scratch.push(root);
            let mask = self.weights.dense("predictor.mask_embd.weight")?;
            let mut projection =
                backend.allocate_f32_uninit(self.rows, AllocationClass::Scratch)?;
            let mut embeddings =
                backend.allocate_f32_uninit(self.rows, AllocationClass::Scratch)?;
            for book in &self.books {
                backend.copy_rect_2d(
                    &mut projection,
                    &flat,
                    RectCopy2d::new(0, book.projection_offset, book.row, 0, 1, self.width),
                )?;
                backend.copy_rect_2d(
                    &mut embeddings,
                    mask,
                    RectCopy2d::new(0, 0, book.row, 0, 1, self.width),
                )?;
            }
            scratch.push(flat);
            let rows = prepared.insert(Box::new(Prepared {
                projection,
                embeddings,
                forward: None,
            }));
            self.combine(backend, rows)
        })
    }

    fn combine(&self, backend: &mut B, rows: &Prepared<B>) -> Result<B::Buffer> {
        let mut input = backend.allocate_f32_uninit(self.rows, AllocationClass::Scratch)?;
        backend.add(&mut input, &rows.projection, &rows.embeddings)?;
        Ok(input)
    }

    fn update(
        &self,
        rows: &mut Prepared<B>,
        revealed: &[usize],
        codes: &[u32],
    ) -> Result<MediaTask<B>> {
        self.weights.record(self.elements, |backend, scratch| {
            for &i in revealed {
                let book = &self.books[i];
                let known = self.weights.gather(backend, &book.table, &[codes[i]])?;
                backend.copy_rect_2d(
                    &mut rows.embeddings,
                    &known,
                    RectCopy2d::new(0, 0, book.row, 0, 1, self.width),
                )?;
                scratch.push(known);
            }
            self.combine(backend, rows)
        })
    }

    fn scores(&self, hidden: &[f32]) -> Result<MediaTask<B>> {
        self.weights.record(self.logits, |backend, scratch| {
            let input = backend.upload_f32(self.rows, hidden)?;
            let mut normalized =
                backend.allocate_f32_uninit(self.rows, AllocationClass::Scratch)?;
            backend.row_rms_norm(
                &mut normalized,
                &input,
                &self.unit_scale,
                self.sequence.config().norm_epsilon,
            )?;
            let scale = self.weights.dense("predictor.head_norm.weight")?;
            let mut heads = backend.allocate_f32_uninit(self.rows, AllocationClass::Scratch)?;
            backend.multiply(&mut heads, &normalized, scale)?;
            scratch.extend([input, normalized]);

            let vocab = self.vocab as u64;
            let mut row = backend
                .allocate_f32_uninit(Shape::new(&[1, self.width])?, AllocationClass::Scratch)?;
            let mut all = backend.allocate_f32_uninit(
                Shape::new(&[u64::from(self.count), vocab])?,
                AllocationClass::Scratch,
            )?;
            for book in &self.books {
                backend.copy_rect_2d(
                    &mut row,
                    &heads,
                    RectCopy2d::new(book.row, 0, 0, 0, 1, self.width),
                )?;
                let logits = self.weights.linear(backend, &book.table, &row, 1)?;
                backend.copy_rect_2d(
                    &mut all,
                    &logits,
                    RectCopy2d::new(0, 0, book.row, 0, 1, vocab),
                )?;
                scratch.push(logits);
            }
            scratch.extend([heads, row]);
            Ok(all)
        })
    }

    fn feedback(&self, codes: &[u32]) -> Result<MediaTask<B>> {
        self.weights
            .record(self.root_width as usize, |backend, scratch| {
                let mut sum = self
                    .weights
                    .gather(backend, &self.books[0].feedback, &codes[..1])?;
                if self.count > 1 {
                    let shape = Shape::new(&[1, u64::from(self.root_width)])?;
                    let mut next = backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
                    for (book, &id) in self.books[1..].iter().zip(&codes[1..]) {
                        let row = self.weights.gather(backend, &book.feedback, &[id])?;
                        backend.add(&mut next, &sum, &row)?;
                        scratch.push(row);
                        std::mem::swap(&mut sum, &mut next);
                    }
                    scratch.push(next);
                }
                Ok(sum)
            })
    }
}

pub(crate) struct PredictedFrame {
    pub(crate) codes: Vec<u32>,
    pub(crate) eos: bool,
    pub(crate) feedback: Option<Vec<f32>>,
    pub(crate) rng: u64,
}

pub(crate) struct PredictTask<B: EncoderOps> {
    model: Rc<Model<B>>,
    history: Arc<Vec<Vec<u32>>>,
    sampling: Sampling,
    rng: u64,
    // Only indices in order[..revealed] have a code. Other slots are never read.
    codes: Vec<u32>,
    order: Rc<[usize]>,
    revealed: usize,
    pass: usize,
    prepared: Option<Box<Prepared<B>>>,
    stage: Stage<B>,
}

enum Stage<B: EncoderOps> {
    Project(HiddenRow),
    Input(MediaTask<B>),
    Sequence,
    Score(Vec<f32>),
    Logits(MediaTask<B>),
    Reveal(Vec<f32>),
    Feedback(MediaTask<B>),
    Cancelled,
    Done,
}

impl<B: EncoderOps> PredictTask<B> {
    fn advance(&mut self) -> Result<Option<PredictedFrame>> {
        let model = &self.model;
        self.stage = match &mut self.stage {
            Stage::Project(hidden) => Stage::Input(model.project(hidden, &mut self.prepared)?),
            Stage::Input(task) => match task.poll_step() {
                CompletionPoll::Pending => return Ok(None),
                CompletionPoll::Ready(rows) => {
                    let prepared = self
                        .prepared
                        .as_mut()
                        .ok_or(ExecutorError::CompletionConsumed)?;
                    prepared.forward =
                        Some(model.sequence.encode_embeddings(rows?, vec![model.count])?);
                    Stage::Sequence
                }
            },
            Stage::Sequence => {
                let prepared = self
                    .prepared
                    .as_mut()
                    .ok_or(ExecutorError::CompletionConsumed)?;
                let task = prepared
                    .forward
                    .as_mut()
                    .ok_or(ExecutorError::CompletionConsumed)?;
                let CompletionPoll::Ready(output) = task.poll_step() else {
                    return Ok(None);
                };
                prepared.forward = None;
                Stage::Score(output?.hidden)
            }
            Stage::Score(hidden) => Stage::Logits(model.scores(hidden)?),
            Stage::Logits(task) => match task.poll_step() {
                CompletionPoll::Pending => return Ok(None),
                CompletionPoll::Ready(logits) => Stage::Reveal(logits?),
            },
            Stage::Reveal(logits) => {
                let end = self.revealed + model.schedule[self.pass] as usize;
                let batch = &self.order[self.revealed..end];
                let mut eos = false;
                for &i in batch {
                    let history = self.history.iter().map(|frame| frame[i]);
                    let scores = &logits[model.books[i].scores.clone()];
                    let code = self.sampling.sample(scores, history, &mut self.rng)?;
                    self.codes[i] = code;
                    eos |= code == model.eos;
                }
                if eos {
                    // An incomplete frame is never a history delta, a decoder input or feedback.
                    return Ok(Some(PredictedFrame {
                        codes: Vec::new(),
                        eos,
                        feedback: None,
                        rng: self.rng,
                    }));
                }
                self.revealed = end;
                self.pass += 1;
                if end == self.order.len() {
                    self.prepared = None;
                    Stage::Feedback(model.feedback(&self.codes)?)
                } else {
                    let rows = self
                        .prepared
                        .as_mut()
                        .ok_or(ExecutorError::CompletionConsumed)?;
                    Stage::Input(model.update(rows, batch, &self.codes)?)
                }
            }
            Stage::Feedback(task) => match task.poll_step() {
                CompletionPoll::Pending => return Ok(None),
                CompletionPoll::Ready(feedback) => {
                    return Ok(Some(PredictedFrame {
                        codes: std::mem::take(&mut self.codes),
                        eos: false,
                        feedback: Some(feedback?),
                        rng: self.rng,
                    }));
                }
            },
            Stage::Cancelled => return Err(ExecutorError::Cancelled),
            Stage::Done => return Err(ExecutorError::CompletionConsumed),
        };
        Ok(None)
    }
}

impl<B: EncoderOps> InferenceCompletion for PredictTask<B> {
    type Output = PredictedFrame;

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        let result = match self.advance() {
            Ok(None) => return CompletionPoll::Pending,
            Ok(Some(frame)) => Ok(frame),
            Err(error) => Err(error),
        };
        self.stage = Stage::Done;
        self.prepared = None;
        CompletionPoll::Ready(result)
    }

    fn cancel(&mut self) -> Result<()> {
        if matches!(self.stage, Stage::Done) {
            return Err(ExecutorError::CompletionConsumed);
        }
        // Dropping the active child transfers any outstanding submission to its retirement queue.
        self.stage = Stage::Cancelled;
        self.prepared = None;
        Ok(())
    }
}
