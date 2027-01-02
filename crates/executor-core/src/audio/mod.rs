//! Time-major feature input, optional learned downsampling, sequence encoding and projection.

mod downsampler;
mod projector;
mod temporal;
#[cfg(test)]
mod tests;

use crate::{
    ForwardOutput, ForwardTask, SequenceExecutor, SequenceOutput, SequencePrefix,
    session::{
        media::{MediaTask, MediaWeights},
        schema::{AudioConfig, DownsamplerConfig},
    },
};
use downsampler::Conv2dDownsampler;
use minifield_engine_api::{
    CompletionPoll, EncoderOps, ExecutorError, InferenceCompletion, Result, Shape,
};
use projector::MlpProjector;
use std::rc::Rc;
pub(crate) use temporal::TILE_ROWS;
use temporal::{Block, TemporalStem};

const STRIDE: usize = 8;

fn elements(shape: Shape) -> Result<usize> {
    let count = usize::try_from(shape.element_count()?)
        .map_err(|_| ExecutorError::Overflow("audio element count"))?;
    if count > isize::MAX as usize / std::mem::size_of::<f32>() {
        return Err(ExecutorError::Overflow("audio host allocation"));
    }
    Ok(count)
}

fn host_buffer(capacity: usize) -> Result<Vec<f32>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| ExecutorError::ResourceLimit("audio host buffer"))?;
    Ok(values)
}

pub(crate) struct AudioEncoder<B: EncoderOps> {
    weights: Rc<MediaWeights<B>>,
    sequence: Option<SequenceExecutor<B>>,
    mel_bins: u32,
    downsampler: Option<DownsamplerConfig>,
    temporal: Option<Rc<TemporalStem>>,
    projector: Option<MlpProjector>,
    complete: bool,
}

impl<B: EncoderOps> AudioEncoder<B> {
    pub(crate) fn new(
        config: AudioConfig,
        sequence: Option<SequenceExecutor<B>>,
        weights: Rc<MediaWeights<B>>,
    ) -> Result<Self> {
        Self::bind(config, sequence, weights, false)
    }

    pub(crate) fn new_placed(
        config: AudioConfig,
        sequence: Option<SequenceExecutor<B>>,
        weights: Rc<MediaWeights<B>>,
    ) -> Result<Self> {
        Self::bind(config, sequence, weights, true)
    }

    fn bind(
        config: AudioConfig,
        sequence: Option<SequenceExecutor<B>>,
        weights: Rc<MediaWeights<B>>,
        placed: bool,
    ) -> Result<Self> {
        weights.validate_live()?;
        if let Some(plan) = config.sequence
            && sequence.as_ref().map(SequenceExecutor::config) != Some(plan.config())
        {
            return Err(ExecutorError::InvalidArgument(
                "audio sequence does not match its plan",
            ));
        }
        let pool = config.streamed.as_ref().map(|s| s.mean_pool);
        let projector = config
            .projector
            .map(|p| MlpProjector::new(&weights, p, pool))
            .transpose()?;
        let temporal = config
            .streamed
            .map(|s| TemporalStem::new(&weights, config.mel_bins, s, placed).map(Rc::new))
            .transpose()?;
        Ok(Self {
            weights,
            sequence,
            mel_bins: config.mel_bins,
            downsampler: config.downsampler,
            temporal,
            projector,
            complete: !config.causal,
        })
    }

    pub(crate) fn limited_view(&self, max_tokens: u64) -> Result<Self> {
        let sequence = self
            .sequence
            .as_ref()
            .map(|s| {
                let limit = s.limits().max_logical_tokens;
                // A pooled root row and a positioned encoder row use independent cursors.
                s.limited_view(if self.is_streamed() {
                    limit
                } else {
                    max_tokens.min(limit)
                })
            })
            .transpose()?;
        Ok(Self {
            weights: Rc::clone(&self.weights),
            sequence,
            mel_bins: self.mel_bins,
            downsampler: self.downsampler,
            temporal: self.temporal.clone(),
            projector: self.projector,
            complete: self.complete,
        })
    }

    pub(crate) fn sequence(&self) -> Option<&SequenceExecutor<B>> {
        self.sequence.as_ref()
    }

    pub(crate) fn mel_bins(&self) -> u32 {
        self.mel_bins
    }

    pub(crate) fn downsampled(&self) -> bool {
        self.downsampler.is_some()
    }

    pub(crate) fn stride(&self) -> usize {
        if self.downsampled() { STRIDE } else { 1 }
    }

    pub(crate) fn complete(&self) -> bool {
        self.complete
    }

    pub(crate) fn is_direct(&self) -> bool {
        !self.downsampled() && self.sequence.is_none() && self.projector.is_none()
    }

    fn validate_frames(&self, frames: &[Vec<f32>]) -> Result<()> {
        if frames.is_empty() || frames.iter().any(|row| row.len() != self.mel_bins as usize) {
            return Err(ExecutorError::InvalidShape(
                "expected nonempty time-major mel rows",
            ));
        }
        if frames.iter().flatten().any(|v| !v.is_finite()) {
            return Err(ExecutorError::InvalidArgument("mel values must be finite"));
        }
        Ok(())
    }

    pub(crate) fn begin(
        &self,
        source: Option<&SequencePrefix<B>>,
        frames: Vec<Vec<f32>>,
        skip_rows: usize,
    ) -> Result<AudioTask<B>> {
        if self.is_streamed() {
            return Err(ExecutorError::InvalidArgument("expected a feature block"));
        }
        self.validate_frames(&frames)?;
        if skip_rows != 0
            && (self.complete || !self.downsampled() || skip_rows != 1 || frames.len() <= STRIDE)
        {
            return Err(ExecutorError::InvalidArgument("invalid audio stride halo"));
        }
        if source.is_some() && (self.complete || self.sequence.is_none()) {
            return Err(ExecutorError::InvalidArgument(
                "audio input has no causal sequence cache",
            ));
        }
        let stride = self.stride();
        let stable_rows = if self.complete {
            0
        } else {
            frames.len() / stride - skip_rows
        };
        let count = u32::try_from(frames.len().div_ceil(stride) - skip_rows)
            .map_err(|_| ExecutorError::Overflow("audio row count"))?;
        self.weights.validate_live()?;
        let pre_edge = if let Some(sequence) = &self.sequence {
            sequence.validate_live()?;
            let checkpoint = source
                .map(|prefix| sequence.snapshot_state(prefix))
                .transpose()?;
            let base = checkpoint
                .as_ref()
                .map_or(0, SequencePrefix::logical_length);
            let end = base
                .checked_add(u64::from(count))
                .ok_or(ExecutorError::Overflow("audio position"))?;
            if end > sequence.session_info().4 {
                return Err(ExecutorError::OutOfBounds("audio sequence exceeds context"));
            }
            checkpoint
        } else {
            None
        };
        let phase = if let Some(config) = self.downsampler {
            Phase::Downsample(Conv2dDownsampler::new(
                Rc::clone(&self.weights),
                config,
                self.mel_bins,
                &frames,
                skip_rows,
            )?)
        } else {
            Phase::Input(flatten(frames, self.mel_bins)?)
        };
        Ok(AudioTask {
            weights: Rc::clone(&self.weights),
            sequence: self.sequence.as_ref().map(SequenceExecutor::fork_view),
            projector: self.projector,
            complete: self.complete,
            count,
            stable_rows,
            pre_edge,
            prefix: None,
            phase,
        })
    }
}

fn flatten(frames: Vec<Vec<f32>>, width: u32) -> Result<Vec<f32>> {
    let total = elements(Shape::new(&[frames.len() as u64, u64::from(width)])?)?;
    let mut input = frames.into_iter();
    let mut rows = input
        .next()
        .ok_or(ExecutorError::InvalidShape("empty mel input"))?;
    rows.try_reserve_exact(total - rows.len())
        .map_err(|_| ExecutorError::ResourceLimit("mel rows"))?;
    for row in input {
        rows.extend(row);
    }
    Ok(rows)
}

pub(crate) struct AudioRows<B: EncoderOps> {
    pub(crate) rows: Vec<f32>,
    pub(crate) stable_rows: usize,
    pub(crate) pre_edge: Option<SequencePrefix<B>>,
    pub(crate) prefix: Option<SequencePrefix<B>>,
}

// A causal edge is never folded into the immutable checkpoint. The next request may need
// to replace that one row when more right context arrives at the centered convolutions.
enum Pass {
    Stable { edge: Vec<f32> },
    Edge { stable: Vec<f32> },
    Block,
    Complete,
}

enum Phase<B: EncoderOps> {
    Downsample(Conv2dDownsampler<B>),
    BlockInput(Block),
    Positioned(MediaTask<B>),
    Input(Vec<f32>),
    Sequence(Box<ForwardTask<B>>, Pass),
    Project(MediaTask<B>),
    Terminal,
}

pub(crate) struct AudioTask<B: EncoderOps> {
    weights: Rc<MediaWeights<B>>,
    sequence: Option<SequenceExecutor<B>>,
    projector: Option<MlpProjector>,
    complete: bool,
    count: u32,
    stable_rows: usize,
    pre_edge: Option<SequencePrefix<B>>,
    prefix: Option<SequencePrefix<B>>,
    phase: Phase<B>,
}

impl<B: EncoderOps> AudioTask<B> {
    fn start_sequence(&mut self, mut rows: Vec<f32>) -> Result<Option<Vec<f32>>> {
        let Some(sequence) = &self.sequence else {
            return self.project(rows);
        };
        let (task, pass) = if self.complete {
            (
                sequence.encode_embeddings(rows, vec![self.count])?,
                Pass::Complete,
            )
        } else if self.stable_rows == 0 {
            return self.edge(rows, Vec::new());
        } else {
            let edge = if self.stable_rows == self.count as usize {
                Vec::new()
            } else {
                let split = self
                    .stable_rows
                    .checked_mul(sequence.config().hidden_size as usize)
                    .ok_or(ExecutorError::Overflow("audio checkpoint offset"))?;
                rows.split_off(split)
            };
            let task = sequence.forward_embeddings(
                self.pre_edge.as_ref(),
                rows,
                SequenceOutput::Hidden,
            )?;
            (task, Pass::Stable { edge })
        };
        self.phase = Phase::Sequence(Box::new(task), pass);
        Ok(None)
    }

    fn edge(&mut self, rows: Vec<f32>, stable: Vec<f32>) -> Result<Option<Vec<f32>>> {
        let sequence = self
            .sequence
            .as_ref()
            .ok_or(ExecutorError::MissingRequiredTensor)?;
        let task =
            sequence.forward_embeddings(self.pre_edge.as_ref(), rows, SequenceOutput::Hidden)?;
        self.phase = Phase::Sequence(Box::new(task), Pass::Edge { stable });
        Ok(None)
    }

    fn encoded(&mut self, pass: Pass, output: ForwardOutput<B>) -> Result<Option<Vec<f32>>> {
        match pass {
            Pass::Complete => self.project(output.hidden),
            Pass::Block => {
                self.prefix = output.prefix;
                self.project(output.hidden)
            }
            Pass::Stable { edge } => {
                self.pre_edge = output.prefix;
                if !edge.is_empty() {
                    return self.edge(edge, output.hidden);
                }
                self.prefix = self.pre_edge.clone();
                self.project(output.hidden)
            }
            Pass::Edge { mut stable } => {
                self.prefix = output.prefix;
                if stable.is_empty() {
                    return self.project(output.hidden);
                }
                stable.extend(output.hidden);
                self.project(stable)
            }
        }
    }

    fn project(&mut self, rows: Vec<f32>) -> Result<Option<Vec<f32>>> {
        let Some(projector) = self.projector else {
            return Ok(Some(rows));
        };
        self.phase =
            Phase::Project(projector.project(&self.weights, u64::from(self.count), &rows)?);
        Ok(None)
    }

    fn advance(&mut self) -> Result<Option<Vec<f32>>> {
        match &mut self.phase {
            Phase::Downsample(task) => match task.poll_step() {
                CompletionPoll::Pending => Ok(None),
                CompletionPoll::Ready(rows) => self.start_sequence(rows?),
            },
            Phase::BlockInput(block) => {
                self.phase = Phase::Positioned(block.record(&self.weights)?);
                Ok(None)
            }
            Phase::Positioned(task) => match task.poll_step() {
                CompletionPoll::Pending => Ok(None),
                CompletionPoll::Ready(rows) => {
                    let sequence = self
                        .sequence
                        .as_ref()
                        .ok_or(ExecutorError::MissingRequiredTensor)?;
                    let task = sequence.forward_embeddings(
                        self.prefix.take().as_ref(),
                        rows?,
                        SequenceOutput::Hidden,
                    )?;
                    self.phase = Phase::Sequence(Box::new(task), Pass::Block);
                    Ok(None)
                }
            },
            Phase::Input(input) => {
                let rows = std::mem::take(input);
                self.start_sequence(rows)
            }
            Phase::Sequence(task, pass) => match task.poll_step() {
                CompletionPoll::Pending => Ok(None),
                CompletionPoll::Ready(output) => {
                    let pass = std::mem::replace(pass, Pass::Complete);
                    self.encoded(pass, output?)
                }
            },
            Phase::Project(task) => match task.poll_step() {
                CompletionPoll::Pending => Ok(None),
                CompletionPoll::Ready(rows) => rows.map(Some),
            },
            Phase::Terminal => Err(ExecutorError::CompletionConsumed),
        }
    }
}

impl<B: EncoderOps> InferenceCompletion for AudioTask<B> {
    type Output = AudioRows<B>;

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        let result = match self.advance() {
            Ok(None) => return CompletionPoll::Pending,
            Ok(Some(rows)) => self.weights.validate_live().map(|()| AudioRows {
                rows,
                stable_rows: self.stable_rows,
                pre_edge: self.pre_edge.take(),
                prefix: self.prefix.take(),
            }),
            Err(error) => Err(error),
        };
        self.phase = Phase::Terminal;
        self.pre_edge = None;
        self.prefix = None;
        CompletionPoll::Ready(result)
    }

    fn cancel(&mut self) -> Result<()> {
        self.pre_edge = None;
        self.prefix = None;
        match std::mem::replace(&mut self.phase, Phase::Terminal) {
            Phase::Downsample(mut task) => task.cancel(),
            Phase::Input(_) | Phase::BlockInput(_) => Ok(()),
            Phase::Sequence(mut task, _) => task.cancel(),
            Phase::Positioned(mut task) | Phase::Project(mut task) => task.cancel(),
            Phase::Terminal => Err(ExecutorError::CompletionConsumed),
        }
    }
}
