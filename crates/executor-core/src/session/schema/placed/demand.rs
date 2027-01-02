//! Ordinary media submissions fence between transforms. Charge the largest
//! working phase, plus retained buffers and both sides of private updates.

use std::{cell::RefCell, rc::Rc};

use minifield_engine_api::{
    BackendCapabilities, BackendKind, DType, ExecutorError, InferenceOps, OperationKind as Op,
    Result,
};

use super::{MediaPlan, PlacedEnds, StageExtras};
use crate::{
    WeightPlan,
    sequence::stage::placement::nested,
    session::schema::{AudioConfig, CodecConfig, PredictorConfig},
};

#[cfg(test)]
mod tests;

fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .ok_or(ExecutorError::Overflow("media byte sum"))
}

fn product(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b)
        .ok_or(ExecutorError::Overflow("media extent"))
}

pub(super) fn ordinary<'a, B: InferenceOps>(
    ends: &'a PlacedEnds,
    backends: &[Rc<RefCell<B>>; 2],
    max_tokens: u64,
    extras: &mut [StageExtras<'a>; 2],
) -> Result<()> {
    let borrow = |lane: usize| {
        backends[lane]
            .try_borrow()
            .map_err(|_| ExecutorError::BackendFailure("placed backend is busy"))
    };
    if let Some(audio) = ends.audio.as_ref().filter(|audio| audio.streamed.is_none()) {
        let backend = borrow(0)?;
        let mut work = Work::new(&*backend, &ends.media[0])?;
        let replay = work.audio(audio, &*backend, max_tokens, &mut extras[0])?;
        work.finish(&mut extras[0])?;
        for stage in extras.iter_mut() {
            stage.mel_replay_rows = replay;
        }
    }
    if ends.predictor.is_some() || ends.codec.is_some() {
        let backend = borrow(1)?;
        let mut work = Work::new(&*backend, &ends.media[1])?;
        let exit = &mut extras[1];
        if let Some(predictor) = &ends.predictor {
            work.predictor(predictor, &*backend, max_tokens, exit)?;
        }
        if let Some(codec) = &ends.codec {
            work.codec(codec, &*backend, max_tokens, exit)?;
        }
        work.finish(exit)?;
    }
    Ok(())
}

struct Work<'a> {
    media: &'a WeightPlan,
    caps: BackendCapabilities,
    device: bool,
    scratch: u64,
    combined: u64,
    retained_host: u64,
    largest: u64,
}

impl<'a> Work<'a> {
    fn new(backend: &impl InferenceOps, media: &'a MediaPlan) -> Result<Self> {
        let work = Self {
            media: media.generic_plan(),
            caps: backend.capabilities(),
            device: backend.identity().kind != BackendKind::Cpu,
            scratch: 0,
            combined: 0,
            retained_host: 0,
            largest: 0,
        };
        // The catalog distinguishes projection matrices from dense masks,
        // gains, learned codec coordinates and convolution parameters.
        for (role, format) in &media.quant_by_role {
            if role.starts_with("predictor.codebook_embds.")
                || role.starts_with("predictor.out_embds.")
            {
                work.require(&[if format.is_packed() {
                    Op::PackedGatherRows
                } else {
                    Op::GatherRows
                }])?;
            }
            if !role.starts_with("predictor.out_embds.") {
                work.require(&[if format.is_packed() {
                    Op::PackedLinear
                } else {
                    Op::Linear
                }])?;
            }
        }
        Ok(work)
    }

    fn require(&self, operations: &[Op]) -> Result<()> {
        for &op in operations {
            self.caps.validate(DType::F32, op, 2, 0, 0)?;
        }
        Ok(())
    }

    // Optional decoder biases require a second, pre-bias output slot.
    fn projection(&mut self, rows: u64, width: u64, bias: &str) -> Result<u64> {
        let output = self.slot(rows, width)?;
        if self.media.requirements.iter().any(|item| item.role == bias) {
            self.require(&[Op::AddBias])?;
            Ok(2 * output)
        } else {
            Ok(output)
        }
    }

    // Each slot has a checked 32-bit element index. Fixed-size groups of
    // these byte counts fit u64; shape-dependent repetitions use product.
    fn slot(&mut self, rows: u64, width: u64) -> Result<u64> {
        let count = product(rows, width)?;
        u32::try_from(count).map_err(|_| ExecutorError::Overflow("media kernel index"))?;
        let mut bytes = 4 * count;
        if self.device {
            bytes = bytes.max(256).next_power_of_two();
        }
        isize::try_from(bytes).map_err(|_| ExecutorError::Overflow("media allocation"))?;
        if count > self.caps.max_elements || bytes > self.caps.max_allocation_bytes {
            return Err(ExecutorError::ResourceLimit(
                "media allocation exceeds backend limits",
            ));
        }
        self.largest = self.largest.max(bytes);
        Ok(bytes)
    }

    fn phase(&mut self, scratch: u64, host: u64) -> Result<()> {
        self.scratch = self.scratch.max(scratch);
        self.combined = self.combined.max(add(scratch, host)?);
        Ok(())
    }

    fn finish(self, stage: &mut StageExtras<'a>) -> Result<()> {
        stage.plans.push(self.media);
        stage.largest_allocation_bytes = stage.largest_allocation_bytes.max(self.largest);
        stage.scratch_bytes = add(stage.scratch_bytes, self.scratch)?;
        let host = add(self.retained_host, self.combined - self.scratch)?;
        isize::try_from(host).map_err(|_| ExecutorError::Overflow("media host storage"))?;
        stage.host_bytes = add(stage.host_bytes, host)?;
        Ok(())
    }

    fn audio(
        &mut self,
        audio: &'a AudioConfig,
        backend: &impl InferenceOps,
        limit: u64,
        stage: &mut StageExtras<'a>,
    ) -> Result<u64> {
        let rows = audio
            .sequence
            .as_ref()
            .and_then(|s| s.config().max_position_embeddings)
            .map_or(limit, |n| n.min(limit));
        let bins = u64::from(audio.mel_bins);
        let stride = if audio.downsampler.is_some() { 8 } else { 1 };
        let frames = product(rows, stride)?;
        let frame_bytes = add(4 * bins, size_of::<Vec<f32>>() as u64)?;
        let input = product(frames, frame_bytes)?;
        self.phase(0, input)?;
        if audio.downsampler.is_none() && audio.sequence.is_none() && audio.projector.is_none() {
            // Direct mel uses only the root's bounded row upload.
            return Ok(0);
        }
        let replay = if !audio.causal {
            rows
        } else {
            u64::from(audio.downsampler.is_some())
        };
        let kept = if !audio.causal {
            frames
        } else if stride > 1 {
            frames.min(2 * stride - 1)
        } else {
            0
        };
        // Committed and private frame lists survive the numerical work.
        self.retained_host = product(2 * kept, frame_bytes)?;
        self.phase(0, add(input, product(frames, 4 * bins)?)?)?;
        let mut width = bins;
        if let Some(down) = audio.downsampler {
            width = u64::from(down.output_size);
            self.downsample(frames, bins, down.stem_channels.into(), width)?;
        }
        if let Some(plan) = &audio.sequence {
            stage.plans.push(plan.generic_plan());
            let edge = u64::from(audio.causal && audio.downsampler.is_some() && rows > 1);
            let run = nested::forward(plan, backend, rows, rows, audio.causal, edge)?;
            stage.history_bytes = add(run.history, run.pinned)?;
            stage.append_bytes = add(run.append, run.pinned)?;
            self.largest = self.largest.max(run.largest);
            self.phase(run.scratch, run.host)?;
        }
        if audio.projector.is_some() {
            self.require(&[Op::LayerNorm, Op::AddBias, Op::Gelu])?;
            let columns = |role: &str| {
                self.media
                    .requirements
                    .iter()
                    .find(|w| w.role == role)
                    .ok_or(ExecutorError::MissingRequiredTensor)?
                    .source_shape
                    .dim(0)
            };
            let hidden = columns("audio.projector.linear1.bias")?;
            let output = columns("audio.projector.linear2.bias")?;
            let input = self.slot(rows, width)?;
            let inner = self.slot(rows, hidden)?;
            let result = self.slot(rows, output)?;
            self.phase(2 * input + 3 * inner + 2 * result, 2 * input)?;
            self.phase(result, 2 * result)?;
            width = output;
        }
        // Projected host rows remain live through the paired root prefill.
        self.retained_host = add(self.retained_host, product(rows, 4 * width)?)?;
        Ok(replay)
    }

    fn downsample(&mut self, frames: u64, bins: u64, channels: u64, width: u64) -> Result<()> {
        self.caps.validate(DType::F32, Op::Conv2dStride2, 4, 0, 0)?;
        self.require(&[Op::Silu, Op::AddBias])?;
        let raw = self.slot(frames, bins)?;
        let first = self.slot(frames / 2, product(channels, bins.div_ceil(2))?)?;
        let mid = self.slot(frames / 4, product(channels, bins.div_ceil(4))?)?;
        let end = self.slot(frames / 8, product(channels, bins.div_ceil(8))?)?;
        let output = self.slot(frames / 8, width)?;
        // The first two convolutions share a fence. Pointwise transforms
        // keep the transposed input, pre-bias, biased and activated rows.
        self.phase(raw + first + mid, 2 * raw)?;
        self.phase(4 * mid, 3 * mid)?;
        self.phase(4 * end, 3 * end)?;
        self.phase(end + 2 * output, 3 * end)?;
        self.phase(output, 2 * output)
    }

    fn predictor(
        &mut self,
        config: &'a PredictorConfig,
        backend: &impl InferenceOps,
        limit: u64,
        stage: &mut StageExtras<'a>,
    ) -> Result<()> {
        self.require(&[
            Op::Add,
            Op::AddBias,
            Op::RectCopy2d,
            Op::Multiply,
            Op::RowRmsNorm,
        ])?;
        let books = u64::from(config.codebook_count);
        let width = u64::from(config.sequence.config().hidden_size);
        let vocab = u64::from(config.vocab_size);
        let root = self.slot(1, config.root_width.into())?;
        let row = self.slot(1, width)?;
        let span = self.slot(books, width)?;
        let scores = self.slot(books, vocab)?;
        let logits = self.slot(1, vocab)?;
        stage.generated_weight_bytes = 4 * width;
        stage.plans.push(config.sequence.generic_plan());
        let run = nested::forward(&config.sequence, backend, books, books, false, 0)?;
        self.largest = self.largest.max(run.largest);
        // Projection and embeddings stay on device between reveal passes.
        self.phase(root + 5 * span, 2 * root)?;
        self.phase(add(2 * span, run.scratch)?, run.host)?;
        let heads = add(5 * span + row + scores, product(books, logits)?)?;
        self.phase(heads, 2 * span)?;
        let candidates = product(vocab, size_of::<(u32, f64)>() as u64)?;
        self.phase(2 * span + scores, 2 * scores)?;
        self.phase(2 * span, add(scores, candidates)?)?;
        // Gathered rows and staged IDs live through each update or feedback fence.
        let id = if self.device { self.slot(1, 1)? } else { 0 };
        if let Some((_, updates)) = config.reveal_schedule.split_last()
            && let Some(&batch) = updates.iter().max()
        {
            self.phase(add(3 * span, product(batch.into(), row + id)?)?, scores)?;
        }
        self.phase(add(root, product(books, root + id)?)?, 2 * root)?;
        self.retain_codes(limit, books)
    }

    fn codec(
        &mut self,
        config: &'a CodecConfig,
        backend: &impl InferenceOps,
        limit: u64,
        stage: &mut StageExtras<'a>,
    ) -> Result<()> {
        let plan = config.sequence.as_ref().ok_or(ExecutorError::Unsupported(
            "paired decoder requires an independent sequence",
        ))?;
        let rows = u64::from(config.frame_stack);
        let ceiling = product(limit, rows)?;
        let context = plan
            .config()
            .max_position_embeddings
            .map_or(ceiling, |n| n.min(ceiling));
        let hop = u64::from(config.hop_length);
        product(context, hop)?;
        let books = u64::from(config.codebook_count);
        let fft = u64::from(config.n_fft);
        let width = u64::from(config.hidden_size);
        let coordinates = self.slot(books, config.fsq_dim.into())?;
        let mut input = coordinates;
        if config.levels.is_none() {
            self.require(&[Op::GatherRows])?;
            if self.device {
                input += self.slot(books, 1)?;
            }
            if books > 1 {
                self.require(&[Op::RectCopy2d])?;
                input += coordinates;
            }
        }
        if let Some(projection) = config.projection_size {
            input += self.projection(1, projection.into(), "codec.quant_proj.bias")?;
        }
        let hidden = self.projection(1, width, "codec.input_proj.bias")?;
        self.phase(input + hidden, 2 * coordinates.max(hidden))?;
        stage.plans.push(plan.generic_plan());
        // The first wholly trimmed frame has no committed decoder prefix.
        // Later ones may pin it alongside an unpublished predecessor.
        let trimmed = ((fft - hop) / 2 / hop).min(context);
        let pinned = trimmed.saturating_sub(rows) / rows * rows;
        let run = nested::forward(plan, backend, context, rows, true, pinned)?;
        stage.history_bytes = add(run.history, run.pinned)?;
        stage.append_bytes = run.append;
        self.largest = self.largest.max(run.largest);
        self.phase(run.scratch, run.host)?;
        let expanded = self.slot(rows, width)?;
        let bins = 2 * (fft / 2 + 1);
        let output = self.projection(rows, bins, "codec.output_proj.bias")?;
        self.phase(expanded + output, 2 * expanded)?;
        let spectrum = self.slot(rows, bins)?;
        let pcm = product(rows * hop, 2)?;
        self.phase(spectrum, 2 * spectrum)?;
        self.phase(0, add(spectrum, add(pcm, 2 * fft)?)?)?;
        // Transform tables and complex scratch (52), plus committed, staged
        // and writable overlap pairs (8 each) per transform point.
        self.retained_host = add(self.retained_host, 76 * fft)?;
        self.retain_codes(context / rows, books)
    }

    fn retain_codes(&mut self, frames: u64, books: u64) -> Result<()> {
        let frame = add(4 * books, size_of::<Vec<u32>>() as u64)?;
        let history = product(frames, frame)?;
        self.retained_host = add(self.retained_host, product(2, history)?)?;
        Ok(())
    }
}
