//! Incremental demand above the physical inventory. One transaction may hold
//! the committed prefix, unreported work and its replacement through a fence.

use minifield_engine_api::{
    BackendCapabilities, DType, ExecutorError, OperationKind as Op, Result,
};

use super::SynthesisPlan;
use crate::sequence::executor::{LAYERS_PER_STEP, PAGE_ROWS};

#[derive(Default)]
pub(crate) struct SynthesisDemand {
    pub(crate) base_bytes: u64,
    pub(crate) history_bytes: u64,
    pub(crate) append_bytes: u64,
    pub(crate) scratch_bytes: u64,
    pub(crate) largest_allocation_bytes: u64,
    largest_elements: u64,
}

fn sum(terms: &[u64]) -> Result<u64> {
    terms.iter().try_fold(0_u64, |total, &term| {
        total
            .checked_add(term)
            .ok_or(ExecutorError::Overflow("synthesis byte sum"))
    })
}

fn product(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b)
        .ok_or(ExecutorError::Overflow("synthesis extent"))
}

impl SynthesisDemand {
    pub(crate) fn total_bytes(&self) -> Result<u64> {
        sum(&[
            self.base_bytes,
            self.history_bytes,
            self.append_bytes,
            self.scratch_bytes,
        ])
    }

    fn buffer(&mut self, elements: u64, dtype: DType, scratch: bool) -> Result<u64> {
        u32::try_from(elements).map_err(|_| ExecutorError::Overflow("synthesis kernel index"))?;
        let bytes = product(elements, dtype.byte_width())?;
        // Reserve the native scratch bucket, not just the view into it.
        let bytes = if scratch {
            bytes.max(256).next_power_of_two()
        } else {
            bytes
        };
        isize::try_from(bytes).map_err(|_| ExecutorError::Overflow("synthesis buffer size"))?;
        self.largest_elements = self.largest_elements.max(elements);
        self.largest_allocation_bytes = self.largest_allocation_bytes.max(bytes);
        Ok(bytes)
    }

    fn retained(&mut self, rows: u64, width: u64) -> Result<u64> {
        self.buffer(product(rows, width)?, DType::F32, false)
    }

    fn slot(&mut self, rows: u64, width: u64) -> Result<u64> {
        self.buffer(product(rows, width)?, DType::F32, true)
    }

    // Full tile and possibly shorter tail can both outlive the recording.
    fn windows(&mut self, rows: u64, columns: u64, output: u64) -> Result<u64> {
        const TILE: u64 = 64;
        let tile = |this: &mut Self, n| -> Result<u64> {
            sum(&[this.slot(n, columns)?, 2 * this.slot(n, output)?])
        };
        let full = tile(self, rows.min(TILE))?;
        if rows <= TILE {
            return Ok(full);
        }
        sum(&[full, tile(self, TILE - 1)?])
    }

    fn causal(&mut self, plan: &SynthesisPlan) -> Result<()> {
        let config = plan.sequence.config();
        let context = config
            .max_position_embeddings
            .ok_or(ExecutorError::InvalidShape(
                "synthesis requires a bounded context",
            ))?;
        // Causal conditioning can be recorded in page-sized quanta. Complete
        // pages are shared; at most two old private tails overlap the next one.
        let rows = context.min(PAGE_ROWS);
        let depth = config.layers.len() as u64;
        let dim = u64::from(config.head_dim);
        let heads = u64::from(config.attention_heads);
        let width = u64::from(config.hidden_size);
        let inner = u64::from(config.effective_intermediate_size);
        let kv = dim * u64::from(config.key_value_heads);
        let scores = self.retained(1, config.vocab_size.into())?;
        let captured = self.retained(context, plan.conditioning.input_width.into())?;
        let ids = self.retained(context, 1)?;
        self.history_bytes = sum(&[
            product(2 * depth, self.retained(context, kv)?)?,
            captured,
            ids,
            scores,
            4,
        ])?;
        self.append_bytes = sum(&[
            product(4 * depth, self.retained(rows, kv)?)?,
            captured,
            ids,
            2 * scores,
            8,
        ])?;
        let hidden = self.slot(rows, width)?;
        let projection = self.slot(rows, plan.conditioning.intermediate_size.into())?;
        let conditioning = sum(&[
            2 * self.slot(rows, plan.conditioning.input_width.into())?,
            2 * projection,
            4 * hidden,
            self.slot(rows, 1)?,
        ])?;
        // Recorder slots persist across a slice. Backend rotation tables and
        // score or split-reduction storage can overlap for each queued layer.
        let queries = rows * heads;
        let per_layer = sum(&[
            2 * self.slot(rows, dim)?,
            self.slot(queries, context.max(8 * (dim + 2)))?,
        ])?;
        let forward = sum(&[
            8 * hidden,
            3 * self.slot(rows, inner)?,
            self.slot(rows, 1)?,
            5 * self.slot(1, width)?,
            3 * self.slot(1, inner)?,
            3 * self.slot(queries, dim)?,
            3 * self.slot(rows, kv)?,
            self.slot(queries, 1)?,
            2 * self.slot(context, kv)?,
            product(depth.min(LAYERS_PER_STEP as u64), per_layer)?,
        ])?;
        // Sampling retains a pinned read, host result and probability vector.
        self.scratch_bytes = conditioning.max(forward).max(4 * scores);
        Ok(())
    }

    fn flow_state(&mut self, plan: &SynthesisPlan, fresh: u64, pending: u64) -> Result<()> {
        let flow = &plan.flow;
        let encoder = &flow.encoder;
        let estimator = &flow.estimator;
        let width = u64::from(encoder.hidden_size);
        let hidden = u64::from(estimator.hidden_size);
        let rate = u64::from(flow.frames_per_code);
        let prompt = u64::from(plan.condition.prompt_codes);
        let frames = u64::from(plan.condition.prompt_frames);
        let history = u64::from(encoder.history_codes);
        let retained = u64::from(estimator.history_frames);
        let depth = u64::from(estimator.num_hidden_layers);
        let steps = u64::from(flow.solver.steps);
        let lanes = product(2 * steps, depth)?;
        let encoder_row = product(
            8 * width,
            sum(&[
                encoder.code_layers.into(),
                product(rate, encoder.frame_layers.into())?,
            ])?,
        )?;
        let estimator_row = product(8 * hidden, lanes)?;
        let tails = sum(&[
            self.retained(u64::from(encoder.lookahead_left_kernel - 1), width)?,
            self.retained(u64::from(encoder.upsample_kernel - 1), width)?,
            product(
                2 * lanes,
                self.retained(u64::from(estimator.conv_kernel - 1), hidden)?,
            )?,
        ])?;
        // One shared, centered relative-position table serves both rates.
        let memory = sum(&[frames, retained, product(fresh, rate)?])?;
        let positions = self.retained(product(2, memory)? - 1, width)?;
        let modulation = self.retained(steps, 9 * hidden)?;
        let output = self.retained(steps, 2 * hidden)?;
        let schedule = self.retained(steps + 1, 1)?;
        let speaker = self.retained(1, flow.feature_size.into())?;
        self.base_bytes = sum(&[
            product(prompt, encoder_row)?,
            product(frames, estimator_row)?,
            tails,
            positions,
            product(depth, modulation)?,
            output,
            schedule,
            speaker,
        ])?;
        // New-first trimming preserves only min(prompt, history) immutable
        // columns at the back. The entire front can become private. Allow one
        // straddling allocation; seal a split immutable suffix exactly once.
        self.history_bytes = sum(&[
            self.history_bytes,
            tails,
            product(history + fresh, encoder_row)?,
            product(
                sum(&[frames.max(retained), product(fresh, rate)?])?,
                estimator_row,
            )?,
        ])?;
        self.append_bytes = sum(&[
            self.append_bytes,
            product(2, tails)?,
            product(pending, encoder_row)?,
            product(product(pending, rate)?, estimator_row)?,
        ])?;
        let time = self.slot(steps, estimator.time_size.into())?;
        let projected = self.slot(steps, hidden)?;
        let setup = sum(&[2 * time, 3 * projected, self.slot(steps, 9 * hidden)?])?;
        let normalize = self.slot(1, flow.speaker_size.into())? + 2 * speaker;
        self.scratch_bytes = self
            .scratch_bytes
            .max(setup)
            .max(normalize)
            .max(2 * positions);
        Ok(())
    }

    fn flow_call(&mut self, plan: &SynthesisPlan, codes: u64, past: u64) -> Result<()> {
        let flow = &plan.flow;
        let encoder = &flow.encoder;
        let estimator = &flow.estimator;
        let width = u64::from(encoder.hidden_size);
        let hidden = u64::from(estimator.hidden_size);
        let rate = u64::from(flow.frames_per_code);
        let frames = product(codes, rate)?;
        let memory = product(past + codes, rate)?;
        let features = u64::from(flow.feature_size);
        let lookahead = u64::from(flow.lookahead);
        let input = self.slot(codes + lookahead, width)?;
        let rows = self.slot(frames, width)?;
        let relative = self.slot(product(2, memory)? - 1, width)?;
        let keys = self.slot(memory, width)?;
        let inner = self.slot(frames, encoder.intermediate_size.into())?;
        if product(frames, encoder.num_attention_heads.into())? > i32::MAX as u64
            || frames > u64::from(u16::MAX)
        {
            return Err(ExecutorError::ResourceLimit("synthesis attention grid"));
        }
        let right = self.windows(codes, (lookahead + 1) * width, width)?;
        let left = self.windows(
            codes,
            u64::from(encoder.lookahead_left_kernel) * width,
            width,
        )?;
        let up = self.windows(frames, u64::from(encoder.upsample_kernel) * width, width)?;
        let front = sum(&[4 * input, 3 * rows, right.max(left).max(up)])?;
        let attention = sum(&[6 * rows, 2 * keys, 2 * relative])?;
        let feed_forward = sum(&[4 * rows, 2 * inner])?;
        let mean = self.slot(frames, features)?;
        let feature_peak = front.max(attention).max(feed_forward);
        // Guidance lanes run serially. The first velocity, current state,
        // mean, zero condition and guided update survive the second lane.
        let state = self.slot(frames, hidden)?;
        let packed = self.slot(frames, 4 * features)?;
        let cache = self.slot(memory, hidden)?;
        let queries = product(frames, estimator.num_attention_heads.into())?;
        let scores = self.slot(queries, memory)?;
        let attention = sum(&[7 * state, 2 * cache, scores])?;
        let kernel = u64::from(estimator.conv_kernel);
        let convolution = sum(&[
            5 * state,
            self.slot(frames + kernel - 1, hidden)?,
            self.windows(frames, kernel * hidden, hidden)?,
        ])?;
        let feed_forward = sum(&[
            4 * state,
            2 * self.slot(frames, estimator.intermediate_size.into())?,
        ])?;
        let estimate = attention
            .max(convolution)
            .max(feed_forward)
            .max(packed + 2 * state);
        let work = sum(&[6 * mean, estimate])?;
        self.scratch_bytes = self.scratch_bytes.max(feature_peak + 2 * mean).max(work);
        Ok(())
    }

    fn waveform(&mut self, plan: &SynthesisPlan, frames: u64) -> Result<()> {
        let wave = &plan.harmonic;
        let hop = u64::from(wave.frame_hop);
        let bands = u64::from(wave.input_size);
        let delay = u64::from(wave.delay);
        let history = u64::from(wave.history);
        let pitch_left = u64::from(wave.pitch_left);
        let pitch_right = u64::from(wave.pitch_right);
        let block = frames.min(wave.block_frames.into());
        let mel = (history + delay).max(pitch_left + pitch_right);
        let source = history + u64::from(wave.decoder_right);
        let partials = u64::from(wave.oscillator.partials);
        let phase = self.buffer(8 * partials, DType::U8, false)?;
        let tails = sum(&[
            self.retained(mel, bands)?,
            self.retained(source, hop)?,
            phase,
        ])?;
        let fft = u64::from(wave.spectral.fft_size);
        self.base_bytes = sum(&[self.base_bytes, self.retained(fft, 3)?])?;
        self.history_bytes = sum(&[self.history_bytes, tails])?;
        // The first nonfinal pad replaces the withheld delay. A final drain
        // can emit both the entire residue and the preceding delayed suffix.
        let samples = product(frames + delay, hop)?;
        let pcm = product(samples, 2)?;
        isize::try_from(pcm).map_err(|_| ExecutorError::Overflow("synthesis PCM extent"))?;
        self.append_bytes = sum(&[self.append_bytes, 2 * tails, pcm])?;
        let advance = block.max(pitch_right);
        let pitch_rows = pitch_left + advance;
        let precise = product(pitch_rows, u64::from(wave.pitch.width) * 8)?;
        let pitch = self.buffer(precise, DType::U8, true)?;
        let excitation = self.slot(product(advance, hop)?, partials)?;
        let mixed = self.slot(advance, hop)?;
        let generator = (2 * pitch).max(excitation + 2 * mixed) + self.slot(pitch_rows, 1)?;
        let suffix = source + advance;
        let cols = product(suffix, wave.spectral_rate.into())? + 1;
        let spectrum = self.slot(cols, fft + 2)?;
        let signal = self.slot(suffix, hop)?;
        let pipeline = self.stages(plan, suffix)?;
        let decoder = sum(&[signal, spectrum, pipeline.max(spectrum + 3 * signal)])?;
        let work = sum(&[
            2 * self.slot(frames, bands)?,
            self.slot(mel + block, bands)?,
            generator.max(decoder),
        ])?;
        self.scratch_bytes = self.scratch_bytes.max(work);
        Ok(())
    }

    fn stages(&mut self, plan: &SynthesisPlan, frames: u64) -> Result<u64> {
        let wave = &plan.harmonic;
        let mut rows = frames;
        let mut width = u64::from(wave.width);
        let mut previous = self.slot(rows, width)?;
        let bins = u64::from(wave.spectral.fft_size) + 2;
        let input = u64::from(wave.input_size) * u64::from(wave.input_right_kernel);
        let mut peak = previous + self.windows(rows, input, width)?;
        let bank = wave
            .bank_kernels
            .iter()
            .copied()
            .max()
            .ok_or(ExecutorError::InvalidShape("empty waveform residual bank"))?;
        for stage in &wave.stages {
            rows = sum(&[
                product(rows, stage.repeat.into())?,
                stage.reflect_left.into(),
            ])?;
            let output = u64::from(stage.width);
            let current = self.slot(rows, output)?;
            let up = self.windows(rows, width * u64::from(stage.up_kernel), output)?;
            let source = self.windows(rows, bins * u64::from(stage.source_kernel), output)?;
            let kernel = u64::from(bank.max(stage.source_bank_kernel));
            let residual = self.windows(rows, output * kernel, output)?;
            // Serialize banks, retaining the common input, running sum, skip,
            // two alternating activations and a distinct residual destination.
            peak = peak.max(2 * previous + 2 * current + up);
            peak = peak.max(6 * current + source.max(residual));
            previous = current;
            width = output;
        }
        Ok(peak.max(
            2 * previous + self.windows(rows, width * u64::from(wave.output_left_kernel), bins)?,
        ))
    }
}

impl SynthesisPlan {
    pub(crate) fn demand(&self) -> Result<SynthesisDemand> {
        let mut demand = SynthesisDemand::default();
        let chunk = u64::from(self.stream.chunk_codes);
        let residue = chunk + u64::from(self.flow.lookahead) - 1;
        let rate = u64::from(self.flow.frames_per_code);
        // Initial prefix and every subsequent retained queue are below threshold.
        let pending = residue + u64::from(self.sampling.max_draws - 1);
        let queue = demand.retained(pending, 1)?;
        demand.causal(self)?;
        demand.history_bytes = sum(&[demand.history_bytes, queue])?;
        demand.append_bytes = sum(&[demand.append_bytes, 2 * queue])?;
        // Every prior non-emitting call fits in the decoder delay. The first
        // emitting call can be the larger final residue, not just a chunk.
        let delay = u64::from(self.harmonic.delay).div_ceil(rate);
        demand.flow_state(self, residue, pending.min(residue + delay))?;
        demand.flow_call(self, self.condition.prompt_codes.into(), 0)?;
        let past =
            u64::from(self.condition.prompt_codes) + u64::from(self.flow.encoder.history_codes);
        demand.flow_call(self, residue, past)?;
        demand.waveform(self, product(residue, rate)?)?;
        demand.total_bytes()?;
        Ok(demand)
    }

    pub(crate) fn validate_device(&self, caps: BackendCapabilities) -> Result<()> {
        let precision = caps.precision;
        if !caps.supports_nonblocking_completion
            || [
                precision.weights,
                precision.activations,
                precision.cache,
                precision.accumulation,
            ]
            .into_iter()
            .any(|dtype| dtype != DType::F32)
        {
            return Err(ExecutorError::Unsupported(
                "synthesis requires nonblocking F32 execution",
            ));
        }
        for &op in OPERATIONS {
            caps.validate(DType::F32, op, 2, 0, 0)?;
        }
        let demand = self.demand()?;
        caps.validate(
            DType::U8,
            Op::PreciseTemporal,
            2,
            demand.largest_elements,
            demand.largest_allocation_bytes,
        )
    }
}

const OPERATIONS: &[Op] = &[
    Op::Copy,
    Op::RectCopy2d,
    Op::CopyF32Span,
    Op::PrefixMinRows,
    Op::GatherRows,
    Op::GatherColumns,
    Op::Argmax,
    Op::Linear,
    Op::Add,
    Op::AddBias,
    Op::ScaledAdd,
    Op::RowRmsNorm,
    Op::AddRowRmsNorm,
    Op::Rotary,
    Op::GroupedQueryAttention,
    Op::SwiGlu,
    Op::LayerNorm,
    Op::Relu,
    Op::Silu,
    Op::NormalizeRows,
    Op::TemporalWindows,
    Op::RelativeAttention,
    Op::CrossAttention,
    Op::ModulateRows,
    Op::SignalRows,
    Op::PreciseTemporal,
    Op::HarmonicSource,
    Op::CenteredSpectrum,
    Op::CenteredWaveform,
];

#[cfg(test)]
mod tests {
    use minifield_engine_api::OperationSet;

    use super::*;
    use crate::session::fixtures;

    #[test]
    fn synthesis_inventory_requires_native_operations_and_peak_allocation() -> Result<()> {
        let bundle = fixtures::Fixture::text()
            .synthesis()
            .plan(fixtures::options().loader)?;
        let plan = bundle
            .synthesis
            .ok_or(ExecutorError::MissingRequiredTensor)?;
        let mut caps = fixtures::backend().borrow().capabilities();
        caps.max_allocation_bytes = plan.demand()?.largest_allocation_bytes;
        plan.validate_device(caps)?;
        caps.max_allocation_bytes -= 1;
        assert!(matches!(
            plan.validate_device(caps),
            Err(ExecutorError::ResourceLimit(_))
        ));
        caps.max_allocation_bytes += 1;
        let supported = caps.operations;
        for missing in [Op::PreciseTemporal, Op::CopyF32Span, Op::PrefixMinRows] {
            caps.operations = OPERATIONS
                .iter()
                .copied()
                .filter(|&op| op != missing)
                .fold(OperationSet::empty(), OperationSet::with);
            assert!(matches!(
                plan.validate_device(caps),
                Err(ExecutorError::Unsupported(_))
            ));
        }
        caps.operations = supported;
        caps.precision.cache = DType::U8;
        assert!(matches!(
            plan.validate_device(caps),
            Err(ExecutorError::Unsupported(_))
        ));
        Ok(())
    }
}
