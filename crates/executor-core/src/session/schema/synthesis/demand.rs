//! Incremental demand above the physical inventory. One transaction may hold
//! the committed prefix, unreported work and its replacement through a fence.

use minifield_engine_api::{
    BackendCapabilities, BackendKind, DType, ExecutorError, GqaSpec, InferenceOps,
    OperationKind as Op, Result,
};

use super::SynthesisPlan;
use crate::sequence::executor::{LAYERS_PER_STEP, PAGE_ROWS};

#[derive(Default)]
pub(crate) struct SynthesisDemand {
    // Exact immutable device cache owned after successful preparation.
    pub(crate) base_bytes: u64,
    pub(crate) history_bytes: u64,
    pub(crate) append_bytes: u64,
    pub(crate) largest_allocation_bytes: u64,
    pub(super) host_bytes: u64,
    largest_elements: u64,
    prepare: Peak,
    run: Peak,
    increments: u64,
    run_host: u64,
}

// Temporary F32 elements for one estimator attention call. Every block
// fences before the next, including between the two guidance lanes.
enum Workspace {
    Host(u64),
    Device(u64),
}

// Device, host and aggregate admission can peak at different stages.
#[derive(Default)]
struct Peak {
    device: u64,
    host: u64,
    combined: u64,
}

impl Peak {
    fn include(&mut self, device: u64, host: u64) -> Result<()> {
        self.device = self.device.max(device);
        self.host = self.host.max(host);
        self.combined = self.combined.max(sum(&[device, host])?);
        Ok(())
    }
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
        let run = sum(&[
            self.history_bytes,
            self.append_bytes,
            self.run_host,
            self.run.combined,
        ])?;
        sum(&[
            self.base_bytes,
            self.increments,
            self.prepare.combined.max(run),
        ])
    }

    pub(crate) fn device_bytes(&self) -> Result<u64> {
        let run = sum(&[self.history_bytes, self.append_bytes, self.run.device])?;
        sum(&[self.base_bytes, self.prepare.device.max(run)])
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

    fn causal(&mut self, plan: &SynthesisPlan) -> Result<u64> {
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
        let ids = product(context, 4)?;
        self.history_bytes = sum(&[
            product(2 * depth, self.retained(context, kv)?)?,
            captured,
            scores,
            4,
        ])?;
        self.append_bytes = sum(&[
            product(4 * depth, self.retained(rows, kv)?)?,
            captured,
            2 * scores,
            8,
        ])?;
        let hidden = self.slot(rows, width)?;
        let projection = self.slot(rows, plan.conditioning.intermediate_size.into())?;
        let conditioning = sum(&[
            self.slot(rows, plan.conditioning.input_width.into())?,
            // Distinct pre-bias outputs when the two projection widths differ.
            3 * projection,
            6 * hidden,
            // The plain suffix has its own gather and ID allocation.
            self.slot(2, width)?,
            self.slot(rows, 1)?,
            self.slot(2, 1)?,
        ])?;
        // Recorder slots persist across a slice. Backend rotation tables and
        // score or split-reduction storage can overlap for each queued layer.
        let mut forward = |rows| {
            let queries = rows * heads;
            let per_layer = sum(&[
                2 * self.slot(rows, dim)?,
                self.slot(queries, context.max(8 * (dim + 2)))?,
            ])?;
            sum(&[
                8 * self.slot(rows, width)?,
                3 * self.slot(rows, inner)?,
                self.slot(rows, 1)?,
                5 * self.slot(1, width)?,
                3 * self.slot(1, inner)?,
                3 * self.slot(queries, dim)?,
                3 * self.slot(rows, kv)?,
                self.slot(queries, 1)?,
                2 * self.slot(context, kv)?,
                product(depth.min(LAYERS_PER_STEP as u64), per_layer)?,
            ])
        };
        let first = forward(rows)?;
        let later = forward(1)?;
        // A fragmented page gathers a contiguous ID list, its F32 conversion
        // and encoded upload. The forward then retains its activation slots
        // through readback. Later draws also keep the F64 masses and codes.
        self.run.include(conditioning, 12 * rows)?;
        self.run.include(first, 2 * scores)?;
        let draws = u64::from(plan.sampling.max_draws - 1);
        let codes = 4 * draws.max(4).next_power_of_two();
        let masses = 8 * u64::from(config.vocab_size.max(4));
        self.run
            .include(later, sum(&[codes, masses, 2 * scores])?)?;
        Ok(ids)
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
        let left = u64::from(encoder.lookahead_left_kernel - 1);
        let up = u64::from(encoder.upsample_kernel - 1);
        let conv = u64::from(estimator.conv_kernel - 1);
        let mut tail_bytes = |codes, repeated, features| {
            sum(&[
                self.retained(codes, width)?,
                self.retained(repeated, width)?,
                product(2 * lanes, self.retained(features, hidden)?)?,
            ])
        };
        let tails = tail_bytes(left, up, conv)?;
        // Zero padding before the prompt isn't physically stored.
        let prompt_tails = tail_bytes(left.min(prompt), up.min(frames), conv.min(frames))?;
        // One shared, centered relative-position table serves both rates.
        let memory = plan.position_capacity()?;
        let positions = self.retained(product(2, memory)? - 1, width)?;
        // Time projections are split into individual channel vectors.
        let vector = self.retained(1, hidden)?;
        let modulation = product(9 * steps, vector)?;
        let output = product(2 * steps, vector)?;
        let speaker = self.retained(1, flow.feature_size.into())?;
        self.base_bytes = sum(&[
            product(prompt, encoder_row)?,
            product(frames, estimator_row)?,
            prompt_tails,
            positions,
            product(depth, modulation)?,
            output,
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
        // Prompt IDs (including wraparound) survive speaker, time and
        // position setup. Each upload has both F32 and encoded host data.
        self.increments = 4 * steps;
        let ids = 4 * (prompt + u64::from(flow.lookahead));
        self.prepare.include(0, ids + 2 * positions)?;
        // A single time step records all blocks, sharing the pre-bias slot.
        let setup = sum(&[
            self.slot(1, estimator.time_size.into())?,
            5 * self.slot(1, hidden)?,
            product(depth + 1, self.slot(1, 9 * hidden)?)?,
            2 * self.slot(1, 2 * hidden)?,
        ])?;
        let normalize =
            2 * self.slot(1, flow.speaker_size.into())? + self.slot(1, flow.feature_size.into())?;
        self.prepare.include(normalize, ids)?;
        self.prepare
            .include(setup, ids + 4 + 8 * u64::from(estimator.time_size))
    }

    fn flow_call(
        &mut self,
        plan: &SynthesisPlan,
        codes: u64,
        past: u64,
        aggregate: u64,
        workspace: &impl Fn(u64, u64, GqaSpec) -> Result<Workspace>,
    ) -> Result<()> {
        let flow = &plan.flow;
        let encoder = &flow.encoder;
        let estimator = &flow.estimator;
        let width = u64::from(encoder.hidden_size);
        let hidden = u64::from(estimator.hidden_size);
        let rate = u64::from(flow.frames_per_code);
        let frames = product(codes, rate)?;
        let memory = product(past + codes, rate)?;
        let features = u64::from(flow.feature_size);
        // Prompt finiteness is checked by reducing each feature row to an
        // exactly representable F32 index before reducing across frames.
        if features > 1 << 24 {
            return Err(ExecutorError::Unsupported(
                "flow feature width exceeds exact device argmax range",
            ));
        }
        let lookahead = u64::from(flow.lookahead);
        let input = self.slot(codes + lookahead, width)?;
        let embedding = 6 * input + self.slot(codes + lookahead, 1)?;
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
        // Concatenating a retained tail can need more rows than the fresh
        // call, even when all temporal projections fit a single tile.
        let joined = self
            .slot(codes + u64::from(encoder.lookahead_left_kernel - 1), width)?
            .max(self.slot(frames + u64::from(encoder.upsample_kernel - 1), width)?);
        let front = sum(&[
            4 * input,
            3 * rows,
            right.max(left).max(up),
            joined,
            relative,
        ])?;
        let attention = sum(&[10 * rows, 2 * keys, 2 * relative])?;
        let feed_forward = sum(&[5 * rows, 3 * inner, relative])?;
        let mean = self.slot(frames, features)?;
        let feature_peak = embedding.max(front).max(attention).max(feed_forward);
        // Guidance lanes run serially. The first velocity, current state,
        // mean, zero condition and guided update survive the second lane.
        let state = self.slot(frames, hidden)?;
        let packed = self.slot(frames, 4 * features)?;
        let cache = self.slot(memory, hidden)?;
        let heads = estimator.num_attention_heads;
        let spec = GqaSpec::new(heads, heads, estimator.head_dim)?;
        let (scores, staging) = match workspace(frames, memory, spec)? {
            Workspace::Host(n) => (0, self.buffer(n, DType::F32, false)?),
            Workspace::Device(0) => (0, 0),
            Workspace::Device(n) => (self.slot(1, n)?, 0),
        };
        // Sealing a split suffix can briefly keep an extra fresh K/V pair.
        let seal = past > 0 && estimator.history_frames > plan.condition.prompt_frames;
        let attention = sum(&[7 * state, 2 * cache, scores, 2 * state * u64::from(seal)])?;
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
        // Prompt IDs include wraparound; later windows stage threshold IDs.
        // The solver starts after the ID upload, but any aggregate PCM stays.
        let (peak, ids) = if past == 0 {
            (&mut self.prepare, codes + lookahead)
        } else {
            (&mut self.run, codes + 1)
        };
        peak.include(feature_peak + 2 * mean, sum(&[aggregate, 12 * ids])?)?;
        peak.include(work, aggregate)?;
        if staging != 0 {
            peak.include(6 * mean + attention, sum(&[aggregate, staging])?)?;
        }
        Ok(())
    }

    fn waveform(&mut self, plan: &SynthesisPlan, frames: u64, pending_frames: u64) -> Result<u64> {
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
        let coefficients = self.retained(fft, 3)?;
        self.base_bytes = sum(&[self.base_bytes, coefficients])?;
        self.prepare.include(0, 2 * coefficients)?;
        self.history_bytes = sum(&[self.history_bytes, tails])?;
        // A single publication aggregates all chunks and the final drain.
        // Its destination and the current call's PCM live simultaneously.
        let aggregate = product(sum(&[pending_frames, 2 * delay])?, 2 * hop)?;
        let call = product(frames + delay, 2 * hop)?;
        // The empty drain releases both right contexts. The terminal F32
        // slice and its pin overlap the two already reserved PCM buffers.
        let readback = product(block.max(delay), 8 * hop)?;
        self.append_bytes = sum(&[self.append_bytes, 2 * tails])?;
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
        self.run.include(work, sum(&[aggregate, call, readback])?)?;
        Ok(aggregate)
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
        // Without a backend, allow for a materialized score matrix.
        self.estimate(|rows, memory, spec| {
            let queries = product(rows, spec.query_heads().heads().into())?;
            Ok(Workspace::Device(product(queries, memory)?))
        })
    }

    pub(in crate::session) fn device_demand(
        &self,
        device: &impl InferenceOps,
    ) -> Result<SynthesisDemand> {
        let host = device.identity().kind == BackendKind::Cpu;
        let demand = self.estimate(|rows, memory, spec| {
            let elements = device.cross_gqa_workspace(rows, memory, spec)?;
            Ok(if host {
                Workspace::Host(elements)
            } else {
                Workspace::Device(elements)
            })
        })?;
        demand.validate_device(device.capabilities())?;
        Ok(demand)
    }

    fn estimate(
        &self,
        workspace: impl Fn(u64, u64, GqaSpec) -> Result<Workspace>,
    ) -> Result<SynthesisDemand> {
        let mut demand = SynthesisDemand::default();
        let chunk = u64::from(self.stream.chunk_codes);
        let residue = chunk + u64::from(self.flow.lookahead) - 1;
        let rate = u64::from(self.flow.frames_per_code);
        // Initial prefix and every subsequent retained queue are below threshold.
        let pending = residue + u64::from(self.sampling.max_draws - 1);
        let queue = product(pending, 4)?;
        let marks = demand.causal(self)?;
        // Draining a committed queue does not shrink its capacity. Its
        // replacement and the original marked IDs survive until publication.
        demand.run_host = sum(&[2 * marks, 2 * queue])?;
        demand.flow_state(self, residue, pending)?;
        let prompt = u64::from(self.condition.prompt_codes);
        demand.flow_call(self, prompt, 0, 0, &workspace)?;
        let aggregate = demand.waveform(self, product(residue, rate)?, product(pending, rate)?)?;
        let past = prompt + u64::from(self.flow.encoder.history_codes);
        demand.flow_call(self, residue, past, aggregate, &workspace)?;
        let run = sum(&[marks, 2 * queue, demand.run.host])?;
        demand.host_bytes = sum(&[demand.increments, demand.prepare.host.max(run)])?;
        demand.total_bytes()?;
        Ok(demand)
    }
}

impl SynthesisDemand {
    fn validate_device(&self, caps: BackendCapabilities) -> Result<()> {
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
        caps.validate(
            DType::U8,
            Op::PreciseTemporal,
            2,
            self.largest_elements,
            self.largest_allocation_bytes,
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
    fn synthesis_inventory_charges_aggregate_and_last_waveform_together() -> Result<()> {
        // Keep the host budget above the header but below device demand.
        let mut fixture = fixtures::Fixture::text().synthesis();
        let config = &mut fixture.config["causal_synthesis"];
        config["sequence"]["max_position_embeddings"] = 3100.into();
        config["sampling"]["max_draws"] = 3001.into();
        // Five queued codes, 3000 returned, three frames per code, four
        // delayed frames, twelve samples per frame. The last call can hold
        // five codes and its own delayed suffix alongside the aggregate.
        let aggregate = (3005 * 3 + 8) * 12 * 2;
        let call = (5 * 3 + 4) * 12 * 2;
        fixture.config["harmonic"]["block_frames"] = 12.into();
        let readback = 12 * 12 * 8;
        let mut limits = fixtures::options().loader;
        limits.max_retained_host_bytes = aggregate + call + readback + (3100 + 2 * 3005 + 2) * 4;
        fixture.clone().plan(limits)?;
        limits.max_retained_host_bytes -= 1;
        assert!(matches!(
            fixture.plan(limits),
            Err(ExecutorError::ResourceLimit(_))
        ));
        Ok(())
    }

    #[test]
    fn synthesis_inventory_bounds_staging_and_score_readback_before_upload() -> Result<()> {
        let mut limits = fixtures::options().loader;
        let mut plan = fixtures::Fixture::text()
            .synthesis()
            .plan(limits)?
            .synthesis
            .ok_or(ExecutorError::MissingRequiredTensor)?;
        let mut boundary = |plan: &SynthesisPlan, bytes| -> Result<()> {
            limits.max_retained_host_bytes = bytes;
            plan.validate(limits)?;
            limits.max_retained_host_bytes -= 1;
            assert!(matches!(
                plan.validate(limits),
                Err(ExecutorError::ResourceLimit(_))
            ));
            Ok(())
        };
        // Enlarge only the geometry, without constructing the backing tables.
        let mut config = plan.sequence.config().clone();
        config.vocab_size = 786_432;
        config.layers.push(crate::LayerKind::FullAttention);
        config.raw_intermediate_size = 32_768;
        config.effective_intermediate_size = 32_768;
        plan.sequence = crate::ModelWeightPlan::for_component(
            config,
            "causal_synthesis.sequence.",
            crate::WeightFormat::Dense,
            &std::collections::HashMap::new(),
        )?;
        plan.sampling.eos_token_id = 786_431;
        plan.flow.vocab_size = 786_431;
        // Scores, pin and F64 masses coexist with four draws, two queues,
        // marked IDs and time increments. Preparation is a separate peak.
        boundary(&plan, 16 * 786_432 + 4 * (4 + 2 * 9 + 96 + 2))?;
        let demand = plan.demand()?;
        let retained = demand.base_bytes + demand.history_bytes + demand.append_bytes;
        // A full prompt page keeps three FFN matrices during score readback.
        assert!(demand.total_bytes()? >= retained + 3 * 32 * 32_768 * 4 + 8 * 786_432);
        assert!(demand.device_bytes()? >= retained + 3 * 32 * 32_768 * 4);
        assert!(demand.total_bytes()? >= demand.device_bytes()? + 8 * 786_432);

        plan.flow.encoder.history_codes = 100_000;
        plan.flow.estimator.history_frames = 300_000;
        plan.condition.flow_noise_frames = 300_024;
        boundary(&plan, (2 * 300_024 - 1) * 4 * 8 + (3 + 2 + 2) * 4)
    }

    #[test]
    fn synthesis_inventory_admits_staged_attention_below_score_matrix_budget() -> Result<()> {
        let mut plan = fixtures::Fixture::text()
            .synthesis()
            .plan(fixtures::options().loader)?
            .synthesis
            .ok_or(ExecutorError::MissingRequiredTensor)?;
        // A long prompt dominates the score matrix, not the later chunks.
        plan.condition.prompt_codes = 128;
        plan.condition.prompt_frames = 384;
        plan.condition.flow_noise_frames = 423;
        plan.flow.estimator.head_dim = 32;
        plan.flow.estimator.hidden_size = 64;
        let backend = fixtures::backend();
        let device = backend.borrow();
        let full = plan.demand()?;
        let staged = plan.device_demand(&*device)?;
        let mut caps = device.capabilities();
        caps.max_allocation_bytes = staged.largest_allocation_bytes;
        staged.validate_device(caps)?;
        assert!(matches!(
            full.validate_device(caps),
            Err(ExecutorError::ResourceLimit(_))
        ));
        assert!(staged.device_bytes()? < full.device_bytes()?);
        let staging = (384 * 64 + 384) * 4;
        assert!(full.host_bytes < staging && staged.host_bytes >= staging);
        Ok(())
    }

    #[test]
    fn synthesis_inventory_requires_native_operations_and_peak_allocation() -> Result<()> {
        let bundle = fixtures::Fixture::text()
            .synthesis()
            .plan(fixtures::options().loader)?;
        let plan = bundle
            .synthesis
            .ok_or(ExecutorError::MissingRequiredTensor)?;
        let backend = fixtures::backend();
        let device = backend.borrow();
        let mut caps = device.capabilities();
        let demand = plan.device_demand(&*device)?;
        caps.max_allocation_bytes = demand.largest_allocation_bytes;
        demand.validate_device(caps)?;
        caps.max_allocation_bytes -= 1;
        assert!(matches!(
            demand.validate_device(caps),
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
                demand.validate_device(caps),
                Err(ExecutorError::Unsupported(_))
            ));
        }
        caps.operations = supported;
        caps.precision.cache = DType::U8;
        assert!(matches!(
            demand.validate_device(caps),
            Err(ExecutorError::Unsupported(_))
        ));
        Ok(())
    }
}
