//! Staged prediction: validate endpoints, run the admitted session, then publish once.

use std::{
    cell::Cell,
    io::{self, Write},
};

use minifield_engine_api::{CompletionPoll, EncoderOps};
use minifield_executor_core::{
    codec::write_wav_i16,
    session::{
        GenerateParams, InputChunk, OutputChunk, OutputKind, ResidentModel, Sampling, Session,
        SessionStep,
    },
};
use minifield_runtime_telemetry::{Measurement, Mode};
use minifield_text_generation::{
    GenerationError, GenerationPolicy, GenerationProgress, GenerationRequest, GenerationResult,
    StopReason, generate_observed,
};
use minifield_text_tokenizer::{EncodeOptions, Tokenizer};

use crate::{CliError, CliOptions, InputKind, MAX_PENDING_POLLS, OutputFormat, Request};

/// Model output before wire serialization. Both audio formats carry the same samples.
#[derive(Debug, PartialEq)]
pub enum Prediction {
    Text(GenerationResult),
    Tokens(Vec<u32>),
    Logits(Vec<f32>),
    Classes(Vec<f32>),
    Pcm { samples: Vec<i16>, sample_rate: u32 },
}

impl CliOptions {
    pub(super) fn mode(&self) -> Mode {
        match self.output {
            OutputFormat::Text | OutputFormat::Tokens => Mode::Autoregressive,
            // A conditioned unit is one prediction, not greedy root-token decoding.
            OutputFormat::Pcm | OutputFormat::Wav
                if !matches!(self.input, InputKind::Codes | InputKind::Chunks) =>
            {
                Mode::Autoregressive
            }
            _ => Mode::SingleStep,
        }
    }

    fn params(&self) -> Result<GenerateParams, CliError> {
        let output = match self.output {
            OutputFormat::Text | OutputFormat::Tokens => OutputKind::Tokens,
            OutputFormat::Logits => OutputKind::Logits,
            OutputFormat::Classes => OutputKind::Classes,
            OutputFormat::Pcm | OutputFormat::Wav if self.input == InputKind::Chunks => {
                OutputKind::ConditionedPcm { min_steps: 0 }
            }
            OutputFormat::Pcm | OutputFormat::Wav => OutputKind::Pcm,
        };
        let advance = self.mode() == Mode::Autoregressive
            || matches!(output, OutputKind::ConditionedPcm { .. });
        let max_steps = if advance {
            Some(
                u64::try_from(self.max_output_tokens)
                    .map_err(|_| CliError::Limit("step limit exceeds u64".into()))?,
            )
        } else if self.output == OutputFormat::Logits {
            Some(1)
        } else {
            None
        };
        Ok(GenerateParams {
            output,
            max_steps,
            sampling: Sampling {
                seed: self.seed,
                ..Sampling::default()
            },
            advance,
            finish: matches!(self.output, OutputFormat::Pcm | OutputFormat::Wav),
        })
    }

    fn check_endpoints<B: EncoderOps>(&self, model: &ResidentModel<B>) -> Result<(), CliError> {
        let capabilities = model.capabilities();
        let input = match self.input {
            InputKind::Text | InputKind::Tokens => Some("tokens"),
            InputKind::Mel | InputKind::MelTokens => Some("mel"),
            InputKind::Codes => Some("codes"),
            // Numeric admission checks every endpoint in input order.
            InputKind::Embeddings | InputKind::Chunks => None,
        };
        let output = match self.output {
            OutputFormat::Text | OutputFormat::Tokens => "tokens",
            OutputFormat::Logits => "logits",
            OutputFormat::Classes => "classes",
            OutputFormat::Pcm | OutputFormat::Wav if self.input == InputKind::Chunks => {
                "conditioned_pcm"
            }
            OutputFormat::Pcm | OutputFormat::Wav => "pcm",
        };
        if input.is_some_and(|name| !capabilities.inputs.contains(&name))
            || !capabilities.outputs.contains(&output)
            || (self.input == InputKind::MelTokens && !capabilities.inputs.contains(&"tokens"))
        {
            return Err(CliError::Prediction(
                "model does not declare the requested input and output",
            ));
        }
        if self.output == OutputFormat::Wav {
            let rate = capabilities
                .sample_rate
                .ok_or(CliError::Prediction("missing audio sample rate"))?;
            rate.checked_mul(2)
                .ok_or_else(|| CliError::Limit("WAV byte rate exceeds u32".into()))?;
        }
        if output == "pcm"
            && self.input != InputKind::Codes
            && !capabilities.outputs.contains(&"codes")
        {
            return Err(CliError::Prediction(
                "audio synthesis from conditioning requires a code predictor",
            ));
        }
        Ok(())
    }
}

fn tokenizer(value: Option<&Tokenizer>) -> Result<&Tokenizer, CliError> {
    value.ok_or(CliError::Prediction("text requires a tokenizer"))
}

fn prompt(input: &[u8]) -> Result<&str, CliError> {
    std::str::from_utf8(input).map_err(|_| CliError::InvalidUtf8Prompt)
}

fn prepare_input<B: EncoderOps>(
    session: &mut Session<B>,
    model: &ResidentModel<B>,
    options: &CliOptions,
    text: Option<&Tokenizer>,
    request: Request,
    measurement: &mut Measurement,
) -> Result<(InputChunk, Option<Vec<u32>>), CliError> {
    let input = match request {
        Request::Raw(bytes) => bytes,
        Request::Numeric(request) => {
            let (earlier, last) = request.admit(model, measurement)?;
            if options.input == InputKind::Chunks
                && matches!(options.output, OutputFormat::Pcm | OutputFormat::Wav)
            {
                let steps = u32::try_from(options.max_output_tokens)
                    .map_err(|_| CliError::Limit("draw limit exceeds u32".into()))?;
                check_audio_size(options, session.conditioned_pcm_limit(steps)?)?;
            }
            for chunk in earlier {
                session.prefill(chunk)?;
                measurement.error_code = "execution_failed";
                finish_prefill(session)?;
            }
            return Ok((last, None));
        }
    };
    let input = input.as_slice();
    let chunk = match options.input {
        InputKind::Text => {
            let ids = tokenizer(text)?.encode(
                prompt(input)?,
                EncodeOptions {
                    add_special_tokens: options.add_bos,
                },
            )?;
            measurement.tokenized(ids.len());
            InputChunk::Tokens(ids)
        }
        InputKind::Tokens => {
            let ids: Vec<u32> = serde_json::from_slice(input)?;
            measurement.input_tokens = Some(ids.len());
            InputChunk::Tokens(ids)
        }
        InputKind::Embeddings | InputKind::Chunks => {
            return Err(CliError::Prediction("expected a decoded numeric request"));
        }
        InputKind::Mel => InputChunk::Mel(serde_json::from_slice(input)?),
        InputKind::MelTokens => {
            let (frames, ids): (Vec<Vec<f32>>, Vec<u32>) = serde_json::from_slice(input)?;
            if ids.is_empty() {
                return Err(CliError::Prediction("empty decoder prompt"));
            }
            measurement.input_tokens = Some(ids.len());
            return Ok((InputChunk::Mel(frames), Some(ids)));
        }
        InputKind::Codes => InputChunk::Codes(serde_json::from_slice(input)?),
    };
    Ok((chunk, None))
}

pub(super) fn predict<B: EncoderOps>(
    session: &mut Session<B>,
    model: &ResidentModel<B>,
    options: &CliOptions,
    text: Option<&Tokenizer>,
    input: Request,
    measurement: &mut Measurement,
    text_poll_limit: usize,
) -> Result<Prediction, CliError> {
    measurement.max_output_tokens = options.max_output_tokens;
    options.check_endpoints(model)?;
    let eos = model.config().eos_token_id;
    let result = if let Request::Raw(bytes) = &input
        && options.input == InputKind::Text
        && options.output == OutputFormat::Text
    {
        let request = GenerationRequest {
            prompt: prompt(bytes)?,
            add_bos: options.add_bos,
            max_output_tokens: options.max_output_tokens,
            max_context_tokens: usize::try_from(model.capabilities().max_tokens)
                .map_err(|_| CliError::Limit("context exceeds platform capacity".into()))?,
            stop_token_ids: eos.as_slice(),
            skip_special_tokens: true,
            policy: GenerationPolicy::Greedy,
        };
        // The driver probes before each poll and before emitting a token. Reset on
        // progress so long generations get a fresh budget for each completion.
        let remaining = Cell::new(text_poll_limit);
        let generation = generate_observed(
            session.executor_mut()?,
            tokenizer(text)?,
            &request,
            &mut || {
                let left = remaining.get();
                remaining.set(left.saturating_sub(1));
                left == 0
            },
            &mut |progress, executor| {
                remaining.set(text_poll_limit);
                match progress {
                    GenerationProgress::Tokenized(count) => measurement.tokenized(count),
                    GenerationProgress::Prefilled => {
                        measurement.prefilled(executor.inference_work());
                    }
                    GenerationProgress::TokenEmitted => measurement.emitted(),
                }
            },
        )
        .map_err(|error| match error {
            GenerationError::Cancelled => {
                CliError::Limit("text generation exceeded bounded completion steps".into())
            }
            other => CliError::Generation(other),
        })?;
        Prediction::Text(generation)
    } else {
        let (chunk, prompt_ids) = prepare_input(session, model, options, text, input, measurement)?;
        if prompt_ids
            .as_ref()
            .is_some_and(|ids| ids.iter().any(|&id| id >= model.config().vocab_size))
        {
            return Err(CliError::Prediction("decoder prompt ID outside vocabulary"));
        }
        let input_ids = match &chunk {
            // The session takes ownership of the input; only a text result also returns it.
            InputChunk::Tokens(ids) if options.output == OutputFormat::Text => ids.clone(),
            _ if options.output == OutputFormat::Text => prompt_ids.clone().unwrap_or_default(),
            _ => Vec::new(),
        };
        start_generation(session, chunk, prompt_ids, options.params()?, measurement)?;
        match options.output {
            OutputFormat::Tokens => read_tokens(session, options, eos, measurement)?,
            OutputFormat::Text => decode_text(
                session,
                options,
                tokenizer(text)?,
                eos,
                input_ids,
                measurement,
            )?,
            OutputFormat::Logits | OutputFormat::Classes => {
                read_scores(session, options, measurement)?
            }
            OutputFormat::Pcm | OutputFormat::Wav => {
                let rate = model
                    .capabilities()
                    .sample_rate
                    .ok_or(CliError::Prediction("missing audio sample rate"))?;
                read_audio(session, options, rate, measurement)?
            }
        }
    };
    if let Prediction::Text(generation) = &result {
        check_size(Some(generation.text.len()), options.max_runtime_bytes)?;
        measurement.stop_reason = match generation.stop_reason {
            StopReason::MaxOutputTokens => "output_limit",
            StopReason::StopToken(_) => "end_token",
            StopReason::ConstraintComplete => "constraint_complete",
        };
    }
    Ok(result)
}

fn start_generation<B: EncoderOps>(
    session: &mut Session<B>,
    input: InputChunk,
    prompt_ids: Option<Vec<u32>>,
    params: GenerateParams,
    measurement: &mut Measurement,
) -> Result<(), CliError> {
    session.prefill(input)?;
    measurement.error_code = "execution_failed";
    if params.max_steps == Some(0) {
        // Prefill validates synchronously. Do not record a forward pass for a zero budget.
        session.cancel()?;
        return Ok(());
    }
    finish_prefill(session)?;
    if let Some(ids) = prompt_ids {
        session.prefill(InputChunk::Tokens(ids))?;
        finish_prefill(session)?;
    }
    if params.advance {
        measurement.prefilled(session.inference_work());
    }
    session.generate(params)?;
    Ok(())
}

fn finish_prefill<B: EncoderOps>(session: &mut Session<B>) -> Result<(), CliError> {
    if !matches!(poll(session)?, SessionStep::Prefilled) {
        return Err(CliError::Prediction("expected a completed prefill"));
    }
    Ok(())
}

fn poll<B: EncoderOps>(session: &mut Session<B>) -> Result<SessionStep, CliError> {
    for _ in 0..MAX_PENDING_POLLS {
        match session.poll() {
            CompletionPoll::Pending => std::thread::yield_now(),
            CompletionPoll::Ready(result) => return result.map_err(CliError::from),
        }
    }
    Err(CliError::Limit(
        "session exceeded bounded completion steps".into(),
    ))
}

fn drain<B: EncoderOps>(
    session: &mut Session<B>,
    mut consume: impl FnMut(OutputChunk) -> Result<(), CliError>,
) -> Result<(), CliError> {
    loop {
        let SessionStep::Generated { chunk, done } = poll(session)? else {
            return Err(CliError::Prediction("expected generation output"));
        };
        if let Some(chunk) = chunk {
            consume(chunk)?;
        }
        if done {
            return Ok(());
        }
    }
}

fn read_tokens<B: EncoderOps>(
    session: &mut Session<B>,
    options: &CliOptions,
    eos: Option<u32>,
    measurement: &mut Measurement,
) -> Result<Prediction, CliError> {
    let mut ids = Vec::new();
    if options.max_output_tokens > 0 {
        drain(session, |chunk| {
            let OutputChunk::Token(id) = chunk else {
                return Err(CliError::Prediction("expected token ID"));
            };
            check_size(
                ids.len()
                    .checked_add(1)
                    .and_then(|n| n.checked_mul(size_of::<u32>())),
                options.max_runtime_bytes,
            )?;
            ids.try_reserve(1).map_err(|_| output_limit())?;
            ids.push(id);
            measurement.emitted();
            Ok(())
        })?;
    }
    measurement.stop_reason = if ids.last().copied().is_some_and(|id| Some(id) == eos) {
        "end_token"
    } else {
        "output_limit"
    };
    Ok(Prediction::Tokens(ids))
}

fn decode_text<B: EncoderOps>(
    session: &mut Session<B>,
    options: &CliOptions,
    tokenizer: &Tokenizer,
    eos: Option<u32>,
    input_ids: Vec<u32>,
    measurement: &mut Measurement,
) -> Result<Prediction, CliError> {
    let mut stop_reason = StopReason::MaxOutputTokens;
    let mut generated_ids = Vec::new();
    let mut text = String::new();
    let mut decoder = tokenizer.streaming_decoder(true);
    if options.max_output_tokens != 0 {
        drain(session, |chunk| {
            let OutputChunk::Token(id) = chunk else {
                return Err(CliError::Prediction("expected a generated token"));
            };
            if Some(id) == eos {
                stop_reason = StopReason::StopToken(id);
            } else {
                append_text(&mut text, &decoder.push(&[id])?, options.max_runtime_bytes)?;
                let id_bytes = generated_ids
                    .len()
                    .checked_add(1)
                    .and_then(|n| n.checked_mul(size_of::<u32>()));
                check_size(id_bytes, options.max_runtime_bytes)?;
                generated_ids.try_reserve(1).map_err(|_| output_limit())?;
                generated_ids.push(id);
                measurement.emitted();
            }
            Ok(())
        })?;
    }
    append_text(&mut text, &decoder.finish()?, options.max_runtime_bytes)?;
    Ok(Prediction::Text(GenerationResult {
        input_ids,
        generated_ids,
        text,
        stop_reason,
    }))
}

fn append_text(text: &mut String, fragment: &str, limit: u64) -> Result<(), CliError> {
    check_size(text.len().checked_add(fragment.len()), limit)?;
    text.try_reserve(fragment.len())
        .map_err(|_| output_limit())?;
    text.push_str(fragment);
    Ok(())
}

fn read_scores<B: EncoderOps>(
    session: &mut Session<B>,
    options: &CliOptions,
    measurement: &mut Measurement,
) -> Result<Prediction, CliError> {
    let SessionStep::Generated {
        chunk: Some(chunk),
        done: true,
    } = poll(session)?
    else {
        return Err(CliError::Prediction("expected one complete score vector"));
    };
    let ((OutputFormat::Logits, OutputChunk::Logits(scores))
    | (OutputFormat::Classes, OutputChunk::Classes(scores))) = (options.output, chunk)
    else {
        return Err(CliError::Prediction("unexpected score head"));
    };
    if scores.is_empty() || !scores.iter().all(|score| score.is_finite()) {
        return Err(CliError::Prediction("expected nonempty finite scores"));
    }
    // A compact JSON f32, including sign, exponent and separator, fits in 32 bytes.
    check_size(
        scores.len().checked_mul(32).and_then(|n| n.checked_add(1)),
        options.max_runtime_bytes,
    )?;
    measurement.alternatives = Some(scores.len());
    Ok(if options.output == OutputFormat::Logits {
        Prediction::Logits(scores)
    } else {
        Prediction::Classes(scores)
    })
}

fn check_audio_size(options: &CliOptions, samples: usize) -> Result<(), CliError> {
    let bytes = samples.checked_mul(size_of::<i16>());
    if options.output == OutputFormat::Wav {
        check_size(
            bytes.and_then(|n| n.checked_add(44)),
            options.max_runtime_bytes.min(u64::from(u32::MAX) + 8),
        )
    } else {
        check_size(bytes, options.max_runtime_bytes)
    }
}

fn read_audio<B: EncoderOps>(
    session: &mut Session<B>,
    options: &CliOptions,
    sample_rate: u32,
    measurement: &mut Measurement,
) -> Result<Prediction, CliError> {
    let mut samples = Vec::new();
    check_audio_size(options, 0)?;
    if options.input == InputKind::Codes || options.max_output_tokens != 0 {
        let start = session.position();
        drain(session, |chunk| {
            let OutputChunk::Pcm {
                pcm,
                sample_rate: rate,
            } = chunk
            else {
                return Err(CliError::Prediction("expected PCM samples"));
            };
            if rate != sample_rate {
                return Err(CliError::Prediction("inconsistent audio sample rate"));
            }
            let count = samples
                .len()
                .checked_add(pcm.len())
                .ok_or_else(output_limit)?;
            check_audio_size(options, count)?;
            if samples.is_empty() {
                samples = pcm;
            } else {
                samples.try_reserve(pcm.len()).map_err(|_| output_limit())?;
                samples.extend_from_slice(&pcm);
            }
            Ok(())
        })?;
        // Only non-EOS predictions advance conditioning, regardless of decoder overlap.
        if !matches!(options.input, InputKind::Codes | InputKind::Chunks)
            && session.position() - start < options.max_output_tokens as u64
        {
            measurement.stop_reason = "end_token";
        }
    }
    Ok(Prediction::Pcm {
        samples,
        sample_rate,
    })
}

fn output_limit() -> CliError {
    CliError::Limit("prediction exceeds output capacity".into())
}

fn check_size(size: Option<usize>, limit: u64) -> Result<(), CliError> {
    if size
        .and_then(|n| u64::try_from(n).ok())
        .is_none_or(|n| n > limit)
    {
        return Err(output_limit());
    }
    Ok(())
}

impl Prediction {
    pub(super) fn write_to(
        &self,
        format: OutputFormat,
        output: &mut impl Write,
    ) -> Result<(), CliError> {
        let write_error = |source| CliError::Io {
            context: "writing prediction to stdout".into(),
            source,
        };
        match self {
            Self::Text(generation) => output
                .write_all(generation.text.as_bytes())
                .map_err(write_error)?,
            Self::Tokens(ids) => {
                let mut buffered = io::BufWriter::new(output);
                serde_json::to_writer(&mut buffered, ids)?;
                return buffered.flush().map_err(write_error);
            }
            Self::Logits(scores) | Self::Classes(scores) => {
                let mut buffered = io::BufWriter::new(output);
                serde_json::to_writer(&mut buffered, scores)?;
                return buffered.flush().map_err(write_error);
            }
            Self::Pcm {
                samples,
                sample_rate,
            } if format == OutputFormat::Wav => {
                output
                    .write_all(&write_wav_i16(samples, *sample_rate)?)
                    .map_err(write_error)?;
            }
            Self::Pcm { samples, .. } => {
                let mut buffered = io::BufWriter::new(output);
                for sample in samples {
                    buffered
                        .write_all(&sample.to_le_bytes())
                        .map_err(write_error)?;
                }
                return buffered.flush().map_err(write_error);
            }
        }
        output.flush().map_err(write_error)
    }
}
