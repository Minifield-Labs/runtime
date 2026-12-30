#![forbid(unsafe_code)]
//! One bounded native prediction over a caller-owned local bundle.
//!
//! Native kernel persistence requires explicit opt-in. The binary owns telemetry transport.

#[cfg(all(feature = "cuda", target_os = "linux"))]
mod paired;
mod prediction;
mod request;

use std::{
    cell::RefCell,
    ffi::OsString,
    fmt,
    fs::File,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    rc::Rc,
};

use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{
    BackendKind, CompletionPoll, EncoderOps, InferenceCompletion, KernelCacheConfig, ResourceLimits,
};
use minifield_executor_core::{
    KvOptions, LoaderLimits, SequenceExecutionOptions,
    session::{BundleLoadTask, BundleOptions, BundleSource, ResidentModel, SessionLimits},
};
use minifield_runtime_telemetry::{Hardware, Measurement, Model};
use minifield_text_tokenizer::{Tokenizer, TokenizerLimits};
use request::Request;
use sha2::{Digest, Sha256};

pub use prediction::Prediction;

const DEFAULT_MAX_PROMPT_BYTES: u64 = 4 * 1024 * 1024;
const DEFAULT_MAX_ASSET_BYTES: u64 = 512 * 1024 * 1024;
const DEFAULT_MAX_RUNTIME_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
const MAX_PENDING_POLLS: usize = 1024 * 1024;
const BACKEND_OWNER: u64 = 0x4D49_4E49_4649_454C;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ModelSource {
    Directory(PathBuf),
    Gguf(PathBuf),
    GgufPair {
        primary: PathBuf,
        companion: PathBuf,
        config: Option<PathBuf>,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Backend {
    Cpu,
    Cuda(u32),
    /// Explicit CUDA ordinals in execution order.
    CudaPair([u32; 2]),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InputKind {
    Text,
    Tokens,
    Embeddings,
    Chunks,
    Mel,
    MelTokens,
    Codes,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OutputFormat {
    Text,
    Tokens,
    Logits,
    Classes,
    Pcm,
    Wav,
}

/// Exact bounded options accepted by the native runner.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CliOptions {
    pub source: ModelSource,
    pub backend: Backend,
    pub input: InputKind,
    pub output: OutputFormat,
    pub repack_int8: bool,
    pub add_bos: bool,
    pub max_output_tokens: usize,
    /// Required only for conditioned PCM or WAV from numeric chunks.
    pub seed: Option<u64>,
    pub max_context_tokens: usize,
    pub max_prompt_bytes: u64,
    pub max_asset_bytes: u64,
    pub max_runtime_bytes: u64,
    /// Optional second CUDA device budget. Defaults to `max_runtime_bytes`.
    pub continuation_max_runtime_bytes: Option<u64>,
}

/// CLI input, loading, and generation failures.
#[derive(Debug)]
pub enum CliError {
    Usage(String),
    Io { context: String, source: io::Error },
    InputTooLarge { actual: u64, limit: u64 },
    InvalidUtf8Prompt,
    Limit(String),
    Tokenizer(minifield_text_tokenizer::TokenizerError),
    Json(serde_json::Error),
    Prediction(&'static str),
    Executor(minifield_engine_api::ExecutorError),
    Generation(minifield_text_generation::GenerationError),
}

impl fmt::Display for CliError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Usage(message) | Self::Limit(message) => formatter.write_str(message),
            Self::Io { context, source } => write!(formatter, "{context}: {source}"),
            Self::InputTooLarge { actual, limit } => {
                write!(
                    formatter,
                    "input is {actual} bytes, above configured limit {limit}"
                )
            }
            Self::InvalidUtf8Prompt => formatter.write_str("stdin prompt is not valid UTF-8"),
            Self::Tokenizer(error) => write!(formatter, "tokenizer: {error}"),
            Self::Json(error) => write!(formatter, "JSON: {error}"),
            Self::Prediction(error) => formatter.write_str(error),
            Self::Executor(error) => write!(formatter, "executor: {error}"),
            Self::Generation(error) => write!(formatter, "generation: {error}"),
        }
    }
}

impl std::error::Error for CliError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Tokenizer(error) => Some(error),
            Self::Json(error) => Some(error),
            Self::Executor(error) => Some(error),
            Self::Generation(error) => Some(error),
            Self::Usage(_)
            | Self::Prediction(_)
            | Self::InputTooLarge { .. }
            | Self::InvalidUtf8Prompt
            | Self::Limit(_) => None,
        }
    }
}

impl From<minifield_text_tokenizer::TokenizerError> for CliError {
    fn from(error: minifield_text_tokenizer::TokenizerError) -> Self {
        Self::Tokenizer(error)
    }
}

impl From<serde_json::Error> for CliError {
    fn from(error: serde_json::Error) -> Self {
        Self::Json(error)
    }
}

impl From<minifield_engine_api::ExecutorError> for CliError {
    fn from(error: minifield_engine_api::ExecutorError) -> Self {
        Self::Executor(error)
    }
}

impl From<minifield_text_generation::GenerationError> for CliError {
    fn from(error: minifield_text_generation::GenerationError) -> Self {
        Self::Generation(error)
    }
}

#[derive(Default)]
struct Arguments {
    source: Option<ModelSource>,
    companion: Option<PathBuf>,
    companion_config: Option<PathBuf>,
    backend: Option<(Backend, bool)>,
    continuation: Option<u32>,
    repack: Option<bool>,
    input: Option<InputKind>,
    output: Option<OutputFormat>,
    bos: Option<bool>,
    steps: Option<usize>,
    seed: Option<u64>,
    context: Option<usize>,
    prompt: Option<u64>,
    asset: Option<u64>,
    runtime: Option<u64>,
    continuation_runtime: Option<u64>,
}

impl Arguments {
    fn set(&mut self, flag: &str, value: OsString) -> Result<(), CliError> {
        if flag == "--companion" {
            return assign_once(&mut self.companion, value.into(), flag);
        }
        if flag == "--companion-config" {
            return assign_once(&mut self.companion_config, value.into(), flag);
        }
        if matches!(flag, "--model-dir" | "--gguf") {
            let path = PathBuf::from(value);
            let model = if flag == "--gguf" {
                ModelSource::Gguf(path)
            } else {
                ModelSource::Directory(path)
            };
            return assign_once(&mut self.source, model, "--model-dir or --gguf");
        }
        let value = value
            .to_str()
            .ok_or_else(|| CliError::Usage(format!("{flag} value must be UTF-8")))?;
        match flag {
            "--input" => assign_once(&mut self.input, parse_input_kind(value)?, flag),
            "--output" => assign_once(&mut self.output, parse_output_format(value)?, flag),
            "--backend" => assign_once(
                &mut self.backend,
                (parse_backend(value)?, value.starts_with("cuda:")),
                flag,
            ),
            "--continuation-device" => {
                let ordinal = cuda_ordinal(value).ok_or_else(|| {
                    CliError::Usage("--continuation-device must be cuda:N".into())
                })?;
                assign_once(&mut self.continuation, ordinal, flag)
            }
            "--bos" | "--repack-int8" => {
                let boolean = value.parse::<bool>().map_err(|_| {
                    CliError::Usage(format!("{flag} must be exactly true or false"))
                })?;
                let slot = if flag == "--bos" {
                    &mut self.bos
                } else {
                    &mut self.repack
                };
                assign_once(slot, boolean, flag)
            }
            "--seed" => assign_once(&mut self.seed, parse_u64_option(flag, value, true)?, flag),
            "--max-output-tokens" => assign_once(
                &mut self.steps,
                parse_usize_option(flag, value, true)?,
                flag,
            ),
            "--max-context-tokens" => assign_once(
                &mut self.context,
                parse_usize_option(flag, value, false)?,
                flag,
            ),
            "--max-prompt-bytes" => assign_once(
                &mut self.prompt,
                parse_u64_option(flag, value, false)?,
                flag,
            ),
            "--max-asset-bytes" => {
                assign_once(&mut self.asset, parse_u64_option(flag, value, false)?, flag)
            }
            "--max-runtime-bytes" => assign_once(
                &mut self.runtime,
                parse_u64_option(flag, value, false)?,
                flag,
            ),
            "--continuation-max-runtime-bytes" => assign_once(
                &mut self.continuation_runtime,
                parse_u64_option(flag, value, false)?,
                flag,
            ),
            _ => Err(CliError::Usage(format!(
                "unknown option {flag:?}\n\n{}",
                help_text()
            ))),
        }
    }
}

/// Parses command-line arguments without reading model or prompt bytes.
///
/// # Errors
///
/// Returns a usage error for missing, duplicate, malformed, or unsupported options.
pub fn parse_args(arguments: impl IntoIterator<Item = OsString>) -> Result<CliOptions, CliError> {
    let mut args = Arguments::default();
    let mut arguments = arguments.into_iter();
    while let Some(flag) = arguments.next() {
        let flag = flag
            .to_str()
            .ok_or_else(|| CliError::Usage("option names must be UTF-8".into()))?;
        if matches!(flag, "--help" | "-h") {
            return Err(CliError::Usage(help_text().into()));
        }
        let value = arguments
            .next()
            .filter(|v| !v.is_empty() && !v.as_encoded_bytes().starts_with(b"--"))
            .ok_or_else(|| CliError::Usage(format!("{flag} requires a following value")))?;
        args.set(flag, value)?;
    }

    let source = args.source.ok_or_else(|| {
        CliError::Usage(format!(
            "--model-dir or --gguf is required\n\n{}",
            help_text()
        ))
    })?;
    let source = match (source, args.companion, args.companion_config) {
        (ModelSource::Gguf(primary), Some(companion), config) => ModelSource::GgufPair {
            primary,
            companion,
            config,
        },
        (source, None, None) => source,
        (_, None, Some(_)) => {
            return Err(CliError::Usage(
                "--companion-config requires --companion".into(),
            ));
        }
        _ => return Err(CliError::Usage("--companion requires --gguf".into())),
    };
    let input = args.input.unwrap_or(InputKind::Text);
    let output = args.output.unwrap_or(OutputFormat::Text);
    if input == InputKind::Text
        && output == OutputFormat::Text
        && (args.bos.is_none() || args.steps.is_none() || args.context.is_none())
    {
        return Err(CliError::Usage(
            "plaintext generation requires --bos, --max-output-tokens and --max-context-tokens"
                .into(),
        ));
    }
    if matches!(source, ModelSource::Directory(_)) && args.repack.is_some() {
        return Err(CliError::Usage("--repack-int8 requires --gguf".into()));
    }
    if args.seed.is_some() && (args.steps.is_none() || args.bos.is_some()) {
        return Err(CliError::Usage(
            "--seed requires explicit --max-output-tokens and excludes --bos".into(),
        ));
    }
    let backend = if let Some(second) = args.continuation {
        let Some((Backend::Cuda(first), true)) = args.backend else {
            return Err(CliError::Usage(
                "--continuation-device requires an explicit --backend cuda:N".into(),
            ));
        };
        if args.context.is_none() || args.bos.is_some() {
            return Err(CliError::Usage(
                "paired placement requires --max-context-tokens and excludes --bos".into(),
            ));
        }
        Backend::CudaPair([first, second])
    } else {
        args.backend.map_or(Backend::Cpu, |(backend, _)| backend)
    };
    let paired_scores = matches!(backend, Backend::CudaPair(_)) && output == OutputFormat::Logits;
    let options = CliOptions {
        source,
        backend,
        input,
        output,
        repack_int8: args.repack.unwrap_or(false),
        add_bos: args.bos.unwrap_or(false),
        max_output_tokens: args.steps.unwrap_or(usize::from(!paired_scores)),
        seed: args.seed,
        max_context_tokens: args.context.unwrap_or(512),
        max_prompt_bytes: args.prompt.unwrap_or(DEFAULT_MAX_PROMPT_BYTES),
        max_asset_bytes: args.asset.unwrap_or(DEFAULT_MAX_ASSET_BYTES),
        max_runtime_bytes: args.runtime.unwrap_or(DEFAULT_MAX_RUNTIME_BYTES),
        continuation_max_runtime_bytes: args.continuation_runtime,
    };
    options.validate()?;
    Ok(options)
}

impl CliOptions {
    fn paired_budgets(&self) -> [u64; 2] {
        [
            self.max_runtime_bytes,
            self.continuation_max_runtime_bytes
                .unwrap_or(self.max_runtime_bytes),
        ]
    }

    fn validate(&self) -> Result<(), CliError> {
        if self.add_bos && self.input != InputKind::Text {
            return Err(CliError::Usage("--bos true requires text input".into()));
        }
        if self.input == InputKind::Codes
            && !matches!(self.output, OutputFormat::Pcm | OutputFormat::Wav)
        {
            return Err(CliError::Usage(
                "code input requires PCM or WAV output".into(),
            ));
        }
        if self.repack_int8 && matches!(self.source, ModelSource::Directory(_)) {
            return Err(CliError::Usage("--repack-int8 requires --gguf".into()));
        }
        if self.max_context_tokens == 0 || self.max_prompt_bytes == 0 || self.max_asset_bytes == 0 {
            return Err(CliError::Usage(
                "context and byte limits must be positive".into(),
            ));
        }
        let conditioned = self.input == InputKind::Chunks
            && matches!(self.output, OutputFormat::Pcm | OutputFormat::Wav);
        if conditioned != self.seed.is_some() {
            return Err(CliError::Usage(
                "--seed is required only for chunks to PCM or WAV".into(),
            ));
        }
        if conditioned {
            if self.max_output_tokens == 0 || u32::try_from(self.max_output_tokens).is_err() {
                return Err(CliError::Usage(
                    "conditioned audio requires a positive 32-bit --max-output-tokens".into(),
                ));
            }
        } else if matches!(self.input, InputKind::Chunks | InputKind::Embeddings)
            && (!matches!(self.output, OutputFormat::Logits | OutputFormat::Tokens)
                || (self.output == OutputFormat::Tokens && self.max_output_tokens == 0))
        {
            return Err(CliError::Usage(
                "expected logits, positive token generation or conditioned audio from chunks"
                    .into(),
            ));
        }
        if let Backend::CudaPair([first, second]) = self.backend {
            if self.output == OutputFormat::Logits && self.max_output_tokens != 0 {
                return Err(CliError::Usage(
                    "paired logits require omitted or zero --max-output-tokens".into(),
                ));
            }
            if first == second || !matches!(self.source, ModelSource::Directory(_)) {
                return Err(CliError::Usage(
                    "paired placement requires distinct CUDA ordinals and --model-dir".into(),
                ));
            }
            if !conditioned
                && (!matches!(
                    self.input,
                    InputKind::Tokens | InputKind::Embeddings | InputKind::Chunks
                ) || !matches!(self.output, OutputFormat::Logits | OutputFormat::Tokens))
            {
                return Err(CliError::Usage(
                    "paired placement requires numeric scores, tokens or conditioned audio".into(),
                ));
            }
            let [entry, continuation] = self.paired_budgets();
            if entry == 0 || continuation == 0 || entry.checked_add(continuation).is_none() {
                return Err(CliError::Usage(
                    "paired runtime limits must be positive and sum to at most u64::MAX".into(),
                ));
            }
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            minifield_native_bundle::pair_asset_limit([entry, continuation])
                .map_err(|_| CliError::Usage("paired asset ceiling exceeds u64".into()))?;
        } else if self.continuation_max_runtime_bytes.is_some() {
            return Err(CliError::Usage(
                "--continuation-max-runtime-bytes requires --continuation-device".into(),
            ));
        } else if self.max_runtime_bytes < self.max_asset_bytes {
            return Err(CliError::Usage(
                "--max-runtime-bytes must be at least --max-asset-bytes".into(),
            ));
        }
        Ok(())
    }
}

fn parse_input_kind(value: &str) -> Result<InputKind, CliError> {
    match value {
        "text" => Ok(InputKind::Text),
        "tokens" => Ok(InputKind::Tokens),
        "embeddings" => Ok(InputKind::Embeddings),
        "chunks" => Ok(InputKind::Chunks),
        "mel" => Ok(InputKind::Mel),
        "mel-tokens" => Ok(InputKind::MelTokens),
        "codes" => Ok(InputKind::Codes),
        _ => Err(CliError::Usage(
            "--input must be text, tokens, embeddings, chunks, mel, mel-tokens or codes".into(),
        )),
    }
}

fn parse_output_format(value: &str) -> Result<OutputFormat, CliError> {
    match value {
        "text" => Ok(OutputFormat::Text),
        "tokens" => Ok(OutputFormat::Tokens),
        "logits" => Ok(OutputFormat::Logits),
        "classes" => Ok(OutputFormat::Classes),
        "pcm" => Ok(OutputFormat::Pcm),
        "wav" => Ok(OutputFormat::Wav),
        _ => Err(CliError::Usage(
            "--output must be text, tokens, logits, classes, pcm or wav".into(),
        )),
    }
}

fn cuda_ordinal(value: &str) -> Option<u32> {
    value
        .strip_prefix("cuda:")
        .filter(|s| s.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|s| s.parse().ok())
}

fn parse_backend(value: &str) -> Result<Backend, CliError> {
    match value {
        "cpu" => Ok(Backend::Cpu),
        "cuda" => Ok(Backend::Cuda(0)),
        _ => cuda_ordinal(value)
            .map(Backend::Cuda)
            .ok_or_else(|| CliError::Usage("--backend must be cpu, cuda or cuda:N".into())),
    }
}

/// Command usage, endpoint formats and default limits.
#[must_use]
pub const fn help_text() -> &'static str {
    "Usage: minifield-infer (--model-dir DIR | --gguf FILE [--companion FILE [--companion-config FILE]])\n\
     [--backend cpu|cuda|cuda:N] [--continuation-device cuda:M [--continuation-max-runtime-bytes N]]\n\
     [--kernel-cache DIR [--kernel-cache-max-mb N]]\n\
     [--repack-int8 true|false] [--input text|tokens|embeddings|chunks|mel|mel-tokens|codes] [--output text|tokens|logits|classes|pcm|wav]\n\
     [--bos true|false] [--max-output-tokens N] [--seed N] [--max-context-tokens N]\n\
     [--max-prompt-bytes N] [--max-asset-bytes N] [--max-runtime-bytes N]\n\n\
Or: minifield-infer --clear-kernel-cache DIR\n\
CUDA disk caching is off unless a private directory is supplied (default cap 64 MiB).\n\
DIR contains config.json and model.safetensors. CPU is default; CUDA requires a Linux cuda build.\n\
Repacking is opt-in and GGUF-only. The asset limit covers both GGUF files plus optional JSON (max 1 MiB).\n\
Text input or output requires tokenizer/tokenizer.json in DIR or beside the primary GGUF.\n\
Default text to text requires explicit BOS and both token limits. Reads strict UTF-8 through EOF; no template or newline.\n\
Other modes default to no BOS, one generated step and at most 512 context positions. BOS is text input only.\n\
JSON stdin: tokens [id,...], mel [[feature,...],...], mel-tokens [mel,tokens], codes [[index,...],...] in time order.\n\
Logits/classes are raw last-position JSON score arrays. PCM is mono signed 16-bit little endian; WAV adds a header.\n\
Output limits count generated tokens, predicted frames or acoustic draws, not scores or supplied code frames.\n\
Embeddings are time-major JSON rows; chunks are ordered objects in one array, e.g. [{\"tokens\":[1]}].\n\
Each chunk supplies tokens, embeddings, mel_block or conditioned_tokens. Only chunks to PCM/WAV require --seed N,\n\
a positive explicit --max-output-tokens N (acoustic draws) and selected token rows. Omit --bos for this mode.\n\
Byte defaults: stdin 4 MiB, assets 512 MiB, runtime 2 GiB. Single-device runtime must cover the asset limit.\n\
Pair: distinct --backend cuda:N and --continuation-device cuda:M, --model-dir and explicit --max-context-tokens.\n\
Runtime limit per device; --continuation-max-runtime-bytes overrides the second device only.\n\
Pair accepts tokens, embeddings or chunks to tokens or current logits, and chunks to PCM/WAV.\n\
Omit --bos for a pair; paired logits accept omitted or zero steps.\n\
Failures return nonzero with diagnostics on stderr."
}

/// Reads one strictly UTF-8 prompt up to the caller-provided bound, retaining all whitespace.
///
/// # Errors
///
/// Returns an error if the stream exceeds the bound, cannot be read, or is not valid UTF-8.
pub fn read_prompt(reader: impl Read, max_bytes: u64) -> Result<String, CliError> {
    let bytes = read_bounded(reader, max_bytes, "stdin prompt")?;
    String::from_utf8(bytes).map_err(|_| CliError::InvalidUtf8Prompt)
}

/// Run one prediction without networking, writing only the completed output.
///
/// # Errors
/// Returns an error for invalid input, rejected assets, execution or I/O failure.
pub fn run_with_io(
    options: &CliOptions,
    input: impl Read,
    output: &mut impl Write,
) -> Result<Prediction, CliError> {
    run_with_reporter(options, input, output, |_| {})
}

/// Report one content-free terminal record per inference, before stdout I/O.
/// Asset admission is outside the inference boundary.
///
/// # Errors
/// Returns the same errors as [`run_with_io`].
pub fn run_with_reporter(
    options: &CliOptions,
    input: impl Read,
    output: &mut impl Write,
    report: impl FnMut(serde_json::Value),
) -> Result<Prediction, CliError> {
    run_with_reporter_and_kernel_cache(
        options,
        &KernelCacheConfig::default(),
        input,
        output,
        report,
    )
}

/// Like [`run_with_reporter`], with an explicit CUDA kernel cache policy.
/// CPU predictions ignore the cache.
///
/// # Errors
/// Returns the same errors as [`run_with_reporter`] or an invalid CUDA cache policy error.
pub fn run_with_reporter_and_kernel_cache(
    options: &CliOptions,
    cache: &KernelCacheConfig,
    input: impl Read,
    output: &mut impl Write,
    report: impl FnMut(serde_json::Value),
) -> Result<Prediction, CliError> {
    run_with_diagnostics(options, cache, input, output, &mut io::sink(), report)
}

/// Like [`run_with_reporter_and_kernel_cache`], writing paired placement and
/// execution counters to a separate local stream, never to the telemetry record.
///
/// # Errors
/// Returns prediction, cache or stream errors before publishing a prediction.
pub fn run_with_diagnostics(
    options: &CliOptions,
    cache: &KernelCacheConfig,
    input: impl Read,
    output: &mut impl Write,
    diagnostics: &mut impl Write,
    report: impl FnMut(serde_json::Value),
) -> Result<Prediction, CliError> {
    run_bounded(
        options,
        cache,
        input,
        output,
        diagnostics,
        report,
        MAX_PENDING_POLLS,
    )
}

fn run_bounded(
    options: &CliOptions,
    cache: &KernelCacheConfig,
    input: impl Read,
    output: &mut impl Write,
    diagnostics: &mut impl Write,
    report: impl FnMut(serde_json::Value),
    text_poll_limit: usize,
) -> Result<Prediction, CliError> {
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    let _ = (cache, diagnostics);
    options.validate()?;
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    if matches!(options.backend, Backend::CudaPair(_)) {
        return Err(CliError::Usage(
            "paired placement requires a Linux build with the cuda feature".into(),
        ));
    }
    let request = Request::parse(
        options,
        read_bounded(input, options.max_prompt_bytes, "stdin")?,
    )?;
    let limits = |bytes| ResourceLimits {
        max_allocation_bytes: bytes,
        max_total_bytes: bytes,
        max_pending_operations: 256,
    };
    let result = match options.backend {
        Backend::Cpu => infer(
            CpuBackend::new(BACKEND_OWNER, limits(options.max_runtime_bytes)),
            options,
            request,
            report,
            text_poll_limit,
        ),
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        Backend::Cuda(ordinal) => {
            let device = minifield_backend_cuda::CudaBackend::new_on_device_with_kernel_cache(
                BACKEND_OWNER,
                ordinal,
                limits(options.max_runtime_bytes),
                cache,
            )?;
            infer(device, options, request, report, text_poll_limit)
        }
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        Backend::CudaPair(ordinals) => paired::infer(
            options,
            ordinals,
            options.paired_budgets().map(limits),
            cache,
            request,
            diagnostics,
            report,
        ),
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        Backend::Cuda(_) | Backend::CudaPair(_) => Err(CliError::Usage(
            "CUDA requires a Linux build with the cuda feature".into(),
        )),
    }?;
    result.write_to(options.output, output)?;
    Ok(result)
}

fn cuda_hardware() -> Hardware {
    Hardware {
        kind: "gpu",
        vendor: Some("nvidia"),
        architecture: None,
    }
}

fn infer<B: EncoderOps>(
    backend: B,
    options: &CliOptions,
    input: Request,
    report: impl FnMut(serde_json::Value),
    text_poll_limit: usize,
) -> Result<Prediction, CliError> {
    let identity = backend.identity();
    let (name, hardware) = match (identity.kind, identity.ordinal, options.backend) {
        (BackendKind::Cpu, 0, Backend::Cpu) => (
            "cpu",
            Hardware {
                kind: "cpu",
                vendor: None,
                architecture: Some(match std::env::consts::ARCH {
                    "aarch64" | "arm" => "arm",
                    "x86_64" => "x64",
                    other => other,
                }),
            },
        ),
        (BackendKind::Cuda, ordinal, Backend::Cuda(requested)) if ordinal == requested => {
            ("cuda", cuda_hardware())
        }
        _ => {
            return Err(CliError::Prediction(
                "opened backend does not match the requested device",
            ));
        }
    };
    let (tokenizer, tokenizer_hash) = load_tokenizer(options)?;
    let resident = load_bundle(backend, options, tokenizer_hash)?;
    infer_resident(
        &resident,
        options,
        input,
        tokenizer.as_ref(),
        (name, hardware),
        report,
        text_poll_limit,
    )
}

fn infer_resident<B: EncoderOps>(
    resident: &ResidentModel<B>,
    options: &CliOptions,
    input: Request,
    tokenizer: Option<&Tokenizer>,
    (name, hardware): (&str, Hardware),
    mut report: impl FnMut(serde_json::Value),
    text_poll_limit: usize,
) -> Result<Prediction, CliError> {
    let model = Model::from_bundle(
        resident.config(),
        resident
            .inventory()
            .ok_or(CliError::Prediction("missing bundle inventory"))?,
        [
            resident.config_hash(),
            resident.weights_hash(),
            resident.tokenizer_hash(),
        ],
    );
    let mut session = resident.open(SessionLimits {
        max_tokens: resident.capabilities().max_tokens,
    })?;
    let mut measurement = Measurement::new(options.mode(), session.inference_work());
    let result = prediction::predict(
        &mut session,
        resident,
        options,
        tokenizer,
        input,
        &mut measurement,
        text_poll_limit,
    );
    let work = session.inference_work();
    // Closing cancels any unpublished operation, including after a failed decoder or poll limit.
    let closed = session.close();
    let result = result.and_then(|prediction| {
        closed?;
        Ok(prediction)
    });
    let mut record = measurement.finish(&model, work, result.is_ok(), name);
    record["hardware"] = serde_json::json!(hardware);
    report(record);
    result
}

fn assign_once<T>(slot: &mut Option<T>, value: T, name: &str) -> Result<(), CliError> {
    if slot.replace(value).is_some() {
        return Err(CliError::Usage(format!("{name} must appear at most once")));
    }
    Ok(())
}

fn parse_usize_option(name: &str, value: &str, allow_zero: bool) -> Result<usize, CliError> {
    let value = parse_u64_option(name, value, allow_zero)?;
    usize::try_from(value)
        .map_err(|_| CliError::Usage(format!("{name} does not fit this platform's usize")))
}

fn parse_u64_option(name: &str, value: &str, allow_zero: bool) -> Result<u64, CliError> {
    if value.is_empty()
        || value.starts_with('+')
        || value.starts_with('-')
        || !value.bytes().all(|byte| byte.is_ascii_digit())
    {
        return Err(CliError::Usage(format!(
            "{name} must be an unsigned decimal integer"
        )));
    }
    let value = value
        .parse::<u64>()
        .map_err(|_| CliError::Usage(format!("{name} exceeds unsigned 64-bit range")))?;
    if !allow_zero && value == 0 {
        return Err(CliError::Usage(format!("{name} must be greater than zero")));
    }
    Ok(value)
}

fn read_file(path: &Path, max_bytes: u64, label: &str) -> Result<Vec<u8>, CliError> {
    let (file, _) = open_stream(path, max_bytes, label)?;
    read_bounded(file, max_bytes, label)
}

fn open_stream(path: &Path, max_bytes: u64, label: &str) -> Result<(File, u64), CliError> {
    let opening = |source: io::Error| CliError::Io {
        context: format!("opening {}", path.display()),
        source: if source.kind() == io::ErrorKind::InvalidInput && source.raw_os_error().is_none() {
            io::Error::new(source.kind(), format!("{label} must be a regular file"))
        } else {
            source
        },
    };
    #[cfg(unix)]
    let (file, size) = minifield_native_bundle::open_regular(path).map_err(opening)?;
    #[cfg(not(unix))]
    let (file, size) = {
        let file = File::open(path).map_err(opening)?;
        let metadata = file.metadata().map_err(|source| CliError::Io {
            context: format!("reading {label}"),
            source,
        })?;
        if !metadata.is_file() {
            return Err(opening(io::ErrorKind::InvalidInput.into()));
        }
        (file, metadata.len())
    };
    if size > max_bytes {
        return Err(CliError::InputTooLarge {
            actual: size,
            limit: max_bytes,
        });
    }
    Ok((file, size))
}

fn read_bounded(mut reader: impl Read, max_bytes: u64, label: &str) -> Result<Vec<u8>, CliError> {
    let overread = max_bytes
        .checked_add(1)
        .ok_or_else(|| CliError::Limit(format!("{label} limit cannot be incremented")))?;
    let capacity = usize::try_from(max_bytes.min(64 * 1024)).map_err(|_| {
        CliError::Limit(format!(
            "{label} bounded initial allocation does not fit usize"
        ))
    })?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(capacity)
        .map_err(|_| CliError::Limit(format!("{label} initial allocation failed")))?;
    reader
        .by_ref()
        .take(overread)
        .read_to_end(&mut bytes)
        .map_err(|source| CliError::Io {
            context: format!("reading {label}"),
            source,
        })?;
    let actual = u64::try_from(bytes.len())
        .map_err(|_| CliError::Limit(format!("{label} byte length does not fit u64")))?;
    if actual > max_bytes {
        return Err(CliError::InputTooLarge {
            actual,
            limit: max_bytes,
        });
    }
    Ok(bytes)
}

fn load_tokenizer(options: &CliOptions) -> Result<(Option<Tokenizer>, [u8; 32]), CliError> {
    if options.input != InputKind::Text && options.output != OutputFormat::Text {
        return Ok((None, [0; 32]));
    }
    let directory = match &options.source {
        ModelSource::Directory(path) => path.as_path(),
        ModelSource::Gguf(path) | ModelSource::GgufPair { primary: path, .. } => path
            .parent()
            .ok_or_else(|| CliError::Usage("GGUF requires a file path".into()))?,
    };
    let bytes = read_file(
        &directory.join("tokenizer").join("tokenizer.json"),
        MAX_CONFIG_BYTES * 8,
        "tokenizer.json",
    )?;
    let tokenizer = Tokenizer::from_json_bytes(&bytes, TokenizerLimits::default())?;
    Ok((Some(tokenizer), Sha256::digest(&bytes).into()))
}

fn load_bundle<B: EncoderOps>(
    backend: B,
    options: &CliOptions,
    tokenizer_hash: [u8; 32],
) -> Result<ResidentModel<B>, CliError> {
    let admission = BundleOptions {
        tokenizer_hash,
        max_tokens: u64::try_from(options.max_context_tokens)
            .map_err(|_| CliError::Limit("context token limit exceeds executor capacity".into()))?,
        execution: SequenceExecutionOptions::default(),
        loader: LoaderLimits {
            max_asset_bytes: options.max_asset_bytes,
            max_header_bytes: match &options.source {
                ModelSource::Directory(_) => MAX_CONFIG_BYTES,
                // Embedded tokenizer tables are part of the bounded GGUF asset.
                ModelSource::Gguf(_) | ModelSource::GgufPair { .. } => options.max_asset_bytes,
            },
            max_source_tensor_bytes: options.max_asset_bytes,
            max_retained_host_bytes: loader_retained_host_bound(options.max_asset_bytes)?,
            max_tensor_name_bytes: 1024,
            max_tensors: 4096,
            max_rank: 4,
        },
    };
    let stream_weights = minifield_engine_api::InferenceOps::supports_staged_upload(&backend);
    let mut task = match &options.source {
        ModelSource::Directory(dir) => {
            let config = read_file(&dir.join("config.json"), MAX_CONFIG_BYTES, "config.json")?;
            if stream_weights {
                let (stream, declared_bytes) = open_stream(
                    &dir.join("model.safetensors"),
                    options.max_asset_bytes,
                    "model.safetensors",
                )?;
                BundleLoadTask::new_safetensors_stream(
                    Rc::new(RefCell::new(backend)),
                    config,
                    declared_bytes,
                    stream,
                    admission,
                    KvOptions::default(),
                )?
            } else {
                let weights = read_file(
                    &dir.join("model.safetensors"),
                    options.max_asset_bytes,
                    "model.safetensors",
                )?;
                let source = BundleSource::Safetensors { config, weights };
                BundleLoadTask::new(Rc::new(RefCell::new(backend)), source, admission)?
            }
        }
        ModelSource::Gguf(path) => {
            let source = BundleSource::Gguf {
                bytes: read_file(path, options.max_asset_bytes, "GGUF")?,
                repack_int8: options.repack_int8,
            };
            BundleLoadTask::new(Rc::new(RefCell::new(backend)), source, admission)?
        }
        ModelSource::GgufPair {
            primary,
            companion,
            config,
        } => {
            let mut remaining = options.max_asset_bytes;
            let mut read = |path: &Path, cap, label: &str| -> Result<_, CliError> {
                let bytes = read_file(path, remaining.min(cap), label)?;
                remaining -= bytes.len() as u64;
                Ok(bytes)
            };
            let source = BundleSource::GgufPair {
                bytes: read(primary, options.max_asset_bytes, "GGUF")?,
                companion: read(companion, options.max_asset_bytes, "companion GGUF")?,
                config: config
                    .as_deref()
                    .map(|path| read(path, MAX_CONFIG_BYTES, "companion config"))
                    .transpose()?,
                repack_int8: options.repack_int8,
            };
            BundleLoadTask::new(Rc::new(RefCell::new(backend)), source, admission)?
        }
    };
    for _ in 0..MAX_PENDING_POLLS {
        match task.poll_step() {
            CompletionPoll::Pending => std::thread::yield_now(),
            CompletionPoll::Ready(result) => return result.map_err(CliError::from),
        }
    }
    task.cancel()?;
    Err(CliError::Limit(
        "model load exceeded bounded completion steps".into(),
    ))
}

fn loader_retained_host_bound(max_asset_bytes: u64) -> Result<u64, CliError> {
    max_asset_bytes
        .checked_mul(3)
        .and_then(|value| value.checked_add(MAX_CONFIG_BYTES))
        .ok_or_else(|| CliError::Limit("loader retained byte limit overflows u64".into()))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    fn arguments(values: &[&str]) -> Vec<OsString> {
        values.iter().map(OsString::from).collect()
    }

    #[test]
    fn parser_requires_explicit_model_bos_and_limits() {
        let options = parse_args(arguments(&[
            "--model-dir",
            "bundle",
            "--bos",
            "true",
            "--max-output-tokens",
            "0",
            "--max-context-tokens",
            "16",
        ]))
        .unwrap_or_else(|error| panic!("complete explicit options should parse: {error}"));
        assert_eq!(
            options.source,
            ModelSource::Directory(PathBuf::from("bundle"))
        );
        assert_eq!(options.backend, Backend::Cpu);
        assert_eq!(options.input, InputKind::Text);
        assert_eq!(options.output, OutputFormat::Text);
        assert!(options.add_bos);
        assert_eq!(options.max_output_tokens, 0);
        assert_eq!(options.max_context_tokens, 16);

        assert!(matches!(
            parse_args(arguments(&[
                "--model-dir",
                "bundle",
                "--max-output-tokens",
                "1",
                "--max-context-tokens",
                "16",
            ])),
            Err(CliError::Usage(_))
        ));
    }

    #[test]
    fn parser_rejects_ambiguous_or_invalid_numeric_options() {
        assert!(matches!(
            parse_args(arguments(&[
                "--model-dir",
                "bundle",
                "--bos",
                "false",
                "--max-output-tokens",
                "+1",
                "--max-context-tokens",
                "16",
            ])),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(
            parse_args(arguments(&[
                "--model-dir",
                "bundle",
                "--bos",
                "false",
                "--max-output-tokens",
                "1",
                "--max-output-tokens",
                "2",
                "--max-context-tokens",
                "16",
            ])),
            Err(CliError::Usage(message)) if message.contains("--max-output-tokens")
        ));
        assert!(matches!(
            parse_args(arguments(&[
                "--model-dir",
                "bundle",
                "--bos",
                "false",
                "--max-output-tokens",
                "1",
                "--max-context-tokens",
                "0",
            ])),
            Err(CliError::Usage(_))
        ));
    }

    #[test]
    fn parser_bounds_conditioned_audio_and_continuation_budget() -> Result<(), CliError> {
        let parse = |flags: &str| parse_args(flags.split_whitespace().map(OsString::from));
        let base = "--model-dir a --input chunks --output pcm";
        let args = format!("{base} --max-output-tokens 3 --seed 18446744073709551615");
        let pair = "--backend cuda:0 --continuation-device cuda:1 --max-context-tokens 8";
        let limits = "--max-runtime-bytes 10 --continuation-max-runtime-bytes 20";
        let options = parse(&format!("{args} {pair} {limits}"))?;
        assert_eq!(options.seed, Some(u64::MAX));
        assert_eq!(options.paired_budgets(), [10, 20]);
        for invalid in [
            format!("{base} --seed 0"),
            format!("{base} --max-output-tokens 3"),
            format!("{base} --seed 0 --max-output-tokens 4294967296"),
            format!("{args} --bos false"),
            format!("{args} --continuation-max-runtime-bytes 20"),
            format!("{args} {pair} --continuation-max-runtime-bytes 0"),
            format!("{args} {pair} --continuation-max-runtime-bytes 18446744073709551615"),
            "--model-dir a --input tokens --output pcm --max-output-tokens 3 --seed 0".into(),
        ] {
            assert!(
                matches!(parse(&invalid), Err(CliError::Usage(_))),
                "{invalid}"
            );
        }
        Ok(())
    }

    #[test]
    fn numeric_defaults_allow_explicit_device_and_gguf_repacking() {
        let options = parse_args(arguments(&[
            "--input",
            "tokens",
            "--output",
            "logits",
            "--gguf",
            "weights.gguf",
            "--repack-int8",
            "true",
            "--backend",
            "cuda:2",
        ]))
        .unwrap_or_else(|error| panic!("machine options: {error}"));
        assert_eq!(options.source, ModelSource::Gguf("weights.gguf".into()));
        assert_eq!(options.backend, Backend::Cuda(2));
        assert!(options.repack_int8);
        assert!(!options.add_bos);
        assert_eq!(options.max_context_tokens, 512);
        assert_eq!(options.max_output_tokens, 1);
        let options = parse_args(arguments(&[
            "--input",
            "codes",
            "--output",
            "wav",
            "--model-dir",
            "bundle",
            "--backend",
            "cuda",
            "--bos",
            "false",
        ]))
        .unwrap_or_else(|error| panic!("machine options: {error}"));
        assert_eq!(options.backend, Backend::Cuda(0));
        assert!(!options.repack_int8);
    }

    #[test]
    fn rejects_incompatible_sources_modalities_and_duplicates() {
        for flags in [
            "--input tokens --output logits",
            "--gguf a --model-dir b --input tokens",
            "--model-dir a --model-dir b --input tokens",
            "--gguf a --gguf b --input tokens",
            "--model-dir a --repack-int8 false --input tokens",
            "--model-dir a --companion b --input tokens",
            "--model-dir a --companion-config b --input tokens",
            "--gguf a --companion-config c --input tokens",
            "--gguf a --companion b --companion b --input tokens",
            "--gguf a --companion b --companion-config c --companion-config c --input tokens",
            "--gguf a --input tokens --companion",
            "--gguf a --companion b --input tokens --companion-config",
            "--gguf a --input codes --output classes",
            "--gguf a --input mel --output logits --bos true",
            "--gguf a --input tokens --input tokens",
            "--gguf a --output pcm --output wav",
            "--gguf a --output logits --backend cpu --backend cpu",
            "--gguf a --input tokens --repack-int8 false --repack-int8 true",
            "--gguf a --input tokens --repack-int8 1",
            "--gguf a --input waveform --output logits",
            "--gguf a --input tokens --output scores",
            "--gguf a --input tokens --max-asset-bytes 42 --max-runtime-bytes 41",
            "--gguf a --input tokens --max-prompt-bytes 18446744073709551616",
            "--gguf a --input tokens --max-context-tokens -1",
            "--gguf a --input tokens --max-asset-bytes 0",
            "--gguf a --input tokens --bos false --bos false",
            "--gguf a --input tokens --backend",
            "--gguf --input tokens",
        ] {
            assert!(
                matches!(
                    parse_args(flags.split_whitespace().map(OsString::from)),
                    Err(CliError::Usage(_))
                ),
                "{flags}"
            );
        }
        for device in [
            "gpu",
            "cpu:1",
            "cuda:",
            "cuda:+1",
            "cuda:-1",
            "cuda:4294967296",
        ] {
            assert!(
                matches!(
                    parse_args(arguments(&[
                        "--gguf",
                        "a",
                        "--input",
                        "tokens",
                        "--backend",
                        device
                    ])),
                    Err(CliError::Usage(_))
                ),
                "{device}"
            );
        }
    }

    #[test]
    fn kernel_cache_cpu_prediction_does_not_create_a_directory()
    -> Result<(), Box<dyn std::error::Error>> {
        let bundle = text_bundle("cpu")?;
        let cache = KernelCacheConfig {
            enabled: true,
            directory: bundle.0.join("cache"),
            ..KernelCacheConfig::default()
        };
        let options = parse_args([
            "--model-dir".into(),
            bundle.0.clone().into_os_string(),
            "--input".into(),
            "tokens".into(),
            "--output".into(),
            "logits".into(),
            "--max-context-tokens".into(),
            "16".into(),
        ])?;
        let mut output = Vec::new();
        run_with_reporter_and_kernel_cache(
            &options,
            &cache,
            Cursor::new("[1,3]"),
            &mut output,
            |_| {},
        )?;
        let scores: Vec<f32> = serde_json::from_slice(&output)?;
        assert!(!scores.is_empty() && scores.iter().all(|score| score.is_finite()));
        assert!(!cache.directory.exists());
        Ok(())
    }

    struct Bundle(PathBuf);
    impl Drop for Bundle {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn text_bundle(case: &str) -> io::Result<Bundle> {
        use std::fs;
        let path = std::env::temp_dir().join(format!("minifield-{case}-{}", std::process::id()));
        fs::create_dir(&path)?;
        let bundle = Bundle(path);
        fs::create_dir(bundle.0.join("tokenizer"))?;
        for (name, bytes) in [
            (
                "model.safetensors",
                include_bytes!(
                    "../../executor-core/tests/fixtures/synthetic-hybrid-001-weights.safetensors"
                )
                .as_slice(),
            ),
            (
                "config.json",
                include_bytes!(
                    "../../executor-core/tests/fixtures/synthetic-hybrid-001-config.json"
                ),
            ),
            (
                "tokenizer/tokenizer.json",
                include_bytes!("../../text-generation/tests/compact_tokenizer.json"),
            ),
        ] {
            fs::write(bundle.0.join(name), bytes)?;
        }
        Ok(bundle)
    }

    #[test]
    fn plaintext_poll_exhaustion_reports_failure_without_output()
    -> Result<(), Box<dyn std::error::Error>> {
        let bundle = text_bundle("poll")?;
        let options = parse_args([
            "--model-dir".into(),
            bundle.0.clone().into_os_string(),
            "--bos".into(),
            "true".into(),
            "--max-output-tokens".into(),
            "3".into(),
            "--max-context-tokens".into(),
            "16".into(),
        ])?;
        let mut output = Vec::new();
        let mut records = Vec::new();
        // Even on CPU the first prefill poll stages work and returns Pending.
        let result = run_bounded(
            &options,
            &KernelCacheConfig::default(),
            Cursor::new("a"),
            &mut output,
            &mut std::io::sink(),
            |r| records.push(r),
            1,
        );
        assert!(matches!(result, Err(CliError::Limit(_))));
        assert!(output.is_empty());
        assert_eq!(records.len(), 1);
        assert_eq!(records[0]["status"], "failed");
        assert_eq!(records[0]["error_code"], "execution_failed");
        assert_eq!(records[0]["execution"]["tokens"]["output"], 0);
        Ok(())
    }

    #[test]
    fn loader_host_limit_covers_the_documented_bf16_decode_peak() {
        assert_eq!(
            loader_retained_host_bound(4)
                .unwrap_or_else(|error| panic!("small loader bound: {error}")),
            3 * 4 + MAX_CONFIG_BYTES
        );
        assert!(matches!(
            loader_retained_host_bound(u64::MAX),
            Err(CliError::Limit(_))
        ));
    }
    #[test]
    fn prompt_reader_preserves_whitespace_and_rejects_overflow_or_invalid_utf8() {
        assert_eq!(
            read_prompt(Cursor::new(b"  hello\n".to_vec()), 8)
                .unwrap_or_else(|error| panic!("valid bounded UTF-8 prompt should read: {error}")),
            "  hello\n"
        );
        assert!(matches!(
            read_prompt(Cursor::new(b"123".to_vec()), 2),
            Err(CliError::InputTooLarge {
                actual: 3,
                limit: 2
            })
        ));
        assert!(matches!(
            read_prompt(Cursor::new(vec![0xFF]), 1),
            Err(CliError::InvalidUtf8Prompt)
        ));
    }
}
