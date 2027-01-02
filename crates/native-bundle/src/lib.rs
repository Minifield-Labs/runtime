//! Unix descriptor admission and cooperative loading for paired native hosts.
#![cfg(unix)]

#[cfg(all(feature = "cuda", target_os = "linux"))]
pub mod cuda;
mod gguf;
mod storage;

use gguf::Gguf;
pub use gguf::GgufFiles;
use minifield_engine_api::{
    AssetProvider, CompletionPoll, EncoderOps, ExecutorError, InferenceCompletion,
    MAX_TENSOR_REQUIREMENTS, RangedWeightOps, Result,
};
use minifield_executor_core::{
    LoaderLimits, SequenceExecutionOptions,
    session::{BundleOptions, PlacedLoadTask, PlacedSource, PlacementPolicy, ResidentModel},
};
use sha2::{Digest, Sha256};
use std::{cell::RefCell, mem, path::Path, rc::Rc};
pub use storage::{OpenError, open_regular};
use storage::{Provider, Source};

const METADATA: u64 = 16 << 20;
const WINDOW: u64 = 4 << 20;
const STAGING: u64 = 256 << 20;

/// Maximum paired weights file size or combined GGUF input, including headers.
///
/// # Errors
/// Rejects zero budgets and unrepresentable aggregate ceilings.
pub fn pair_asset_limit([first, second]: [u64; 2]) -> Result<u64> {
    if first == 0 || second == 0 {
        return Err(ExecutorError::InvalidArgument("positive budgets required"));
    }
    first
        .checked_add(second)
        .and_then(|sum| sum.checked_mul(2))
        .and_then(|bytes| bytes.checked_add(METADATA))
        .ok_or(ExecutorError::Overflow("paired asset ceiling"))
}

fn reserve(size: u64) -> Result<Vec<u8>> {
    let len = usize::try_from(size).map_err(|_| ExecutorError::Overflow("read length"))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| ExecutorError::ResourceLimit("bundle staging allocation failed"))?;
    Ok(bytes)
}

struct Prehash<B> {
    backends: [Rc<RefCell<B>>; 2],
    options: BundleOptions,
    policy: PlacementPolicy,
    config: Vec<u8>,
    scratch: Vec<u8>,
    offset: u64,
    hash: Sha256,
}

enum Phase<B: EncoderOps + RangedWeightOps, P: AssetProvider, Input> {
    Read(Box<Input>),
    Upload(PlacedLoadTask<B, P>),
}

impl<B: EncoderOps + RangedWeightOps, P: AssetProvider, Input> Phase<B, P, Input> {
    fn waiting_for_stage(&self) -> bool {
        matches!(self, Self::Upload(task) if task.waiting_for_stage())
    }

    fn cancel(&mut self) -> Result<()> {
        match self {
            Self::Read(_) => Ok(()),
            Self::Upload(task) => task.cancel(),
        }
    }
}

struct Directory<B: EncoderOps + RangedWeightOps> {
    config: Source,
    weights: Rc<Source>,
    phase: Phase<B, Provider, Prehash<B>>,
}

impl<B: EncoderOps + RangedWeightOps> Directory<B> {
    fn advance(&mut self, peak: &mut u64) -> Result<Option<ResidentModel<B>>> {
        match &mut self.phase {
            Phase::Read(input) if (input.config.len() as u64) < self.config.len() => {
                self.config.read_next(&mut input.config)?;
            }
            Phase::Read(input) if input.scratch.is_empty() => {
                self.config.verify()?;
                let size = WINDOW.min(self.weights.len());
                input.scratch = reserve(size)?;
                input.scratch.resize(
                    usize::try_from(size).map_err(|_| ExecutorError::Overflow("window"))?,
                    0,
                );
            }
            Phase::Read(input) if input.offset < self.weights.len() => {
                let count = WINDOW.min(self.weights.len() - input.offset);
                let len = usize::try_from(count).map_err(|_| ExecutorError::Overflow("window"))?;
                let chunk = &mut input.scratch[..len];
                self.weights.read(input.offset, chunk)?;
                *peak = (*peak).max(count);
                input.hash.update(chunk);
                input.offset += count;
            }
            Phase::Read(input) => {
                // The second pass never requests more than the first pass's
                // largest window. Release the hash scratch before it starts.
                input.scratch = Vec::new();
                self.config.verify()?;
                self.weights.verify()?;
                let source = PlacedSource {
                    config: mem::take(&mut input.config),
                    provider: self.weights.provider(WINDOW),
                    asset_bytes: self.weights.len(),
                    expected_asset_sha256: mem::take(&mut input.hash).finalize().into(),
                    window_bytes: WINDOW,
                };
                self.phase = Phase::Upload(PlacedLoadTask::new(
                    input.backends.clone(),
                    source,
                    input.options,
                    input.policy,
                )?);
            }
            Phase::Upload(task) => {
                if let CompletionPoll::Ready(result) = task.poll_step() {
                    let resident = result?;
                    self.config.verify()?;
                    self.weights.verify()?;
                    return Ok(Some(resident));
                }
            }
        }
        Ok(None)
    }
}

enum Load<B: EncoderOps + RangedWeightOps> {
    Directory(Box<Directory<B>>),
    Gguf(Box<Gguf<B>>),
}

/// One local bundle load. Drop or cancel to discard the unpublished model.
pub struct PairAssets<B: EncoderOps + RangedWeightOps> {
    load: Result<Load<B>>,
    peak: u64,
    final_progress: u64,
}

impl<B: EncoderOps + RangedWeightOps> PairAssets<B> {
    fn options(policy: PlacementPolicy, max_asset_bytes: Option<u64>) -> Result<BundleOptions> {
        if policy.max_context_tokens == 0 || policy.max_step_rows == 0 {
            return Err(ExecutorError::InvalidArgument(
                "positive placement bounds required",
            ));
        }
        let budgets = policy.budgets.map(|budget| budget.limits.max_total_bytes);
        let ceiling = pair_asset_limit(budgets)?;
        let options = BundleOptions {
            loader: LoaderLimits {
                max_asset_bytes: ceiling.min(max_asset_bytes.unwrap_or(ceiling)),
                max_header_bytes: METADATA,
                // Placement then checks each actual allocation on its own lane.
                max_source_tensor_bytes: budgets[0].max(budgets[1]),
                max_retained_host_bytes: STAGING,
                max_tensor_name_bytes: 4096,
                max_tensors: MAX_TENSOR_REQUIREMENTS,
                max_rank: 4,
            },
            max_tokens: policy.max_context_tokens,
            tokenizer_hash: [0; 32],
            execution: SequenceExecutionOptions::default(),
        };
        options.loader.validate()?;
        Ok(options)
    }

    fn begin(load: Load<B>) -> Self {
        Self {
            load: Ok(load),
            peak: 0,
            final_progress: 0,
        }
    }

    /// Open both descriptors without reading their contents. Poll to read the
    /// configuration, hash the weights and upload from the same descriptor, in
    /// windows of at most 4 MiB. A caller ceiling can only reduce the asset limit.
    ///
    /// # Errors
    /// Rejects invalid bounds, missing or nonregular files, and oversized or
    /// incomplete source data. The core checks placement and digests on poll.
    pub fn new(
        backends: [Rc<RefCell<B>>; 2],
        directory: &Path,
        policy: PlacementPolicy,
        max_asset_bytes: Option<u64>,
    ) -> std::result::Result<Self, OpenError> {
        let options = Self::options(policy, max_asset_bytes)?;
        let config = Source::open(directory.join("config.json"), METADATA)?;
        let weights = Source::open(
            directory.join("model.safetensors"),
            options.loader.max_asset_bytes,
        )?;
        if weights.len() < 8 || config.len() == 0 {
            return Err(ExecutorError::InvalidArgument("incomplete bundle").into());
        }
        // One config pass and two sequential weights passes, including headers.
        weights
            .len()
            .checked_mul(2)
            .and_then(|bytes| bytes.checked_add(config.len()))
            .ok_or(ExecutorError::Overflow("bundle read progress"))?;
        let input = Prehash {
            backends,
            options,
            policy,
            config: reserve(config.len())?,
            scratch: Vec::new(),
            offset: 0,
            hash: Sha256::new(),
        };
        Ok(Self::begin(Load::Directory(Box::new(Directory {
            config,
            weights: Rc::new(weights),
            phase: Phase::Read(Box::new(input)),
        }))))
    }

    /// A pending load has another host step independent of device fences.
    /// During core upload, use the backend reports to schedule the next poll.
    #[must_use]
    pub fn host_ready(&self) -> bool {
        self.load.as_ref().is_ok_and(|load| match load {
            Load::Directory(dir) => matches!(dir.phase, Phase::Read(_)),
            Load::Gguf(gguf) => matches!(gguf.phase, Phase::Read(_)),
        })
    }

    /// The latest poll couldn't acquire the stage reservation. Give the owner
    /// a turn even when both devices have already retired all submissions.
    #[must_use]
    pub fn waiting_for_stage(&self) -> bool {
        self.load.as_ref().is_ok_and(|load| match load {
            Load::Directory(dir) => dir.phase.waiting_for_stage(),
            Load::Gguf(gguf) => gguf.phase.waiting_for_stage(),
        })
    }

    /// Bytes read successfully across configuration, prehash and upload.
    /// Polling fences or waiting for a stage reservation doesn't advance this count.
    #[must_use]
    pub fn source_progress(&self) -> u64 {
        match &self.load {
            Ok(Load::Directory(dir)) => dir.config.progress() + dir.weights.progress(),
            Ok(Load::Gguf(gguf)) => gguf.progress(),
            Err(_) => self.final_progress,
        }
    }

    /// Largest completed weights or GGUF bundle member read, in bytes.
    /// Excludes directory configuration and decoded data.
    #[must_use]
    pub fn source_peak_bytes(&self) -> u64 {
        self.peak
    }
}

impl<B: EncoderOps + RangedWeightOps> InferenceCompletion for PairAssets<B> {
    type Output = ResidentModel<B>;

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        let result = match &mut self.load {
            Ok(Load::Directory(dir)) => dir.advance(&mut self.peak),
            Ok(Load::Gguf(gguf)) => gguf.advance(&mut self.peak),
            Err(error) => return CompletionPoll::Ready(Err(error.clone())),
        };
        let result = match result {
            Ok(None) => return CompletionPoll::Pending,
            Ok(Some(model)) => Ok(model),
            Err(error) => Err(error),
        };
        self.final_progress = self.source_progress();
        self.load = Err(ExecutorError::CompletionConsumed);
        CompletionPoll::Ready(result)
    }

    fn cancel(&mut self) -> Result<()> {
        let Ok(load) = &mut self.load else {
            return Err(ExecutorError::CompletionConsumed);
        };
        let result = match load {
            Load::Directory(dir) => dir.phase.cancel(),
            Load::Gguf(gguf) => gguf.phase.cancel(),
        };
        self.final_progress = self.source_progress();
        self.load = Err(ExecutorError::Cancelled);
        result
    }
}
