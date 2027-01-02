use super::{
    BundleOptions, CompletionPoll, EncoderOps, ExecutorError, InferenceCompletion, Load, OpenError,
    PairAssets, Phase, PlacedLoadTask, PlacementPolicy, RangedWeightOps, Rc, RefCell,
    ResidentModel, Result, STAGING, Source, WINDOW, reserve,
};
use minifield_engine_api::MemoryAssetProvider;
use minifield_executor_core::session::BundleSource;
use std::{iter, mem, path::Path};

const SUPPLEMENT: u64 = 1 << 20;

/// Explicit local inputs for one GGUF bundle. No sibling files are discovered.
#[derive(Clone, Copy, Debug)]
pub struct GgufFiles<'a> {
    pub primary: &'a Path,
    pub companion: Option<&'a Path>,
    /// Supplemental JSON for a companion, limited to 1 MiB.
    pub config: Option<&'a Path>,
    pub repack_int8: bool,
}

struct Member {
    source: Source,
    bytes: Vec<u8>,
}

struct Members {
    primary: Member,
    companion: Option<Member>,
    config: Option<Member>,
}

impl Members {
    fn open(
        files: GgufFiles<'_>,
        options: &mut BundleOptions,
    ) -> std::result::Result<Self, OpenError> {
        if files.config.is_some() && files.companion.is_none() {
            return Err(ExecutorError::InvalidArgument("GGUF config requires a companion").into());
        }
        let limit = options.loader.max_asset_bytes;
        let mut remaining = limit;
        let mut open = |path: &Path, cap: u64| -> std::result::Result<Member, OpenError> {
            let source = Source::open(path.to_owned(), remaining.min(cap))?;
            if source.len() == 0 {
                return Err(ExecutorError::InvalidArgument("empty GGUF bundle member").into());
            }
            isize::try_from(source.len()).map_err(|_| ExecutorError::Overflow("GGUF member"))?;
            remaining -= source.len();
            Ok(Member {
                source,
                bytes: Vec::new(),
            })
        };
        let mut members = Self {
            primary: open(files.primary, limit)?,
            companion: files.companion.map(|path| open(path, limit)).transpose()?,
            config: files
                .config
                .map(|path| open(path, SUPPLEMENT))
                .transpose()?,
        };
        // Only actual source lengths augment the one shared staging allowance.
        options.loader.max_retained_host_bytes = (limit - remaining)
            .checked_add(STAGING)
            .ok_or(ExecutorError::Overflow("GGUF retained bytes"))?;
        for member in members.iter_mut() {
            member.bytes = reserve(member.source.len())?;
        }
        Ok(members)
    }

    fn iter_mut(&mut self) -> impl Iterator<Item = &mut Member> {
        iter::once(&mut self.primary)
            .chain(&mut self.companion)
            .chain(&mut self.config)
    }

    fn sources(&self) -> impl Iterator<Item = &Source> {
        iter::once(&self.primary)
            .chain(&self.companion)
            .chain(&self.config)
            .map(|member| &member.source)
    }

    fn take_bundle(&mut self, repack_int8: bool) -> BundleSource {
        let bytes = mem::take(&mut self.primary.bytes);
        match &mut self.companion {
            None => BundleSource::Gguf { bytes, repack_int8 },
            Some(companion) => BundleSource::GgufPair {
                bytes,
                companion: mem::take(&mut companion.bytes),
                config: self
                    .config
                    .as_mut()
                    .map(|member| mem::take(&mut member.bytes)),
                repack_int8,
            },
        }
    }
}

pub(super) struct Input<B> {
    backends: [Rc<RefCell<B>>; 2],
    options: BundleOptions,
    policy: PlacementPolicy,
    repack_int8: bool,
}

pub(super) struct Gguf<B: EncoderOps + RangedWeightOps> {
    members: Members,
    pub(super) phase: Phase<B, MemoryAssetProvider, Input<B>>,
}

impl<B: EncoderOps + RangedWeightOps> Gguf<B> {
    pub(super) fn progress(&self) -> u64 {
        self.members.sources().map(Source::progress).sum()
    }

    pub(super) fn advance(&mut self, peak: &mut u64) -> Result<Option<ResidentModel<B>>> {
        match &mut self.phase {
            Phase::Read(input) => {
                for member in self.members.iter_mut() {
                    if member.source.progress() < member.source.len() {
                        let count = member.source.read_next(&mut member.bytes)?;
                        *peak = (*peak).max(count);
                        return Ok(None);
                    }
                }
                self.members.sources().try_for_each(Source::verify)?;
                self.phase = Phase::Upload(PlacedLoadTask::new_gguf(
                    input.backends.clone(),
                    self.members.take_bundle(input.repack_int8),
                    input.options,
                    input.policy,
                    WINDOW,
                )?);
            }
            Phase::Upload(task) => {
                if let CompletionPoll::Ready(result) = task.poll_step() {
                    let resident = result?;
                    self.members.sources().try_for_each(Source::verify)?;
                    return Ok(Some(resident));
                }
            }
        }
        Ok(None)
    }
}

impl<B: EncoderOps + RangedWeightOps> PairAssets<B> {
    /// Open all requested files before reserving their combined payload. Read
    /// at most 4 MiB per poll, then let the core hash and place the bundle.
    ///
    /// # Errors
    /// Rejects missing, empty or nonregular files, a supplement without a
    /// companion, invalid placement bounds and excessive combined input.
    pub fn new_gguf(
        backends: [Rc<RefCell<B>>; 2],
        files: GgufFiles<'_>,
        policy: PlacementPolicy,
        max_asset_bytes: Option<u64>,
    ) -> std::result::Result<Self, OpenError> {
        let mut options = Self::options(policy, max_asset_bytes)?;
        let members = Members::open(files, &mut options)?;
        let input = Input {
            backends,
            options,
            policy,
            repack_int8: files.repack_int8,
        };
        Ok(Self::begin(Load::Gguf(Box::new(Gguf {
            members,
            phase: Phase::Read(Box::new(input)),
        }))))
    }
}
