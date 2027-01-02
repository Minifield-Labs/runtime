use minifield_engine_api::{ByteRange, CallbackAssetProvider, ExecutorError, Result};
use std::{
    cell::Cell,
    fmt,
    fs::{self, File, Metadata},
    io,
    os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
    rc::Rc,
};

/// Admission errors distinguish an unavailable path from a rejected asset.
#[derive(Debug)]
pub enum OpenError {
    NotFound,
    Invalid(ExecutorError),
}

impl fmt::Display for OpenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound => f.write_str("bundle file unavailable"),
            Self::Invalid(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for OpenError {}

impl From<ExecutorError> for OpenError {
    fn from(error: ExecutorError) -> Self {
        Self::Invalid(error)
    }
}

impl From<OpenError> for ExecutorError {
    fn from(error: OpenError) -> Self {
        match error {
            OpenError::NotFound => Self::InvalidArgument("bundle file unavailable"),
            OpenError::Invalid(error) => error,
        }
    }
}

fn regular(path: &Path) -> io::Result<(File, Metadata)> {
    // A path may resolve to a FIFO even after a successful regular-file stat.
    let file = File::options()
        .read(true)
        .custom_flags(libc::O_NONBLOCK | libc::O_NOCTTY)
        .open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    Ok((file, metadata))
}

/// Open without waiting for a FIFO writer and report the descriptor's length.
///
/// # Errors
/// Returns the open or metadata error, or `InvalidInput` for a nonregular file.
pub fn open_regular(path: &Path) -> io::Result<(File, u64)> {
    let (file, metadata) = regular(path)?;
    Ok((file, metadata.len()))
}

type ReadAt = Box<dyn FnMut(ByteRange, &mut [u8]) -> Result<()>>;
pub(super) type Provider = CallbackAssetProvider<ReadAt>;

pub(super) struct Source {
    path: PathBuf,
    file: File,
    original: Metadata,
    progress: Cell<u64>,
}

impl Source {
    pub(super) fn open(path: PathBuf, limit: u64) -> std::result::Result<Self, OpenError> {
        let (file, original) = regular(&path).map_err(|error| match error.kind() {
            io::ErrorKind::InvalidInput | io::ErrorKind::NotADirectory => {
                OpenError::Invalid(ExecutorError::InvalidArgument("invalid bundle path"))
            }
            io::ErrorKind::OutOfMemory => {
                OpenError::Invalid(ExecutorError::ResourceLimit("cannot open bundle"))
            }
            _ => OpenError::NotFound,
        })?;
        if original.len() > limit {
            return Err(ExecutorError::ResourceLimit("bundle file exceeds byte limit").into());
        }
        Ok(Self {
            path,
            file,
            original,
            progress: Cell::new(0),
        })
    }

    pub(super) fn len(&self) -> u64 {
        self.original.len()
    }

    pub(super) fn progress(&self) -> u64 {
        self.progress.get()
    }

    pub(super) fn read(&self, offset: u64, bytes: &mut [u8]) -> Result<()> {
        self.file
            .read_exact_at(bytes, offset)
            .map_err(|_| ExecutorError::InvalidArgument("incomplete bundle read"))?;
        self.progress.set(self.progress.get() + bytes.len() as u64);
        Ok(())
    }

    /// Append one window directly to an already reserved member.
    pub(super) fn read_next(&self, bytes: &mut Vec<u8>) -> Result<u64> {
        let start = bytes.len();
        let count = (self.len() - start as u64).min(super::WINDOW);
        let len = usize::try_from(count).map_err(|_| ExecutorError::Overflow("window"))?;
        bytes.resize(start + len, 0);
        self.read(start as u64, &mut bytes[start..])?;
        Ok(count)
    }

    pub(super) fn provider(self: &Rc<Self>, window: u64) -> Provider {
        let source = Rc::clone(self);
        Provider::new(
            self.len(),
            window,
            Box::new(move |range: ByteRange, bytes| source.read(range.offset, bytes)),
        )
    }

    fn at_eof(&self) -> bool {
        loop {
            match self.file.read_at(&mut [0], self.len()) {
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                result => return matches!(result, Ok(0)),
            }
        }
    }

    pub(super) fn verify(&self) -> Result<()> {
        let changed = ExecutorError::InvalidArgument("bundle changed during load");
        let descriptor = self.file.metadata().map_err(|_| changed.clone())?;
        let named = fs::metadata(&self.path).map_err(|_| changed.clone())?;
        // Ignore access time: our own positional reads can change it.
        let identity = |m: &Metadata| {
            (
                m.dev(),
                m.ino(),
                m.len(),
                m.mtime(),
                m.mtime_nsec(),
                m.ctime(),
                m.ctime_nsec(),
            )
        };
        if identity(&descriptor) != identity(&self.original)
            || identity(&named) != identity(&self.original)
            || !self.at_eof()
        {
            return Err(changed);
        }
        Ok(())
    }
}
