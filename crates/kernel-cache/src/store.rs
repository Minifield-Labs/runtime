use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;
use std::time::{Duration, SystemTime};

use rustix::fs::{self, RenameFlags, Stat};
use sha2::{Digest, Sha256};

use crate::directory::{Directory, owned, unsafe_entry};
use crate::key::Name;
use crate::{Build, CacheRoute, KernelCacheConfig, Key, digest_hex, validate};

struct Entry {
    name: String,
    stat: Stat,
    modified: SystemTime,
    len: u64,
}

impl Entry {
    fn remove(&self, dir: &Directory) -> io::Result<()> {
        dir.remove(&self.name, &self.stat)
    }
}

fn add(total: u64, len: u64) -> io::Result<u64> {
    total
        .checked_add(len)
        .ok_or_else(|| io::Error::other("cache size overflow"))
}

#[test]
fn kernel_cache_overflow_never_wraps() {
    assert!(add(u64::MAX, 1).is_err());
    assert_eq!(add(u64::MAX - 1, 1).ok(), Some(u64::MAX));
}

pub(crate) struct Sweep {
    candidate: Option<Entry>,
    admit: bool,
}

/// First repair the open store unconditionally. Only then evaluate pressure
/// for an incoming artifact, never deleting useful files for an impossible fit.
pub(crate) fn sweep(
    dir: &Directory,
    c: &KernelCacheConfig,
    build: &Build,
    identity: Option<&str>,
    now: SystemTime,
    incoming: u64,
) -> io::Result<Sweep> {
    let mut entries = Vec::new();
    let mut expired = Vec::new();
    let mut protected = 0;
    let mut total = 0;
    dir.scan(|leaf, stat| {
        let len = u64::try_from(stat.st_size).map_err(|_| unsafe_entry())?;
        let Some((name, temporary, mismatch)) =
            leaf.to_str().filter(|_| owned(&stat)).and_then(|name| {
                if Name::temporary(name) {
                    Some((name, true, false))
                } else {
                    Name::parse(name).map(|entry| (name, false, !entry.compatible(build)))
                }
            })
        else {
            protected = add(protected, len)?;
            return Ok(());
        };
        let file = dir.verified(name, &stat)?;
        let modified = file.metadata()?.modified()?;
        let age = now.duration_since(modified).ok();
        let entry = Entry {
            name: name.to_owned(),
            stat,
            modified,
            len,
        };
        let ttl = if temporary { 60 } else { c.max_age_secs };
        if age.is_some_and(|age| age > Duration::from_secs(ttl))
            || (c.purge_mismatched_on_open && mismatch)
        {
            expired.push(entry);
        } else if temporary {
            protected = add(protected, len)?;
        } else {
            total = add(total, len)?;
            entries.push(entry);
        }
        Ok(())
    })?;
    for entry in expired {
        entry.remove(dir)?;
    }
    total = add(total, protected)?;
    if total > c.max_bytes || incoming <= c.max_bytes && incoming > c.max_bytes - total {
        entries.sort_unstable_by(|a, b| {
            b.modified
                .cmp(&a.modified)
                .then_with(|| b.name.cmp(&a.name))
        });
    }
    let mut trim = |size: &mut u64, extra: u64| -> io::Result<()> {
        while *size > c.target_bytes_after_evict - extra {
            let Some(entry) = entries.pop() else { break };
            entry.remove(dir)?;
            *size -= entry.len;
        }
        Ok(())
    };
    if total > c.max_bytes {
        trim(&mut total, 0)?;
    }
    let mut admit = incoming != 0 && incoming <= c.max_bytes;
    if admit && total > c.max_bytes - incoming {
        admit = incoming <= c.target_bytes_after_evict
            && protected <= c.target_bytes_after_evict - incoming;
        if admit {
            trim(&mut total, incoming)?;
        }
    }
    let candidate = identity.and_then(|id| {
        entries
            .into_iter()
            .find(|entry| Name::parse(&entry.name).is_some_and(|parsed| parsed.matches(build, id)))
    });
    Ok(Sweep { candidate, admit })
}

/// Clear only recognized private entries. Missing directories are not created.
///
/// # Errors
/// Reports unsafe roots, failed locking, enumeration, verification or removal.
/// A Metal scratch recovery error is reported after attempting the local clear.
pub fn clear(path: &Path) -> io::Result<()> {
    let dir = match Directory::open(path, false) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        other => other?,
    };
    #[cfg(target_os = "macos")]
    let recovery = crate::metal_scratch::recover(&dir, true);
    #[cfg(not(target_os = "macos"))]
    let recovery = Ok(());
    clear_locked(&dir, recovery)
}

pub(crate) fn clear_locked(dir: &Directory, recovery: io::Result<()>) -> io::Result<()> {
    let mut names = Vec::new();
    dir.scan(|leaf, stat| {
        if let Some(name) = leaf
            .to_str()
            .filter(|s| owned(&stat) && (Name::temporary(s) || Name::parse(s).is_some()))
        {
            names.push((name.to_owned(), stat));
        }
        Ok(())
    })?;
    for (name, stat) in names {
        dir.remove(&name, &stat)?;
    }
    recovery
}

struct Pending<'a> {
    dir: &'a Directory,
    name: String,
    file: File,
    published: bool,
}
impl Drop for Pending<'_> {
    fn drop(&mut self) {
        if !self.published {
            let _ = self.dir.unlink(&self.name, &self.file);
        }
    }
}

pub(crate) struct Transaction<'a> {
    pub dir: Directory,
    pub config: &'a KernelCacheConfig,
    key: Key,
    candidate: Option<Entry>,
}

impl Build {
    /// Open and maintain the store independently of any one kernel lookup.
    /// No advisory lock is retained between transactions.
    ///
    /// # Errors
    /// Reports invalid configuration, unsafe storage or failed maintenance.
    pub fn open(&self, config: &KernelCacheConfig) -> io::Result<()> {
        if !config.enabled {
            return Ok(());
        }
        validate(config)?;
        self.start(config, None)?;
        Ok(())
    }

    fn start(
        &self,
        config: &KernelCacheConfig,
        identity: Option<&str>,
    ) -> io::Result<(Directory, Sweep)> {
        let dir = Directory::open(&config.directory, true)?;
        #[cfg(target_os = "macos")]
        if self.kind == crate::Kind::Metal {
            crate::metal_scratch::recover(&dir, false)?;
        }
        let state = sweep(&dir, config, self, identity, SystemTime::now(), 0)?;
        Ok((dir, state))
    }
}

impl<'a> Transaction<'a> {
    pub fn open(config: &'a KernelCacheConfig, key: impl FnOnce() -> Option<Key>) -> Option<Self> {
        if !config.enabled {
            return None;
        }
        validate(config).ok()?;
        let key = key()?;
        let (dir, state) = key.build.start(config, Some(&key.identity)).ok()?;
        Some(Self {
            dir,
            config,
            key,
            candidate: state.candidate,
        })
    }

    pub fn lookup<T>(
        &self,
        consume: impl FnOnce(&mut File, u64, &str) -> io::Result<Option<T>>,
    ) -> io::Result<Option<T>> {
        let Some(entry) = &self.candidate else {
            return Ok(None);
        };
        let mut file = self.dir.verified(&entry.name, &entry.stat)?;
        let parsed = Name::parse(&entry.name).ok_or_else(unsafe_entry)?;
        if entry.len != 0
            && entry.len <= self.config.max_bytes
            && let Some(result) = consume(&mut file, entry.len, parsed.digest)?
        {
            if self.dir.check(&entry.name, &file).is_ok() {
                let _ = file.set_modified(SystemTime::now());
            }
            return Ok(Some(result));
        }
        self.dir.unlink(&entry.name, &file)?;
        Ok(None)
    }

    pub fn publish(&self, mut input: impl Read, len: u64, digest: &str) -> io::Result<bool> {
        if len == 0 || len > self.config.max_bytes {
            sweep(
                &self.dir,
                self.config,
                &self.key.build,
                None,
                SystemTime::now(),
                0,
            )?;
            return Ok(false);
        }
        let final_name = self.key.named(digest);
        let name = format!("{}.tmp.{}", self.key.identity, std::process::id());
        self.dir.absent(&name)?;
        self.dir.absent(&final_name)?;
        let state = sweep(
            &self.dir,
            self.config,
            &self.key.build,
            Some(&self.key.identity),
            SystemTime::now(),
            len,
        )?;
        if !state.admit || state.candidate.is_some() {
            return Ok(false);
        }
        let mut pending = Pending {
            dir: &self.dir,
            file: self.dir.create(&name)?,
            name,
            published: false,
        };
        if transfer(&mut input, &mut pending.file, len)? != digest {
            return Err(unsafe_entry());
        }
        pending.file.flush()?;
        pending.file.sync_all()?;
        self.dir.check(&pending.name, &pending.file)?;
        if pending.file.metadata()?.len() != len {
            return Err(unsafe_entry());
        }
        fs::renameat_with(
            &self.dir.0,
            pending.name.as_str(),
            &self.dir.0,
            final_name.as_str(),
            RenameFlags::NOREPLACE,
        )?;
        pending.published = true;
        Ok(true)
    }
}

pub(crate) enum TransferError {
    Input(io::Error),
    Output(io::Error),
}

impl From<TransferError> for io::Error {
    fn from(error: TransferError) -> Self {
        match error {
            TransferError::Input(error) | TransferError::Output(error) => error,
        }
    }
}

pub(crate) fn transfer(
    input: &mut impl Read,
    output: &mut impl Write,
    mut remaining: u64,
) -> Result<String, TransferError> {
    let mut buf = [0; 16 * 1024];
    let mut hash = Sha256::new();
    while remaining != 0 {
        let n = usize::try_from(remaining.min(buf.len() as u64))
            .map_err(|_| TransferError::Input(unsafe_entry()))?;
        input
            .read_exact(&mut buf[..n])
            .map_err(TransferError::Input)?;
        hash.update(&buf[..n]);
        output.write_all(&buf[..n]).map_err(TransferError::Output)?;
        remaining -= n as u64;
    }
    if input.read(&mut buf[..1]).map_err(TransferError::Input)? != 0 {
        return Err(TransferError::Input(unsafe_entry()));
    }
    Ok(format!("{:x}", hash.finalize()))
}

pub(crate) fn miss(config: &KernelCacheConfig, stored: bool) -> CacheRoute {
    if !config.enabled {
        CacheRoute::Disabled
    } else if stored {
        CacheRoute::Populated
    } else {
        CacheRoute::Bypass
    }
}

fn read_bytes(file: &mut File, len: u64, digest: &str) -> Option<Vec<u8>> {
    let size = usize::try_from(len).ok()?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(size).ok()?;
    bytes.resize(size, 0);
    file.read_exact(&mut bytes).ok()?;
    if file.read(&mut [0]).ok()? != 0 || digest_hex(&bytes) != digest {
        return None;
    }
    Some(bytes)
}

/// Consume a verified byte artifact or build once. Storage failures leave the live result usable.
///
/// # Errors
/// Propagates only errors from the live compiler. Validate policy before constructing the device.
pub fn ptx<T, E>(
    config: &KernelCacheConfig,
    key: impl FnOnce() -> Option<Key>,
    consume: impl FnOnce(&[u8]) -> Option<T>,
    live: impl FnOnce() -> Result<(T, Vec<u8>), E>,
) -> Result<(T, CacheRoute), E> {
    let mut tx = Transaction::open(config, key);
    if let Some(t) = &tx {
        match t.lookup(|file, len, digest| {
            Ok(read_bytes(file, len, digest).as_deref().and_then(consume))
        }) {
            Ok(Some(value)) => return Ok((value, CacheRoute::Hit)),
            Err(_) => tx = None,
            Ok(None) => (),
        }
    }
    let (value, bytes) = live()?;
    let stored = tx.is_some_and(|t| {
        let len = bytes.len() as u64;
        let digest = if len > 0 && len <= config.max_bytes {
            digest_hex(&bytes)
        } else {
            String::new()
        };
        t.publish(&bytes[..], len, &digest).unwrap_or(false)
    });
    Ok((value, miss(config, stored)))
}
