//! A single recoverable compiler output per effective user, outside the cache.
//! The cache lock always precedes the scratch lock.
use std::ffi::OsStr;
use std::fs::File;
use std::io::{self, Read, Seek, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use rustix::fs::{self, AtFlags, Mode, OFlags};
use rustix::process::geteuid;

use crate::directory::{Directory, unsafe_entry};
use crate::store::{Transaction, TransferError, miss, transfer};
use crate::{CacheRoute, KernelCacheConfig, Key, Kind};

const PARENT: &str = "/private/tmp";
const MARKER: &str = "minifield-owner-v1";

fn slot_name() -> String {
    format!("minifield-metal-{}", geteuid().as_raw())
}

pub fn reserved(name: &OsStr) -> bool {
    name.eq_ignore_ascii_case(OsStr::new(&slot_name()))
}

fn identity(dir: &Directory) -> io::Result<String> {
    let meta = dir.0.metadata()?;
    Ok(format!("{}-{}", meta.dev(), meta.ino()))
}

fn output_name(name: &str) -> bool {
    let Some((dev, ino)) = name
        .strip_prefix("minifield-")
        .and_then(|s| s.strip_suffix(".metallib"))
        .and_then(|s| s.split_once('-'))
    else {
        return false;
    };
    [dev, ino]
        .iter()
        .all(|s| s.parse::<u64>().is_ok_and(|v| v.to_string() == *s))
}

struct Slot {
    parent: Directory,
    dir: Directory,
    marker: File,
    root: PathBuf,
    output: String,
    retired: bool,
}

impl Slot {
    fn acquire(
        parent_path: &Path,
        cache: &Directory,
        create: bool,
        clear: bool,
    ) -> io::Result<Option<Self>> {
        let parent = if parent_path == Path::new(PARENT) {
            let root = Directory(
                fs::open("/", OFlags::DIRECTORY | OFlags::CLOEXEC, Mode::empty())?.into(),
            );
            let tmp = root
                .child(OsStr::new("private"))?
                .child(OsStr::new("tmp"))?;
            let meta = tmp.0.metadata()?;
            if meta.uid() != 0 || meta.mode() & 0o1000 == 0 {
                return Err(unsafe_entry());
            }
            tmp
        } else {
            #[cfg(not(test))]
            return Err(unsafe_entry());
            #[cfg(test)]
            Directory(File::open(parent_path)?)
        };
        let name = slot_name();
        let output = format!("minifield-{}.metallib", identity(cache)?);
        loop {
            let created = if create {
                match fs::mkdirat(&parent.0, name.as_str(), Mode::RWXU) {
                    Ok(()) => true,
                    Err(rustix::io::Errno::EXIST) => false,
                    Err(e) => return Err(e.into()),
                }
            } else {
                false
            };
            let dir = match parent.child(OsStr::new(&name)) {
                Err(e) if e.kind() == io::ErrorKind::NotFound && !create => return Ok(None),
                Err(e) if e.kind() == io::ErrorKind::NotFound && !created => continue,
                other => other?,
            };
            dir.lock()?;
            match linked(&parent, &dir) {
                Ok(false) if !created => continue,
                Ok(false) => return Err(unsafe_entry()),
                result => {
                    result?;
                }
            }
            let magic = format!("minifield-metal-scratch-v1:{}\n", identity(&dir)?);
            let marker = if created {
                let mut file = dir.create(MARKER)?;
                file.write_all(magic.as_bytes())?;
                file
            } else {
                let mut file = dir.verified(MARKER, &dir.stat(MARKER)?)?;
                let mut data = [0; 96];
                if file.metadata()?.len() != magic.len() as u64 {
                    return Err(unsafe_entry());
                }
                file.read_exact(&mut data[..magic.len()])?;
                if &data[..magic.len()] != magic.as_bytes() {
                    return Err(unsafe_entry());
                }
                file
            };
            let mut abandoned = None;
            dir.scan(|leaf, stat| {
                if leaf == MARKER {
                    return Ok(());
                }
                let file = leaf
                    .to_str()
                    .filter(|s| output_name(s))
                    .ok_or_else(unsafe_entry)?;
                if abandoned.is_some() {
                    return Err(unsafe_entry());
                }
                abandoned = Some((file.to_string(), stat));
                Ok(())
            })?;
            if let Some((old, stat)) = abandoned {
                if clear && old != output {
                    return Ok(None);
                }
                dir.remove_native(&old, &stat)?;
            }
            return Ok(Some(Self {
                parent,
                dir,
                marker,
                root: parent_path.join(name),
                output,
                retired: false,
            }));
        }
    }

    fn path(&self) -> PathBuf {
        self.root.join(&self.output)
    }

    fn verify(&self) -> io::Result<()> {
        if !linked(&self.parent, &self.dir)? {
            return Err(unsafe_entry());
        }
        self.dir.check(MARKER, &self.marker)
    }

    fn retire(&mut self) -> io::Result<()> {
        self.retired = true;
        self.verify()?;
        match self.dir.stat(&self.output) {
            Ok(stat) => self.dir.remove_native(&self.output, &stat)?,
            Err(e) if e.kind() == io::ErrorKind::NotFound => (),
            Err(e) => return Err(e),
        }
        self.dir.scan(|leaf, _| {
            if leaf == MARKER {
                Ok(())
            } else {
                Err(unsafe_entry())
            }
        })?;
        self.verify()?;
        self.dir.unlink(MARKER, &self.marker)?;
        fs::unlinkat(&self.parent.0, slot_name().as_str(), AtFlags::REMOVEDIR)?;
        Ok(())
    }
}

fn linked(parent: &Directory, dir: &Directory) -> io::Result<bool> {
    let stat = match parent.stat(&slot_name()) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        other => other?,
    };
    let opened = fs::fstat(&dir.0)?;
    Ok(stat.st_dev == opened.st_dev && stat.st_ino == opened.st_ino)
}

impl Drop for Slot {
    fn drop(&mut self) {
        if !self.retired {
            let _ = self.retire();
        }
    }
}

pub fn recover(cache: &Directory, clear: bool) -> io::Result<()> {
    if let Some(mut slot) = Slot::acquire(Path::new(PARENT), cache, false, clear)? {
        slot.retire()?;
    }
    Ok(())
}

fn copy_archive(
    file: &mut File,
    destination: &mut impl Write,
    len: u64,
    digest: &str,
) -> io::Result<bool> {
    match transfer(file, destination, len) {
        Ok(actual) => Ok(actual == digest),
        Err(TransferError::Input(_)) => Ok(false),
        Err(TransferError::Output(error)) => Err(error),
    }
}

fn input<T>(
    tx: &Transaction<'_>,
    file: &mut File,
    len: u64,
    digest: &str,
    consume: impl FnOnce(&Path) -> Option<T>,
) -> io::Result<Option<T>> {
    let slot = Slot::acquire(Path::new(PARENT), &tx.dir, true, false)?.ok_or_else(unsafe_entry)?;
    let mut copy = slot.dir.create(&slot.output)?;
    if !copy_archive(file, &mut copy, len, digest)? {
        return Ok(None);
    }
    copy.flush()?;
    slot.verify()?;
    slot.dir.check(&slot.output, &copy)?;
    Ok(consume(&slot.path()))
}

fn publish(tx: &Transaction<'_>, serialize: impl FnOnce(&Path) -> bool) -> io::Result<bool> {
    let slot = Slot::acquire(Path::new(PARENT), &tx.dir, true, false)?.ok_or_else(unsafe_entry)?;
    slot.verify()?;
    slot.dir.absent(&slot.output)?;
    // Only native serialization needs a durable ownership marker before
    // producing unknown-size output. A verified hit uses a transient copy.
    slot.marker.sync_all()?;
    if !serialize(&slot.path()) {
        return Ok(false);
    }
    slot.verify()?;
    let mut file = slot
        .dir
        .native_output(&slot.output, &slot.dir.stat(&slot.output)?)?;
    let len = file.metadata()?.len();
    if len == 0 || len > tx.config.max_bytes {
        return Ok(false);
    }
    let digest = transfer(&mut file, &mut io::sink(), len)?;
    file.rewind()?;
    tx.publish(file, len, &digest)
}

/// Load a verified physical archive copy or construct once and serialize to
/// a private, recoverable output outside the capped directory. `live` receives
/// whether an archive should be prepared. Paths are valid only during calls.
/// Unreadable or rejected artifacts are discarded. Scratch failures bypass
/// caching without invalidating a verified source file.
///
/// # Errors
/// Only live construction failures propagate. Validate policy before device setup.
pub fn archive<T, E>(
    config: &KernelCacheConfig,
    key: impl FnOnce() -> Option<Key>,
    consume: impl FnOnce(&Path) -> Option<T>,
    live: impl FnOnce(bool) -> Result<T, E>,
    serialize: impl FnOnce(&T, &Path) -> bool,
) -> Result<(T, CacheRoute), E> {
    let mut tx = Transaction::open(config, || key().filter(|k| k.build.kind == Kind::Metal));
    if let Some(t) = &tx {
        match t.lookup(|file, len, digest| input(t, file, len, digest, consume)) {
            Ok(Some(value)) => return Ok((value, CacheRoute::Hit)),
            Err(_) => tx = None,
            Ok(None) => (),
        }
    }
    let prepare = tx.is_some() && config.max_bytes != 0;
    let value = live(prepare)?;
    let stored =
        prepare && tx.is_some_and(|t| publish(&t, |path| serialize(&value, path)).unwrap_or(false));
    Ok((value, miss(config, stored)))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used)]
    use super::*;
    use std::fs as disk;
    use std::io::{BufRead, Write};
    use std::os::unix::fs::{DirBuilderExt, symlink};
    use std::process::{Command, Stdio};
    use std::sync::mpsc;
    use std::time::Duration;

    #[test]
    #[ignore = "controlled by parent via a private cwd and pipes"]
    fn scratch_child() {
        let parent = std::env::current_dir().expect("cwd");
        let cache = Directory::open(&parent.join("first"), true).expect("cache");
        let slot = Slot::acquire(&parent, &cache, true, false)
            .expect("lock")
            .expect("created");
        slot.dir
            .create(&slot.output)
            .expect("output")
            .write_all(b"partial")
            .expect("write");
        println!("STAGED");
        io::stdout().flush().expect("signal");
        let mut signal = String::new();
        io::stdin().read_line(&mut signal).expect("barrier");
        panic!("parent should interrupt writer");
    }

    #[test]
    fn kernel_cache_archive_read_failure_invalidates_but_write_failure_preserves() {
        let parent = std::env::temp_dir()
            .canonicalize()
            .expect("physical temp")
            .join(format!("archive-copy-{}", std::process::id()));
        disk::DirBuilder::new()
            .mode(0o700)
            .create(&parent)
            .expect("new fixture parent");
        let config = KernelCacheConfig {
            enabled: true,
            directory: parent.clone(),
            ..KernelCacheConfig::default()
        };
        let key = Key::new(Kind::Metal, "gpu", "os", b"source", &[]);
        let path = parent.join(key.filename(b"archive"));
        let dir = Directory::open(&parent, true).expect("cache");
        dir.create(&key.filename(b"archive"))
            .expect("artifact")
            .write_all(b"archive")
            .expect("payload");
        drop(dir);

        let tx = Transaction::open(&config, || Some(key)).expect("transaction");
        let failed = tx.lookup(|file, len, digest| {
            let mut scratch = &mut [0; 1][..];
            copy_archive(file, &mut scratch, len, digest).map(|valid| valid.then_some(()))
        });
        assert!(failed.is_err());
        assert_eq!(disk::read(&path).expect("intact"), b"archive");
        let rejected = tx.lookup(|file, len, digest| {
            file.seek(io::SeekFrom::End(0))?;
            copy_archive(file, &mut io::sink(), len, digest).map(|valid| valid.then_some(()))
        });
        assert!(rejected.expect("rejection").is_none());
        assert!(!path.exists());
        assert!(
            tx.publish(&b"rebuilt"[..], 7, &crate::digest_hex(b"rebuilt"))
                .expect("rebuild")
        );
        drop(tx);
        disk::remove_dir_all(parent).expect("cleanup");
    }

    #[test]
    fn kernel_cache_clear_still_removes_entries_when_scratch_is_unmarked() {
        let parent = std::env::temp_dir()
            .canonicalize()
            .expect("physical temp")
            .join(format!("scratch-clear-{}", std::process::id()));
        disk::DirBuilder::new()
            .mode(0o700)
            .create(&parent)
            .expect("new fixture parent");
        let root = parent.join("cache");
        let dir = Directory::open(&root, true).expect("cache");
        let name = Key::new(Kind::Metal, "gpu", "os", b"src", &[]).filename(b"data");
        dir.create(&name)
            .expect("entry")
            .write_all(b"data")
            .expect("data");
        let slot = parent.join(slot_name());
        disk::DirBuilder::new()
            .mode(0o700)
            .create(&slot)
            .expect("unmarked");
        disk::write(root.join("other"), b"keep").expect("sentinel");
        let recovery = Slot::acquire(&parent, &dir, false, true).map(drop);
        assert!(crate::store::clear_locked(&dir, recovery).is_err());
        assert!(!root.join(name).exists());
        assert_eq!(disk::read(root.join("other")).expect("sentinel"), b"keep");
        assert_eq!(disk::read_dir(slot).expect("unmarked retained").count(), 0);
        drop(dir);
        disk::remove_dir_all(parent).expect("cleanup");
    }

    #[test]
    fn kernel_cache_scratch_interrupt_and_isolation() {
        let parent = std::env::temp_dir()
            .canonicalize()
            .expect("temp")
            .join(format!("scratch-{}", std::process::id()));
        disk::DirBuilder::new()
            .mode(0o700)
            .create(&parent)
            .expect("parent");
        let path = parent.join(slot_name());
        let second = Directory::open(&parent.join("second"), true).expect("second");
        assert!(Directory::open(&path.join("nested"), true).is_err());
        assert!(
            Slot::acquire(&parent, &second, false, true)
                .expect("no slot")
                .is_none()
        );
        assert!(!path.exists());
        symlink(parent.join("second"), &path).expect("root trap");
        assert!(Slot::acquire(&parent, &second, true, false).is_err());
        disk::remove_file(&path).expect("root trap");
        disk::DirBuilder::new()
            .mode(0o700)
            .create(&path)
            .expect("unmarked");
        assert!(Slot::acquire(&parent, &second, true, false).is_err());
        assert_eq!(disk::read_dir(&path).expect("untouched").count(), 0);
        disk::remove_dir(&path).expect("unmarked");
        for clear in [false, true] {
            let mut child = Command::new(std::env::current_exe().expect("test executable"))
                .args([
                    "--exact",
                    "metal_scratch::tests::scratch_child",
                    "--ignored",
                    "--nocapture",
                ])
                .current_dir(&parent)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .expect("writer");
            let pipe = child.stdout.take().expect("output");
            let (tx, rx) = mpsc::channel();
            let reader = std::thread::spawn(move || {
                for line in io::BufReader::new(pipe).lines().map_while(Result::ok) {
                    if line.contains("STAGED") {
                        let _ = tx.send(());
                        break;
                    }
                }
            });
            let staged = rx.recv_timeout(Duration::from_secs(10));
            let locked =
                File::open(&path).and_then(|file| file.try_lock().map_err(io::Error::from));
            let _ = child.kill();
            child.wait().expect("reap");
            reader.join().expect("reader");
            staged.expect("scratch barrier");
            assert!(locked.is_err());
            assert_eq!(disk::read_dir(&path).expect("slot").count(), 2);
            assert!(
                Slot::acquire(&parent, &second, false, true)
                    .expect("other clear")
                    .is_none()
            );
            assert_eq!(disk::read_dir(&path).expect("unchanged").count(), 2);
            let first = Directory::open(&parent.join("first"), false).expect("first");
            let cache = if clear { &first } else { &second };
            drop(Slot::acquire(&parent, cache, false, clear).expect("recover"));
            assert!(!path.exists());
        }
        let slot = Slot::acquire(&parent, &second, true, false)
            .expect("lock")
            .expect("slot");
        let trap = slot.path();
        symlink(parent.join("sentinel"), &trap).expect("trap");
        drop(slot);
        assert!(Slot::acquire(&parent, &second, true, false).is_err());
        assert!(trap.is_symlink());
        disk::remove_file(&trap).expect("trap");
        let foreign = parent.join("sentinel");
        disk::write(&foreign, b"keep").expect("sentinel");
        disk::hard_link(&foreign, &trap).expect("output hard link");
        assert!(Slot::acquire(&parent, &second, true, false).is_err());
        assert_eq!(disk::read(&trap).expect("hard link retained"), b"keep");
        disk::remove_file(&trap).expect("hard link");
        disk::write(path.join("other"), b"keep").expect("foreign");
        assert!(Slot::acquire(&parent, &second, true, false).is_err());
        assert_eq!(disk::read(path.join("other")).expect("foreign"), b"keep");
        disk::remove_file(path.join("other")).expect("foreign");
        disk::remove_file(path.join(MARKER)).expect("marker");
        symlink(&foreign, path.join(MARKER)).expect("marker trap");
        assert!(Slot::acquire(&parent, &second, true, false).is_err());
        assert_eq!(disk::read(&foreign).expect("sentinel"), b"keep");
        disk::remove_file(path.join(MARKER)).expect("marker trap");
        disk::write(path.join(MARKER), b"invalid").expect("marker");
        assert!(Slot::acquire(&parent, &second, true, false).is_err());
        assert_eq!(disk::read(path.join(MARKER)).expect("marker"), b"invalid");
        disk::remove_dir_all(parent).expect("cleanup");
    }
}
