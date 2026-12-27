//! All cache access is relative to pinned directory descriptors.
use std::ffi::OsStr;
use std::fs::File;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path};

use rustix::fs::{self, AtFlags, FileType, Mode, OFlags, Stat};
use rustix::process::geteuid;

const DIRECTORY: OFlags = OFlags::DIRECTORY
    .union(OFlags::NOFOLLOW)
    .union(OFlags::CLOEXEC);
const LEAF: OFlags = OFlags::NOFOLLOW
    .union(OFlags::NONBLOCK)
    .union(OFlags::CLOEXEC);

pub fn unsafe_entry() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "unsafe or changed kernel cache entry",
    )
}

pub struct Directory(pub File);

fn user_file(stat: &Stat) -> bool {
    FileType::from_raw_mode(stat.st_mode) == FileType::RegularFile
        && stat.st_uid == geteuid().as_raw()
        && stat.st_nlink == 1
}

pub fn owned(stat: &Stat) -> bool {
    user_file(stat) && stat.st_mode & 0o7777 == 0o600
}

fn same(a: &Stat, b: &Stat) -> bool {
    a.st_dev == b.st_dev && a.st_ino == b.st_ino
}

impl Directory {
    pub fn open(path: &Path, create: bool) -> io::Result<Self> {
        let mut normal = false;
        for component in path.components() {
            match component {
                Component::Normal(name) => {
                    #[cfg(target_os = "macos")]
                    if crate::metal_scratch::reserved(name) {
                        return Err(unsafe_entry());
                    }
                    if name.as_bytes().contains(&0) {
                        return Err(unsafe_entry());
                    }
                    normal = true;
                }
                Component::RootDir | Component::CurDir => (),
                _ => return Err(unsafe_entry()),
            }
        }
        if !normal {
            return Err(unsafe_entry());
        }
        let mut dir = Self(
            fs::open(
                if path.is_absolute() { "/" } else { "." },
                DIRECTORY,
                Mode::empty(),
            )?
            .into(),
        );
        for component in path.components() {
            let Component::Normal(part) = component else {
                continue;
            };
            dir = match dir.child(part) {
                Err(e) if create && e.kind() == io::ErrorKind::NotFound => {
                    match fs::mkdirat(&dir.0, part, Mode::RWXU) {
                        Ok(()) | Err(rustix::io::Errno::EXIST) => (),
                        Err(e) => return Err(e.into()),
                    }
                    dir.child(part)?
                }
                other => other?,
            };
        }
        dir.lock()?;
        Ok(dir)
    }

    pub fn child(&self, part: &OsStr) -> io::Result<Self> {
        Ok(Self(
            fs::openat(&self.0, part, DIRECTORY, Mode::empty())?.into(),
        ))
    }

    pub fn lock(&self) -> io::Result<()> {
        let meta = self.0.metadata()?;
        if meta.uid() != geteuid().as_raw() || meta.mode() & 0o7777 != 0o700 {
            return Err(unsafe_entry());
        }
        self.0.lock()
    }

    pub fn scan(&self, mut visit: impl FnMut(&OsStr, Stat) -> io::Result<()>) -> io::Result<()> {
        let entries = fs::Dir::read_from(&self.0)?;
        for entry in entries {
            let entry = entry?;
            let name = OsStr::from_bytes(entry.file_name().to_bytes());
            if name == "." || name == ".." {
                continue;
            }
            let stat = fs::statat(&self.0, name, AtFlags::SYMLINK_NOFOLLOW)?;
            visit(name, stat)?;
        }
        Ok(())
    }

    pub fn stat(&self, name: &str) -> io::Result<Stat> {
        Ok(fs::statat(&self.0, name, AtFlags::SYMLINK_NOFOLLOW)?)
    }

    pub fn absent(&self, name: &str) -> io::Result<()> {
        match self.stat(name) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
            Ok(_) => Err(unsafe_entry()),
        }
    }

    pub fn check(&self, name: &str, file: &File) -> io::Result<()> {
        let stat = self.stat(name)?;
        if !owned(&stat) || !same(&stat, &fs::fstat(file)?) {
            return Err(unsafe_entry());
        }
        Ok(())
    }

    pub fn verified(&self, name: &str, original: &Stat) -> io::Result<File> {
        if !owned(original) {
            return Err(unsafe_entry());
        }
        let file = File::from(fs::openat(
            &self.0,
            name,
            LEAF | OFlags::RDONLY,
            Mode::empty(),
        )?);
        let stat = fs::fstat(&file)?;
        if !owned(&stat) || !same(&stat, original) || stat.st_size != original.st_size {
            return Err(unsafe_entry());
        }
        self.check(name, &file)?;
        Ok(file)
    }

    // Metal, not the runtime, chooses the output creation mode. Only inside
    // the locked, marked private slot may a native output be owner-writable 0644.
    #[cfg(target_os = "macos")]
    pub fn native_output(&self, name: &str, original: &Stat) -> io::Result<File> {
        if !user_file(original) || !matches!(original.st_mode & 0o7777, 0o600 | 0o644) {
            return Err(unsafe_entry());
        }
        let file = File::from(fs::openat(
            &self.0,
            name,
            LEAF | OFlags::RDONLY,
            Mode::empty(),
        )?);
        let current = fs::fstat(&file)?;
        if !same(original, &current)
            || !user_file(&current)
            || current.st_mode != original.st_mode
            || current.st_size != original.st_size
            || !same(&self.stat(name)?, &current)
        {
            return Err(unsafe_entry());
        }
        Ok(file)
    }

    #[cfg(target_os = "macos")]
    pub fn remove_native(&self, name: &str, original: &Stat) -> io::Result<()> {
        let _file = self.native_output(name, original)?;
        fs::unlinkat(&self.0, name, AtFlags::empty())?;
        Ok(())
    }

    pub fn create(&self, name: &str) -> io::Result<File> {
        let file = File::from(fs::openat(
            &self.0,
            name,
            LEAF | OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL,
            Mode::RUSR | Mode::WUSR,
        )?);
        self.check(name, &file)?;
        Ok(file)
    }

    pub fn unlink(&self, name: &str, file: &File) -> io::Result<()> {
        self.check(name, file)?;
        fs::unlinkat(&self.0, name, AtFlags::empty())?;
        Ok(())
    }

    pub fn remove(&self, name: &str, stat: &Stat) -> io::Result<()> {
        let file = self.verified(name, stat)?;
        self.unlink(name, &file)
    }
}
