#![allow(clippy::expect_used)]

use super::*;
use crate::directory::Directory;
use crate::store::sweep;
use std::cell::Cell;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, OpenOptionsExt, PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir()
            .canonicalize()
            .expect("physical temp")
            .join(format!(
                "minifield-cache-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&path)
            .expect("fixture");
        Self(path)
    }
    fn config(&self) -> KernelCacheConfig {
        KernelCacheConfig {
            enabled: true,
            directory: self.0.clone(),
            max_bytes: 100,
            target_bytes_after_evict: 50,
            purge_mismatched_on_open: false,
            ..KernelCacheConfig::default()
        }
    }
    fn seed(&self, name: &str, bytes: &[u8], time: SystemTime) -> PathBuf {
        let path = self.0.join(name);
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
            .expect("seed");
        f.write_all(bytes).expect("fixture bytes");
        f.set_modified(time).expect("mtime");
        path
    }
    fn total(&self) -> u64 {
        fs::read_dir(&self.0)
            .expect("list")
            .map(|e| e.expect("entry").metadata().expect("stat").len())
            .sum()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).expect("fixture cleanup");
    }
}
fn key(i: u8) -> Key {
    Build::new(Kind::Ptx, "1", "device", "driver").key(&[i], &[])
}
fn load(config: &KernelCacheConfig, i: u8, n: usize) -> CacheRoute {
    let bytes = vec![i; n];
    let (out, route) = ptx(
        config,
        || Some(key(i)),
        |data| Some(data.to_vec()),
        || Ok::<_, ()>((bytes.clone(), bytes.clone())),
    )
    .expect("live");
    assert_eq!(out, bytes);
    route
}

#[test]
fn kernel_cache_monolithic_rebuilds_purge_only_when_requested() {
    for kind in [Kind::Ptx, Kind::Metal] {
        let original = Key::new(kind, "gpu", "driver", b"source", &["a", "b"]);
        for next in [
            Key::new(kind, "gpu", "driver", b"changed", &["a", "b"]),
            Key::new(kind, "gpu", "driver", b"source", &["b", "a"]),
        ] {
            let fixture = Fixture::new();
            let mut config = fixture.config();
            let stale = fixture.seed(&original.filename(b"old"), b"old", SystemTime::now());
            let result = ptx(
                &config,
                || Some(next.clone()),
                |_| panic!("stale artifact consumed"),
                || Ok::<_, ()>(((), b"new".to_vec())),
            );
            assert_eq!(result, Ok(((), CacheRoute::Populated)));
            assert!(stale.exists());
            config.purge_mismatched_on_open = true;
            next.build.open(&config).expect("maintenance");
            assert!(!stale.exists());
            assert_eq!(
                fs::read(fixture.0.join(next.filename(b"new"))).expect("current"),
                b"new"
            );
        }
    }
}

#[test]
fn kernel_cache_independent_kernels_share_a_build() {
    let fixture = Fixture::new();
    let mut config = fixture.config();
    config.purge_mismatched_on_open = true;
    assert_eq!(load(&config, 1, 20), CacheRoute::Populated);
    assert_eq!(load(&config, 2, 30), CacheRoute::Populated);
    assert_eq!(load(&config, 1, 20), CacheRoute::Hit);
    assert_eq!(load(&config, 2, 30), CacheRoute::Hit);
}

#[test]
fn kernel_cache_disabled_and_invalid_do_not_mutate() {
    let d = Fixture::new();
    let mut c = d.config();
    c.directory.push("missing");
    c.enabled = false;
    c.target_bytes_after_evict = 101;
    let run = |cfg: &KernelCacheConfig| {
        ptx(
            cfg,
            || panic!("identity"),
            |_| panic!("consume"),
            || Ok::<_, ()>((7, vec![1])),
        )
    };
    assert_eq!(run(&c), Ok((7, CacheRoute::Disabled)));
    assert!(!c.directory.exists());
    c.enabled = true;
    assert!(validate(&c).is_err());
    assert_eq!(run(&c), Ok((7, CacheRoute::Bypass)));
    assert!(!c.directory.exists());
    c.directory.clear();
    c.max_bytes = 101;
    assert!(validate(&c).is_err());
    let past = SystemTime::UNIX_EPOCH + Duration::from_secs(100);
    let p = d.seed(&key(1).filename(&[1]), &[1], past);
    assert_eq!(
        run(&KernelCacheConfig {
            enabled: false,
            ..d.config()
        }),
        Ok((7, CacheRoute::Disabled))
    );
    assert_eq!(p.metadata().expect("stat").modified().expect("time"), past);
}

#[test]
fn kernel_cache_corruption_and_rejection_rebuild_once() {
    let d = Fixture::new();
    let c = d.config();
    let p = d.0.join(key(1).filename(&[1; 3]));
    assert_eq!(load(&c, 1, 3), CacheRoute::Populated);
    File::open(&p)
        .expect("entry")
        .set_modified(SystemTime::now() - Duration::from_secs(600))
        .expect("age");
    let before = SystemTime::now() - Duration::from_secs(1);
    let hit = ptx(
        &c,
        || Some(key(1)),
        |b| Some(b.to_vec()),
        || -> Result<_, ()> { panic!("compiled") },
    );
    assert_eq!(hit, Ok((vec![1; 3], CacheRoute::Hit)));
    assert!(p.metadata().expect("file").modified().expect("mtime") >= before);
    for bad in [&[][..], &[2, 2, 2], &[1], &[1, 1, 1, 0]] {
        fs::write(&p, bad).expect("corrupt");
        assert_eq!(
            ptx(
                &c,
                || Some(key(1)),
                |_| panic!("bad digest"),
                || Ok::<_, ()>((1, vec![1; 3]))
            ),
            Ok((1, CacheRoute::Populated))
        );
    }
    let calls = Cell::new(0);
    assert_eq!(
        ptx(
            &c,
            || Some(key(1)),
            |_| None::<u8>,
            || {
                calls.set(calls.get() + 1);
                assert!(!p.exists());
                Err("live")
            }
        ),
        Err("live")
    );
    assert_eq!(calls.get(), 1);
    assert_eq!(d.total(), 0);
}

#[test]
fn kernel_cache_pressure_and_reopen() {
    for (n, target) in [(50, 50), (51, 50), (100, 50), (51, 0)] {
        let d = Fixture::new();
        let mut c = d.config();
        c.target_bytes_after_evict = target;
        assert_eq!(load(&c, 1, n), CacheRoute::Populated);
        assert_eq!(load(&c, 1, n), CacheRoute::Hit);
        assert_eq!(load(&c, 2, 101), CacheRoute::Bypass);
        assert_eq!(d.total(), n as u64);
    }
    for (sizes, incoming, expected) in [
        (&[49][..], 51, 100),
        (&[20, 30, 40], 20, 20),
        (&[60, 30], 20, 50),
        (&[99], 51, 99),
    ] {
        let d = Fixture::new();
        let c = d.config();
        for (i, n) in sizes.iter().enumerate() {
            let data = vec![0; *n];
            d.seed(
                &key(u8::try_from(i).expect("small")).filename(&data),
                &data,
                SystemTime::now() - Duration::from_secs(300 - i as u64),
            );
        }
        let route = load(&c, 7, incoming);
        assert_eq!(
            route,
            if expected == 99 {
                CacheRoute::Bypass
            } else {
                CacheRoute::Populated
            }
        );
        assert_eq!(d.total(), expected);
    }
    let d = Fixture::new();
    let mut c = d.config();
    for i in 0..40 {
        assert_eq!(load(&c, i, 17), CacheRoute::Populated);
        assert!(d.total() <= 100);
    }
    c.max_bytes = 0;
    c.target_bytes_after_evict = 0;
    assert_eq!(load(&c, 50, 1), CacheRoute::Bypass);
    assert_eq!(d.total(), 0);
}

#[test]
fn kernel_cache_age_and_intervening_changes() {
    let d = Fixture::new();
    let mut c = d.config();
    c.max_age_secs = 60;
    let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000);
    let mut paths = Vec::new();
    for age in [61, 60, 59] {
        let name = key(age).filename(&[age]);
        let time = now - Duration::from_secs(age.into());
        paths.push(d.seed(&name, &[age], time));
        paths.push(d.seed(&format!("{}.tmp.42", key(age).identity), &[age], time));
    }
    let future = d.seed(&key(9).filename(&[9]), &[9], now + Duration::from_secs(9));
    let dir = Directory::open(&d.0, false).expect("open");
    sweep(&dir, &c, &key(9).build, None, now, 0).expect("sweep");
    for (i, p) in paths.iter().enumerate() {
        assert_eq!(p.exists(), i >= 2);
    }
    assert!(future.exists());
    drop(dir);
    c.max_age_secs = u64::MAX;
    c.purge_mismatched_on_open = true;
    key(9).build.open(&c).expect("compatible open");
    assert!(future.exists());
    Build::new(Kind::Ptx, "older", "device", "driver")
        .open(&c)
        .expect("different ABI");
    assert!(!future.exists());
    let old = key(2).filename(&[2]).replace("-v1-", "-v2-");
    let changed = ptx(
        &c,
        || Some(key(3)),
        |_| None,
        || {
            assert!(!future.exists());
            d.seed(&old, &[2], SystemTime::now());
            Ok::<_, ()>(((), vec![3]))
        },
    );
    assert_eq!(changed, Ok(((), CacheRoute::Populated)));
    assert!(!d.0.join(old).exists());
}

#[test]
fn kernel_cache_foreign_pressure_and_collisions() {
    let d = Fixture::new();
    let c = d.config();
    let sentinel = d.seed("foreign", &[0; 35], SystemTime::now());
    assert_eq!(load(&c, 1, 60), CacheRoute::Populated);
    assert_eq!(load(&c, 2, 20), CacheRoute::Bypass);
    assert_eq!(d.total(), 95);
    let name = key(3).filename(&[3]);
    let tmp =
        d.0.join(format!("{}.tmp.{}", key(3).identity, std::process::id()));
    symlink("x", &tmp).expect("trap");
    assert_eq!(load(&c, 3, 1), CacheRoute::Bypass);
    assert!(tmp.is_symlink());
    symlink("foreign", d.0.join(name)).expect("trap");
    clear(&d.0).expect("clear");
    assert_eq!(load(&c, 3, 1), CacheRoute::Bypass);
    assert_eq!(fs::read(sentinel).expect("sentinel"), vec![0; 35]);
    let huge = d.seed(&key(4).filename(&[4]), &[], SystemTime::now());
    File::options()
        .write(true)
        .open(&huge)
        .expect("file")
        .set_len(1 << 34)
        .expect("sparse");
    assert_eq!(load(&c, 4, 1), CacheRoute::Populated);
    assert_eq!(d.total(), 44);
}

#[test]
fn kernel_cache_refresh_lru_ties_and_zero_ttl() {
    let d = Fixture::new();
    let mut c = d.config();
    let past = SystemTime::now() - Duration::from_secs(100);
    let paths: Vec<_> = (1..=3)
        .map(|i| d.seed(&key(i).filename(&[i; 30]), &[i; 30], past))
        .collect();
    assert_eq!(load(&c, 1, 30), CacheRoute::Hit);
    c.target_bytes_after_evict = 80;
    assert_eq!(load(&c, 4, 20), CacheRoute::Populated);
    assert!(paths[0].exists());
    assert!(!std::cmp::min(&paths[1], &paths[2]).exists());
    assert!(std::cmp::max(&paths[1], &paths[2]).exists());
    assert_eq!(d.total(), 80);
    let dir = Directory::open(&d.0, false).expect("lock");
    c.max_age_secs = 0;
    let boundary = SystemTime::now() + Duration::from_secs(1);
    File::open(&paths[0])
        .expect("live")
        .set_modified(boundary)
        .expect("touch");
    sweep(&dir, &c, &key(1).build, None, boundary, 0).expect("exact boundary");
    assert_eq!(d.total(), 30);
    sweep(
        &dir,
        &c,
        &key(1).build,
        None,
        boundary + Duration::from_nanos(1),
        0,
    )
    .expect("expired");
    assert_eq!(d.total(), 0);
}

#[test]
fn kernel_cache_verified_delete_rejects_replacement() {
    let d = Fixture::new();
    let dir = Directory::open(&d.0, false).expect("locked");
    let name = key(1).filename(&[1]);
    let path = d.seed(&name, &[1], SystemTime::now());
    let stat = dir.stat(&name).expect("stat");
    let pinned = dir.verified(&name, &stat).expect("open");
    fs::rename(&path, d.0.join("moved")).expect("move");
    d.seed(&name, &[8], SystemTime::now());
    assert!(dir.unlink(&name, &pinned).is_err());
    assert!(dir.remove(&name, &stat).is_err());
    assert_eq!(fs::read(&path).expect("still present"), [8]);
}

#[test]
fn kernel_cache_staged_size_and_failed_publication() {
    use crate::store::Transaction;
    use std::io::{self, Read};
    struct Interfere<'a>(&'a Fixture, Option<PathBuf>);
    impl Read for Interfere<'_> {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            if let Some(target) = self.1.take() {
                assert_eq!(self.0.total(), 49);
                let pending = format!("{}.tmp.{}", key(1).identity, std::process::id());
                assert!(self.0.0.join(pending).is_file());
                buffer.fill(1);
                fs::write(target, [])?;
                return Ok(buffer.len());
            }
            assert_eq!(self.0.total(), 100);
            Ok(0)
        }
    }
    let d = Fixture::new();
    let c = d.config();
    d.seed("foreign", &[1; 49], SystemTime::now());
    let tx = Transaction::open(&c, || Some(key(1))).expect("open");
    let digest = digest_hex(&[1; 51]);
    assert!(tx.publish(&[1; 4][..], 51, &digest).is_err());
    assert_eq!(d.total(), 49);
    let final_name = d.0.join(key(1).filename(&[1; 51]));
    assert!(
        tx.publish(Interfere(&d, Some(final_name.clone())), 51, &digest)
            .is_err()
    );
    assert_eq!(fs::read(final_name).expect("collision"), Vec::<u8>::new());
    assert_eq!(fs::read_dir(&d.0).expect("list").count(), 2);
}

#[test]
#[ignore = "run by scoped clear with a private fixture as the working directory"]
fn bind_fixture_socket() {
    let cwd = std::env::current_dir().expect("fixture cwd");
    assert!(cwd.join("sentinel").is_file());
    std::os::unix::net::UnixListener::bind("socket").expect("relative socket");
}

#[test]
fn kernel_cache_scoped_clear_and_unsafe_paths() {
    let d = Fixture::new();
    let now = SystemTime::now();
    let missing = d.0.join("absent");
    clear(&missing).expect("absent");
    assert!(!missing.exists());
    let owned = d.seed(&key(1).filename(&[1]), &[1], now);
    let tmp = d.seed(&format!("{}.tmp.1", key(2).identity), &[2], now);
    let identity = key(3).identity;
    let near = key(3).filename(&[3]);
    for name in [
        "other.tmp.3".to_string(),
        format!("{near}.tmp.123"),
        format!("{identity}.tmp.+1"),
        format!("{identity}.tmp.01"),
        format!("{identity}.tmp.0"),
        format!("{identity}.tmp.42.extra"),
        format!("{}.tmp.42", identity.to_uppercase()),
        format!("{}.tmp.42", &identity[1..]),
        format!("0{identity}.tmp.42"),
        format!("{identity}.tmp.4294967296"),
        near.to_uppercase(),
        format!("{near}.bak"),
    ] {
        d.seed(&name, &[8], now);
    }
    let foreign = d.seed("sentinel", &[9], now);
    let path = |i| d.0.join(key(i).filename(&[i]));
    fs::hard_link(&foreign, path(4)).expect("hardlink");
    fs::hard_link(&foreign, d.0.join(format!("{identity}.tmp.3"))).expect("pending hardlink");
    symlink(&foreign, d.0.join(format!("{identity}.tmp.4"))).expect("pending symlink");
    symlink(&foreign, path(5)).expect("symlink");
    fs::create_dir(path(6)).expect("subdir");
    // Unix socket paths have a small fixed limit even when TMPDIR is long.
    // Bind relative to the fixture without changing the parallel tests' cwd.
    assert!(
        std::process::Command::new(std::env::current_exe().expect("test binary"))
            .current_dir(&d.0)
            .args(["--exact", "tests::bind_fixture_socket", "--ignored"])
            .status()
            .expect("socket fixture")
            .success()
    );
    assert!(
        d.0.join("socket")
            .symlink_metadata()
            .expect("socket")
            .file_type()
            .is_socket()
    );
    #[cfg(target_os = "linux")]
    rustix::fs::mkfifoat(rustix::fs::CWD, path(7), rustix::fs::Mode::RUSR).expect("fifo");
    #[cfg(target_os = "macos")]
    assert!(
        std::process::Command::new("/usr/bin/mkfifo")
            .arg(path(7))
            .status()
            .expect("fifo")
            .success()
    );
    symlink(&d.0, path(8)).expect("root trap");
    assert!(clear(&path(8)).is_err());
    assert!(clear(&path(8).join("nested")).is_err());
    assert!(clear(&d.0.join("missing/../bad")).is_err());
    assert!(clear(Path::new("/")).is_err());
    fs::set_permissions(&d.0, fs::Permissions::from_mode(0o755)).expect("shared");
    assert!(clear(&d.0).is_err());
    assert!(owned.exists());
    fs::set_permissions(&d.0, fs::Permissions::from_mode(0o700)).expect("private");
    let count = fs::read_dir(&d.0).expect("list").count();
    clear(&d.0).expect("clear");
    clear(&d.0).expect("repeat");
    assert!(!owned.exists());
    assert!(!tmp.exists());
    assert_eq!(fs::read_dir(&d.0).expect("list").count(), count - 2);
    assert_eq!(fs::read(foreign).expect("sentinel"), vec![9]);
}
