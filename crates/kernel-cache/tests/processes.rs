#![cfg(any(target_os = "linux", target_os = "macos"))]
#![allow(clippy::expect_used)]

use minifield_kernel_cache::{CacheRoute, KernelCacheConfig, Key, Kind, clear, ptx};
use std::fs;
use std::io::{self, BufRead, Write};
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Barrier, mpsc};
use std::time::{Duration, Instant};

fn key(i: u8) -> Key {
    Key::new(Kind::Ptx, "test", "1", &[i], &[])
}
fn config(path: &Path) -> KernelCacheConfig {
    KernelCacheConfig {
        enabled: true,
        directory: path.into(),
        max_bytes: 100,
        target_bytes_after_evict: 70,
        purge_mismatched_on_open: false,
        ..KernelCacheConfig::default()
    }
}

#[test]
#[ignore = "controlled by parent through stdin"]
fn kernel_cache_child() {
    let mut lines = io::stdin().lock().lines();
    let read = |line: Option<io::Result<String>>| line.expect("command").expect("read");
    let command = read(lines.next());
    let dir = std::env::current_dir().expect("private cwd");
    println!("READY");
    if command == "clear" {
        clear(&dir).expect("clear");
        println!("CLEARED");
        return;
    }
    let id = command.parse::<u8>().expect("id");
    let (bytes, route) = ptx(
        &config(&dir),
        || Some(key(id)),
        |data| Some(data.to_vec()),
        || {
            println!("LOCKED");
            io::stdout().flush().expect("barrier");
            assert_eq!(read(lines.next()), "resume");
            Ok::<_, ()>((vec![id; 55], vec![id; 55]))
        },
    )
    .expect("transaction");
    assert_eq!(bytes, vec![id; 55]);
    println!("ROUTE:{route:?}");
}

struct Worker {
    child: Child,
    output: mpsc::Receiver<String>,
}
impl Worker {
    fn start(path: &Path, command: &str) -> Self {
        let mut child = Command::new(std::env::current_exe().expect("executable"))
            .args(["--ignored", "--exact", "kernel_cache_child", "--nocapture"])
            .current_dir(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn");
        let stdout = child.stdout.take().expect("pipe");
        let (tx, output) = mpsc::channel();
        std::thread::spawn(move || {
            for line in io::BufReader::new(stdout).lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        let mut worker = Self { child, output };
        worker.send(command);
        worker.until("READY");
        worker
    }
    fn send(&mut self, msg: &str) {
        writeln!(self.child.stdin.as_mut().expect("stdin"), "{msg}").expect("send");
    }
    fn until(&self, text: &str) {
        let end = Instant::now() + Duration::from_secs(15);
        loop {
            let line = self
                .output
                .recv_timeout(end.saturating_duration_since(Instant::now()))
                .expect("child output");
            if line.contains(text) {
                return;
            }
        }
    }
    fn finish(mut self, text: &str) {
        self.until(text);
        let end = Instant::now() + Duration::from_secs(15);
        loop {
            if let Some(status) = self.child.try_wait().expect("child") {
                assert!(status.success());
                break;
            }
            assert!(Instant::now() < end, "child stalled");
            std::thread::yield_now();
        }
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
struct Root(PathBuf);
impl Drop for Root {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).expect("cleanup");
    }
}

#[test]
fn kernel_cache_process_and_thread_serialization() {
    let path = std::env::temp_dir()
        .canonicalize()
        .expect("physical path")
        .join(format!("minifield-process-{}", std::process::id()));
    fs::DirBuilder::new()
        .mode(0o700)
        .create(&path)
        .expect("directory");
    let _root = Root(path.clone());
    fs::write(path.join("keep"), b"safe").expect("sentinel");
    let mut first = Worker::start(&path, "1");
    first.until("LOCKED");
    let second = Worker::start(&path, "1");
    first.send("resume");
    first.finish("ROUTE:Populated");
    second.finish("ROUTE:Hit");
    let mut a = Worker::start(&path, "2");
    a.until("LOCKED");
    let mut b = Worker::start(&path, "3");
    b.send("resume");
    a.send("resume");
    a.finish("ROUTE:Populated");
    b.finish("ROUTE:Populated");
    assert_eq!(
        fs::read(path.join(key(3).filename(&[3; 55]))).expect("winner"),
        vec![3; 55]
    );
    assert_eq!(fs::read_dir(&path).expect("dir").count(), 2);
    let dead = Worker::start(&path, "4");
    dead.until("LOCKED");
    drop(dead);
    let mut writer = Worker::start(&path, "4");
    writer.until("LOCKED");
    let clearer = Worker::start(&path, "clear");
    writer.send("resume");
    writer.finish("ROUTE:Populated");
    clearer.finish("CLEARED");
    assert_eq!(fs::read_dir(&path).expect("dir").count(), 1);
    let barrier = Arc::new(Barrier::new(4));
    let workers: Vec<_> = (0..4)
        .map(|_| {
            let barrier = barrier.clone();
            let c = config(&path);
            std::thread::spawn(move || {
                barrier.wait();
                let (value, route) = ptx(
                    &c,
                    || Some(key(8)),
                    |bytes| Some(bytes.to_vec()),
                    || Ok::<_, ()>((vec![8; 55], vec![8; 55])),
                )
                .expect("thread");
                assert_eq!(value, vec![8; 55]);
                route
            })
        })
        .collect();
    let routes: Vec<_> = workers
        .into_iter()
        .map(|w| w.join().expect("worker"))
        .collect();
    assert_eq!(routes.iter().filter(|&&r| r == CacheRoute::Hit).count(), 3);
    assert_eq!(
        routes
            .iter()
            .filter(|&&r| r == CacheRoute::Populated)
            .count(),
        1
    );
    assert_eq!(fs::read(path.join("keep")).expect("foreign"), b"safe");
    assert_eq!(fs::read_dir(path).expect("dir").count(), 2);
}
