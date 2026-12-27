#![cfg(any(target_os = "linux", target_os = "macos"))]

use minifield_kernel_cache::{Key, Kind};
use std::{
    ffi::OsString,
    fs,
    io::{self, Write},
    os::unix::{
        ffi::OsStringExt,
        fs::{DirBuilderExt, OpenOptionsExt},
    },
    process::Command,
};

const BIN: &str = env!("CARGO_BIN_EXE_minifield-eval");

#[test]
fn kernel_cache_tokenization_stays_standalone() -> io::Result<()> {
    let root = std::env::temp_dir().join(format!("minifield-tokenize-{}", std::process::id()));
    fs::create_dir(&root)?;
    let tokenizer = root.join("tokenizer.json");
    let texts = root.join("texts.json");
    fs::write(
        &tokenizer,
        include_bytes!("../../text-generation/tests/compact_tokenizer.json"),
    )?;
    fs::write(&texts, br#"["ab","a"]"#)?;
    let mut command = Command::new(BIN);
    command.arg("--tokenize").arg(&tokenizer).arg(&texts);
    let output = command.output()?;
    assert!(output.status.success() && output.stderr.is_empty());
    assert_eq!(output.stdout, b"[[3],[0]]\n");
    let mixed = command
        .arg("--kernel-cache")
        .arg(root.join("cache"))
        .output()?;
    assert!(!mixed.status.success() && mixed.stdout.is_empty());
    fs::remove_file(tokenizer)?;
    fs::remove_file(texts)?;
    fs::remove_dir(root)
}

#[test]
fn kernel_cache_standalone_clear_is_exclusive_and_scoped() -> io::Result<()> {
    let root = std::env::temp_dir()
        .canonicalize()?
        .join(format!("minifield-eval-clear-{}", std::process::id()));
    fs::DirBuilder::new().mode(0o700).create(&root)?;
    let directory = root.join(OsString::from_vec(vec![b'c', 0xff]));
    let clear = "--clear-kernel-cache";
    let missing = Command::new(BIN).arg(clear).arg(&directory).output()?;
    assert!(missing.status.success() && missing.stdout.is_empty() && missing.stderr.is_empty());
    assert!(!directory.exists());
    fs::DirBuilder::new().mode(0o700).create(&directory)?;
    let name = Key::new(Kind::Ptx, "arch", "driver", b"src", &[]).filename(b"ptx");
    let entry = directory.join(name);
    let temp = directory.join(format!("{}.tmp.123", "a".repeat(64)));
    for path in [&entry, &temp] {
        fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)?
            .write_all(b"ptx")?;
    }
    let foreign = directory.join("foreign.tmp.123");
    fs::write(&foreign, b"keep")?;
    for args in [
        &[clear][..],
        &[clear, ""],
        &[clear, "--other"],
        &[clear, "cache", "--kernel-cache", "cache"],
        &["--request", "path", clear, "cache"],
        &[clear, "cache", clear, "cache"],
        &["--unknown", "path"],
        &[
            "--tokenize",
            "tokenizer",
            "texts",
            "--kernel-cache",
            "cache",
        ],
    ] {
        let output = Command::new(BIN)
            .args(args.iter().map(|&v| {
                if v == "cache" {
                    directory.as_os_str()
                } else {
                    v.as_ref()
                }
            }))
            .output()?;
        assert!(!output.status.success() && output.stdout.is_empty() && !output.stderr.is_empty());
        assert_eq!(fs::read(&entry)?, b"ptx");
        assert_eq!(fs::read(&temp)?, b"ptx");
    }
    let output = Command::new(BIN).arg(clear).arg(&directory).output()?;
    assert!(output.status.success() && output.stdout.is_empty() && output.stderr.is_empty());
    assert!(!entry.exists() && !temp.exists());
    assert_eq!(fs::read(&foreign)?, b"keep");
    fs::remove_file(foreign)?;
    fs::remove_dir(directory)?;
    fs::remove_dir(root)
}
