//! Embed the Metal 3 library only when an offline Apple compiler is available.
#[path = "src/library_source.rs"]
mod library_source;

use std::{env, fs, io, path::PathBuf, process::Command};

fn metal() -> Command {
    let mut command = Command::new("xcrun");
    command.args(["-sdk", "macosx", "metal"]);
    command
}

fn main() -> io::Result<()> {
    println!("cargo::rustc-check-cfg=cfg(embedded_metallib)");
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=src/library_source.rs");
    println!("cargo::rerun-if-changed=src/kernels.metal");
    println!("cargo::rerun-if-changed=src/shaders");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return Ok(());
    }
    println!("cargo::rerun-if-env-changed=DEVELOPER_DIR");
    let dir = PathBuf::from(
        env::var_os("OUT_DIR").ok_or_else(|| io::Error::other("missing Cargo OUT_DIR"))?,
    );
    // Probe the language level separately: missing optional Xcode components
    // and pre-Metal 3 compilers aren't errors in the runtime's shaders.
    fs::write(dir.join("probe.metal"), "")?;
    if !metal()
        .current_dir(&dir)
        .args([
            library_source::LANGUAGE,
            "-c",
            "probe.metal",
            "-o",
            "probe.air",
        ])
        .output()
        .is_ok_and(|output| output.status.success())
    {
        println!("cargo::warning=Metal 3 compiler unavailable; using runtime MSL compilation");
        return Ok(());
    }
    fs::write(
        dir.join("assembled.metal"),
        library_source::library_source(),
    )?;
    if !metal()
        .current_dir(&dir)
        .args([
            library_source::LANGUAGE,
            library_source::MATH,
            "-c",
            "assembled.metal",
            "-o",
            "library.air",
        ])
        .status()?
        .success()
    {
        return Err(io::Error::other("Metal shader compilation failed"));
    }
    if !metal()
        .current_dir(&dir)
        .args(["library.air", "-o", "library.metallib"])
        .status()?
        .success()
    {
        return Err(io::Error::other("Metal shader library linking failed"));
    }
    println!("cargo::rustc-cfg=embedded_metallib");
    Ok(())
}
