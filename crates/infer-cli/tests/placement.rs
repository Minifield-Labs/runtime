//! Explicit two-device gate, using the CLI's native request and output paths.
#![cfg(all(feature = "cuda", target_os = "linux"))]

#[path = "../../serve/tests/support/bundle.rs"]
mod bundle;
#[path = "../../serve/tests/support/paired.rs"]
mod paired;

use minifield_engine_api::KernelCacheConfig;
use minifield_infer::{CliOptions, parse_args, run_with_diagnostics};
use paired::{PROMPT, compare, fixture};
use std::{ffi::OsString, fs, path::PathBuf, process};

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Directory(PathBuf);

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Directory {
    fn options(&self, output: &str, continuation: Option<&str>) -> Result<CliOptions> {
        let mut args = vec![OsString::from("--model-dir"), self.0.as_os_str().to_owned()];
        let backend = if continuation.is_some() {
            "cuda:0"
        } else {
            "cpu"
        };
        args.extend(
            [
                "--backend",
                backend,
                "--max-context-tokens",
                "64",
                "--input",
                "tokens",
                "--output",
                output,
            ]
            .map(OsString::from),
        );
        if let Some(device) = continuation {
            args.extend(["--continuation-device", device].map(OsString::from));
        }
        if output == "tokens" {
            args.extend(["--max-output-tokens", "3"].map(OsString::from));
        }
        Ok(parse_args(args)?)
    }

    fn predict(&self, output: &str, tokens: &[u32], pair: bool) -> Result<Vec<u8>> {
        let options = self.options(output, pair.then_some("cuda:1"))?;
        let mut stdout = Vec::new();
        let mut diagnostics = Vec::new();
        let cache = KernelCacheConfig {
            enabled: pair,
            directory: self.0.join("cache"),
            ..KernelCacheConfig::default()
        };
        run_with_diagnostics(
            &options,
            &cache,
            serde_json::to_vec(tokens)?.as_slice(),
            &mut stdout,
            &mut diagnostics,
            |_| {},
        )?;
        if pair {
            let text = std::str::from_utf8(&diagnostics)?;
            let mut stages = text.lines().filter(|line| line.starts_with("stage="));
            for i in 0..2 {
                let prefix = format!(
                    "stage={i} device=cuda:{i} start={i} end={} weight_bytes=",
                    i + 1
                );
                let stage = stages
                    .next()
                    .and_then(|line| line.strip_prefix(&prefix))
                    .ok_or("missing CUDA stage report")?;
                let mut fields = stage.split_whitespace();
                let weight = fields.next().ok_or("missing weight size")?;
                let dispatches = fields
                    .find_map(|field| field.strip_prefix("dispatches="))
                    .ok_or("missing CUDA dispatch count")?;
                assert!(weight.parse::<u64>()? > 0);
                assert!(dispatches.parse::<u64>()? > 0);
            }
            assert!(stages.next().is_none());
        }
        Ok(stdout)
    }
}

#[test]
#[ignore = "requires Linux with CUDA ordinals 0 and 1 and NVRTC"]
fn cuda_pair_placement() -> Result {
    let path = PathBuf::from(format!("/tmp/mfrt-infer-pair-{}", process::id()));
    fixture().save(&path)?;
    let dir = Directory(path);
    let mut stdout = Vec::new();
    let missing = dir.options("logits", Some("cuda:2147483647"))?;
    assert!(
        run_with_diagnostics(
            &missing,
            &KernelCacheConfig::default(),
            serde_json::to_vec(&PROMPT)?.as_slice(),
            &mut stdout,
            &mut Vec::new(),
            |_| {},
        )
        .is_err()
    );
    assert!(stdout.is_empty());

    let continuation = |pair| -> Result<Vec<u32>> {
        Ok(serde_json::from_slice(
            &dir.predict("tokens", &PROMPT, pair)?,
        )?)
    };
    let expected = continuation(false)?;
    assert_eq!(expected.len(), 3);
    assert_eq!(continuation(true)?, expected);
    let mut extended = PROMPT.to_vec();
    extended.push(expected[0]);
    for input in [PROMPT.as_slice(), &extended] {
        let scores = |pair| -> Result<Vec<f32>> {
            let output = dir.predict("logits", input, pair)?;
            Ok(serde_json::from_slice(&output)?)
        };
        compare(&scores(true)?, &scores(false)?);
    }

    let cache = dir.0.join("cache");
    let artifact = fs::read_dir(&cache)?.next().ok_or("no cached PTX")??;
    assert!(artifact.file_type()?.is_file());
    minifield_kernel_cache::clear(&cache)?;
    assert!(fs::read_dir(cache)?.next().is_none());
    Ok(())
}
