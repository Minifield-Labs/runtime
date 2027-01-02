//! Explicit two-device gate, using the CLI's native request and output paths.
#![cfg(all(feature = "cuda", target_os = "linux"))]

#[path = "../../serve/tests/support/bundle.rs"]
mod bundle;
#[path = "../../serve/tests/support/conditioned.rs"]
mod conditioned;
#[path = "prediction/gguf.rs"]
mod gguf;
#[path = "prediction/ordered.rs"]
mod ordered;
#[path = "../../serve/tests/support/paired.rs"]
mod paired;

use minifield_engine_api::KernelCacheConfig;
use minifield_infer::{Backend, CliOptions, InputKind, parse_args, run_with_diagnostics};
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
                "128",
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
        self.run(&options, &serde_json::to_vec(tokens)?)
    }

    fn run(&self, options: &CliOptions, input: &[u8]) -> Result<Vec<u8>> {
        let pair = matches!(options.backend, Backend::CudaPair(_));
        let mut stdout = Vec::new();
        let mut diagnostics = Vec::new();
        let cache = KernelCacheConfig {
            enabled: pair,
            directory: self.0.join("cache"),
            ..KernelCacheConfig::default()
        };
        run_with_diagnostics(
            options,
            &cache,
            input,
            &mut stdout,
            &mut diagnostics,
            |_| {},
        )?;
        if pair {
            let text = std::str::from_utf8(&diagnostics)?;
            let mut stages = text.lines().filter(|line| line.starts_with("stage="));
            let limits = [
                options.max_runtime_bytes,
                options
                    .continuation_max_runtime_bytes
                    .unwrap_or(options.max_runtime_bytes),
            ];
            for (i, limit) in limits.into_iter().enumerate() {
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
                assert_eq!(fields.next(), Some(format!("limit_bytes={limit}").as_str()));
                let dispatches = fields
                    .find_map(|field| field.strip_prefix("dispatches="))
                    .ok_or("missing CUDA dispatch count")?;
                assert!(weight.parse::<u64>()? > 0);
                assert!(dispatches.parse::<u64>()? > 0);
            }
            assert!(stages.next().is_none());
            if options.input == InputKind::Chunks {
                // Three root appends (1 + 2 + 5 rows), not the encoder or synthesis.
                assert!(text.contains(" transfers=3 transfer_bytes=512\n"), "{text}");
            }
        }
        Ok(stdout)
    }
}

#[test]
#[ignore = "requires Linux with CUDA ordinals 0 and 1 and NVRTC"]
fn cuda_pair_ordered_inputs() -> Result {
    let path = PathBuf::from(format!("/tmp/mfrt-infer-stream-{}", process::id()));
    conditioned::fixture().save(&path)?;
    let dir = Directory(path);
    let input = serde_json::to_vec(&ordered::chunks())?;
    let predict = |output: &str, pair: bool| -> Result<Vec<u8>> {
        let devices = if pair {
            "--backend cuda:0 --continuation-device cuda:1 --max-runtime-bytes 1073741824 \
             --continuation-max-runtime-bytes 536870912"
        } else {
            "--backend cpu"
        };
        let flags = format!("{devices} --max-context-tokens 16 --output {output}");
        let options = ordered::options(&dir.0, &flags)?;
        if pair {
            assert_eq!(options.max_runtime_bytes, 1 << 30);
            assert_eq!(options.continuation_max_runtime_bytes, Some(1 << 29));
        }
        dir.run(&options, &input)
    };
    let scores =
        |pair| -> Result<Vec<f32>> { Ok(serde_json::from_slice(&predict("logits", pair)?)?) };
    compare(&scores(true)?, &scores(false)?);
    let audio = "pcm --seed 817 --max-output-tokens 3";
    let pcm = predict(audio, false)?;
    assert!(pcm.iter().any(|&byte| byte != 0));
    assert_eq!(predict(audio, true)?, pcm);
    Ok(())
}

#[test]
#[ignore = "requires Linux with CUDA ordinals 0 and 1 and NVRTC"]
fn cuda_pair_mel_suffix_and_supplied_codes() -> Result {
    let mut model = fixture();
    let width = bundle::WIDTH;
    model.config["audio"] = serde_json::json!({"mel_bins":width});
    let mut decoder = model.tower("codec.sequence.", false, width);
    decoder["use_cache"] = true.into();
    decoder["max_position_embeddings"] = 128.into();
    model.config["codec"] = serde_json::json!({
        "sequence":decoder,"codebook_count":2,"codebook_size":4,"fsq_dim":2,
        "levels":[2,2],"frame_stack":2,"n_fft":8,"hop_length":2,"sample_rate":8000
    });
    model.tensor("codec.input_proj.weight", &[width, 4]);
    model.tensor("codec.output_proj.weight", &[10, width]);
    let dir = Directory(PathBuf::from(format!(
        "/tmp/mfrt-infer-frames-{}",
        process::id()
    )));
    model.save(&dir.0)?;
    let predict = |pair: bool, input, output, payload: &[u8]| -> Result<Vec<u8>> {
        let mut options = dir.options(output, pair.then_some("cuda:1"))?;
        options.input = input;
        dir.run(&options, payload)
    };
    let frames = vec![vec![0.5_f32; width]; 33];
    let prompt = serde_json::to_vec(&(frames, PROMPT))?;
    let scores = |pair| -> Result<Vec<f32>> {
        Ok(serde_json::from_slice(&predict(
            pair,
            InputKind::MelTokens,
            "logits",
            &prompt,
        )?)?)
    };
    compare(&scores(true)?, &scores(false)?);
    let samples = |pair| predict(pair, InputKind::Codes, "pcm", b"[[1,2],[0,3]]");
    let expected = samples(false)?;
    assert_eq!(expected.len(), 16);
    assert!(expected.iter().any(|&byte| byte != 0));
    assert_eq!(samples(true)?, expected);
    Ok(())
}

#[test]
fn gguf_rejects_malformed_tokens_before_device_selection() -> Result {
    let flags = "--gguf missing --companion absent --backend cuda:0 \
                 --continuation-device cuda:2147483647 --max-context-tokens 8 \
                 --input tokens --output logits";
    let options = parse_args(flags.split_whitespace().map(OsString::from))?;
    let mut stdout = Vec::new();
    let mut diagnostics = Vec::new();
    let mut reported = false;
    let result = run_with_diagnostics(
        &options,
        &KernelCacheConfig::default(),
        b"[1,-1]".as_slice(),
        &mut stdout,
        &mut diagnostics,
        |_| reported = true,
    );
    assert!(matches!(
        result,
        Err(minifield_infer::CliError::Prediction(_))
    ));
    assert!(!reported);
    assert!(stdout.is_empty());
    assert!(diagnostics.is_empty());
    Ok(())
}

#[test]
#[ignore = "requires Linux with CUDA ordinals 0 and 1 and NVRTC"]
fn cuda_pair_gguf_tied_and_split_media() -> Result {
    let path = PathBuf::from(format!("/tmp/mfrt-infer-gguf-{}", process::id()));
    fs::create_dir(&path)?;
    let dir = Directory(path);
    gguf::save(&dir.0)?;
    let predict = |pair: bool, split: bool, flags: &str, input: &[u8]| -> Result<Vec<u8>> {
        let path = |name| dir.0.join(name).into_os_string();
        let mut args = vec![OsString::from("--gguf"), path("root")];
        if split {
            args.extend([
                "--companion".into(),
                path("media"),
                "--companion-config".into(),
                path("supplement"),
            ]);
        }
        if pair {
            args.extend(
                ["--backend", "cuda:0", "--continuation-device", "cuda:1"].map(OsString::from),
            );
        }
        args.extend(["--max-context-tokens", "128"].map(OsString::from));
        args.extend(flags.split_whitespace().map(OsString::from));
        dir.run(&parse_args(args)?, input)
    };
    let tokens = serde_json::to_vec(&PROMPT.repeat(15))?;
    let frames = vec![vec![0.5_f32; bundle::WIDTH]; 33];
    let suffix = serde_json::to_vec(&(frames, PROMPT))?;
    for (split, flags, input) in [
        (false, "--input tokens --output logits", &tokens),
        (
            true,
            "--input mel-tokens --output logits --repack-int8 true",
            &suffix,
        ),
    ] {
        let scores = |pair| -> Result<Vec<f32>> {
            Ok(serde_json::from_slice(&predict(
                pair, split, flags, input,
            )?)?)
        };
        compare(&scores(true)?, &scores(false)?);
    }
    let generate = "--input tokens --output tokens --max-output-tokens 3";
    let expected = predict(false, false, generate, &tokens)?;
    assert_eq!(serde_json::from_slice::<Vec<u32>>(&expected)?.len(), 3);
    assert_eq!(predict(true, false, generate, &tokens)?, expected);
    let decode = "--input codes --output pcm";
    let pcm = predict(false, true, decode, gguf::CODES)?;
    assert_eq!(pcm.len(), 16);
    assert!(pcm.iter().any(|&byte| byte != 0));
    assert_eq!(predict(true, true, decode, gguf::CODES)?, pcm);
    Ok(())
}

#[test]
#[ignore = "requires Linux with CUDA ordinals 0 and 1 and NVRTC"]
fn cuda_pair_tied_placement() -> Result {
    let mut model = fixture();
    model.config["tie_word_embeddings"] = true.into();
    model.tensors.remove("lm_head.weight");
    let path = PathBuf::from(format!("/tmp/mfrt-infer-tied-{}", process::id()));
    model.save(&path)?;
    let dir = Directory(path);
    let input = PROMPT.repeat(15);
    let scores = |pair| -> Result<Vec<f32>> {
        Ok(serde_json::from_slice(
            &dir.predict("logits", &input, pair)?,
        )?)
    };
    compare(&scores(true)?, &scores(false)?);
    assert_eq!(
        dir.predict("tokens", &input, true)?,
        dir.predict("tokens", &input, false)?
    );
    Ok(())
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
    // Fill the pipeline twice and drain a partial chunk before reading scores.
    let long = PROMPT.repeat(15);
    assert_eq!(
        dir.predict("tokens", &long, true)?,
        dir.predict("tokens", &long, false)?
    );
    for input in [PROMPT.as_slice(), &extended, &long] {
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
