#![allow(clippy::expect_used)]

#[path = "../../serve/tests/support/bundle.rs"]
mod bundle;
#[path = "../../serve/tests/support/conditioned.rs"]
mod conditioned;
#[path = "prediction/gguf.rs"]
mod gguf;
#[path = "prediction/ordered.rs"]
mod ordered;

use std::{
    ffi::OsString,
    fs,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

use minifield_infer::{
    CliError, CliOptions, Prediction, parse_args, run_with_io, run_with_reporter,
};
use serde_json::{Value, json};

const CONFIG: &[u8] =
    include_bytes!("../../executor-core/tests/fixtures/synthetic-hybrid-001-config.json");
const WEIGHTS: &[u8] =
    include_bytes!("../../executor-core/tests/fixtures/synthetic-hybrid-001-weights.safetensors");
const TOKENS: &[u8] = b"[1,3,4]";

struct Bundle {
    dir: PathBuf,
    config: Value,
    header: Value,
    data: Vec<u8>,
}

impl Drop for Bundle {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

impl Bundle {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "minifield-predict-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let header_len =
            usize::try_from(u64::from_le_bytes(WEIGHTS[..8].try_into().expect("length")))
                .expect("header size");
        let (header, data) = WEIGHTS[8..].split_at(header_len);
        fs::create_dir(&dir).expect("unique bundle directory");
        Self {
            dir,
            config: serde_json::from_slice(CONFIG).expect("synthetic config"),
            header: serde_json::from_slice(header).expect("synthetic weights header"),
            data: data.to_vec(),
        }
    }

    fn tensor(&self, name: &str) -> &[u8] {
        let offsets = &self.header[name]["data_offsets"];
        let offset =
            |i: usize| usize::try_from(offsets[i].as_u64().expect("offset")).expect("size");
        &self.data[offset(0)..offset(1)]
    }

    fn add(&mut self, name: &str, dtype: &str, dims: &[usize], bytes: &[u8]) {
        let start = self.data.len();
        self.data.extend_from_slice(bytes);
        self.header[name] =
            json!({"dtype": dtype, "shape": dims, "data_offsets": [start, self.data.len()]});
    }

    fn save(&self) {
        let header = self.header.to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&self.data);
        fs::write(self.dir.join("model.safetensors"), bytes).expect("weights");
        fs::write(self.dir.join("config.json"), self.config.to_string()).expect("config");
    }

    fn options(&self, flags: &str) -> CliOptions {
        let source = [
            OsString::from("--model-dir"),
            self.dir.clone().into_os_string(),
        ];
        parse_args(
            source
                .into_iter()
                .chain(flags.split_whitespace().map(OsString::from)),
        )
        .expect("valid CLI options")
    }

    fn pair_options(&self, flags: &str, sidecar: bool, limit: usize) -> CliOptions {
        let path = |name: &str| self.dir.join(name).into_os_string();
        let mut argv = vec![OsString::from("--companion"), path("media")];
        if sidecar {
            argv.extend(["--companion-config".into(), path("supplement")]);
        }
        argv.extend([
            "--gguf".into(),
            path("root"),
            "--max-asset-bytes".into(),
            limit.to_string().into(),
        ]);
        parse_args(
            argv.into_iter()
                .chain(flags.split_whitespace().map(OsString::from)),
        )
        .expect("pair")
    }

    fn classifier(&mut self) {
        let rows = self.tensor("model.embed_tokens.weight");
        let head: Vec<_> = [2, 5, 7]
            .into_iter()
            .flat_map(|i| &rows[i * 64..(i + 1) * 64])
            .copied()
            .collect();
        self.config["num_labels"] = 3.into();
        self.add("classification_head.weight", "F32", &[3, 16], &head);
    }

    fn codec(&mut self, books: usize) {
        self.config["codec"] = json!({
            "codebook_count": books, "codebook_size": 4, "fsq_dim": 2,
            "frame_stack": 2, "n_fft": 8, "hop_length": 2, "sample_rate": 8000,
        });
        let dense = |size: usize| -> Vec<u8> {
            (0..size)
                .flat_map(|i| {
                    let value = f32::from(u16::try_from((17 * i + 5) % 31).expect("small"));
                    ((value - 15.0) / 256.0).to_le_bytes()
                })
                .collect()
        };
        self.add(
            "codec.output_proj.weight",
            "F32",
            &[10, 16],
            &dense(10 * 16),
        );
        if books == 64 {
            let mut quantization = json!({"codec.input_proj.weight": "int8-v1"});
            for name in self.header.as_object().expect("header").keys() {
                quantization[name] = "f32".into();
            }
            self.header["__metadata__"] = json!({
                "format": "minifield.mixed.v1", "tensor_quantization": quantization.to_string(),
            });
            let codes: Vec<_> = (1_u8..=31).cycle().take(16 * 128).collect();
            self.add("codec.input_proj.weight.codes", "U8", &[16, 128], &codes);
            self.add(
                "codec.input_proj.weight.scales",
                "F16",
                &[16, 1],
                &0x2000_u16.to_le_bytes().repeat(16),
            );
        } else {
            self.add(
                "codec.input_proj.weight",
                "F32",
                &[16, 2 * books],
                &dense(32 * books),
            );
        }
    }
}

fn run(options: &CliOptions, input: &[u8]) -> (Prediction, Vec<u8>, Value) {
    let mut output = Vec::new();
    let mut records = Vec::new();
    let result = run_with_reporter(options, input, &mut output, |record| records.push(record))
        .expect("prediction");
    let [record]: [Value; 1] = records.try_into().expect("one terminal callback");
    assert_eq!(record["status"], "completed");
    (result, output, record)
}

fn reject(options: &CliOptions, input: &[u8]) {
    let mut output = Vec::new();
    let result = run_with_io(options, input, &mut output);
    assert!(result.is_err(), "unexpected success: {result:?}");
    assert!(output.is_empty(), "failed prediction leaked output");
}

fn scores(output: &[u8]) -> Vec<f32> {
    let values: Vec<f32> = serde_json::from_slice(output).expect("flat scores");
    assert!(values.iter().all(|v| v.is_finite()));
    assert!(values.iter().any(|v| (v - values[0]).abs() > 1e-5));
    values
}

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!((a - b).abs() <= 2e-5, "{a} vs {b}");
    }
}

#[test]
fn placement_requires_explicit_distinct_devices_context_and_independent_limits() {
    let parse = |flags: &str| {
        parse_args(
            "--input tokens --output logits"
                .split_whitespace()
                .chain(flags.split_whitespace())
                .map(OsString::from),
        )
    };
    let pair = "--model-dir bundle --backend cuda:0 --continuation-device cuda:1";
    let limits = "--max-asset-bytes 4096 --max-runtime-bytes 2048";
    let options = parse(&format!("{pair} --max-context-tokens 3 {limits}")).expect("pair");
    assert_eq!(options.backend, minifield_infer::Backend::CudaPair([0, 1]));
    assert_eq!(options.max_context_tokens, 3);
    let zero = parse(&format!(
        "{pair} --max-context-tokens 3 {limits} --max-output-tokens 0"
    ))
    .expect("explicit current scores");
    assert_eq!(zero, options);
    assert!(parse(&format!("--model-dir bundle {limits}")).is_err());
    assert!(parse(pair).is_err());
    for invalid in [
        "--model-dir bundle --continuation-device cuda:1",
        "--model-dir bundle --backend cpu --continuation-device cuda:1",
        "--model-dir bundle --backend cuda --continuation-device cuda:1",
        "--model-dir bundle --backend cuda:0 --continuation-device cuda",
        "--model-dir bundle --backend cuda:0 --continuation-device cuda:00",
        "--model-dir bundle --backend cuda:0 --continuation-device cpu",
        "--model-dir bundle --backend cuda:0 --continuation-max-runtime-bytes 4096",
        "--gguf bundle --backend cuda:1 --continuation-device cuda:1",
    ] {
        assert!(parse(&format!("{invalid} --max-context-tokens 3")).is_err());
    }
    for invalid in [
        "--continuation-device cuda:2",
        "--continuation-max-runtime-bytes 0",
        "--max-runtime-bytes 9223372036854775808",
        "--max-output-tokens 1",
        "--repack-int8 false",
    ] {
        assert!(parse(&format!("{pair} --max-context-tokens 3 {invalid}")).is_err());
    }
}

#[test]
fn placement_accepts_explicit_gguf_members_and_retains_numeric_limits() {
    use minifield_infer::{Backend, ModelSource};

    let parse = |flags: &str| {
        let args = format!(
            "--gguf root --backend cuda:3 --continuation-device cuda:1 --max-context-tokens 8 \
             --input tokens --output logits --max-asset-bytes 4096 --max-runtime-bytes 2048 \
             --continuation-max-runtime-bytes 3072 {flags}"
        );
        parse_args(args.split_whitespace().map(OsString::from))
    };
    let root = parse("").expect("single GGUF");
    assert_eq!(root.source, ModelSource::Gguf("root".into()));
    assert_eq!(root.backend, Backend::CudaPair([3, 1]));
    assert_eq!(root.max_output_tokens, 0);
    assert_eq!(root.max_asset_bytes, 4096);
    assert_eq!(root.max_runtime_bytes, 2048);
    assert_eq!(root.continuation_max_runtime_bytes, Some(3072));
    assert!(!root.repack_int8);
    assert_eq!(parse("--repack-int8 false").expect("dense"), root);
    for (flags, config) in [
        ("--companion media", None),
        (
            "--companion media --companion-config settings",
            Some("settings"),
        ),
    ] {
        let split = parse(&format!("{flags} --repack-int8 true")).expect("split GGUF");
        assert_eq!(
            split,
            CliOptions {
                source: ModelSource::GgufPair {
                    primary: "root".into(),
                    companion: "media".into(),
                    config: config.map(PathBuf::from),
                },
                repack_int8: true,
                ..root.clone()
            }
        );
    }
    for invalid in [
        "--companion-config settings",
        "--companion media --max-output-tokens 1",
        "--bos false",
        "--repack-int8 1",
    ] {
        assert!(parse(invalid).is_err(), "{invalid}");
    }
}

#[test]
fn placement_gguf_reference_exercises_tied_scores_and_private_decoder() {
    let fixture = Bundle::new();
    gguf::save(&fixture.dir).expect("paired fixture");
    let options = fixture.pair_options("--input tokens --output logits", true, 1 << 20);
    let dense = scores(&run(&options, TOKENS).1);
    let packed = CliOptions {
        repack_int8: true,
        ..options
    };
    let (_, output, record) = run(&packed, TOKENS);
    // The inventory includes the packed scale type, not only the codes.
    assert_eq!(
        record["model"]["weight_formats"],
        json!(["fp16", "fp32", "int8"])
    );
    assert_ne!(scores(&output), dense);
    let codes = fixture.pair_options("--input codes --output pcm", true, 1 << 20);
    let pcm = run(&codes, gguf::CODES).1;
    assert_eq!(pcm.len(), 16);
    assert!(pcm.iter().any(|&byte| byte != 0));
}

#[test]
fn placement_checks_the_whole_numeric_request_before_opening_assets() {
    // The empty directory would cause an I/O error if admission reached the loader.
    let fixture = Bundle::new();
    let options = fixture.options("--input chunks --output tokens --max-context-tokens 2");
    for input in [
        "[]",
        r#"[{"tokens":[1]},{"embeddings":[]}]"#,
        r#"[{"embeddings":[[1.0],[1.0,2.0]]}]"#,
        r#"[{"tokens":[1]}] []"#,
    ] {
        let mut output = Vec::new();
        assert!(matches!(
            run_with_io(&options, input.as_bytes(), &mut output),
            Err(CliError::Prediction(_))
        ));
        assert!(output.is_empty());
    }
    let input = br#"[{"tokens":[1]},{"tokens":[3]}]"#;
    let mut output = Vec::new();
    assert!(matches!(
        run_with_io(&options, input.as_slice(), &mut output),
        Err(CliError::Limit(_))
    ));
    assert!(output.is_empty());
}

#[test]
fn raw_classifier_matches_three_lm_rows_and_text_encoding_honors_bos() {
    let mut fixture = Bundle::new();
    fixture.save();
    let logits = fixture.options("--input tokens --output logits --max-context-tokens 3");
    let (prediction, bytes, record) = run(&logits, TOKENS);
    let expected = scores(&bytes);
    assert_eq!(expected.len(), 32);
    assert_eq!(prediction, Prediction::Logits(expected.clone()));
    assert_eq!(record["mode"], "single_step");
    assert_eq!(
        record["execution"]["tokens"],
        json!({"input": 3, "output": 0})
    );
    assert_eq!(record["execution"]["prefill"]["forward_passes"], 1);
    assert_eq!(record["execution"]["backend"], "cpu");
    assert_eq!(record["hardware"]["kind"], "cpu");
    fixture.classifier();
    fixture.save();
    reject(&logits, TOKENS);
    let classes = fixture
        .options("--input tokens --output classes --max-context-tokens 3 --max-output-tokens 0");
    let (prediction, bytes, record) = run(&classes, TOKENS);
    let values = scores(&bytes);
    close(&values, &[expected[2], expected[5], expected[7]]);
    assert_eq!(prediction, Prediction::Classes(values));
    assert_eq!(record["single_step"]["alternatives_evaluated"], 3);
    assert!(record["execution"]["decode"].is_null());

    let text = fixture.options("--input text --output classes --bos true");
    reject(&text, b"abx");
    fs::create_dir(fixture.dir.join("tokenizer")).expect("tokenizer directory");
    fs::write(
        fixture.dir.join("tokenizer/tokenizer.json"),
        include_bytes!("../../text-generation/tests/compact_tokenizer.json"),
    )
    .expect("tokenizer");
    let (_, from_text, record) = run(&text, b"abx");
    assert_eq!(from_text, bytes);
    assert_eq!(record["execution"]["tokens"]["input"], 3);
    assert!(!record.to_string().contains("\"abx\""));
}

#[test]
fn direct_mel_takes_time_major_features_and_never_counts_them_as_tokens() {
    let mut fixture = Bundle::new();
    fixture.config["audio"] = json!({"mel_bins": 16});
    fixture.save();
    let tokens = fixture.options("--input tokens --output logits");
    let mel = fixture.options("--input mel --output logits --bos false");
    let embedding = fixture.tensor("model.embed_tokens.weight");
    let rows: Vec<Vec<f32>> = [1, 3, 4]
        .into_iter()
        .map(|i| {
            embedding[i * 64..(i + 1) * 64]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().expect("float")))
                .collect()
        })
        .collect();
    let (_, reference, _) = run(&tokens, TOKENS);
    let chunks = fixture.options("--input chunks --output logits --max-context-tokens 3");
    let ordered = json!([{"tokens":[1]}, {"embeddings":[rows[1]]}, {"tokens":[4]}]);
    let (_, result, record) = run(&chunks, ordered.to_string().as_bytes());
    close(&scores(&result), &scores(&reference));
    assert_eq!(record["execution"]["tokens"]["input"], 2);
    reject(&chunks, br#"[{"tokens":[1]},{"tokens":[2],"tokens":[3]}]"#);
    for invalid in [
        r#"[{"tokens":[1]},{"embeddings":[[1.0]]}]"#,
        r#"[{"tokens":[1]},{"tokens":[4294967295]}]"#,
    ] {
        let mut report = Value::Null;
        let mut output = Vec::new();
        let result = run_with_reporter(&chunks, invalid.as_bytes(), &mut output, |r| report = r);
        assert!(result.is_err() && output.is_empty());
        assert_eq!(report["execution"]["prefill"]["forward_passes"], 0);
    }
    let (_, bytes, record) = run(&mel, &serde_json::to_vec(&rows).expect("feature rows"));
    close(&scores(&bytes), &scores(&reference));
    assert!(record["execution"]["tokens"]["input"].is_null());
    assert_eq!(record["execution"]["tokens"]["output"], 0);
    let paired = fixture.options("--input mel-tokens --output tokens --max-output-tokens 2");
    let payload = serde_json::to_vec(&(&rows[..2], [4])).expect("prompt");
    let (_, from_pair, record) = run(&paired, &payload);
    let ids = fixture.options("--input tokens --output tokens --max-output-tokens 2");
    let (_, from_ids, _) = run(&ids, TOKENS);
    assert_eq!(from_pair, from_ids);
    assert_eq!(record["execution"]["tokens"]["input"], 1);
    reject(&paired, b"[[],[]]");
    reject(
        &paired,
        &serde_json::to_vec(&(&rows, [u32::MAX])).expect("invalid ID"),
    );
    let mut invalid = rows;
    invalid[1].pop();
    reject(&mel, &serde_json::to_vec(&invalid).expect("ragged"));
    reject(&mel, b"[[1e100,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]]");
    for bad in ["[]", "[[]]", "[[NaN]]", "[[0]]", "[1]"] {
        reject(&mel, bad.as_bytes());
    }
}

#[test]
fn ordered_inputs_preserve_scores_and_finish_one_conditioned_unit() {
    let legacy = Bundle::new();
    legacy.save();
    let dir = legacy.dir.join("stream");
    conditioned::fixture().save(&dir).expect("stream bundle");
    let options = |flags: &str| ordered::options(&dir, flags).expect("valid ordered input");
    let chunks = ordered::chunks();
    let input = chunks.to_string();
    // The eleven frames consume five encoder positions but only two root rows.
    let logits = options("--output logits --max-context-tokens 8");
    let (_, output, _) = run(&logits, input.as_bytes());
    let expected = scores(&output);
    assert_eq!(expected.len(), bundle::VOCAB);
    let plain = json!([chunks[0], chunks[1], {"tokens":[2,1,0,1,2]}]);
    let plain = plain.to_string();
    close(&scores(&run(&logits, plain.as_bytes()).1), &expected);
    let skipped = br#"[{"tokens":[5,2,1,0,1,2]}]"#;
    assert_ne!(run(&logits, skipped).1, output);
    reject(
        &options("--output logits --max-context-tokens 7"),
        input.as_bytes(),
    );

    let audio = |format| {
        let flags =
            format!("--output {format} --seed 817 --max-output-tokens 1 --max-context-tokens 8");
        run(&options(&flags), input.as_bytes())
    };
    let (prediction, pcm, _) = audio("pcm");
    let (wrapped, wav, _) = audio("wav");
    assert_eq!(wrapped, prediction);
    let Prediction::Pcm {
        samples,
        sample_rate,
    } = prediction
    else {
        panic!("expected conditioned PCM");
    };
    // The only draw is discarded. Finishing releases both prefix codes with no pad.
    assert_eq!(sample_rate, 7200);
    assert_eq!(samples.len(), 2 * 3 * 12);
    assert!(samples.iter().any(|&x| x != 0));
    assert_eq!(samples[36], 0);
    assert!(
        pcm.iter()
            .copied()
            .eq(samples.iter().flat_map(|x| x.to_le_bytes()))
    );
    assert_eq!(&wav[24..28], &sample_rate.to_le_bytes());
    assert_eq!(&wav[44..], pcm);

    let flags = "--output pcm --seed 817 --max-output-tokens 3";
    let pcm = options(flags);
    reject(&pcm, plain.as_bytes());
    reject(
        &options("--output pcm --seed 817 --max-output-tokens 6"),
        input.as_bytes(),
    );
    let marked = format!("[{}]", chunks[2]);
    reject(
        &ordered::options(&legacy.dir, flags).expect("audio options"),
        marked.as_bytes(),
    );
    let legacy_scores = legacy.options("--input chunks --output logits");
    reject(&legacy_scores, marked.as_bytes());
    reject(&legacy_scores, plain.as_bytes());
    for flags in [
        "--output pcm --max-output-tokens 1",
        "--output wav --seed 0",
        "--output pcm --seed 0 --max-output-tokens 0",
        "--output logits --seed 817",
    ] {
        assert!(ordered::options(&dir, flags).is_err(), "{flags}");
    }
    for bad in [
        r#"[{"conditioned_tokens":{"tokens":[1,2],"indices":[1,0]}}]"#,
        r#"[{"conditioned_tokens":{"tokens":[1],"indices":[],"indices":[0]}}]"#,
        r#"[{"conditioned_tokens":[[1],[0]]}]"#,
        r#"[{"conditioned_tokens":{"tokens":[5],"indices":[0]}}]"#,
    ] {
        reject(&pcm, bad.as_bytes());
    }
    let mut block = chunks[1].clone();
    block["mel_block"]["reset"] = false.into();
    block["mel_block"]["position"] = 5.into();
    let logits = options("--output logits --max-context-tokens 10");
    let mut extended = json!([chunks[0], chunks[1], chunks[2], block]);
    scores(&run(&logits, extended.to_string().as_bytes()).1);
    for bad in [json!(4), Value::Null] {
        extended[3]["mel_block"]["position"] = bad;
        reject(&logits, extended.to_string().as_bytes());
    }
}

#[test]
fn architecture_is_not_an_execution_switch_or_a_telemetry_escape() {
    let mut fixture = Bundle::new();
    let options = fixture.options("--input tokens --output logits");
    fixture.save();
    let (_, reference, safe) = run(&options, TOKENS);
    assert_eq!(safe["model"]["architecture"], "synthetic-hybrid");
    for label in [
        "/private/model",
        "https://private:secret@host/b?q",
        "../private",
        "private\nmessage",
        "private@example.org",
        "privaté",
    ] {
        fixture.config["architecture"] = label.into();
        fixture.save();
        let (_, result, record) = run(&options, TOKENS);
        assert_eq!(result, reference);
        assert!(record["model"]["architecture"].is_null());
        let serialized = record.to_string();
        assert!(!serialized.contains("privat"));
        assert!(!serialized.contains("secret"));
    }
}

#[test]
fn pcm_and_wav_include_exactly_one_tail_and_every_code_frame() {
    let mut fixture = Bundle::new();
    fixture.codec(2);
    fixture.save();
    let pcm = fixture.options("--input codes --output pcm");
    let wav = fixture.options("--input codes --output wav --max-output-tokens 0");
    let frames = b"[[0,3],[1,2],[2,0]]";
    let (prediction, raw, record) = run(&pcm, frames);
    let Prediction::Pcm {
        samples,
        sample_rate,
    } = &prediction
    else {
        panic!("expected PCM");
    };
    assert_eq!(*sample_rate, 8000);
    assert_eq!(samples.len(), 3 * 2 * 2);
    assert!(samples.iter().any(|s| *s != 0));
    assert!(samples[9..].iter().any(|s| *s != 0));
    assert_eq!(
        raw,
        samples
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        record["execution"]["tokens"],
        json!({"input": null, "output": 0})
    );
    let (wrapped, wave, _) = run(&wav, frames);
    assert_eq!(prediction, wrapped);
    let field = |i: usize| u32::from_le_bytes(wave[i..i + 4].try_into().expect("WAV header"));
    assert_eq!(&wave[..4], b"RIFF");
    assert_eq!(field(4) as usize, wave.len() - 8);
    assert_eq!(&wave[8..16], b"WAVEfmt ");
    assert_eq!(&wave[20..24], &[1, 0, 1, 0]);
    assert_eq!(field(24), 8000);
    assert_eq!(field(28), 16000);
    assert_eq!(&wave[32..36], &[2, 0, 16, 0]);
    assert_eq!(&wave[36..40], b"data");
    assert_eq!(field(40) as usize, raw.len());
    assert_eq!(&wave[44..], raw);
    for bad in ["[]", "[[]]", "[[1,2],[3]]", "[[1,4]]", "[[1,2],[0,-1]]"] {
        reject(&pcm, bad.as_bytes());
    }
    reject(&fixture.options("--input tokens --output pcm"), TOKENS);
}

#[test]
fn mixed_codec_reports_aggregate_logical_parameters_and_physical_formats() {
    let mut fixture = Bundle::new();
    let dense_parameters = fixture.data.len() / 4;
    fixture.codec(64);
    fixture.save();
    let params = fixture.options("--input codes --output pcm");
    let frames = serde_json::to_vec(&[vec![0; 64], vec![1; 64], vec![2; 64]]).expect("codes");
    let (_, bytes, record) = run(&params, &frames);
    assert!(bytes.iter().any(|s| *s != 0));
    assert_eq!(
        record["model"]["parameter_count"],
        dense_parameters + 16 * 128 + 10 * 16
    );
    assert_eq!(
        record["model"]["weight_formats"],
        json!(["fp16", "fp32", "int8"])
    );
    assert_ne!(record["execution"]["estimated_flops"], "0");
}

#[test]
fn malformed_machine_input_admission_and_limits_fail_without_publication() {
    let mut fixture = Bundle::new();
    fixture.config["max_position_embeddings"] = 3.into();
    fixture.save();
    let options = fixture.options("--input tokens --output logits");
    for bad in [
        "",
        "{}",
        "[]",
        "[1] []",
        "[1]junk",
        "[1.0]",
        "[null]",
        "[1,]",
        "[-1]",
        "[4294967296]",
        "[32]",
        "[1,2,3,4]",
    ] {
        reject(&options, bad.as_bytes());
    }
    reject(&fixture.options("--input tokens --output classes"), TOKENS);
    reject(&fixture.options("--input mel --output logits"), b"[[0]]");
    for limit in [
        "--max-context-tokens 2",
        "--max-prompt-bytes 3",
        "--max-asset-bytes 1",
        "--max-asset-bytes 18446744073709551615 --max-runtime-bytes 18446744073709551615",
    ] {
        reject(
            &fixture.options(&format!("--input tokens --output logits {limit}")),
            TOKENS,
        );
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    reject(
        &fixture.options("--input tokens --output logits --backend cuda"),
        TOKENS,
    );

    // The dense file fits its source limit, but even one row batch needs more working storage.
    fixture.config["max_position_embeddings"] = 128.into();
    fixture.save();
    let input = serde_json::to_vec([1_u32; 128].as_slice()).expect("longer prompt");
    let mut output = Vec::new();
    run_with_io(&options, input.as_slice(), &mut output).expect("prompt fits the model");
    assert_eq!(scores(&output).len(), 32);
    let size = fs::metadata(fixture.dir.join("model.safetensors"))
        .expect("size")
        .len();
    let limited = fixture.options(&format!(
        "--input tokens --output logits --max-asset-bytes {size} --max-runtime-bytes {size}"
    ));
    reject(&limited, &input);
}

fn gguf_string(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
    bytes.extend_from_slice(value.as_bytes());
}

fn gguf_header(count: usize, large_tokenizer: bool) -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3_u32.to_le_bytes());
    bytes.extend_from_slice(&(count as u64).to_le_bytes());
    let fields = [
        ("block_count", 1_u32),
        ("embedding_length", 16),
        ("context_length", 64),
        ("feed_forward_length", 32),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("rope.dimension_count", 4),
        ("vocab_size", 32),
    ];
    let metadata_count = fields.len() as u64 + 3 + u64::from(large_tokenizer);
    bytes.extend_from_slice(&metadata_count.to_le_bytes());
    if large_tokenizer {
        // 65,536 length-prefixed merge strings occupy 1,114,112 bytes by themselves.
        gguf_string(&mut bytes, "tokenizer.ggml.merges");
        bytes.extend_from_slice(&9_u32.to_le_bytes());
        bytes.extend_from_slice(&8_u32.to_le_bytes());
        bytes.extend_from_slice(&65_536_u64.to_le_bytes());
        for pair in 0..=u16::MAX {
            gguf_string(&mut bytes, &format!("{pair:04x} {pair:04x}"));
        }
    }
    gguf_string(&mut bytes, "general.architecture");
    bytes.extend_from_slice(&8_u32.to_le_bytes());
    gguf_string(&mut bytes, "opaque-attention");
    for (field, n) in fields {
        gguf_string(&mut bytes, &format!("other.{field}"));
        bytes.extend_from_slice(&4_u32.to_le_bytes());
        bytes.extend_from_slice(&n.to_le_bytes());
    }
    for (field, value) in [
        ("attention.layer_norm_rms_epsilon", 1e-5_f32),
        ("rope.freq_base", 1_000_000.0),
    ] {
        gguf_string(&mut bytes, &format!("other.{field}"));
        bytes.extend_from_slice(&6_u32.to_le_bytes());
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

// Keep the full-attention block, writing its identical F32 bytes to both container formats.
fn attention_gguf(reference: &mut Bundle, large_tokenizer: bool) -> Vec<u8> {
    let original = Bundle::new();
    reference.config["layer_types"] = json!(["full_attention"]);
    reference.config["num_hidden_layers"] = 1.into();
    reference.config["max_position_embeddings"] = 64.into();
    reference
        .config
        .as_object_mut()
        .expect("config")
        .remove("conv_L_cache");
    reference.data.clear();
    reference.header = json!({});
    let tensors = [
        ("model.embed_tokens", "token_embd"),
        ("model.embedding_norm", "output_norm"),
        ("operator_norm", "attn_norm"),
        ("ffn_norm", "ffn_norm"),
        ("self_attn.q_layernorm", "attn_q_norm"),
        ("self_attn.k_layernorm", "attn_k_norm"),
        ("self_attn.q_proj", "attn_q"),
        ("self_attn.k_proj", "attn_k"),
        ("self_attn.v_proj", "attn_v"),
        ("self_attn.out_proj", "attn_output"),
        ("feed_forward.w1", "ffn_gate"),
        ("feed_forward.w2", "ffn_down"),
        ("feed_forward.w3", "ffn_up"),
    ];
    let mut bytes = gguf_header(tensors.len(), large_tokenizer);
    let mut data = Vec::new();
    for (name, gguf) in tensors {
        let (source, target) = if name.starts_with("model.") {
            (format!("{name}.weight"), format!("{gguf}.weight"))
        } else {
            (
                format!("model.layers.1.{name}.weight"),
                format!("blk.0.{gguf}.weight"),
            )
        };
        let shape: Vec<usize> =
            serde_json::from_value(original.header[&source]["shape"].clone()).expect("dimensions");
        let tensor = original.tensor(&source);
        reference.add(
            &source.replace("layers.1.", "layers.0."),
            "F32",
            &shape,
            tensor,
        );
        gguf_tensor(&mut bytes, &mut data, &target, &shape, tensor);
    }
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    bytes.extend_from_slice(&data);
    bytes
}

fn gguf_tensor(
    bytes: &mut Vec<u8>,
    data: &mut Vec<u8>,
    name: &str,
    shape: &[usize],
    tensor: &[u8],
) {
    gguf_string(bytes, name);
    bytes.extend_from_slice(&u32::try_from(shape.len()).expect("rank").to_le_bytes());
    for &dim in shape.iter().rev() {
        bytes.extend_from_slice(&(dim as u64).to_le_bytes());
    }
    bytes.extend_from_slice(&0_u32.to_le_bytes());
    data.resize(data.len().next_multiple_of(32), 0);
    bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
    data.extend_from_slice(tensor);
}

fn media_gguf(reference: &Bundle, inline_rate: bool) -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3_u32.to_le_bytes());
    let tensors = ["codec.input_proj.weight", "codec.output_proj.weight"];
    bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    let mut fields = reference.config["codec"]
        .as_object()
        .expect("codec")
        .clone();
    if !inline_rate {
        fields.remove("sample_rate");
    }
    bytes.extend_from_slice(&(fields.len() as u64 + 1).to_le_bytes());
    for (key, value) in fields
        .iter()
        .map(|(k, v)| (format!("other.codec.{k}"), v))
        .chain([(
            "other.audio.mel_bins".into(),
            &reference.config["audio"]["mel_bins"],
        )])
    {
        gguf_string(&mut bytes, &key);
        bytes.extend_from_slice(&4_u32.to_le_bytes());
        bytes.extend_from_slice(
            &value
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .expect("field")
                .to_le_bytes(),
        );
    }
    let mut data = Vec::new();
    for name in tensors {
        let shape: Vec<usize> =
            serde_json::from_value(reference.header[name]["shape"].clone()).expect("dimensions");
        gguf_tensor(&mut bytes, &mut data, name, &shape, reference.tensor(name));
    }
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    bytes.extend_from_slice(&data);
    bytes
}

#[test]
fn split_gguf_matches_dense_predictions_and_tracks_each_asset() {
    let mut reference = Bundle::new();
    let mut primary = attention_gguf(&mut reference, false);
    reference.config["audio"] = json!({"mel_bins": 16});
    reference.codec(2);
    reference.save();
    let mut media = media_gguf(&reference, false);
    let root = reference.dir.join("root");
    let companion = reference.dir.join("media");
    let config = reference.dir.join("supplement");
    let supplement = br#"{"codec":{"sample_rate":8000}}"#;
    fs::write(&root, &primary).expect("primary");
    fs::write(&companion, &media).expect("media");
    fs::write(&config, supplement).expect("supplement");
    let limit = primary.len() + media.len() + supplement.len();
    let pair = |flags: &str, sidecar| reference.pair_options(flags, sidecar, limit);
    let tokens = "--input tokens --output logits";
    let frames = b"[[0,3],[1,2],[2,0]]";
    let mel = serde_json::to_vec(&[vec![0.25_f32; 16]]).expect("features");
    let mut options = pair(tokens, true);
    let (_, logits, record) = run(&options, TOKENS);
    assert!(!record.to_string().contains("minifield-predict-"));
    assert_eq!(record["model"]["parameter_count"], reference.data.len() / 4);
    close(
        &scores(&logits),
        &scores(&run(&reference.options(tokens), TOKENS).1),
    );
    let features = "--input mel --output logits";
    close(
        &scores(&run(&pair(features, true), &mel).1),
        &scores(&run(&reference.options(features), &mel).1),
    );
    let codes = "--input codes --output wav";
    let expected = run(&reference.options(codes), frames).1;
    assert_eq!(run(&pair(codes, true), frames).1, expected);
    reject(&pair(codes, false), frames);
    options.max_asset_bytes -= 1;
    reject(&options, TOKENS);
    options.max_asset_bytes = (primary.len() + media.len() - 1) as u64;
    reject(&options, TOKENS);
    options.max_asset_bytes = (limit + 1024) as u64;
    let identity = |options: &CliOptions| run(options, TOKENS).2["model"]["id"].clone();
    let initial = &record["model"]["id"];
    assert_eq!(&identity(&options), initial);
    for (path, bytes) in [(&root, &mut primary), (&companion, &mut media)] {
        let offset = bytes.len() - 4;
        bytes[offset] ^= 1;
        fs::write(path, bytes.as_slice()).expect("change tensor");
        assert_ne!(&identity(&options), initial);
        bytes[offset] ^= 1;
        fs::write(path, bytes.as_slice()).expect("restore tensor");
    }
    fs::write(&config, br#"{"codec":{"sample_rate":9000}}"#).expect("change config");
    assert_ne!(&identity(&options), initial);
    fs::write(&companion, media_gguf(&reference, true)).expect("complete media");
    reject(&options, TOKENS);
    assert_eq!(
        run(&reference.pair_options(codes, false, limit + 1024), frames).1,
        expected
    );
}

#[test]
fn split_gguf_limits_the_supplement_independently_of_the_asset_budget() {
    let mut reference = Bundle::new();
    let primary = attention_gguf(&mut reference, false);
    reference.config["audio"] = json!({"mel_bins": 16});
    reference.codec(2);
    let media = media_gguf(&reference, false);
    fs::write(reference.dir.join("root"), &primary).expect("primary");
    fs::write(reference.dir.join("media"), &media).expect("media");
    let config = reference.dir.join("supplement");
    let mut supplement = br#"{"codec":{"sample_rate":8000}}"#.to_vec();
    supplement.resize(1024 * 1024, b' ');
    let options = reference.pair_options(
        "--input codes --output wav",
        true,
        primary.len() + media.len() + supplement.len() + 1,
    );
    fs::write(&config, &supplement).expect("at limit");
    let frames = b"[[0,3]]";
    let (_, wave, _) = run(&options, frames);
    assert_eq!(&wave[..4], b"RIFF");
    supplement.push(b' ');
    fs::write(&config, supplement).expect("above limit");
    reject(&options, frames);
}

#[test]
fn gguf_tokenizer_metadata_above_one_mib_fits_the_exact_asset_budget() {
    let mut reference = Bundle::new();
    let bytes = attention_gguf(&mut reference, true);
    reference.save();
    let (_, json, _) = run(&reference.options("--input tokens --output logits"), TOKENS);
    let path = reference.dir.join("large-header.gguf");
    let size = bytes.len() as u64;
    fs::write(&path, bytes).expect("GGUF");
    let mut options = parse_args([
        "--gguf".into(),
        path.into_os_string(),
        "--input".into(),
        "tokens".into(),
        "--output".into(),
        "logits".into(),
        "--max-asset-bytes".into(),
        size.to_string().into(),
    ])
    .expect("GGUF CLI");
    let (_, gguf, _) = run(&options, TOKENS);
    close(&scores(&gguf), &scores(&json));
    options.max_asset_bytes -= 1;
    reject(&options, TOKENS);
}

#[test]
fn gguf_attention_matches_the_json_reference_and_checks_magic() {
    let mut reference = Bundle::new();
    let mut bytes = attention_gguf(&mut reference, false);
    reference.save();
    let (_, json, _) = run(&reference.options("--input tokens --output logits"), TOKENS);
    let path = reference.dir.join("weights.gguf");
    fs::write(&path, &bytes).expect("GGUF");
    let options = parse_args([
        OsString::from("--gguf"),
        path.clone().into_os_string(),
        "--input".into(),
        "tokens".into(),
        "--output".into(),
        "logits".into(),
    ])
    .expect("GGUF CLI");
    let (_, gguf, record) = run(&options, TOKENS);
    close(&scores(&gguf), &scores(&json));
    assert_eq!(record["model"]["architecture"], "opaque-attention");
    let text = parse_args([
        "--gguf".into(),
        path.clone().into_os_string(),
        "--output".into(),
        "logits".into(),
        "--bos".into(),
        "true".into(),
    ])
    .expect("GGUF with text");
    fs::create_dir(reference.dir.join("tokenizer")).expect("tokenizer directory");
    fs::write(
        reference.dir.join("tokenizer/tokenizer.json"),
        include_bytes!("../../text-generation/tests/compact_tokenizer.json"),
    )
    .expect("tokenizer");
    let (_, from_text, _) = run(&text, b"abx");
    assert_eq!(from_text, gguf);
    bytes[0] ^= 1;
    fs::write(path, bytes).expect("mutated GGUF");
    reject(&options, TOKENS);
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
#[test]
#[ignore = "requires a real CUDA device on Linux"]
fn cuda_classifier_matches_cpu() {
    let mut fixture = Bundle::new();
    fixture.classifier();
    fixture.save();
    let predict = |device: &str, backend: &str, hardware: &str| {
        let options = fixture.options(&format!(
            "--input tokens --output classes --backend {device}"
        ));
        let (_, bytes, record) = run(&options, TOKENS);
        assert_eq!(record["execution"]["backend"], backend);
        assert_eq!(record["hardware"]["kind"], hardware);
        let flops = record["execution"]["estimated_flops"]
            .as_str()
            .expect("work estimate");
        assert!(flops.parse::<u64>().expect("integer work estimate") > 0);
        assert_eq!(record["execution"]["prefill"]["forward_passes"], 1);
        let result = scores(&bytes);
        assert_eq!(result.len(), 3);
        result
    };
    let cpu = predict("cpu", "cpu", "cpu");
    let gpu = predict("cuda:0", "cuda", "gpu");
    let argmax = |v: &[f32]| {
        (0..v.len())
            .reduce(|a, b| if v[b] > v[a] { b } else { a })
            .expect("scores")
    };
    assert_eq!(argmax(&cpu), argmax(&gpu));
    for (c, g) in cpu.iter().zip(&gpu) {
        assert!((c - g).abs() <= 2e-5 + 2e-5 * c.abs(), "cpu {c}, cuda {g}");
    }
}
