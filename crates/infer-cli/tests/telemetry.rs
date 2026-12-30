#![allow(clippy::expect_used)]
use minifield_infer::{
    Backend, CliOptions, InputKind, ModelSource, OutputFormat, Prediction, run_with_reporter,
};
use minifield_text_generation::StopReason;
use std::{
    fs,
    io::Cursor,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Bundle(PathBuf);
impl Drop for Bundle {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn fixture() -> Bundle {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let stamp = NEXT.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "minifield-telemetry-{}-{stamp}",
        std::process::id()
    ));
    fs::create_dir(&path).expect("unique bundle directory");
    let bundle = Bundle(path);
    let path = &bundle.0;
    fs::create_dir(path.join("tokenizer")).expect("directory");
    let mut weights = include_bytes!(
        "../../executor-core/tests/fixtures/synthetic-hybrid-001-weights.safetensors"
    )
    .to_vec();
    let header_len = usize::try_from(u64::from_le_bytes(weights[..8].try_into().expect("length")))
        .expect("header size");
    // All-zero synthetic weights deterministically select token 0 ('a').
    weights[8 + header_len..].fill(0);
    fs::write(path.join("model.safetensors"), weights).expect("weights");
    fs::write(
        path.join("config.json"),
        include_bytes!("../../executor-core/tests/fixtures/synthetic-hybrid-001-config.json"),
    )
    .expect("config");
    fs::write(
        path.join("tokenizer/tokenizer.json"),
        include_bytes!("../../text-generation/tests/compact_tokenizer.json"),
    )
    .expect("tokenizer");
    bundle
}

#[test]
fn native_host_reports_once_for_generation_and_failure_without_changing_output() {
    let bundle = fixture();
    let options = CliOptions {
        source: ModelSource::Directory(bundle.0.clone()),
        backend: Backend::Cpu,
        input: InputKind::Text,
        output: OutputFormat::Text,
        repack_int8: false,
        add_bos: true,
        max_output_tokens: 3,
        seed: None,
        max_context_tokens: 16,
        max_prompt_bytes: 1024,
        max_asset_bytes: 1 << 20,
        max_runtime_bytes: 1 << 25,
        continuation_max_runtime_bytes: None,
    };
    let mut output = Vec::new();
    let mut records = Vec::new();
    let result = run_with_reporter(&options, Cursor::new("a"), &mut output, |record| {
        records.push(record);
    })
    .expect("inference");
    let Prediction::Text(result) = result else {
        panic!("expected text");
    };
    assert_eq!(result.text, "aaa");
    assert_eq!(output, b"aaa");
    assert_eq!(records.len(), 1);
    let record = &records[0];
    assert_eq!(record["execution"]["tokens"]["input"], 2);
    assert_eq!(record["execution"]["tokens"]["output"], 3);
    assert_eq!(record["execution"]["prefill"]["forward_passes"], 1);
    assert_eq!(record["execution"]["decode"]["forward_passes"], 2);
    assert_eq!(record["status"], "completed");
    assert!(record.get("text").is_none());
    output.clear();
    assert!(
        run_with_reporter(&options, Cursor::new("🦕"), &mut output, |record| records
            .push(record))
        .is_err()
    );
    assert!(output.is_empty());
    assert_eq!(records.len(), 2);
    assert_eq!(records[1]["status"], "failed");
    assert_eq!(records[1]["execution"]["tokens"]["output"], 0);
    assert!(!records[1].to_string().contains('🦕'));
    let mut zero = options;
    zero.max_output_tokens = 0;
    run_with_reporter(&zero, Cursor::new("a"), &mut output, |record| {
        records.push(record);
    })
    .expect("zero budget");
    assert_eq!(records.len(), 3);
    assert_eq!(records[2]["execution"]["estimated_flops"], "0");
    assert_eq!(records[2]["execution"]["decode"]["forward_passes"], 0);
    assert!(output.is_empty());
}

#[test]
fn incomplete_final_utf8_rejects_the_entire_numeric_text_prediction() {
    let bundle = fixture();
    let path = bundle.0.join("tokenizer/tokenizer.json");
    let mut tokenizer: serde_json::Value =
        serde_json::from_slice(&fs::read(&path).expect("read tokenizer")).expect("tokenizer");
    // Greedy token 0 now starts a multibyte scalar without completing it.
    tokenizer["model"]["vocab"]["a"] = 5.into();
    tokenizer["model"]["vocab"]["\u{00c3}"] = 0.into();
    fs::write(path, tokenizer.to_string()).expect("decoder fixture");
    let options = minifield_infer::parse_args([
        "--model-dir".into(),
        bundle.0.clone().into_os_string(),
        "--input".into(),
        "tokens".into(),
        "--output".into(),
        "text".into(),
    ])
    .expect("numeric to text");
    let mut output = Vec::new();
    let mut records = Vec::new();
    let result = run_with_reporter(&options, &b"[1,0]"[..], &mut output, |r| records.push(r));
    assert!(matches!(
        result,
        Err(minifield_infer::CliError::Tokenizer(
            minifield_text_tokenizer::TokenizerError::InvalidUtf8
        ))
    ));
    assert!(output.is_empty());
    assert_eq!(records.len(), 1);
    assert_eq!(records[0]["status"], "failed");
}

#[test]
fn numeric_text_decodes_all_steps_and_both_text_paths_stop_on_configured_eos() {
    let bundle = fixture();
    let mut options = CliOptions {
        source: ModelSource::Directory(bundle.0.clone()),
        backend: Backend::Cpu,
        input: InputKind::Tokens,
        output: OutputFormat::Text,
        repack_int8: false,
        add_bos: false,
        max_output_tokens: 3,
        seed: None,
        max_context_tokens: 16,
        max_prompt_bytes: 1024,
        max_asset_bytes: 1 << 20,
        max_runtime_bytes: 1 << 25,
        continuation_max_runtime_bytes: None,
    };
    let mut records = Vec::new();
    let mut output = Vec::new();
    let Prediction::Text(text) =
        run_with_reporter(&options, &b"[1,0]"[..], &mut output, |r| records.push(r))
            .expect("numeric input")
    else {
        panic!("expected text");
    };
    assert_eq!(text.input_ids, [1, 0]);
    assert_eq!(text.generated_ids, [0, 0, 0]);
    assert_eq!(output, b"aaa");
    assert_eq!(records.len(), 1);
    assert_eq!(records[0]["execution"]["tokens"]["input"], 2);
    assert_eq!(records[0]["execution"]["tokens"]["output"], 3);
    assert_eq!(records[0]["execution"]["decode"]["forward_passes"], 3);
    output.clear();
    options.max_output_tokens = 0;
    run_with_reporter(&options, &b"[1,0]"[..], &mut output, |r| records.push(r))
        .expect("zero budget");
    assert!(output.is_empty());
    assert_eq!(records[1]["execution"]["estimated_flops"], "0");
    options.max_output_tokens = 3;
    options.max_context_tokens = 3;
    assert!(minifield_infer::run_with_io(&options, &b"[1,0]"[..], &mut output).is_err());
    assert!(
        output.is_empty(),
        "a failed continuation must not publish earlier fragments"
    );
    options.max_context_tokens = 16;

    let path = bundle.0.join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_slice(&fs::read(&path).expect("read config")).expect("config");
    config["eos_token_id"] = 0.into();
    fs::write(path, config.to_string()).expect("config with new EOS");
    for (kind, prompt) in [(InputKind::Tokens, "[1,0]"), (InputKind::Text, "a")] {
        options.input = kind;
        let Prediction::Text(text) =
            run_with_reporter(&options, prompt.as_bytes(), &mut output, |r| {
                records.push(r);
            })
            .expect("configured EOS")
        else {
            panic!("expected text");
        };
        assert!(output.is_empty());
        assert!(text.generated_ids.is_empty());
        assert_eq!(text.stop_reason, StopReason::StopToken(0));
    }
    assert_eq!(records.len(), 4);
    assert_eq!(records[2]["autoregressive"]["stop_reason"], "end_token");
    assert_eq!(records[3]["autoregressive"]["stop_reason"], "end_token");
}
