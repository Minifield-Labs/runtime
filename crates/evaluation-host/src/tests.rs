#![allow(clippy::expect_used, clippy::float_cmp)]
use crate::{
    HostResult, backend, completion, loading, measurement, prediction, preparation,
    request::{Case, Request},
    run,
};
use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{CompletionPoll, EncoderSegments, InferenceCompletion, ResourceLimits};
use minifield_executor_core::{
    EncoderInput, PointerAnswer, PointerOutput, PointerQuestion, PointerQuestionKind,
    decode_pointer,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

fn request_value() -> Value {
    json!({"schema_version":1,"backend":"cpu_reference","arithmetic":"f32","task":"classifier","bundle":"unused","tokenizer":"unused","inputs":"unused",
        "classes":3,"context":16,"mode":"full","warmups":0,"measured_cycles":1,"phase":"correctness","deadline_seconds":10.0,"lut2_mode":"off","max_lut2_bytes":0})
}
fn request() -> Request {
    serde_json::from_value(request_value()).expect("request")
}

#[test]
fn request_rejects_unknown_fields_and_invalid_phase_bounds() {
    for (key, replacement) in [
        ("schema_version", json!(2)),
        ("backend", json!("gpu_auto")),
        ("arithmetic", json!("f16")),
        ("task", json!("generation")),
        ("context", json!(0)),
        ("measured_cycles", json!(0)),
        ("deadline_seconds", json!(-1.0)),
        ("lut2_mode", json!("default")),
        ("classes", json!(0)),
        ("mode", json!("streaming")),
        ("phase", json!("anything")),
    ] {
        let mut value = request_value();
        value[key] = replacement;
        let parsed: Request = serde_json::from_value(value).expect("parse");
        assert!(parsed.validate().is_err(), "{key}");
    }
    let mut value = request_value();
    value["unknown"] = json!(1);
    assert!(serde_json::from_value::<Request>(value).is_err());
    let mut invalid = request();
    invalid.measured_cycles = 2;
    assert!(invalid.validate().is_err());
    invalid.phase = "measure".into();
    assert!(invalid.validate().is_ok());
    invalid.deadline_seconds = f64::NAN;
    assert!(invalid.validate().is_err());
    let mut value = request_value();
    value["task"] = json!("pointer");
    value["classes"] = Value::Null;
    value["mode"] = json!("cached");
    assert!(
        serde_json::from_value::<Request>(value)
            .expect("pointer request")
            .validate()
            .is_err()
    );
}

struct SlowReady {
    cancelled: bool,
}
impl InferenceCompletion for SlowReady {
    type Output = ();
    fn poll_step(&mut self) -> CompletionPoll<()> {
        std::thread::sleep(Duration::from_millis(8));
        CompletionPoll::Ready(Ok(()))
    }
    fn cancel(&mut self) -> minifield_engine_api::Result<()> {
        self.cancelled = true;
        Ok(())
    }
}
#[test]
fn deadline_rejects_cpu_recording_that_finishes_after_the_limit() {
    let mut task = SlowReady { cancelled: false };
    assert!(completion::wait(&mut task, completion::deadline(0.001).expect("deadline")).is_err());
    assert!(task.cancelled);
}

#[test]
fn decisions_preserve_continuous_pointer_values_and_integer_ordinal_levels() {
    let output = PointerOutput {
        tokens: 1,
        start: vec![1.0],
        end: vec![2.0],
        answers: vec![
            PointerAnswer::Choice {
                index: 1,
                probabilities: vec![0.4, 0.6],
            },
            PointerAnswer::Ordinal {
                value: 0.6,
                probabilities: vec![0.4, 0.6],
            },
            PointerAnswer::Binary {
                probability: 0.5,
                probabilities: vec![0.5, 0.5],
            },
            PointerAnswer::Span {
                span: Some([2, 4]),
                presence: 0.8,
            },
            PointerAnswer::Span {
                span: None,
                presence: 0.1,
            },
        ],
    };
    let (values, decisions) = prediction::pointer(output).expect("pointer output");
    assert_eq!(
        values,
        &[1.0, 2.0, 0.4, 0.6, 0.6, 0.4, 0.6, 0.5, 0.5, 0.5, 0.8, 0.1]
    );
    assert_eq!(
        decisions,
        json!([{"type":"choice","index":1},{"type":"ordinal","level":1},{"type":"binary","value":true},{"type":"span","start":2,"end":4},{"type":"absent"}])
    );
    assert_eq!(decisions[1]["level"].as_u64(), Some(1));
    assert_eq!(prediction::argmax(&[2.0, 2.0]).expect("argmax"), 0);
    for values in [vec![], vec![f32::NAN], vec![f32::INFINITY]] {
        assert!(prediction::argmax(&values).is_err());
    }
    let output = PointerOutput {
        tokens: 1,
        start: vec![0.0],
        end: vec![0.0],
        answers: vec![PointerAnswer::Ordinal {
            value: f64::NAN,
            probabilities: vec![1.0],
        }],
    };
    assert!(prediction::pointer(output).is_err());
}

#[test]
fn host_decisions_keep_f64_values_at_binary_and_ordinal_thresholds() {
    let below = 0.5 - 1e-9;
    let output = PointerOutput {
        tokens: 1,
        start: vec![0.0],
        end: vec![0.0],
        answers: vec![
            PointerAnswer::Binary {
                probability: below,
                probabilities: vec![below, 1.0 - below],
            },
            PointerAnswer::Ordinal {
                value: below,
                probabilities: vec![1.0 - below, below],
            },
        ],
    };
    let (continuous, decisions) = prediction::pointer(output).expect("prediction");
    assert_eq!(continuous[2], below);
    assert_eq!(decisions[0], json!({"type":"binary","value":false}));
    assert_eq!(decisions[1], json!({"type":"ordinal","level":0}));
}

#[test]
fn decoded_compensated_presence_and_ordinal_values_survive_host_json() {
    let input = EncoderInput {
        token_ids: vec![1; 10],
        segments: EncoderSegments::single(10).expect("segments"),
        questions: vec![
            PointerQuestion {
                query_index: 0,
                option_indices: vec![],
                kind: PointerQuestionKind::Extract {
                    absent_index: 0,
                    source_start: 1,
                    selectable: vec![true; 9],
                    presence_threshold: 0.5,
                },
            },
            PointerQuestion {
                query_index: 0,
                option_indices: vec![0, 1, 2, 3, 4],
                kind: PointerQuestionKind::Ordinal,
            },
        ],
    };
    let mut logits = vec![-37.429_947_f32; 20];
    logits[0] = 0.0;
    logits[1] = -3e-16_f32;
    logits[10] = 0.0;
    logits[11] = 0.0;
    let output = decode_pointer(&input, logits.clone(), logits.clone()).expect("decoder");
    let (continuous, decisions) = prediction::pointer(output).expect("host prediction");
    assert_eq!(
        decisions,
        json!([{"type":"span","start":0,"end":1},{"type":"ordinal","level":1}])
    );
    assert_eq!(continuous.len(), 47);
    assert_eq!(continuous[40], 0.5);
    assert_eq!(continuous[41], f64::from_bits(0x3fe0_0000_0000_0002));
    assert_eq!(
        &continuous[..20],
        logits.iter().copied().map(f64::from).collect::<Vec<_>>()
    );
    let encoded = serde_json::to_vec(&(continuous, decisions)).expect("encode JSON");
    let decoded: (Vec<f64>, Value) = serde_json::from_slice(&encoded).expect("decode JSON");
    assert_eq!(decoded.0[40], 0.5);
    assert_eq!(decoded.0[41], f64::from_bits(0x3fe0_0000_0000_0002));
    assert_eq!(decoded.1[0], json!({"type":"span","start":0,"end":1}));
}

#[test]
fn ordinal_endpoint_rounding_preserves_decoder_value_through_host_json() {
    let input = EncoderInput {
        token_ids: vec![1; 11],
        segments: EncoderSegments::single(11).expect("segments"),
        questions: vec![PointerQuestion {
            query_index: 0,
            option_indices: (0..11).collect(),
            kind: PointerQuestionKind::Ordinal,
        }],
    };
    let mut logits = vec![-1000.0_f32; 11];
    logits[9] = -36.75;
    logits[10] = 0.0;
    let output = decode_pointer(&input, logits.clone(), logits).expect("decoder");
    let expected = f64::from_bits(10.0_f64.to_bits() + 1);
    let value = match &output.answers[0] {
        PointerAnswer::Ordinal { value, .. } => *value,
        _ => f64::NAN,
    };
    // The compensated expectation rounds one ULP above the endpoint. Its
    // integer decision still names the valid final option.
    assert_eq!(value, expected);
    let (continuous, decisions) = prediction::pointer(output).expect("host prediction");
    assert_eq!(continuous[22], expected);
    assert_eq!(decisions, json!([{"type":"ordinal","level":10}]));
    let encoded = serde_json::to_vec(&(continuous, decisions)).expect("encode JSON");
    let decoded: (Vec<f64>, Value) = serde_json::from_slice(&encoded).expect("decode JSON");
    assert_eq!(decoded.0[22], expected);
    assert_eq!(decoded.1[0], json!({"type":"ordinal","level":10}));
    for value in [f64::NAN, f64::INFINITY, -0.5, 10.5] {
        let output = PointerOutput {
            tokens: 1,
            start: vec![0.0],
            end: vec![0.0],
            answers: vec![PointerAnswer::Ordinal {
                value,
                probabilities: vec![0.0; 11],
            }],
        };
        assert!(prediction::pointer(output).is_err());
    }
}

#[test]
fn fixed_work_measurement_rejects_nonfinite_outputs_and_counts_completed_predictions() {
    let case: Case = serde_json::from_value(json!({"id":"test","token_ids":[1]})).expect("case");
    let mut calls = 0;
    let result = measurement::case(&case, 3, || {
        calls += 1;
        Ok((vec![1.0], json!(0)))
    })
    .expect("measure");
    assert_eq!(calls, 3);
    assert_eq!(result["completed_predictions"], 3);
    assert_eq!(
        result["latencies_seconds"]
            .as_array()
            .expect("latencies")
            .len(),
        3
    );
    assert!(measurement::case(&case, 1, || Ok((vec![f64::NAN], json!(0)))).is_err());
}

#[test]
fn prefix_selection_leaves_a_nonempty_tail_for_every_case() {
    assert_eq!(preparation::common_prefix(&[]), 0);
    assert_eq!(
        preparation::common_prefix(&[vec![1, 2, 3], vec![1, 2, 4]]),
        2
    );
    assert_eq!(preparation::common_prefix(&[vec![1, 2], vec![1, 2]]), 1);
    assert_eq!(preparation::common_prefix(&[vec![], vec![1]]), 0);
}

const CONFIG: &[u8] =
    include_bytes!("../../executor-core/tests/fixtures/synthetic-hybrid-001-config.json");
const WEIGHTS: &[u8] =
    include_bytes!("../../executor-core/tests/fixtures/synthetic-hybrid-001-weights.safetensors");

fn cpu() -> CpuBackend {
    CpuBackend::new(
        9,
        ResourceLimits {
            max_allocation_bytes: 1 << 24,
            max_total_bytes: 1 << 28,
            max_pending_operations: 4096,
        },
    )
}

fn backbone() -> (Value, Vec<u8>) {
    let length = usize::try_from(u64::from_le_bytes(WEIGHTS[..8].try_into().expect("length")))
        .expect("length");
    let header = serde_json::from_slice(&WEIGHTS[8..8 + length]).expect("header");
    (header, WEIGHTS[8 + length..].to_vec())
}

fn pointer_config() -> Value {
    let mut config: Value = serde_json::from_slice(CONFIG).expect("config");
    config["model_type"] = json!("unrelated-metadata");
    config["architectures"] = json!(["custom-encoder"]);
    config["use_cache"] = json!(false);
    config["pointer_head"] = json!({"format":"minifield.joint-pointer/1","projection_dim":4});
    config
}

fn pointer_weights() -> (Value, Vec<u8>) {
    let (mut header, mut payload) = backbone();
    for name in ["start_query", "start_key", "end_query", "end_key"] {
        let start = payload.len();
        for row in 0..4 {
            for column in 0..16 {
                payload.extend((if row == column { 1.0_f32 } else { 0.0 }).to_le_bytes());
            }
        }
        header[format!("pointer.{name}.weight")] =
            json!({"dtype":"F32","shape":[4,16],"data_offsets":[start,payload.len()]});
    }
    (header, payload)
}

struct Fixture {
    directory: PathBuf,
    request: Request,
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.directory);
    }
}
impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let directory = std::env::temp_dir().join(format!(
            "minifield-host-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&directory).expect("fixture directory");
        fs::write(directory.join("tokenizer.json"), b"{}").expect("tokenizer identity");
        let mut request = request();
        request.bundle = directory.clone();
        request.tokenizer = directory.join("tokenizer.json");
        request.inputs = directory.join("inputs.json");
        Self { directory, request }
    }

    fn write_config(&self, config: &Value) {
        fs::write(
            self.directory.join("config.json"),
            serde_json::to_vec(config).expect("config"),
        )
        .expect("config");
    }

    fn write_weights(&self, header: &Value, payload: &[u8]) {
        let header = serde_json::to_vec(header).expect("header");
        let mut bytes = Vec::with_capacity(8 + header.len() + payload.len());
        bytes.extend(
            u64::try_from(header.len())
                .expect("header size")
                .to_le_bytes(),
        );
        bytes.extend(header);
        bytes.extend_from_slice(payload);
        fs::write(self.directory.join("model.safetensors"), bytes).expect("weights");
    }

    fn classifier() -> Self {
        let fixture = Self::new();
        let (mut header, mut payload) = backbone();
        let offset = usize::try_from(
            header["model.embed_tokens.weight"]["data_offsets"][0]
                .as_u64()
                .expect("offset"),
        )
        .expect("offset");
        let start = payload.len();
        for row in [2, 5, 7] {
            payload.extend_from_within(offset + row * 64..offset + (row + 1) * 64);
        }
        header["classification_head.weight"] =
            json!({"dtype":"F32","shape":[3,16],"data_offsets":[start,payload.len()]});
        fs::write(fixture.directory.join("config.json"), CONFIG).expect("config");
        fixture.write_weights(&header, &payload);
        let inputs = json!({"schema_version":1,"task":"classifier","cases":[
            {"id":"one","token_ids":[1,3,5]},
            {"id":"two","token_ids":[1,3,7]}
        ]});
        fs::write(
            &fixture.request.inputs,
            serde_json::to_vec(&inputs).expect("inputs"),
        )
        .expect("inputs");
        fixture
    }

    fn pointer() -> Self {
        let mut fixture = Self::new();
        fixture.request.task = "pointer".into();
        fixture.request.classes = None;
        fixture.write_config(&pointer_config());
        let (header, payload) = pointer_weights();
        fixture.write_weights(&header, &payload);
        let inputs = json!({"schema_version":1,"task":"pointer","cases":[{
            "id":"pointer","token_ids":[1,2,3,0],"segments":[1,1,1,0],"questions":[
                {"query_index":0,"option_indices":[1,2],"kind":{"type":"choice"}},
                {"query_index":0,"option_indices":[],"kind":{"type":"extract","absent_index":0,
                    "source_start":1,"selectable":[true,true,false],"presence_threshold":0.5}}
            ]
        }]});
        fs::write(
            &fixture.request.inputs,
            serde_json::to_vec(&inputs).expect("inputs"),
        )
        .expect("inputs");
        fixture
    }

    fn evaluate(&self) -> HostResult<Value> {
        run::evaluate(cpu(), &self.request, Instant::now())
    }

    fn assert_rejected_before_timing(&self) {
        self.request.validate().expect("valid request");
        let limit = completion::deadline(self.request.deadline_seconds).expect("deadline");
        let assets = loading::assets(&self.request, limit).expect("readable fixture");
        let cases = &assets.inputs.cases;
        if self.request.task == "classifier" {
            assert!(
                preparation::Classifier::prepare(
                    cpu(),
                    assets.model,
                    cases,
                    &assets.tokenizer,
                    &self.request,
                    limit,
                )
                .is_err()
            );
        } else {
            assert!(
                preparation::Pointer::prepare(cpu(), assets.model, cases, &self.request, limit,)
                    .is_err()
            );
        }
    }
}

#[test]
fn kv_precision_is_strict_and_only_applies_to_causal_attention() {
    for invalid in [json!(null), json!("int8"), json!(0), json!(["f32"])] {
        let mut value = request_value();
        value["kv_precision"] = invalid;
        assert!(serde_json::from_value::<Request>(value).is_err());
    }
    let mut fixture = Fixture::classifier();
    let default = fixture.evaluate().expect("default");
    fixture.request.kv_precision = Some(minifield_executor_core::KvPrecision::F32);
    let dense = fixture.evaluate().expect("explicit dense");
    assert_eq!(default["cases"][0]["outputs"], dense["cases"][0]["outputs"]);
    fixture.request.kv_precision = Some(minifield_executor_core::KvPrecision::Int8G64);
    fixture.assert_rejected_before_timing(); // D=4
    fixture.request.backend = "wgpu_metal".into();
    assert!(fixture.request.validate().is_err());
    let mut pointer = Fixture::pointer();
    pointer.request.kv_precision = fixture.request.kv_precision;
    assert!(pointer.request.validate().is_err());
}

#[test]
fn kv_packed_classifier_full_and_cached_tails_agree() {
    let mut fixture = Fixture::classifier();
    let mut config: Value = serde_json::from_slice(CONFIG).expect("config");
    config["head_dim"] = json!(64);
    fixture.write_config(&config);

    // Expand just the attention axes of the small D=4 hybrid fixture.
    let (mut header, original) = backbone();
    let mut payload = Vec::new();
    for (name, tensor) in header.as_object_mut().expect("header").iter_mut() {
        let offset = |index: usize| {
            usize::try_from(tensor["data_offsets"][index].as_u64().expect("offset")).expect("size")
        };
        let data = &original[offset(0)..offset(1)];
        let start = payload.len();
        if name.contains(".self_attn.") {
            let axis = usize::from(name.ends_with(".out_proj.weight"));
            let size = tensor["shape"][axis].as_u64().expect("axis");
            tensor["shape"][axis] = json!(size * 16);
            for _ in 0..16 {
                payload.extend_from_slice(data);
            }
        } else {
            payload.extend_from_slice(data);
        }
        tensor["data_offsets"] = json!([start, payload.len()]);
    }
    let start = payload.len();
    payload.extend_from_slice(&original[..3 * 16 * 4]);
    header["classification_head.weight"] =
        json!({"dtype":"F32","shape":[3,16],"data_offsets":[start,payload.len()]});
    fixture.write_weights(&header, &payload);
    let mut value = request_value();
    value["kv_precision"] = json!("int8_g64");
    fixture.request.kv_precision = serde_json::from_value::<Request>(value)
        .expect("packed")
        .kv_precision;
    let full = fixture.evaluate().expect("packed full");
    fixture.request.mode = "cached".into();
    let cached = fixture.evaluate().expect("packed cached");
    for i in 0..2 {
        assert_eq!(
            full["cases"][i]["predictions"],
            cached["cases"][i]["predictions"]
        );
        for class in 0..3 {
            let score = |run: &Value| {
                run["cases"][i]["outputs"][0][class]
                    .as_f64()
                    .expect("score")
            };
            assert!((score(&full) - score(&cached)).abs() <= 3e-4);
        }
    }
}

#[test]
fn actual_cpu_host_full_cached_parity_hashes_and_phase_work_are_stable() {
    let mut fixture = Fixture::classifier();
    let full = fixture.evaluate().expect("full");
    fixture.request.mode = "cached".into();
    let cached = fixture.evaluate().expect("cached");
    for index in 0..2 {
        let left: Vec<f32> = serde_json::from_value(full["cases"][index]["outputs"][0].clone())
            .expect("full outputs");
        let right: Vec<f32> = serde_json::from_value(cached["cases"][index]["outputs"][0].clone())
            .expect("cached outputs");
        assert_eq!(left.len(), 3);
        assert_eq!(right.len(), 3);
        for (left, right) in left.iter().zip(right) {
            assert!((left - right).abs() < 0.000_01);
        }
        assert_eq!(
            full["cases"][index]["predictions"],
            cached["cases"][index]["predictions"]
        );
    }
    assert_eq!(full["artifacts"], cached["artifacts"]);
    for (field, name) in [
        ("weights_sha256", "model.safetensors"),
        ("config_sha256", "config.json"),
        ("tokenizer_sha256", "tokenizer.json"),
        ("inputs_sha256", "inputs.json"),
    ] {
        let bytes = fs::read(fixture.directory.join(name)).expect("artifact");
        assert_eq!(
            full["artifacts"][field],
            format!("{:x}", Sha256::digest(bytes))
        );
    }
    assert_eq!(full["backend"]["implementation"], "cpu_reference");
    fixture.request.phase = "measure".into();
    fixture.request.warmups = 1;
    fixture.request.measured_cycles = 2;
    let measured = fixture.evaluate().expect("measured");
    assert_eq!(measured["cases"][0]["completed_predictions"], 2);
    assert_eq!(
        measured["cases"][0]["outputs"]
            .as_array()
            .expect("outputs")
            .len(),
        2
    );
    assert!(measured["warmup_seconds"].as_f64().expect("warmup") > 0.0);
    for case in 0..2 {
        for cycle in 0..2 {
            for field in ["outputs", "predictions"] {
                assert_eq!(
                    measured["cases"][case][field][cycle],
                    cached["cases"][case][field][0]
                );
            }
        }
    }
}

#[test]
fn classifier_rejects_disagreement_between_request_config_and_head_before_timing() {
    let mut fixture = Fixture::classifier();
    fixture.request.classes = Some(4);
    fixture.assert_rejected_before_timing();
    fixture.request.classes = Some(3);
    let mut config: Value = serde_json::from_slice(CONFIG).expect("config");
    config["num_labels"] = json!(4);
    fixture.write_config(&config);
    fixture.assert_rejected_before_timing();
}

#[test]
fn frozen_inputs_reject_invalid_cached_tails_and_cross_segment_questions_before_timing() {
    let mut classifier = Fixture::classifier();
    classifier.request.mode = "cached".into();
    let cases = json!({"schema_version":1,"task":"classifier","cases":[
        {"id":"one","token_ids":[1,3,5]},
        {"id":"two","token_ids":[1,3,32]}
    ]});
    fs::write(
        &classifier.request.inputs,
        serde_json::to_vec(&cases).expect("inputs"),
    )
    .expect("inputs");
    classifier.assert_rejected_before_timing();

    let pointer = Fixture::pointer();
    let cases = json!({"schema_version":1,"task":"pointer","cases":[{
        "id":"packed","token_ids":[1,2,3,4],"segments":[1,1,2,2],
        "questions":[{"query_index":0,"option_indices":[1,2],"kind":{"type":"choice"}}]
    }]});
    fs::write(
        &pointer.request.inputs,
        serde_json::to_vec(&cases).expect("inputs"),
    )
    .expect("inputs");
    pointer.assert_rejected_before_timing();
}

#[test]
fn kernel_cache_cpu_request_does_not_touch_storage_or_accept_policy_in_json() {
    let fixture = Fixture::classifier();
    let cache = minifield_engine_api::KernelCacheConfig {
        enabled: true,
        directory: fixture.directory.join("cache"),
        ..minifield_engine_api::KernelCacheConfig::default()
    };
    let output = backend::evaluate(&fixture.request, Instant::now(), &cache).expect("CPU");
    assert_eq!(output["backend"]["implementation"], "cpu_reference");
    assert!(!cache.directory.exists());
    let mut request = request_value();
    request["kernel_cache"] = json!("cache");
    assert!(serde_json::from_value::<Request>(request).is_err());
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires a native Metal device"]
fn kernel_cache_metal_request_ignores_directory_and_limit() -> HostResult<()> {
    let mut fixture = Fixture::classifier();
    fixture.request.backend = "native_metal".into();
    let directory = fixture.directory.canonicalize()?.join("cache");
    let (_, cache) = crate::cache_args::parse([
        "--kernel-cache".into(),
        directory.into_os_string(),
        "--kernel-cache-max-mb".into(),
        "1".into(),
    ])?;
    let output = backend::evaluate(&fixture.request, Instant::now(), &cache)?;
    assert_eq!(output["backend"]["implementation"], "native_metal");
    let dispatches = output["dispatch_counts"]["gpu_dispatches"].as_u64();
    assert!(dispatches.is_some_and(|count| count > 0));
    assert!(!cache.directory.try_exists()?);
    Ok(())
}

#[test]
fn unsupported_backend_selection_never_falls_back_to_cpu() {
    let mut request = request();
    let cache = minifield_engine_api::KernelCacheConfig::default();
    request.backend = "unavailable_backend".into();
    assert!(backend::evaluate(&request, Instant::now(), &cache).is_err());
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        request.backend = "native_metal".into();
        let error = backend::evaluate(&request, Instant::now(), &cache)
            .expect_err("unsupported native Metal");
        assert!(error.to_string().contains("wasn't compiled"));
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    {
        request.backend = "native_cuda".into();
        let error = backend::evaluate(&request, Instant::now(), &cache)
            .expect_err("unsupported native CUDA");
        assert!(error.to_string().contains("wasn't compiled"));
    }
    #[cfg(not(feature = "wgpu"))]
    {
        request.backend = "wgpu_metal".into();
        assert!(backend::evaluate(&request, Instant::now(), &cache).is_err());
    }
}

#[test]
fn actual_pointer_host_admits_encoder_heads_and_reports_full_continuous_outputs() {
    let fixture = Fixture::pointer();
    let result = fixture.evaluate().expect("pointer host");
    let output: Vec<f32> =
        serde_json::from_value(result["cases"][0]["outputs"][0].clone()).expect("output");
    assert_eq!(output.len(), 19);
    assert!(output.iter().all(|value| value.is_finite()));
    assert_eq!(output[3], 0.0);
    assert_eq!(output[7], 0.0);
    assert_eq!(result["cases"][0]["predictions"][0][0]["type"], "choice");
    assert!(matches!(
        result["cases"][0]["predictions"][0][1]["type"].as_str(),
        Some("span" | "absent")
    ));
    assert!(
        result["resources"]["peak_accounted_bytes"]
            .as_u64()
            .expect("peak")
            >= result["resources"]["accounted_bytes"]
                .as_u64()
                .expect("accounted")
    );
}

#[test]
fn pointer_predictions_are_identical_without_identity_metadata() {
    let fixture = Fixture::pointer();
    let named = fixture.evaluate().expect("custom identity");
    let mut config = pointer_config();
    let fields = config.as_object_mut().expect("config object");
    fields.remove("model_type");
    fields.remove("architectures");
    fixture.write_config(&config);
    let anonymous = fixture.evaluate().expect("no identity");
    assert_ne!(
        named["artifacts"]["config_sha256"],
        anonymous["artifacts"]["config_sha256"]
    );
    for field in ["outputs", "predictions"] {
        assert_eq!(named["cases"][0][field], anonymous["cases"][0][field]);
    }
}

#[test]
fn pointer_rejects_causal_cache_or_changed_heads_before_timing() {
    let fixture = Fixture::pointer();
    let mut config = pointer_config();
    config["use_cache"] = json!(true);
    fixture.write_config(&config);
    fixture.assert_rejected_before_timing();

    config["use_cache"] = json!(false);
    config["pointer_head"]["projection_dim"] = json!(5);
    fixture.write_config(&config);
    fixture.assert_rejected_before_timing();

    fixture.write_config(&pointer_config());
    let (mut header, payload) = pointer_weights();
    header["pointer.end_key.weight"]["shape"] = json!([16, 4]);
    fixture.write_weights(&header, &payload);
    fixture.assert_rejected_before_timing();
}

#[test]
fn dispatch_snapshot_rejects_reset_or_missing_counters() {
    let before = measurement::Snapshot {
        evidence: json!({}),
        counts: std::collections::BTreeMap::from([("gemm".into(), 3)]),
        accounted: 0,
        peak: 0,
    };
    let mut after = measurement::Snapshot {
        evidence: json!({}),
        counts: std::collections::BTreeMap::from([("gemm".into(), 8)]),
        accounted: 0,
        peak: 0,
    };
    assert_eq!(
        measurement::dispatch_delta(&before, &after).expect("delta")["gemm"],
        5
    );
    after.counts.insert("gemm".into(), 2);
    assert!(measurement::dispatch_delta(&before, &after).is_err());
    after.counts.clear();
    assert!(measurement::dispatch_delta(&before, &after).is_err());
}

#[test]
fn gpu_dispatch_total_tracks_new_kernels_and_rejects_invalid_evidence() {
    use std::collections::BTreeMap;
    for implementation in ["wgpu_metal", "native_metal", "native_cuda"] {
        let before = measurement::Snapshot {
            evidence: json!({"implementation":implementation}),
            counts: BTreeMap::from([("old_kernel".into(), 3)]),
            accounted: 0,
            peak: 0,
        };
        let mut after = measurement::Snapshot {
            evidence: before.evidence.clone(),
            counts: BTreeMap::from([("old_kernel".into(), 3), ("new_kernel".into(), 5)]),
            accounted: 0,
            peak: 0,
        };
        let delta = measurement::dispatch_delta(&before, &after).expect("delta");
        assert_eq!(delta["gpu_dispatches"], 5);
        assert_eq!(delta["old_kernel"], 0);
        assert_eq!(delta["new_kernel"], 5);
        after.evidence["implementation"] = json!("cpu_reference");
        assert!(measurement::dispatch_delta(&before, &after).is_err());
        after.evidence = before.evidence.clone();
        after.counts.insert("gpu_dispatches".into(), 1);
        assert!(measurement::dispatch_delta(&before, &after).is_err());
        after.counts.remove("gpu_dispatches");
        after.counts.insert("new_kernel".into(), u64::MAX);
        after.counts.insert("another_kernel".into(), 1);
        assert!(measurement::dispatch_delta(&before, &after).is_err());
    }
}
