#![allow(clippy::expect_used)]

use super::*;
use crate::{
    ModelLoadRequest, ModelTypedWeights, ModelWeightLoadTask, ModelWeightPlan,
    SequenceExecutionLimits, SequenceExecutor, SequenceOutput, WeightRequirement,
};
use minifield_backend_cpu::{CpuBackend, CpuBuffer};
use minifield_engine_api::{
    CompletionPoll, InferenceCompletion, MemoryAssetProvider, ResourceLimits,
};
use serde_json::{Value, json};

fn limits() -> LoaderLimits {
    LoaderLimits {
        max_asset_bytes: 1 << 20,
        max_header_bytes: 1 << 16,
        max_source_tensor_bytes: 1 << 18,
        max_retained_host_bytes: 1 << 20,
        max_tensor_name_bytes: 256,
        max_tensors: 128,
        max_rank: 4,
    }
}

fn cpu() -> CpuBackend {
    CpuBackend::new(
        7,
        ResourceLimits {
            max_allocation_bytes: 1 << 20,
            max_total_bytes: 1 << 23,
            max_pending_operations: 64,
        },
    )
}

fn put_str(out: &mut Vec<u8>, text: &str) {
    out.extend((text.len() as u64).to_le_bytes());
    out.extend(text.as_bytes());
}

fn put_value(out: &mut Vec<u8>, value: &Value) {
    match value {
        Value::String(text) => {
            out.extend(8_u32.to_le_bytes());
            put_str(out, text);
        }
        Value::Array(entries) => {
            out.extend(9_u32.to_le_bytes());
            let booleans = entries[0].is_boolean();
            out.extend((if booleans { 7_u32 } else { 4 }).to_le_bytes());
            out.extend((entries.len() as u64).to_le_bytes());
            for entry in entries {
                if booleans {
                    out.push(u8::from(entry.as_bool().expect("boolean")));
                } else {
                    out.extend(
                        u32::try_from(entry.as_u64().expect("integer"))
                            .expect("u32")
                            .to_le_bytes(),
                    );
                }
            }
        }
        Value::Bool(b) => {
            out.extend(7_u32.to_le_bytes());
            out.push(u8::from(*b));
        }
        _ if value.is_u64() => {
            out.extend(4_u32.to_le_bytes());
            out.extend(
                u32::try_from(value.as_u64().expect("integer"))
                    .expect("u32")
                    .to_le_bytes(),
            );
        }
        _ => {
            out.extend(12_u32.to_le_bytes());
            out.extend(value.as_f64().expect("double").to_le_bytes());
        }
    }
}

struct Entry {
    name: String,
    canonical: String,
    shape: Vec<u64>,
    kind: u32,
    data: Vec<u8>,
}

impl Entry {
    fn dense(name: &str, canonical: &str, shape: &[u64]) -> Self {
        let values = (0..shape.iter().product()).map(|i: u64| {
            f32::from(i16::try_from((i * 13 + name.len() as u64) % 23).expect("small") - 11) / 16.0
        });
        Self {
            name: name.to_owned(),
            canonical: canonical.to_owned(),
            shape: shape.to_vec(),
            kind: 0,
            data: values.flat_map(f32::to_le_bytes).collect(),
        }
    }

    fn frequencies(name: &str, values: &[f32]) -> Self {
        Self {
            name: name.to_owned(),
            canonical: name.to_owned(),
            shape: vec![values.len() as u64],
            kind: 0,
            data: values.iter().copied().flat_map(f32::to_le_bytes).collect(),
        }
    }

    fn q8(name: &str, width: u64) -> Self {
        let mut data = Vec::new();
        for block in 0..i8::try_from(width / 32).expect("blocks") {
            data.extend(0x3800_u16.to_le_bytes());
            for column in 0..32_i8 {
                data.push((block * 10 + column - 20).clamp(-127, 127).to_le_bytes()[0]);
            }
        }
        Self {
            name: name.to_owned(),
            canonical: name.to_owned(),
            shape: vec![1, width],
            kind: 8,
            data,
        }
    }
}

#[derive(Default)]
struct File {
    metadata: Vec<(String, Value)>,
    tensors: Vec<Entry>,
}

impl File {
    fn meta(&mut self, key: &str, value: Value) {
        self.metadata.push((key.to_owned(), value));
    }

    fn binary(&self) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(3_u32.to_le_bytes());
        out.extend((self.tensors.len() as u64).to_le_bytes());
        out.extend((self.metadata.len() as u64).to_le_bytes());
        for (key, value) in &self.metadata {
            put_str(&mut out, key);
            put_value(&mut out, value);
        }
        let mut payload = Vec::new();
        for tensor in &self.tensors {
            put_str(&mut out, &tensor.name);
            out.extend(
                u32::try_from(tensor.shape.len())
                    .expect("rank")
                    .to_le_bytes(),
            );
            for dim in tensor.shape.iter().rev() {
                out.extend(dim.to_le_bytes());
            }
            out.extend(tensor.kind.to_le_bytes());
            payload.resize(payload.len().next_multiple_of(32), 0);
            out.extend((payload.len() as u64).to_le_bytes());
            payload.extend_from_slice(&tensor.data);
        }
        out.resize(out.len().next_multiple_of(32), 0);
        out.extend(payload);
        out
    }

    fn safe(&self) -> Vec<u8> {
        let mut header = json!({});
        let mut payload = Vec::new();
        for entry in &self.tensors {
            let start = payload.len();
            payload.extend_from_slice(&entry.data);
            header[&entry.canonical] =
                json!({"shape": entry.shape, "dtype":"F32", "data_offsets":[start, payload.len()]});
        }
        let mut bytes = serde_json::to_vec(&header).expect("JSON");
        bytes.resize(bytes.len().next_multiple_of(8), b' ');
        let mut out = (bytes.len() as u64).to_le_bytes().to_vec();
        out.extend(bytes);
        out.extend(payload);
        out
    }

    fn config(&self) -> Result<SequenceModelConfig> {
        Gguf::parse(&self.binary(), limits())?.sequence_config("")
    }

    fn layer(&mut self, index: usize, conv: bool) {
        let mut role = |name: &str, canonical: &str, dims: &[u64]| {
            self.tensors.push(Entry::dense(
                &format!("blk.{index}.{name}.weight"),
                &format!("model.layers.{index}.{canonical}.weight"),
                dims,
            ));
        };
        role("attn_norm", "operator_norm", &[12]);
        role("ffn_norm", "ffn_norm", &[12]);
        role("ffn_gate", "feed_forward.w1", &[16, 12]);
        role("ffn_down", "feed_forward.w2", &[12, 16]);
        role("ffn_up", "feed_forward.w3", &[16, 12]);
        if conv {
            role("shortconv.in_proj", "conv.in_proj", &[36, 12]);
            role("shortconv.conv", "conv.conv", &[12, 3]);
            role("shortconv.out_proj", "conv.out_proj", &[12, 12]);
        } else {
            role("attn_q", "self_attn.q_proj", &[8, 12]);
            role("attn_k", "self_attn.k_proj", &[4, 12]);
            role("attn_v", "self_attn.v_proj", &[4, 12]);
            role("attn_output", "self_attn.out_proj", &[12, 8]);
        }
    }
}

fn model() -> File {
    let mut file = File::default();
    file.meta("opaque.attention.head_count", json!(2));
    file.meta("opaque.attention.layer_norm_rms_epsilon", json!(0.00001));
    file.meta("opaque.rope.freq_base", json!(10000.0));
    file.meta("opaque.context_length", json!(8));
    file.tensors.push(Entry::dense(
        "token_embd.weight",
        "model.embed_tokens.weight",
        &[5, 12],
    ));
    file.tensors.push(Entry::dense(
        "output_norm.weight",
        "model.embedding_norm.weight",
        &[12],
    ));
    file.layer(0, false);
    file
}

fn scores(backend: CpuBackend, weights: ModelTypedWeights<CpuBuffer>) -> Vec<f32> {
    let exec = SequenceExecutor::new(
        backend,
        weights,
        SequenceExecutionLimits {
            max_logical_tokens: 8,
        },
    )
    .expect("executor");
    let mut task = exec
        .forward_tokens(None, vec![4, 1, 3], SequenceOutput::Scores)
        .expect("forward");
    for _ in 0..1000 {
        if let CompletionPoll::Ready(result) = task.poll_step() {
            return result.expect("scores").scores;
        }
    }
    panic!("forward failed to finish")
}

fn safe_scores(file: &File) -> Vec<f32> {
    let config = serde_json::to_vec(&json!({
        "hidden_size":12,"intermediate_size":16,"num_attention_heads":2,"num_key_value_heads":1,
        "head_dim":4,"num_hidden_layers":1,"layer_types":["full_attention"],"max_position_embeddings":8,
        "qk_norm":false,"norm_eps":0.00001,"rope_theta":10000,"tie_word_embeddings":true,
        "vocab_size":5,"dtype":"float32","block_auto_adjust_ff_dim":false
    })).expect("config");
    let asset = file.safe();
    let request = ModelLoadRequest::discover(
        config.clone(),
        Sha256::digest(&config).into(),
        &asset,
        Sha256::digest(&asset).into(),
        limits(),
        None,
    )
    .expect("request");
    let mut task = ModelWeightLoadTask::begin(request).expect("safe task");
    let mut provider = MemoryAssetProvider::new(asset, 1 << 20);
    let mut backend = cpu();
    for _ in 0..1000 {
        if let LoaderPoll::Ready(result) = task.poll_step(&mut provider, &mut backend) {
            return scores(backend, result.expect("safe weights"));
        }
    }
    panic!("safe loader failed to finish")
}

fn task_for(file: &File) -> (ModelWeightPlan, GgufLoadTask<CpuBackend>) {
    let bytes: Rc<[u8]> = file.binary().into();
    let gguf = Gguf::parse(&bytes, limits()).expect("GGUF");
    let plan =
        ModelWeightPlan::from_config(gguf.sequence_config("").expect("config")).expect("plan");
    let task = GgufLoadTask::begin(
        gguf,
        bytes,
        plan.generic_plan().clone(),
        GgufOptions::default(),
    )
    .expect("begin");
    (plan, task)
}

fn load(
    mut task: GgufLoadTask<CpuBackend>,
    backend: &mut CpuBackend,
) -> std::result::Result<TypedWeights<CpuBuffer>, LoaderError> {
    for _ in 0..1000 {
        if let LoaderPoll::Ready(result) = task.poll_step(backend) {
            return result;
        }
    }
    panic!("GGUF loader failed to finish")
}

fn gguf_scores(file: &File) -> Vec<f32> {
    let (plan, task) = task_for(file);
    let mut backend = cpu();
    let loaded = load(task, &mut backend).expect("GGUF weights");
    scores(backend, plan.bind(loaded).expect("bind"))
}

#[test]
fn separate_output_projects_with_its_own_rows_and_checks_ties() {
    let mut file = model();
    let mut reference = gguf_scores(&file);
    reference.reverse();
    let mut head = Entry::dense("output.weight", "lm_head.weight", &[5, 12]);
    head.data = file.tensors[0]
        .data
        .chunks_exact(12 * 4)
        .rev()
        .flatten()
        .copied()
        .collect();
    file.tensors.push(head);
    assert!(!file.config().expect("untied").tie_embedding);
    assert_eq!(gguf_scores(&file), reference);
    file.meta("tie_word_embeddings", json!(true));
    assert!(file.config().is_err());
    file.metadata.pop();
    file.meta("tie_word_embeddings", json!(false));
    assert_eq!(gguf_scores(&file), reference);
    file.meta("tie_embedding", json!(true));
    assert!(file.config().is_err());
    file.metadata.pop();
    file.tensors.pop();
    assert!(file.config().is_err());
    file.tensors
        .push(Entry::dense("output.weight", "", &[12, 5]));
    assert!(file.config().is_err());
    file.tensors.pop();
    file.tensors
        .push(Entry::dense("output.weight", "", &[5, 12]));
    file.tensors
        .push(Entry::dense("classification_head.weight", "", &[3, 12]));
    assert!(file.config().is_err());
    file.tensors.pop();
    file.tensors.remove(0);
    assert!(file.config().is_err());
}

#[test]
fn replacement_heads_accept_untied_inputs_but_exclude_vocabulary_projections() {
    for pointer in [false, true] {
        let mut file = model();
        if pointer {
            file.meta("pointer_head.projection_dim", json!(2));
        } else {
            file.tensors
                .push(Entry::dense("classification_head.weight", "", &[3, 12]));
        }
        file.meta("tie_embedding", json!(false));
        assert!(!file.config().expect("replacement head").tie_embedding);
        file.tensors
            .push(Entry::dense("output.weight", "", &[5, 12]));
        assert!(file.config().is_err());
    }
}

#[test]
fn per_block_kv_counts_follow_the_operator_inventory_and_both_projections() {
    let mut file = model();
    file.layer(1, true);
    file.layer(2, false);
    file.meta("x.attention.sliding_window", json!(2));
    file.meta(
        "x.attention.sliding_window_pattern",
        json!([false, false, true]),
    );
    let key = "x.attention.head_count_kv";
    file.meta(key, json!(1));
    let reference = gguf_scores(&file);
    file.metadata.pop();
    for invalid in [
        json!([1, 0]),
        json!([1, 0, 1, 0]),
        json!([1, 1, 1]),
        json!([1, 0, 0]),
        json!([0, 0, 1]),
        json!([1, 0, 2]),
        json!([2, 0, 2]),
        json!([true, false, true]),
    ] {
        file.meta(key, invalid);
        assert!(file.config().is_err());
        file.metadata.pop();
    }
    file.meta(key, json!([1, 0, 1]));
    file.metadata
        .retain(|(name, _)| name != "opaque.attention.head_count");
    let config = file
        .config()
        .expect("infer solely from per-layer KV counts");
    assert_eq!(
        (
            config.attention_heads,
            config.key_value_heads,
            config.head_dim
        ),
        (2, 1, 4)
    );
    assert_eq!(gguf_scores(&file), reference);
    for name in ["blk.2.attn_v.weight", "blk.2.attn_k.weight"] {
        let tensor = file
            .tensors
            .iter_mut()
            .find(|t| t.name == name)
            .expect("projection");
        tensor.shape = vec![8, 6];
        assert!(file.config().is_err());
        file.tensors
            .iter_mut()
            .find(|t| t.name == name)
            .expect("projection")
            .shape = vec![4, 12];
    }
}

#[test]
fn rotary_divisors_select_active_pairs_for_full_and_sliding_logits() {
    let mut file = model();
    file.layer(1, false);
    file.metadata
        .retain(|(name, _)| name != "opaque.attention.head_count");
    file.meta("x.attention.head_count", json!(1));
    for tensor in &mut file.tensors {
        if tensor.name.ends_with("attn_k.weight") || tensor.name.ends_with("attn_v.weight") {
            *tensor = Entry::dense(&tensor.name, "", &[8, 12]);
        }
    }
    file.meta("x.attention.sliding_window", json!(3));
    file.meta("x.attention.sliding_window_pattern", json!([false, true]));
    file.meta("x.rope.freq_base_swa", json!(16));
    let both_full = gguf_scores(&file);
    file.meta("x.rope.dimension_count", json!(4));
    let partial = gguf_scores(&file);
    assert_ne!(partial, both_full);
    file.metadata.pop();
    file.tensors.push(Entry::frequencies(
        "rope_freqs.weight",
        &[1.0, 1.0, 1e10, f32::MAX],
    ));
    for width in [None, Some(4), Some(8)] {
        if let Some(width) = width {
            file.meta("x.rope.dimension_count", json!(width));
        }
        let config = file.config().expect("masked rotation");
        assert_eq!((config.rope_dim, config.sliding_rope_dim), (4, 8));
        assert_eq!(gguf_scores(&file), partial);
        if width.is_some() {
            file.metadata.pop();
        }
    }
    file.tensors.pop();
    file.meta("x.rope.dimension_count_swa", json!(4));
    let sliding_partial = gguf_scores(&file);
    assert_ne!(sliding_partial, both_full);
    file.metadata.pop();
    file.tensors
        .push(Entry::frequencies("rope_freqs.weight", &[1.0; 4]));
    assert_eq!(gguf_scores(&file), both_full);
    file.tensors.push(Entry::frequencies(
        "rope_freqs_swa.weight",
        &[1.0, 1.0, 1e10, 1e10],
    ));
    file.meta("x.rope.dimension_count_swa", json!(8));
    assert_eq!(gguf_scores(&file), sliding_partial);
    file.tensors.pop();
    file.tensors.push(Entry::frequencies(
        "rope.inv_freq_swa",
        &[1.0, 0.5, 0.25, 0.125],
    ));
    assert_eq!(gguf_scores(&file), both_full);
}

#[test]
fn rotary_tables_reject_non_masks_bad_raw_values_and_conflicting_widths() {
    let mut file = scoped_tower();
    file.tensors.pop();
    let name = "codec.sequence.rope_freqs.weight";
    for values in [
        &[1.0, 1e10, 1.0][..],
        &[1.0, 2.0],
        &[1.0, 1e9],
        &[1e10, 1e10],
        &[1.0 + f32::EPSILON, 1e10],
        &[1.0, f32::NAN],
        &[1.0, f32::INFINITY],
        &[1.0, -1e10],
        &[1.0, 1.0, 1e10, 1e10, 1e10],
    ] {
        file.tensors.push(Entry::frequencies(name, values));
        assert!(Gguf::parse(&file.binary(), limits()).is_err(), "{values:?}");
        file.tensors.pop();
    }
    for (name, values) in [
        ("rope.inv_freq", [1.0, 1e10]),
        ("rope.inv_freq", [1.0, 1.0]),
        ("rope_freqs.weight", [1.0, 0.2]),
    ] {
        file.tensors.push(Entry::frequencies(name, &values));
        assert!(file.config().is_err());
        file.tensors.pop();
    }
    file.tensors
        .push(Entry::frequencies(name, &[1.0, 1e10, 1e10, 1e10]));
    let bytes = file.binary();
    let index = Gguf::parse(&bytes, limits()).expect("scoped mask");
    assert_eq!(index.sequence_config("").expect("root").rope_dim, 4);
    assert_eq!(
        index
            .sequence_config("codec.sequence.")
            .expect("tower")
            .rope_dim,
        2
    );
    file.meta("codec.sequence.rope.dimension_count", json!(4));
    assert!(Gguf::parse(&file.binary(), limits()).is_err());
    file.metadata.pop();
    file.meta("codec.sequence.rope.inv_freq", json!([1]));
    let compatible = Gguf::parse(&file.binary(), limits()).expect("matching raw metadata");
    assert_eq!(
        compatible
            .sequence_config("codec.sequence.")
            .expect("tower")
            .rope_dim,
        2
    );
    file.tensors.pop();
    file.tensors
        .push(Entry::frequencies(name, &[1.0, 1.0, 1e10, 1e10]));
    assert!(Gguf::parse(&file.binary(), limits()).is_err());
}

#[test]
fn upload_rejects_changed_rotary_payload_even_when_both_tables_are_valid() {
    let mut file = model();
    file.tensors
        .push(Entry::frequencies("rope_freqs.weight", &[1.0, 1e10]));
    let mut bytes = file.binary();
    let index = Gguf::parse(&bytes, limits()).expect("partial rotation");
    let config = index.sequence_config("").expect("sequence");
    let plan = ModelWeightPlan::from_config(config).expect("plan");
    let last = bytes.len() - 4;
    bytes[last..].copy_from_slice(&1_f32.to_le_bytes());
    assert!(
        GgufLoadTask::<CpuBackend>::begin(
            index,
            bytes.into(),
            plan.generic_plan().clone(),
            GgufOptions::default(),
        )
        .is_err()
    );
}

#[test]
fn encoder_window_selects_sliding_geometry_before_frequency_validation() {
    let mut file = model();
    file.tensors.remove(0);
    for tensor in &mut file.tensors {
        tensor.name = format!("a.{}", tensor.name);
    }
    file.tensors
        .push(Entry::frequencies("a.rope_freqs_swa.weight", &[1.0, 0.25]));
    file.metadata.clear();
    file.meta("anon.audio.attention.head_count", json!(2));
    file.meta("anon.audio.attention.layer_norm_epsilon", json!(0.001));
    file.meta("anon.audio.rope.freq_base_swa", json!(16));
    file.meta("anon.audio.window_size", json!(3));
    let index = Gguf::parse(&file.binary(), limits()).expect("sliding encoder table");
    let config = index.sequence_config("audio.sequence.").expect("encoder");
    assert_eq!(config.layers, [LayerKind::SlidingAttention]);
    assert_eq!(config.sliding_window, Some(3));
    assert_eq!(config.sliding_rope_dim, 4);
    for (field, value) in [
        ("sliding", json!(true)),
        ("sliding", json!(false)),
        ("sliding_window", json!(3)),
        ("sliding_window_pattern", json!([true])),
    ] {
        file.meta(&format!("audio.sequence.attention.{field}"), value);
        assert!(Gguf::parse(&file.binary(), limits()).is_err(), "{field}");
        file.metadata.pop();
    }
}

#[test]
fn standard_media_geometry_stays_scoped_and_conflicting_aliases_reject() {
    let mut file = model();
    for (source, target) in [("audio", "audio"), ("gen.audio", "predictor")] {
        let mut sequence = model();
        sequence.tensors.remove(0);
        for mut tensor in sequence.tensors {
            tensor.name = format!("{target}.sequence.{}", tensor.name);
            file.tensors.push(tensor);
        }
        for (field, value) in [
            ("block_count", json!(1)),
            ("embedding_length", json!(12)),
            ("feed_forward_length", json!(16)),
            ("attention.head_count_kv", json!([1])),
            ("attention.layer_norm_epsilon", json!(0.001)),
            ("rope.freq_base", json!(9)),
        ] {
            file.meta(&format!("anon.{source}.{field}"), value);
        }
    }
    file.meta("anon.audio.num_mel_bins", json!(7));
    file.meta("anon.has_audio_encoder", json!(true));
    file.meta("anon.has_gen_audio_encoder", json!(true));
    let index = Gguf::parse(&file.binary(), limits()).expect("independent components");
    assert_eq!(index.sequence_config("").expect("root").head_dim, 4);
    for name in ["audio", "predictor"] {
        let config = index
            .sequence_config(&format!("{name}.sequence."))
            .expect("scoped");
        assert_eq!(config.norm_epsilon.to_bits(), 0.001_f32.to_bits());
        assert_eq!(config.key_value_heads, 1);
        assert_eq!(
            index.component_json(&format!("{name}.")).expect("media")["enabled"],
            true
        );
    }
    assert_eq!(
        index.component_json("audio.").expect("audio")["mel_bins"],
        7
    );
    file.meta("predictor.sequence.embedding_length", json!(11));
    assert!(Gguf::parse(&file.binary(), limits()).is_err());
}

#[test]
fn synthesis_scopes_cannot_be_discarded_or_promoted_to_root_geometry() {
    let mut file = model();
    file.meta("general.architecture", json!("flow"));
    file.meta("opaque.conditioning", json!("harmonic"));
    let config = file.config().expect("opaque strings");
    assert_eq!(config.architecture.as_deref(), Some("flow"));
    for key in [
        "causal_synthesis.sequence.block_count",
        "opaque.flow.encoder.hidden_size",
        "harmonic",
        "opaque.condition.prompt_length",
    ] {
        let mut invalid = model();
        invalid.meta(key, json!(1));
        assert!(matches!(
            invalid.config(),
            Err(ExecutorError::Unsupported(_))
        ));
    }
}

#[test]
fn opaque_metadata_does_not_change_non_square_attention_logits() {
    let mut file = model();
    let reference = safe_scores(&file);
    assert_eq!(reference.len(), 5);
    assert!(reference.iter().any(|x| x.abs() > 0.01));
    let mut previous = None;
    for (architecture, model_type) in [
        (None, None),
        (None, Some("description")),
        (Some("unrelated"), Some("different")),
        (Some("renamed"), None),
    ] {
        file.metadata.retain(|(key, _)| {
            !matches!(
                key.as_str(),
                "general.architecture" | "different.model_type"
            )
        });
        if let Some(value) = architecture {
            file.meta("general.architecture", json!(value));
        }
        if let Some(value) = model_type {
            file.meta("different.model_type", json!(value));
        }
        let (plan, task) = task_for(&file);
        assert_eq!(
            plan.config().architecture.as_deref(),
            architecture.or(model_type)
        );
        assert_eq!(plan.config().layers, [LayerKind::FullAttention]);
        assert!(!plan.config().qk_norm);
        let mut backend = cpu();
        let loaded = load(task, &mut backend).expect("GGUF weights");
        assert_ne!(previous, Some(loaded.config_sha256()));
        previous = Some(loaded.config_sha256());
        assert_eq!(
            loaded.asset_sha256(),
            <[u8; 32]>::from(Sha256::digest(file.binary()))
        );
        assert_eq!(scores(backend, plan.bind(loaded).expect("bind")), reference);
    }
}

#[test]
fn mixed_operators_follow_attention_period_and_complete_pairs() {
    let mut file = model();
    file.layer(1, true);
    file.layer(2, false);
    file.meta("x.attention.sliding_window", json!(3));
    file.meta("x.attention.sliding_window_pattern", json!(2));
    file.meta("x.rope.dimension_count_swa", json!(2));
    file.meta("x.rope.freq_base_swa", json!(500));
    for index in 0..3 {
        for name in ["post_attention_norm", "post_ffw_norm"] {
            file.tensors.push(Entry::dense(
                &format!("blk.{index}.{name}.weight"),
                "",
                &[12],
            ));
        }
        if index != 1 {
            for name in ["attn_q_norm", "attn_k_norm"] {
                file.tensors.push(Entry::dense(
                    &format!("blk.{index}.{name}.weight"),
                    "",
                    &[4],
                ));
            }
            file.tensors.push(Entry::dense(
                &format!("blk.{index}.attn_gate.weight"),
                "",
                &[2, 12],
            ));
        }
    }
    let (plan, task) = task_for(&file);
    let cfg = plan.config();
    assert_eq!(
        cfg.layers,
        [
            LayerKind::SlidingAttention,
            LayerKind::ShortConv,
            LayerKind::FullAttention
        ]
    );
    assert_eq!(cfg.conv_width, Some(3));
    assert!(cfg.attention_gate && cfg.qk_norm);
    assert_eq!(cfg.norm_style, NormStyle::SandwichNorm);
    assert_eq!((cfg.rope_dim, cfg.sliding_rope_dim), (4, 2));
    assert_eq!(cfg.sliding_rope_theta.to_bits(), 500_f32.to_bits());
    let mut backend = cpu();
    let weights = load(task, &mut backend).expect("hybrid inventory");
    assert_eq!(
        weights
            .buffer_for_role("layer.1.conv.kernel")
            .expect("kernel")
            .descriptor()
            .layout
            .shape(),
        Shape::new(&[12, 3]).expect("shape")
    );
    file.metadata.retain(|(key, _)| !key.ends_with("_pattern"));
    for value in [json!([false, true, true]), json!([0, 1, 1])] {
        file.meta("attention.sliding_window_pattern", value);
        assert_eq!(
            file.config().expect("pattern").layers,
            [
                LayerKind::FullAttention,
                LayerKind::ShortConv,
                LayerKind::SlidingAttention
            ]
        );
        file.metadata.pop();
    }
    for value in [json!(0), json!([1, 0]), json!([0, 2, 1])] {
        file.meta("attention.sliding_window_pattern", value);
        assert!(file.config().is_err());
        file.metadata.pop();
    }
    file.tensors
        .retain(|t| t.name != "blk.1.post_ffw_norm.weight");
    assert!(file.config().is_err());
}

fn scoped_tower() -> File {
    let mut file = model();
    let mut tower = model();
    tower.tensors.remove(0);
    for entry in &mut tower.tensors {
        entry.name = format!("codec.sequence.{}", entry.name);
    }
    file.tensors.extend(tower.tensors);
    file.meta("anon.codec.sequence.attention.head_count", json!(1));
    file.meta("anon.codec.sequence.attention.head_count_kv", json!(1));
    file.meta("anon.codec.sequence.rope.freq_base", json!(100));
    file.meta(
        "anon.codec.sequence.attention.layer_norm_rms_epsilon",
        json!(0.0001),
    );
    file.meta("anon.codec.levels", json!([3, 5]));
    file.meta("anon.audio.mel_bins", json!(12));
    file.meta("anon.predictor.vocab_size", json!(73));
    file.meta("anon.pointer_head.projection_dim", json!(2));
    file.meta("anon.use_cache", json!(false));
    file.meta("anon.codec.sequence.model_type", json!("independent"));
    for t in &mut file.tensors {
        if matches!(
            t.name.as_str(),
            "codec.sequence.blk.0.attn_k.weight" | "codec.sequence.blk.0.attn_v.weight"
        ) {
            *t = Entry::dense(&t.name, "", &[8, 12]);
        }
    }
    let mut freq = Entry::dense("codec.sequence.rope_freqs.weight", "", &[2]);
    freq.data = [1.0_f32, 100_f32.powf(-0.25)]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    file.tensors.push(freq);
    file
}

#[test]
fn scaled_rotary_declarations_are_rejected_in_their_sequence_scope() {
    for (field, value) in [
        ("rope.scaling.type", json!("linear")),
        ("rope.scaling.factor", json!(2.0)),
        ("rope.scale_linear", json!(2.0)),
    ] {
        let mut file = model();
        file.meta(&format!("other.{field}"), value);
        assert!(matches!(file.config(), Err(ExecutorError::Unsupported(_))));
    }

    let mut file = scoped_tower();
    file.tensors
        .retain(|t| t.name != "codec.sequence.rope_freqs.weight");
    file.meta("other.rope.scaling.type", json!("none"));
    file.meta("anon.codec.sequence.rope.scaling.type", json!("linear"));
    file.meta("anon.codec.sequence.rope.scaling.factor", json!(2.0));
    let index = Gguf::parse(&file.binary(), limits()).expect("scoped index");
    index.sequence_config("").expect("unscaled root");
    assert!(matches!(
        index.sequence_config("codec.sequence."),
        Err(ExecutorError::Unsupported(_))
    ));
}

#[test]
fn tokenizer_namespace_preserves_geometry_and_suffix_conflicts() {
    let mut file = scoped_tower();
    for (key, _) in &mut file.metadata {
        *key = key
            .replace("opaque.", "custom.tokenizer.")
            .replace("codec.sequence.", "codec.sequence.tokenizer.");
    }
    file.meta("anon.codec.sequence.tokenizer.context_length", json!(16));
    let index = Gguf::parse(&file.binary(), limits()).expect("scoped index");
    let root = index.sequence_config("").expect("root");
    let tower = index.sequence_config("codec.sequence.").expect("tower");
    assert_eq!(root.max_position_embeddings, Some(8));
    assert_eq!(tower.max_position_embeddings, Some(16));
    assert_eq!(root.rope_theta.to_bits(), 10000_f32.to_bits());
    assert_eq!(tower.rope_theta.to_bits(), 100_f32.to_bits());

    file.meta("other.context_length", json!(9));
    assert!(Gguf::parse(&file.binary(), limits()).is_err());
}

#[test]
fn metadata_is_scoped_and_rotary_vectors_are_not_uploaded() {
    let mut file = scoped_tower();
    let bytes = file.binary();
    let gguf = Gguf::parse(&bytes, limits()).expect("scoped file");
    let root = gguf.sequence_config("").expect("root");
    let tower = gguf.sequence_config("codec.sequence.").expect("tower");
    assert_eq!((root.vocab_size, root.head_dim), (5, 4));
    assert_eq!(
        (tower.vocab_size, tower.head_dim, tower.rope_dim),
        (0, 8, 4)
    );
    assert_eq!(root.architecture, None);
    assert_eq!(tower.architecture.as_deref(), Some("independent"));
    let codec = gguf.component_json("codec.").expect("component");
    assert_eq!(codec["levels"], json!([3, 5]));
    assert_eq!(codec["sequence"]["attention"]["head_count"], 1);
    assert!(codec.get("audio").is_none() && codec.get("vocab_size").is_none());
    let metadata = gguf.component_json("").expect("root");
    assert_eq!(metadata["use_cache"], false);
    assert_eq!(metadata["pointer_head"]["projection_dim"], 2);
    assert!(metadata.get("codec").is_none());
    let mut plan = ModelWeightPlan::from_config(root)
        .expect("root plan")
        .generic_plan()
        .clone();
    let separate = ModelWeightPlan::for_component(
        tower,
        "codec.sequence.",
        WeightFormat::Dense,
        &HashMap::new(),
    )
    .expect("tower plan");
    plan.requirements
        .extend_from_slice(&separate.generic_plan().requirements);
    let task = GgufLoadTask::begin(gguf, bytes.into(), plan, GgufOptions::default()).expect("bind");
    let weights = load(task, &mut cpu()).expect("load");
    assert_eq!(weights.tensors().len(), file.tensors.len() - 1);
    file.tensors.last_mut().expect("vector").data[4..].copy_from_slice(&0.75_f32.to_le_bytes());
    assert!(
        Gguf::parse(&file.binary(), limits())
            .and_then(|index| index.sequence_config("codec.sequence."))
            .is_err()
    );
}

#[test]
fn companion_backbones_bind_without_media_or_root_name_collisions() {
    for (prefix, source) in [
        ("predictor.sequence.", "a.gen.code."),
        ("codec.sequence.", "a.gen.wav.tfm."),
    ] {
        let mut file = model();
        file.layer(1, true);
        file.tensors.remove(0);
        for (key, _) in &mut file.metadata {
            *key = key.replace("opaque.", &format!("independent.{prefix}"));
        }
        for tensor in &mut file.tensors {
            let local = tensor
                .name
                .replace("attn_norm.", "ln1.")
                .replace("ffn_norm.", "ln2.")
                .replace("attn_output.", "attn_out.")
                .replace("shortconv.in_proj.", "conv_pw1.")
                .replace("shortconv.conv.", "conv_dw.")
                .replace("shortconv.out_proj.", "conv_pw2.");
            tensor.name = format!("{source}{local}");
        }
        for layer in 0..2 {
            for post in ["attn_post_norm", "ffn_post_norm"] {
                file.tensors.push(Entry::dense(
                    &format!("{source}blk.{layer}.{post}.weight"),
                    "",
                    &[12],
                ));
            }
        }
        let bytes = file.binary();
        let gguf = Gguf::parse(&bytes, limits()).expect("companion index");
        let config = gguf.sequence_config(prefix).expect("scoped backbone");
        assert_eq!(
            config.layers,
            [LayerKind::FullAttention, LayerKind::ShortConv]
        );
        assert_eq!(config.norm_style, NormStyle::SandwichNorm);
        let plan =
            ModelWeightPlan::for_component(config, prefix, WeightFormat::Dense, &HashMap::new())
                .expect("plan");
        let task = GgufLoadTask::begin(
            gguf,
            bytes.into(),
            plan.generic_plan().clone(),
            GgufOptions::default(),
        )
        .expect("inventory");
        let weights = load(task, &mut cpu()).expect("companion");
        assert_eq!(
            weights
                .buffer_for_role(&format!("{prefix}layer.1.conv.kernel"))
                .expect("kernel")
                .len(),
            36
        );
    }
}

#[test]
fn shape_and_declaration_conflicts_are_rejected() {
    for (field, value) in [
        ("other.attention.head_count", json!(4)),
        ("x.vocab_size", json!(4)),
        ("x.embedding_length", json!(8)),
        ("x.feed_forward_length", json!(17)),
        ("x.block_count", json!(2)),
        ("x.attention.key_length", json!(8)),
        ("x.attention.head_count_kv", json!(2)),
        ("x.qk_norm", json!(true)),
        ("x.attention_gate", json!(true)),
        ("x.rope.dimension_count", json!(3)),
        ("x.use_sandwich_norm", json!(true)),
        ("x.num_labels", json!(3)),
    ] {
        let mut file = model();
        file.meta(field, value);
        assert!(file.config().is_err(), "{field}");
    }
    for shape in [vec![12, 8], vec![8, 1, 12]] {
        let mut file = model();
        file.tensors
            .iter_mut()
            .find(|e| e.name == "blk.0.attn_q.weight")
            .expect("query")
            .shape = shape;
        assert!(file.config().is_err());
    }
    let mut file = model();
    file.tensors
        .push(Entry::dense("classification_head.weight", "", &[3, 12]));
    assert_eq!(file.config().expect("classifier").num_labels, Some(3));
    file.tensors
        .push(Entry::dense("blk.0.attn_q_norm.weight", "", &[4]));
    assert!(file.config().is_err());
    file.tensors.pop();
    file.layer(2, true);
    assert!(file.config().is_err());
}

fn dense_requirement(name: &str, dims: &[u64]) -> WeightRequirement {
    WeightRequirement {
        role: name.into(),
        tensor_name: name.into(),
        storage_dtype: StorageDType::F32,
        source_shape: Shape::new(dims).expect("shape"),
        layout: WeightLayout::Identity,
        tied_to_role: None,
    }
}

#[test]
fn stacked_books_partition_exactly_in_row_major_order() {
    let mut file = File::default();
    let source = "a.gen.code.embd.weight";
    let mut table = Entry::dense(source, "", &[2, 3, 2]);
    table.data = (0_i16..12)
        .flat_map(|i| f32::from(i).to_le_bytes())
        .collect();
    file.tensors.push(table);
    let bytes = file.binary();
    let mut gguf = Gguf::parse(&bytes, limits()).expect("table");
    let mut plan = WeightPlan {
        config_name: "sequence".to_owned(),
        requirements: Vec::new(),
    };
    for index in [1, 0] {
        let canonical = format!("predictor.codebook_embds.{index}.weight");
        gguf.alias(&canonical, source, Some(index)).expect("slice");
        assert!(gguf.alias("duplicate", source, Some(index)).is_err());
        if index == 1 {
            assert!(gguf.quantization(GgufOptions::default()).is_err());
        }
        plan.requirements
            .push(dense_requirement(&canonical, &[3, 2]));
    }
    assert!(gguf.alias("past", source, Some(2)).is_err());
    let task = GgufLoadTask::begin(gguf, bytes.into(), plan, GgufOptions::default())
        .expect("complete stack");
    let weights = load(task, &mut cpu()).expect("published");
    assert_eq!(
        weights
            .buffer_for_role("predictor.codebook_embds.0.weight")
            .expect("book 0")
            .as_slice(),
        &[0., 1., 2., 3., 4., 5.]
    );
    assert_eq!(
        weights
            .buffer_for_role("predictor.codebook_embds.1.weight")
            .expect("book 1")
            .as_slice(),
        &[6., 7., 8., 9., 10., 11.]
    );
    assert_eq!(weights.owned_uploaded_bytes(), 48);
}

#[test]
fn f16_conversion_handles_normal_zero_and_subnormal() {
    assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0_f32.to_bits());
    assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0_f32).to_bits());
    assert_eq!(f16_to_f32(0x3C00).to_bits(), 1.0_f32.to_bits());
    assert_eq!(f16_to_f32(0xBC00).to_bits(), (-1.0_f32).to_bits());
    assert!((f16_to_f32(0x3800) - 0.5).abs() < 1e-6);
    assert!((f16_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-12);
}

#[test]
fn gguf_v3_honors_f16_and_bf16_dense_tags_and_rejects_nonfinite() {
    const VALUES: [f32; 8] = [1.0, -1.0, 0.5, -0.5, 0.0, 2.0, 3.0, -3.0];
    const F16_WORDS: [u16; 8] = [
        0x3c00, 0xbc00, 0x3800, 0xb800, 0x0000, 0x4000, 0x4200, 0xc200,
    ];
    const BF16_WORDS: [u16; 8] = [
        0x3f80, 0xbf80, 0x3f00, 0xbf00, 0x0000, 0x4000, 0x4040, 0xc040,
    ];
    let fixture = |kind: u32| {
        let mut native = model();
        let mut reference = model();
        let words = if kind == 30 { &BF16_WORDS } else { &F16_WORDS };
        for (native_entry, reference_entry) in native.tensors.iter_mut().zip(&mut reference.tensors)
        {
            let count =
                usize::try_from(native_entry.shape.iter().product::<u64>()).expect("small tensor");
            native_entry.kind = kind;
            native_entry.data = (0..count)
                .flat_map(|index| words[index % words.len()].to_le_bytes())
                .collect();
            reference_entry.data = (0..count)
                .flat_map(|index| VALUES[index % VALUES.len()].to_le_bytes())
                .collect();
        }
        (native, reference)
    };
    let (_, reference_file) = fixture(1);
    let reference = gguf_scores(&reference_file);
    for (kind, expected) in [
        (1_u32, SequenceStorageDType::F16),
        (30, SequenceStorageDType::BF16),
    ] {
        let (file, _) = fixture(kind);
        let bytes = file.binary();
        let gguf = Gguf::parse(&bytes, limits()).expect("parse");
        let config = gguf.sequence_config("").expect("config");
        assert_eq!(config.weight_storage_dtype, expected);
        let plan = ModelWeightPlan::from_config(config).expect("plan");
        assert!(plan.generic_plan().requirements.iter().any(|requirement| {
            requirement.role == "token_embedding" && requirement.layout == WeightLayout::Dense16
        }));
        assert_eq!(gguf_scores(&file), reference);

        let mut bad = file;
        bad.tensors[0].data[..2]
            .copy_from_slice(&(if kind == 1 { 0x7c00_u16 } else { 0x7f80_u16 }).to_le_bytes());
        let bad_bytes = bad.binary();
        let bad_gguf = Gguf::parse(&bad_bytes, limits()).expect("parse nonfinite");
        let bad_plan = ModelWeightPlan::from_config(bad_gguf.sequence_config("").expect("config"))
            .expect("plan");
        let task = GgufLoadTask::begin(
            bad_gguf,
            bad_bytes.into(),
            bad_plan.generic_plan().clone(),
            GgufOptions::default(),
        )
        .expect("begin");
        assert!(load(task, &mut cpu()).is_err());
    }
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires native CUDA sm_80+"]
fn cuda_gguf_bad_bf16_tail_retires_before_same_lane_retry() {
    use minifield_backend_cuda::CudaBackend;
    use std::time::{Duration, Instant};

    let mut backend = CudaBackend::new_on_device(
        81,
        0,
        ResourceLimits {
            max_allocation_bytes: 64 << 20,
            max_total_bytes: 128 << 20,
            max_pending_operations: 64,
        },
    )
    .expect("CUDA device");
    let limits = LoaderLimits {
        max_asset_bytes: 32 << 20,
        max_source_tensor_bytes: 32 << 20,
        max_retained_host_bytes: 96 << 20,
        ..limits()
    };
    let shape = [8193, 1024];
    let len = 2 * WEIGHT_CHUNK_BYTES + 2048;
    let mut file = File {
        metadata: vec![],
        tensors: vec![Entry {
            name: "w".into(),
            canonical: "w".into(),
            shape: shape.to_vec(),
            kind: 30,
            data: vec![0; len],
        }],
    };
    let plan = WeightPlan {
        config_name: "sequence".into(),
        requirements: vec![WeightRequirement {
            layout: WeightLayout::Dense16,
            storage_dtype: StorageDType::BF16,
            ..dense_requirement("w", &shape)
        }],
    };
    let baseline = backend.resource_report();
    // Prepare both inputs now: resource_report itself can reap completed work.
    let tasks = [0x7f80_u16, 0].map(|word| {
        file.tensors[0].data[len - 2..].copy_from_slice(&word.to_le_bytes());
        let (task, ()) = GgufLoadTask::begin_owned(
            file.binary(),
            None,
            None,
            limits,
            GgufOptions::default(),
            &backend,
            |_| Ok(((), plan.clone())),
        )
        .expect("index BF16 fixture");
        (word, task)
    });
    for (word, mut task) in tasks {
        assert!(matches!(task.poll_step(&mut backend), LoaderPoll::Pending));
        assert_eq!(
            backend.resource_report().pending_operation_bytes,
            baseline.pending_operation_bytes + 2 * WEIGHT_CHUNK_BYTES as u64
        );
        // No external reaper between the first piece and the terminal result.
        let deadline = Instant::now() + Duration::from_secs(20);
        let result = loop {
            match task.poll_step(&mut backend) {
                LoaderPoll::Pending => {
                    assert!(Instant::now() < deadline, "GGUF upload stalled");
                    std::thread::yield_now();
                }
                LoaderPoll::Ready(result) => break result,
            }
        };
        if word == 0 {
            let weights = result.expect("same-lane retry");
            assert_eq!(weights.owned_uploaded_bytes(), len as u64);
        } else {
            assert!(matches!(
                result,
                Err(LoaderError {
                    stage: LoaderStage::TensorDecode,
                    cause: ExecutorError::InvalidLayout(_),
                })
            ));
        }
    }
    assert_eq!(backend.resource_report(), baseline);
}

#[test]
fn gguf_v3_parses_f32_and_repacks_q8_0_to_g128() {
    let mut bias = Entry::dense("bias", "", &[4]);
    bias.data = [1.5_f32, -2.0, 0.25, 4.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let file = File {
        metadata: vec![],
        tensors: vec![bias, Entry::q8("w", 128)],
    };
    let bytes = file.binary();
    let gguf = Gguf::parse(&bytes, limits()).expect("parse");
    let plan = WeightPlan {
        config_name: "sequence".into(),
        requirements: vec![
            dense_requirement("bias", &[4]),
            dense_requirement("w", &[1, 128]),
        ],
    };
    let task = GgufLoadTask::begin(gguf, bytes.clone().into(), plan, GgufOptions::default())
        .expect("dense");
    let loaded = load(task, &mut cpu()).expect("publish");
    assert_eq!(
        loaded.buffer_for_role("bias").expect("bias").as_slice(),
        &[1.5, -2.0, 0.25, 4.0]
    );
    let dense = loaded.buffer_for_role("w").expect("w").as_slice();
    assert_eq!(dense.len(), 128);
    assert!((dense[0] - (-10.0)).abs() < 1e-5);
    // 24-byte prefix, two entries, then alignment to 128 bytes, including padding.
    assert_eq!(
        loaded.config_sha256(),
        <[u8; 32]>::from(Sha256::digest(&bytes[..128]))
    );
    let raw_w = &bytes[bytes.len() - 136..];
    let (codes, scales) = repack(raw_w).expect("repack");
    assert_eq!(codes.len(), 128);
    assert_eq!(scales.len(), 1);
    for (i, &want) in dense.iter().enumerate() {
        let got = f32::from(i8::from_ne_bytes([codes[i]])) * scales[0];
        assert!(
            (want - got).abs() < 0.25,
            "mismatch at {i}: {want} vs {got}"
        );
    }
}

#[test]
fn repack_is_per_role_and_honors_each_block_scale() {
    let (zero_codes, zero_scales) = repack(&[0; 136]).expect("zero group");
    assert_eq!(zero_codes, [0; 128]);
    assert_eq!(zero_scales, [1.0]);
    let mut matrix = Entry::q8("codec.input_proj.weight", 128);
    matrix.data[..2].copy_from_slice(&0x3C00_u16.to_le_bytes());
    let mut file = File {
        metadata: vec![],
        tensors: vec![
            matrix,
            Entry::q8("codec.output_proj.weight", 64),
            Entry::q8("classification_head.weight", 128),
        ],
    };
    let bytes = file.binary();
    let gguf = Gguf::parse(&bytes, limits()).expect("parse");
    let options = GgufOptions { repack_int8: true };
    let formats = gguf.quantization(options).expect("quantization");
    assert_eq!(
        formats,
        HashMap::from([("codec.input_proj.weight".to_owned(), WeightFormat::Int8V1)])
    );
    let mut codes = dense_requirement("codec.input_proj.weight.codes", &[1, 128]);
    codes.storage_dtype = StorageDType::U8;
    codes.layout = WeightLayout::SignedInt8Codes;
    let mut scales = dense_requirement("codec.input_proj.weight.scales", &[1, 1]);
    scales.storage_dtype = StorageDType::F16;
    let plan = WeightPlan {
        config_name: "sequence".into(),
        requirements: vec![
            codes,
            scales,
            dense_requirement("codec.output_proj.weight", &[1, 64]),
            dense_requirement("classification_head.weight", &[1, 128]),
        ],
    };
    let task = GgufLoadTask::begin(gguf, bytes.into(), plan.clone(), options).expect("mixed");
    let mut backend = cpu();
    let loaded = load(task, &mut backend).expect("mixed publish");
    let codes = loaded
        .buffer_for_role("codec.input_proj.weight.codes")
        .expect("codes")
        .as_bytes();
    let scales = loaded
        .buffer_for_role("codec.input_proj.weight.scales")
        .expect("scales")
        .as_slice();
    let first = f32::from(i8::from_ne_bytes([codes[0]])) * scales[0];
    assert!((first + 20.0).abs() < 0.1);
    assert_eq!(loaded.owned_uploaded_bytes(), 128 + 4 + 64 * 4 + 128 * 4);
    drop(loaded);
    file.tensors[2].data[..2].copy_from_slice(&0x7C00_u16.to_le_bytes());
    let bytes = file.binary();
    let gguf = Gguf::parse(&bytes, limits()).expect("index");
    let task = GgufLoadTask::begin(gguf, bytes.into(), plan, options).expect("bound");
    assert!(load(task, &mut backend).is_err());
    assert_eq!(backend.resource_report().resident_weight_bytes, 0);
}

#[test]
fn stale_header_wrong_lease_cancellation_and_drop_never_publish() {
    let file = model();
    let mut bytes = file.binary();
    let gguf = Gguf::parse(&bytes, limits()).expect("index");
    let plan = ModelWeightPlan::from_config(gguf.sequence_config("").expect("cfg")).expect("plan");
    bytes[32] ^= 1;
    assert!(
        GgufLoadTask::<CpuBackend>::begin(
            gguf,
            bytes.into(),
            plan.generic_plan().clone(),
            GgufOptions::default()
        )
        .is_err()
    );
    for action in 0..4 {
        let mut backend = cpu();
        let (_, mut task) = task_for(&file);
        for _ in 0..100 {
            assert!(matches!(task.poll_step(&mut backend), LoaderPoll::Pending));
            if backend.resource_report().resident_weight_bytes > 0 {
                break;
            }
        }
        assert!(backend.resource_report().resident_weight_bytes > 0);
        match action {
            0 => assert_eq!(
                load(task, &mut cpu()).expect_err("wrong instance").cause,
                ExecutorError::WrongBackend
            ),
            1 => {
                task.cancel().expect("cancel");
                assert!(load(task, &mut backend).is_err());
            }
            2 => drop(task),
            _ => {
                backend.advance_generation().expect("generation");
                assert_eq!(
                    load(task, &mut backend)
                        .expect_err("stale generation")
                        .cause,
                    ExecutorError::StaleBuffer
                );
            }
        }
        assert_eq!(backend.resource_report().resident_weight_bytes, 0);
    }
}

#[test]
fn malformed_metadata_and_ranges_fail_without_unbounded_allocation() {
    let mut file = File {
        metadata: vec![],
        tensors: vec![Entry::dense("a", "", &[1]), Entry::dense("b", "", &[1])],
    };
    let original = file.binary();
    // Each one-byte name and rank-one tensor descriptor occupies exactly 33 bytes.
    for (at, replacement) in [
        (0, b"FUGG".to_vec()),
        (4, 2_u32.to_le_bytes().to_vec()),
        (8, u64::MAX.to_le_bytes().to_vec()),
        (16, u64::MAX.to_le_bytes().to_vec()),
        (24, u64::MAX.to_le_bytes().to_vec()),
        (32, vec![0xff]),
        (65, vec![b'a']),
        (33, 5_u32.to_le_bytes().to_vec()),
        (37, u64::MAX.to_le_bytes().to_vec()),
        (45, 11_u32.to_le_bytes().to_vec()),
        (82, 0_u64.to_le_bytes().to_vec()),
        (82, 33_u64.to_le_bytes().to_vec()),
        (82, (u64::MAX - 31).to_le_bytes().to_vec()),
    ] {
        let mut bytes = original.clone();
        bytes[at..at + replacement.len()].copy_from_slice(&replacement);
        assert!(Gguf::parse(&bytes, limits()).is_err(), "offset {at}");
    }
    assert!(Gguf::parse(&original[..original.len() - 1], limits()).is_err());
    for value in [json!(0), json!(3), json!("32")] {
        file.meta("general.alignment", value);
        assert!(Gguf::parse(&file.binary(), limits()).is_err());
        file.metadata.clear();
    }
    file.meta("x", json!([1, 2]));
    let array = file.binary();
    for (at, value) in [
        (33, 99_u32.to_le_bytes().to_vec()),
        (37, 9_u32.to_le_bytes().to_vec()),
        (41, u64::MAX.to_le_bytes().to_vec()),
    ] {
        let mut bytes = array.clone();
        bytes[at..at + value.len()].copy_from_slice(&value);
        assert!(Gguf::parse(&bytes, limits()).is_err());
    }
    file.meta("x", json!(2));
    assert!(Gguf::parse(&file.binary(), limits()).is_err());
    file.metadata.clear();
    let mut invalid = Entry::q8("invalid", 32);
    invalid.shape = vec![2, 16];
    file.tensors.push(invalid);
    assert!(Gguf::parse(&file.binary(), limits()).is_err());
}

#[test]
fn typed_scalars_and_skipped_tokenizer_arrays_keep_metadata_scoped() {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3_u32.to_le_bytes());
    bytes.extend(0_u64.to_le_bytes());
    bytes.extend(9_u64.to_le_bytes());
    for (name, kind, raw) in [
        ("codec.level", 1_u32, (-2_i8).to_le_bytes().to_vec()),
        ("codec.a", 2, 256_u16.to_le_bytes().to_vec()),
        ("codec.b", 3, (-3_i16).to_le_bytes().to_vec()),
        ("codec.c", 5, (-4_i32).to_le_bytes().to_vec()),
        ("codec.d", 11, (-5_i64).to_le_bytes().to_vec()),
        ("codec.e", 6, 0.25_f32.to_le_bytes().to_vec()),
        ("general.alignment", 4, 64_u32.to_le_bytes().to_vec()),
    ] {
        put_str(&mut bytes, name);
        bytes.extend(kind.to_le_bytes());
        bytes.extend(raw);
    }
    for key in [
        "tokenizer.ggml.tokens",
        "codec.sequence.tokenizer.ggml.tokens",
    ] {
        put_str(&mut bytes, key);
        bytes.extend(9_u32.to_le_bytes());
        bytes.extend(8_u32.to_le_bytes());
        bytes.extend(512_u64.to_le_bytes());
        for _ in 0..512 {
            put_str(&mut bytes, "ab");
        }
    }
    bytes.resize(bytes.len().next_multiple_of(64), 0);
    let budget = LoaderLimits {
        max_retained_host_bytes: bytes.len() as u64,
        ..limits()
    };
    let index = Gguf::parse(&bytes, budget).expect("skipped tokens");
    assert_eq!(
        index.component_json("codec.").expect("typed scalars"),
        json!({"level":-2,"a":256,"b":-3,"c":-4,"d":-5,"e":0.25})
    );
    assert!(
        index
            .component_json("")
            .expect("root")
            .get("tokenizer")
            .is_none()
    );
}

#[test]
fn bounded_headers_sources_and_decoded_staging_are_checked_before_upload() {
    let file = model();
    let bytes = file.binary();
    for bound in [
        LoaderLimits {
            max_header_bytes: 128,
            ..limits()
        },
        LoaderLimits {
            max_tensor_name_bytes: 5,
            ..limits()
        },
        LoaderLimits {
            max_source_tensor_bytes: 64,
            ..limits()
        },
        LoaderLimits {
            max_asset_bytes: 128,
            ..limits()
        },
        LoaderLimits {
            max_tensors: 2,
            ..limits()
        },
    ] {
        assert!(matches!(
            Gguf::parse(&bytes, bound),
            Err(ExecutorError::ResourceLimit(_))
        ));
    }
    let bound = LoaderLimits {
        max_retained_host_bytes: 1200,
        ..limits()
    };
    let attempt = Gguf::parse(&bytes, bound).and_then(|gguf| {
        let plan = ModelWeightPlan::from_config(gguf.sequence_config("")?)?;
        GgufLoadTask::<CpuBackend>::begin(
            gguf,
            bytes.into(),
            plan.generic_plan().clone(),
            GgufOptions::default(),
        )
    });
    assert!(matches!(attempt, Err(ExecutorError::ResourceLimit(_))));
}
