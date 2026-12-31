#![allow(clippy::expect_used)]

use std::{collections::BTreeMap, rc::Rc};

use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{ByteRange, Shape};
use serde_json::json;

use super::*;
use crate::{
    ParsedTensor,
    loaders::gguf::GgufLoadTask,
    session::{BundleLoadTask, fixtures},
};

mod companion;
mod synthesis;

const LIMITS: LoaderLimits = LoaderLimits {
    max_asset_bytes: 1 << 20,
    max_header_bytes: 1 << 16,
    max_source_tensor_bytes: 1 << 16,
    max_retained_host_bytes: 1 << 20,
    max_tensor_name_bytes: 256,
    max_tensors: 256,
    max_rank: 4,
};

type Inventory = BTreeMap<String, (Vec<u64>, StorageDType)>;

#[test]
fn block_attention_requires_explicit_equations_and_dense_inventory() {
    let fields = json!({
        "hidden_size":5, "intermediate_size":7, "num_hidden_layers":1,
        "layer_types":["full_attention"], "num_attention_heads":2,
        "num_key_value_heads":1, "head_dim":3, "norm_eps":1e-5,
        "attention_visibility":"append", "position_embedding":"absolute",
        "normalization":"layer_norm", "feed_forward_activation":"gelu",
        "attention_bias":["q","v","out"], "feed_forward_bias":true,
        "use_cache":true, "qk_norm":false
    });
    let object = fields.as_object().expect("sequence");
    let dense_dtypes = HashMap::new();
    let planner = |format| {
        Planner::new(
            Source::Safe {
                inventory: HashMap::new(),
                dense_dtypes: &dense_dtypes,
            },
            format,
            HashMap::new(),
            LIMITS,
        )
    };
    let dense = planner(WeightFormat::Dense);
    let prefix = "audio.sequence.";
    let plan = dense.nested(object, prefix).expect("absolute positions");
    for (name, width) in [("q_proj", 6), ("v_proj", 3), ("out_proj", 5)] {
        let bias = format!("{prefix}model.layers.0.self_attn.{name}.bias");
        let item = plan
            .generic_plan()
            .requirements
            .iter()
            .find(|item| item.tensor_name == bias)
            .expect("projection bias");
        assert_eq!(item.source_shape, Shape::new(&[width]).expect("vector"));
    }
    assert!(plan.config().validate().is_err());
    let mut rotary = object.clone();
    rotary.insert("head_dim".into(), json!(2));
    rotary.insert("rope_theta".into(), json!(10000));
    assert!(parse_sequence_object(&rotary).is_err());
    let mut incompatible = plan.config().clone();
    incompatible.rope_dim = 2;
    assert!(
        ModelWeightPlan::build(
            incompatible,
            prefix,
            WeightFormat::Dense,
            &HashMap::new(),
            true,
            Branches::Append,
        )
        .is_err()
    );
    assert!(
        planner(WeightFormat::MixedV1)
            .nested(object, prefix)
            .is_err()
    );
    assert!(dense.nested(object, "codec.sequence.").is_err());
    for (field, bad) in [
        ("rope_theta", json!(10000)),
        ("sliding_rope_dim", json!(0)),
        ("attention_gate", json!(true)),
        ("use_cache", json!(false)),
        ("attention_bias", json!(["q", "q", "out"])),
        ("feed_forward_bias", json!(false)),
        ("norm_style", json!("sandwich_norm")),
        ("dtype", json!("bf16")),
    ] {
        let mut invalid = object.clone();
        invalid.insert(field.into(), bad);
        assert!(dense.nested(&invalid, prefix).is_err(), "{field}");
    }
    for field in [
        "position_embedding",
        "normalization",
        "qk_norm",
        "use_cache",
    ] {
        let mut missing = object.clone();
        missing.remove(field);
        assert!(dense.nested(&missing, prefix).is_err(), "{field}");
    }
}

#[test]
fn streamed_encoder_binds_exact_shapes_and_requires_the_whole_inventory() {
    let fixture = fixtures::Fixture::text().streamed();
    let position = "audio.position.weight";
    let mut options = fixtures::options();
    options.loader.max_source_tensor_bytes = fixture.tensors[position].1.len() as u64 * 4;
    let start =
        |options| BundleLoadTask::new(fixtures::backend(), fixture.clone().source(), options);
    fixtures::finish_load(start(options).expect("exact position budget")).expect("complete graph");
    options.loader.max_source_tensor_bytes -= 1;
    assert!(matches!(
        start(options),
        Err(ExecutorError::ResourceLimit(_))
    ));

    let mut invalid = fixture.clone();
    let (shape, data) = invalid.tensors.get_mut(position).expect("position table");
    *shape = vec![data.len()];
    assert!(matches!(
        fixtures::load(invalid.source()),
        Err(ExecutorError::InvalidShape(_))
    ));
    let mut invalid = fixture.clone();
    invalid.config["streamed_encoder"]["temporal_stem"][1]["output_size"] = json!(3);
    assert!(matches!(
        fixtures::load(invalid.source()),
        Err(ExecutorError::InvalidShape(_))
    ));
    for name in [
        position,
        "audio.temporal_stem.0.bias",
        "audio.projector.linear2.bias",
    ] {
        let mut invalid = fixture.clone();
        invalid.tensors.remove(name);
        assert!(matches!(
            fixtures::load(invalid.source()),
            Err(ExecutorError::MissingRequiredTensor)
        ));
    }
    let mut extra = fixture;
    extra.tensors.insert(
        "audio.projector.norm.weight".into(),
        (vec![4], vec![1.0; 4]),
    );
    assert!(matches!(
        fixtures::load(extra.source()),
        Err(ExecutorError::UnexpectedTensor)
    ));
}

#[test]
fn streamed_encoder_rejects_conflicting_selectors_and_partial_loaders() {
    let fixture = fixtures::Fixture::text().streamed();
    for (path, value) in [
        ("/mean_pool", json!(0)),
        ("/input_size", json!(u32::MAX)),
        ("/temporal_stem/0/activation", json!("relu")),
        ("/temporal_stem/1/stride", json!(0)),
        ("/projector/normalization", json!("layer_norm")),
        ("/sequence/attention_visibility", json!("causal")),
    ] {
        let mut invalid = fixture.clone();
        *invalid.config["streamed_encoder"]
            .pointer_mut(path)
            .expect("field") = value;
        assert!(fixtures::load(invalid.source()).is_err(), "{path}");
    }
    let mut invalid = fixture.clone();
    invalid.config["streamed_encoder"]["projector"]["norm_eps"] = json!(1e-5);
    assert!(fixtures::load(invalid.source()).is_err());
    assert!(fixtures::load(fixture.clone().direct().source()).is_err());

    // Even when only root weights are present, never publish a text-only graph.
    let mut root = Fixture::root();
    root.config["streamed_encoder"] = fixture.config["streamed_encoder"].clone();
    let bytes = root.config.to_string().into_bytes();
    assert!(crate::parse_sequence_config(&bytes).is_err());
    assert!(matches!(
        BundlePlan::placed_safetensors(
            &bytes,
            &root.parsed(),
            WeightFormat::Dense,
            HashMap::new(),
            &HashMap::new(),
            LIMITS,
        ),
        Err(ExecutorError::MissingRequiredTensor)
    ));
    let pointer = fixture.pointer().config.to_string();
    assert!(crate::parse_encoder_config(pointer.as_bytes()).is_err());
    root.kv
        .insert("arbitrary.streamed_encoder.input_size".into(), json!(2));
    assert!(matches!(
        root.gguf(false),
        Err(ExecutorError::Unsupported(_))
    ));
}

#[test]
fn mixed_root_keeps_dense_streamed_input_for_single_and_placed_loads() -> Result<()> {
    let mut fixture = fixtures::Fixture::text().streamed();
    fixture.config["num_hidden_layers"] = json!(2);
    fixture.config["layer_types"] = json!(["full_attention", "full_attention"]);
    fixture.config["tie_word_embeddings"] = json!(false);
    fixture.config["intermediate_size"] = json!(128);
    fixture.tensors.insert(
        "lm_head.weight".into(),
        fixture.tensors["model.embed_tokens.weight"].clone(),
    );
    for (name, shape) in [("w1", [128, 4]), ("w2", [4, 128]), ("w3", [128, 4])] {
        fixture.tensors.insert(
            format!("model.layers.0.feed_forward.{name}.weight"),
            (shape.to_vec(), vec![0.; shape.iter().product()]),
        );
    }
    let second: Vec<_> = fixture
        .tensors
        .iter()
        .filter_map(|(name, tensor)| {
            let role = name.strip_prefix("model.layers.0.")?;
            Some((format!("model.layers.1.{role}"), tensor.clone()))
        })
        .collect();
    fixture.tensors.extend(second);
    let packed = "model.layers.1.feed_forward.w2.weight";
    let crate::session::BundleSource::Safetensors { config, weights } =
        fixture.safe(&[(packed, "int8-v1")])
    else {
        unreachable!()
    };
    let limits = fixtures::options().loader;
    let stored = crate::loaders::safetensors::inspect(config.len(), &weights, limits)?;
    let admit = |overrides| {
        BundlePlan::placed_safetensors(
            &config,
            &stored.header.parsed,
            stored.format,
            overrides,
            &stored.dense_dtypes,
            limits,
        )
    };
    for (name, format) in [
        ("audio.projector.linear1.weight", WeightFormat::Int8V1),
        ("audio.unclaimed.weight", WeightFormat::Dense),
    ] {
        let mut overrides = stored.quantization.clone();
        overrides.insert(name.into(), format);
        assert!(admit(overrides).is_err());
    }
    let (bundle, merged) = admit(stored.quantization)?;
    let (root, ends) = bundle.split_placed()?;
    let [entry, exit] = ends.routes(&root.stages(1)?)?;
    let mut expected: HashSet<_> = merged.requirements.iter().map(|r| &r.tensor_name).collect();
    for (lane, plan) in [entry, exit].iter().enumerate() {
        for item in &plan.requirements {
            assert!(expected.remove(&item.tensor_name));
            if item.tensor_name.starts_with("audio.") {
                assert_eq!(lane, 0);
                assert_eq!(item.storage_dtype, StorageDType::F32);
            } else if item.tensor_name.starts_with(packed) {
                assert_eq!(lane, 1);
            }
        }
    }
    assert!(expected.is_empty());
    let single = fixtures::load(crate::session::BundleSource::Safetensors { config, weights })?;
    assert!(single.capabilities().inputs.contains(&"mel_block"));
    Ok(())
}

// Express both physical layouts independently of the sequence and media planners.
struct Fixture {
    config: Value,
    kv: BTreeMap<String, Value>,
    expected: Inventory,
    gguf_tensors: BTreeMap<String, Vec<u64>>,
}

impl Fixture {
    fn root() -> Self {
        let mut fixture = Self {
            config: Value::Null,
            kv: BTreeMap::new(),
            expected: Inventory::new(),
            gguf_tensors: BTreeMap::new(),
        };
        fixture.sequence("", 4, 7);
        fixture
    }

    fn sequence(&mut self, prefix: &str, width: u64, vocab: u64) {
        let config = json!({
            "hidden_size":width, "vocab_size":vocab, "tie_word_embeddings":vocab!=0,
            "num_attention_heads":1, "num_key_value_heads":1, "num_hidden_layers":1,
            "intermediate_size":8, "block_auto_adjust_ff_dim":false, "dtype":"float32",
            "layer_types":["full_attention"], "rope_theta":10000.0, "norm_eps":0.00001,
            "max_position_embeddings":32
        });
        if let Some(component) = prefix.strip_suffix(".sequence.") {
            self.config[component]["sequence"] = config;
        } else {
            self.config = config;
            self.tensor(
                "model.embed_tokens.weight",
                "token_embd.weight",
                &[vocab, width],
            );
        }
        for (key, value) in [
            ("embedding_length", json!(width)),
            ("block_count", json!(1)),
            ("context_length", json!(32)),
            ("feed_forward_length", json!(8)),
            ("attention.head_count", json!(1)),
            ("attention.head_count_kv", json!(1)),
            ("attention.layer_norm_rms_epsilon", json!(1e-5)),
            ("rope.freq_base", json!(10000.0)),
            ("rope.dimension_count", json!(width)),
            ("vocab_size", json!(vocab)),
        ] {
            self.kv.insert(format!("arbitrary.{prefix}{key}"), value);
        }
        self.tensor(
            &format!("{prefix}model.embedding_norm.weight"),
            &format!("{prefix}output_norm.weight"),
            &[width],
        );
        for (hf, gguf, shape) in [
            ("operator_norm", "attn_norm", vec![width]),
            ("ffn_norm", "ffn_norm", vec![width]),
            ("self_attn.q_layernorm", "attn_q_norm", vec![width]),
            ("self_attn.k_layernorm", "attn_k_norm", vec![width]),
            ("self_attn.q_proj", "attn_q", vec![width, width]),
            ("self_attn.k_proj", "attn_k", vec![width, width]),
            ("self_attn.v_proj", "attn_v", vec![width, width]),
            ("self_attn.out_proj", "attn_output", vec![width, width]),
            ("feed_forward.w1", "ffn_gate", vec![8, width]),
            ("feed_forward.w2", "ffn_down", vec![width, 8]),
            ("feed_forward.w3", "ffn_up", vec![8, width]),
        ] {
            self.tensor(
                &format!("{prefix}model.layers.0.{hf}.weight"),
                &format!("{prefix}blk.0.{gguf}.weight"),
                &shape,
            );
        }
    }

    fn tensor(&mut self, hf: &str, gguf: &str, dims: &[u64]) {
        self.expected
            .insert(hf.into(), (dims.to_vec(), StorageDType::F32));
        self.gguf_tensors.insert(gguf.into(), dims.to_vec());
    }

    fn component(&mut self, name: &str, values: Value) {
        for (key, value) in values.as_object().expect("component") {
            if let Some(nested) = value.as_object() {
                for (field, scalar) in nested {
                    self.kv
                        .insert(format!("arbitrary.{name}.{key}.{field}"), scalar.clone());
                }
            } else {
                self.kv
                    .insert(format!("arbitrary.{name}.{key}"), value.clone());
            }
        }
        self.config[name] = values;
    }

    fn learned_audio(&mut self) {
        self.component(
            "audio",
            json!({"mel_bins":17, "downsampler":{"stem_channels":2,"output_size":8},
            "projector":{"hidden_size":3,"norm_eps":0.00001}}),
        );
        self.sequence("audio.sequence.", 8, 0);
        self.config["audio"]["sequence"]["use_cache"] = json!(false);
        self.kv
            .insert("arbitrary.audio.sequence.use_cache".into(), json!(false));
        for (name, shape) in [
            ("downsampler.conv_in", vec![2, 1, 3, 3]),
            ("downsampler.conv_mid", vec![2, 1, 3, 3]),
            ("downsampler.conv_end", vec![2, 1, 3, 3]),
            ("downsampler.lin_mid", vec![2, 2]),
            ("downsampler.lin_end", vec![2, 2]),
            ("downsampler.lin_out", vec![8, 6]),
            ("projector.norm", vec![8]),
            ("projector.linear1", vec![3, 8]),
            ("projector.linear2", vec![4, 3]),
        ] {
            let weight = format!("audio.{name}.weight");
            let bias = format!("audio.{name}.bias");
            self.tensor(&weight, &weight, &shape);
            self.tensor(&bias, &bias, &[shape[0]]);
        }
    }

    fn predictor(&mut self) {
        self.component(
            "predictor",
            json!({"codebook_count":2,"vocab_size":5,"eos_code":4,"reveal_schedule":[1,1]}),
        );
        self.sequence("predictor.sequence.", 6, 0);
        for (canonical, source, shape) in [
            ("proj_in.weight", "proj_in.weight", vec![12, 4]),
            ("proj_in.bias", "proj_in.bias", vec![12]),
            ("mask_embd.weight", "mask_embd", vec![1, 6]),
            ("head_norm.weight", "head_norm.weight", vec![2, 6]),
        ] {
            self.tensor(
                &format!("predictor.{canonical}"),
                &format!("a.gen.code.{source}"),
                &shape,
            );
        }
        for book in 0..2 {
            self.expected.insert(
                format!("predictor.codebook_embds.{book}.weight"),
                (vec![5, 6], StorageDType::F32),
            );
            self.expected.insert(
                format!("predictor.out_embds.{book}.weight"),
                (vec![5, 4], StorageDType::F32),
            );
        }
        self.gguf_tensors
            .insert("a.gen.code.embd.weight".into(), vec![2, 5, 6]);
        self.gguf_tensors
            .insert("a.gen.code.out_embd.weight".into(), vec![2, 5, 4]);
    }

    fn codec(&mut self, separate: bool) {
        let mut codec = json!({"codebook_count":2,"codebook_size":4,"fsq_dim":2,"frame_stack":3,
            "n_fft":9,"hop_length":2,"sample_rate":8000});
        let (width, input) = if separate {
            codec["projection_size"] = json!(3);
            codec["spectrum"] = json!("polar");
            self.tensor(
                "codec.codebook.weight",
                "a.gen.wav.quant.first.codebook.weight",
                &[4, 2],
            );
            self.tensor(
                "codec.quant_proj.weight",
                "a.gen.wav.quant.first.out_proj.weight",
                &[3, 4],
            );
            self.tensor(
                "codec.quant_proj.bias",
                "a.gen.wav.quant.first.out_proj.bias",
                &[3],
            );
            self.tensor("codec.input_proj.bias", "a.gen.wav.tfm.in_proj.bias", &[6]);
            self.tensor(
                "codec.output_proj.bias",
                "a.gen.wav.tfm.out_proj.bias",
                &[10],
            );
            (6, 3)
        } else {
            (4, 4)
        };
        self.component("codec", codec);
        if separate {
            self.sequence("codec.sequence.", width, 0);
        }
        self.tensor(
            "codec.input_proj.weight",
            "a.gen.wav.tfm.in_proj.weight",
            &[width, input],
        );
        self.tensor(
            "codec.output_proj.weight",
            "a.gen.wav.tfm.out_proj.weight",
            &[10, width],
        );
    }

    fn parsed(&self) -> ParsedAsset {
        let mut offset = 16;
        let tensors = self
            .expected
            .iter()
            .map(|(name, (dims, dtype))| {
                let len = dims.iter().product::<u64>() * dtype.byte_width();
                let bytes = ByteRange { offset, len };
                offset += len;
                ParsedTensor {
                    name: name.clone(),
                    storage_dtype: *dtype,
                    source_shape: Shape::new(dims).expect("shape"),
                    bytes,
                }
            })
            .collect();
        ParsedAsset {
            header_bytes: 8,
            payload_start: 16,
            asset_bytes: offset,
            metadata: BTreeMap::new(),
            tensors,
        }
    }

    fn safe(&self) -> Result<BundlePlan> {
        BundlePlan::safetensors(
            &serde_json::to_vec(&self.config).expect("config"),
            &self.parsed(),
            WeightFormat::Dense,
            HashMap::new(),
            LIMITS,
        )
    }

    fn gguf(&self, repack: bool) -> Result<BundlePlan> {
        let bytes = gguf_bytes(self);
        let mut index = Gguf::parse(&bytes, LIMITS)?;
        let options = GgufOptions {
            repack_int8: repack,
        };
        let plan = BundlePlan::gguf(&mut index, options, LIMITS, None)?;
        // The adapter also checks that the physical inventory is exhausted before upload.
        let _task =
            GgufLoadTask::<CpuBackend>::begin(index, Rc::from(bytes), plan.merged()?, options)?;
        Ok(plan)
    }
}

fn text(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
    bytes.extend_from_slice(value.as_bytes());
}

fn gguf_bytes(fixture: &Fixture) -> Vec<u8> {
    gguf_data(fixture, |_, _| {})
}

fn gguf_data(fixture: &Fixture, mut fill: impl FnMut(&str, &mut [u8])) -> Vec<u8> {
    let mut bytes = b"GGUF\x03\0\0\0".to_vec();
    bytes.extend_from_slice(&(fixture.gguf_tensors.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&(fixture.kv.len() as u64).to_le_bytes());
    for (key, value) in &fixture.kv {
        text(&mut bytes, key);
        match value {
            Value::String(string) => {
                bytes.extend_from_slice(&8_u32.to_le_bytes());
                text(&mut bytes, string);
            }
            Value::Array(items) => {
                bytes.extend_from_slice(&9_u32.to_le_bytes());
                bytes.extend_from_slice(&10_u32.to_le_bytes());
                bytes.extend_from_slice(&(items.len() as u64).to_le_bytes());
                for item in items {
                    bytes.extend_from_slice(&item.as_u64().expect("unsigned entry").to_le_bytes());
                }
            }
            Value::Bool(flag) => {
                bytes.extend_from_slice(&7_u32.to_le_bytes());
                bytes.push(u8::from(*flag));
            }
            Value::Number(number) if number.is_f64() => {
                bytes.extend_from_slice(&12_u32.to_le_bytes());
                bytes.extend_from_slice(&number.as_f64().expect("float").to_le_bytes());
            }
            _ => {
                bytes.extend_from_slice(&10_u32.to_le_bytes());
                bytes.extend_from_slice(&value.as_u64().expect("unsigned").to_le_bytes());
            }
        }
    }
    let mut offset = 0_u64;
    let mut extents = Vec::with_capacity(fixture.gguf_tensors.len());
    for (name, dims) in &fixture.gguf_tensors {
        text(&mut bytes, name);
        bytes.extend_from_slice(&u32::try_from(dims.len()).expect("rank").to_le_bytes());
        for dim in dims.iter().rev() {
            bytes.extend_from_slice(&dim.to_le_bytes());
        }
        let packed = name == "audio.projector.linear1.weight" && dims == &[3, 128];
        bytes.extend_from_slice(&(if packed { 8_u32 } else { 0 }).to_le_bytes());
        bytes.extend_from_slice(&offset.to_le_bytes());
        let elements = dims.iter().product::<u64>();
        let start = offset;
        offset += if packed {
            elements / 32 * 34
        } else {
            elements * 4
        };
        extents.push((name, start..offset));
        offset = offset.next_multiple_of(32);
    }
    let base = bytes.len().next_multiple_of(32);
    bytes.resize(base + usize::try_from(offset).expect("data size"), 0);
    for (name, range) in extents {
        let start = base + usize::try_from(range.start).expect("offset");
        let end = base + usize::try_from(range.end).expect("end");
        fill(name, &mut bytes[start..end]);
    }
    bytes
}

fn check_inventory(plan: &BundlePlan, expected: &Inventory, aliases: usize) {
    let merged = plan.merged().expect("merge");
    assert_eq!(merged.config_name, "sequence");
    assert_eq!(merged.requirements.len(), expected.len() + aliases);
    let mut actual = Inventory::new();
    for item in &merged.requirements {
        if let Some(tie) = &item.tied_to_role {
            assert_eq!(tie, "token_embedding");
            assert_eq!(item.tensor_name, "model.embed_tokens.weight");
            continue;
        }
        let shape = item.source_shape;
        let dims = shape.dims()[..usize::from(shape.rank())].to_vec();
        assert!(
            actual
                .insert(item.tensor_name.clone(), (dims, item.storage_dtype))
                .is_none()
        );
    }
    assert_eq!(&actual, expected);
}

#[test]
fn both_formats_resolve_scoped_components_and_exact_physical_inventories() {
    for case in 0..6 {
        let mut f = Fixture::root();
        if case != 0 {
            f.config["architecture"] = json!(format!("unrelated-{case}"));
            f.kv.insert(
                "general.architecture".into(),
                json!(format!("other-{case}")),
            );
        }
        match case {
            0 => f.component("audio", json!({"mel_bins":4})),
            1 => f.learned_audio(),
            2 => f.codec(false),
            3 => f.codec(true),
            4 => f.predictor(),
            _ => {
                f.learned_audio();
                f.predictor();
                f.codec(true);
            }
        }
        for plan in [f.safe().expect("SafeTensors"), f.gguf(false).expect("GGUF")] {
            check_inventory(&plan, &f.expected, 1);
            if let Some(audio) = plan.audio {
                assert_eq!(audio.causal, case == 0);
            }
            if let Some(codec) = plan.codec {
                if case == 2 {
                    assert_eq!(codec.levels, Some(vec![2, 2]));
                    assert_eq!(codec.spectrum, Spectrum::Cartesian);
                } else {
                    assert_eq!(codec.levels, None);
                    assert_eq!(codec.spectrum, Spectrum::Polar);
                }
            }
        }
    }
}

#[test]
fn tied_output_does_not_consume_another_physical_tensor_slot() {
    let f = Fixture::root();
    let limits = LoaderLimits {
        max_tensors: f.expected.len(),
        ..LIMITS
    };
    let config = serde_json::to_vec(&f.config).expect("config");
    let plan = BundlePlan::safetensors(
        &config,
        &f.parsed(),
        WeightFormat::Dense,
        HashMap::new(),
        limits,
    )
    .expect("exact physical budget");
    check_inventory(&plan, &f.expected, 1);
}

#[test]
fn continuous_root_needs_an_actual_consumer_and_towers_cannot_have_token_heads() {
    let mut f = Fixture::root();
    f.config["vocab_size"] = json!(0);
    f.config["tie_word_embeddings"] = json!(false);
    f.expected.remove("model.embed_tokens.weight");
    assert!(f.safe().is_err());
    f.predictor();
    check_inventory(&f.safe().expect("continuous to codes"), &f.expected, 0);
    f.config["predictor"]["sequence"]["vocab_size"] = json!(3);
    f.config["predictor"]["sequence"]["tie_word_embeddings"] = json!(true);
    f.tensor(
        "predictor.sequence.model.embed_tokens.weight",
        "predictor.sequence.token_embd.weight",
        &[3, 6],
    );
    assert!(f.safe().is_err());
}

#[test]
fn classifier_and_complete_pointer_replace_the_tied_output_projection() {
    let mut f = Fixture::root();
    f.tensor(
        "classification_head.weight",
        "classification_head.weight",
        &[3, 4],
    );
    for plan in [
        f.safe().expect("inferred classes"),
        f.gguf(false).expect("inferred classes"),
    ] {
        check_inventory(&plan, &f.expected, 0);
        let RootPlan::Sequence(root) = plan.root else {
            panic!("classifier")
        };
        assert_eq!(root.classes(), Some(3));
    }
    f.config["num_labels"] = json!(4);
    assert!(f.safe().is_err());

    let mut f = Fixture::root();
    f.component(
        "pointer_head",
        json!({"format":"minifield.joint-pointer/1","projection_dim":3}),
    );
    f.config["use_cache"] = json!(false);
    f.kv.insert("arbitrary.use_cache".into(), json!(false));
    for head in ["start_query", "start_key", "end_query", "end_key"] {
        let name = format!("pointer.{head}.weight");
        f.tensor(&name, &name, &[3, 4]);
    }
    for plan in [f.safe().expect("pointer"), f.gguf(false).expect("pointer")] {
        check_inventory(&plan, &f.expected, 0);
        assert!(matches!(plan.root, RootPlan::Pointer(_)));
    }
    f.config["use_cache"] = json!(true);
    assert!(f.safe().is_err());
    f.config["use_cache"] = json!(false);
    f.component("audio", json!({"mel_bins":4}));
    assert!(f.safe().is_err());
}

#[test]
fn mixed_media_and_repacked_q8_have_distinct_exact_code_and_scale_shapes() {
    let mut f = Fixture::root();
    f.component(
        "audio",
        json!({"mel_bins":128,"projector":{"hidden_size":3,"norm_eps":1e-5}}),
    );
    for (name, shape) in [
        ("norm", vec![128]),
        ("linear1", vec![3, 128]),
        ("linear2", vec![4, 3]),
    ] {
        let weight = format!("audio.projector.{name}.weight");
        let bias = format!("audio.projector.{name}.bias");
        f.tensor(&weight, &weight, &shape);
        f.tensor(&bias, &bias, &[shape[0]]);
    }
    check_inventory(&f.gguf(false).expect("dense Q8"), &f.expected, 1);
    let name = "audio.projector.linear1.weight";
    f.expected.remove(name);
    f.expected
        .insert(format!("{name}.codes"), (vec![3, 128], StorageDType::U8));
    f.expected
        .insert(format!("{name}.scales"), (vec![3, 1], StorageDType::F16));
    let repacked = f.gguf(true).expect("repack");
    check_inventory(&repacked, &f.expected, 1);
    assert_eq!(repacked.media.quant_by_role[name], WeightFormat::Int8V1);

    f.expected
        .insert(format!("{name}.codes"), (vec![3, 64], StorageDType::U8));
    f.expected.insert(
        "audio.projector.norm.bias".into(),
        (vec![128], StorageDType::BF16),
    );
    f.expected.insert(
        "audio.projector.linear2.weight".into(),
        (vec![4, 3], StorageDType::F16),
    );
    let config = serde_json::to_vec(&f.config).expect("config");
    let packed = |fixture: &Fixture| {
        BundlePlan::safetensors(
            &config,
            &fixture.parsed(),
            WeightFormat::MixedV1,
            HashMap::from([(name.into(), WeightFormat::Nf4V1)]),
            LIMITS,
        )
    };
    check_inventory(&packed(&f).expect("mixed"), &f.expected, 1);
    assert!(f.safe().is_err());
    f.expected
        .insert(format!("{name}.codes"), (vec![3, 64], StorageDType::F16));
    assert!(packed(&f).is_err());
    f.expected
        .insert(format!("{name}.codes"), (vec![3, 64], StorageDType::U8));
    f.expected
        .insert(format!("{name}.scales"), (vec![1, 3], StorageDType::F16));
    assert!(packed(&f).is_err());
}

#[test]
fn reject_duplicate_missing_extra_and_transposed_media_roles() {
    let mut f = Fixture::root();
    f.learned_audio();
    let mut duplicated = f.parsed();
    duplicated.tensors.push(duplicated.tensors[0].clone());
    let config = serde_json::to_vec(&f.config).expect("config");
    assert!(
        BundlePlan::safetensors(
            &config,
            &duplicated,
            WeightFormat::Dense,
            HashMap::new(),
            LIMITS
        )
        .is_err()
    );
    let name = "audio.downsampler.lin_out.weight";
    f.expected.remove(name);
    assert!(f.safe().is_err());
    f.expected
        .insert(name.into(), (vec![6, 8], StorageDType::F32));
    f.gguf_tensors.insert(name.into(), vec![6, 8]);
    assert!(f.safe().is_err());
    assert!(f.gguf(false).is_err());
    f.tensor(name, name, &[8, 6]);
    f.tensor("codec.input_proj.bias", "codec.input_proj.bias", &[4]);
    assert!(f.safe().is_err());
    assert!(f.gguf(false).is_err());
}

#[test]
fn reject_ambiguous_scopes_aliases_and_malformed_stack_partitions() {
    let mut f = Fixture::root();
    f.predictor();
    f.kv.insert("other.predictor.codebook_count".into(), json!(3));
    assert!(f.gguf(false).is_err());
    f.kv.remove("other.predictor.codebook_count");
    f.gguf_tensors
        .insert("predictor.proj_in.weight".into(), vec![12, 4]);
    assert!(f.gguf(false).is_err());
    f.gguf_tensors.remove("predictor.proj_in.weight");
    f.gguf_tensors
        .insert("predictor.codebook_embds.1.weight".into(), vec![5, 6]);
    assert!(f.gguf(false).is_err());
    f.gguf_tensors.remove("predictor.codebook_embds.1.weight");
    for bad in [vec![2, 6, 5], vec![10, 6], vec![3, 5, 6], vec![1, 5, 6]] {
        f.gguf_tensors.insert("a.gen.code.embd.weight".into(), bad);
        assert!(f.gguf(false).is_err());
    }
}

#[test]
fn reject_bad_widths_cache_modes_and_unbounded_materialization() {
    let mut f = Fixture::root();
    f.component("audio", json!({"mel_bins":6}));
    assert!(f.safe().is_err());
    f.learned_audio();
    for value in [json!(-1), json!(0), json!(1e-90), json!("1")] {
        f.config["audio"]["projector"]["norm_eps"] = value;
        assert!(f.safe().is_err());
    }
    f.config["audio"]["projector"]["norm_eps"] = json!(1e-5);
    f.config["audio"]["downsampler"]["output_size"] = json!(6);
    assert!(f.safe().is_err());
    let mut f = Fixture::root();
    f.predictor();
    for schedule in [
        json!([]),
        json!([1, 0, 1]),
        json!([1, -1, 2]),
        json!([1]),
        json!([3]),
        json!([1.0, 1]),
    ] {
        f.config["predictor"]["reveal_schedule"] = schedule;
        assert!(f.safe().is_err());
    }
    f.config["predictor"]["reveal_schedule"] = json!([2]);
    f.config["predictor"]["sequence"]["use_cache"] = json!(true);
    assert!(f.safe().is_err());
    f.config["predictor"]["sequence"]["use_cache"] = json!(false);
    f.config["predictor"]["sequence"]["max_position_embeddings"] = json!(1);
    assert!(f.safe().is_err());
    f.config["predictor"]["sequence"]["max_position_embeddings"] = json!(32);
    f.config["predictor"]["codebook_count"] = json!(u32::MAX);
    f.config["predictor"]["reveal_schedule"] = json!([u32::MAX]);
    assert!(matches!(f.safe(), Err(ExecutorError::ResourceLimit(_))));
}

#[test]
fn fsq_levels_context_eos_and_workspace_are_checked_before_publication() {
    let mut f = Fixture::root();
    f.codec(false);
    f.config["codec"]["codebook_size"] = json!(6);
    assert!(f.safe().is_err());
    for levels in [
        json!([2, 2]),
        json!([6]),
        json!([1, 6]),
        json!([2, -3]),
        json!([2, 3, 1]),
    ] {
        f.config["codec"]["levels"] = levels;
        assert!(f.safe().is_err());
    }
    f.config["codec"]["levels"] = json!([2, 3]);
    assert_eq!(
        f.safe().expect("non-uniform").codec.expect("codec").levels,
        Some(vec![2, 3])
    );
    for (field, bad) in [
        ("n_fft", 1),
        ("n_fft", u32::MAX),
        ("hop_length", 10),
        ("sample_rate", u32::MAX),
        ("frame_stack", 33),
        ("frame_stack", 0),
        ("fsq_dim", u32::MAX),
        ("codebook_count", u32::MAX),
    ] {
        let old = f.config["codec"][field].take();
        f.config["codec"][field] = json!(bad);
        assert!(f.safe().is_err(), "{field}={bad}");
        f.config["codec"][field] = old;
    }
    f.config["codec"]["n_fft"] = json!(100_000);
    assert!(matches!(f.safe(), Err(ExecutorError::ResourceLimit(_))));

    let mut f = Fixture::root();
    f.codec(true);
    f.predictor();
    f.config["codec"]["levels"] = json!([2, 2]);
    assert!(f.safe().is_err());
    f.config["codec"]
        .as_object_mut()
        .expect("codec")
        .remove("levels");
    f.config["codec"]["sequence"]["use_cache"] = json!(false);
    assert!(f.safe().is_err());
    f.config["codec"]["sequence"]["use_cache"] = json!(true);
    for eos in [json!(-1), json!(0), json!(3), json!(5)] {
        f.config["predictor"]["eos_code"] = eos;
        assert!(f.safe().is_err());
    }
}
