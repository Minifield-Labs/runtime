use super::{Fixture, gguf_data};
use crate::session::{
    BundleSource, GenerateParams, InputChunk, OutputChunk, OutputKind, Sampling, Session,
    SessionLimits, SessionStep, fixtures::load,
};
use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{CompletionPoll, ExecutorError};
use serde_json::json;

fn merged() -> Fixture {
    let mut f = Fixture::root();
    f.learned_audio();
    f.predictor();
    f.codec(true);
    for (key, value) in [
        ("use_cache", json!(true)),
        ("attention.sliding", json!(true)),
        ("attention.sliding_window", json!(3)),
    ] {
        f.kv.insert(format!("arbitrary.audio.sequence.{key}"), value);
    }
    f.gguf_tensors.retain(|name, _| !name.starts_with("a.gen."));
    for (name, (dims, _)) in &f.expected {
        if (name.starts_with("predictor.") || name.starts_with("codec."))
            && !name.contains(".sequence.")
        {
            f.gguf_tensors.insert(name.clone(), dims.clone());
        }
    }
    f
}

fn companion(flat: bool) -> Fixture {
    let mut f = Fixture::root();
    f.gguf_tensors.clear();
    f.learned_audio();
    f.predictor();
    f.codec(true);
    f.kv.clear();
    for (key, value) in [
        ("has_audio_encoder", json!(true)),
        ("has_gen_audio_encoder", json!(true)),
        ("audio.num_mel_bins", json!(17)),
        ("audio.window_size", json!(3)),
        ("audio.embedding_length", json!(8)),
        ("gen.audio.embedding_length", json!(6)),
    ] {
        f.kv.insert(format!("clip.{key}"), value);
    }
    for scope in ["audio", "gen.audio"] {
        for (key, value) in [
            ("attention.head_count", json!(1)),
            ("attention.head_count_kv", json!(1)),
            ("attention.layer_norm_epsilon", json!(1e-5)),
            ("feed_forward_length", json!(8)),
            ("block_count", json!(1)),
            ("projection_dim", json!(4)),
        ] {
            f.kv.insert(format!("clip.{scope}.{key}"), value);
        }
    }
    for (mut name, mut dims) in std::mem::take(&mut f.gguf_tensors) {
        for (canonical, physical) in [
            ("audio.sequence.output_norm", "a.post_ln"),
            ("audio.sequence.", "a."),
            ("predictor.sequence.", "a.gen.code."),
            ("codec.sequence.", "a.gen.wav.tfm."),
            ("audio.downsampler.conv_in", "a.conv1d.0"),
            ("audio.downsampler.conv_mid", "a.conv1d.2"),
            ("audio.downsampler.lin_mid", "a.conv1d.3"),
            ("audio.downsampler.conv_end", "a.conv1d.5"),
            ("audio.downsampler.lin_end", "a.conv1d.6"),
            ("audio.downsampler.lin_out", "a.pre_encode.out"),
            ("audio.projector.norm", "mm.a.mlp.0"),
            ("audio.projector.linear1", "mm.a.mlp.1"),
            ("audio.projector.linear2", "mm.a.mlp.3"),
        ] {
            if let Some(local) = name.strip_prefix(canonical) {
                name = format!("{physical}{local}");
                break;
            }
        }
        if name.starts_with("a.conv1d.") && dims.len() < 3 {
            dims.extend([1, 1]);
        } else if name == "a.gen.code.mask_embd" {
            dims = vec![6];
        } else if flat && name == "a.gen.code.out_embd.weight" {
            dims = vec![10, 4];
        }
        f.gguf_tensors.insert(name, dims);
    }
    f
}

fn config() -> Vec<u8> {
    serde_json::to_vec(&json!({
        "audio":{"sequence":{"rope":{"freq_base":10000.0},"use_cache":true},"projector":{"norm_eps":1e-5}},
        "predictor":{"sequence":{"rope":{"freq_base":10000.0}},"eos_code":4,"reveal_schedule":[1,1]},
        "codec":{"sequence":{"rope":{"freq_base":10000.0},"norm_eps":1e-5},
                 "frame_stack":3,"n_fft":9,"hop_length":2,"sample_rate":8000,"spectrum":"polar"}
    })).expect("media config")
}

// Route one mel channel to both book heads. Give each a distinct winner,
// expose both feedback coordinates as logits and decode one selected code
// into the DC log-magnitude. All other weights, including biases, are zero.
fn data(f: &Fixture) -> Vec<u8> {
    gguf_data(f, |name, bytes| {
        let mut one = |index: usize| bytes[index * 4..][..4].copy_from_slice(&1_f32.to_le_bytes());
        match name {
            "token_embd.weight" => {
                one(0);
                one(5);
            }
            "audio.downsampler.conv_in.weight"
            | "audio.downsampler.conv_mid.weight"
            | "audio.downsampler.conv_end.weight"
            | "a.conv1d.0.weight"
            | "a.conv1d.2.weight"
            | "a.conv1d.5.weight"
            | "predictor.out_embds.0.weight" => one(4),
            "audio.downsampler.lin_mid.weight"
            | "audio.downsampler.lin_end.weight"
            | "audio.downsampler.lin_out.weight"
            | "audio.sequence.output_norm.weight"
            | "audio.projector.norm.weight"
            | "audio.projector.linear1.weight"
            | "audio.projector.linear2.weight"
            | "a.conv1d.3.weight"
            | "a.conv1d.6.weight"
            | "a.pre_encode.out.weight"
            | "a.post_ln.weight"
            | "mm.a.mlp.0.weight"
            | "mm.a.mlp.1.weight"
            | "mm.a.mlp.3.weight"
            | "codec.quant_proj.weight"
            | "codec.input_proj.weight"
            | "codec.sequence.output_norm.weight"
            | "codec.output_proj.weight"
            | "a.gen.wav.quant.first.out_proj.weight"
            | "a.gen.wav.tfm.in_proj.weight"
            | "a.gen.wav.tfm.output_norm.weight"
            | "a.gen.wav.tfm.out_proj.weight" => one(0),
            "codec.codebook.weight" | "a.gen.wav.quant.first.codebook.weight" => one(2),
            "predictor.proj_in.weight" | "a.gen.code.proj_in.weight" => {
                one(0);
                one(24);
            }
            "a.gen.code.embd.weight" => {
                one(6);
                one(42);
            }
            "predictor.codebook_embds.0.weight" => one(6),
            "predictor.codebook_embds.1.weight" => one(12),
            "a.gen.code.out_embd.weight" => {
                one(4);
                one(29);
            }
            "predictor.out_embds.1.weight" => one(9),
            "a.gen.code.head_norm.weight"
            | "predictor.head_norm.weight"
            | "output_norm.weight"
            | "predictor.sequence.output_norm.weight"
            | "a.gen.code.output_norm.weight" => {
                for word in bytes.chunks_exact_mut(4) {
                    word.copy_from_slice(&1_f32.to_le_bytes());
                }
            }
            _ => {}
        }
    })
}

fn pair(media: &Fixture, config: Option<Vec<u8>>) -> BundleSource {
    BundleSource::GgufPair {
        bytes: data(&Fixture::root()),
        companion: data(media),
        config,
        repack_int8: false,
    }
}

fn step(s: &mut Session<CpuBackend>) -> SessionStep {
    for _ in 0..10_000 {
        if let CompletionPoll::Ready(result) = s.poll() {
            return result.expect("session step");
        }
    }
    panic!("session stalled")
}

fn run(source: BundleSource) -> Vec<OutputChunk> {
    let model = load(source).expect("load media graph");
    let mut session = model.open(SessionLimits { max_tokens: 16 }).expect("open");
    session
        .prefill(InputChunk::Mel(vec![vec![0.5; 17]; 9]))
        .expect("mel");
    assert_eq!(step(&mut session), SessionStep::Prefilled);
    let mut chunks = Vec::new();
    for output in [OutputKind::Codes, OutputKind::Logits, OutputKind::Pcm] {
        let advance = output != OutputKind::Logits;
        session
            .generate(GenerateParams {
                output,
                advance,
                max_steps: Some(1),
                sampling: Sampling::default(),
                finish: output == OutputKind::Pcm,
            })
            .expect("generate");
        loop {
            let SessionStep::Generated { chunk, done } = step(&mut session) else {
                panic!("expected output")
            };
            chunks.extend(chunk);
            if done {
                break;
            }
        }
    }
    chunks
}

#[test]
fn split_media_matches_canonical_merged_generation_and_waveform() {
    let reference = run(BundleSource::Gguf {
        bytes: data(&merged()),
        repack_int8: false,
    });
    assert_eq!(reference[0], OutputChunk::Codes(vec![1, 2]));
    assert!(matches!(&reference[1], OutputChunk::Logits(rows) if rows[0] > 0.0 && rows[1] > 0.0));
    let mut samples = Vec::new();
    for chunk in &reference[2..] {
        let OutputChunk::Pcm {
            sample_rate: 8000,
            pcm,
        } = chunk
        else {
            panic!("expected PCM")
        };
        samples.extend_from_slice(pcm);
    }
    assert_eq!(samples.len(), 6);
    assert!(samples.iter().any(|&sample| sample != 0));
    for flat in [false, true] {
        assert_eq!(run(pair(&companion(flat), Some(config()))), reference);
    }
}

#[test]
fn paired_geometry_is_exact_even_for_equal_element_counts() {
    for (name, dims) in [
        ("a.conv1d.0.bias", vec![1, 2, 1]),
        ("a.conv1d.3.weight", vec![2, 1, 2, 1]),
        ("a.pre_encode.out.weight", vec![6, 8]),
        ("mm.a.mlp.1.weight", vec![8, 3]),
        ("a.gen.code.mask_embd", vec![6, 1]),
        ("a.gen.code.out_embd.weight", vec![4, 10]),
        ("a.gen.code.out_embd.weight", vec![5, 2, 4]),
        ("a.gen.wav.quant.first.out_proj.weight", vec![4, 3]),
        ("a.gen.wav.tfm.out_proj.weight", vec![6, 10]),
    ] {
        let mut f = companion(true);
        f.gguf_tensors.insert(name.into(), dims);
        assert!(
            matches!(
                load(pair(&f, Some(config()))),
                Err(ExecutorError::InvalidShape(_))
            ),
            "{name}"
        );
    }
}

#[test]
fn missing_semantics_conflicts_and_non_media_overrides_fail_admission() {
    let f = companion(true);
    assert!(load(pair(&f, None)).is_err());
    for (key, value) in [
        ("clip.has_audio_encoder", json!(false)),
        ("clip.has_gen_audio_encoder", json!(false)),
        ("audio.sequence.attention.sliding", json!(false)),
        (
            "audio.sequence.attention.sliding_window_pattern",
            json!([0]),
        ),
    ] {
        let mut f = companion(true);
        f.kv.insert(key.into(), value);
        assert!(load(pair(&f, Some(config()))).is_err(), "{key}");
    }
    let mut supplemental: serde_json::Value = serde_json::from_slice(&config()).expect("settings");
    supplemental["audio"]["sequence"]["norm_eps"] = json!(1e-5);
    assert!(
        load(pair(
            &f,
            Some(serde_json::to_vec(&supplemental).expect("overlap"))
        ))
        .is_err()
    );
    for key in [
        "clip.audio.projection_dim",
        "clip.gen.audio.projection_dim",
        "clip.audio.embedding_length",
        "clip.gen.audio.attention.head_count",
        "codec.sample_rate",
        "predictor.vocab_size",
        "audio.downsampler.stem_channels",
    ] {
        let mut f = companion(true);
        f.kv.insert(key.into(), json!(11));
        assert!(load(pair(&f, Some(config()))).is_err(), "{key}");
    }
    let mut media = Fixture::root();
    media.kv.clear();
    media.gguf_tensors.clear();
    media.codec(false);
    assert!(load(pair(&media, None)).is_ok());
    assert!(matches!(
        load(pair(&media, Some(vec![b' '; (1 << 20) + 1]))),
        Err(ExecutorError::ResourceLimit(_))
    ));
    for invalid in [
        r#"{"codec":{"sample_rate":8000}}"#,
        r#"{"audio":{"mel_bins":3,"mel_bins":4}}"#,
        r#"{"embedding_length":4}"#,
        r#"{"codec":{"unknown":1}}"#,
    ] {
        assert!(load(pair(&media, Some(invalid.as_bytes().to_vec()))).is_err());
    }
}
