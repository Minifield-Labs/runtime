//! Socket-only inventories and an in-process PR 1 reference, independent of the host.

#[path = "decoder.rs"]
mod decoder;
#[path = "gguf.rs"]
mod gguf_writer;
#[path = "split.rs"]
mod split;

use crate::support::{Bundle, CONTEXT, Result, VOCAB, WIDTH};
use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{CompletionPoll, InferenceCompletion, ResourceLimits};
use minifield_executor_core::{
    KvOptions, LoaderLimits, SequenceExecutionOptions,
    session::{
        BundleLoadTask, BundleOptions, BundleSource, GenerateParams, InputChunk, OutputChunk,
        OutputKind, ResidentModel, Sampling, SessionLimits, SessionStep,
    },
};
use serde_json::json;
use std::{cell::RefCell, fs, io::Write, path::Path, rc::Rc};

impl Bundle {
    pub fn hybrid() -> Self {
        let mut bundle = Self::new(true, true);
        bundle.config["architecture"] = json!("unrelated:v7/alpha");
        bundle
    }

    pub fn classifier(learned: bool) -> Self {
        let mut bundle = Self::new(false, true);
        bundle.config["num_labels"] = json!(3);
        bundle.tensor("classification_head.weight", &[3, WIDTH]);
        if !learned {
            bundle.config["audio"] = json!({"mel_bins":WIDTH});
            return bundle;
        }
        let mut audio = bundle.tower("audio.sequence.", false, WIDTH);
        audio["use_cache"] = json!(false);
        bundle.config["model_type"] = json!("not a dispatch key");
        bundle.config["audio"] = json!({
            "mel_bins":3, "downsampler":{"stem_channels":4,"output_size":WIDTH},
            "sequence":audio, "projector":{"hidden_size":7,"norm_eps":1e-5}
        });
        for role in ["conv_in", "conv_mid", "conv_end"] {
            bundle.tensor(&format!("audio.downsampler.{role}.weight"), &[4, 1, 3, 3]);
            bundle.tensor(&format!("audio.downsampler.{role}.bias"), &[4]);
        }
        for role in ["lin_mid", "lin_end"] {
            bundle.linear(&format!("audio.downsampler.{role}"), 4, 4);
        }
        bundle.linear("audio.downsampler.lin_out", WIDTH, 4);
        bundle.tensor("audio.projector.norm.weight", &[WIDTH]);
        bundle.tensor("audio.projector.norm.bias", &[WIDTH]);
        bundle.linear("audio.projector.linear1", 7, WIDTH);
        bundle.linear("audio.projector.linear2", WIDTH, 7);
        bundle
    }

    pub fn pointer() -> Self {
        let mut bundle = Self::new(false, true);
        bundle.config["use_cache"] = json!(false);
        bundle.config["pointer_head"] =
            json!({"format":"minifield.joint-pointer/1","projection_dim":4});
        for role in ["start_query", "start_key", "end_query", "end_key"] {
            bundle.tensor(&format!("pointer.{role}.weight"), &[4, WIDTH]);
        }
        bundle
    }
}

/// Write a full-attention model under an arbitrary metadata scope, with no identity key.
pub fn gguf(path: &Path) -> Result {
    root_gguf(path, WIDTH, false)
}

pub fn quantized_gguf(path: &Path) -> Result {
    root_gguf(path, 128, false)
}

pub fn kv_gguf(path: &Path) -> Result {
    root_gguf(path, 128, true)
}

fn root_gguf(path: &Path, intermediate: usize, wide: bool) -> Result {
    let bundle = if wide {
        Bundle::wide_attention()
    } else {
        Bundle::with_ffn(false, true, intermediate)
    };
    let width = u32::try_from(WIDTH)?;
    let mut fields = vec![
        ("block_count", 4_u32, 1),
        ("context_length", 4, u32::try_from(CONTEXT)?),
        ("embedding_length", 4, width),
        ("feed_forward_length", 4, u32::try_from(intermediate)?),
        ("vocab_size", 4, u32::try_from(VOCAB)?),
        ("attention.head_count", 4, 1),
        ("attention.head_count_kv", 4, 1),
        ("rope.dimension_count", 4, width),
        ("rope.freq_base", 6, 10_000_f32.to_bits()),
        ("attention.layer_norm_rms_epsilon", 6, 1e-5_f32.to_bits()),
    ];
    if wide {
        fields.push(("attention.key_length", 4, 64));
    }
    write_gguf(path, bundle, &fields)
}

pub fn companion(path: &Path, inline_rate: bool) -> Result {
    let mut bundle = Bundle {
        config: serde_json::Value::Null,
        tensors: std::collections::BTreeMap::new(),
    };
    bundle.tensor("codec.input_proj.weight", &[WIDTH, 128]);
    bundle.tensor("codec.output_proj.weight", &[10, WIDTH]);
    let fields = [
        ("codec.codebook_count", 4, 64),
        ("codec.codebook_size", 4, 4),
        ("codec.fsq_dim", 4, 2),
        ("codec.frame_stack", 4, 2),
        ("codec.n_fft", 4, 8),
        ("codec.hop_length", 4, 2),
        ("codec.sample_rate", 4, 8000),
    ];
    let count = fields.len() - usize::from(!inline_rate);
    write_gguf(path, bundle, &fields[..count])
}

fn write_gguf(path: &Path, bundle: Bundle, fields: &[(&str, u32, u32)]) -> Result {
    let (header, data) = gguf_writer::encode(bundle, fields)?;
    let mut file = fs::File::create(path)?;
    file.write_all(&header)?;
    file.write_all(&data)?;
    Ok(())
}

#[test]
fn split_gguf_repacked_prediction_matches_supplied_frames_and_replays() -> Result {
    use crate::support::{LOAD, Server, model, number};

    let server = Server::start(&[("cpu", 64 << 20)], 2, 2)?;
    let (mut request, _) = split::save(&server.path(""), "cpu")?;
    let mut client = server.connect()?;
    client.ack(LOAD, 0, &request)?;
    let report = client.inspect()?;
    let bytes = number(&model(&report, split::ID)?["resident_bytes"])?;
    assert_eq!(bytes + split::TABLE, split::WEIGHTS.iter().sum::<u64>());
    let packed = split::replay(&mut client)?;
    client.unload(split::ID)?;

    request["repack_int8"] = json!(false);
    client.ack(LOAD, 0, &request)?;
    assert!(number(&model(&client.inspect()?, split::ID)?["resident_bytes"])? > bytes);
    assert_ne!(split::replay(&mut client)?.scores, packed.scores);
    server.terminate()
}

pub struct Cpu(ResidentModel<CpuBackend>);

impl Cpu {
    pub fn read(path: &Path) -> Result<Self> {
        let source = if path.is_dir() {
            BundleSource::Safetensors {
                config: fs::read(path.join("config.json"))?,
                weights: fs::read(path.join("model.safetensors"))?,
            }
        } else {
            BundleSource::Gguf {
                bytes: fs::read(path)?,
                repack_int8: false,
            }
        };
        Self::load(source)
    }

    pub fn load(source: BundleSource) -> Result<Self> {
        Self::with_kv(source, KvOptions::default())
    }

    pub fn with_kv(source: BundleSource, kv: KvOptions) -> Result<Self> {
        let backend = CpuBackend::new(
            23,
            ResourceLimits {
                max_allocation_bytes: 8 << 20,
                max_total_bytes: 32 << 20,
                max_pending_operations: 4096,
            },
        );
        let options = BundleOptions {
            loader: LoaderLimits {
                max_asset_bytes: 8 << 20,
                max_header_bytes: 8 << 20,
                max_source_tensor_bytes: 8 << 20,
                max_retained_host_bytes: 16 << 20,
                max_tensor_name_bytes: 256,
                max_tensors: 256,
                max_rank: 4,
            },
            max_tokens: CONTEXT,
            tokenizer_hash: [0; 32],
            execution: SequenceExecutionOptions::default(),
        };
        let mut task = BundleLoadTask::new_with_kv_options(
            Rc::new(RefCell::new(backend)),
            source,
            options,
            kv,
        )?;
        for _ in 0..10_000 {
            if let CompletionPoll::Ready(model) = task.poll_step() {
                return Ok(Self(model?));
            }
        }
        Err("CPU load failed to finish".into())
    }

    pub fn bytes(&self) -> u64 {
        self.0.resident_bytes()
    }

    /// Every comparison starts from a new CPU session with the entire input in one prefill.
    pub fn run(
        &self,
        input: InputChunk,
        output: OutputKind,
        max_steps: Option<u64>,
        sampling: Sampling,
    ) -> Result<Vec<OutputChunk>> {
        let mut session = self.0.open(SessionLimits {
            max_tokens: CONTEXT,
        })?;
        session.prefill(input)?;
        let mut chunks = Vec::new();
        for _ in 0..10_000 {
            if let CompletionPoll::Ready(step) = session.poll() {
                match step? {
                    SessionStep::Prefilled => session.generate(GenerateParams {
                        output,
                        max_steps,
                        sampling,
                        advance: max_steps.is_some(),
                        finish: true,
                    })?,
                    SessionStep::Generated { chunk, done } => {
                        chunks.extend(chunk);
                        if done {
                            session.close()?;
                            return Ok(chunks);
                        }
                    }
                }
            }
        }
        Err("CPU request failed to finish".into())
    }

    pub fn scores(&self, input: InputChunk, steps: u64) -> Result<Vec<Vec<f32>>> {
        self.run(input, OutputKind::Logits, Some(steps), Sampling::default())?
            .into_iter()
            .map(|chunk| {
                let OutputChunk::Logits(row) = chunk else {
                    return Err("expected raw scores".into());
                };
                Ok(row)
            })
            .collect()
    }
}
