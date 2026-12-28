//! Socket-only inventories and an in-process PR 1 reference, independent of the host.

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

    fn linear(&mut self, name: &str, out: usize, input: usize) {
        self.tensor(&format!("{name}.weight"), &[out, input]);
        self.tensor(&format!("{name}.bias"), &[out]);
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

    pub fn decoder(composed: bool) -> Self {
        let mut bundle = Self::new(true, composed);
        bundle.config["codec"] = json!({
            "codebook_count":2,"codebook_size":4,"fsq_dim":2,"levels":[2,2],
            "frame_stack":3,"n_fft":8,"hop_length":2,"sample_rate":8000
        });
        bundle.tensor("codec.input_proj.weight", &[WIDTH, 4]);
        bundle.tensor("codec.output_proj.weight", &[10, WIDTH]);
        if composed {
            let mut predictor = bundle.tower("predictor.sequence.", false, WIDTH);
            predictor["use_cache"] = json!(false);
            bundle.config["predictor"] = json!({
                "codebook_count":2,"vocab_size":5,"eos_code":4,
                "sequence":predictor,"reveal_schedule":[1,1]
            });
            bundle.linear("predictor.proj_in", 2 * WIDTH, WIDTH);
            bundle.tensor("predictor.mask_embd.weight", &[1, WIDTH]);
            bundle.tensor("predictor.head_norm.weight", &[2, WIDTH]);
            for book in 0..2 {
                let name = format!("predictor.codebook_embds.{book}.weight");
                bundle.tensor(&name, &[5, WIDTH]);
                // Two opposite pairs outrank or tie the last (EOS) row at every reveal.
                // Top-two sampling remains stochastic but has exactly the requested length.
                let Some((_, values)) = bundle.tensors.get_mut(&name) else {
                    unreachable!()
                };
                for i in 0..2 * WIDTH {
                    values[i + 2 * WIDTH] = -values[i];
                }
                values[4 * WIDTH..].fill(0.0);
                bundle.tensor(&format!("predictor.out_embds.{book}.weight"), &[5, WIDTH]);
            }
        }
        bundle
    }
}

fn string(data: &mut Vec<u8>, value: &str) {
    data.extend((value.len() as u64).to_le_bytes());
    data.extend(value.as_bytes());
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
    let mut header = b"GGUF".to_vec();
    header.extend(3_u32.to_le_bytes());
    header.extend(u64::try_from(bundle.tensors.len())?.to_le_bytes());
    header.extend(u64::try_from(fields.len())?.to_le_bytes());
    for (key, kind, value) in fields {
        string(&mut header, &format!("arbitrary.{key}"));
        header.extend(kind.to_le_bytes());
        header.extend(value.to_le_bytes());
    }
    let mut data = Vec::new();
    for (name, (shape, values)) in bundle.tensors {
        let name = match name.as_str() {
            "model.embed_tokens.weight" => "token_embd",
            "model.embedding_norm.weight" => "output_norm",
            "model.layers.0.operator_norm.weight" => "blk.0.attn_norm",
            "model.layers.0.ffn_norm.weight" => "blk.0.ffn_norm",
            "model.layers.0.feed_forward.w1.weight" => "blk.0.ffn_gate",
            "model.layers.0.feed_forward.w2.weight" => "blk.0.ffn_down",
            "model.layers.0.feed_forward.w3.weight" => "blk.0.ffn_up",
            "model.layers.0.self_attn.q_proj.weight" => "blk.0.attn_q",
            "model.layers.0.self_attn.k_proj.weight" => "blk.0.attn_k",
            "model.layers.0.self_attn.v_proj.weight" => "blk.0.attn_v",
            "model.layers.0.self_attn.out_proj.weight" => "blk.0.attn_output",
            "model.layers.0.self_attn.q_layernorm.weight" => "blk.0.attn_q_norm",
            "model.layers.0.self_attn.k_layernorm.weight" => "blk.0.attn_k_norm",
            "codec.input_proj.weight" => "codec.input_proj",
            "codec.output_proj.weight" => "codec.output_proj",
            _ => panic!("unexpected inventory role {name}"),
        };
        string(&mut header, &format!("{name}.weight"));
        // The widened FFN down projection and codec input each have one
        // complete INT8 group per row. All other matrices remain dense.
        let q8 = shape == [WIDTH, 128];
        header.extend(u32::try_from(shape.len())?.to_le_bytes());
        for dim in shape.into_iter().rev() {
            header.extend(u64::try_from(dim)?.to_le_bytes());
        }
        header.extend(if q8 { 8_u32 } else { 0 }.to_le_bytes());
        data.resize(data.len().next_multiple_of(32), 0);
        header.extend(u64::try_from(data.len())?.to_le_bytes());
        if q8 {
            let mut codes = (-127_i8..=127).cycle();
            for block in 0..values.len() / 32 {
                // Q8_0: an f16 scale (2^-10 or 2^-11) and 32 signed codes.
                let scale = if block % 2 == 0 { 0x1400_u16 } else { 0x1000 };
                data.extend(scale.to_le_bytes());
                data.extend(codes.by_ref().take(32).flat_map(i8::to_le_bytes));
            }
        } else {
            data.extend(values.into_iter().flat_map(f32::to_le_bytes));
        }
    }
    header.resize(header.len().next_multiple_of(32), 0);
    let mut file = fs::File::create(path)?;
    file.write_all(&header)?;
    file.write_all(&data)?;
    Ok(())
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
