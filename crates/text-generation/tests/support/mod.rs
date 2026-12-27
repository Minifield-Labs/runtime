use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{
    CompletionPoll, InferenceCompletion, ResourceLimits, Result, TokenChunk, TokenExecutor,
};
use minifield_executor_core::{
    KvOptions, KvPrecision, LoaderLimits, SequenceExecutionOptions, SequenceExecutor,
    session::{
        BundleLoadTask, BundleOptions, BundleSource, GenerateParams, InputChunk, OutputChunk,
        OutputKind, ResidentModel, Session, SessionLimits, SessionStep,
    },
};
use minifield_text_generation::{StopReason, VerifiedRequest};
use serde_json::json;
use std::{cell::RefCell, rc::Rc};

pub type Target = SequenceExecutor<CpuBackend>;

fn finish<T: InferenceCompletion>(mut task: T) -> Result<T::Output> {
    for _ in 0..100_000 {
        if let CompletionPoll::Ready(result) = task.poll_step() {
            return result;
        }
    }
    panic!("completion stalled")
}

// Zero residual branches leave the embeddings unchanged until the final RMS norm.
pub fn load(width: usize, embedding: &[f32], head: &[f32]) -> ResidentModel<CpuBackend> {
    target(width, embedding, head, KvPrecision::F32)
}

pub fn target(
    width: usize,
    embedding: &[f32],
    head: &[f32],
    precision: KvPrecision,
) -> ResidentModel<CpuBackend> {
    let vocab = embedding.len() / width;
    let mut config = json!({"hidden_size":width,"intermediate_size":width,"num_hidden_layers":1,
        "layer_types":["conv"],"conv_width":3,"norm_eps":1e-5,"max_position_embeddings":8192,
        "vocab_size":vocab,"tie_word_embeddings":false,"dtype":"float32"});
    let mut header = json!({});
    let mut payload = Vec::new();
    let mut tensor = |name: &str, shape: &[usize], data: &[f32]| {
        assert_eq!(data.len(), shape.iter().product::<usize>());
        let start = payload.len();
        payload.extend(data.iter().flat_map(|v| v.to_le_bytes()));
        header[name] = json!({"dtype":"F32","shape":shape,"data_offsets":[start,payload.len()]});
    };
    tensor("model.embed_tokens.weight", &[vocab, width], embedding);
    tensor("lm_head.weight", &[vocab, width], head);
    for role in [
        "model.embedding_norm",
        "model.layers.0.operator_norm",
        "model.layers.0.ffn_norm",
    ] {
        tensor(&format!("{role}.weight"), &[width], &vec![1.; width]);
    }
    let zeros = vec![0.; width * width];
    for role in ["feed_forward.w1", "feed_forward.w2", "feed_forward.w3"] {
        tensor(
            &format!("model.layers.0.{role}.weight"),
            &[width, width],
            &zeros,
        );
    }
    if precision == KvPrecision::Int8G64 {
        config["layer_types"] = json!(["full_attention"]);
        config["num_attention_heads"] = json!(1);
        config["num_key_value_heads"] = json!(1);
        config["rope_theta"] = json!(10000.);
        config["qk_norm"] = json!(false);
        for role in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            tensor(
                &format!("model.layers.0.self_attn.{role}.weight"),
                &[width, width],
                &zeros,
            );
        }
    } else {
        tensor(
            "model.layers.0.conv.out_proj.weight",
            &[width, width],
            &zeros,
        );
        tensor(
            "model.layers.0.conv.conv.weight",
            &[width, 1, 3],
            &vec![0.; 3 * width],
        );
        tensor(
            "model.layers.0.conv.in_proj.weight",
            &[3 * width, width],
            &vec![0.; 3 * width * width],
        );
    }
    let header = header.to_string();
    let mut weights = (header.len() as u64).to_le_bytes().to_vec();
    weights.extend(header.as_bytes());
    weights.extend(payload);
    load_target(
        BundleSource::Safetensors {
            config: config.to_string().into_bytes(),
            weights,
        },
        precision,
    )
}

fn load_target(source: BundleSource, precision: KvPrecision) -> ResidentModel<CpuBackend> {
    let backend = Rc::new(RefCell::new(CpuBackend::new(
        31,
        ResourceLimits {
            max_allocation_bytes: 32 << 20,
            max_total_bytes: 128 << 20,
            max_pending_operations: 4096,
        },
    )));
    let options = BundleOptions {
        loader: LoaderLimits {
            max_asset_bytes: 128 << 20,
            max_header_bytes: 1 << 20,
            max_source_tensor_bytes: 32 << 20,
            max_retained_host_bytes: 128 << 20,
            max_tensor_name_bytes: 256,
            max_tensors: 4096,
            max_rank: 4,
        },
        max_tokens: 8192,
        tokenizer_hash: [0; 32],
        execution: SequenceExecutionOptions::default(),
    };
    finish(
        BundleLoadTask::new_with_kv_options(
            backend,
            source,
            options,
            KvOptions {
                precision,
                ..KvOptions::default()
            },
        )
        .expect("load task"),
    )
    .expect("model")
}

pub fn cycle() -> ResidentModel<CpuBackend> {
    let mut embedding = [0.; 16];
    let mut head = [-0.2; 16];
    for i in 0..4 {
        embedding[5 * i] = 1.;
        head[4 * ((i + 1) % 4) + i] = 0.6;
    }
    load(4, &embedding, &head)
}

pub fn open(model: &ResidentModel<CpuBackend>) -> Session<CpuBackend> {
    model
        .open(SessionLimits {
            max_tokens: model.capabilities().max_tokens,
        })
        .expect("open")
}

pub fn serial(
    ex: &mut Target,
    r: &VerifiedRequest<'_>,
    rng: &mut u64,
    ids: &mut Vec<u32>,
) -> Result<StopReason> {
    let mut p = finish(ex.prefill(TokenChunk::all(r.prompt_ids))?)?;
    let mut stream = r.sampling.seed.unwrap_or(*rng);
    let greedy = r.sampling == minifield_executor_core::session::Sampling::default();
    while ids.len() < r.max_output_tokens {
        let id = if greedy {
            ex.sampled_token(&p)?.expect("sample")
        } else {
            let scores = finish(ex.next_logits(&p)?)?;
            r.sampling
                .sample(&scores, p.token_history().iter().copied(), &mut stream)?
        };
        *rng = stream;
        if r.stop_token_ids.contains(&id) {
            return Ok(StopReason::StopToken(id));
        }
        ids.push(id);
        if ids.len() < r.max_output_tokens {
            p = if greedy {
                finish(ex.append_argmax(p)?)?
            } else {
                finish(ex.append_known(&p, TokenChunk::all(&[id]))?)?
            };
        }
    }
    Ok(StopReason::MaxOutputTokens)
}

pub fn stepped(model: &ResidentModel<CpuBackend>, r: &VerifiedRequest<'_>) -> Vec<u32> {
    fn poll(s: &mut Session<CpuBackend>) -> SessionStep {
        for _ in 0..100_000 {
            if let CompletionPoll::Ready(out) = s.poll() {
                return out.expect("step");
            }
        }
        panic!("session stalled")
    }
    let mut s = open(model);
    s.prefill(InputChunk::Tokens(r.prompt_ids.to_vec()))
        .expect("prefill");
    assert_eq!(poll(&mut s), SessionStep::Prefilled);
    s.generate(GenerateParams {
        sampling: r.sampling,
        max_steps: Some(r.max_output_tokens as u64),
        output: OutputKind::Tokens,
        advance: true,
        finish: false,
    })
    .expect("generate");
    let mut ids = Vec::new();
    loop {
        let SessionStep::Generated {
            chunk: Some(OutputChunk::Token(id)),
            done,
        } = poll(&mut s)
        else {
            panic!("token required")
        };
        ids.push(id);
        if done {
            return ids;
        }
    }
}
