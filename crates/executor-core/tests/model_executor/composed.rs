use super::{
    CompletionPoll, CpuBackend, Dense, ExecutorError, InferenceCompletion, Rc, RefCell,
    ResourceLimits, Result, SequenceExecutionOptions, SequenceExecutor, SequenceOutput,
    TokenChoiceExecutor, TokenChunk, TokenExecutor, assert_close, attention_rows,
    blocks::{H, Tensors, fixture},
    dot, embeddings, feed_forward, json, loader_limits, normalize, project, residual,
};
use minifield_engine_api::{BackendKind, DecodeBatchOps, EncoderOps};
use minifield_executor_core::{
    VerifyReadout,
    session::{BundleLoadTask, BundleOptions, BundleSource, SessionLimits},
};

fn sigmoid(x: f32) -> f32 {
    (1. + (-x).exp()).recip()
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

// The router logits are [a, 0, -a]. The middle expert always participates;
// the other selected path changes with the sign of the first coordinate.
pub(super) fn routed(x: &[f32], shared: &mut [f32]) {
    let a = x[0] * 0.25;
    let gate = sigmoid(2. * a);
    for value in &mut *shared {
        *value *= gate;
    }
    let p = sigmoid(a.abs());
    shared[2] += (1. - p) * silu(-0.25 * x[2]) * (0.25 * x[1]) * 0.25;
    if a >= 0. {
        shared[1] += p * silu(0.25 * x[1]) * -a * 0.25;
    } else {
        shared[3] -= p * silu(0.25 * x[3]) * a * 0.25;
    }
}

fn reference(weights: &Dense, rows: &[f32]) -> Vec<f32> {
    let param = |name: &str| &weights[&format!("model.layers.0.delta.{name}.weight")];
    let mut history = vec![vec![0.; 10]; 2];
    let mut memory = [[[0.; 2]; 3]; 2];
    let mut states = Vec::new();
    for row in rows.chunks_exact(H) {
        let input = normalize(row, &weights["model.layers.0.operator_norm.weight"], 0.02);
        let linear = |name| project(param(name), &input);
        let time = history.len();
        history.push(linear("qkv"));
        let filtered: [f32; 10] = std::array::from_fn(|i| {
            silu(0.25 * history[time - 2][i] - 0.5 * history[time - 1][i] + history[time][i])
        });
        let unit = |a: f32, b: f32| {
            let norm = (a * a + b * b + 0.003).sqrt();
            [a / norm, b / norm]
        };
        let query = unit(filtered[0], filtered[1]);
        let key = unit(filtered[2], filtered[3]);
        let (step, mix, gate) = (linear("step"), linear("mix"), linear("gate"));
        let mut joined = Vec::new();
        for (h, head) in memory.iter_mut().enumerate() {
            let rate = param("log_rate")[h].exp();
            let dt = (step[h] + param("step_bias")[h]).exp().ln_1p();
            let decay = (-rate * dt).exp();
            let mut output = [0.; 3];
            for (j, column) in head.iter_mut().enumerate() {
                for value in &mut *column {
                    *value *= decay;
                }
                let delta = sigmoid(mix[h]) * (filtered[4 + 3 * h + j] - dot(&key, column));
                column[0] += key[0] * delta;
                column[1] += key[1] * delta;
                output[j] = dot(&query, column) / 2_f32.sqrt();
            }
            joined.extend(normalize(&output, param("norm"), 0.02));
        }
        for (y, z) in joined.iter_mut().zip(gate) {
            *y *= silu(z);
        }
        let mixed = residual(row, project(param("out"), &joined), None, 0.02);
        states.push(feed_forward(weights, 0, &mixed, 0.02));
    }
    // D=6 but prefix pairs (0,2), (1,3) have frequencies 1 and 16^(-2/4).
    attention_rows(weights, 1, &states, 6, (&[1., 0.25], 2), states.len(), 0.02)
}

fn weights(tensors: &Tensors, expert_scale: Option<u16>) -> Vec<u8> {
    let mut header = json!({});
    let mut formats = json!({});
    let mut bytes = Vec::new();
    for (name, (shape, values)) in tensors {
        let start = bytes.len();
        let expert = name.contains(".experts.");
        let signed = name.ends_with(".delta.qkv.weight")
            || name.ends_with(".self_attn.gate_proj.weight")
            || name.ends_with(".feed_forward.w1.weight")
            || name.ends_with(".feed_forward.w3.weight");
        if let Some(scale_bits) = expert_scale
            && (expert || signed)
        {
            let (columns, scale) = if expert {
                formats[name] = json!("nf4-v1");
                let nibble = |v: f32| match v {
                    -0.25 => 0_u8,
                    0. => 7,
                    0.25 => 15,
                    _ => panic!("not on grid"),
                };
                bytes.extend(
                    values
                        .chunks_exact(2)
                        .map(|p| nibble(p[0]) | (nibble(p[1]) << 4)),
                );
                (H / 2, scale_bits)
            } else {
                formats[name] = json!("int8-v1");
                bytes.extend(values.iter().map(|&v| match v {
                    0. => 0,
                    0.125 => 2,
                    -0.25 => 0xfc,
                    0.1875 => 3,
                    _ => panic!("not on grid"),
                }));
                (H, 0x2c00) // F16 1/16
            };
            let mid = bytes.len();
            bytes.extend(scale.to_le_bytes().repeat(shape[0]));
            header[format!("{name}.codes")] =
                json!({"shape":[shape[0],columns],"dtype":"U8","data_offsets":[start,mid]});
            header[format!("{name}.scales")] =
                json!({"shape":[shape[0],1],"dtype":"F16","data_offsets":[mid,bytes.len()]});
        } else {
            bytes.extend(values.iter().copied().flat_map(f32::to_le_bytes));
            header[name] = json!({"shape":shape,"dtype":"F32","data_offsets":[start,bytes.len()]});
        }
    }
    if expert_scale.is_some() {
        header["__metadata__"] =
            json!({"format":"minifield.mixed.v1", "tensor_quantization":formats.to_string()});
    }
    let data = header.to_string();
    let mut file = (data.len() as u64).to_le_bytes().to_vec();
    file.extend(data.as_bytes());
    file.extend(bytes);
    file
}

fn finish<C: InferenceCompletion>(mut task: C) -> Result<C::Output> {
    let start = std::time::Instant::now();
    loop {
        if let CompletionPoll::Ready(result) = task.poll_step() {
            return result;
        }
        assert!(start.elapsed().as_secs() < 60);
        std::thread::yield_now();
    }
}

fn exercise<B: EncoderOps + DecodeBatchOps>(lane: &Rc<RefCell<B>>, packed: bool) -> Result<()> {
    let (mut config, tensors) = fixture();
    let scale = packed.then_some(0x3400); // F16 1/4
    let load = |config, weights: Vec<u8>| {
        let options = BundleOptions {
            loader: loader_limits(8 << 20),
            max_tokens: 64,
            tokenizer_hash: [0; 32],
            execution: SequenceExecutionOptions::default(),
        };
        finish(BundleLoadTask::new(
            Rc::clone(lane),
            BundleSource::Safetensors { config, weights },
            options,
        )?)
    };
    let model = load(config.to_string().into_bytes(), weights(&tensors, scale))?;
    let w = tensors
        .into_iter()
        .map(|(key, (_, data))| (key, data))
        .collect::<Dense>();
    let limits = SessionLimits { max_tokens: 64 };
    let mut view = model.open(limits)?;
    let exec = view.executor_mut()?;
    let ids = [0, 1, 2, 0];
    let rows = embeddings(&w, &ids, H);
    let hidden = reference(&w, &rows);
    let scores = project(&w["lm_head.weight"], &hidden[3 * H..]);
    let all =
        finish(exec.forward_embeddings(None, rows.clone(), SequenceOutput::ScoresAndHidden)?)?;
    assert_close(&all.hidden, &hidden);
    assert_close(&all.scores, &scores);
    let last = finish(exec.forward_tokens(None, ids.to_vec(), SequenceOutput::Scores)?)?;
    assert_close(&last.scores, &scores);
    let base = finish(exec.prefill(TokenChunk::all(&ids[..1]))?)?;
    assert!(!exec.supports_batched_verification());
    assert!(matches!(
        exec.verify_tokens(&base, &[1], VerifyReadout::Scores),
        Err(ExecutorError::Unsupported(_))
    ));
    let mid = finish(exec.forward_embeddings(
        Some(&base),
        rows[H..3 * H].to_vec(),
        SequenceOutput::Hidden,
    )?)?;
    assert_close(&mid.hidden, &hidden[H..3 * H]);
    let continuation = finish(exec.forward_tokens(
        mid.prefix.as_ref(),
        vec![0],
        SequenceOutput::ScoresAndHidden,
    )?)?;
    assert_close(&continuation.hidden, &hidden[3 * H..]);
    assert_close(&continuation.scores, &scores);
    assert_eq!(continuation.prefix.expect("prefix").logical_length(), 4);
    let known = finish(exec.append_known(&base, TokenChunk::all(&ids[1..]))?)?;
    assert_close(&finish(exec.deferred_logits(&known)?)?, &scores);
    let selected = finish(exec.prefill_choice_logits(TokenChunk::all(&ids), &[2, 0])?)?;
    assert_close(&selected, &[scores[2], scores[0]]);

    // Only token 3 overflows the first router. Isolate the following row
    // from its invalid attention inputs so a last-row check alone cannot help.
    config["layer_types"][1] = json!("sliding_attention");
    config["sliding_window"] = json!(1);
    let (_, mut invalid) = fixture();
    invalid
        .get_mut("model.layers.0.feed_forward.router.weight")
        .expect("router")
        .1[H - 1] = f32::MAX;
    let model = load(config.to_string().into_bytes(), weights(&invalid, scale))?;
    let mut view = model.open(limits)?;
    let exec = view.executor_mut()?;
    // The CPU rejects overflow at the dense projection. On CUDA the
    // projection completes and only the asynchronous route check can reject.
    if lane.borrow().identity().kind == BackendKind::Cuda {
        let choice = exec.prefill_choice_logits(TokenChunk::all(&[3, 1]), &[0])?;
        assert!(matches!(
            finish(choice),
            Err(ExecutorError::BackendFailure(_))
        ));
    }
    reject(exec)?;
    if packed {
        let malformed = weights(&invalid, Some(0x7e00)); // F16 NaN
        assert!(matches!(
            load(config.to_string().into_bytes(), malformed),
            Err(ExecutorError::InvalidLayout(
                "decoded model tensor contains non-finite values"
            ))
        ));
    }
    Ok(())
}

fn reject<B: EncoderOps>(exec: &mut SequenceExecutor<B>) -> Result<()> {
    let base = finish(exec.prefill(TokenChunk::all(&[0]))?)?;
    let expected =
        finish(exec.forward_tokens(Some(&base), vec![1], SequenceOutput::Scores)?)?.scores;
    for output in [
        SequenceOutput::Hidden,
        SequenceOutput::Scores,
        SequenceOutput::ScoresAndHidden,
    ] {
        let forward = exec.forward_tokens(Some(&base), vec![3, 1], output)?;
        assert!(matches!(
            finish(forward),
            Err(ExecutorError::BackendFailure(_))
        ));
    }
    let bad = [3, 1];
    let cache = exec.prefill_choice_base(TokenChunk::all(&bad))?;
    assert!(matches!(
        finish(cache),
        Err(ExecutorError::BackendFailure(_))
    ));
    let known = exec.append_known(&base, TokenChunk::all(&bad))?;
    assert!(matches!(
        finish(known),
        Err(ExecutorError::BackendFailure(_))
    ));
    let replay = finish(exec.forward_tokens(Some(&base), vec![1], SequenceOutput::Scores)?)?;
    assert_close(&replay.scores, &expected);
    assert_eq!(replay.prefix.expect("prefix").logical_length(), 2);
    Ok(())
}

#[test]
fn composed_shared_routing_prefix_rotary_gate() -> Result<()> {
    // The status, ordinary fence and selected readback must share one slot.
    let lane = Rc::new(RefCell::new(CpuBackend::new(
        78,
        ResourceLimits {
            max_allocation_bytes: 32 << 20,
            max_total_bytes: 128 << 20,
            max_pending_operations: 1,
        },
    )));
    exercise(&lane, false)?;
    exercise(&lane, true)
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires native CUDA"]
fn composed_shared_routing_cuda_prefix_rotary_gate() -> Result<()> {
    let lane = Rc::new(RefCell::new(minifield_backend_cuda::CudaBackend::new(
        79,
        ResourceLimits {
            max_allocation_bytes: 128 << 20,
            max_total_bytes: 512 << 20,
            max_pending_operations: 4096,
        },
    )?));
    exercise(&lane, true)?;
    let counts = lane.borrow().dispatch_counts();
    for name in [
        "prefix_rotary",
        "causal_depthwise_silu",
        "gated_delta",
        "softmax_topk",
        "indexed_linear_nf4",
        "weighted_rows",
    ] {
        assert!(counts.get(name).is_some_and(|&n| n > 0), "{name}");
    }
    Ok(())
}
