use super::*;
use minifield_engine_api::{
    DecodeAttentionOps, DecodeBatchOps, DecodeConvOps, DecodeDenseOps, DecodePackedOps,
    VerificationStatus,
};
use minifield_executor_core::{SequencePrefix, VerifyReadout};
impl DecodeDenseOps for DeferredBackend {
    fn verify_linear(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.state
            .projections
            .borrow_mut()
            .push(output.descriptor().layout.shape());
        self.cpu.verify_linear(output, input, weight, status)
    }
}
impl DecodePackedOps for DeferredBackend {
    fn verify_packed_linear(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        codes: &Self::Buffer,
        scales: &Self::Buffer,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.cpu
            .verify_packed_linear(output, input, codes, scales, status)
    }
    fn verify_packed_linear_pair(
        &self,
        out_a: &mut Self::Buffer,
        out_b: &mut Self::Buffer,
        input: &Self::Buffer,
        codes_a: &Self::Buffer,
        scales_a: &Self::Buffer,
        codes_b: &Self::Buffer,
        scales_b: &Self::Buffer,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.cpu.verify_packed_linear_pair(
            out_a, out_b, input, codes_a, scales_a, codes_b, scales_b, status,
        )
    }
    fn verify_packed_swiglu_linear(
        &self,
        output: &mut Self::Buffer,
        gate: &Self::Buffer,
        up: &Self::Buffer,
        codes: &Self::Buffer,
        scales: &Self::Buffer,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.cpu
            .verify_packed_swiglu_linear(output, gate, up, codes, scales, status)
    }
    fn verify_packed_swiglu_pair(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        codes_a: &Self::Buffer,
        scales_a: &Self::Buffer,
        codes_b: &Self::Buffer,
        scales_b: &Self::Buffer,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.cpu
            .verify_packed_swiglu_pair(output, input, codes_a, scales_a, codes_b, scales_b, status)
    }
}
impl DecodeAttentionOps for DeferredBackend {
    fn verify_causal_gqa(
        &self,
        output: &mut Self::Buffer,
        query: &Self::Buffer,
        key: &Self::Buffer,
        value: &Self::Buffer,
        key_cache: &mut Self::Buffer,
        value_cache: &mut Self::Buffer,
        cache_len: &mut u64,
        spec: GqaSpec,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.state.mixers.set(self.state.mixers.get() + 1);
        self.cpu.verify_causal_gqa(
            output,
            query,
            key,
            value,
            key_cache,
            value_cache,
            cache_len,
            spec,
            status,
        )
    }
}
impl DecodeConvOps for DeferredBackend {
    fn verify_gated_short_convolution(
        &self,
        output: &mut Self::Buffer,
        projection: &Self::Buffer,
        kernel: &Self::Buffer,
        history: &mut Self::Buffer,
        spec: GatedShortConvSpec,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.state.mixers.set(self.state.mixers.get() + 1);
        self.cpu
            .verify_gated_short_convolution(output, projection, kernel, history, spec, status)
    }
}
impl DecodeBatchOps for DeferredBackend {
    fn verify_add(
        &self,
        output: &mut Self::Buffer,
        left: &Self::Buffer,
        right: &Self::Buffer,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.cpu.verify_add(output, left, right, status)
    }
    fn verify_multiply(
        &self,
        output: &mut Self::Buffer,
        left: &Self::Buffer,
        right: &Self::Buffer,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.cpu.verify_multiply(output, left, right, status)
    }
    fn verify_swiglu(
        &self,
        output: &mut Self::Buffer,
        gate: &Self::Buffer,
        up: &Self::Buffer,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.cpu.verify_swiglu(output, gate, up, status)
    }
    fn verify_row_rms_norm(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        epsilon: f32,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.cpu
            .verify_row_rms_norm(output, input, weight, epsilon, status)
    }
    fn verify_add_row_rms_norm(
        &self,
        sum: &mut Self::Buffer,
        normed: &mut Self::Buffer,
        left: &Self::Buffer,
        right: &Self::Buffer,
        weight: &Self::Buffer,
        epsilon: f32,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.cpu
            .verify_add_row_rms_norm(sum, normed, left, right, weight, epsilon, status)
    }
    fn verify_qk_norm_rope(
        &self,
        query_out: &mut Self::Buffer,
        key_out: &mut Self::Buffer,
        query: &Self::Buffer,
        key: &Self::Buffer,
        query_weight: &Self::Buffer,
        key_weight: &Self::Buffer,
        positions: &[u64],
        rope: RotarySpec,
        key_value_heads: PackedHeadSpec,
        epsilon: f32,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.cpu.verify_qk_norm_rope(
            query_out,
            key_out,
            query,
            key,
            query_weight,
            key_weight,
            positions,
            rope,
            key_value_heads,
            epsilon,
            status,
        )
    }
    fn verify_head_rms_norm(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        heads: PackedHeadSpec,
        epsilon: f32,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.cpu
            .verify_head_rms_norm(output, input, weight, heads, epsilon, status)
    }
    fn verify_split_half_rotary(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        positions: &[u64],
        spec: RotarySpec,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.cpu
            .verify_split_half_rotary(output, input, positions, spec, status)
    }
    fn verify_rms_norm_add(
        &self,
        output: &mut Self::Buffer,
        residual: &Self::Buffer,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        epsilon: f32,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.cpu
            .verify_rms_norm_add(output, residual, input, weight, epsilon, status)
    }
    fn verify_sigmoid_gate_heads(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        gate: &Self::Buffer,
        heads: PackedHeadSpec,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.cpu
            .verify_sigmoid_gate_heads(output, input, gate, heads, status)
    }
}

fn fixture(config: &[u8], overflow: Option<&str>) -> Vec<u8> {
    let plan =
        ModelWeightPlan::from_config(parse_sequence_config(config).expect("config")).expect("plan");
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for req in &plan.generic_plan().requirements {
        if req.tied_to_role.is_some() {
            continue;
        }
        let name = req.tensor_name.as_str();
        let start = payload.len();
        let shape: Vec<_> = (0..req.source_shape.rank())
            .map(|d| req.source_shape.dim(usize::from(d)).expect("dim"))
            .collect();
        for i in 0..req.source_shape.element_count().expect("size") {
            let value = match overflow {
                None => {
                    (f32::from(u8::try_from((i * 19 + 7) % 37).expect("bounded")) - 18.0) / 64.0
                }
                Some(target) if name == target && i == 3 => f32::MAX,
                Some(_)
                    if shape.len() == 1
                        || (name == "model.embed_tokens.weight" && matches!(i, 0 | 3))
                        || (name == "lm_head.weight" && i == 0) =>
                {
                    1.0
                }
                Some(_) => 0.0,
            };
            payload.extend(value.to_le_bytes());
        }
        header.insert(
            name.to_owned(),
            json!({"dtype":"F32","shape":shape,"data_offsets":[start,payload.len()]}),
        );
    }
    let header = serde_json::to_vec(&header).expect("header");
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(payload);
    bytes
}
fn step(
    exec: &mut SequenceExecutor<CpuBackend>,
    base: &SequencePrefix<CpuBackend>,
    id: u32,
) -> SequencePrefix<CpuBackend> {
    ready(
        &mut exec
            .append_known(base, TokenChunk::all(&[id]))
            .expect("append"),
    )
}
fn compare(mut exec: SequenceExecutor<CpuBackend>) {
    let prompt = [2, 1, 3, 2, 8, 6];
    let base = prefix_for(&mut exec, &prompt);
    let sibling = exec.snapshot_state(&base).expect("snapshot");
    let ids = [2, 4, 6, 0, 3, 10, 8, 7, 2, 5, 6, 4, 3, 9, 10, 1];
    let mut serial = vec![base.clone()];
    let mut scores = Vec::new();
    let mut flops = Vec::new();
    let baseline = exec.inference_work();
    for &id in &ids {
        let next = step(&mut exec, serial.last().expect("prefix"), id);
        scores.push(logits_for(&mut exec, &next));
        serial.push(next);
        flops.push(exec.inference_work().since(baseline).estimated_flops);
    }
    for n in 1..=16 {
        let before = exec.inference_work();
        let greedy = ready(
            &mut exec
                .verify_tokens(&base, &ids[..n], VerifyReadout::Greedy)
                .expect("greedy verification"),
        );
        assert_eq!(
            exec.inference_work().since(before).estimated_flops,
            flops[n - 1]
        );
        for (row, next) in serial[1..=n].iter().enumerate() {
            assert_eq!(
                Some(greedy.greedy(row).expect("greedy row")),
                exec.sampled_token(next).expect("serial sample")
            );
        }
        drop(greedy);
        for (keep, prefix) in serial[..=n].iter().enumerate().skip(1) {
            let before = exec.inference_work();
            let batch = ready(
                &mut exec
                    .verify_tokens(&base, &ids[..n], VerifyReadout::Scores)
                    .expect("verify"),
            );
            let work = exec.inference_work();
            assert_eq!(work.since(before).forward_passes, 1);
            assert_eq!(work.since(before).token_positions_processed, n as u64);
            for (row, expected) in scores[..n].iter().enumerate() {
                assert_identical(batch.scores(row).expect("row"), expected);
            }
            let mut actual = ready(&mut exec.commit_verified(batch, keep).expect("keep"));
            assert_eq!(exec.inference_work(), work);
            let mut expected = prefix.clone();
            assert_eq!(actual.logical_length(), expected.logical_length());
            assert_eq!(actual.token_history(), expected.token_history());
            for id in [5, 2, 6, 7] {
                assert_identical(
                    &logits_for(&mut exec, &actual),
                    &logits_for(&mut exec, &expected),
                );
                assert_eq!(exec.sampled_token(&actual), exec.sampled_token(&expected));
                actual = step(&mut exec, &actual, id);
                expected = step(&mut exec, &expected, id);
            }
        }
    }
    let replay = step(&mut exec, &sibling, ids[0]);
    assert_identical(&logits_for(&mut exec, &replay), &scores[0]);
}

fn verification_executor(
    config: &[u8],
    precision: minifield_executor_core::KvPrecision,
) -> SequenceExecutor<CpuBackend> {
    use minifield_executor_core::KvOptions;

    let (backend, weights) = load_weights(config, fixture(config, None), backend());
    SequenceExecutor::new_with_kv_options(
        backend,
        weights,
        SequenceExecutionLimits {
            max_logical_tokens: 96,
        },
        SequenceExecutionOptions::default(),
        KvOptions {
            precision,
            ..KvOptions::default()
        },
    )
    .expect("executor")
}

fn verify_or_append(
    exec: &mut SequenceExecutor<CpuBackend>,
    fork: &SequencePrefix<CpuBackend>,
    ids: &[u32; 4],
    control: &mut SequenceExecutor<CpuBackend>,
    pending: &SequencePrefix<CpuBackend>,
    expected: &SequencePrefix<CpuBackend>,
) -> SequencePrefix<CpuBackend> {
    let before = exec.inference_work();
    let task = exec.verify_tokens(fork, ids, VerifyReadout::Scores);
    if !exec.supports_batched_verification() {
        assert!(matches!(task, Err(ExecutorError::Unsupported(_))));
        assert_eq!(exec.inference_work(), before);
        let first = step(exec, fork, ids[0]);
        assert_identical(&logits_for(exec, &first), &logits_for(control, pending));
        let kept = step(exec, &first, ids[1]);
        let work = exec.inference_work().since(before);
        assert_eq!(work.forward_passes, 2);
        assert_eq!(work.token_positions_processed, 2);
        return kept;
    }
    let batch = ready(&mut task.expect("verify"));
    let work = exec.inference_work();
    assert_eq!(work.since(before).forward_passes, 1);
    assert_eq!(work.since(before).token_positions_processed, 4);
    assert_identical(batch.scores(0).expect("row"), &logits_for(control, pending));
    assert_identical(
        batch.scores(1).expect("row"),
        &logits_for(control, expected),
    );
    let kept = ready(&mut exec.commit_verified(batch, 2).expect("reject third input"));
    assert_eq!(exec.inference_work(), work);
    kept
}

#[test]
fn verified_suffix_rejection_preserves_shared_checkpoint_across_kv_page_boundary() {
    use minifield_executor_core::KvPrecision;

    let mut config: Value = serde_json::from_slice(CONFIG).expect("config");
    config["head_dim"] = json!(64);
    config["num_hidden_layers"] = json!(3);
    config["layer_types"] = json!(["conv", "full_attention", "sliding_attention"]);
    config["sliding_window"] = json!(3);
    let config = serde_json::to_vec(&config).expect("bytes");
    let prompt: Vec<_> = (0..63).map(|i| i % 29).collect();
    for precision in [KvPrecision::F32, KvPrecision::Int8G64] {
        let mut control = verification_executor(&config, precision);
        let initial = prefix_for(&mut control, &prompt);
        let pending = step(&mut control, &initial, 7);
        let sample = |exec: &mut SequenceExecutor<CpuBackend>, prefix: &SequencePrefix<_>| {
            exec.sampled_token(prefix).expect("sample").expect("id")
        };
        let accepted = sample(&mut control, &pending);
        let expected = step(&mut control, &pending, accepted);
        let correction = sample(&mut control, &expected);
        let ids = [7, accepted, (correction + 1) % 32, 3];

        let mut exec = verification_executor(&config, precision);
        let base = prefix_for(&mut exec, &prompt);
        let live = exec.resource_report().expect("base").cache_bytes;
        assert!(live > 0);
        let checkpoint = exec.snapshot_state(&base).expect("checkpoint");
        let fork = ready(&mut exec.fork(&base).expect("fork"));
        assert_eq!(exec.resource_report().expect("shared").cache_bytes, live);
        assert_eq!(
            exec.supports_batched_verification(),
            precision == KvPrecision::F32
        );
        let kept = verify_or_append(&mut exec, &fork, &ids, &mut control, &pending, &expected);
        assert_eq!(kept.token_history(), expected.token_history());
        assert_eq!(sample(&mut exec, &kept), correction);
        assert_ne!(correction, ids[2]);
        assert_identical(
            &logits_for(&mut exec, &kept),
            &logits_for(&mut control, &expected),
        );
        let next = ready(&mut exec.append_argmax(kept).expect("correct rejected row"));
        let reference = step(&mut control, &expected, correction);
        assert_eq!(next.token_history(), reference.token_history());
        assert_identical(
            &logits_for(&mut exec, &next),
            &logits_for(&mut control, &reference),
        );
        drop((next, fork, base));
        exec.poll_retired().expect("release speculative pages");
        let report = exec.resource_report().expect("rolled back");
        assert_eq!(report.cache_bytes, live);
        assert_eq!(report.staged_branch_bytes, 0);
        assert_eq!(report.pending_operations, 0);

        let before = exec.inference_work();
        let restored = exec.restore_state(&checkpoint).expect("restore");
        assert_eq!(exec.inference_work(), before);
        let retry = exec.verify_tokens(&restored, &ids, VerifyReadout::Greedy);
        if precision == KvPrecision::F32 {
            let discard = ready(&mut retry.expect("retry"));
            assert_eq!(discard.greedy(1).expect("decision"), correction);
        } else {
            assert!(matches!(retry, Err(ExecutorError::Unsupported(_))));
            assert_eq!(exec.inference_work(), before);
        }
        exec.poll_retired().expect("discard");
        assert_eq!(exec.resource_report().expect("discard").cache_bytes, live);
        let branch = step(&mut exec, &restored, 11);
        let eager = step(&mut control, &initial, 11);
        assert_identical(
            &logits_for(&mut exec, &branch),
            &logits_for(&mut control, &eager),
        );
        drop((branch, restored, checkpoint));
        exec.poll_retired().expect("retire");
        assert_eq!(exec.resource_report().expect("released").cache_bytes, 0);
    }
}

#[test]
fn every_boundary_preserves_wrapped_and_full_state() {
    compare(load(CONFIG, WEIGHTS.to_vec()));
    for width in [1, 3, 19] {
        let mut config: Value = serde_json::from_slice(CONFIG).expect("config");
        config["conv_L_cache"] = json!(width);
        let config = serde_json::to_vec(&config).expect("bytes");
        compare(load(&config, fixture(&config, None)));
    }
    for window in [1, 2, 4, 32] {
        let config = serde_json::to_vec(&json!({
            "hidden_size": 12, "intermediate_size": 20, "head_dim": 8,
            "num_attention_heads": 2, "num_key_value_heads": 1,
            "num_hidden_layers": 1, "layer_types": ["sliding_attention"], "sliding_window": window,
            "rope_theta": 1024.0, "rope_dim": 8, "sliding_rope_theta": 16.0, "sliding_rope_dim": 4,
            "norm_style": "sandwich_norm", "norm_eps": 0.00001, "block_norm_eps": 0.02,
            "attention_gate": true, "qk_norm": false, "tie_word_embeddings": false, "vocab_size": 13
        }))
        .expect("config");
        compare(load(&config, sliding_weights(false)));
    }
}
fn failed<C: InferenceCompletion>(mut task: C) -> ExecutorError {
    for _ in 0..10_000 {
        match task.poll_step() {
            CompletionPoll::Pending => {}
            CompletionPoll::Ready(Err(error)) => return error,
            CompletionPoll::Ready(Ok(_)) => panic!("unexpected success"),
        }
    }
    panic!("completion did not become ready")
}
#[test]
fn rejected_overflow_is_local_to_the_uncommitted_suffix() {
    let config=serde_json::to_vec(&json!({"hidden_size":2,"intermediate_size":2,"num_hidden_layers":1,"layer_types":["conv"],"conv_L_cache":3,"conv_bias":false,"vocab_size":2,"tie_word_embeddings":false,"norm_eps":0.00001})).expect("config");
    for role in ["lm_head.weight", "model.layers.0.conv.in_proj.weight"] {
        let mut exec = load(&config, fixture(&config, Some(role)));
        let base = prefix_for(
            &mut exec,
            if role == "lm_head.weight" {
                &[0, 0, 0, 1, 0, 0]
            } else {
                &[0, 0]
            },
        );
        let good = step(&mut exec, &base, 0);
        let failure = failed(
            exec.append_known(&base, TokenChunk::all(&[1]))
                .expect("admitted"),
        );
        for mode in [VerifyReadout::Greedy, VerifyReadout::Scores] {
            let batch = ready(&mut exec.verify_tokens(&base, &[0, 1], mode).expect("verify"));
            let another = step(&mut exec, &base, 0);
            assert_identical(
                &logits_for(&mut exec, &another),
                &logits_for(&mut exec, &good),
            );
            match mode {
                VerifyReadout::Scores => {
                    assert_identical(
                        batch.scores(0).expect("valid"),
                        &logits_for(&mut exec, &good),
                    );
                    assert_eq!(batch.scores(1), Err(failure.clone()));
                }
                VerifyReadout::Greedy => {
                    assert_eq!(batch.greedy(0), Ok(0));
                    assert_eq!(batch.greedy(1), Err(failure.clone()));
                }
            }
            let committed = ready(&mut exec.commit_verified(batch, 1).expect("valid prefix"));
            let next = step(&mut exec, &committed, 0);
            let expected = step(&mut exec, &good, 0);
            assert_identical(
                &logits_for(&mut exec, &next),
                &logits_for(&mut exec, &expected),
            );
            for ids in [&[0, 1], &[1, 0]] {
                let batch = ready(&mut exec.verify_tokens(&base, ids, mode).expect("verify"));
                assert!(matches!(&exec.commit_verified(batch,2),Err(e) if e==&failure));
            }
        }
    }
}

#[test]
fn classifier_prefix_is_not_a_token_target() {
    let mut config: Value = serde_json::from_slice(CONFIG).expect("config");
    config["num_labels"] = json!(3);
    let config = serde_json::to_vec(&config).expect("bytes");
    let exec = load(&config, fixture(&config, None));
    let outcome = ready(
        &mut exec
            .forward_tokens(None, BASE.to_vec(), SequenceOutput::Scores)
            .expect("classifier"),
    );
    let base = outcome.prefix.expect("causal prefix");
    assert!(
        exec.verify_tokens(&base, &[0], VerifyReadout::Scores)
            .is_err()
    );
}

#[test]
fn poisoned_readback_invalidates_only_dependent_rows() {
    let state = Rc::new(DeferredState::default());
    let mut exec = load_with_backend(
        CONFIG,
        WEIGHTS.to_vec(),
        DeferredBackend::new(Rc::clone(&state)),
        SequenceExecutionLimits {
            max_logical_tokens: 64,
        },
    );
    let base = prefix_for(&mut exec, &BASE);
    let control = ready(
        &mut exec
            .append_known(&base, TokenChunk::all(&[3]))
            .expect("reference"),
    );
    state.poison.set(Some(0));
    let ordinary = failed(
        exec.append_known(&control, TokenChunk::all(&[2]))
            .expect("ordinary second input"),
    );
    for (mode, index) in [(VerifyReadout::Scores, 32), (VerifyReadout::Greedy, 1)] {
        for keep in 1..=3 {
            state.poison.set(Some(index));
            let batch = ready(&mut exec.verify_tokens(&base, &[3, 2, 1], mode).expect("verify"));
            if keep == 1 {
                for row in [1, 2] {
                    let error = match mode {
                        VerifyReadout::Scores => batch.scores(row).expect_err("poisoned scores"),
                        VerifyReadout::Greedy => batch.greedy(row).expect_err("poisoned ID"),
                    };
                    assert_eq!(error, ordinary);
                }
                let short = ready(&mut exec.commit_verified(batch, keep).expect("first row"));
                assert_identical(
                    &logits_for(&mut exec, &short),
                    &logits_for(&mut exec, &control),
                );
            } else {
                assert_eq!(
                    exec.commit_verified(batch, keep).err().as_ref(),
                    Some(&ordinary)
                );
            }
        }
    }
}

#[test]
fn tied_logits_keep_the_lowest_sample_on_device_and_host() {
    let config = serde_json::to_vec(&json!({"hidden_size":2,"intermediate_size":2,"num_hidden_layers":1,"layer_types":["conv"],"conv_L_cache":3,"conv_bias":false,"vocab_size":2,"tie_word_embeddings":false,"norm_eps":0.00001})).expect("config");
    let mut exec = load(&config, fixture(&config, Some("no overflow")));
    let base = prefix_for(&mut exec, &[0]);
    for mode in [VerifyReadout::Scores, VerifyReadout::Greedy] {
        let batch = ready(&mut exec.verify_tokens(&base, &[1, 0], mode).expect("verify"));
        let committed = ready(&mut exec.commit_verified(batch, 1).expect("commit"));
        assert_eq!(exec.sampled_token(&committed), Ok(Some(0)));
        let expected = step(&mut exec, &committed, 0);
        let next = ready(&mut exec.append_argmax(committed).expect("device sample"));
        assert_identical(
            &logits_for(&mut exec, &next),
            &logits_for(&mut exec, &expected),
        );
    }
}

#[test]
fn admission_and_ownership_are_checked_before_publication() {
    let mut exec = load(CONFIG, WEIGHTS.to_vec());
    let other = load(CONFIG, WEIGHTS.to_vec());
    let base = prefix_for(&mut exec, &[0; 48]);
    let mode = VerifyReadout::Greedy;
    for ids in [&[][..], &[1; 17], &[32]] {
        assert!(exec.verify_tokens(&base, ids, mode).is_err());
    }
    let continuous = ready(
        &mut exec
            .forward_embeddings(None, vec![0.0; 16], SequenceOutput::ScoresAndHidden)
            .expect("continuous"),
    );
    assert!(
        exec.verify_tokens(continuous.prefix.as_ref().expect("prefix"), &[0], mode)
            .is_err()
    );
    assert!(other.verify_tokens(&base, &[0], mode).is_err());
    for keep in [0, 2] {
        let batch = ready(&mut exec.verify_tokens(&base, &[0], mode).expect("verify"));
        assert!(exec.commit_verified(batch, keep).is_err());
    }
    let batch = ready(&mut exec.verify_tokens(&base, &[0], mode).expect("verify"));
    assert!(other.commit_verified(batch, 1).is_err());
    let batch = ready(&mut exec.verify_tokens(&base, &[0; 16], mode).expect("verify"));
    let end = ready(&mut exec.commit_verified(batch, 16).expect("exact cap"));
    assert!(exec.verify_tokens(&end, &[1], mode).is_err());
    let batch = ready(&mut exec.verify_tokens(&base, &[0], mode).expect("verify"));
    exec.advance_backend_generation().expect("advance");
    assert!(exec.verify_tokens(&base, &[0], mode).is_err());
    assert!(exec.commit_verified(batch, 1).is_err());
}
#[test]
#[allow(clippy::too_many_lines)]
fn deferred_recording_retirement_and_retry() {
    let mut config: Value = serde_json::from_slice(CONFIG).expect("config");
    config["num_hidden_layers"] = json!(5);
    config["layer_types"] = json!(["conv", "full_attention", "conv", "conv", "full_attention"]);
    let config = serde_json::to_vec(&config).expect("bytes");
    let state = Rc::new(DeferredState::default());
    let mut exec = load_with_backend(
        &config,
        fixture(&config, None),
        DeferredBackend::new(state.clone()),
        SequenceExecutionLimits {
            max_logical_tokens: 64,
        },
    );
    let base = prefix_for(&mut exec, &BASE);
    let expected = logits_for(&mut exec, &base);
    let mode = VerifyReadout::Greedy;
    state.fail_allocation.set(true);
    assert!(matches!(
        failed(exec.verify_tokens(&base, &[1, 2], mode).expect("admission")),
        ExecutorError::ResourceLimit(_)
    ));
    state.fail_allocation.set(false);
    state.fence_polls.set(2);
    state.readback_polls.set(2);
    for polls in 0..=7 {
        let mut task = exec.verify_tokens(&base, &[3, 2, 1], mode).expect("verify");
        for _ in 0..polls {
            assert!(matches!(task.poll_step(), CompletionPoll::Pending));
        }
        if polls % 2 == 0 {
            task.cancel().expect("cancel");
        }
        drop(task);
        assert_identical(&logits_for(&mut exec, &base), &expected);
    }
    for polls in 0..=2 {
        let before = state.readback_count.get();
        state.gathers.set(0);
        state.mixers.set(0);
        state.projections.borrow_mut().clear();
        let mut verify = exec.verify_tokens(&base, &[3, 2, 1], mode).expect("verify");
        let batch = ready(&mut verify);
        assert!(matches!(
            verify.poll_step(),
            CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
        ));
        assert_eq!(state.readback_count.get() - before, 1);
        assert_eq!(state.gathers.get(), 1);
        assert_eq!(state.mixers.get(), 5);
        assert_eq!(
            state.projections.borrow().last(),
            Some(&Shape::new(&[3, 32]).expect("shape"))
        );
        let mut commit = exec.commit_verified(batch, 2).expect("commit");
        for _ in 0..polls {
            assert!(matches!(commit.poll_step(), CompletionPoll::Pending));
        }
        commit.cancel().expect("cancel");
        assert_identical(&logits_for(&mut exec, &base), &expected);
    }
    let batch = ready(&mut exec.verify_tokens(&base, &[1, 2], mode).expect("verify"));
    state.fail_fence.set(true);
    assert!(matches!(
        failed(exec.commit_verified(batch, 1).expect("commit")),
        ExecutorError::BackendFailure(_)
    ));
    state.fail_fence.set(false);
    assert!(exec.verify_tokens(&base, &[0], mode).is_err());
}
