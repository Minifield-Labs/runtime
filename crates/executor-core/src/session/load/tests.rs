use crate::{
    EncoderInput, PointerQuestion, PointerQuestionKind, SequenceClassifier, StorageDType,
    WeightFormat,
    session::{
        BundleLoadTask, BundleSource, GenerateParams, InputChunk, OutputChunk, OutputKind,
        ResidentModel, Sampling, Session, SessionLimits, SessionStep,
        fixtures::{Fixture, backend, finish_load, load, options},
    },
};
use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{
    CompletionPoll, EncoderSegments, ExecutorError, InferenceCompletion, InferenceOps,
    ResourceLimits, Result,
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    cell::RefCell,
    io::{self, Cursor, Read},
    rc::Rc,
};

type Model = ResidentModel<CpuBackend>;

fn step(session: &mut Session<CpuBackend>) -> Result<SessionStep> {
    for _ in 0..2000 {
        if let CompletionPoll::Ready(result) = session.poll() {
            return result;
        }
    }
    panic!("session never completed")
}

fn run(model: &Model, input: InputChunk, output: OutputKind) -> Result<OutputChunk> {
    let mut session = model.open(SessionLimits {
        max_tokens: model.capabilities().max_tokens,
    })?;
    let standalone = matches!(input, InputChunk::Codes(_));
    session.prefill(input)?;
    assert_eq!(step(&mut session)?, SessionStep::Prefilled);
    session.generate(GenerateParams {
        output,
        sampling: Sampling::default(),
        max_steps: (!standalone && !matches!(output, OutputKind::Classes | OutputKind::Pointers))
            .then_some(1),
        advance: !standalone && matches!(output, OutputKind::Codes | OutputKind::Pcm),
        finish: output == OutputKind::Pcm,
    })?;
    let SessionStep::Generated {
        chunk: Some(chunk),
        done: true,
    } = step(&mut session)?
    else {
        panic!("expected one result")
    };
    Ok(chunk)
}

fn scores(model: &Model, input: InputChunk) -> Result<Vec<f32>> {
    let OutputChunk::Logits(values) = run(model, input, OutputKind::Logits)? else {
        panic!("expected raw logits")
    };
    Ok(values)
}

const ROOT_PARAMS: u64 = 6 * 4 + 5 * 4 + 7 * 4 * 4;

#[test]
fn dense_tied_scores_match_independent_rms_projection_in_both_formats() -> Result<()> {
    let mut fixture = Fixture::text();
    fixture.config["architecture"] = json!("opaque-sequence");
    for (name, (shape, values)) in &mut fixture.tensors {
        if name.starts_with("model.layers.") && shape.len() == 2 {
            values.fill(0.0);
        } else if name == "model.embedding_norm.weight" {
            values.fill(2.0);
        }
    }
    let Some((_, rows)) = fixture.tensors.get_mut("model.embed_tokens.weight") else {
        unreachable!()
    };
    rows[20..].copy_from_slice(&[1.0, 0.0, 0.0, 0.0]);
    let first_lane = 2.0 / (0.25_f32 + 1e-5).sqrt();
    let expected: Vec<_> = rows
        .chunks_exact(4)
        .map(|row| row[0] * first_lane)
        .collect();
    for source in [fixture.clone().source(), gguf(fixture, None, false)] {
        let actual = scores(&load(source)?, InputChunk::Tokens(vec![5]))?;
        assert_eq!(actual.len(), expected.len());
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| (a - b).abs() < 1e-5)
        );
    }
    Ok(())
}

#[test]
fn capabilities_identities_positions_and_view_exclusion() -> Result<()> {
    let mut fixture = Fixture::text();
    fixture.config["max_position_embeddings"] = json!(3);
    let BundleSource::Safetensors { config, weights } = fixture.source() else {
        unreachable!()
    };
    let config_hash: [u8; 32] = Sha256::digest(&config).into();
    let weights_hash: [u8; 32] = Sha256::digest(&weights).into();
    let mut policy = options();
    policy.tokenizer_hash = [9; 32];
    let model = finish_load(BundleLoadTask::new(
        backend(),
        BundleSource::Safetensors { config, weights },
        policy,
    )?)?;
    assert_eq!(model.config_hash(), config_hash);
    assert_eq!(model.weights_hash(), weights_hash);
    assert_eq!(model.tokenizer_hash(), [9; 32]);
    assert_eq!(model.capabilities().inputs, ["tokens", "embeddings"]);
    assert_eq!(model.capabilities().outputs, ["tokens", "logits"]);
    assert_eq!(model.capabilities().max_tokens, 3);
    assert!(model.open(SessionLimits { max_tokens: 4 }).is_err());
    assert!(model.open(SessionLimits { max_tokens: 0 }).is_err());
    let mut limited = model.open(SessionLimits { max_tokens: 2 })?;
    assert!(limited.executor_mut().is_err());
    limited.prefill(InputChunk::Tokens(vec![1, 2]))?;
    assert_eq!(step(&mut limited)?, SessionStep::Prefilled);
    assert_eq!(limited.position(), 2);
    assert!(limited.prefill(InputChunk::Tokens(vec![0])).is_err());
    let mut session = model.open(SessionLimits { max_tokens: 3 })?;
    assert!(session.classifier_mut().is_err());
    assert!(session.pointer_mut().is_err());
    session.prefill(InputChunk::Tokens(vec![1]))?;
    assert!(session.executor_mut().is_err());
    assert_eq!(step(&mut session)?, SessionStep::Prefilled);
    assert!(session.executor_mut().is_err());
    let mut raw = model.open(SessionLimits { max_tokens: 3 })?;
    let adapter = ResidentModel::from_executor(raw.executor_mut()?.fork_view())?;
    assert!(raw.prefill(InputChunk::Tokens(vec![2])).is_err());
    assert!(adapter.inventory().is_none());
    assert_eq!(adapter.resident_bytes(), 4 * ROOT_PARAMS);
    assert_eq!(
        scores(&adapter, InputChunk::Tokens(vec![3]))?,
        scores(&model, InputChunk::Tokens(vec![3]))?
    );
    Ok(())
}

struct ShortReader {
    bytes: Vec<u8>,
    pos: usize,
    step: usize,
    fail_at: Option<usize>,
    interrupt_at: Option<usize>,
}

impl Read for ShortReader {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        if self.interrupt_at == Some(self.pos) {
            self.interrupt_at = None;
            return Err(io::Error::from(io::ErrorKind::Interrupted));
        }
        if self.fail_at.is_some_and(|limit| self.pos >= limit) {
            return Err(io::Error::other("injected stream read failure"));
        }
        let remaining = self.bytes.len() - self.pos;
        let take = output.len().min(self.step).min(remaining);
        output[..take].copy_from_slice(&self.bytes[self.pos..self.pos + take]);
        self.pos += take;
        Ok(take)
    }
}

fn stream_task(
    lane: &Rc<RefCell<CpuBackend>>,
    config: Vec<u8>,
    declared: u64,
    stream: Box<dyn Read + Send>,
    options: crate::session::BundleOptions,
) -> Result<BundleLoadTask<CpuBackend>> {
    BundleLoadTask::new_safetensors_stream(
        Rc::clone(lane),
        config,
        declared,
        stream,
        options,
        crate::KvOptions::default(),
    )
}

fn check_stream_budget(
    lane: &Rc<RefCell<CpuBackend>>,
    fixture: &Fixture,
    header_dominant: bool,
) -> Result<()> {
    let BundleSource::Safetensors { config, weights } = fixture.clone().source() else {
        return Err(ExecutorError::BackendFailure(
            "stream fixture is not SafeTensors",
        ));
    };
    let expected_hash: [u8; 32] = Sha256::digest(&weights).into();
    let expected_config: [u8; 32] = Sha256::digest(&config).into();
    let expected_scores = scores(
        &load(fixture.clone().source())?,
        InputChunk::Tokens(vec![1, 2]),
    )?;
    let header_len = u64::from_le_bytes(
        weights[..8]
            .try_into()
            .map_err(|_| ExecutorError::InvalidArgument("fixture prefix"))?,
    );
    let max_source = u64::try_from(
        fixture
            .tensors
            .values()
            .map(|(_, values)| values.len() * 4)
            .max()
            .unwrap_or_default(),
    )
    .map_err(|_| ExecutorError::Overflow("fixture tensor bytes"))?;
    let config_len =
        u64::try_from(config.len()).map_err(|_| ExecutorError::Overflow("fixture config bytes"))?;
    let header_peak = config_len + header_len.max(8);
    let payload_peak = config_len + max_source + max_source;
    assert_eq!(header_peak > payload_peak, header_dominant);
    let exact = header_peak.max(payload_peak);
    let mut exact_options = options();
    exact_options.loader.max_retained_host_bytes = exact;
    let header_end = usize::try_from(header_len + 8)
        .map_err(|_| ExecutorError::Overflow("fixture header end"))?;
    let weights_len =
        u64::try_from(weights.len()).map_err(|_| ExecutorError::Overflow("fixture length"))?;
    let reader = ShortReader {
        bytes: weights.clone(),
        pos: 0,
        step: 5,
        fail_at: None,
        interrupt_at: Some(header_end),
    };
    let model = finish_load(stream_task(
        lane,
        config.clone(),
        weights_len,
        Box::new(reader),
        exact_options,
    )?)?;
    assert_eq!(model.config_hash(), expected_config);
    assert_eq!(model.weights_hash(), expected_hash);
    assert_eq!(
        scores(&model, InputChunk::Tokens(vec![1, 2]))?,
        expected_scores
    );
    drop(model);
    lane.borrow().poll_retired_fences()?;
    assert_eq!(lane.borrow().resource_report().resident_weight_bytes, 0);
    let mut short_options = exact_options;
    short_options.loader.max_retained_host_bytes = exact - 1;
    let rejected = stream_task(
        lane,
        config,
        weights_len,
        Box::new(Cursor::new(weights)),
        short_options,
    )
    .and_then(finish_load);
    assert!(matches!(rejected, Err(ExecutorError::ResourceLimit(_))));
    Ok(())
}

#[test]
fn streamed_safetensors_rejects_packed_synthesis_caches_before_upload() {
    let BundleSource::Safetensors { config, weights } = Fixture::text().synthesis().source() else {
        panic!("expected SafeTensors fixture");
    };
    let lane = backend();
    let result = BundleLoadTask::new_safetensors_stream(
        Rc::clone(&lane),
        config,
        weights.len() as u64,
        Cursor::new(weights),
        options(),
        crate::KvOptions {
            precision: crate::KvPrecision::Int8G64,
            ..crate::KvOptions::default()
        },
    );
    assert!(matches!(
        result,
        Err(ExecutorError::Unsupported("synthesis requires F32 caches"))
    ));
    assert_eq!(lane.borrow().resource_report().resident_weight_bytes, 0);
}

#[test]
fn streamed_safetensors_short_reads_eof_failure_budget_and_retry() -> Result<()> {
    let fixture = Fixture::text();
    let BundleSource::Safetensors { config, weights } = fixture.clone().source() else {
        return Err(ExecutorError::BackendFailure(
            "stream fixture is not SafeTensors",
        ));
    };
    let expected_hash: [u8; 32] = Sha256::digest(&weights).into();
    let expected_config: [u8; 32] = Sha256::digest(&config).into();
    let expected = load(fixture.clone().source())?;
    let expected_scores = scores(&expected, InputChunk::Tokens(vec![1, 2]))?;
    let lane = backend();
    let short = |bytes: Vec<u8>, fail_at| ShortReader {
        bytes,
        pos: 0,
        step: 5,
        fail_at,
        interrupt_at: None,
    };
    let streamed = finish_load(stream_task(
        &lane,
        config.clone(),
        weights.len() as u64,
        Box::new(short(weights.clone(), None)),
        options(),
    )?)?;
    assert_eq!(streamed.config_hash(), expected_config);
    assert_eq!(streamed.weights_hash(), expected_hash);
    assert_eq!(
        scores(&streamed, InputChunk::Tokens(vec![1, 2]))?,
        expected_scores
    );
    drop(streamed);
    lane.borrow().poll_retired_fences()?;
    assert_eq!(lane.borrow().resource_report().resident_weight_bytes, 0);
    let attempt = |bytes, fail_at| {
        finish_load(stream_task(
            &lane,
            config.clone(),
            weights.len() as u64,
            Box::new(short(bytes, fail_at)),
            options(),
        )?)
    };
    let mut grown = weights.clone();
    grown.push(0);
    assert!(matches!(
        attempt(grown, None),
        Err(ExecutorError::ResourceLimit(_))
    ));
    let truncated = weights[..weights.len() - 1].to_vec();
    assert!(matches!(
        attempt(truncated, None),
        Err(ExecutorError::InvalidArgument(_))
    ));
    assert!(matches!(
        attempt(weights.clone(), Some(weights.len() - 1)),
        Err(ExecutorError::BackendFailure(_))
    ));
    lane.borrow().poll_retired_fences()?;
    assert_eq!(lane.borrow().resource_report().resident_weight_bytes, 0);
    check_stream_budget(&lane, &Fixture::text(), true)?;
    check_stream_budget(&lane, &Fixture::wide(16), false)?;
    let mut cancelled = stream_task(
        &lane,
        config.clone(),
        weights.len() as u64,
        Box::new(short(weights.clone(), None)),
        options(),
    )?;
    assert!(matches!(cancelled.poll_step(), CompletionPoll::Pending));
    cancelled.cancel()?;
    assert!(matches!(
        cancelled.poll_step(),
        CompletionPoll::Ready(Err(ExecutorError::Cancelled))
    ));
    drop(cancelled);
    let retried = finish_load(stream_task(
        &lane,
        config,
        weights.len() as u64,
        Box::new(Cursor::new(weights)),
        options(),
    )?)?;
    assert_eq!(retried.weights_hash(), expected_hash);
    assert_eq!(
        scores(&retried, InputChunk::Tokens(vec![1, 2]))?,
        expected_scores
    );
    drop(retried);
    lane.borrow().poll_retired_fences()?;
    assert_eq!(lane.borrow().resource_report().resident_weight_bytes, 0);
    Ok(())
}

#[test]
fn shared_device_only_counts_each_models_own_storage() -> Result<()> {
    let lane = backend();
    let load_on_lane = |fixture: Fixture| {
        finish_load(BundleLoadTask::new(
            Rc::clone(&lane),
            fixture.source(),
            options(),
        )?)
    };
    let text = load_on_lane(Fixture::text())?;
    let limits = SessionLimits { max_tokens: 64 };
    let mut first = text.open(limits)?;
    let second = text.open(limits)?;
    let resident = || lane.borrow().resource_report().resident_weight_bytes;
    assert_eq!(resident(), 4 * ROOT_PARAMS);
    let classifier = load_on_lane(Fixture::text().classifier())?;
    assert_eq!(classifier.resident_bytes(), 4 * (ROOT_PARAMS + 3 * 4));
    assert_eq!(
        resident(),
        text.resident_bytes() + classifier.resident_bytes()
    );
    assert_eq!(classifier.capabilities().outputs, ["classes"]);
    let mut session = classifier.open(limits)?;
    assert!(session.executor_mut().is_err());
    let view = session.classifier()?.executor().fork_view();
    let adapter = ResidentModel::from_classifier(SequenceClassifier::from_executor(view)?)?;
    let input = InputChunk::Tokens(vec![4, 1]);
    let classes = run(&classifier, input.clone(), OutputKind::Classes)?;
    assert!(
        matches!(&classes, OutputChunk::Classes(values) if values.len()==3 && (values[0]-values[1]).abs()>f32::EPSILON)
    );
    assert_eq!(run(&adapter, input, OutputKind::Classes)?, classes);
    drop((adapter, classifier, session));
    assert_eq!(resident(), text.resident_bytes());
    drop(text);
    first.prefill(InputChunk::Tokens(vec![0, 3]))?;
    assert_eq!(step(&mut first)?, SessionStep::Prefilled);
    assert_eq!(first.position(), 2);
    assert_eq!(second.position(), 0);
    assert!(InferenceOps::peak_accounted_bytes(&*lane.borrow())? > resident());
    drop((first, second));
    lane.borrow().poll_retired_fences()?;
    assert_eq!(resident(), 0);
    Ok(())
}

#[test]
fn pointer_is_a_complete_model_and_counts_head_work() -> Result<()> {
    let pointer = load(Fixture::text().pointer().source())?;
    assert_eq!(pointer.capabilities().inputs, ["pointers"]);
    assert_eq!(pointer.capabilities().outputs, ["pointers"]);
    assert_eq!(
        pointer.inventory().map(|i| i.parameter_count),
        Some(ROOT_PARAMS + 4 * 2 * 4)
    );
    let mut session = pointer.open(SessionLimits { max_tokens: 64 })?;
    assert!(session.executor_mut().is_err());
    assert!(session.classifier().is_err());
    let adapter = ResidentModel::from_pointer(session.pointer_mut()?.fork_view())?;
    let input = InputChunk::Pointer(EncoderInput {
        token_ids: vec![0, 1, 2],
        segments: EncoderSegments::single(3)?,
        questions: vec![PointerQuestion {
            query_index: 0,
            option_indices: vec![1, 2],
            kind: PointerQuestionKind::Choice,
        }],
    });
    let output = run(&pointer, input.clone(), OutputKind::Pointers)?;
    assert!(
        matches!(&output, OutputChunk::Pointers(p) if (p.start[1]-p.start[2]).abs()>f32::EPSILON && p.tokens==3)
    );
    assert_eq!(session.inference_work().token_positions_processed, 3);
    assert_eq!(output, run(&adapter, input, OutputKind::Pointers)?);
    Ok(())
}

#[test]
fn failed_or_cancelled_loads_release_partial_storage_and_preserve_lane() -> Result<()> {
    let lane = Rc::new(RefCell::new(CpuBackend::new(
        9,
        ResourceLimits {
            max_total_bytes: ROOT_PARAMS * 4,
            max_allocation_bytes: ROOT_PARAMS * 4,
            max_pending_operations: 64,
        },
    )));
    let policy = crate::session::BundleOptions {
        max_tokens: 2,
        ..options()
    };
    let new_load = |source| BundleLoadTask::new(Rc::clone(&lane), source, policy);
    let generation = lane.borrow().identity();
    let mut corrupt = Fixture::text().source();
    if let BundleSource::Safetensors { weights, .. } = &mut corrupt {
        let last = weights.len() - 4;
        weights[last..].copy_from_slice(&f32::NAN.to_le_bytes());
    }
    assert!(matches!(
        finish_load(new_load(corrupt)?),
        Err(ExecutorError::InvalidLayout(_))
    ));
    assert_eq!(lane.borrow().resource_report().resident_weight_bytes, 0);
    assert!(matches!(
        finish_load(new_load(Fixture::text().classifier().source())?),
        Err(ExecutorError::ResourceLimit(_))
    ));
    assert_eq!(lane.borrow().resource_report().resident_weight_bytes, 0);
    for source in [Fixture::text().source(), gguf(Fixture::text(), None, false)] {
        let mut task = new_load(source)?;
        for _ in 0..100 {
            assert!(matches!(task.poll_step(), CompletionPoll::Pending));
            if lane.borrow().resource_report().resident_weight_bytes > 0 {
                break;
            }
        }
        assert!(lane.borrow().resource_report().resident_weight_bytes > 0);
        task.cancel()?;
        assert!(matches!(
            task.poll_step(),
            CompletionPoll::Ready(Err(ExecutorError::Cancelled))
        ));
        assert!(matches!(
            task.poll_step(),
            CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
        ));
        lane.borrow().poll_retired_fences()?;
        assert_eq!(lane.borrow().resource_report().total_owned_bytes()?, 0);
    }
    let valid = finish_load(new_load(Fixture::text().source())?)?;
    assert_eq!(valid.resident_bytes(), ROOT_PARAMS * 4);
    assert_eq!(generation, lane.borrow().identity());
    Ok(())
}

#[test]
fn dropping_at_the_final_fence_retires_all_unpublished_weights() -> Result<()> {
    for source in [Fixture::text().source(), gguf(Fixture::text(), None, false)] {
        let lane = backend();
        let mut task = BundleLoadTask::new(Rc::clone(&lane), source, options())?;
        for _ in 0..200 {
            assert!(matches!(task.poll_step(), CompletionPoll::Pending));
            if lane.borrow().resource_report().pending_operations > 0 {
                break;
            }
        }
        let staged = lane.borrow().resource_report();
        assert_eq!(staged.resident_weight_bytes, ROOT_PARAMS * 4);
        assert!(staged.pending_operations > 0);
        drop(task);
        lane.borrow().poll_retired_fences()?;
        let drained = lane.borrow().resource_report();
        assert_eq!(drained.pending_operations, 0);
        assert_eq!(drained.total_owned_bytes()?, 0);
    }
    Ok(())
}

#[test]
fn hidden_only_inputs_and_resident_limits_follow_bound_roles() -> Result<()> {
    let mut fixture = Fixture::text().classifier();
    fixture.config["vocab_size"] = json!(0);
    fixture.config["tie_word_embeddings"] = json!(false);
    fixture.tensors.remove("model.embed_tokens.weight");
    let model = load(fixture.source())?;
    assert_eq!(model.capabilities().inputs, ["embeddings"]);
    let mut session = model.open(SessionLimits { max_tokens: 1 })?;
    assert!(session.prefill(InputChunk::Tokens(vec![0])).is_err());
    assert!(session.classifier_mut().is_err());
    let output = run(
        &model,
        InputChunk::Embeddings(vec![vec![0.0, -0.5, 0.75, 0.25]]),
        OutputKind::Classes,
    )?;
    assert!(
        matches!(output, OutputChunk::Classes(values) if values.len()==3 && values.iter().any(|v| v.abs()>0.01))
    );
    Ok(())
}

#[test]
fn one_frame_ceiling_allows_expansion_but_not_a_second_text_token() -> Result<()> {
    let fixture = Fixture::text().predictor().codec();
    for bundle in [fixture.clone(), fixture.separate_decoder()] {
        let lane = backend();
        let policy = crate::session::BundleOptions {
            max_tokens: 1,
            ..options()
        };
        let model = finish_load(BundleLoadTask::new(
            Rc::clone(&lane),
            bundle.source(),
            policy,
        )?)?;
        assert_eq!(model.capabilities().max_tokens, 1);
        let mut view = model.open(SessionLimits { max_tokens: 1 })?;
        assert!(
            view.executor_mut()?
                .forward_tokens(None, vec![0, 1], crate::SequenceOutput::Scores)
                .is_err()
        );
        let output = run(&model, InputChunk::Codes(vec![vec![1, 3]]), OutputKind::Pcm)?;
        assert!(matches!(output, OutputChunk::Pcm {pcm,..} if pcm.len()==4));
        lane.borrow_mut().advance_generation()?;
        assert!(matches!(
            model.open(SessionLimits { max_tokens: 1 }),
            Err(ExecutorError::StaleBuffer)
        ));
    }
    Ok(())
}

#[test]
fn rejects_source_and_header_budgets_before_upload() {
    let lane = backend();
    for source in [Fixture::text().source(), gguf(Fixture::text(), None, false)] {
        let mut policy = options();
        policy.loader.max_header_bytes = 8;
        assert!(matches!(
            BundleLoadTask::new(Rc::clone(&lane), source, policy),
            Err(ExecutorError::ResourceLimit(_))
        ));
    }
    let mut policy = options();
    policy.loader.max_asset_bytes = 32;
    assert!(matches!(
        BundleLoadTask::new(Rc::clone(&lane), Fixture::text().source(), policy),
        Err(ExecutorError::ResourceLimit(_))
    ));
    assert_eq!(lane.borrow().resource_report().resident_weight_bytes, 0);
}

#[test]
fn direct_and_learned_features_bind_every_component() -> Result<()> {
    let direct = Fixture::text().direct();
    let row = direct.tensors["model.embed_tokens.weight"].1[8..12].to_vec();
    let model = load(direct.source())?;
    assert_eq!(
        scores(&model, InputChunk::Mel(vec![row]))?,
        scores(&model, InputChunk::Tokens(vec![2]))?
    );
    let mut learned = Fixture::text().audio();
    let input = InputChunk::Mel(vec![vec![0.3, -0.1, 0.7]; 12]);
    let full = load(learned.clone().source())?;
    let expected = scores(&full, input.clone())?;
    let Some((_, bias)) = learned.tensors.get_mut("audio.projector.linear2.bias") else {
        unreachable!()
    };
    bias[0] += 1.0;
    let altered = load(learned.source())?;
    assert_ne!(scores(&altered, input)?, expected);
    assert_eq!(
        full.open(SessionLimits { max_tokens: 64 })?
            .inference_work()
            .token_positions_processed,
        4
    );
    Ok(())
}

#[test]
fn inventory_unpacks_only_canonical_weights_including_nested_tower() -> Result<()> {
    let model = load(Fixture::text().codec().predictor_width(128).safe(&[
        (
            "predictor.sequence.model.layers.0.self_attn.q_proj.weight",
            "ternary-v1",
        ),
        (
            "predictor.sequence.model.layers.0.self_attn.k_proj.weight",
            "nf4-v1",
        ),
        (
            "predictor.sequence.model.layers.0.self_attn.v_proj.weight",
            "int8-v1",
        ),
    ]))?;
    let Some(inventory) = model.inventory() else {
        panic!("missing aggregate inventory")
    };
    let decoder = 4 * 4 + 10 * 4;
    let tower = 5 * 128 + 7 * 128 * 128;
    let predictor = (2 * 128 * 4 + 2 * 128) + 128 + 2 * 128 + 2 * 5 * 128 + 2 * 5 * 4;
    let expected = ROOT_PARAMS + tower + predictor + decoder;
    assert_eq!(inventory.parameter_count, expected);
    assert_eq!(inventory.formats.len(), 2);
    assert!(inventory.formats.contains(&StorageDType::F32));
    assert!(inventory.formats.contains(&StorageDType::F16));
    assert_eq!(inventory.packed.len(), 3);
    for scheme in [
        WeightFormat::TernaryV1,
        WeightFormat::Nf4V1,
        WeightFormat::Int8V1,
    ] {
        assert!(inventory.packed.contains(&scheme));
    }
    let uploaded = 4 * (expected - 3 * 128 * 128) + 128 * (32 + 64 + 128) + 3 * 128 * 4;
    // The unit RMS gain is resident but isn't a trainable parameter.
    assert_eq!(model.resident_bytes(), uploaded + 128 * 4);
    let frame = run(&model, InputChunk::Tokens(vec![2]), OutputKind::Codes)?;
    assert!(
        matches!(frame,OutputChunk::Codes(codes) if codes.len()==2 && codes.iter().all(|c| *c<4))
    );
    let standalone = load(Fixture::text().codec().source())?;
    assert_eq!(
        standalone.inventory().map(|i| i.parameter_count),
        Some(ROOT_PARAMS + decoder)
    );
    assert_eq!(standalone.resident_bytes(), (ROOT_PARAMS + decoder) * 4);
    let input = InputChunk::Codes(vec![vec![1, 3]]);
    let output = run(&standalone, input.clone(), OutputKind::Pcm)?;
    assert!(
        matches!(&output,OutputChunk::Pcm {pcm,sample_rate:8000} if pcm.len()==4 && pcm.iter().any(|v| *v!=0))
    );
    let separate = load(Fixture::text().codec().separate_decoder().source())?;
    assert_eq!(
        separate.resident_bytes(),
        standalone.resident_bytes() + (ROOT_PARAMS - 6 * 4) * 4
    );
    assert_eq!(run(&separate, input, OutputKind::Pcm)?, output);
    for model in [standalone, separate] {
        let work = model
            .open(SessionLimits { max_tokens: 64 })?
            .inference_work();
        assert_eq!(work.token_positions_processed, 2);
    }
    Ok(())
}

fn string(out: &mut Vec<u8>, text: &str) {
    out.extend((text.len() as u64).to_le_bytes());
    out.extend(text.as_bytes());
}

fn gguf_name(name: &str) -> String {
    let mut name = name
        .replace("model.embed_tokens", "token_embd")
        .replace("model.embedding_norm", "output_norm")
        .replace("model.layers.0.", "blk.0.");
    for (source, target) in [
        ("operator_norm", "attn_norm"),
        ("self_attn.q_layernorm", "attn_q_norm"),
        ("self_attn.k_layernorm", "attn_k_norm"),
        ("self_attn.q_proj", "attn_q"),
        ("self_attn.k_proj", "attn_k"),
        ("self_attn.v_proj", "attn_v"),
        ("self_attn.out_proj", "attn_output"),
        ("feed_forward.w1", "ffn_gate"),
        ("feed_forward.w2", "ffn_down"),
        ("feed_forward.w3", "ffn_up"),
    ] {
        name = name.replace(source, target);
    }
    name
}

fn metadata(width: u32, composed: bool, architecture: Option<&str>) -> Vec<(String, u32, Vec<u8>)> {
    let mut fields = Vec::new();
    for prefix in ["ordinary.", "ordinary.predictor.sequence."] {
        if !composed && prefix != "ordinary." {
            continue;
        }
        for (name, value) in [
            ("block_count", 1),
            ("embedding_length", width),
            ("context_length", 64),
            ("feed_forward_length", width),
            ("attention.head_count", 1),
            ("attention.head_count_kv", 1),
            ("rope.dimension_count", width),
        ] {
            fields.push((format!("{prefix}{name}"), 4, value.to_le_bytes().to_vec()));
        }
        for (name, value) in [
            ("rope.freq_base", 10_000.0_f32),
            ("attention.layer_norm_rms_epsilon", 1e-5),
        ] {
            fields.push((format!("{prefix}{name}"), 6, value.to_le_bytes().to_vec()));
        }
    }
    fields.push((
        "ordinary.vocab_size".into(),
        4,
        6_u32.to_le_bytes().to_vec(),
    ));
    if let Some(label) = architecture {
        let mut bytes = Vec::new();
        string(&mut bytes, label);
        fields.push(("general.architecture".into(), 8, bytes));
    }
    if composed {
        fields.push((
            "ordinary.predictor.sequence.vocab_size".into(),
            4,
            0_u32.to_le_bytes().to_vec(),
        ));
        fields.push(("ordinary.predictor.sequence.use_cache".into(), 7, vec![0]));
        for (name, value) in [
            ("predictor.codebook_count", 2_u32),
            ("predictor.vocab_size", 5),
            ("predictor.eos_code", 4),
            ("codec.codebook_count", 2),
            ("codec.codebook_size", 4),
            ("codec.fsq_dim", 2),
            ("codec.frame_stack", 2),
            ("codec.n_fft", 8),
            ("codec.hop_length", 2),
            ("codec.sample_rate", 8000),
        ] {
            fields.push((format!("ordinary.{name}"), 4, value.to_le_bytes().to_vec()));
        }
        let mut counts = 4_u32.to_le_bytes().to_vec();
        counts.extend(2_u64.to_le_bytes());
        counts.extend(1_u32.to_le_bytes());
        counts.extend(1_u32.to_le_bytes());
        fields.push(("ordinary.predictor.reveal_schedule".into(), 9, counts));
        let mut spectrum = Vec::new();
        string(&mut spectrum, "polar");
        fields.push(("ordinary.codec.spectrum".into(), 8, spectrum));
    }
    fields
}

type Tensors = std::collections::BTreeMap<String, (Vec<usize>, Vec<f32>)>;

fn stack_books(tensors: &mut Tensors, flat: bool) {
    for (stem, short) in [("codebook_embds", "embd"), ("out_embds", "out_embd")] {
        let mut combined = Vec::new();
        for book in 0..2 {
            let Some((_, table)) = tensors.remove(&format!("predictor.{stem}.{book}.weight"))
            else {
                unreachable!()
            };
            combined.extend(table);
        }
        let width = combined.len() / 10;
        let shape = if flat && stem == "out_embds" {
            vec![10, width]
        } else {
            vec![2, 5, width]
        };
        tensors.insert(format!("a.gen.code.{short}.weight"), (shape, combined));
    }
}

fn gguf(mut fixture: Fixture, architecture: Option<&str>, repack_int8: bool) -> BundleSource {
    let composed = fixture.config.get("predictor").is_some();
    let Ok(width) = u32::try_from(fixture.tensors["model.embedding_norm.weight"].1.len()) else {
        unreachable!()
    };
    if composed {
        stack_books(&mut fixture.tensors, false);
    }
    let (bytes, _) = gguf_file(fixture.tensors, metadata(width, composed, architecture));
    BundleSource::Gguf { bytes, repack_int8 }
}

fn gguf_file(tensors: Tensors, fields: Vec<(String, u32, Vec<u8>)>) -> (Vec<u8>, usize) {
    gguf_file_with_bf16(tensors, fields, None)
}

// Independent v3 writer. Wide inputs store exactly representable signed Q8_0 embedding rows.
fn gguf_file_with_bf16(
    tensors: Tensors,
    fields: Vec<(String, u32, Vec<u8>)>,
    bf16: Option<&str>,
) -> (Vec<u8>, usize) {
    let mut header = b"GGUF".to_vec();
    header.extend(3_u32.to_le_bytes());
    header.extend((tensors.len() as u64).to_le_bytes());
    header.extend((fields.len() as u64).to_le_bytes());
    for (name, dtype, bytes) in fields {
        string(&mut header, &name);
        header.extend(dtype.to_le_bytes());
        header.extend(bytes);
    }
    let mut data = Vec::new();
    for (name, (shape, values)) in tensors {
        data.resize(data.len().next_multiple_of(32), 0);
        let packed = shape.last() == Some(&128)
            && matches!(
                name.as_str(),
                "model.embed_tokens.weight"
                    | "a.gen.code.embd.weight"
                    | "a.gen.code.out_embd.weight"
            );
        string(&mut header, &gguf_name(&name));
        let Ok(rank) = u32::try_from(shape.len()) else {
            unreachable!()
        };
        header.extend(rank.to_le_bytes());
        for dim in shape.into_iter().rev() {
            header.extend((dim as u64).to_le_bytes());
        }
        let dtype = if packed {
            8_u32
        } else if bf16 == Some(name.as_str()) {
            30
        } else {
            0
        };
        header.extend(dtype.to_le_bytes());
        header.extend((data.len() as u64).to_le_bytes());
        if packed {
            for block in values.chunks_exact(32) {
                data.extend(0x2000_u16.to_le_bytes());
                data.extend(block.iter().map(|x| {
                    if *x < 0.0 {
                        129
                    } else if *x > 0.0 {
                        127
                    } else {
                        0
                    }
                }));
            }
        } else if dtype == 30 {
            data.extend(values.into_iter().flat_map(|value| {
                let [a, b, c, d] = value.to_le_bytes();
                assert_eq!([a, b], [0, 0], "fixture weight must be exactly BF16");
                [c, d]
            }));
        } else {
            data.extend(values.into_iter().flat_map(f32::to_le_bytes));
        }
    }
    header.resize(header.len().next_multiple_of(32), 0);
    let data_base = header.len();
    header.extend(data);
    (header, data_base)
}

#[test]
fn mixed_gguf_pointer_projects_promoted_weight() -> Result<()> {
    let bundle = |tensors, bf16| {
        let mut fields = metadata(4, false, None);
        let mut format = Vec::new();
        string(&mut format, "minifield.joint-pointer/1");
        fields.extend([
            ("ordinary.use_cache".into(), 7, vec![0]),
            ("ordinary.pointer_head.format".into(), 8, format),
            (
                "ordinary.pointer_head.projection_dim".into(),
                4,
                2_u32.to_le_bytes().to_vec(),
            ),
        ]);
        let (bytes, _) = gguf_file_with_bf16(tensors, fields, bf16);
        BundleSource::Gguf {
            bytes,
            repack_int8: false,
        }
    };
    let fixture = Fixture::text().pointer();
    let reference = load(bundle(fixture.tensors.clone(), None))?;
    let mixed = load(bundle(fixture.tensors, Some("pointer.start_query.weight")))?;
    assert!(mixed.inventory().is_some_and(|i| {
        i.formats.contains(&StorageDType::F32) && i.formats.contains(&StorageDType::BF16)
    }));
    assert_eq!(mixed.resident_bytes(), reference.resident_bytes());

    let input = InputChunk::Pointer(EncoderInput {
        token_ids: vec![0, 1, 2],
        segments: EncoderSegments::single(3)?,
        questions: vec![PointerQuestion {
            query_index: 0,
            option_indices: vec![1, 2],
            kind: PointerQuestionKind::Choice,
        }],
    });
    let output = run(&mixed, input.clone(), OutputKind::Pointers)?;
    assert!(
        matches!(&output, OutputChunk::Pointers(p) if (p.start[1]-p.start[2]).abs()>f32::EPSILON && p.tokens==3)
    );
    assert_eq!(output, run(&reference, input, OutputKind::Pointers)?);
    Ok(())
}

fn pair(fixture: Fixture, flat: bool, repack_int8: bool) -> (BundleSource, usize, usize) {
    let (root, mut media): (Tensors, Tensors) = fixture
        .tensors
        .into_iter()
        .partition(|(name, _)| name.starts_with("model.") || name.starts_with("a.gen.wav."));
    let Ok(width) = u32::try_from(root["model.embedding_norm.weight"].1.len()) else {
        unreachable!()
    };
    let (bytes, base) = gguf_file(root, metadata(width, false, Some("primary")));
    let codec = media.contains_key("codec.input_proj.weight");
    let predictor = media.contains_key("predictor.head_norm.weight");
    if predictor {
        stack_books(&mut media, flat);
    }
    let mut fields = metadata(128, true, Some("auxiliary"));
    fields.retain(|(name, _, _)| {
        name == "general.architecture"
            || (predictor && name.starts_with("ordinary.predictor."))
            || (codec
                && name.starts_with("ordinary.codec.")
                && !name.ends_with("spectrum")
                && !name.ends_with("sample_rate"))
    });
    let (companion, companion_base) = gguf_file(media, fields);
    let source = BundleSource::GgufPair {
        bytes,
        companion,
        config: codec.then(|| br#"{"codec":{"sample_rate":8000}}"#.to_vec()),
        repack_int8,
    };
    (source, base, companion_base)
}

fn framed_hash(parts: &[&[u8]]) -> [u8; 32] {
    let mut digest = Sha256::new();
    for part in parts {
        digest.update((part.len() as u64).to_le_bytes());
        digest.update(part);
    }
    digest.finalize().into()
}

#[test]
fn split_graph_hashes_all_sources_and_binds_file_local_offsets() -> Result<()> {
    let fixture = Fixture::text().codec();
    let (mut source, base, companion_base) = pair(fixture.clone(), false, false);
    let BundleSource::GgufPair {
        bytes,
        companion,
        config: Some(config),
        ..
    } = &mut source
    else {
        unreachable!()
    };
    bytes.extend([0x11, 0x22]);
    companion.extend([0x33, 0x44]);
    let expected_weights = framed_hash(&[bytes, companion]);
    let expected_config = framed_hash(&[&bytes[..base], &companion[..companion_base], config]);
    let model = load(source)?;
    assert_eq!(model.weights_hash(), expected_weights);
    assert_eq!(model.config_hash(), expected_config);
    assert_eq!(model.config().architecture.as_deref(), Some("primary"));
    let input = InputChunk::Codes(vec![vec![1, 3]]);
    assert_eq!(
        run(&model, input.clone(), OutputKind::Pcm)?,
        run(&load(fixture.source())?, input, OutputKind::Pcm)?
    );
    Ok(())
}

#[test]
fn split_graph_rejects_combined_limits_collisions_and_truncation_before_upload() -> Result<()> {
    let lane = backend();
    let fixture = Fixture::text().codec();
    let make = || pair(fixture.clone(), false, false);
    let (source, base, companion_base) = make();
    let BundleSource::GgufPair {
        bytes,
        companion,
        config: Some(config),
        ..
    } = &source
    else {
        unreachable!()
    };
    let total = (bytes.len() + companion.len() + config.len()) as u64;
    let mut exact = options();
    exact.loader.max_asset_bytes = total;
    exact.loader.max_header_bytes = (base + companion_base) as u64;
    exact.loader.max_tensors = fixture.tensors.len();
    let allocated = (bytes.capacity() + companion.capacity() + config.capacity()) as u64;
    exact.loader.max_retained_host_bytes = allocated + 10 * 4 * 4;
    for limit in 0..4 {
        let mut policy = exact;
        match limit {
            0 => policy.loader.max_asset_bytes -= 1,
            1 => policy.loader.max_header_bytes -= 1,
            2 => policy.loader.max_tensors -= 1,
            _ => policy.loader.max_retained_host_bytes -= 1,
        }
        assert!(matches!(
            BundleLoadTask::new(Rc::clone(&lane), make().0, policy),
            Err(ExecutorError::ResourceLimit(_))
        ));
    }
    let mut duplicate = fixture.clone();
    duplicate.tensors.insert(
        "a.gen.wav.tfm.in_proj.weight".into(),
        fixture.tensors["codec.input_proj.weight"].clone(),
    );
    assert!(matches!(
        BundleLoadTask::new(Rc::clone(&lane), pair(duplicate, false, false).0, options()),
        Err(ExecutorError::DuplicateName)
    ));
    assert!(matches!(
        BundleLoadTask::new(
            Rc::clone(&lane),
            pair(Fixture::text(), false, false).0,
            options()
        ),
        Err(ExecutorError::MissingRequiredTensor)
    ));
    let mut root_in_companion = make().0;
    if let BundleSource::GgufPair { companion, .. } = &mut root_in_companion {
        let mut extra = Tensors::new();
        extra.insert("output.weight".into(), (vec![6, 4], vec![0.0; 24]));
        *companion = gguf_file(extra, Vec::new()).0;
    }
    assert!(matches!(
        BundleLoadTask::new(Rc::clone(&lane), root_in_companion, options()),
        Err(ExecutorError::UnexpectedTensor)
    ));
    let mut truncated = make().0;
    if let BundleSource::GgufPair { companion, .. } = &mut truncated {
        companion.pop();
    }
    assert!(matches!(
        BundleLoadTask::new(Rc::clone(&lane), truncated, options()),
        Err(ExecutorError::OutOfBounds(_))
    ));
    assert_eq!(lane.borrow().resource_report().resident_weight_bytes, 0);
    let model = finish_load(BundleLoadTask::new(lane, source, exact)?)?;
    assert_eq!(model.resident_bytes(), (ROOT_PARAMS + 4 * 4 + 10 * 4) * 4);
    Ok(())
}

#[test]
fn gguf_rejects_spare_capacity_in_each_owned_input_before_upload() {
    let lane = backend();
    for oversized in 0..3 {
        let (mut source, _, _) = pair(Fixture::text().codec(), false, false);
        let BundleSource::GgufPair {
            bytes,
            companion,
            config: Some(config),
            ..
        } = &mut source
        else {
            unreachable!()
        };
        let mut policy = options();
        policy.loader.max_asset_bytes = (bytes.len() + companion.len() + config.len()) as u64;
        let inputs = [bytes, companion, config];
        let target = &mut *inputs[oversized];
        let len = target.len();
        target.resize(target.capacity() + 512, 0);
        target.truncate(len);
        // All other allocations fit, even alongside the largest decoded matrix.
        let allocated = inputs
            .iter()
            .map(|input| input.capacity() as u64)
            .sum::<u64>();
        policy.loader.max_retained_host_bytes = allocated - 1;
        assert!(matches!(
            BundleLoadTask::new(Rc::clone(&lane), source, policy),
            Err(ExecutorError::ResourceLimit(_))
        ));
    }
    let mut source = gguf(Fixture::text(), None, false);
    let BundleSource::Gguf { bytes, .. } = &mut source else {
        unreachable!()
    };
    bytes.reserve_exact(512);
    let mut policy = options();
    policy.loader.max_asset_bytes = bytes.len() as u64;
    // The allocation fits by itself, but not alongside the decoded embedding.
    policy.loader.max_retained_host_bytes = bytes.capacity() as u64 + 6 * 4 * 4 - 1;
    assert!(matches!(
        BundleLoadTask::new(Rc::clone(&lane), source, policy),
        Err(ExecutorError::ResourceLimit(_))
    ));
    assert_eq!(lane.borrow().resource_report().resident_weight_bytes, 0);
}

fn after_feedback(model: &Model) -> Result<Vec<f32>> {
    let mut session = model.open(SessionLimits { max_tokens: 4 })?;
    session.prefill(InputChunk::Tokens(vec![1, 2]))?;
    assert_eq!(step(&mut session)?, SessionStep::Prefilled);
    let frame = GenerateParams {
        output: OutputKind::Codes,
        sampling: Sampling::default(),
        max_steps: Some(1),
        advance: true,
        finish: false,
    };
    session.generate(frame)?;
    assert!(matches!(
        step(&mut session)?,
        SessionStep::Generated {
            chunk: Some(OutputChunk::Codes(_)),
            done: true
        }
    ));
    session.generate(GenerateParams {
        output: OutputKind::Logits,
        advance: false,
        ..frame
    })?;
    let SessionStep::Generated {
        chunk: Some(OutputChunk::Logits(values)),
        done: true,
    } = step(&mut session)?
    else {
        panic!("expected feedback logits")
    };
    Ok(values)
}

#[test]
fn quantized_books_repack_with_flat_or_rank_three_feedback_tables() -> Result<()> {
    let mut fixture = Fixture::wide(128).predictor_width(128);
    for (name, (_, values)) in &mut fixture.tensors {
        if name.starts_with("predictor.codebook_embds.")
            || name.starts_with("predictor.out_embds.")
            || name == "model.embed_tokens.weight"
        {
            for value in values {
                if *value != 0.0 {
                    *value = value.signum() * (127.0 / 128.0);
                }
            }
        }
    }
    let reference = load(fixture.clone().source())?;
    let expected = after_feedback(&reference)?;
    for (flat, repack) in [(true, false), (true, true), (false, true)] {
        let model = load(pair(fixture.clone(), flat, repack).0)?;
        let saving = if repack {
            (6 + 10 + 10) * (128 * 3 - 4)
        } else {
            0
        };
        assert_eq!(model.resident_bytes() + saving, reference.resident_bytes());
        let actual = after_feedback(&model)?;
        assert_eq!(actual.len(), expected.len());
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| (a - b).abs() <= 1e-4 * (1.0 + b.abs()))
        );
    }
    Ok(())
}

#[test]
fn split_graph_failure_or_cancel_never_publishes_partial_weights() -> Result<()> {
    let lane = backend();
    let new_load =
        |fixture| BundleLoadTask::new(Rc::clone(&lane), pair(fixture, false, false).0, options());
    let mut corrupt = Fixture::text().codec();
    if let Some((_, values)) = corrupt.tensors.get_mut("model.embedding_norm.weight") {
        values[0] = f32::NAN;
    }
    assert!(matches!(
        finish_load(new_load(corrupt)?),
        Err(ExecutorError::InvalidLayout(_))
    ));
    assert_eq!(lane.borrow().resource_report().resident_weight_bytes, 0);
    let mut task = new_load(Fixture::text().codec())?;
    // Both projections precede the root in canonical order.
    let media_bytes = (4 * 4 + 10 * 4) * 4;
    for _ in 0..50 {
        assert!(matches!(task.poll_step(), CompletionPoll::Pending));
        if lane.borrow().resource_report().resident_weight_bytes > media_bytes {
            break;
        }
    }
    assert!(lane.borrow().resource_report().resident_weight_bytes > media_bytes);
    task.cancel()?;
    assert!(matches!(
        task.poll_step(),
        CompletionPoll::Ready(Err(ExecutorError::Cancelled))
    ));
    assert_eq!(lane.borrow().resource_report().resident_weight_bytes, 0);
    Ok(())
}

#[test]
fn opaque_or_missing_metadata_and_repacked_q8_preserve_raw_scores() -> Result<()> {
    let mut root = Fixture::wide(128);
    let Some((_, embedding)) = root.tensors.get_mut("model.embed_tokens.weight") else {
        unreachable!()
    };
    for x in embedding {
        *x = (if *x < 0.0 { -127.0 } else { 127.0 }) / 128.0;
    }
    let safe = load(root.clone().source())?;
    let input = InputChunk::Tokens(vec![1, 5]);
    let reference = scores(&safe, input.clone())?;
    assert!(
        reference
            .windows(2)
            .any(|pair| (pair[0] - pair[1]).abs() > 0.1)
    );
    for (label, repack) in [(None, false), (Some("not-a-namespace"), true)] {
        let source = gguf(root.clone(), label, repack);
        let BundleSource::Gguf { bytes, .. } = &source else {
            unreachable!()
        };
        let expected_digest: [u8; 32] = Sha256::digest(bytes).into();
        let model = load(source)?;
        assert_eq!(model.weights_hash(), expected_digest);
        assert_eq!(model.config().architecture.as_deref(), label);
        assert_eq!(
            model.inventory().map(|i| i.parameter_count),
            safe.inventory().map(|i| i.parameter_count)
        );
        assert_eq!(
            model.resident_bytes(),
            if repack {
                safe.resident_bytes() - 6 * 128 * 3 + 6 * 4
            } else {
                safe.resident_bytes()
            }
        );
        let observed = scores(&model, input.clone())?;
        assert_eq!(observed.len(), 6);
        assert!(
            observed
                .iter()
                .zip(&reference)
                .all(|(a, b)| (a - b).abs() < 1e-4)
        );
    }
    Ok(())
}

#[test]
fn gguf_slices_and_polar_decoder_match_independent_safe_bundle() -> Result<()> {
    let mut fixture = Fixture::text().predictor().codec();
    fixture.config["codec"]["spectrum"] = json!("polar");
    fixture.tensors.insert(
        "codec.output_proj.bias".into(),
        (
            vec![10],
            vec![0.25, -0.5, 0.75, 0.1, 0., 0., 0., 0., 0., 0.],
        ),
    );
    fixture.config["architecture"] = json!("opaque");
    let safe = load(fixture.clone().source())?;
    let binary = load(gguf(fixture.clone(), None, false))?;
    assert_eq!(binary.inventory(), safe.inventory());
    assert_eq!(binary.resident_bytes(), safe.resident_bytes());
    assert_eq!(binary.capabilities().sample_rate, Some(8000));
    let input = InputChunk::Tokens(vec![0, 2]);
    let frame = run(&safe, input.clone(), OutputKind::Codes)?;
    assert_eq!(run(&binary, input.clone(), OutputKind::Codes)?, frame);
    let samples = run(&safe, input.clone(), OutputKind::Pcm)?;
    assert_eq!(run(&binary, input.clone(), OutputKind::Pcm)?, samples);
    assert!(
        matches!(&samples,OutputChunk::Pcm{pcm,..} if pcm.len()==4 && pcm.iter().any(|s| *s!=0))
    );
    let Some((_, output)) = fixture.tensors.get_mut("codec.output_proj.weight") else {
        unreachable!()
    };
    output.fill(0.0);
    let Some((_, bias)) = fixture.tensors.get_mut("codec.output_proj.bias") else {
        unreachable!()
    };
    bias.fill(0.0);
    assert_ne!(
        run(&load(fixture.source())?, input, OutputKind::Pcm)?,
        samples
    );
    Ok(())
}
