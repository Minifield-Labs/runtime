//! Compare shared appends with independent, same-device one-row forwards.

use super::super::{BatchInput, BatchReadout, BatchSlot, DecodeBatch};
use super::{
    Asset, CompletionPoll, CpuBackend, ForwardOutput, InferenceCompletion, RESOURCES, Rc,
    ResourceLimits, SequenceExecutor, SequenceOutput, SequencePrefix, TokenChunk, TokenExecutor,
    hybrid, load_stack, matrix, ready,
};
use crate::{InferenceWork, KvOptions, KvPrecision};
use minifield_engine_api::{
    DecodeBatchOps, ExecutorError, InferenceOps, Result, TokenChoiceExecutor,
};
use std::time::{Duration, Instant};

use BatchInput::{Embedding, Token};
use BatchReadout::{GreedyToken, Hidden, Logits, LogitsAndHidden};

const H: usize = 128;
const V: usize = 256;
const HEAD: u128 = (2 * H * V) as u128;

fn model<B: InferenceOps>(backend: B, asset: Asset, precision: KvPrecision) -> SequenceExecutor<B> {
    with_vocab(backend, asset, precision, V)
}

fn with_vocab<B: InferenceOps>(
    backend: B,
    asset: Asset,
    precision: KvPrecision,
    vocab: usize,
) -> SequenceExecutor<B> {
    let layers: &[&str] = if asset == Asset::Overflow {
        &["short_conv"]
    } else {
        &[
            "short_conv",
            "full_attention",
            "sliding_attention",
            "short_conv",
            "full_attention",
        ]
    };
    let config = serde_json::to_vec(&serde_json::json!({
        "hidden_size":H, "intermediate_size":H, "block_auto_adjust_ff_dim":false,
        "vocab_size":vocab, "tie_word_embeddings":asset != Asset::Overflow,
        "num_attention_heads":2, "num_key_value_heads":2, "head_dim":64, "conv_width":3,
        "sliding_window":5, "rope_theta":1_000_000.0, "rope_dim":64,
        "sliding_rope_theta":10000.0, "sliding_rope_dim":32, "norm_eps":0.00001,
        "norm_style":"sandwich_norm", "attention_gate":true,
        "qk_norm":(asset == Asset::Signed) != (precision == KvPrecision::F32),
        "num_hidden_layers":layers.len(), "layer_types":layers,
        "max_position_embeddings":144, "dtype":"float32"
    }))
    .expect("configuration");
    load_stack(
        backend,
        config,
        144,
        KvOptions {
            precision,
            ..KvOptions::default()
        },
        asset,
    )
}

fn finish<T: InferenceCompletion>(mut task: T) -> Result<T::Output> {
    let start = Instant::now();
    loop {
        if let CompletionPoll::Ready(result) = task.poll_step() {
            assert!(matches!(
                task.poll_step(),
                CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
            ));
            return result;
        }
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "completion stalled"
        );
    }
}

fn row<'a, B: InferenceOps>(
    executor: &'a SequenceExecutor<B>,
    prefix: Option<&'a SequencePrefix<B>>,
    input: BatchInput,
    readout: BatchReadout,
) -> BatchSlot<'a, B> {
    BatchSlot {
        executor,
        prefix,
        input,
        readout,
    }
}

fn serial<B: InferenceOps>(
    exec: &SequenceExecutor<B>,
    prefix: Option<&SequencePrefix<B>>,
    input: BatchInput,
) -> ForwardOutput<B> {
    let mode = SequenceOutput::ScoresAndHidden;
    let task = match input {
        Token(id) => exec.forward_tokens(prefix, vec![id], mode),
        Embedding(values) => exec.forward_embeddings(prefix, values, mode),
    };
    finish(task.expect("serial forward")).expect("serial output")
}

fn compare(expected: &[f32], actual: &[f32], exact: bool) {
    assert_eq!(expected.len(), actual.len());
    for (i, (&a, &b)) in expected.iter().zip(actual).enumerate() {
        assert!(a.is_finite() && b.is_finite());
        if exact {
            assert_eq!(a.to_bits(), b.to_bits(), "element {i}: {a} vs {b}");
        } else {
            assert!((a - b).abs() <= 1e-5, "element {i}: {a} vs {b}");
        }
    }
}

fn compare_row<B: InferenceOps>(
    exec: &SequenceExecutor<B>,
    readout: BatchReadout,
    expected: &ForwardOutput<B>,
    actual: &ForwardOutput<B>,
    exact: bool,
) {
    let hidden = matches!(readout, Hidden | LogitsAndHidden);
    let scores = matches!(readout, Logits | LogitsAndHidden);
    compare(
        if hidden { &expected.hidden } else { &[] },
        &actual.hidden,
        exact,
    );
    compare(
        if scores { &expected.scores } else { &[] },
        &actual.scores,
        exact,
    );
    let want = expected.prefix.as_ref().expect("serial prefix");
    let got = actual.prefix.as_ref().expect("shared prefix");
    assert_eq!(want.logical_length(), got.logical_length());
    assert_eq!(want.token_history(), got.token_history());
    assert_eq!(want.storage.continuous, got.storage.continuous);
    let deferred = matches!(readout, Hidden);
    assert_eq!(
        got.storage.sampled_id,
        if deferred {
            None
        } else {
            want.storage.sampled_id
        }
    );
    let before = exec.inference_work();
    let values = finish(exec.deferred_logits(got).expect("inspect")).expect("current scores");
    compare(&expected.scores, &values, exact);
    assert_eq!(
        exec.inference_work().since(before),
        InferenceWork {
            estimated_flops: if deferred {
                (2 * expected.hidden.len() * expected.scores.len()) as u128
            } else {
                0
            },
            ..InferenceWork::default()
        }
    );
    let next = serial(exec, Some(want), Token(12));
    let resumed = serial(exec, Some(got), Token(12));
    compare(&next.hidden, &resumed.hidden, exact);
    compare(&next.scores, &resumed.scores, exact);
    assert_eq!(
        next.prefix.expect("serial").storage.sampled_id,
        resumed.prefix.expect("resumed").storage.sampled_id
    );
}

fn prompts<B: InferenceOps>(owners: &[SequenceExecutor<B>]) -> Vec<ForwardOutput<B>> {
    [63, 64, 65, 64, 128]
        .into_iter()
        .enumerate()
        .map(|(i, n)| {
            let ids = (0..n)
                .map(|j| u32::try_from((i * 9 + j) % 31).expect("id"))
                .collect();
            finish(
                owners[i]
                    .forward_tokens(None, ids, SequenceOutput::Scores)
                    .expect("prompt"),
            )
            .expect("prefill")
        })
        .collect()
}

fn parity<B: DecodeBatchOps>(exec: &SequenceExecutor<B>, exact: bool) {
    let owners = [71, 72, 73, 74, 132].map(|cap| exec.limited_view(cap).expect("restricted view"));
    let bases = prompts(&owners);
    // (prefix index, continuous input, requested boundary). Vary compaction and order.
    let cases: &[&[(usize, bool, BatchReadout)]] = &[
        &[(0, true, Hidden), (2, true, Hidden)],
        // Window five retains two 64-row pages. Only the first append wraps.
        &[(4, false, LogitsAndHidden), (1, true, Hidden)],
        &[
            (2, false, GreedyToken),
            (1, false, LogitsAndHidden),
            (0, false, Logits),
        ],
        &[
            (1, true, Hidden),
            (0, false, Logits),
            (3, true, Hidden),
            (2, false, LogitsAndHidden),
        ],
    ];
    for &case in cases {
        let input = |i: usize, continuous| {
            if continuous {
                Embedding((0..H).map(|j| matrix(i * H + j, 0.07)).collect())
            } else {
                Token(u32::try_from(i + 2).expect("id"))
            }
        };
        let count = exec.decode_batches();
        let before = exec.inference_work();
        let reference: Vec<_> = case
            .iter()
            .map(|&(i, continuous, _)| {
                serial(&owners[i], bases[i].prefix.as_ref(), input(i, continuous))
            })
            .collect();
        let mut expected = exec.inference_work().since(before);
        expected.estimated_flops -=
            HEAD * case.iter().filter(|(_, _, r)| matches!(r, Hidden)).count() as u128;
        assert_eq!(exec.decode_batches(), count);
        let slots = case
            .iter()
            .map(|&(i, continuous, output)| {
                row(
                    &owners[i],
                    bases[i].prefix.as_ref(),
                    input(i, continuous),
                    output,
                )
            })
            .collect();
        let before = exec.inference_work();
        let results = finish(DecodeBatch::start(slots).expect("group")).expect("completion");
        assert_eq!(results.len(), case.len());
        assert_eq!(exec.inference_work().since(before), expected);
        for ((&(i, continuous, output), want), result) in case.iter().zip(&reference).zip(results) {
            let owner = &owners[i];
            if matches!(output, GreedyToken) {
                // Dense weights repeat every 13 rows, signed weights every 39.
                assert!(
                    want.prefix
                        .as_ref()
                        .expect("tie")
                        .storage
                        .sampled_id
                        .expect("winner")
                        < 39
                );
            }
            compare_row(
                owner,
                output,
                want,
                &result.expect("independent row"),
                exact,
            );
            let source = bases[i].prefix.as_ref().expect("base");
            compare(
                &bases[i].scores,
                &finish(owner.deferred_logits(source).expect("source")).expect("unchanged"),
                exact,
            );
            let replay = serial(owner, Some(source), input(i, continuous));
            compare(&want.scores, &replay.scores, exact);
            compare(&want.hidden, &replay.hidden, exact);
        }
        assert_eq!(exec.decode_batches(), count + 1);
    }
}

fn abandon_reader<B: DecodeBatchOps>(exec: &SequenceExecutor<B>, exact: bool) {
    let first = serial(exec, None, Token(3));
    let base = first.prefix.as_ref().expect("base");
    let before = exec.decode_batches();
    let mut other = exec.deferred_logits(base).expect("independent reader");
    assert!(matches!(other.poll_step(), CompletionPoll::Pending));
    let held = exec
        .resource_report()
        .expect("reader")
        .pending_operation_bytes;
    let mut group = DecodeBatch::start(vec![
        row(exec, Some(base), Token(9), Logits),
        row(exec, Some(base), Token(2), Hidden),
    ])
    .expect("overlap");
    group.pause_first_reader();
    let start = Instant::now();
    loop {
        assert!(matches!(group.poll_step(), CompletionPoll::Pending));
        let report = exec.resource_report().expect("in flight");
        if report.pending_operation_bytes >= held + (4 * V) as u64 {
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "no shared reader"
        );
    }
    drop(group);
    compare(
        &first.scores,
        &finish(other).expect("independent result"),
        exact,
    );
    loop {
        exec.poll_retired().expect("retirement");
        let report = exec.resource_report().expect("retired");
        if report.pending_operations == 0 && report.pending_operation_bytes == 0 {
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "abandoned reader retained"
        );
    }
    let hidden = finish(
        exec.forward_tokens(Some(base), vec![2], SequenceOutput::Hidden)
            .expect("smaller read"),
    )
    .expect("replay");
    compare(
        &serial(exec, Some(base), Token(2)).hidden,
        &hidden.hidden,
        exact,
    );
    assert_eq!(exec.decode_batches(), before + 1);
}

fn matrix_cases<B: DecodeBatchOps>(backend: impl Fn() -> B, exact: bool) {
    for asset in [Asset::Dense, Asset::Signed] {
        for precision in [KvPrecision::F32, KvPrecision::Int8G64] {
            let exec = model(backend(), asset, precision);
            parity(&exec, exact);
            abandon_reader(&exec, exact);
        }
    }
}

#[test]
fn decode_rows_parity() {
    matrix_cases(|| CpuBackend::new(1, RESOURCES), true);
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
const NATIVE: ResourceLimits = ResourceLimits {
    max_allocation_bytes: 128 << 20,
    max_total_bytes: 512 << 20,
    max_pending_operations: 32,
};

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires native Metal"]
fn decode_rows_metal() {
    matrix_cases(
        || minifield_backend_metal::MetalBackend::new(1, NATIVE).expect("Metal"),
        false,
    );
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires native CUDA"]
fn decode_rows_cuda() {
    use minifield_backend_cuda::{CudaBackend, CudaOptions};
    let backend = |int8_decode| {
        CudaBackend::new_with_options(
            1,
            NATIVE,
            CudaOptions {
                int8_decode,
                ..CudaOptions::default()
            },
        )
        .expect("CUDA")
    };
    matrix_cases(|| backend(false), false);
    for precision in [KvPrecision::F32, KvPrecision::Int8G64] {
        parity(&model(backend(true), Asset::Signed, precision), false);
    }
}

// Orthogonal unit inputs leave the residual stream unchanged. Coordinate 0 overflows
// only in the head, coordinate 2 in the backbone, and real tokens use coordinate 1.
pub(super) fn overflow_value(name: &str, i: usize) -> f32 {
    match name {
        "model.embed_tokens.weight" if i % H == 1 => 1.0,
        "lm_head.weight" if i == 0 => f32::MAX,
        "lm_head.weight" if i == H + 1 => 2.0,
        "lm_head.weight" if i == 2 * H + 1 => 1.0,
        "model.layers.0.conv.in_proj.weight" if i == 2 => f32::MAX,
        _ => 0.0,
    }
}

type Exec = SequenceExecutor<CpuBackend>;
type Prefix = SequencePrefix<CpuBackend>;

fn axis(index: usize) -> BatchInput {
    let mut values = vec![0.0; H];
    values[index] = 1.0;
    Embedding(values)
}

fn admission() {
    let exec = hybrid(3);
    let other = hybrid(3);
    let limited = exec.limited_view(1).expect("limited");
    let full = serial(&limited, None, Token(7))
        .prefix
        .expect("at capacity");
    let good = || row(&exec, None, Token(1), LogitsAndHidden);
    let wrong = || row(&exec, Some(&full), Token(1), Logits);
    let bad = || row(&exec, None, Token(64), Hidden);
    assert!(!exec.shares_decode_model(&other));
    assert!(DecodeBatch::start(vec![good(), row(&other, None, Token(2), Hidden)]).is_err());
    assert!(DecodeBatch::start(vec![good()]).is_err());
    assert!(DecodeBatch::start((0..5).map(|_| good()).collect()).is_err());
    let before = exec.inference_work();
    let none = ready(
        DecodeBatch::start(vec![
            bad(),
            wrong(),
            row(&exec, None, Embedding(vec![0.0; 15]), Hidden),
            row(&exec, None, Embedding(vec![f32::NAN; 16]), Logits),
        ])
        .expect("invalid slots"),
    );
    assert_eq!(none.len(), 4);
    assert!(none.iter().all(Result::is_err));
    assert_eq!(exec.inference_work(), before);
    let ceiling = || row(&limited, Some(&full), Token(2), Hidden);
    let mut one =
        ready(DecodeBatch::start(vec![ceiling(), good(), wrong()]).expect("single survivor"));
    assert_eq!(one.len(), 3);
    assert!(matches!(one[0], Err(ExecutorError::OutOfBounds(_))));
    assert!(matches!(one[2], Err(ExecutorError::WrongBackend)));
    let want = serial(&exec, None, Token(1));
    compare_row(
        &exec,
        LogitsAndHidden,
        &want,
        &one.remove(1).expect("survivor"),
        true,
    );
    assert_eq!(exec.decode_batches(), 0);
    let rows = ready(
        DecodeBatch::start(vec![
            ceiling(),
            good(),
            bad(),
            row(&exec, None, Token(9), Hidden),
        ])
        .expect("compact"),
    );
    assert_eq!(rows.len(), 4);
    assert!(rows[0].is_err() && rows[2].is_err());
    compare_row(
        &exec,
        LogitsAndHidden,
        &want,
        rows[1].as_ref().expect("first"),
        true,
    );
    compare_row(
        &exec,
        Hidden,
        &serial(&exec, None, Token(9)),
        rows[3].as_ref().expect("last"),
        true,
    );
    assert_eq!(exec.decode_batches(), 1);
    assert_eq!(full.token_history(), [7]);
}

fn masked(exec: &mut Exec, source: &Prefix) -> Result<Prefix> {
    let mut words = vec![u64::MAX; V / 64];
    words[0] &= !(1 << 1);
    finish(exec.append_known_masked(source, TokenChunk::all(&[]), Rc::from(words))?)
}

fn numerical_isolation(exec: &mut Exec) {
    let first = serial(exec, None, Token(3));
    let base = first.prefix.as_ref().expect("source");
    assert_eq!(base.storage.sampled_id, Some(1));
    let serial_peer = serial(exec, Some(base), Token(4));
    for coordinate in [0, 2] {
        let rows = ready(
            DecodeBatch::start(vec![
                row(exec, Some(base), Token(4), Hidden),
                row(exec, Some(base), Token(4), Logits),
                row(exec, Some(base), axis(coordinate), LogitsAndHidden),
                row(exec, Some(base), Token(4), GreedyToken),
            ])
            .expect("overflow between peers"),
        );
        assert_eq!(rows.len(), 4);
        assert!(matches!(rows[2], Err(ExecutorError::BackendFailure(_))));
        for (i, mode) in [(0, Hidden), (1, Logits), (3, GreedyToken)] {
            compare_row(
                exec,
                mode,
                &serial_peer,
                rows[i].as_ref().expect("healthy"),
                true,
            );
        }
    }
    deferred_isolation(exec, base, &serial_peer);
}

fn deferred_isolation(exec: &mut Exec, base: &Prefix, serial_peer: &ForwardOutput<CpuBackend>) {
    let mut rows = ready(
        DecodeBatch::start(vec![
            row(exec, Some(base), axis(0), Hidden),
            row(exec, Some(base), Token(4), Hidden),
        ])
        .expect("defer both"),
    )
    .into_iter()
    .map(|r| r.expect("hidden").prefix.expect("prefix"));
    let overflow = rows.next().expect("overflow");
    let peer = rows.next().expect("peer");
    let ids = [2, 1, 2, 0];
    assert!(matches!(
        finish(exec.next_logits(&overflow).expect("lazy full")),
        Err(ExecutorError::BackendFailure(_))
    ));
    exec.poll_retired().expect("projection retirement");
    assert!(matches!(
        exec.choice_logits(&overflow, &ids),
        Err(ExecutorError::BackendFailure(_))
    ));
    exec.poll_retired().expect("choice retirement");
    assert!(matches!(
        masked(exec, &overflow),
        Err(ExecutorError::BackendFailure(_))
    ));
    exec.poll_retired().expect("resample retirement");
    compare(
        &serial_peer.scores,
        &ready(exec.next_logits(&peer).expect("healthy full")),
        true,
    );
    compare(
        &ids.map(|i| serial_peer.scores[i as usize]),
        &ready(exec.choice_logits(&peer, &ids).expect("ordered gather")),
        true,
    );
    let materialized = serial_peer.prefix.as_ref().expect("materialized");
    let expected = masked(exec, materialized).expect("serial masked");
    let before = exec.inference_work();
    let got = masked(exec, &peer).expect("deferred masked");
    assert_eq!(
        exec.inference_work().since(before),
        InferenceWork {
            estimated_flops: HEAD,
            ..InferenceWork::default()
        }
    );
    for prefix in [&expected, &got] {
        assert_eq!(prefix.storage.sampled_id, Some(2));
        assert_eq!(prefix.token_history(), [3, 4]);
        assert_eq!(prefix.logical_length(), 2);
    }
    let a = ready(exec.append_argmax(expected).expect("serial append"));
    let b = ready(exec.append_argmax(got).expect("deferred append"));
    assert_eq!(b.token_history(), [3, 4, 2]);
    compare(
        &ready(exec.next_logits(&a).expect("serial")),
        &ready(exec.next_logits(&b).expect("resumed")),
        true,
    );
    assert_eq!(overflow.token_history(), [3]);
    assert_eq!(peer.token_history(), [3, 4]);
    assert_eq!(peer.storage.sampled_id, None);
    assert_eq!(base.token_history(), [3]);
    assert_eq!(materialized.storage.sampled_id, Some(1));
}

fn mixed(exec: &Exec, source: &Prefix) -> DecodeBatch<CpuBackend> {
    DecodeBatch::start(vec![
        row(exec, Some(source), Token(4), Hidden),
        row(exec, Some(source), Token(8), Logits),
    ])
    .expect("mixed read sizes")
}

fn retirement(exec: &Exec) {
    let first = serial(exec, None, Token(3));
    let base = first.prefix.as_ref().expect("source");
    let fork = exec.snapshot_state(base).expect("fork");
    let baseline = exec.resource_report().expect("baseline");
    for polls in 0..=2 {
        for cancel in [false, true] {
            let mut reader = exec.deferred_logits(base).expect("unrelated reader");
            assert!(matches!(reader.poll_step(), CompletionPoll::Pending));
            let mut group = mixed(exec, base);
            group.pause_first_reader();
            for _ in 0..polls {
                assert!(matches!(group.poll_step(), CompletionPoll::Pending));
            }
            let active = exec.resource_report().expect("active");
            if polls > 0 {
                assert_eq!(active.pending_operations, 2);
            }
            if polls == 2 {
                assert_eq!(active.pending_operation_bytes, 2 * V as u64 * 4);
            }
            if cancel {
                group.cancel().expect("cancel");
                assert!(matches!(group.poll_step(), CompletionPoll::Ready(Err(_))));
            }
            drop(group);
            exec.poll_retired().expect("retirement");
            let held = exec.resource_report().expect("remaining reader");
            assert_eq!(held.pending_operations, 1);
            assert_eq!(held.pending_operation_bytes, V as u64 * 4);
            compare(&first.scores, &ready(reader), true);
            let idle = exec.resource_report().expect("idle");
            assert_eq!(idle.pending_operations, 0);
            assert_eq!(idle.pending_operation_bytes, 0);
            assert_eq!(idle.cache_bytes, baseline.cache_bytes);
            assert_eq!(idle.staged_branch_bytes, 0);
            let replay = serial(exec, Some(&fork), Token(4));
            assert_eq!(replay.prefix.expect("replay").token_history(), [3, 4]);
            compare(&first.scores, &replay.scores, true);
        }
    }
}

fn pair(exec: &Exec, base: &Prefix, second: BatchReadout) -> DecodeBatch<CpuBackend> {
    DecodeBatch::start(vec![
        row(exec, Some(base), Token(5), Logits),
        row(exec, Some(base), Token(8), second),
    ])
    .expect("two independent rows")
}

fn compact_pressure() {
    const LIMIT: u64 = 16 << 20;
    const WIDE: usize = 8192;
    const ROW_BYTES: u64 = WIDE as u64 * 4;
    let limits = ResourceLimits {
        max_allocation_bytes: LIMIT,
        max_total_bytes: LIMIT,
        max_pending_operations: 1,
    };
    let exec = with_vocab(
        CpuBackend::new(1, limits),
        Asset::Overflow,
        KvPrecision::F32,
        WIDE,
    );
    let first = serial(&exec, None, Token(3));
    let base = first.prefix.as_ref().expect("base");
    let mut group = pair(&exec, base, Logits);
    group.pause_first_reader();
    assert!(matches!(group.poll_step(), CompletionPoll::Pending));
    let recorded = exec.resource_report().expect("recorded");
    // Fill the remaining budget while recording is fenced. Even releasing every
    // activation other than the compact logits cannot buy one host result.
    assert!((2 * ROW_BYTES..3 * ROW_BYTES).contains(&recorded.scratch_bytes));
    let words = (LIMIT - recorded.total_owned_bytes().expect("live")) / 4;
    let filler = exec
        .context
        .backend
        .borrow_mut()
        .allocate_f32(minifield_engine_api::Shape::new(&[words]).expect("shape"))
        .expect("pressure");
    assert!(matches!(group.poll_step(), CompletionPoll::Pending));
    assert_eq!(
        exec.resource_report()
            .expect("one reader")
            .pending_operation_bytes,
        ROW_BYTES
    );
    let rows = ready(group);
    drop(filler);
    assert_eq!(exec.decode_batches(), 1);
    assert_eq!(rows.len(), 2);
    for (result, id) in rows.into_iter().zip([5, 8]) {
        let expected = serial(&exec, Some(base), Token(id));
        compare_row(
            &exec,
            Logits,
            &expected,
            &result.expect("private read"),
            true,
        );
    }
    assert_eq!(base.token_history(), [3]);
}

fn failed_completion(exec: &Exec, base: &Prefix, second: BatchReadout) {
    let mut group = pair(exec, base, second);
    group.pause_first_reader();
    for _ in 0..2 {
        assert!(matches!(group.poll_step(), CompletionPoll::Pending));
    }
    let width = if second == Logits { 2 } else { 1 };
    assert_eq!(
        exec.resource_report()
            .expect("active read")
            .pending_operation_bytes,
        width * u64::from(exec.config().vocab_size) * 4
    );
    group
        .reject_readback()
        .expect("native result allocation failure");
    let results = ready(group);
    assert_eq!(results.len(), 2);
    if second == Logits {
        compare_row(
            exec,
            Logits,
            &serial(exec, Some(base), Token(5)),
            results[0].as_ref().expect("matrix split"),
            true,
        );
    } else {
        assert!(matches!(results[0], Err(ExecutorError::ResourceLimit(_))));
    }
    compare_row(
        exec,
        second,
        &serial(exec, Some(base), Token(8)),
        results[1].as_ref().expect("independent peer"),
        true,
    );
}

#[test]
fn decode_rows_retirement_pressure() {
    compact_pressure();
    let exec = hybrid(3);
    let first = serial(&exec, None, Token(3));
    let base = first.prefix.as_ref().expect("base");
    let initial = exec.resource_report().expect("baseline");
    let mut group = pair(&exec, base, Logits);
    group.reject_cache_copy();
    assert!(matches!(group.poll_step(), CompletionPoll::Pending));
    assert_eq!(
        exec.resource_report()
            .expect("copy fence")
            .pending_operations,
        1
    );
    let results = ready(group);
    assert_eq!(exec.decode_batches(), 0);
    assert_eq!(results.len(), 2);
    for (result, id) in results.into_iter().zip([5, 8]) {
        let expected = serial(&exec, Some(base), Token(id));
        compare_row(&exec, Logits, &expected, &result.expect("narrowed"), true);
    }
    failed_completion(&exec, base, Logits);
    failed_completion(&exec, base, Hidden);
    exec.poll_retired().expect("retire");
    let idle = exec.resource_report().expect("idle");
    assert_eq!(idle.pending_operations, 0);
    assert_eq!(idle.pending_operation_bytes, 0);
    assert_eq!(idle.cache_bytes, initial.cache_bytes);
    assert_eq!(idle.staged_branch_bytes, 0);
    compare(
        &first.scores,
        &ready(exec.deferred_logits(base).expect("source still usable")),
        true,
    );
}

fn constrained() {
    const LIMIT: u64 = 2 << 20;
    let limits = ResourceLimits {
        max_allocation_bytes: LIMIT,
        max_total_bytes: LIMIT,
        max_pending_operations: 1,
    };
    let exec = model(
        CpuBackend::new(1, limits),
        Asset::Overflow,
        KvPrecision::F32,
    );
    let first = serial(&exec, None, Token(3));
    let base = first.prefix.as_ref().expect("base");
    let rows = ready(mixed(&exec, base));
    assert_eq!(rows.len(), 2);
    let hidden = rows[0].as_ref().expect("small read");
    assert_eq!(hidden.hidden.len(), H);
    compare(&first.hidden, &hidden.hidden, true);
    compare(
        &first.scores,
        &rows[1].as_ref().expect("large read").scores,
        true,
    );
    // Permit exactly the projection destination, not a second copy for CPU readback.
    let owned = exec
        .resource_report()
        .expect("live")
        .total_owned_bytes()
        .expect("total");
    let words = (LIMIT - owned) / 4 - V as u64;
    let filler = exec
        .context
        .backend
        .borrow_mut()
        .allocate_f32(minifield_engine_api::Shape::new(&[words]).expect("shape"))
        .expect("pressure");
    let deferred = hidden.prefix.as_ref().expect("deferred");
    assert!(matches!(
        finish(exec.deferred_logits(deferred).expect("lazy")),
        Err(ExecutorError::ResourceLimit(_))
    ));
    drop(filler);
    exec.poll_retired().expect("read rejection");
    compare(
        &first.scores,
        &ready(exec.deferred_logits(deferred).expect("recovery")),
        true,
    );
    assert_eq!(base.token_history(), [3]);
    // Exhaust the only submission slot: unfenced work must quarantine, not publish.
    let mut reader = exec.deferred_logits(base).expect("hold slot");
    assert!(matches!(reader.poll_step(), CompletionPoll::Pending));
    assert!(finish(mixed(&exec, base)).is_err());
    drop(reader);
    assert!(exec.restore_state(base).is_err());
}

#[test]
fn decode_rows_retirement() {
    admission();
    let mut exec = model(
        CpuBackend::new(1, RESOURCES),
        Asset::Overflow,
        KvPrecision::F32,
    );
    numerical_isolation(&mut exec);
    retirement(&exec);
    constrained();
}
