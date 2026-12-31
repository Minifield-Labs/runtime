//! Marked root appends and waveform publication have independent commit points.

use super::{
    BundleLoadTask, CompletionPoll, EncoderOps, Fixture, GenerateParams, InputChunk, OutputChunk,
    OutputKind, Rc, Sampling, Session, SessionStep, backend, complete, open, options, params, peek,
    prefill, step,
};
use std::cell::RefCell;

fn fixture() -> Fixture {
    let mut f = Fixture::text().synthesis();
    f.config["causal_synthesis"]["sequence"]["max_position_embeddings"] = 11.into();
    // Identity root. Project token 1 to +e0 and its neighbours to -e0.
    // Uniform attention sums these signs with -1.5 per BOS, up to a common
    // positive factor. Two positive marks force immediate EOS unless masked.
    for (name, (_, values)) in &mut f.tensors {
        if name.starts_with("model.") || name.starts_with("causal_synthesis.") {
            values.fill(if name.ends_with("norm.weight") {
                1.0
            } else {
                0.0
            });
        }
    }
    let mut set = |name: &str, index: usize, value: f32| {
        f.tensors.get_mut(name).expect("fixture tensor").1[index] = value;
    };
    set("model.embed_tokens.weight", 4, 1.0);
    set("model.embed_tokens.weight", 8, -1.0);
    set("model.embed_tokens.weight", 20, -1.0);
    set("causal_synthesis.conditioning.input.weight", 0, 1.0);
    set("causal_synthesis.conditioning.output.weight", 0, 1.0);
    set("causal_synthesis.conditioning.output.bias", 0, -0.5);
    set("causal_synthesis.conditioning.text.weight", 3 * 6 + 1, 1.0);
    let attention = "causal_synthesis.sequence.model.layers.0.self_attn";
    set(&format!("{attention}.v_proj.weight"), 0, 1.0);
    set(&format!("{attention}.v_proj.weight"), 1, -1.5);
    set(&format!("{attention}.out_proj.weight"), 0, 1.0);
    set("causal_synthesis.sequence.lm_head.weight", 7 * 6, 256.0);
    f
}

fn marked(tokens: &[u32], indices: &[u32]) -> InputChunk {
    InputChunk::ConditionedTokens {
        tokens: tokens.to_vec(),
        indices: indices.to_vec(),
    }
}

fn request(max: u64, min_steps: u32, finish: bool) -> GenerateParams {
    GenerateParams {
        sampling: Sampling {
            seed: Some(817),
            ..Sampling::default()
        },
        finish,
        ..params(OutputKind::ConditionedPcm { min_steps }, Some(max))
    }
}

fn wave<B: EncoderOps>(s: &mut Session<B>, req: GenerateParams, count: usize) -> Vec<i16> {
    let scores = peek(s);
    let position = s.position();
    s.generate(req).expect("admit unit");
    let samples = match step(s) {
        SessionStep::Generated {
            chunk: Some(OutputChunk::Pcm { pcm, sample_rate }),
            done: true,
        } => {
            assert_eq!(sample_rate, 7200);
            assert_eq!(pcm.len(), count);
            assert!(pcm.iter().any(|&x| x != 0));
            pcm
        }
        SessionStep::Generated {
            chunk: None,
            done: true,
        } if count == 0 => Vec::new(),
        other => panic!("unexpected publication: {other:?}"),
    };
    assert_eq!(s.position(), position);
    assert_eq!(peek(s), scores);
    samples
}

fn lifecycle<B: EncoderOps>(lane: Rc<RefCell<B>>) {
    let model = complete(BundleLoadTask::new(lane, fixture().source(), options()).expect("load"));
    let caps = model.capabilities();
    assert!(caps.inputs.contains(&"conditioned_tokens"));
    assert!(caps.outputs.contains(&"conditioned_pcm"));
    assert!(caps.outputs.contains(&"logits"));
    assert_eq!(caps.sample_rate, Some(7200));
    let mut s = open(&model);
    let first = request(5, 0, false);
    let middle = request(5, 5, false);
    let drain = request(0, 0, true);
    let short = request(3, 0, true);
    // ID 5 is a legal root token but outside the conditioning table.
    prefill(&mut s, marked(&[5, 1, 2], &[1]));
    prefill(&mut s, InputChunk::Tokens(vec![2]));
    prefill(&mut s, marked(&[5], &[]));
    let prefix = s.snapshot().expect("pending mark");
    for indices in [&[0, 0][..], &[1, 0], &[2]] {
        assert!(s.prefill(marked(&[1, 2], indices)).is_err());
    }
    assert!(s.prefill(marked(&[1, 5], &[1])).is_err());
    assert!(s.prefill(marked(&[1; 60], &[0])).is_err());
    assert_eq!(s.position(), 5);
    let mut child = s.fork_from_snapshot(prefix).expect("independent suffix");
    prefill(&mut child, marked(&[2], &[0]));
    // Negative sum: two returned draws plus two prefix codes, no delay pad.
    wave(&mut child, short, 4 * 36);
    prefill(&mut s, marked(&[2, 1, 5], &[1]));
    assert_eq!(s.position(), 8);
    let mut ordinary = open(&model);
    prefill(
        &mut ordinary,
        InputChunk::Tokens(vec![5, 1, 2, 2, 5, 2, 1, 5]),
    );
    assert_eq!(peek(&mut s), peek(&mut ordinary));
    for invalid in [
        GenerateParams {
            sampling: Sampling::default(),
            ..first
        },
        GenerateParams {
            max_steps: None,
            ..first
        },
        request(6, 0, false),
        middle,
        drain,
    ] {
        assert!(s.generate(invalid).is_err());
    }
    // Early EOS doesn't finish the turn. Prefix alone can't fill the lookahead.
    wave(&mut s, first, 0);
    assert!(s.generate(first).is_err());
    let mut buffered = s.fork().expect("buffered prefix");
    let silence = wave(&mut buffered, drain, 2 * 36);
    assert!(buffered.generate(drain).is_err());

    prefill(&mut s, marked(&[1, 2, 1], &[0, 2]));
    let mut changed = middle;
    changed.sampling.seed = Some(818);
    assert!(s.generate(changed).is_err());
    assert!(s.generate(first).is_err());
    let saved = s.snapshot().expect("buffer and new marks");
    let mut sibling = s.fork().expect("same marks");
    // Early EOS committed two marks and BOS. With two more marks queued,
    // six additional marks would leave no room for the next BOS.
    assert!(s.prefill(marked(&[2; 6], &[0, 1, 2, 3, 4, 5])).is_err());
    assert_eq!(s.position(), 11);
    s.generate(middle).expect("start masked unit");
    assert!(matches!(s.poll(), CompletionPoll::Pending));
    s.cancel().expect("discard unpublished unit");
    // Four returned draws release four codes, retaining two. Delay is one
    // pitch frame plus three decoder frames. The notch is three hops later.
    let head = wave(&mut s, middle, 4 * 36);
    assert_eq!(&head[..48], &[0; 48]);
    assert_eq!(head[48 + 36], 0);
    // Two marks, BOS and four fed codes leave exactly one position.
    assert!(s.prefill(marked(&[2], &[0])).is_err());
    assert_eq!(s.position(), 11);
    let tail = wave(&mut s, drain, 2 * 36 + 48);
    assert_eq!(wave(&mut sibling, middle, head.len()), head);
    assert_eq!(wave(&mut sibling, drain, tail.len()), tail);
    s.restore(saved).expect("restore active turn");
    assert_eq!(wave(&mut s, middle, head.len()), head);
    assert_eq!(wave(&mut s, drain, tail.len()), tail);
    assert!(s.generate(drain).is_err());
    prefill(&mut s, marked(&[1, 1], &[0, 1]));
    let mut fresh = short;
    fresh.sampling.seed = Some(819);
    assert_eq!(wave(&mut s, fresh, 2 * 36), silence);
    assert_eq!(s.position(), 13);
}

#[test]
fn duplex_wave_transactions() {
    lifecycle(backend());
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires native CUDA"]
fn duplex_wave_cuda() {
    let device = minifield_backend_cuda::CudaBackend::new(
        78,
        minifield_engine_api::ResourceLimits {
            max_allocation_bytes: 128 << 20,
            max_total_bytes: 512 << 20,
            max_pending_operations: 4096,
        },
    )
    .expect("native CUDA");
    let lane = Rc::new(RefCell::new(device));
    lifecycle(Rc::clone(&lane));
    let counts = lane.borrow().dispatch_counts();
    for name in [
        "relative_attention",
        "prefix_min_rows",
        "harmonic_source",
        "centered_waveform",
    ] {
        assert!(counts.get(name).is_some_and(|&n| n > 0), "{name}");
    }
}
