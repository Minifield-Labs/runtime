use super::{
    fixture::{Assets, finish, first},
    *,
};
use minifield_backend_cuda::{CudaGraphStats, CudaOptions};
use minifield_engine_api::{
    KvBacking, KvLayout, KvOptions, KvPrecision, TokenChunk, TokenExecutor,
};
use minifield_executor_core::{
    InferenceWork, SequenceExecutor, SequencePrefix, WeightFormat, session::SessionLimits,
};
use std::{cell::RefCell, rc::Rc};

const GRAPH: CudaOptions = CudaOptions {
    decode_graph: true,
    int8_decode: false,
    int8_prefill: false,
};
type Device = Rc<RefCell<CudaBackend>>;
fn device(options: CudaOptions) -> Device {
    Rc::new(RefCell::new(
        CudaBackend::new_with_options(89, limits(), options).expect("native CUDA"),
    ))
}

impl Assets {
    fn geometry(
        format: WeightFormat,
        d: usize,
        window: Option<usize>,
        tied: bool,
        uniform_head: Option<f32>,
    ) -> Self {
        let mut layers = if window.is_some() {
            vec!["conv", "full_attention"]
        } else {
            vec!["conv", "conv"]
        };
        let window = window.unwrap_or_default();
        if window != 0 {
            layers.push("sliding_attention");
        }
        let config = serde_json::json!({
            "hidden_size":128,"intermediate_size":256,"num_attention_heads":if d==32 || d==96 {4} else {2},
            "num_key_value_heads":1,"head_dim":d,"conv_L_cache":3,"vocab_size":128,
            "num_hidden_layers":layers.len(),"layer_types":layers,"rope_theta":10000.,
            "sliding_window":window.max(1),"sliding_rope_theta":500.,"sliding_rope_dim":d/2,
            "norm_style":if window==0 {"pre_norm"} else {"sandwich_norm"},
            "qk_norm":d!=24 && d!=32,"attention_gate":window!=0,
            "norm_eps":1e-5,"block_norm_eps":1e-5,"dtype":"float32","tie_word_embeddings":tied,
            "max_position_embeddings":4096
        });
        Self::build(128, config.to_string().into_bytes(), format, uniform_head)
    }
}

struct Observation {
    history: Vec<u32>,
    logits: Vec<f32>,
    work: InferenceWork,
}

fn trajectory<B: EncoderOps + 'static>(
    assets: &Assets,
    backend: Rc<RefCell<B>>,
    graph: Option<&Device>,
    prompt: usize,
    paged: bool,
) -> Vec<Observation> {
    let ids: Vec<_> = (0..prompt).map(|i| (i * 17 % 128) as u32).collect();
    let max_tokens = prompt as u64 + 13;
    let model = assets.load(backend, max_tokens);
    let mut session = model.open(SessionLimits { max_tokens }).expect("session");
    let exec = session.executor_mut().expect("sequence");
    let initial = graph.map(|g| g.borrow().graph_stats());
    let mut prefix = finish(exec.prefill(TokenChunk::all(&ids)).expect("prompt"));
    assert_eq!(prefix.token_history(), ids);
    let mut states = Vec::new();
    let mut observe = |exec: &mut minifield_executor_core::SequenceExecutor<B>,
                       prefix: &minifield_executor_core::SequencePrefix<B>| {
        let logits = finish(exec.next_logits(prefix).expect("logits"));
        let sampled = first(&logits) as u32;
        assert_eq!(exec.sampled_token(prefix).expect("sample"), Some(sampled));
        assert_eq!(prefix.logical_length(), prefix.token_history().len() as u64);
        states.push(Observation {
            history: prefix.token_history().to_vec(),
            logits,
            work: exec.inference_work(),
        });
        sampled
    };
    let mut sample = observe(exec, &prefix);
    let mut retained = None;
    for i in 0..10 {
        let before = graph.map(|g| {
            let mut gpu = g.borrow_mut();
            if i == 0 {
                assert_eq!(
                    gpu.graph_stats().launches,
                    initial.as_ref().expect("baseline").launches
                );
            }
            // Fill and retire unrelated buffers from the same physical scratch buckets.
            let scratch = gpu
                .upload_f32(Shape::new(&[128]).expect("shape"), &[-7.; 128])
                .expect("scratch");
            assert_eq!(read(&*gpu, &scratch), [-7.; 128]);
            gpu.reset_dispatch_counts();
            gpu.graph_stats()
        });
        prefix = finish(exec.append_argmax(prefix).expect("owned step"));
        assert_eq!(prefix.token_history()[prompt + i], sample);
        sample = observe(exec, &prefix);
        if let (Some(g), Some(before)) = (graph, before) {
            let gpu = g.borrow();
            let after = gpu.graph_stats();
            if paged {
                assert_eq!(after.captures, before.captures);
                assert_eq!(after.launches, before.launches);
                assert_eq!(after.hits, before.hits);
                assert_eq!(after.control_updates, before.control_updates);
                assert_eq!(after.live_executables, 0);
                assert!(after.direct_launches > before.direct_launches);
                let counts = gpu.dispatch_counts();
                assert_eq!(counts["argmax_rows"], 1);
                assert!(!counts.keys().any(|k| k.starts_with("greedy_")));
                continue;
            }
            let capture = i == 0;
            assert_eq!(after.captures - before.captures, u64::from(capture));
            assert_eq!(after.hits - before.hits, u64::from(!capture));
            assert_eq!(after.launches - before.launches, 1);
            assert_eq!(after.control_updates - before.control_updates, 1);
            assert_eq!(after.direct_launches, before.direct_launches);
            assert_eq!(after.live_executables, 1);
            assert_eq!(
                after.destroyed - before.destroyed,
                u64::from(capture && i != 0)
            );
            assert_eq!(after.inventory, gpu.dispatch_counts());
            let nodes = &after.inventory;
            assert_eq!(nodes["causal_conv_fused"], 2);
            assert_eq!(nodes["argmax_rows"], 1);
            assert!(
                nodes
                    .keys()
                    .any(|k| matches!(*k, "greedy_gather" | "greedy_packed_gather"))
            );
            assert!(!nodes.contains_key("kv_append"));
            assert!(
                nodes
                    .keys()
                    .filter(|k| k.contains("linear") || k.contains("pair"))
                    .map(|k| nodes[k])
                    .sum::<u64>()
                    >= 6
            );
            let bytes = gpu.resource_report().total_owned_bytes().expect("bytes");
            if i == 7 {
                retained = Some(bytes);
            }
            if i > 7 {
                assert_eq!(Some(bytes), retained);
            }
        }
    }
    let snapshot = exec.snapshot_state(&prefix).expect("checkpoint");
    let saved = prefix.token_history().to_vec();
    let saved_logits = finish(exec.next_logits(&snapshot).expect("snapshot scores"));
    let launches = graph.map(|g| g.borrow().graph_stats().launches);
    let shared = finish(exec.append_argmax(prefix).expect("shared append"));
    observe(exec, &shared);
    drop(shared);
    let restored = exec.restore_state(&snapshot).expect("restore");
    let mut branch = finish(exec.fork(&restored).expect("deep fork"));
    branch = finish(
        exec.append_known(
            &branch,
            TokenChunk::masked(&[44, 0, 12], &[true, false, true]),
        )
        .expect("explicit"),
    );
    observe(exec, &branch);
    assert_eq!(saved, snapshot.token_history());
    assert_eq!(
        saved_logits,
        finish(exec.next_logits(&snapshot).expect("snapshot scores"))
    );
    assert_eq!(launches, graph.map(|g| g.borrow().graph_stats().launches));
    drop(restored);
    drop(snapshot);
    branch = finish(exec.append_argmax(branch).expect("resume"));
    observe(exec, &branch);
    assert_eq!(branch.logical_length(), max_tokens);
    assert!(matches!(
        exec.append_argmax(branch),
        Err(ExecutorError::OutOfBounds(_))
    ));
    if let (Some(g), Some(initial)) = (graph, initial) {
        let stats = g.borrow().graph_stats();
        assert_eq!(stats.live_executables, 0);
        assert_eq!(
            stats.captures - initial.captures,
            stats.destroyed - initial.destroyed
        );
    }
    states
}

fn compare(expected: &[Observation], got: &[Observation], approximate: bool) {
    assert_eq!(expected.len(), got.len());
    for (a, b) in expected.iter().zip(got) {
        assert_eq!(a.history, b.history);
        assert_eq!(a.work, b.work);
        assert_eq!(first(&a.logits), first(&b.logits));
        if approximate {
            assert_eq!(a.logits.len(), b.logits.len());
            for (&x, &y) in a.logits.iter().zip(&b.logits) {
                assert!((x - y).abs() <= 0.02 + 0.02 * x.abs());
            }
        } else {
            close(&a.logits, &b.logits);
        }
    }
}

#[test]
#[ignore = "requires real CUDA graphs"]
fn greedy_graph_state_and_topology() {
    use WeightFormat::{Dense, Int8V1, MixedV1, Nf4V1, TernaryV1};
    let graph = device(GRAPH);
    let direct = device(CudaOptions::default());
    let cpu = Rc::new(RefCell::new(CpuBackend::new(3, limits())));
    for (format, d, window, prompt, tied) in [
        (Int8V1, 64, 0, 253, false),
        (Dense, 24, 1, 4, false),
        (Dense, 96, 6, 3, false),
        (TernaryV1, 32, 3, 7, false),
        (Nf4V1, 128, 0, 4, true),
        (MixedV1, 64, 5, 7, false),
    ] {
        for topology in [Some(window), None] {
            let paged = topology.is_some();
            let assets = Assets::geometry(format, d, topology, tied, None);
            let a = trajectory(&assets, cpu.clone(), None, prompt, paged);
            let b = trajectory(&assets, direct.clone(), None, prompt, paged);
            let c = trajectory(&assets, graph.clone(), Some(&graph), prompt, paged);
            compare(&a, &c, false);
            compare(&b, &c, false);
            if !tied {
                assert!(
                    c[..11]
                        .windows(2)
                        .all(|s| first(&s[0].logits) != first(&s[1].logits))
                );
            }
            if format == Int8V1 {
                let options = CudaOptions {
                    int8_decode: true,
                    int8_prefill: true,
                    decode_graph: false,
                };
                let both = device(CudaOptions {
                    decode_graph: true,
                    ..options
                });
                let eager = trajectory(&assets, device(options), None, prompt, paged);
                let replay = trajectory(&assets, both.clone(), Some(&both), prompt, paged);
                if !paged {
                    let gpu = both.borrow();
                    let info = gpu.device_info();
                    if (info.compute_major, info.compute_minor) >= (8, 6) {
                        let nodes = gpu.graph_stats().inventory;
                        assert!(nodes.contains_key("int8_linear_dp4a"));
                        assert_eq!(nodes.get("packed_linear_gemv"), Some(&1));
                    }
                }
                compare(&eager, &replay, false);
                compare(&a, &replay, true);
                compare(&b, &replay, true);
            }
        }
    }
    assert_eq!(direct.borrow().graph_stats().launches, 0);
}

#[test]
#[ignore = "requires real CUDA graphs"]
fn stable_attention_graph_replays_across_split_boundary() -> minifield_engine_api::Result<()> {
    use minifield_engine_api::{GreedyDecision, GreedyStep};

    let mut gpu = CudaBackend::new_with_options(91, limits(), GRAPH)?;
    // Stable contiguous bindings remain valid graph inputs even though the
    // sequence executor cannot promise that lifetime for its paged KV cache.
    for dim in [24_u32, 32, 64, 96, 128] {
        let owner = Rc::new(());
        let width = dim as usize;
        let row = Shape::new(&[1, u64::from(dim)])?;
        let cache = Shape::new(&[260, u64::from(dim)])?;
        let spec = GqaSpec::new(1, 1, dim)?;
        let heads = PackedHeadSpec::new(1, dim)?;
        let rope = RotarySpec::new_partial(heads, 10000., dim)?;
        let gain = gpu.upload_f32(Shape::new(&[u64::from(dim)])?, &vec![1.; width])?;
        let mut embeddings = vec![0.; width * width];
        for i in 0..7 {
            embeddings[i * width + i + 1] = (256 << i) as f32;
        }
        let table = gpu.upload_f32(Shape::new(&[u64::from(dim); 2])?, &embeddings)?;
        let mut sampled = gpu.allocate_f32(Shape::new(&[1])?)?;
        let mut value = gpu.allocate_f32(row)?;
        let query = gpu.allocate_f32(row)?;
        let mut q = gpu.allocate_f32(row)?;
        let mut k = gpu.allocate_f32(row)?;
        let mut keys = gpu.allocate_f32(cache)?;
        let mut values = gpu.allocate_f32(cache)?;
        let mut logits = gpu.allocate_f32(row)?;
        let mut len = 253;
        let before = gpu.graph_stats();
        let mut sums = vec![0.; width];
        for token in 0..7_u32 {
            let position = u64::from(token) + 253;
            let step = GreedyStep::new(
                &owner, [1; 32], [2; 32], 260, position, token, dim, None, true, dim, 1,
            )?;
            let decision = gpu.try_greedy_step(step, &mut sampled, |b, sample| {
                b.gather_rows(&mut value, &table, TokenIds::Device(sample))?;
                b.qk_norm_rope(
                    &mut q,
                    &mut k,
                    &query,
                    &value,
                    &gain,
                    &gain,
                    &[position],
                    rope,
                    heads,
                    1e-5,
                )?;
                b.causal_gqa(
                    &mut logits,
                    &q,
                    &k,
                    &value,
                    &mut keys,
                    &mut values,
                    &mut len,
                    spec,
                )?;
                b.argmax(sample, &logits)
            })?;
            if token == 0 || (dim != 24 && token == 2) {
                assert_eq!(decision, GreedyDecision::Recorded);
            } else {
                assert_eq!(decision, GreedyDecision::Replayed);
                len += 1;
            }
            assert_eq!(position + 1, len);
            // Zero queries give a uniform distribution. Each newly gathered
            // value has a distinct winning column and twice the prior magnitude.
            sums[token as usize + 1] = (256 << token) as f32;
            let expected: Vec<_> = sums.iter().map(|&v| v / len as f32).collect();
            close(&expected, &read(&gpu, &logits));
            assert_eq!(read(&gpu, &sampled), [(token + 1) as f32]);
            let stats = gpu.graph_stats();
            assert_eq!(stats.inventory["kv_append"], 1);
            let kernel = if dim == 24 {
                "greedy_attention"
            } else if len < 256 {
                "greedy_attention_flash_warp"
            } else {
                "greedy_attention_flash_splitk"
            };
            assert_eq!(stats.inventory[kernel], 1);
            assert!(
                stats
                    .inventory
                    .keys()
                    .any(|k| k.starts_with("greedy_qk_norm_rope"))
            );
        }
        let after = gpu.graph_stats();
        let captures = 1 + u64::from(dim != 24);
        assert_eq!(after.captures - before.captures, captures);
        assert_eq!(after.hits - before.hits, 7 - captures);
        assert_eq!(after.launches - before.launches, 7);
        assert_eq!(after.control_updates - before.control_updates, 7);
        assert_eq!(after.direct_launches, before.direct_launches);
        drop(sampled);
        assert_eq!(gpu.graph_stats().live_executables, 0);
    }
    Ok(())
}

fn packed_backing(
    gpu: &CudaBackend,
    kv: KvOptions,
    capacity: u32,
    heads: u32,
) -> minifield_engine_api::Result<KvBacking> {
    let ops = gpu.kv_ops().expect("packed CUDA");
    let layout = KvLayout::new(capacity, 1, heads, 64)?;
    let full = ops.reserve(layout, kv)?;
    let sliding = KvLayout::new(capacity.min(128), 1, heads, 64)?.with_circular();
    let ring = ops.reserve(sliding, kv)?;
    let backing = ops.stats(&full)?.backing;
    assert_eq!(ops.stats(&ring)?.backing, backing);
    Ok(backing)
}

fn assert_eager(before: &CudaGraphStats, after: &CudaGraphStats) {
    assert_eq!(after.captures, before.captures);
    assert_eq!(after.hits, before.hits);
    assert_eq!(after.launches, before.launches);
    assert_eq!(after.control_updates, before.control_updates);
    assert!(after.direct_launches > before.direct_launches);
}

fn assert_packed_launch(before: &CudaGraphStats, after: &CudaGraphStats, capture: bool) {
    assert_eq!(after.captures - before.captures, u64::from(capture));
    assert_eq!(after.hits - before.hits, u64::from(!capture));
    assert_eq!(after.launches - before.launches, 1);
    assert_eq!(after.control_updates - before.control_updates, 1);
    assert_eq!(after.direct_launches, before.direct_launches);
    assert_eq!(after.live_executables, 1);
    assert_eq!(after.inventory["greedy_packed_gather"], 1);
    assert_eq!(after.inventory["causal_conv_fused"], 1);
    assert_eq!(after.inventory["greedy_kv_append_int8"], 2);
    assert_eq!(after.inventory["greedy_attention_flash_int8"], 2);
    assert_eq!(after.inventory["argmax_rows"], 1);
}

fn exact_scores(expected: &[f32], got: &[f32]) {
    close(expected, got);
    for (i, (a, b)) in expected.iter().zip(got).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "logit {i}");
    }
}

fn continue_branch(
    gpu: &Device,
    exec: &mut SequenceExecutor<CudaBackend>,
    direct: &mut SequenceExecutor<CudaBackend>,
    mut got: SequencePrefix<CudaBackend>,
    mut expected: SequencePrefix<CudaBackend>,
    replay: bool,
) -> minifield_engine_api::Result<()> {
    for step in 0..=3 {
        assert_eq!(got.token_history(), expected.token_history());
        assert_eq!(exec.sampled_token(&got)?, direct.sampled_token(&expected)?);
        exact_scores(
            &finish(direct.next_logits(&expected)?),
            &finish(exec.next_logits(&got)?),
        );
        if step == 3 {
            break;
        }
        let prior = gpu.borrow().graph_stats();
        got = finish(exec.append_argmax(got)?);
        let after = gpu.borrow().graph_stats();
        if replay {
            assert_packed_launch(&prior, &after, step == 0);
        } else {
            assert_eager(&prior, &after);
        }
        expected = finish(direct.append_argmax(expected)?);
    }
    Ok(())
}

#[test]
#[ignore = "requires native CUDA with graph support"]
fn paged_kv_declines_graph_and_restores_verified_branches() -> minifield_engine_api::Result<()> {
    use minifield_executor_core::VerifyReadout;
    let assets = Assets::geometry(WeightFormat::Int8V1, 64, Some(5), false, None);
    let prompt: Vec<_> = (0..63).map(|i| (i * 17) % 128).collect();
    let options = CudaOptions {
        int8_decode: true,
        int8_prefill: true,
        ..GRAPH
    };
    for precision in [KvPrecision::F32, KvPrecision::Int8G64] {
        let kv = KvOptions {
            precision,
            ..KvOptions::default()
        };
        let gpu = device(options);
        let eager = device(CudaOptions {
            decode_graph: false,
            ..options
        });
        let limits = SessionLimits { max_tokens: 96 };
        let packed = precision == KvPrecision::Int8G64;
        let replay = packed && packed_backing(&gpu.borrow(), kv, 96, 1)? == KvBacking::CudaVmm;
        let model = assets.load_with_kv(gpu.clone(), limits.max_tokens, kv);
        let control = assets.load_with_kv(eager, limits.max_tokens, kv);
        let mut session = model.open(limits)?;
        let mut reference = control.open(limits)?;
        let exec = session.executor_mut()?;
        let direct = reference.executor_mut()?;
        let mut p = finish(exec.prefill(TokenChunk::all(&prompt))?);
        let mut base = finish(direct.prefill(TokenChunk::all(&prompt))?);
        let sm = {
            let backend = gpu.borrow();
            let info = backend.device_info();
            (info.compute_major, info.compute_minor)
        };
        let before = gpu.borrow().graph_stats();
        gpu.borrow().reset_dispatch_counts();
        // Exclusive, unmasked owned appends on both sides of a page boundary.
        for i in 0..2 {
            let prior = gpu.borrow().graph_stats();
            p = finish(exec.append_argmax(p)?);
            let stats = gpu.borrow().graph_stats();
            if replay {
                assert_packed_launch(&prior, &stats, i == 0);
            } else {
                assert_eager(&prior, &stats);
                assert_eq!(stats.live_executables, 0);
            }
            base = finish(direct.append_argmax(base)?);
            assert_eq!(p.token_history(), base.token_history());
            exact_scores(
                &finish(direct.next_logits(&base)?),
                &finish(exec.next_logits(&p)?),
            );
        }
        let counts = gpu.borrow().dispatch_counts();
        assert_eq!(counts["argmax_rows"], 2);
        if replay {
            assert_eq!(counts["greedy_packed_gather"], 2);
            assert_eq!(counts["greedy_kv_append_int8"], 4);
            assert_eq!(counts["greedy_attention_flash_int8"], 4);
            assert!(!counts.contains_key("packed_gather"));
        } else {
            assert_eq!(counts["packed_gather"], 2);
            assert!(!counts.keys().any(|k| k.starts_with("greedy_")));
        }
        assert_eq!(
            counts.contains_key("attention_flash_int8"),
            packed && !replay
        );
        let snapshot = exec.snapshot_state(&p)?;
        let saved = finish(exec.next_logits(&snapshot)?);
        drop(p);
        for rows in [2, 11, 16] {
            let ids: Vec<_> = (0..rows).map(|i| (i * 19 + rows) % 128).collect();
            let restored = exec.restore_state(&snapshot)?;
            assert_eq!(saved, finish(exec.next_logits(&restored)?));
            let mut expected = direct.restore_state(&base)?;
            gpu.borrow().reset_dispatch_counts();
            // A known-token chunk appends one row at a time, even at the MMA
            // threshold. Compare with separate eager appends from the same base.
            let prior = gpu.borrow().graph_stats();
            let got = finish(exec.append_known(&restored, TokenChunk::all(&ids))?);
            assert_eager(&prior, &gpu.borrow().graph_stats());
            let launches = gpu.borrow().dispatch_counts();
            if sm >= (8, 6) {
                assert!(launches.contains_key("int8_pair_dp4a"));
                assert!(launches.contains_key("int8_linear_dp4a"));
            }
            assert!(!launches.contains_key("int8_pair_mma"));
            assert!(!launches.contains_key("int8_linear_mma"));
            for token in &ids {
                let input = TokenChunk::all(std::slice::from_ref(token));
                expected = finish(direct.append_known(&expected, input)?);
            }
            // The snapshot still pins the same append-compatible pools.
            continue_branch(&gpu, exec, direct, got, expected, false)?;
            assert_eq!(snapshot.token_history(), base.token_history());
            assert_eq!(saved, finish(exec.next_logits(&snapshot)?));
        }

        // Keep the first greedy sibling live. Every subsequent branch from
        // the snapshot must detach both pools before writing the same row.
        let restored = exec.restore_state(&snapshot)?;
        let original = direct.restore_state(&base)?;
        let prior = gpu.borrow().graph_stats();
        let sibling = finish(exec.append_argmax(restored)?);
        assert_eager(&prior, &gpu.borrow().graph_stats());
        let other = finish(direct.append_argmax(original)?);
        let sibling_scores = finish(direct.next_logits(&other)?);
        assert_eq!(sibling.token_history(), other.token_history());
        exact_scores(&sibling_scores, &finish(exec.next_logits(&sibling)?));

        let restored = exec.restore_state(&snapshot)?;
        let original = direct.restore_state(&base)?;
        let prior = gpu.borrow().graph_stats();
        let got = finish(exec.append_argmax(restored)?);
        assert_eager(&prior, &gpu.borrow().graph_stats());
        let expected = finish(direct.append_argmax(original)?);
        continue_branch(&gpu, exec, direct, got, expected, replay)?;
        for (rows, keep) in [(7, 2), (16, 11), (16, 16)] {
            let ids: Vec<_> = (0..rows).map(|i| (i * 19 + 7) % 128).collect();
            let restored = exec.restore_state(&snapshot)?;
            let mut expected = direct.restore_state(&base)?;
            gpu.borrow().reset_dispatch_counts();
            let prior = gpu.borrow().graph_stats();
            let got = if packed {
                // Packed caches cannot report a row-local numerical failure. Refusal
                // must be side-effect free, with the same eager branch still usable.
                assert!(matches!(
                    exec.verify_tokens(&restored, &ids, VerifyReadout::Scores),
                    Err(ExecutorError::Unsupported(_))
                ));
                assert!(gpu.borrow().dispatch_counts().is_empty());
                assert_eq!(saved, finish(exec.next_logits(&restored)?));
                let mut branch = restored;
                for token in &ids[..keep] {
                    let input = TokenChunk::all(std::slice::from_ref(token));
                    branch = finish(exec.append_known(&branch, input)?);
                    expected = finish(direct.append_known(&expected, input)?);
                }
                branch
            } else {
                let batch = finish(exec.verify_tokens(&restored, &ids, VerifyReadout::Scores)?);
                let launches = gpu.borrow().dispatch_counts();
                if sm >= (8, 6) {
                    assert!(launches.contains_key("int8_pair_dp4a"));
                    assert!(launches.contains_key("int8_linear_dp4a"));
                }
                assert!(!launches.contains_key("int8_pair_mma"));
                assert!(!launches.contains_key("int8_linear_mma"));
                for (i, token) in ids[..keep].iter().enumerate() {
                    expected = finish(direct.append_known(&expected, TokenChunk::all(&[*token]))?);
                    exact_scores(&finish(direct.next_logits(&expected)?), batch.scores(i)?);
                }

                finish(exec.commit_verified(batch, keep)?)
            };
            assert_eager(&prior, &gpu.borrow().graph_stats());
            continue_branch(&gpu, exec, direct, got, expected, replay)?;
            assert_eq!(snapshot.token_history(), base.token_history());
            assert_eq!(saved, finish(exec.next_logits(&snapshot)?));
            assert_eq!(sibling.token_history(), other.token_history());
            exact_scores(&sibling_scores, &finish(exec.next_logits(&sibling)?));
        }
        drop((snapshot, sibling));
        let after = gpu.borrow().graph_stats();
        // Two original steps, then three steps on each of four private branches.
        let captures = 5 * u64::from(replay);
        let hits = 9 * u64::from(replay);
        assert_eq!(after.captures - before.captures, captures);
        assert_eq!(after.hits - before.hits, hits);
        assert_eq!(after.launches - before.launches, captures + hits);
        assert_eq!(
            after.control_updates - before.control_updates,
            captures + hits
        );
        assert_eq!(after.destroyed - before.destroyed, captures);
        assert_eq!(after.live_executables, 0);
        assert!(after.direct_launches > before.direct_launches);
    }
    Ok(())
}

fn packed_scores(
    exec: &mut SequenceExecutor<CudaBackend>,
    prefix: &SequencePrefix<CudaBackend>,
    history: &[u32],
) -> minifield_engine_api::Result<Vec<f32>> {
    assert_eq!(prefix.logical_length(), history.len() as u64);
    assert_eq!(prefix.token_history(), history);
    let logits = finish(exec.next_logits(prefix)?);
    assert_eq!(logits.len(), 128);
    // first() also requires every score to be finite.
    assert_eq!(exec.sampled_token(prefix)?, Some(first(&logits) as u32));
    Ok(logits)
}

#[test]
#[ignore = "requires native CUDA with VMM and graph support"]
fn packed_hybrid_wrap_growth_and_fork() -> minifield_engine_api::Result<()> {
    const CHUNK: u64 = 2 << 20;
    let assets = Assets::packed();
    let kv = KvOptions {
        precision: KvPrecision::Int8G64,
        ..KvOptions::default()
    };
    let limits = SessionLimits { max_tokens: 974 };
    let gpu = device(GRAPH);
    let eager = device(CudaOptions::default());
    for backend in [&gpu, &eager] {
        assert_eq!(packed_backing(&backend.borrow(), kv, 974, 16)?, KV_BACKING);
    }
    let model = assets.load_with_kv(gpu.clone(), limits.max_tokens, kv);
    let control = assets.load_with_kv(eager.clone(), limits.max_tokens, kv);
    let mut session = model.open(limits)?;
    let mut reference = control.open(limits)?;
    let exec = session.executor_mut()?;
    let direct = reference.executor_mut()?;
    let mut history: Vec<_> = (0..890).map(|i| (i * 17 + 5) % 128).collect();
    let mut p = finish(exec.prefill(TokenChunk::all(&history))?);
    let mut base = finish(direct.prefill(TokenChunk::all(&history))?);
    let mut scores = packed_scores(direct, &base, &history)?;
    assert_eq!(packed_scores(exec, &p, &history)?, scores);
    assert_eq!(exec.inference_work(), direct.inference_work());

    let initial = gpu.borrow().graph_stats();
    assert_eq!(initial.launches, 0);
    let mut before = initial.clone();
    for position in 890..970 {
        let bytes = gpu.borrow().resource_report().cache_bytes;
        let prior = eager.borrow().graph_stats();
        gpu.borrow().reset_dispatch_counts();
        history.push(first(&scores) as u32);
        p = finish(exec.append_argmax(p)?);
        base = finish(direct.append_argmax(base)?);
        assert_eager(&prior, &eager.borrow().graph_stats());
        let after = gpu.borrow().graph_stats();
        let grow = position == 960;
        // The 128-row ring wraps at 896 without any rebinding. Fifteen
        // 135168-byte full pages fit before a second mapping is necessary.
        assert_packed_launch(&before, &after, position == 890 || grow);
        assert_eq!(after.inventory, gpu.borrow().dispatch_counts());
        assert_eq!(after.destroyed - before.destroyed, u64::from(grow));
        let full = if position < 960 { CHUNK } else { 2 * CHUNK };
        assert_eq!(after.packed_physical_bytes, [full, CHUNK]);
        if grow {
            // The replacement table has one more 64-bit page address.
            assert_eq!(
                gpu.borrow().resource_report().cache_bytes,
                bytes + CHUNK + 8
            );
        }
        scores = packed_scores(direct, &base, &history)?;
        assert_eq!(packed_scores(exec, &p, &history)?, scores, "at {position}");
        assert_eq!(exec.inference_work(), direct.inference_work());
        before = after;
    }
    assert_eq!(before.captures - initial.captures, 2);
    assert_eq!(before.hits - initial.hits, 78);
    assert_eq!(before.launches - initial.launches, 80);
    assert_eq!(before.control_updates - initial.control_updates, 80);
    assert_eq!(before.direct_launches, initial.direct_launches);
    assert_eq!(before.destroyed - initial.destroyed, 1);

    let snapshot = exec.snapshot_state(&p)?;
    let saved = direct.snapshot_state(&base)?;
    let saved_scores = scores.clone();
    // First the storage is shared. Then the new prefix is unique but
    // another live pin still shares its otherwise append-compatible pool.
    for _ in 0..2 {
        history.push(first(&scores) as u32);
        let prior = gpu.borrow().graph_stats();
        p = finish(exec.append_argmax(p)?);
        assert_eager(&prior, &gpu.borrow().graph_stats());
        base = finish(direct.append_argmax(base)?);
        scores = packed_scores(direct, &base, &history)?;
        assert_eq!(packed_scores(exec, &p, &history)?, scores);
        assert_eq!(exec.inference_work(), direct.inference_work());
    }

    // Keep the longer sibling live so the restored branch must detach
    // and copy initialized history, including rows written on replay.
    let restored = exec.restore_state(&snapshot)?;
    let original = direct.restore_state(&saved)?;
    let fork = finish(exec.fork(&restored)?);
    let other = finish(direct.fork(&original)?);
    let token = (history[970] + 1) % 128;
    let prior = gpu.borrow().graph_stats();
    let mut branch = finish(exec.append_known(&fork, TokenChunk::all(&[token]))?);
    assert_eager(&prior, &gpu.borrow().graph_stats());
    let mut expected = finish(direct.append_known(&other, TokenChunk::all(&[token]))?);
    assert_eq!(packed_scores(exec, &p, &history)?, scores);
    history.truncate(970);
    assert_eq!(packed_scores(exec, &snapshot, &history)?, saved_scores);
    assert_eq!(packed_scores(direct, &saved, &history)?, saved_scores);
    history.push(token);
    scores = packed_scores(direct, &expected, &history)?;
    assert_eq!(packed_scores(exec, &branch, &history)?, scores);
    assert_eq!(exec.inference_work(), direct.inference_work());
    drop((p, base, fork, other, restored, original, snapshot, saved));
    assert_eq!(gpu.borrow().graph_stats().live_executables, 0);

    for capture in [true, false] {
        history.push(first(&scores) as u32);
        let prior = gpu.borrow().graph_stats();
        branch = finish(exec.append_argmax(branch)?);
        assert_packed_launch(&prior, &gpu.borrow().graph_stats(), capture);
        expected = finish(direct.append_argmax(expected)?);
        scores = packed_scores(direct, &expected, &history)?;
        assert_eq!(packed_scores(exec, &branch, &history)?, scores);
        assert_eq!(exec.inference_work(), direct.inference_work());
    }
    drop(branch);
    let after = gpu.borrow().graph_stats();
    assert_eq!(after.live_executables, 0);
    assert_eq!(after.destroyed - initial.destroyed, 3);
    assert_eq!(eager.borrow().graph_stats().launches, 0);
    Ok(())
}

#[test]
#[ignore = "requires real CUDA graphs"]
fn greedy_graph_lifetime_and_masking() {
    let gpu = device(GRAPH);
    let model = Assets::new(128, 256, &["conv", "conv"]).load(gpu.clone(), 32);
    let mut session = model.open(SessionLimits { max_tokens: 32 }).expect("open");
    let e = session.executor_mut().expect("executor");
    let mut p = finish(e.prefill(TokenChunk::all(&[1, 3, 5])).expect("prompt"));
    p = finish(e.append_argmax(p).expect("capture"));
    let before = gpu.borrow().graph_stats();
    let unchanged = finish(
        e.append_known(&p, TokenChunk::all(&[]))
            .expect("empty append"),
    );
    assert_eq!(unchanged.token_history(), p.token_history());
    drop(unchanged);
    p = finish(
        e.append_argmax_masked(p, Rc::from([1_u64 << 22, 0]))
            .expect("mask"),
    );
    assert_eq!(e.sampled_token(&p).expect("sample"), Some(22));
    assert_eq!(gpu.borrow().graph_stats().launches, before.launches);
    p = finish(e.append_argmax(p).expect("consume masked token"));
    assert_eq!(p.token_history().last(), Some(&22));
    drop(p);
    for cancel in [true, false] {
        let p = finish(e.prefill(TokenChunk::all(&[12])).expect("prompt"));
        let p = finish(e.append_argmax(p).expect("capture"));
        let mut task = e.append_argmax(p).expect("replay");
        let hits = gpu.borrow().graph_stats().hits;
        for _ in 0..2 {
            assert!(matches!(task.poll_step(), CompletionPoll::Pending));
        }
        assert_eq!(gpu.borrow().graph_stats().hits, hits + 1);
        if cancel {
            task.cancel().expect("retire");
        }
        drop(task);
        finish(gpu.borrow().fence().expect("drain"));
        e.poll_retired().expect("retirement");
        assert_eq!(gpu.borrow().graph_stats().live_executables, 0);
        let report = gpu.borrow().resource_report();
        assert_eq!(report.pending_operations, 0);
        assert_eq!(report.pending_operation_bytes, 0);
    }
    let mut second = model
        .open(SessionLimits { max_tokens: 32 })
        .expect("second");
    let f = second.executor_mut().expect("lane");
    let mut first_lane = finish(e.prefill(TokenChunk::all(&[1])).expect("a"));
    let mut second_lane = finish(f.prefill(TokenChunk::all(&[8])).expect("b"));
    let before = gpu.borrow().graph_stats();
    for _ in 0..3 {
        first_lane = finish(e.append_argmax(first_lane).expect("a"));
        second_lane = finish(f.append_argmax(second_lane).expect("b"));
        assert_ne!(
            first_lane.token_history().last(),
            second_lane.token_history().last()
        );
    }
    let after = gpu.borrow().graph_stats();
    assert_eq!(after.captures - before.captures, 6);
    assert_eq!(after.hits, before.hits);
    gpu.borrow_mut().advance_generation().expect("generation");
    assert!(e.append_argmax(first_lane).is_err());
    assert!(f.append_argmax(second_lane).is_err());
    assert_eq!(gpu.borrow().graph_stats().live_executables, 0);
}

#[test]
#[ignore = "requires real CUDA graphs"]
fn greedy_graph_first_max_and_nonfinite_publication() {
    let gpu = device(GRAPH);
    // All output rows are identical. The balanced embedding of ID 1 gives a
    // finite tie. ID 0's all-positive embedding overflows only the second head.
    let tied = Assets::geometry(WeightFormat::Dense, 64, None, false, Some(0.01));
    let overflow = Assets::geometry(WeightFormat::Dense, 64, None, false, Some(4e36));
    let mut sessions = [&tied, &overflow].map(|a| {
        a.load(gpu.clone(), 16)
            .open(SessionLimits { max_tokens: 16 })
            .expect("open")
    });
    let [tie_session, overflow_session] = &mut sessions;
    let e = tie_session.executor_mut().expect("first model");
    let f = overflow_session
        .executor_mut()
        .expect("same shape, different bytes");
    let mut p = finish(e.prefill(TokenChunk::all(&[1])).expect("balanced"));
    for _ in 0..2 {
        p = finish(e.append_argmax(p).expect("finite tie"));
        assert_eq!(e.sampled_token(&p).expect("first maximum"), Some(0));
    }
    let q = finish(f.prefill(TokenChunk::all(&[1])).expect("balanced"));
    assert_eq!(f.sampled_token(&q).expect("first maximum"), Some(0));
    let before = gpu.borrow().graph_stats();
    let mut task = f.append_argmax(q).expect("capture overflow");
    let start = Instant::now();
    loop {
        assert!(start.elapsed() < Duration::from_secs(20));
        match task.poll_step() {
            CompletionPoll::Pending => std::thread::yield_now(),
            CompletionPoll::Ready(Err(ExecutorError::BackendFailure(message))) => {
                assert!(message.contains("non-finite logits"));
                break;
            }
            CompletionPoll::Ready(_) => panic!("nonfinite scores must prevent publication"),
        }
    }
    let after = gpu.borrow().graph_stats();
    assert_eq!(after.captures, before.captures + 1);
    assert_eq!(after.launches, before.launches + 1);
    assert_eq!(after.hits, before.hits);
    assert_eq!(after.live_executables, 0);
    p = finish(e.append_argmax(p).expect("resume original model"));
    assert_eq!(p.token_history(), [1, 0, 0, 0]);
    assert_eq!(gpu.borrow().graph_stats().captures, after.captures + 1);
}

#[test]
#[ignore = "requires real CUDA graphs"]
fn greedy_graph_memory_rejection_and_recovery() {
    let budget = ResourceLimits {
        max_allocation_bytes: 8 << 20,
        max_total_bytes: 8 << 20,
        max_pending_operations: 1,
    };
    let gpu = Rc::new(RefCell::new(
        CudaBackend::new_with_options(90, budget, GRAPH).expect("CUDA"),
    ));
    let model = Assets::new(128, 256, &["conv", "conv"]).load(gpu.clone(), 128);
    let mut session = model.open(SessionLimits { max_tokens: 128 }).expect("open");
    let e = session.executor_mut().expect("executor");
    let p = finish(e.prefill(TokenChunk::all(&[5, 7])).expect("prefill"));
    // Leave too little scratch to record both convolution layers. No graph or
    // pin may survive this rejected trace.
    let report = gpu.borrow().resource_report();
    let available =
        budget.max_total_bytes - report.total_owned_bytes().expect("bytes") + report.scratch_bytes;
    let hold = gpu
        .borrow_mut()
        .allocate_f32_classified(
            Shape::new(&[(available - 4096) / 4]).expect("shape"),
            AllocationClass::Cache,
        )
        .expect("pressure");
    let mut task = e.append_argmax(p).expect("owned append");
    assert!(matches!(task.poll_step(), CompletionPoll::Pending));
    assert!(matches!(
        task.poll_step(),
        CompletionPoll::Ready(Err(ExecutorError::ResourceLimit(_)))
    ));
    drop(task);
    drop(hold);
    // The discarded task submitted its own retirement fence. With a single
    // pending slot, drain that fence before requesting any new submissions.
    let start = Instant::now();
    while gpu.borrow().fence_retirement().has_unresolved() {
        assert!(start.elapsed() < Duration::from_secs(20));
        e.poll_retired().expect("retired trace");
        std::thread::yield_now();
    }
    finish(gpu.borrow().fence().expect("drain"));
    let stats = gpu.borrow().graph_stats();
    assert_eq!(
        (stats.captures, stats.launches, stats.live_executables),
        (0, 0, 0)
    );
    let p = finish(e.prefill(TokenChunk::all(&[5, 7])).expect("fresh prefill"));
    let p = finish(e.append_argmax(p).expect("capture after rejection"));
    let p = finish(e.append_argmax(p).expect("replay after rejection"));
    assert_eq!(gpu.borrow().graph_stats().hits, 1);
    drop(p);
    let report = gpu.borrow().resource_report();
    assert_eq!(report.pending_operations, 0);
    assert_eq!(report.pending_operation_bytes, 0);
    assert_eq!(report.cache_bytes, 0);
    assert_eq!(gpu.borrow().graph_stats().live_executables, 0);
}
