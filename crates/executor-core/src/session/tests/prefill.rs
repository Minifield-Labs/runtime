//! Compare isolated token appends with the unmerged resident-prefix schedule.

use super::{
    BundleLoadTask, EncoderOps, Fixture, InputChunk, Session, backend, complete, dense, hybrid,
    json, open, options, peek, prefill,
};

#[test]
fn ordinary_and_conditioned_prefills_keep_their_terminal_boundaries() {
    for (mut fixture, input) in [
        (Fixture::text(), InputChunk::Tokens(vec![2; 65])),
        (
            Fixture::text(),
            InputChunk::Embeddings(vec![vec![0.25; 4]; 65]),
        ),
        (
            Fixture::text().direct(),
            InputChunk::Mel(vec![vec![0.25; 4]; 65]),
        ),
        (
            Fixture::text().synthesis(),
            InputChunk::ConditionedTokens {
                tokens: vec![2; 65],
                indices: vec![31, 32, 64],
            },
        ),
        (
            Fixture::text().audio(),
            InputChunk::Mel(vec![vec![0.25; 3]; 520]),
        ),
    ] {
        fixture.config["max_position_embeddings"] = json!(96);
        if fixture.config["audio"]["sequence"].is_object() {
            fixture.config["audio"]["sequence"]["max_position_embeddings"] = json!(96);
        }
        let mut opts = options();
        opts.max_tokens = 96;
        let model = complete(BundleLoadTask::new(backend(), fixture.source(), opts).expect("load"));
        let mut session = open(&model);
        prefill(&mut session, input);
        assert_eq!(session.position(), 65);
        let root = session.graph.root().expect("root").inference_work();
        assert_eq!(
            (root.forward_passes, root.token_positions_processed),
            (3, 65)
        );
        assert!(peek(&mut session).iter().all(|x| x.is_finite()));
    }
}

// Keep the coefficient grid identical when one projection stays dense.
pub(super) fn signed_source(dense_role: Option<&str>) -> crate::session::BundleSource {
    let mut f = Fixture {
        config: json!(null),
        tensors: std::collections::BTreeMap::new(),
    };
    f.config = hybrid(
        &mut f,
        "",
        128,
        &["conv", "sliding_attention", "full_attention"],
    );
    f.config["max_position_embeddings"] = json!(1024);
    f.config["sliding_window"] = json!(37);
    f.config["head_dim"] = json!(64);
    f.config["num_attention_heads"] = json!(2);
    f.config["num_key_value_heads"] = json!(1);
    f.config["audio"] = json!({"mel_bins":128});
    dense(&mut f, "model.embed_tokens", &[64, 128], 0.0625);
    let mut names = Vec::new();
    if let Some(role) = dense_role {
        assert!(f.tensors.contains_key(role));
    }
    for (name, (shape, values)) in &mut f.tensors {
        if name.ends_with("layernorm.weight") {
            *shape = vec![64];
            *values = vec![1.0; 64];
        } else if name.ends_with("gate_proj.weight") {
            shape[0] = 2;
            values.truncate(2 * 128);
        }
        if shape.len() == 2 && name.starts_with("model.layers.") {
            if Some(name.as_str()) != dense_role {
                names.push(name.clone());
            }
            for (i, value) in values.iter_mut().enumerate() {
                let code = i16::try_from((i * 7 + i / 29 + name.len()) % 11).expect("small code");
                *value = f32::from(code - 5) / 64.0;
            }
        }
    }
    f.safe(
        &names
            .iter()
            .map(|name| (name.as_str(), "int8-v1"))
            .collect::<Vec<_>>(),
    )
}

pub(super) fn ids(n: usize) -> InputChunk {
    InputChunk::Tokens([2, 3, 1, 5, 0, 4, 1].into_iter().cycle().take(n).collect())
}

pub(super) fn bits<B: EncoderOps>(session: &mut Session<B>) -> Vec<u32> {
    let scores = peek(session);
    assert_eq!(scores.len(), 64);
    assert!(scores.iter().all(|x| x.is_finite()));
    assert!(scores.iter().any(|x| x.to_bits() != scores[0].to_bits()));
    scores.into_iter().map(f32::to_bits).collect()
}

#[cfg(target_os = "linux")]
mod native {
    use super::super::{
        CompletionPoll, Rc, ResidentModel, Sampling, SessionLimits, SessionStep, step, token,
    };
    use super::{
        BundleLoadTask, InputChunk, bits, complete, ids, open, options, prefill, signed_source,
    };
    use crate::session::PrefixSharing;
    use minifield_backend_cuda::CudaBackend;
    use minifield_engine_api::{AllocationClass, InferenceOps, ResourceLimits, Shape};
    use std::cell::RefCell;

    const BUDGET: u64 = 128 << 20;

    #[test]
    #[ignore = "requires native CUDA"]
    fn isolated_and_shared_appends_match_through_wrap_cancel_and_pressure() {
        let limits = ResourceLimits {
            max_total_bytes: BUDGET,
            max_allocation_bytes: BUDGET,
            max_pending_operations: 4096,
        };
        let gpu = CudaBackend::new(94, limits).expect("CUDA");
        let info = gpu.device_info();
        eprintln!("{info:?}");
        let wide = (info.compute_major, info.compute_minor) == (8, 6);
        let lane = Rc::new(RefCell::new(gpu));
        let mut opts = options();
        opts.max_tokens = 1024;
        let model = complete(
            BundleLoadTask::new(Rc::clone(&lane), signed_source(None), opts).expect("bundle"),
        );
        let limits = SessionLimits { max_tokens: 1024 };
        for (n, merged) in [
            (63, 2),
            (64, 2),
            (65, 2),
            (96, 2),
            (97, 3),
            (128, 3),
            (129, 3),
            (545, 10),
        ] {
            let mut ordinary = model
                .open_with_prefix_sharing(limits, PrefixSharing::Resident)
                .expect("resident");
            let mut joined = open(&model);
            let before = ordinary.inference_work();
            prefill(&mut ordinary, ids(n));
            let control = ordinary.inference_work().since(before);
            assert_eq!(control.forward_passes, n.div_ceil(32) as u64);
            let before = joined.inference_work();
            prefill(&mut joined, ids(n));
            let actual = joined.inference_work().since(before);
            let passes = if wide { merged } else { control.forward_passes };
            assert_eq!(actual.forward_passes, passes, "rows {n}");
            assert_eq!(actual.estimated_flops, control.estimated_flops);
            assert_eq!(joined.position(), n as u64);
            assert_eq!(bits(&mut joined), bits(&mut ordinary));
            assert_eq!(
                token(&mut joined, Sampling::default()),
                token(&mut ordinary, Sampling::default())
            );
            assert_eq!(bits(&mut joined), bits(&mut ordinary));
        }

        for chunk in [
            InputChunk::Embeddings(vec![vec![0.25; 128]; 65]),
            InputChunk::Mel(vec![vec![0.25; 128]; 65]),
        ] {
            let mut session = open(&model);
            let before = session.inference_work();
            prefill(&mut session, chunk);
            assert_eq!(session.inference_work().since(before).forward_passes, 3);
            assert_eq!(session.position(), 65);
        }

        cancel_between_slices(&lane, &model, wide);
        pressure_after_admission(&lane, &model);
    }

    fn cancel_between_slices(
        lane: &RefCell<CudaBackend>,
        model: &ResidentModel<CudaBackend>,
        wide: bool,
    ) {
        let mut parent = open(model);
        prefill(&mut parent, ids(480));
        let mut child = parent.fork().expect("child");
        let original = bits(&mut parent);
        child.prefill(ids(65)).expect("queue");
        lane.borrow().reset_dispatch_counts();
        assert!(matches!(child.poll(), CompletionPoll::Pending));
        assert!(matches!(child.poll(), CompletionPoll::Pending));
        // One FFN pair per layer and one K/V pair per attention layer.
        let counts = lane.borrow().dispatch_counts();
        assert_eq!(counts["packed_pair_mma"], if wide { 3 } else { 5 });
        child.cancel().expect("cancel after a bounded slice");
        assert_eq!(child.position(), 480);
        assert_eq!(bits(&mut child), original);
        assert_eq!(bits(&mut parent), original);
        prefill(&mut child, ids(65));
        assert_eq!(child.position(), 545);
        assert_eq!(bits(&mut parent), original);
    }

    fn pressure_after_admission(lane: &RefCell<CudaBackend>, model: &ResidentModel<CudaBackend>) {
        // Admit while the lane has space, then shrink the live allowance before
        // issue. The original three steps fit where the larger bound doesn't.
        let mut pressured = open(model);
        pressured.prefill(ids(65)).expect("admit");
        let before = pressured.inference_work();
        let live = lane
            .borrow()
            .admission_report()
            .expect("report")
            .total_owned_bytes()
            .expect("bytes");
        let pressure = lane
            .borrow_mut()
            .allocate_f32_classified(
                Shape::new(&[1, (BUDGET - live - (1 << 20)) / 4]).expect("shape"),
                AllocationClass::Cache,
            )
            .expect("live cache charge");
        assert!(matches!(step(&mut pressured), SessionStep::Prefilled));
        drop(pressure);
        assert_eq!(pressured.inference_work().since(before).forward_passes, 3);
        let mut fresh = open(model);
        prefill(&mut fresh, ids(65));
        assert_eq!(bits(&mut pressured), bits(&mut fresh));
    }
}
