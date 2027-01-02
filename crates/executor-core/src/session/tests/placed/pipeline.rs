use super::super::{SessionStep, Stream, step};
use super::{
    CompletionPoll, CpuBackend, Delivery, ExecutorError, Fixture, H, InputChunk, LIMITS, Lanes,
    PlacedLoadTask, PlacementPolicy, ResidentModel, Sampling, complete, composed, lanes, load,
    open, options, peek, policy, prefill, reports, retire, source, token, until_ready,
};

// Three quanta (3, 3, 2), each with a different sequence of rows.
const IDS: [u32; 8] = [2, 0, 1, 0, 2, 2, 1, 0];

fn pair(lanes: &Lanes, fixture: Fixture, cut: usize) -> ResidentModel<CpuBackend> {
    complete(
        PlacedLoadTask::new(
            lanes.clone(),
            source(fixture.source(), Delivery::Exact),
            options(),
            PlacementPolicy {
                max_step_rows: 3,
                ..policy(cut)
            },
        )
        .expect("admit pair"),
    )
}

fn history(s: &Stream) -> &[u32] {
    s.state.prefix.as_ref().expect("prefix").token_history()
}

fn overlap(s: &mut Stream, lanes: &Lanes, input: InputChunk) {
    s.prefill(input).expect("queue pipeline");
    for _ in 0..128 {
        assert!(matches!(s.poll(), CompletionPoll::Pending));
        assert_eq!(s.position(), 1);
        assert_eq!(history(s), [1]);
        if reports(lanes).iter().all(|r| r.pending_operation_bytes > 0) {
            return;
        }
    }
    panic!("no concurrent lane readbacks");
}

fn finish(s: &mut Stream) -> minifield_engine_api::Result<SessionStep> {
    until_ready(|| {
        assert_eq!(s.position(), 1);
        assert_eq!(history(s), [1]);
        s.poll()
    })
}

#[test]
fn paired_prefill_overlaps_known_rows_and_matches_serial_continuation() {
    let fixture = composed(false);
    let serial = load(fixture.clone().source()).expect("single stage");
    let table = &fixture.tensors["model.embed_tokens.weight"].1;
    let rows = IDS.map(|id| {
        let start = id as usize * H;
        table[start..start + H].to_vec()
    });
    for (cut, input) in [
        (1, InputChunk::Tokens(IDS.to_vec())),
        (2, InputChunk::Embeddings(rows.into())),
    ] {
        let lanes = lanes(LIMITS);
        let model = pair(&lanes, fixture.clone(), cut);
        assert_eq!(model.placement().expect("placement").cut, cut);
        let mut actual = open(&model);
        let mut reference = open(&serial);
        for s in [&mut actual, &mut reference] {
            prefill(s, InputChunk::Tokens(vec![1]));
        }
        prefill(&mut reference, input.clone());
        overlap(&mut actual, &lanes, input);
        assert_eq!(finish(&mut actual), Ok(SessionStep::Prefilled));
        assert_eq!(actual.position(), 1 + IDS.len() as u64);
        assert_eq!(history(&actual), history(&reference));
        assert_eq!(peek(&mut actual), peek(&mut reference));
        assert_eq!(
            token(&mut actual, Sampling::default()),
            token(&mut reference, Sampling::default())
        );
        assert_eq!(history(&actual), history(&reference));
        assert_eq!(peek(&mut actual), peek(&mut reference));
    }
}

#[test]
fn paired_prefill_yields_to_a_waiter_without_publishing_partial_history() {
    let lanes = lanes(LIMITS);
    let model = pair(&lanes, composed(false), 1);
    let mut owner = open(&model);
    prefill(&mut owner, InputChunk::Tokens(vec![1]));
    let mut waiter = owner.fork().expect("independent cursor");
    let input = InputChunk::Tokens(IDS.repeat(3));
    overlap(&mut owner, &lanes, input.clone());
    waiter
        .prefill(InputChunk::Tokens(vec![2]))
        .expect("enqueue");

    let result = until_ready(|| {
        let poll = waiter.poll();
        if matches!(poll, CompletionPoll::Pending) {
            assert!(matches!(owner.poll(), CompletionPoll::Pending));
        }
        poll
    });
    assert_eq!(result, Ok(SessionStep::Prefilled));
    assert_eq!(history(&waiter), [1, 2]);
    assert_eq!(history(&owner), [1]);
    let serial = load(composed(false).source()).expect("single stage");
    let mut reference = open(&serial);
    prefill(&mut reference, InputChunk::Tokens(vec![1]));
    prefill(&mut reference, input);
    assert_eq!(finish(&mut owner), Ok(SessionStep::Prefilled));
    assert_eq!(history(&owner), history(&reference));
    assert_eq!(peek(&mut owner), peek(&mut reference));
}

#[test]
fn paired_prefill_rolls_back_both_lanes_and_releases_waiters() {
    for layer in [0, 1] {
        let lanes = lanes(LIMITS);
        let mut fixture = composed(false);
        // Only token 3 activates the overflowing router coordinate.
        let name = format!("model.layers.{layer}.feed_forward.router.weight");
        fixture.tensors.get_mut(&name).expect("router").1[H - 1] = f32::MAX;
        let model = pair(&lanes, fixture, 1);
        let mut owner = open(&model);
        prefill(&mut owner, InputChunk::Tokens(vec![1]));
        let before = peek(&mut owner);
        let mut waiter = owner.fork().expect("independent cursor");
        let baseline = reports(&lanes);
        let good = || InputChunk::Tokens(IDS.to_vec());
        overlap(&mut owner, &lanes, good());
        waiter.prefill(good()).expect("queue waiter");
        for _ in 0..32 {
            assert!(matches!(waiter.poll(), CompletionPoll::Pending));
            if waiter.waiting_for_stage() {
                break;
            }
        }
        assert!(waiter.waiting_for_stage());
        assert!(
            reports(&lanes)
                .iter()
                .all(|r| r.pending_operation_bytes > 0)
        );
        owner.cancel().expect("cancel both lanes");
        retire(&lanes, &model);
        assert_eq!(reports(&lanes), baseline);
        assert_eq!(owner.position(), 1);
        assert_eq!(history(&owner), [1]);
        assert_eq!(peek(&mut owner), before);
        assert_eq!(step(&mut waiter), SessionStep::Prefilled);
        let expected = peek(&mut waiter);
        let baseline = reports(&lanes);
        let mut abandoned = owner.fork().expect("temporary branch");
        overlap(&mut abandoned, &lanes, good());
        drop(abandoned);
        retire(&lanes, &model);
        assert_eq!(reports(&lanes), baseline);

        // CPU routing can fail before a readback exists. Fault the first
        // concurrent wave, then the next one after seeing both lanes live.
        // The last continuation also runs after the entry lane has drained.
        let faults: &[usize] = if layer == 0 { &[3, 6] } else { &[0, 3, 9] };
        for (wave, &index) in faults.iter().enumerate() {
            let mut bad = IDS.to_vec();
            bad.extend_from_slice(&IDS[..3]);
            bad[index] = 3;
            let input = InputChunk::Tokens(bad);
            if wave == 0 {
                owner.prefill(input).expect("queue first-wave fault");
            } else {
                overlap(&mut owner, &lanes, input);
            }
            assert!(matches!(
                finish(&mut owner),
                Err(ExecutorError::BackendFailure(_))
            ));
            retire(&lanes, &model);
            assert_eq!(reports(&lanes), baseline);
            assert_eq!(owner.position(), 1);
            assert_eq!(history(&owner), [1]);
            assert_eq!(peek(&mut owner), before);
            assert_eq!(peek(&mut waiter), expected);
        }
        prefill(&mut owner, good());
        assert_eq!(history(&owner), history(&waiter));
        assert_eq!(peek(&mut owner), expected);
    }
}
