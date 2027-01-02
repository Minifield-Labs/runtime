use super::*;

#[path = "../../tests/support/bundle.rs"]
mod bundle;
#[path = "../../tests/support/decoder.rs"]
mod decoder;
use bundle::{Bundle, WIDTH};

fn cpu_lane() -> Lane<CpuBackend> {
    let bytes = 64 << 20;
    let limits = ResourceLimits {
        max_total_bytes: bytes,
        max_allocation_bytes: bytes,
        max_pending_operations: 4096,
    };
    Lane::new(CpuBackend::new(51, limits), bytes, None)
}

fn execute(lane: &mut Lane<CpuBackend>, work: Work) -> Reply {
    lane.execute_reply(Device::Cpu, work)
        .unwrap_or_else(|error| panic!("lane accounting failed: {error:?}"))
}

#[test]
fn coalesces_only_at_live_feedback_and_publishes_text_in_that_turn()
-> Result<(), Box<dyn std::error::Error>> {
    let directory = super::Bundle::directory()?;
    let path = directory.0.join("dual");
    Bundle::decoder(true).save(&path)?;
    for output in [OutputKind::Codes, OutputKind::Pcm] {
        let mut lane = cpu_lane();
        let mut batches = 0;
        let mut feedback = 0;
        let mut published = 0;
        let mut grouped = false;
        let mut first_pair = true;
        crate::coordinator::drive_mixed(&path, output, |work| {
            let decode = matches!(work.action, Action::Decode(_));
            assert_eq!(decode, grouped, "only join at feedback, without waiting");
            if let Action::Decode(rows) = &work.action {
                assert_eq!(rows.len(), 2);
                assert!(rows[0].start.is_none());
                if first_pair {
                    first_pair = false;
                    assert_eq!(rows[1].start.map(|p| p.output), Some(OutputKind::Tokens));
                } else {
                    assert!(rows[1].start.is_none());
                }
            } else if let Action::Generate(params) = &work.action {
                assert_eq!(params.output, output, "text must not start privately");
            }
            let reply = execute(&mut lane, work);
            let count = lane
                .models
                .values()
                .map(|m| m.model.decode_batches())
                .sum::<u64>();
            match &reply.result {
                Ok(Outcome::Backbone) => {
                    feedback += 1;
                    grouped = true;
                }
                Ok(Outcome::Decode(rows)) => {
                    assert_eq!(rows.len(), 2);
                    assert_eq!(rows[0].joined, rows[1].joined);
                    grouped = rows[0].joined;
                    if grouped {
                        assert!(
                            rows.iter()
                                .all(|r| matches!(r.result, Ok(Outcome::Yielded)))
                        );
                    } else {
                        assert!(matches!(
                            rows[1].result,
                            Ok(Outcome::Step(SessionStep::Generated {
                                chunk: Some(OutputChunk::Token(_)),
                                ..
                            }))
                        ));
                        published += 1;
                        assert_eq!(count, published);
                    }
                }
                _ => assert!(!decode),
            }
            if decode {
                assert!((batches..=feedback).contains(&count));
            } else {
                assert_eq!(count, batches);
            }
            batches = count;
            reply
        });
        assert_eq!((feedback, batches, published), (2, 2, 2));
    }
    Ok(())
}

fn run(lane: &mut Lane<CpuBackend>, session: u64, mut action: Action) -> Outcome {
    for _ in 0..4096 {
        let work = Work {
            key: Key {
                client: 1,
                request: session,
            },
            session,
            action,
        };
        match execute(lane, work).result {
            Ok(Outcome::Yielded | Outcome::Backbone) => action = Action::Poll,
            Ok(outcome) => return outcome,
            Err(error) => panic!("unexpected row error: {error:?}"),
        }
    }
    panic!("lane did not complete");
}

#[test]
fn paired_waiter_does_not_displace_the_permit_owner() -> Result<(), Box<dyn std::error::Error>> {
    use minifield_executor_core::session::{PlacementPolicy, StageBudget};
    use minifield_native_bundle::PairAssets;

    let directory = super::Bundle::directory()?;
    let path = directory.0.join("placed");
    let mut bundle = Bundle::new(true, true);
    bundle.config["tie_word_embeddings"] = false.into();
    bundle.tensor("lm_head.weight", &[bundle::VOCAB, WIDTH]);
    bundle.save(&path)?;
    let limits = limits(64 << 20);
    let backends = [1, 2].map(|id| Rc::new(RefCell::new(CpuBackend::new(id, limits))));
    let policy = PlacementPolicy {
        budgets: [StageBudget::new(limits); 2],
        max_context_tokens: 8,
        max_step_rows: 8,
        cut: None,
    };
    let mut load = PairAssets::new(backends, &path, policy, None)?;
    let model = Rc::new(
        (0..4096)
            .find_map(|_| match load.poll_step() {
                CompletionPoll::Ready(result) => Some(result),
                CompletionPoll::Pending => None,
            })
            .ok_or("paired load stalled")??,
    );
    let cursor = || -> Result<_, ExecutorError> {
        let mut state = model.open(SessionLimits { max_tokens: 8 })?;
        state.prefill(InputChunk::Tokens(vec![1]))?;
        Ok(Cursor {
            model: Rc::clone(&model),
            state,
        })
    };
    let mut owner = cursor()?;
    let mut waiter = cursor()?;
    // Preparing the append is host work; the next poll actually requests the pair.
    assert!(matches!(owner.poll(true), Ok(Outcome::Pending)));
    assert!(matches!(owner.poll(true), Ok(Outcome::Pending)));
    assert!(matches!(waiter.poll(true), Ok(Outcome::Pending)));
    assert!(matches!(waiter.poll(true), Ok(Outcome::WaitingForStage)));
    for cursor in [&mut owner, &mut waiter] {
        let result = (0..128).find_map(|_| match cursor.poll(true) {
            Ok(Outcome::Pending) => None,
            result => Some(result),
        });
        assert!(matches!(
            result,
            Some(Ok(Outcome::Step(SessionStep::Prefilled)))
        ));
    }
    Ok(())
}

#[test]
fn coalescing_failed_admission_keeps_survivor_serial_and_reusable() -> io::Result<()> {
    let bundle = super::Bundle::new()?;
    let mut lane = cpu_lane();
    run(&mut lane, 0, bundle.load("root"));
    for (id, limit) in [(1, 8), (2, 1)] {
        run(&mut lane, id, open("root", limit));
        run(&mut lane, id, tokens(&[1]));
    }
    run(
        &mut lane,
        3,
        Action::Fork {
            source: 1,
            snapshot: None,
        },
    );
    let Outcome::Step(reference) = run(&mut lane, 3, generate()) else {
        panic!()
    };
    let Action::Generate(params) = generate() else {
        unreachable!()
    };
    let turns = [1, 2].map(|session| DecodeTurn {
        key: Key {
            client: 1,
            request: session,
        },
        session,
        start: Some(params),
    });
    let reply = execute(
        &mut lane,
        Work {
            key: turns[0].key,
            session: 1,
            action: Action::Decode(turns.into()),
        },
    );
    let Ok(Outcome::Decode(rows)) = reply.result else {
        panic!()
    };
    assert!(matches!(rows[1].result, Err(Fault::ResourceLimit)));
    assert!(rows.iter().all(|r| !r.joined));
    assert!(matches!(rows[0].result, Ok(Outcome::Yielded)));
    let first = run(&mut lane, 1, Action::Poll);
    assert!(matches!(first, Outcome::Step(step) if step == reference));
    assert!(matches!(
        run(&mut lane, 2, Action::Snapshot),
        Outcome::Snapshot(_)
    ));
    assert_eq!(lane.models["root"].model.decode_batches(), 0);
    Ok(())
}
