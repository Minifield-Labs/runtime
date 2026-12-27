#![allow(clippy::expect_used)]
mod support;

use minifield_executor_core::session::Sampling;
use minifield_text_generation::{
    GenerationError, NeverCancel, StopReason, SuffixDraftConfig, VerifiedEvent, VerifiedRequest,
    VerifiedResult, generate_verified, generate_verified_from_pending, generate_verified_task,
    generate_verified_with_state,
};
use std::{
    cell::Cell,
    task::{Context, Poll, Waker},
};
use support::{Target, cycle, load, open, serial, stepped};

fn request(prompt_ids: &[u32]) -> VerifiedRequest<'_> {
    VerifiedRequest {
        prompt_ids,
        stop_token_ids: &[],
        max_context_tokens: 8192,
        max_output_tokens: 34,
        sampling: Sampling::default(),
        draft: Some(SuffixDraftConfig {
            proposal_limit: 15,
            history_capacity: 256,
            consensus_min_single: None,
            digit_token_base: None,
        }),
    }
}

fn run(
    ex: &mut Target,
    r: &VerifiedRequest<'_>,
    rng: &mut u64,
    ids: &mut Vec<u32>,
) -> Result<VerifiedResult, GenerationError> {
    generate_verified(ex, r, rng, None, &mut NeverCancel, &mut |ev, _| {
        if let VerifiedEvent::Token(id) = ev {
            ids.push(id);
        }
    })
}

fn parity(ex: &mut Target, r: &VerifiedRequest<'_>, stream: &mut u64) -> VerifiedResult {
    let mut expected = Vec::new();
    let mut reference = *stream;
    let reason = serial(ex, r, &mut reference, &mut expected).expect("oracle");
    let mut plain_rng = *stream;
    let mut events = Vec::new();
    let plain = run(
        ex,
        &VerifiedRequest { draft: None, ..*r },
        &mut plain_rng,
        &mut events,
    )
    .expect("ordinary");
    assert_eq!(events, expected);
    assert_eq!(plain.generated_ids, expected);
    assert_eq!(plain.stop_reason, reason);
    assert_eq!(plain.stats.proposals, 0);
    assert_eq!(plain_rng, reference);
    events.clear();
    let before = ex.inference_work();
    let result = run(ex, r, stream, &mut events).expect("verified");
    let work = ex.inference_work().since(before);
    assert_eq!(events, expected);
    assert_eq!(result.generated_ids, expected);
    assert_eq!(result.stop_reason, reason);
    assert_eq!(*stream, reference);
    let mut next = *stream;
    let draw = Sampling {
        temperature: 1.,
        ..Sampling::default()
    };
    for _ in 0..3 {
        assert_eq!(
            draw.sample(&[0.; 4], std::iter::empty(), &mut next),
            draw.sample(&[0.; 4], std::iter::empty(), &mut reference)
        );
    }
    let positions: usize = result
        .stats
        .widths
        .iter()
        .enumerate()
        .map(|(i, n)| (i + 1) * n)
        .sum();
    assert_eq!(work.forward_passes, 1 + result.stats.proposals as u64);
    assert_eq!(
        work.token_positions_processed,
        (r.prompt_ids.len() + positions) as u64
    );
    result
}

// A bare four-token cycle re-locks just four tokens before the end of history.
// Give each possible first draw a marked source with two full rounds of data.
fn marked_prompt() -> Vec<u32> {
    let marker = [2, 0, 2, 1, 3, 3];
    let mut prompt = Vec::new();
    for first in 0..4 {
        prompt.extend(marker);
        prompt.push(first);
        prompt.extend([1, 2, 3, 0].into_iter().cycle().take(31));
    }
    prompt.extend(marker);
    prompt
}

fn drive<F: Future>(task: F) -> F::Output {
    let mut task = std::pin::pin!(task);
    let mut cx = Context::from_waker(Waker::noop());
    for _ in 0..100_000 {
        if let Poll::Ready(result) = task.as_mut().poll(&mut cx) {
            return result;
        }
    }
    panic!("generation stalled")
}

#[test]
fn invalid_pending_prompt_is_rejected_before_prefill() {
    let mut s = open(&cycle());
    let ex = s.executor_mut().expect("view");
    for prompt in [&[4][..], &[0, 1, 4][..]] {
        let mut r = request(prompt);
        r.sampling = Sampling {
            seed: Some(7),
            temperature: 1.,
            ..Sampling::default()
        };
        let errors = [None, r.draft].map(|draft| {
            let before = ex.inference_work();
            let mut rng = 93;
            let result = drive(generate_verified_from_pending(
                ex,
                &VerifiedRequest { draft, ..r },
                &mut rng,
                None,
                &mut NeverCancel,
                &mut |_, _| panic!("invalid prompt emitted an event"),
                &mut |_, _, _| panic!("invalid prompt verified a round"),
            ));
            assert_eq!(rng, 93);
            assert_eq!(ex.inference_work(), before);
            let Err(error) = result else {
                panic!("accepted invalid pending prompt")
            };
            error
        });
        assert_eq!(errors[0], errors[1]);
    }
}

#[test]
fn pending_prompt_matches_serial_decisions_and_measures_every_input() {
    let mut s = open(&cycle());
    let ex = s.executor_mut().expect("view");
    let marked = marked_prompt();
    for prompt in [&[2][..], marked.as_slice()] {
        for sampling in [
            Sampling::default(),
            Sampling {
                seed: Some(73),
                temperature: 0.9,
                top_k: 3,
                rep_penalty: 1.75,
                rep_window: 9,
            },
        ] {
            let r = VerifiedRequest {
                sampling,
                max_output_tokens: 19,
                ..request(prompt)
            };
            let mut expected = Vec::new();
            let mut reference = 41;
            let reason = serial(ex, &r, &mut reference, &mut expected).expect("oracle");
            for draft in [None, r.draft] {
                let before = ex.inference_work();
                let mut prefilled = None;
                let mut inputs = Vec::new();
                let mut rng = 41;
                let (result, prefix) = drive(generate_verified_from_pending(
                    ex,
                    &VerifiedRequest { draft, ..r },
                    &mut rng,
                    None,
                    &mut NeverCancel,
                    &mut |event, model| {
                        if event == VerifiedEvent::Prefilled {
                            prefilled = Some(model.inference_work());
                        }
                    },
                    &mut |ids, _, _| inputs.push(ids.to_vec()),
                ))
                .expect("pending generation");
                let boundary = prefilled.expect("prefill boundary");
                assert_eq!(
                    boundary.since(before).token_positions_processed,
                    (prompt.len() - 1) as u64
                );
                let decode = ex.inference_work().since(boundary);
                if draft.is_some() {
                    assert_eq!(inputs[0][0], prompt[prompt.len() - 1]);
                    assert_eq!(decode.forward_passes, inputs.len() as u64);
                    assert_eq!(
                        decode.token_positions_processed,
                        inputs.iter().map(Vec::len).sum::<usize>() as u64
                    );
                    if prompt.len() > 1 {
                        assert_eq!(inputs[0].len(), 16);
                    }
                } else {
                    assert!(inputs.is_empty());
                    assert_eq!(decode.forward_passes, 19);
                    assert_eq!(decode.token_positions_processed, 19);
                }
                assert_eq!(result.generated_ids, expected);
                assert_eq!(result.stop_reason, reason);
                assert_eq!(rng, reference);
                assert_eq!(
                    prefix.expect("cache").token_history(),
                    [prompt, &expected[..18]].concat()
                );
            }
        }
    }
}

#[test]
fn exact_records_bonus_rejection_and_stops() {
    let mut s = open(&cycle());
    let ex = s.executor_mut().expect("view");
    let prompt = marked_prompt();
    let mut r = request(&prompt);
    r.max_output_tokens = 32;
    let result = parity(ex, &r, &mut 5);
    let pieces = ["{\"x\":", "1", "}", "\n"];
    assert_eq!(
        result
            .generated_ids
            .iter()
            .map(|&id| pieces[id as usize])
            .collect::<String>(),
        "{\"x\":1}\n".repeat(8)
    );
    assert_eq!(result.stats.widths[15], 1);
    assert_eq!(result.stats.accepted, 29);
    assert_eq!(result.stats.accepted_by_width[15], 15);
    assert_eq!(result.stats.accepted_by_width[14], 14);
    assert_eq!(result.stats.rejected, 0);
    for stop in [0, 1, 2] {
        let stops = [stop];
        let mut case = VerifiedRequest {
            stop_token_ids: &stops,
            ..r
        };
        if stop == 2 {
            case.draft.as_mut().expect("draft").proposal_limit = 1;
        }
        assert_eq!(parity(ex, &case, &mut 7).generated_ids.len(), stop as usize);
    }
    for prompt in [&[2, 3, 0, 3, 2, 3][..], &[2, 3, 0, 1, 2, 2, 3][..]] {
        let case = VerifiedRequest {
            max_output_tokens: 5,
            ..request(prompt)
        };
        let stats = parity(ex, &case, &mut 1).stats;
        assert!(stats.rejected > 0);
        if prompt.len() == 7 {
            assert!(stats.accepted >= 2);
        }
        let correction = if prompt.len() == 7 { 3 } else { 1 };
        let stops = [correction];
        let stopped = parity(
            ex,
            &VerifiedRequest {
                stop_token_ids: &stops,
                ..case
            },
            &mut 2,
        );
        assert_eq!(stopped.stop_reason, StopReason::StopToken(correction));
    }
    let mut miss = request(&[3]);
    miss.max_output_tokens = 2;
    assert_eq!(parity(ex, &miss, &mut 2).stats.widths[0], 1);
    r.draft.as_mut().expect("draft").proposal_limit = 0;
    assert_eq!(parity(ex, &r, &mut 4).stats.widths[0], 31);
    r.max_output_tokens = 1;
    assert_eq!(parity(ex, &r, &mut 4).stats.proposals, 0);
}

#[test]
fn stochastic_matches_session_and_continues_stream() {
    let model = cycle();
    let mut s = open(&model);
    let ex = s.executor_mut().expect("view");
    let prompt = marked_prompt();
    for seed in [0, 73, u64::MAX] {
        for (temperature, top_k) in [(0., 0), (0.9, 0), (1., 1), (2., 3)] {
            let mut r = request(&prompt);
            r.sampling = Sampling {
                temperature,
                top_k,
                rep_window: 9,
                rep_penalty: 1.75,
                seed: Some(seed),
            };
            let mut rng = 888;
            let out = parity(ex, &r, &mut rng);
            assert_eq!(out.generated_ids, stepped(&model, &r));
            assert!(out.stats.widths[15] > 0);
            r.sampling.seed = None;
            parity(ex, &r, &mut rng);
            r.sampling.seed = Some(seed);
            let stop = [out.generated_ids[0]];
            parity(
                ex,
                &VerifiedRequest {
                    stop_token_ids: &stop,
                    ..r
                },
                &mut rng,
            );
        }
    }
}

#[test]
fn committed_rounds_exclude_rejected_inputs_and_pending_output() {
    let mut s = open(&load(2, &[1., 0., 0., 1.], &[1., 0., 0., f32::MAX]));
    let ex = s.executor_mut().expect("view");
    let r = VerifiedRequest {
        max_output_tokens: 3,
        ..request(&[0, 0, 0, 1, 0, 0])
    };
    let mut rounds = Vec::new();
    let prefix = {
        let mut rng = 0;
        let mut cancel = NeverCancel;
        let mut event = |_: VerifiedEvent, _: &Target| {};
        let mut observe = |inputs: &[u32],
                           accepted,
                           p: &minifield_executor_core::SequencePrefix<
            minifield_backend_cpu::CpuBackend,
        >| {
            rounds.push((inputs.to_vec(), accepted, p.token_history().to_vec()));
        };
        let mut task = std::pin::pin!(generate_verified_with_state(
            ex,
            &r,
            &mut rng,
            None,
            &mut cancel,
            &mut event,
            &mut observe
        ));
        loop {
            if let Poll::Ready(result) = task.as_mut().poll(&mut Context::from_waker(Waker::noop()))
            {
                break result.expect("rounds").1.expect("prefix");
            }
        }
    };
    assert_eq!(rounds[0], (vec![0, 1], 0, vec![0, 0, 0, 1, 0, 0, 0]));
    assert_eq!(rounds[1], (vec![0], 0, vec![0, 0, 0, 1, 0, 0, 0, 0]));
    assert_eq!(prefix.token_history(), rounds[1].2);
}

#[test]
fn packed_attention_uses_ordinary_decisions_before_an_invalid_later_row() {
    use minifield_executor_core::KvPrecision;

    // Token 1 overflows the output projection. It is harmless in the middle
    // of a prompt or a rejected draft, but must fail when actually appended.
    let mut embedding = [0.; 3 * 64];
    embedding[0] = 1.;
    embedding[65] = 1.;
    embedding[128] = -1.;
    for consumed in [false, true] {
        let mut head = [0.; 3 * 64];
        head[65] = f32::MAX;
        let prompt = if consumed {
            head[64] = -1.;
            head[128] = 1.;
            [0, 0, 2, 1, 0, 0]
        } else {
            head[0] = 1.;
            [0, 0, 0, 1, 0, 0]
        };
        let mut session = open(&support::target(
            64,
            &embedding,
            &head,
            KvPrecision::Int8G64,
        ));
        let exec = session.executor_mut().expect("view");
        let request = VerifiedRequest {
            sampling: Sampling {
                temperature: 1.,
                top_k: 1,
                seed: Some(91),
                ..Sampling::default()
            },
            max_output_tokens: 3,
            ..request(&prompt)
        };
        let mut expected = Vec::new();
        let mut reference = 13;
        let ordinary = serial(exec, &request, &mut reference, &mut expected);
        let mut events = Vec::new();
        let mut stream = 13;
        let before = exec.inference_work();
        let outcome = run(exec, &request, &mut stream, &mut events);
        assert_eq!(events, expected);
        assert_eq!(stream, reference);
        if consumed {
            assert_eq!(events, [2, 1]);
            assert_eq!(
                outcome,
                Err(GenerationError::Executor(ordinary.expect_err("bad row")))
            );
        } else {
            let result = outcome.expect("rejected overflow must not be evaluated");
            assert_eq!(events, [0, 0, 0]);
            assert_eq!(result.stop_reason, ordinary.expect("ordinary"));
            assert_eq!(result.stats.proposals, 0);
            assert_eq!(result.stats.accepted, 0);
            assert_eq!(result.stats.rejected, 0);
            let work = exec.inference_work().since(before);
            assert_eq!(work.forward_passes, 3);
            assert_eq!(work.token_positions_processed, 8);
            let invalid = VerifiedRequest {
                draft: Some(SuffixDraftConfig {
                    proposal_limit: 16,
                    ..SuffixDraftConfig::default()
                }),
                ..request
            };
            let before = exec.inference_work();
            assert!(matches!(
                run(exec, &invalid, &mut stream, &mut events),
                Err(GenerationError::Executor(
                    minifield_engine_api::ExecutorError::InvalidArgument(_)
                ))
            ));
            assert_eq!(exec.inference_work(), before);
            assert_eq!(events, expected);
            assert_eq!(stream, reference);
        }
    }
}

#[test]
fn rejected_overflow_and_consumed_overflow() {
    for sampling in [
        Sampling::default(),
        Sampling {
            temperature: 1.,
            top_k: 1,
            seed: Some(91),
            ..Sampling::default()
        },
    ] {
        let mut s = open(&load(2, &[1., 0., 0., 1.], &[1., 0., 0., f32::MAX]));
        let r = VerifiedRequest {
            sampling,
            max_output_tokens: 3,
            ..request(&[0, 0, 0, 1, 0, 0])
        };
        let out = parity(s.executor_mut().expect("view"), &r, &mut 13);
        assert_eq!(out.generated_ids, [0, 0, 0]);
        assert_eq!(out.stats.widths[1], 1);
        assert_eq!(out.stats.rejected, 1);
        let mut s = open(&load(
            2,
            &[1., 0., 0., 1., -1., 0.],
            &[0., 0., -1., f32::MAX, 1., 0.],
        ));
        let ex = s.executor_mut().expect("view");
        let r = VerifiedRequest {
            sampling,
            max_output_tokens: 3,
            ..request(&[0, 0, 2, 1, 0, 0])
        };
        let mut expected = Vec::new();
        let mut reference = 13;
        let error = serial(ex, &r, &mut reference, &mut expected).expect_err("bad B");
        assert_eq!(expected, [2, 1]);
        for draft in [None, r.draft] {
            let before = ex.inference_work();
            let mut events = Vec::new();
            let mut stream = 13;
            assert_eq!(
                run(
                    ex,
                    &VerifiedRequest { draft, ..r },
                    &mut stream,
                    &mut events
                ),
                Err(GenerationError::Executor(error.clone()))
            );
            assert_eq!(events, expected);
            assert_eq!(stream, reference);
            if draft.is_some() {
                assert_eq!(ex.inference_work().since(before).forward_passes, 2);
            }
        }
        let cancel = Cell::new(false);
        let mut stream = 13;
        let res = generate_verified(
            ex,
            &r,
            &mut stream,
            None,
            &mut || cancel.get(),
            &mut |ev, _| cancel.set(ev == VerifiedEvent::Token(1)),
        );
        assert_eq!(res, Err(GenerationError::Cancelled));
        assert_eq!(stream, reference);
    }
}

#[test]
fn context_validation_empty_budget_and_ties() {
    let mut s = open(&load(2, &[1., 0., 0., 1.], &[0.; 4]));
    let ex = s.executor_mut().expect("view");
    let mut r = request(&[1]);
    let before = ex.inference_work();
    for prompt_ids in [&[][..], &[1][..]] {
        let case = VerifiedRequest {
            prompt_ids,
            max_output_tokens: 0,
            ..r
        };
        assert!(
            run(ex, &case, &mut 8, &mut vec![])
                .expect("empty")
                .generated_ids
                .is_empty()
        );
    }
    assert_eq!(ex.inference_work().since(before).forward_passes, 0);
    assert!(run(ex, &request(&[]), &mut 8, &mut vec![]).is_err());
    for sampling in [
        Sampling {
            temperature: f32::NAN,
            ..r.sampling
        },
        Sampling {
            rep_penalty: 0.,
            ..r.sampling
        },
        Sampling {
            rep_window: 8193,
            ..r.sampling
        },
        Sampling {
            top_k: 3,
            ..r.sampling
        },
    ] {
        assert!(run(ex, &VerifiedRequest { sampling, ..r }, &mut 8, &mut vec![]).is_err());
    }
    let mut ids = Vec::new();
    r.max_context_tokens = 4;
    assert_eq!(
        run(ex, &r, &mut 8, &mut ids),
        Err(GenerationError::ContextLimit {
            required: 5,
            limit: 4
        })
    );
    assert_eq!(ids, [0, 0, 0]);
    r.max_output_tokens = 3;
    parity(ex, &r, &mut 8);
    r.draft.as_mut().expect("draft").proposal_limit = 16;
    assert!(run(ex, &r, &mut 8, &mut vec![]).is_err());
}

#[test]
fn cancel_or_drop_at_every_pending_boundary_then_reuse() {
    let mut s = open(&cycle());
    let ex = s.executor_mut().expect("view");
    let prompt = [0, 1, 2, 3].repeat(6);
    let mut r = request(&prompt);
    r.max_output_tokens = 8;
    r.sampling = Sampling {
        temperature: 1.,
        top_k: 1,
        seed: Some(13),
        ..Sampling::default()
    };
    let expected = parity(ex, &r, &mut 7).generated_ids;
    for drop_pending in [false, true] {
        let mut finished = false;
        for boundary in 0..200 {
            let cancel = Cell::new(false);
            let mut ids = Vec::new();
            let mut rng = 7;
            {
                let mut probe = || cancel.get();
                let mut observer = |event, _: &Target| {
                    if let VerifiedEvent::Token(id) = event {
                        ids.push(id);
                    }
                };
                let mut task = std::pin::pin!(generate_verified_task(
                    ex,
                    &r,
                    &mut rng,
                    None,
                    &mut probe,
                    &mut observer
                ));
                let mut cx = Context::from_waker(Waker::noop());
                for _ in 0..boundary {
                    if let Poll::Ready(result) = task.as_mut().poll(&mut cx) {
                        result.expect("complete");
                        finished = true;
                        break;
                    }
                }
                if !finished && !drop_pending {
                    cancel.set(true);
                    assert_eq!(
                        task.as_mut().poll(&mut cx),
                        Poll::Ready(Err(GenerationError::Cancelled))
                    );
                }
            }
            assert_eq!(ids, expected[..ids.len()]);
            let mut reference = 7;
            if !ids.is_empty() {
                serial(
                    ex,
                    &VerifiedRequest {
                        max_output_tokens: ids.len(),
                        ..r
                    },
                    &mut reference,
                    &mut vec![],
                )
                .expect("prefix");
            }
            assert_eq!(rng, reference);
            if finished {
                break;
            }
        }
        assert!(finished);
    }
    let long = [0, 1, 2, 3].repeat(1024);
    let mut r = request(&long);
    r.draft.as_mut().expect("draft").history_capacity = 4096;
    let before = ex.inference_work();
    let mut probes = 0;
    let mut rng = 7;
    let result = generate_verified(
        ex,
        &r,
        &mut rng,
        None,
        &mut || {
            probes += 1;
            probes >= 3
        },
        &mut |_, _| panic!("cancel before prefill"),
    );
    assert_eq!(result, Err(GenerationError::Cancelled));
    assert_eq!(ex.inference_work().since(before).forward_passes, 0);
}
