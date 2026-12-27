//! Cross-open sharing must be opt-in, exact, and scoped to live publications.
use super::{
    BundleLoadTask, CompletionPoll, CpuBackend, ExecutorError, Fixture, InputChunk, ResidentModel,
    SessionLimits, SessionStep, Stream, backend, complete, options, peek, prefill, random, step,
    token,
};
use crate::SequenceLut2Mode;
use crate::session::PrefixSharing::{self, Isolated, Resident};
use minifield_engine_api::InferenceOps;
use std::{cell::RefCell, rc::Rc};

fn model(lane: &Rc<RefCell<CpuBackend>>) -> ResidentModel<CpuBackend> {
    complete(
        BundleLoadTask::new(
            Rc::clone(lane),
            Fixture::text().predictor().source(),
            options(),
        )
        .expect("load"),
    )
}

fn slot(model: &ResidentModel<CpuBackend>, cap: u64, policy: Option<PrefixSharing>) -> Stream {
    let limits = SessionLimits { max_tokens: cap };
    match policy {
        Some(sharing) => model.open_with_prefix_sharing(limits, sharing),
        None => model.open(limits),
    }
    .expect("open")
}

fn bits(s: &mut Stream) -> Vec<u32> {
    peek(s).into_iter().map(f32::to_bits).collect()
}

fn miss(s: &mut Stream, ids: &[u32]) {
    let before = s.inference_work();
    prefill(s, InputChunk::Tokens(ids.to_vec()));
    assert!(s.inference_work().forward_passes > before.forward_passes);
}

#[test]
fn cow_sharing_requires_both_participants_at_each_limit() {
    let lane = backend();
    let model = model(&lane);
    let live = || lane.borrow().resource_report().cache_bytes;
    for cap in [64, 48] {
        for first in [None, Some(Isolated), Some(Resident)] {
            for second in [None, Some(Isolated), Some(Resident)] {
                let mut a = slot(&model, cap, first);
                let mut b = slot(&model, cap, second);
                let ids = [1; 35];
                miss(&mut a, &ids);
                let bytes = live();
                assert!(bytes > 0);
                let before = b.inference_work();
                prefill(&mut b, InputChunk::Tokens(ids.to_vec()));
                let shared = first == Some(Resident) && second == Some(Resident);
                assert_eq!(b.inference_work() == before, shared);
                assert_eq!(live(), if shared { bytes } else { bytes * 2 });
                assert_eq!(bits(&mut a), bits(&mut b));
                if first == Some(Resident) {
                    let mut c = slot(&model, cap, Some(Resident));
                    let before = c.inference_work();
                    prefill(&mut c, InputChunk::Tokens(ids.to_vec()));
                    assert_eq!(c.inference_work(), before);
                    assert_eq!(bits(&mut a), bits(&mut c));
                }
            }
        }
        assert_eq!(live(), 0);
    }
}

#[test]
fn cow_sixteen_slots_diverge_restore_and_release_the_last_owner() {
    let lane = backend();
    let model = model(&lane);
    let live = || lane.borrow().resource_report().cache_bytes;
    for cap in [64, 48] {
        let mut slots: Vec<_> = (0..16).map(|_| slot(&model, cap, Some(Resident))).collect();
        let mut control = slot(&model, cap, None);
        for prompt in [vec![3; 35], vec![1, 4]] {
            // Keep the old tail alive on both sides of the byte comparison.
            // Otherwise the last hit also releases the previous publication.
            let previous = slots[0].state.record.clone();
            miss(&mut control, &prompt);
            miss(&mut slots[0], &prompt);
            let expected = bits(&mut control);
            let bytes = live();
            let work = control.inference_work();
            let hidden = slots[0].state.payload.hidden.as_ptr();
            assert!(!slots[0].state.payload.hidden.is_empty());
            for s in &mut slots[1..] {
                prefill(s, InputChunk::Tokens(prompt.clone()));
                assert_eq!(bits(s), expected);
                assert_eq!(s.state.payload.hidden.as_ptr(), hidden);
            }
            assert_eq!(control.inference_work(), work);
            assert_eq!(live(), bytes);
            drop(previous);
        }
        let ids: Vec<_> = slots
            .iter_mut()
            .map(|s| s.snapshot().expect("save"))
            .collect();
        assert!(slots[1].restore(ids[0]).is_err());
        for (i, s) in (0_u32..).zip(&mut slots) {
            s.prefill(InputChunk::Tokens(vec![i / 6, i % 6]))
                .expect("tail");
            assert!(matches!(s.poll(), CompletionPoll::Pending));
        }
        let expected = token(&mut control, random());
        let after = bits(&mut control);
        for (s, id) in slots.iter_mut().zip(ids) {
            assert_eq!(step(s), SessionStep::Prefilled);
            s.restore(id).expect("own snapshot");
            assert_eq!(token(s, random()), expected);
            assert_eq!(bits(s), after);
            s.restore(id).expect("reuse");
        }
        drop(control);
        let bytes = live();
        slots.remove(0).close().expect("creator");
        while slots.len() > 1 {
            slots.swap_remove(slots.len() / 2).close().expect("close");
            assert_eq!(live(), bytes);
        }
        drop(slots);
        assert_eq!(live(), 0);
    }
}

#[test]
fn cow_policy_changes_invalidate_published_bases_and_staged_hits() {
    let lane = backend();
    let model = model(&lane);
    let mut explicit = slot(&model, 64, None);
    let executor = explicit.executor_mut().expect("policy view");
    for cap in [64, 48] {
        executor.set_lut2_mode(SequenceLut2Mode::Auto);
        let open = || slot(&model, cap, Some(Resident));
        let ids = [3; 35];
        let mut original = open();
        let mut sibling = open();
        let mut pending = open();
        miss(&mut original, &ids);
        let before = original.inference_work();
        executor.set_lut2_mode(SequenceLut2Mode::Auto);
        prefill(&mut sibling, InputChunk::Tokens(ids.to_vec()));
        assert_eq!(sibling.inference_work(), before);
        pending
            .prefill(InputChunk::Tokens(ids.to_vec()))
            .expect("admit hit");
        executor.set_lut2_mode(SequenceLut2Mode::Off);
        assert_eq!(step(&mut pending), SessionStep::Prefilled);
        assert!(pending.inference_work().forward_passes > before.forward_passes);
        assert_eq!(bits(&mut pending), bits(&mut original));

        let mut current = open();
        miss(&mut current, &ids);
        // A continuation of an old epoch must not become a reusable base.
        miss(&mut original, &[2]);
        miss(&mut sibling, &[2]);
        let before = current.inference_work();
        prefill(&mut open(), InputChunk::Tokens(ids.to_vec()));
        assert_eq!(current.inference_work(), before);
    }
}

#[test]
fn cow_policy_round_trip_during_prefill_never_publishes_mixed_work() {
    let lane = backend();
    let model = model(&lane);
    let mut explicit = slot(&model, 64, None);
    let executor = explicit.executor_mut().expect("policy view");
    let mut mixed = slot(&model, 48, Some(Resident));
    let ids = [2; 36];
    mixed
        .prefill(InputChunk::Tokens(ids.to_vec()))
        .expect("admit");
    let before = mixed.inference_work().forward_passes;
    super::pending_until_pass(&mut mixed, before + 1);
    executor.set_lut2_mode(SequenceLut2Mode::Off);
    super::pending_until_pass(&mut mixed, before + 2);
    executor.set_lut2_mode(SequenceLut2Mode::Auto);
    assert_eq!(step(&mut mixed), SessionStep::Prefilled);
    let mut fresh = slot(&model, 48, Some(Resident));
    miss(&mut fresh, &ids);
    assert_eq!(bits(&mut fresh), bits(&mut mixed));
}

#[test]
fn cow_pending_cancellation_overlap_and_live_validation() {
    let lane = backend();
    let model = model(&lane);
    let open = || slot(&model, 48, Some(Resident));
    let mut a = open();
    let mut b = open();
    let mut c = open();
    let prompt = InputChunk::Tokens(vec![2; 36]);
    for s in [&mut a, &mut b, &mut c] {
        s.prefill(prompt.clone()).expect("admit");
        assert!(matches!(s.poll(), CompletionPoll::Pending));
        assert!(s.snapshot().is_err());
    }
    c.cancel().expect("cancel miss");
    assert_eq!(c.position(), 0);
    assert_eq!(step(&mut a), SessionStep::Prefilled);
    let work = b.inference_work();
    assert_eq!(step(&mut b), SessionStep::Prefilled);
    assert!(b.inference_work().forward_passes > work.forward_passes);
    let live = || lane.borrow().resource_report().cache_bytes;
    let bytes = live();
    drop(a);
    assert_eq!(live(), bytes);
    c.prefill(prompt.clone()).expect("hit");
    c.cancel().expect("cancel hit");
    assert_eq!(c.position(), 0);
    assert!(c.prefill(InputChunk::Tokens(vec![6])).is_err());
    c.prefill(prompt).expect("hit");
    lane.borrow_mut().advance_generation().expect("invalidate");
    assert!(matches!(
        c.poll(),
        CompletionPoll::Ready(Err(ExecutorError::StaleBuffer))
    ));
    assert_eq!(c.position(), 0);
    assert!(b.snapshot().is_err());
}

#[test]
fn cow_domain_and_exact_base_mismatches_do_real_work() {
    let lane = backend();
    let first = model(&lane);
    let second = model(&lane);
    let open = || slot(&first, 48, Some(Resident));
    let mut owner = open();
    let ids = [1; 35];
    miss(&mut owner, &ids);
    miss(&mut slot(&second, 48, Some(Resident)), &ids);
    miss(&mut slot(&first, 64, Some(Resident)), &ids);
    let mut other = open();
    let mut changed = ids;
    changed[17] = 3;
    miss(&mut other, &changed);
    miss(&mut owner, &[2]);
    miss(&mut other, &[2]);
    for _ in 0..2 {
        let mut mixed = open();
        prefill(&mut mixed, InputChunk::Embeddings(vec![vec![0.5; 4]]));
        miss(&mut mixed, &[2]);
    }
    drop((owner, other));
    let anchor = open();
    for i in 0..100 {
        miss(&mut open(), &[i % 6, i / 6 % 6, i / 36]);
        assert_eq!(lane.borrow().resource_report().cache_bytes, 0);
    }
    drop((anchor, first, second));
    lane.borrow().poll_retired_fences().expect("retire");
    assert_eq!(lane.borrow().resource_report().resident_weight_bytes, 0);
}
