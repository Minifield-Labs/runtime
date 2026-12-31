use std::rc::Rc;

use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{
    AllocationClass::Scratch, CompletionPoll, ExecutorError, InferenceCompletion, Result,
};

use super::{EncoderTask, EstimatorTask, FlowBase, FlowState, FlowTask, Inputs};
use crate::session::synthesis_fixture;

fn complete<T: InferenceCompletion>(mut task: T) -> Result<T::Output> {
    for _ in 0..2048 {
        if let CompletionPoll::Ready(result) = task.poll_step() {
            return result;
        }
    }
    panic!("flow did not complete")
}

// Use the same predictor, but build both inputs and integrate each velocity
// independently of the device packing, schedule and guidance arithmetic.
fn reference(
    input: &Rc<Inputs<CpuBackend>>,
    base: &FlowBase<CpuBackend>,
    prior: &FlowState<CpuBackend>,
    codes: &[u32],
    offset: usize,
) -> Result<Vec<f32>> {
    let weights = &input.weights;
    let cfg = &input.plan.flow;
    let rows = input.plan.stream.chunk_codes * cfg.frames_per_code;
    let width = cfg.feature_size as usize;
    let len = rows as usize * width;
    let (_, mean) = complete(EncoderTask::begin(
        Rc::clone(input),
        Rc::clone(&prior.encoder),
        codes.to_vec(),
        false,
    )?)?;
    let mean = complete(weights.read(mean, len)?)?;
    let speaker = complete(weights.read(Rc::clone(&base.params.speaker), width)?)?;
    let noise = complete(weights.read_dense(
        "condition.flow_noise",
        input.plan.condition.flow_noise_frames as usize * width,
    )?)?;
    let mut x: Vec<_> = noise[offset * width..][..len]
        .iter()
        .map(|value| value * cfg.solver.noise_scale)
        .collect();
    let first = 1.0 - std::f32::consts::FRAC_1_SQRT_2;
    for (i, dt) in [first, 1.0 - first].into_iter().enumerate() {
        let predict = |lane| -> Result<Vec<f32>> {
            let mut data = vec![0.0; 4 * len];
            for (j, row) in data.chunks_exact_mut(4 * width).enumerate() {
                row[..width].copy_from_slice(&x[j * width..][..width]);
                if lane == 0 {
                    row[width..2 * width].copy_from_slice(&mean[j * width..][..width]);
                    row[2 * width..3 * width].copy_from_slice(&speaker);
                }
            }
            let shape = [u64::from(rows), 4 * u64::from(cfg.feature_size)];
            let packed = complete(weights.submit(|d| d.upload(&shape, &data, Scratch))?)?;
            let (_, velocity) = complete(EstimatorTask::begin(
                Rc::clone(input),
                Rc::clone(&prior.lanes[2 * i + lane]),
                Rc::clone(&base.params.steps[i].modulation),
                packed,
                rows.into(),
            )?)?;
            complete(weights.read(velocity, len)?)
        };
        let guided = predict(0)?;
        let plain = predict(1)?;
        assert_ne!(guided, plain);
        let g = cfg.solver.guidance;
        for ((value, a), b) in x.iter_mut().zip(guided).zip(plain) {
            *value += dt * ((1.0 + g) * a - g * b);
        }
    }
    Ok(x)
}

#[test]
fn guided_flow_saturates_noise_and_rolls_back_partial_predictions() -> Result<()> {
    let graph = synthesis_fixture();
    let input = &graph.input;
    let base = &graph
        .base
        .get()
        .ok_or(ExecutorError::MissingRequiredTensor)?
        .flow;
    let mut state = base.state();
    let mut first = None;
    let codes = [2, 4, 1, 6, 2, 4];
    let start = |state| {
        FlowTask::begin(
            Rc::clone(input),
            Rc::clone(base),
            state,
            codes.to_vec(),
            false,
        )
    };
    for offset in [9, 21, 33, 33, 33] {
        let expected = reference(input, base, &state, &codes, offset)?;
        let mut interrupted = start(Rc::clone(&state))?;
        let between_steps = (0..2048).any(|_| {
            assert!(matches!(interrupted.poll_step(), CompletionPoll::Pending));
            interrupted
                .work
                .as_ref()
                .and_then(|work| work.batch.as_ref())
                .is_some_and(|batch| batch.next.lanes.len() >= 2)
        });
        assert!(between_steps);
        interrupted.cancel()?;
        assert!(matches!(
            interrupted.poll_step(),
            CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
        ));
        let (next, mel, frames) = complete(start(state)?)?;
        assert_eq!(frames, 12);
        let actual = complete(input.weights.read(mel, expected.len())?)?;
        for (value, target) in actual.iter().zip(expected) {
            assert!((value - target).abs() < 1e-6);
        }
        first.get_or_insert(actual);
        state = next;
    }
    let (_, reset, _) = complete(start(base.state())?)?;
    assert_eq!(Some(complete(input.weights.read(reset, 36)?)?), first);
    Ok(())
}
