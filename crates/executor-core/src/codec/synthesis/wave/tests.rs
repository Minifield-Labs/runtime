use super::{CompletionPoll, ExecutorError, InferenceCompletion, Rc, Result, Scratch, WaveTask};

fn complete<T: InferenceCompletion>(mut task: T) -> Result<T::Output> {
    for _ in 0..4096 {
        if let CompletionPoll::Ready(result) = task.poll_step() {
            return result;
        }
    }
    panic!("waveform did not complete")
}

#[test]
fn harmonic_stream_replays_delayed_audio_after_abandoned_suffix() -> Result<()> {
    let graph = crate::session::synthesis_fixture();
    let base = graph.base.get().ok_or(ExecutorError::CompletionConsumed)?;
    let wave = &graph.plan().harmonic;
    let hop = wave.frame_hop as usize;
    let pad = wave.delay as usize * hop;
    let start = |prior, values: &[[f32; 3]], finish| {
        let rows = values.len() as u64;
        let mel = complete(
            graph
                .input
                .weights
                .submit(|device| device.upload(&[rows, 3], values.as_flattened(), Scratch))?,
        )?;
        WaveTask::begin(
            Rc::clone(&graph.input),
            Rc::clone(&base.spectrum),
            prior,
            mel,
            rows,
            finish,
        )
    };
    let mut mel = [[0.5, 0.25, 1.0]; 12];
    mel[10] = [-0.5, 0.5, 0.75];
    mel[11] = [0.25, -1.0, 0.5];
    let (prior, first) = complete(start(Rc::default(), &mel, false)?)?;
    assert_eq!(first.len(), mel.len() * hop);
    assert!(first[..pad].iter().all(|&x| x == 0));
    assert!(first[pad..].iter().any(|&x| x != 0));
    // Minima in later blocks must affect the very first frame.
    mel[0] = [-0.5, -1.0, 0.5];
    let (closed, direct) = complete(start(Rc::default(), &mel, true)?)?;
    assert_eq!(direct.len(), mel.len() * hop);
    assert_eq!(first[pad..], direct[..direct.len() - pad]);
    assert!(start(closed, &mel, true).is_err());

    let mut abandoned = start(Rc::clone(&prior), &mel, true)?;
    for _ in 0..16 {
        assert!(matches!(abandoned.poll_step(), CompletionPoll::Pending));
    }
    drop(abandoned);
    let (_, replay) = complete(start(Rc::clone(&prior), &mel, true)?)?;
    let (branch, mut split) = complete(start(prior, &mel[..6], false)?)?;
    let (_, tail) = complete(start(branch, &mel[6..], true)?)?;
    split.extend(tail);
    assert_eq!(replay.len(), mel.len() * hop + pad);
    assert_eq!(replay, split);
    Ok(())
}
