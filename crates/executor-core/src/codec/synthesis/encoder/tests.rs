use minifield_backend_cpu::CpuBackend;

use super::*;

fn complete<T: InferenceCompletion>(mut task: T) -> Result<T::Output> {
    for _ in 0..128 {
        if let CompletionPoll::Ready(result) = task.poll_step() {
            return result;
        }
    }
    panic!("encoder did not complete")
}

fn keys(input: &Inputs<CpuBackend>, stack: &Stack<CpuBackend>, rows: usize) -> Result<Vec<f32>> {
    let history = &stack.layers[0].key;
    let width = input.plan.flow.encoder.hidden_size;
    let joined = complete(input.weights.submit(|d| {
        let end = d.zeros(&[1, width.into()], Scratch)?;
        history.with_fresh(d, &end, 1, width.into(), false)
    })?)?;
    let mut values = complete(input.weights.read(joined, (rows + 1) * width as usize)?)?;
    values.truncate(rows * width as usize);
    Ok(values)
}

#[test]
fn chunk_flow_encoder_retains_prompt_and_rolls_at_each_rate() -> Result<()> {
    let input = crate::session::synthesis_fixture().input.clone();
    let run =
        |prior, codes, finish| complete(EncoderTask::begin(input.clone(), prior, codes, finish)?);
    let (prompt, _) = run(Rc::default(), vec![1, 5, 2, 1, 5], false)?;
    let (first, _) = run(prompt.clone(), vec![3, 4, 2, 0, 6, 5], false)?;
    let (full, _) = run(first, vec![6, 5, 3, 1, 6, 0], false)?;
    let (rolled, mean) = run(full.clone(), vec![6], true)?;
    let values = complete(input.weights.read(mean, 9)?)?;
    assert!(values.iter().all(|x| x.is_finite()));
    for (base, before, after, rate) in [
        (&prompt.code, &full.code, &rolled.code, 1),
        (&prompt.frame, &full.frame, &rolled.frame, 3),
    ] {
        let prefix = keys(&input, base, 3 * rate)?;
        let old = keys(&input, before, 11 * rate)?;
        let new = keys(&input, after, 11 * rate)?;
        let start = prefix.len();
        let stride = rate * input.plan.flow.encoder.hidden_size as usize;
        assert_eq!(prefix, new[..start]);
        assert_eq!(old[start + stride..], new[start..new.len() - stride]);
        assert_ne!(old, new);
    }
    Ok(())
}

#[test]
fn chunk_flow_encoder_uses_real_lookahead_without_committing_it() -> Result<()> {
    let input = crate::session::synthesis_fixture().input.clone();
    let (prompt, _) = complete(EncoderTask::begin(
        input.clone(),
        Rc::default(),
        vec![1, 5, 2, 1, 5],
        false,
    )?)?;
    let start = |ids, finish| EncoderTask::begin(input.clone(), prompt.clone(), ids, finish);
    assert!(start(vec![2, 3], false).is_err());
    let encode = |ids, finish| {
        let (next, mean) = complete(start(ids, finish)?)?;
        assert_eq!(next.code.layers[0].key.rows(), 4);
        assert_eq!(next.frame.layers[0].key.rows(), 12);
        complete(input.weights.read(mean, 9)?)
    };
    let padded = encode(vec![2], true)?;
    let real = encode(vec![2, 0, 0], false)?;
    assert_ne!(real, padded);
    let mut cancelled = start(vec![2, 0, 5], false)?;
    for _ in 0..5 {
        assert!(matches!(cancelled.poll_step(), CompletionPoll::Pending));
    }
    cancelled.cancel()?;
    assert!(matches!(
        cancelled.poll_step(),
        CompletionPoll::Ready(Err(_))
    ));
    assert_ne!(real, encode(vec![2, 0, 5], false)?);
    assert_eq!(padded, encode(vec![2], true)?);
    Ok(())
}
