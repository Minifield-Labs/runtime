//! A unit appends conditioned rows once, then feeds only its returned codes.

use std::rc::Rc;

use minifield_engine_api::{
    AllocationClass::Scratch, CompletionPoll, EncoderOps, ExecutorError, InferenceCompletion,
    Result, SignalActivation,
};

use super::{Inputs, Mark, history};
use crate::{
    ForwardTask, SequenceOutput, SequencePrefix,
    codec::sampling::categorical,
    sequence::executor::PAGE_ROWS,
    session::{
        media::{Device, DeviceTask, Tensor},
        schema::synthesis::{CodeSampling, Conditioning},
    },
};

const TEXT: &str = "causal_synthesis.conditioning.text.weight";

pub(crate) struct UnitState<B: EncoderOps> {
    prefix: Option<SequencePrefix<B>>,
    rng: u64,
}

impl<B: EncoderOps> UnitState<B> {
    pub(crate) fn new(seed: u64) -> Self {
        Self {
            prefix: None,
            rng: seed,
        }
    }

    pub(super) fn position(&self) -> u64 {
        self.prefix
            .as_ref()
            .map_or(0, SequencePrefix::logical_length)
    }
}

fn project<B: EncoderOps>(
    d: &mut Device<'_, B>,
    config: Conditioning,
    width: u64,
    hidden: &B::Buffer,
    ids: &[u32],
) -> Result<Tensor<B>> {
    let rows = ids.len() as u64;
    let inner = d.linear("causal_synthesis.conditioning.input.weight", hidden, rows)?;
    let active = d.signal(
        &inner,
        rows,
        config.intermediate_size.into(),
        SignalActivation::LeakyRelu { negative_slope: 0. },
    )?;
    let output = d.linear("causal_synthesis.conditioning.output.weight", &active, rows)?;
    let normalized = d.make(&[rows, width], Scratch, |backend, out| {
        backend.normalize_rows(out, &output, config.l2_epsilon)
    })?;
    let text = d.gather(TEXT, ids)?;
    d.make(&[rows, width], Scratch, |backend, out| {
        backend.add(out, &normalized, &text)
    })
}

struct Prompt<B: EncoderOps> {
    marks: std::vec::IntoIter<Rc<Mark<B>>>,
    offset: usize,
    remaining: u64,
    finish: bool,
}

impl<B: EncoderOps> Prompt<B> {
    fn content(
        &mut self,
        d: &mut Device<'_, B>,
        config: Conditioning,
        width: u64,
        count: usize,
    ) -> Result<Tensor<B>> {
        let marks = self.marks.as_slice();
        let first = &marks[0];
        if self.offset == 0 && first.ids.len() == count {
            let rows = project(d, config, width, &first.rows, &first.ids)?;
            self.marks.next();
            return Ok(rows);
        }
        let mut pieces = Vec::new();
        let mut ids = Vec::with_capacity(count);
        let mut consumed = 0;
        for mark in marks {
            let start = self.offset;
            let take = (count - ids.len()).min(mark.ids.len() - start);
            pieces.push((mark.rows.as_ref(), start as u64, take as u64));
            ids.extend_from_slice(&mark.ids[start..start + take]);
            if start + take == mark.ids.len() {
                consumed += 1;
                self.offset = 0;
            } else {
                self.offset += take;
            }
            if ids.len() == count {
                break;
            }
        }
        let hidden = history::join(d, config.input_width.into(), &pieces, Scratch)?;
        if consumed != 0 {
            self.marks.nth(consumed - 1);
        }
        project(d, config, width, &hidden, &ids)
    }

    fn page(&mut self, input: &Inputs<B>) -> Result<Page<B>> {
        let config = input.plan.conditioning;
        let width = u64::from(input.sequence.config().hidden_size);
        let count = self.remaining.min(PAGE_ROWS);
        self.remaining -= count;
        let markers = [config.text_eos_token_id, config.audio_bos_token_id];
        let suffix = &markers[usize::from(!self.finish)..];
        let last = self.remaining == 0 && count + suffix.len() as u64 <= PAGE_ROWS;
        let rows = count + if last { suffix.len() as u64 } else { 0 };
        let task = input.weights.submit(|d| {
            if count == 0 {
                return d.gather(TEXT, suffix);
            }
            let size = usize::try_from(count)
                .map_err(|_| ExecutorError::Overflow("conditioning page size"))?;
            let rows = self.content(d, config, width, size)?;
            if !last {
                return Ok(rows);
            }
            let plain = d.gather(TEXT, suffix)?;
            history::join(
                d,
                width,
                &[(&rows, 0, count), (&plain, 0, suffix.len() as u64)],
                Scratch,
            )
        })?;
        Ok(Page { task, rows, last })
    }
}

struct Page<B: EncoderOps> {
    task: DeviceTask<B, Tensor<B>>,
    rows: u64,
    last: bool,
}

// The sequence readback has already checked every score, including masked EOS.
// Work in vocabulary order and reuse the same probability storage across draws.
fn draw(
    policy: CodeSampling,
    scores: &[f32],
    history: &[u32],
    min_steps: u32,
    rng: &mut u64,
    masses: &mut Vec<f64>,
) -> Result<u32> {
    masses.clear();
    let end = scores.len() - usize::from(history.len() < min_steps as usize);
    masses.extend(scores[..end].iter().copied().map(f64::from));
    let penalty = f64::from(policy.repetition_penalty);
    for &id in history.iter().rev().take(policy.repetition_window as usize) {
        let value = &mut masses[id as usize];
        if *value < 0. {
            *value *= penalty;
        } else {
            *value /= penalty;
        }
        if !value.is_finite() {
            return Err(ExecutorError::InvalidArgument("nonfinite penalized score"));
        }
    }
    let best = masses.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.;
    for value in &mut *masses {
        *value = ((*value - best) / f64::from(policy.temperature)).exp();
        sum += *value;
    }
    categorical((0_u32..).zip(masses.iter().copied()), sum, rng)
}

pub(crate) struct UnitTask<B: EncoderOps> {
    pending: Option<Unit<B>>,
}

struct Unit<B: EncoderOps> {
    input: Rc<Inputs<B>>,
    state: UnitState<B>,
    prompt: Prompt<B>,
    max_steps: u32,
    min_steps: u32,
    codes: Vec<u32>,
    masses: Vec<f64>,
    page: Option<Page<B>>,
    forward: Option<ForwardTask<B>>,
    last: bool,
}

impl<B: EncoderOps> UnitTask<B> {
    pub(crate) fn begin(
        input: Rc<Inputs<B>>,
        prior: Rc<UnitState<B>>,
        marks: Vec<Rc<Mark<B>>>,
        max_steps: u32,
        min_steps: u32,
        finish: bool,
    ) -> Result<Self> {
        if max_steps == 0 || max_steps > input.plan.sampling.max_draws || min_steps > max_steps {
            return Err(ExecutorError::InvalidArgument("invalid code draw budget"));
        }
        let remaining = marks.iter().try_fold(0_u64, |sum, mark| {
            sum.checked_add(mark.ids.len() as u64)
                .ok_or(ExecutorError::Overflow("conditioning rows"))
        })?;
        // One BOS and max_steps - 1 fed codes. The terminal draw has no position.
        let end = prior
            .position()
            .checked_add(remaining)
            .and_then(|n| n.checked_add(u64::from(max_steps) + u64::from(finish)))
            .ok_or(ExecutorError::Overflow("code positions"))?;
        if end > input.sequence.limits().max_logical_tokens {
            return Err(ExecutorError::OutOfBounds("code sequence context exceeded"));
        }
        let state = Rc::try_unwrap(prior).unwrap_or_else(|shared| UnitState {
            prefix: shared.prefix.clone(),
            rng: shared.rng,
        });
        Ok(Self {
            pending: Some(Unit {
                input,
                state,
                prompt: Prompt {
                    marks: marks.into_iter(),
                    offset: 0,
                    remaining,
                    finish,
                },
                max_steps,
                min_steps,
                codes: Vec::new(),
                masses: Vec::new(),
                page: None,
                forward: None,
                last: false,
            }),
        })
    }
}

impl<B: EncoderOps> Unit<B> {
    fn advance(&mut self) -> Result<bool> {
        let sequence = &self.input.sequence;
        let prefix = self.state.prefix.as_ref();
        if let Some(page) = &mut self.page {
            let CompletionPoll::Ready(rows) = page.task.poll_step() else {
                return Ok(false);
            };
            self.last = page.last;
            self.forward = Some(if self.last {
                sequence.forward_device_embeddings(
                    prefix,
                    rows?,
                    page.rows,
                    SequenceOutput::Scores,
                )?
            } else {
                sequence.forward_device_prefix(prefix, rows?, page.rows)?
            });
            self.page = None;
        } else if let Some(forward) = &mut self.forward {
            let CompletionPoll::Ready(output) = forward.poll_step() else {
                return Ok(false);
            };
            self.forward = None;
            let output = output?;
            self.state.prefix = output.prefix;
            if self.last {
                let policy = self.input.plan.sampling;
                let id = draw(
                    policy,
                    &output.scores,
                    &self.codes,
                    self.min_steps,
                    &mut self.state.rng,
                    &mut self.masses,
                )?;
                if id == policy.eos_token_id || self.codes.len() + 1 == self.max_steps as usize {
                    return Ok(true);
                }
                self.codes.push(id);
                self.forward = Some(sequence.forward_tokens(
                    self.state.prefix.as_ref(),
                    vec![id],
                    SequenceOutput::Scores,
                )?);
            }
        } else {
            self.page = Some(self.prompt.page(&self.input)?);
        }
        Ok(false)
    }
}

impl<B: EncoderOps> InferenceCompletion for UnitTask<B> {
    type Output = (Rc<UnitState<B>>, Vec<u32>);

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        let Some(unit) = &mut self.pending else {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        };
        let result = match unit.advance() {
            Ok(false) => return CompletionPoll::Pending,
            Ok(true) => Ok((
                Rc::new(UnitState {
                    prefix: unit.state.prefix.take(),
                    rng: unit.state.rng,
                }),
                std::mem::take(&mut unit.codes),
            )),
            Err(error) => Err(error),
        };
        self.pending = None;
        CompletionPoll::Ready(result)
    }

    fn cancel(&mut self) -> Result<()> {
        let mut unit = self
            .pending
            .take()
            .ok_or(ExecutorError::CompletionConsumed)?;
        if let Some(page) = &mut unit.page {
            page.task.cancel()
        } else if let Some(forward) = &mut unit.forward {
            forward.cancel()
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{CodeSampling, Mark, PAGE_ROWS, Prompt, TEXT, UnitState, UnitTask, draw};
    use crate::{
        SequenceOutput, SequencePrefix,
        session::{Sampling, synthesis_fixture},
    };
    use minifield_engine_api::{
        AllocationClass, CompletionPoll, ExecutorError, InferenceCompletion, Result,
    };
    use std::rc::Rc;

    fn complete<C: InferenceCompletion>(mut task: C) -> Result<C::Output> {
        for _ in 0..2048 {
            if let CompletionPoll::Ready(result) = task.poll_step() {
                return result;
            }
        }
        panic!("code unit did not complete");
    }

    #[test]
    fn conditioned_codes_penalize_each_recent_occurrence_before_sampling() -> Result<()> {
        let policy = CodeSampling {
            eos_token_id: 3,
            max_draws: 8,
            repetition_penalty: 2.,
            repetition_window: 4,
            temperature: 1.5,
        };
        let reference = Sampling {
            temperature: policy.temperature,
            ..Sampling::default()
        };
        let mut masses = Vec::new();
        let mut actual = 9;
        let mut expected = actual;
        // The oldest ID is outside the window. Both signs in the window occur twice.
        let scores = [4., -0.5, 0.5, 1000.];
        let history = [2, 1, 0, 0, 1];
        for _ in 0..128 {
            assert_eq!(
                draw(policy, &scores, &history, 6, &mut actual, &mut masses)?,
                reference.sample(&[1., -2., 0.5], [].into_iter(), &mut expected)?
            );
        }
        assert_eq!(actual, expected);
        assert_eq!(
            draw(policy, &scores, &history, 5, &mut actual, &mut masses)?,
            policy.eos_token_id
        );
        Ok(())
    }

    fn projected_mark(
        input: &super::Inputs<minifield_backend_cpu::CpuBackend>,
    ) -> Result<Rc<Mark<minifield_backend_cpu::CpuBackend>>> {
        let weights = &input.weights;
        let config = input.plan.conditioning;
        let width = input.sequence.config().hidden_size as usize;
        let hidden = config.input_width as usize;
        let inner = config.intermediate_size as usize;
        let mut one_hot = vec![0.; hidden];
        one_hot[0] = 1.;
        let rows = complete(weights.submit(|d| {
            d.upload(
                &[1, config.input_width.into()],
                &one_hot,
                AllocationClass::Cache,
            )
        })?)?;
        let mark = Rc::new(Mark { ids: vec![1], rows });
        let mut prompt = Prompt {
            marks: vec![Rc::clone(&mark)].into_iter(),
            offset: 0,
            remaining: 1,
            finish: true,
        };
        let page = complete(prompt.page(input)?.task)?;
        let actual = complete(weights.read(page, 3 * width)?)?;
        let read = |name, count| complete(weights.read_dense(name, count)?);
        let first = read("causal_synthesis.conditioning.input.weight", hidden * inner)?;
        let bias = read("causal_synthesis.conditioning.input.bias", inner)?;
        let active: Vec<_> = first
            .chunks_exact(hidden)
            .zip(bias)
            .map(|(row, b)| (row[0] + b).max(0.))
            .collect();
        let second = read("causal_synthesis.conditioning.output.weight", width * inner)?;
        let mut projected = read("causal_synthesis.conditioning.output.bias", width)?;
        for (value, row) in projected.iter_mut().zip(second.chunks_exact(inner)) {
            *value += row.iter().zip(&active).map(|(x, y)| x * y).sum::<f32>();
        }
        let length = projected
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt()
            .max(config.l2_epsilon);
        let ids = [1, config.text_eos_token_id, config.audio_bos_token_id];
        let plain = complete(weights.submit(|d| d.gather(TEXT, &ids))?)?;
        let mut expected = complete(weights.read(plain, 3 * width)?)?;
        for (x, y) in expected.iter_mut().zip(projected) {
            *x += y / length;
        }
        for (x, y) in actual.iter().zip(expected) {
            assert!((x - y).abs() < 1e-6);
        }
        Ok(mark)
    }

    #[test]
    fn conditioned_codes_commit_only_fed_rows_and_consume_the_terminal_draw() -> Result<()> {
        let input = Rc::clone(&synthesis_fixture().input);
        let config = input.plan.conditioning;
        let policy = input.plan.sampling;
        let sampler = Sampling {
            temperature: policy.temperature,
            ..Sampling::default()
        };
        let suffix = [config.text_eos_token_id, config.audio_bos_token_id];
        let plain = complete(input.weights.submit(|d| d.gather(TEXT, &suffix))?)?;
        let width = input.sequence.config().hidden_size as usize;
        let rows = complete(input.weights.read(plain, 2 * width)?)?;
        let reference = complete(input.sequence.forward_embeddings(
            None,
            rows,
            SequenceOutput::Scores,
        )?)?;
        let seed = (0..1024)
            .find(|&seed| {
                let mut rng = seed;
                sampler.sample(&reference.scores, [].into_iter(), &mut rng)
                    == Ok(policy.eos_token_id)
            })
            .unwrap_or_else(|| panic!("no first-draw EOS"));
        let mut expected = seed;
        sampler.sample(&reference.scores, [].into_iter(), &mut expected)?;
        let initial = Rc::new(UnitState::new(seed));
        let (ended, codes) = complete(UnitTask::begin(
            Rc::clone(&input),
            Rc::clone(&initial),
            vec![],
            3,
            0,
            true,
        )?)?;
        assert!(codes.is_empty());
        assert_eq!(ended.rng, expected);
        assert_eq!(
            ended.prefix.as_ref().map(SequencePrefix::logical_length),
            Some(2)
        );

        let mark = projected_mark(&input)?;
        let start = |prior, count| {
            UnitTask::begin(
                Rc::clone(&input),
                prior,
                vec![Rc::clone(&mark); count],
                3,
                3,
                false,
            )
        };
        let count = usize::try_from(PAGE_ROWS + 1).map_err(|_| ExecutorError::Overflow("rows"))?;
        let mut cancelled = start(Rc::clone(&initial), count)?;
        assert!(matches!(cancelled.poll_step(), CompletionPoll::Pending));
        cancelled.cancel()?;
        let (next, codes) = complete(start(initial, count)?)?;
        for _ in 1..3 {
            sampler.sample(&[0.], [].into_iter(), &mut expected)?;
        }
        assert_eq!(next.rng, expected);
        assert_eq!(codes.len(), 2);
        let prefix = next
            .prefix
            .as_ref()
            .ok_or(ExecutorError::CompletionConsumed)?;
        assert_eq!(prefix.token_history(), codes.as_slice());
        assert_eq!(prefix.logical_length(), PAGE_ROWS + 4);
        let room = input.sequence.limits().max_logical_tokens - prefix.logical_length();
        let exact = usize::try_from(room - 3).map_err(|_| ExecutorError::Overflow("rows"))?;
        assert!(matches!(
            start(Rc::clone(&next), exact + 1),
            Err(ExecutorError::OutOfBounds(_))
        ));
        let (full, _) = complete(start(next, exact)?)?;
        assert_eq!(
            full.prefix.as_ref().map(SequencePrefix::logical_length),
            Some(input.sequence.limits().max_logical_tokens)
        );
        Ok(())
    }
}
