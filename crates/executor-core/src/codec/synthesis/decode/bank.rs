//! Run the source residuals, then each independent branch of the fused input.

use std::rc::Rc;

use minifield_engine_api::{
    AllocationClass::Scratch, EncoderOps, ExecutorError, Result, SignalActivation,
};

use super::super::flow::index_f32;
use super::{DecodeTask, Next, Tensor, Work, left};

pub(super) enum Side<B: EncoderOps> {
    First(Tensor<B>),
    Second(Tensor<B>),
}

pub(super) struct Bank<B: EncoderOps> {
    // Initially the upsampled rows; after source addition the common input.
    base: Tensor<B>,
    branch: Option<usize>,
    pair: usize,
    sum: Option<Tensor<B>>,
}

impl<B: EncoderOps> Bank<B> {
    pub(super) fn source(base: Tensor<B>) -> Self {
        Self {
            base,
            branch: None,
            pair: 0,
            sum: None,
        }
    }

    fn stem(&self, stage: usize, side: &Side<B>) -> String {
        let pair = self.pair;
        let side = match side {
            Side::First(_) => "first",
            Side::Second(_) => "second",
        };
        match self.branch {
            None => format!("harmonic.stages.{stage}.source_bank.pairs.{pair}.{side}"),
            Some(i) => format!("harmonic.stages.{stage}.banks.{i}.pairs.{pair}.{side}"),
        }
    }
}

impl<B: EncoderOps> DecodeTask<B> {
    pub(super) fn snake(&self, bank: Bank<B>, side: Side<B>, x: &B::Buffer) -> Result<Work<B>> {
        let weights = &self.input.weights;
        let mut stem = bank.stem(self.stage, &side);
        let len = stem.len();
        stem.push_str(".alpha");
        let mode = SignalActivation::Snake {
            alpha: weights.dense(&stem)?,
            epsilon: self.input.plan.harmonic.snake_epsilon,
        };
        let task = weights.submit(|d| d.signal(x, self.rows, self.width, mode))?;
        stem.truncate(len);
        Ok(Work::Device(task, Next::Filter(bank, side, stem)))
    }

    pub(super) fn filter(
        &self,
        bank: Bank<B>,
        side: Side<B>,
        stem: &str,
        x: Tensor<B>,
    ) -> Result<Work<B>> {
        let cfg = &self.input.plan.harmonic;
        let kernel = match bank.branch {
            None => cfg.stages[self.stage].source_bank_kernel,
            Some(i) => cfg.bank_kernels[i],
        };
        let [first, second] = cfg.pair_dilations[bank.pair];
        let (dilation, next) = match side {
            Side::First(skip) => (first, Next::Second(bank, skip)),
            Side::Second(skip) => (second, Next::Residual(bank, skip)),
        };
        let spec = left(kernel, dilation);
        let layer = self
            .input
            .weights
            .temporal(stem, x, self.rows, self.width, spec)?;
        Ok(Work::Layer(layer, next))
    }

    pub(super) fn add(&self, a: &B::Buffer, b: &B::Buffer, next: Next<B>) -> Result<Work<B>> {
        let shape = [self.rows, self.width];
        let task = self
            .input
            .weights
            .submit(|d| d.make(&shape, Scratch, |backend, out| backend.add(out, a, b)))?;
        Ok(Work::Device(task, next))
    }

    pub(super) fn advance_pair(&mut self, mut bank: Bank<B>, value: Tensor<B>) -> Result<Work<B>> {
        bank.pair += 1;
        if bank.pair < self.input.plan.harmonic.pair_dilations.len() {
            return self.snake(bank, Side::First(Rc::clone(&value)), &value);
        }
        let Some(index) = bank.branch else {
            return self.add(&bank.base, &value, Next::Branch);
        };
        if let Some(sum) = bank.sum {
            self.add(&sum, &value, Next::Accumulate(bank.base, index + 1))
        } else {
            self.accumulate(bank.base, index + 1, value)
        }
    }

    pub(super) fn branch(
        &self,
        base: Tensor<B>,
        index: usize,
        sum: Option<Tensor<B>>,
    ) -> Result<Work<B>> {
        let bank = Bank {
            base: Rc::clone(&base),
            branch: Some(index),
            pair: 0,
            sum,
        };
        let skip = Rc::clone(&base);
        self.snake(bank, Side::First(base), &skip)
    }

    pub(super) fn accumulate(
        &mut self,
        base: Tensor<B>,
        next: usize,
        sum: Tensor<B>,
    ) -> Result<Work<B>> {
        let count = self.input.plan.harmonic.bank_kernels.len();
        if next == count {
            self.stage += 1;
            return if count == 1 {
                self.activate(&sum)
            } else {
                self.average(&sum)
            };
        }
        self.branch(base, next, Some(sum))
    }

    fn average(&self, sum: &B::Buffer) -> Result<Work<B>> {
        let count = u32::try_from(self.input.plan.harmonic.bank_kernels.len())
            .map_err(|_| ExecutorError::Overflow("residual branch count"))?;
        let scale = index_f32(count).recip();
        let shape = [self.rows, self.width];
        let task = self.input.weights.submit(|device| {
            let zero = device.zeros(&shape, Scratch)?;
            device.make(&shape, Scratch, |backend, out| {
                backend.scaled_add(out, &zero, sum, scale)
            })
        })?;
        Ok(Work::Device(task, Next::Activate))
    }
}
