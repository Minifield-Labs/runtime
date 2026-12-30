//! A resident condition and transform shared by independent synthesis turns.

use std::{
    cell::{Cell, OnceCell},
    rc::Rc,
};

use minifield_engine_api::{
    AllocationClass, CenteredSpectrumSpec, CompletionPoll, EncoderOps, ExecutorError,
    InferenceCompletion, Result,
};

use crate::{
    SequenceExecutor,
    session::{
        media::{DeviceTask, MediaWeights, Tensor},
        schema::synthesis::SynthesisPlan,
    },
};

mod causal;
mod decode;
mod encoder;
mod estimator;
mod flow;
mod history;
mod source;
mod turn;
mod wave;

use flow::{FlowBase, PrimeTask};
pub(crate) use turn::{SynthesisTask, Turn};

pub(crate) struct Inputs<B: EncoderOps> {
    pub(crate) plan: Rc<SynthesisPlan>,
    pub(crate) weights: Rc<MediaWeights<B>>,
    pub(crate) sequence: SequenceExecutor<B>,
}

/// A confirmed selection in feed order, with one normalized root row per ID.
pub(crate) struct Mark<B: EncoderOps> {
    pub(crate) ids: Vec<u32>,
    pub(crate) rows: Tensor<B>,
}

struct Base<B: EncoderOps> {
    flow: Rc<FlowBase<B>>,
    spectrum: Tensor<B>,
}

pub(crate) struct Synthesis<B: EncoderOps> {
    pub(crate) input: Rc<Inputs<B>>,
    started: Cell<bool>,
    base: OnceCell<Base<B>>,
}

impl<B: EncoderOps> Synthesis<B> {
    pub(crate) fn new(
        plan: Box<SynthesisPlan>,
        weights: Rc<MediaWeights<B>>,
        sequence: SequenceExecutor<B>,
    ) -> Rc<Self> {
        Rc::new(Self {
            input: Rc::new(Inputs {
                plan: plan.into(),
                weights,
                sequence,
            }),
            started: Cell::new(false),
            base: OnceCell::new(),
        })
    }

    pub(crate) fn sequence(&self) -> &SequenceExecutor<B> {
        &self.input.sequence
    }

    pub(crate) fn plan(&self) -> &SynthesisPlan {
        &self.input.plan
    }

    pub(crate) fn base_bytes(&self) -> Result<u64> {
        Ok(self.plan().demand()?.base_bytes)
    }

    pub(crate) fn prepare(self: &Rc<Self>) -> Result<PrepareTask<B>> {
        // Failed or cancelled candidates are discarded, never re-primed.
        if self.started.replace(true) {
            return Err(ExecutorError::CompletionConsumed);
        }
        self.sequence().validate_live()?;
        Ok(PrepareTask {
            graph: Rc::clone(self),
            prime: Some(PrimeTask::begin(Rc::clone(&self.input))?),
            upload: None,
        })
    }

    fn upload(&self, flow: Rc<FlowBase<B>>) -> Result<DeviceTask<B, Base<B>>> {
        let spectral = &self.plan().harmonic.spectral;
        let spec = CenteredSpectrumSpec {
            fft_size: spectral.fft_size,
            hop: spectral.hop,
        };
        let shape = spec.plan_shape()?;
        let coefficients = spec.coefficients()?;
        self.input.weights.submit(|device| {
            let spectrum = device.upload(&shape, &coefficients, AllocationClass::Cache)?;
            Ok(Base { flow, spectrum })
        })
    }
}

pub(crate) struct PrepareTask<B: EncoderOps> {
    graph: Rc<Synthesis<B>>,
    prime: Option<PrimeTask<B>>,
    upload: Option<DeviceTask<B, Base<B>>>,
}

impl<B: EncoderOps> InferenceCompletion for PrepareTask<B> {
    type Output = ();

    fn poll_step(&mut self) -> CompletionPoll<()> {
        if let Some(task) = &mut self.prime {
            let CompletionPoll::Ready(result) = task.poll_step() else {
                return CompletionPoll::Pending;
            };
            self.prime = None;
            return match result.and_then(|flow| self.graph.upload(flow)) {
                Ok(upload) => {
                    self.upload = Some(upload);
                    CompletionPoll::Pending
                }
                Err(error) => CompletionPoll::Ready(Err(error)),
            };
        }
        let Some(task) = &mut self.upload else {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        };
        let CompletionPoll::Ready(result) = task.poll_step() else {
            return CompletionPoll::Pending;
        };
        self.upload = None;
        CompletionPoll::Ready(result.and_then(|base| {
            self.graph.sequence().validate_live()?;
            self.graph
                .base
                .set(base)
                .map_err(|_| ExecutorError::CompletionConsumed)
        }))
    }

    fn cancel(&mut self) -> Result<()> {
        if let Some(mut task) = self.prime.take() {
            task.cancel()
        } else if let Some(mut task) = self.upload.take() {
            task.cancel()
        } else {
            Err(ExecutorError::CompletionConsumed)
        }
    }
}
