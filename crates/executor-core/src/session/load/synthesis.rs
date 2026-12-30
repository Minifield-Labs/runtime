//! Keep the bound candidate private until its immutable prompt is ready.

use super::ResidentModel;
use crate::codec::synthesis::PrepareTask;
use minifield_engine_api::{
    CompletionPoll, EncoderOps, ExecutorError, InferenceCompletion, Result,
};

pub(super) struct Preparing<B: EncoderOps> {
    // Retire unfinished device work before releasing the graph and its lanes.
    task: PrepareTask<B>,
    model: Option<ResidentModel<B>>,
}

impl<B: EncoderOps> Preparing<B> {
    pub(super) fn new(task: PrepareTask<B>, model: ResidentModel<B>) -> Box<Self> {
        Box::new(Self {
            task,
            model: Some(model),
        })
    }
}

impl<B: EncoderOps> InferenceCompletion for Preparing<B> {
    type Output = ResidentModel<B>;

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        let CompletionPoll::Ready(result) = self.task.poll_step() else {
            return CompletionPoll::Pending;
        };
        CompletionPoll::Ready(result.and_then(|()| {
            let model = self.model.take().ok_or(ExecutorError::CompletionConsumed)?;
            model.graph.validate_live()?;
            Ok(model)
        }))
    }

    fn cancel(&mut self) -> Result<()> {
        self.task.cancel()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::{
        BundleLoadTask,
        fixtures::{Fixture, backend, options},
        load::Phase,
    };
    use minifield_engine_api::InferenceOps;
    use std::rc::Rc;

    #[test]
    fn first_poll_rejects_replacement_after_synthesis_preflight() -> Result<()> {
        let lane = backend();
        let mut task = BundleLoadTask::new(
            Rc::clone(&lane),
            Fixture::text().synthesis().source(),
            options(),
        )?;
        let replacement = backend();
        lane.swap(&replacement);
        let before = lane.borrow().resource_report();
        assert!(matches!(
            task.poll_step(),
            CompletionPoll::Ready(Err(ExecutorError::WrongBackend))
        ));
        assert_eq!(lane.borrow().resource_report(), before);
        Ok(())
    }

    #[test]
    fn first_poll_rejects_stale_streamed_preflight() -> Result<()> {
        let lane = backend();
        let mut task = BundleLoadTask::new(
            Rc::clone(&lane),
            Fixture::text().streamed().source(),
            options(),
        )?;
        lane.borrow_mut().advance_generation()?;
        let before = lane.borrow().resource_report();
        assert!(matches!(
            task.poll_step(),
            CompletionPoll::Ready(Err(ExecutorError::StaleBuffer))
        ));
        assert_eq!(lane.borrow().resource_report(), before);
        Ok(())
    }

    #[test]
    fn guided_flow_rejects_nonfinite_prompt_before_publication() -> Result<()> {
        let mut fixture = Fixture::text().synthesis();
        // A finite velocity bias overflows only when scaled by guidance.
        fixture
            .tensors
            .get_mut("flow.estimator.output.bias")
            .ok_or(ExecutorError::MissingRequiredTensor)?
            .1[0] = f32::MAX;
        let lane = backend();
        let mut task = BundleLoadTask::new(Rc::clone(&lane), fixture.source(), options())?;
        for _ in 0..20_000 {
            let preparing = matches!(task.phase, Phase::Preparing(_));
            if let CompletionPoll::Ready(result) = task.poll_step() {
                assert!(preparing && result.is_err());
                drop(task);
                lane.borrow().poll_retired_fences()?;
                assert_eq!(lane.borrow().resource_report().resident_weight_bytes, 0);
                return Ok(());
            }
        }
        panic!("poisoned synthesis load did not terminate");
    }

    #[test]
    fn cancelled_synthesis_preparation_releases_unpublished_graph() -> Result<()> {
        let lane = backend();
        let mut task = BundleLoadTask::new(
            Rc::clone(&lane),
            Fixture::text().synthesis().source(),
            options(),
        )?;
        for _ in 0..20_000 {
            assert!(matches!(task.poll_step(), CompletionPoll::Pending));
            if matches!(task.phase, Phase::Preparing(_)) {
                break;
            }
        }
        assert!(matches!(task.phase, Phase::Preparing(_)));
        assert!(matches!(task.poll_step(), CompletionPoll::Pending));
        assert!(lane.borrow().resource_report().resident_weight_bytes > 0);
        task.cancel()?;
        assert!(matches!(
            task.poll_step(),
            CompletionPoll::Ready(Err(ExecutorError::Cancelled))
        ));
        lane.borrow().poll_retired_fences()?;
        assert_eq!(lane.borrow().resource_report().resident_weight_bytes, 0);
        Ok(())
    }
}
