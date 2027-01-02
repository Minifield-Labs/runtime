//! Partition only after the complete inventory has been checked. The nested
//! sequences keep their own positions and never participate in the root cut.

use std::{cell::RefCell, collections::HashMap, rc::Rc};

use minifield_engine_api::{ExecutorError, InferenceOps, Result};

use super::{
    AudioConfig, BundlePlan, CodecConfig, MediaPlan, PredictorConfig, RootPlan,
    synthesis::SynthesisPlan,
};
use crate::{
    ModelWeightPlan, WeightPlan,
    sequence::{config::SYNTHESIS_COMPONENTS, stage::placement::StageExtras},
};

mod demand;

pub(in crate::session) struct PlacedEnds {
    pub(crate) audio: Option<AudioConfig>,
    pub(crate) predictor: Option<PredictorConfig>,
    pub(crate) codec: Option<CodecConfig>,
    pub(crate) synthesis: Option<Box<SynthesisPlan>>,
    pub(crate) media: [MediaPlan; 2],
}

impl BundlePlan {
    pub(in crate::session) fn split_placed(self) -> Result<(ModelWeightPlan, PlacedEnds)> {
        let RootPlan::Sequence(root) = self.root else {
            return Err(ExecutorError::Unsupported("placed sequence root required"));
        };
        let audio = self.audio;
        let predictor = self.predictor;
        let codec = self.codec;
        let synthesis = self.synthesis;
        if codec.as_ref().is_some_and(|c| c.sequence.is_none()) {
            return Err(ExecutorError::Unsupported(
                "placed codec requires an independent sequence",
            ));
        }
        let mut media = self.media;
        for role in media
            .plan
            .requirements
            .iter()
            .map(|item| item.role.as_str())
            .chain(media.quant_by_role.keys().map(AsRef::as_ref))
        {
            match role.split_once('.') {
                Some(("audio", _)) if audio.is_some() => {}
                Some(("predictor", _)) if predictor.is_some() => {}
                Some(("codec", _)) if codec.is_some() => {}
                Some((scope, _))
                    if synthesis.is_some() && SYNTHESIS_COMPONENTS.contains(&scope) => {}
                _ => return Err(ExecutorError::UnexpectedTensor),
            }
        }
        // Keep the original allocation for an unsplit inventory or the
        // output components. Only audio moves in a combined graph.
        let mut other = MediaPlan {
            plan: WeightPlan {
                config_name: media.plan.config_name.clone(),
                requirements: Vec::new(),
            },
            quant_by_role: HashMap::new(),
        };
        let media = if predictor.is_none() && codec.is_none() && synthesis.is_none() {
            [media, other]
        } else {
            if audio.is_some() {
                other.plan.requirements.extend(
                    media
                        .plan
                        .requirements
                        .extract_if(.., |item| item.role.starts_with("audio.")),
                );
                other.quant_by_role.extend(
                    media
                        .quant_by_role
                        .extract_if(|role, _| role.starts_with("audio.")),
                );
            }
            [other, media]
        };
        Ok((
            root,
            PlacedEnds {
                audio,
                predictor,
                codec,
                synthesis,
                media,
            },
        ))
    }
}

impl PlacedEnds {
    pub(in crate::session) fn routes(
        &self,
        stages: &[ModelWeightPlan; 2],
    ) -> Result<[WeightPlan; 2]> {
        let route = |lane: usize, nested: &[Option<&ModelWeightPlan>]| {
            let stage = stages[lane].generic_plan();
            let plans = std::iter::once(stage)
                .chain(nested.iter().flatten().map(|plan| plan.generic_plan()))
                .chain(std::iter::once(self.media[lane].generic_plan()));
            let mut requirements = Vec::new();
            requirements
                .try_reserve_exact(plans.clone().map(|p| p.requirements.len()).sum())
                .map_err(|_| ExecutorError::ResourceLimit("cannot reserve stage inventory"))?;
            for plan in plans {
                if plan.config_name != stage.config_name {
                    return Err(ExecutorError::InvalidLayout(
                        "inconsistent stage configuration",
                    ));
                }
                requirements.extend_from_slice(&plan.requirements);
            }
            Ok(WeightPlan {
                config_name: stage.config_name.clone(),
                requirements,
            })
        };
        let entry = [self.audio.as_ref().and_then(|a| a.sequence.as_ref())];
        let exit = [
            self.predictor.as_ref().map(|p| &p.sequence),
            self.codec.as_ref().and_then(|c| c.sequence.as_ref()),
            self.synthesis.as_ref().map(|s| &s.sequence),
        ];
        Ok([route(0, &entry)?, route(1, &exit)?])
    }

    pub(in crate::session) fn extras<B: InferenceOps>(
        &self,
        backends: &[Rc<RefCell<B>>; 2],
        max_tokens: u64,
    ) -> Result<[StageExtras<'_>; 2]> {
        let borrow = |lane: usize| {
            backends[lane]
                .try_borrow()
                .map_err(|_| ExecutorError::BackendFailure("placed backend is busy"))
        };
        let mut extras = [StageExtras::default(), StageExtras::default()];
        if let Some(audio) = &self.audio
            && audio.streamed.is_some()
        {
            let device = borrow(0)?;
            let sequence = audio.preflight_streamed(&*device)?;
            let demand = audio.streamed_demand(&*device)?;
            demand.validate_device(device.capabilities())?;
            extras[0] = StageExtras {
                plans: vec![sequence.generic_plan(), self.media[0].generic_plan()],
                generated_weight_bytes: 0,
                mel_replay_rows: 0,
                base_bytes: 0,
                history_bytes: demand.history_bytes,
                append_bytes: demand.history_bytes,
                streamed_cache: Some(demand.cache),
                scratch_bytes: demand.scratch_bytes,
                host_bytes: demand.host_bytes,
                largest_allocation_bytes: demand.largest_allocation_bytes,
            };
        }
        if let Some(plan) = &self.synthesis {
            let device = borrow(1)?;
            let positions = plan
                .sequence
                .config()
                .max_position_embeddings
                .ok_or(ExecutorError::InvalidArgument("missing code context"))?;
            plan.sequence.validate_stage_kernels(&*device, positions)?;
            let demand = plan.device_demand(&*device)?;
            let device_bytes = demand.device_bytes()?;
            // Device and combined peaks can occur in different phases. Only
            // their difference is incremental over the device reservation.
            let scratch_bytes = device_bytes
                .checked_sub(demand.base_bytes)
                .and_then(|n| n.checked_sub(demand.history_bytes))
                .and_then(|n| n.checked_sub(demand.append_bytes))
                .ok_or(ExecutorError::Overflow("synthesis device scratch"))?;
            let host_bytes = demand
                .total_bytes()?
                .checked_sub(device_bytes)
                .ok_or(ExecutorError::Overflow("synthesis host staging"))?;
            extras[1] = StageExtras {
                plans: vec![plan.sequence.generic_plan(), self.media[1].generic_plan()],
                generated_weight_bytes: 0,
                mel_replay_rows: 0,
                base_bytes: demand.base_bytes,
                history_bytes: demand.history_bytes,
                append_bytes: demand.append_bytes,
                streamed_cache: None,
                scratch_bytes,
                host_bytes,
                largest_allocation_bytes: demand.largest_allocation_bytes,
            };
        }
        demand::ordinary(self, backends, max_tokens, &mut extras)?;
        Ok(extras)
    }
}
