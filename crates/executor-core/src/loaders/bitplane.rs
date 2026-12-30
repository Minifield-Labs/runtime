//! A single validated vocabulary pair, never a second copy of the model.

use super::{LoaderResourceReport, WeightLayout, publication::Publication};
use crate::bitplane::SplitBuilder;
use minifield_engine_api::{
    AllocationClass, AssetBytes, BitplaneLayout, BitplaneScale, BitplaneSpec, ExecutorError,
    InferenceOps, Result, Shape,
};
use std::rc::Rc;

/// Logical roles, resolved against the complete validated inventory, including aliases.
pub(crate) struct HeadRequest {
    pub(crate) roles: [String; 2],
    pub(crate) expected_rows: u64,
}

#[derive(Debug)]
pub(crate) enum HeadPart {
    Planes(Rc<BitplaneSpec>),
    Metadata(Rc<BitplaneSpec>),
}

impl HeadPart {
    pub(super) fn bytes(&self) -> u64 {
        match self {
            Self::Planes(spec) => spec.code_bytes(),
            Self::Metadata(spec) => spec.metadata_bytes(),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Pair {
    pub(super) codes: usize,
    pub(super) scales: usize,
    vocab: u64,
    width: u64,
    layout: BitplaneLayout,
}

impl HeadRequest {
    pub(super) fn bind<B: InferenceOps>(
        self,
        backend: &B,
        publication: &Publication<B::Fence, B::Buffer>,
    ) -> Result<Option<Pair>> {
        let Some(layout) = backend
            .bitplane_head_layout()
            .filter(|layout| layout.screens(self.expected_rows))
        else {
            return Ok(None);
        };
        let codes = publication.role_index(&self.roles[0])?;
        let scales = publication.role_index(&self.roles[1])?;
        let shape = publication.requirement(codes).source_shape;
        let (vocab, width) = (shape.dim(0)?, shape.dim(1)?);
        if publication.layout(codes) != WeightLayout::SignedInt8Codes
            || publication.layout(scales) != WeightLayout::Identity
            || publication.requirement(scales).source_shape != Shape::new(&[vocab, width / 128])?
        {
            return Err(ExecutorError::InvalidLayout(
                "invalid INT8 vocabulary bindings",
            ));
        }
        Ok(Some(Pair {
            codes,
            scales,
            vocab,
            width,
            layout,
        }))
    }
}

impl Pair {
    fn check_budget(self, scale: BitplaneScale, budget: u64) -> Result<BitplaneSpec> {
        let spec = BitplaneSpec::new(self.vocab, self.width, self.layout, scale)?;
        let bytes = spec
            .code_bytes()
            .checked_add(spec.code_bytes() / 128 * 4)
            .and_then(|n| n.checked_add(spec.assigned_bytes()))
            .ok_or(ExecutorError::Overflow("bitplane staging bytes"))?;
        if bytes > budget {
            return Err(ExecutorError::ResourceLimit(
                "INT8 head preparation exceeds retained host limit",
            ));
        }
        Ok(spec)
    }

    pub(super) fn prepare(
        self,
        codes: AssetBytes,
        scales: Vec<f32>,
        encoding: BitplaneScale,
        budget: u64,
    ) -> Result<Preparation> {
        let spec = self.check_budget(encoding, budget)?;
        if codes.len() as u64 != spec.code_bytes() || scales.len() as u64 != spec.code_bytes() / 128
        {
            return Err(ExecutorError::InvalidShape(
                "INT8 head source lengths differ from plan",
            ));
        }
        Ok(Preparation {
            pair: self,
            spec: Rc::new(spec),
            state: Stage::Build {
                codes,
                scales,
                builder: SplitBuilder::new(spec)?,
                offset: 0,
            },
        })
    }
}

enum Stage {
    Build {
        codes: AssetBytes,
        scales: Vec<f32>,
        builder: SplitBuilder,
        offset: usize,
    },
    Upload {
        codes: Vec<u8>,
        metadata: Vec<u8>,
    },
    Metadata(Vec<u8>),
}

pub(super) struct Preparation {
    pair: Pair,
    spec: Rc<BitplaneSpec>,
    state: Stage,
}

impl Preparation {
    pub(super) fn report(&self, report: &mut LoaderResourceReport) {
        report.decoded_f32_bytes = 0;
        report.retained_source_bytes = match &self.state {
            Stage::Build { codes, scales, .. } => {
                report.decoded_f32_bytes = scales.len() as u64 * 4;
                codes.len() as u64 + self.spec.assigned_bytes()
            }
            Stage::Upload { .. } => self.spec.assigned_bytes(),
            Stage::Metadata(_) => self.spec.metadata_bytes(),
        };
    }

    /// Consume the current state so completion or failure immediately releases staging.
    pub(super) fn step<B: InferenceOps>(
        mut self,
        backend: &mut B,
        publication: &mut Publication<B::Fence, B::Buffer>,
    ) -> Result<Option<Self>> {
        self.state = match self.state {
            Stage::Build {
                codes,
                scales,
                mut builder,
                offset,
            } => {
                let width = usize::try_from(self.spec.width())
                    .map_err(|_| ExecutorError::Overflow("INT8 row stride"))?;
                // Whole tiles only, except for the final partial tile.
                let rows = ((256 * 1024 / width) / 8).max(1) * 8;
                let end = offset
                    .saturating_add(rows.saturating_mul(width))
                    .min(codes.len());
                builder.push(
                    &codes.as_slice()[offset..end],
                    &scales[offset / 128..end / 128],
                )?;
                if end == codes.len() {
                    let (codes, metadata) = builder.finish()?;
                    Stage::Upload { codes, metadata }
                } else {
                    Stage::Build {
                        codes,
                        scales,
                        builder,
                        offset: end,
                    }
                }
            }
            Stage::Upload { codes, metadata } => {
                let shape = Shape::new(&[self.spec.vocab(), self.spec.width()])?;
                let buffer =
                    backend.upload_u8_classified(shape, &codes, AllocationClass::Weight)?;
                publication.stage_head(
                    self.pair.codes,
                    buffer,
                    HeadPart::Planes(Rc::clone(&self.spec)),
                )?;
                Stage::Metadata(metadata)
            }
            Stage::Metadata(metadata) => {
                let shape = Shape::new(&[self.spec.metadata_bytes()])?;
                let buffer =
                    backend.upload_u8_classified(shape, &metadata, AllocationClass::Weight)?;
                publication.stage_head(self.pair.scales, buffer, HeadPart::Metadata(self.spec))?;
                return Ok(None);
            }
        };
        Ok(Some(self))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BitplaneHeadPolicy, ModelWeightPlan, WeightFormat, parse_sequence_config};
    use crate::{
        LoaderPoll, SequenceExecutionLimits, SequenceExecutor, StorageDType, loaders::LoadedTensor,
    };
    use minifield_backend_cpu::CpuBackend;
    use minifield_engine_api::{ResourceLimits, TensorBinding};
    use std::collections::HashMap;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Defect {
        UnsupportedLayout,
        MissingMetadata,
        WrongPair,
        IndependentEmbedding,
    }

    #[test]
    fn tagged_pairs_never_fall_back_to_canonical_construction() -> Result<()> {
        for defect in [
            Defect::UnsupportedLayout,
            Defect::MissingMetadata,
            Defect::WrongPair,
            Defect::IndependentEmbedding,
        ] {
            reject_tagged(defect)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn reject_tagged(defect: Defect) -> Result<()> {
        let config = parse_sequence_config(br#"{"hidden_size":256,"intermediate_size":256,"block_auto_adjust_ff_dim":false,"vocab_size":16384,"num_hidden_layers":1,"layer_types":["conv"],"conv_width":3,"tie_word_embeddings":false,"dtype":"float32","norm_eps":0.00001}"#)?;
        let name = if defect == Defect::IndependentEmbedding {
            "model.embed_tokens.weight"
        } else {
            "lm_head.weight"
        };
        let overrides = HashMap::from([(name.to_owned(), WeightFormat::Int8V1)]);
        let model = ModelWeightPlan::from_config_with_quantization(
            config,
            WeightFormat::MixedV1,
            &overrides,
        )?;
        let plan = model.generic_plan();
        let mut backend = CpuBackend::new(
            14,
            ResourceLimits {
                max_allocation_bytes: 32 << 20,
                max_total_bytes: 64 << 20,
                max_pending_operations: 64,
            },
        );
        let spec = Rc::new(BitplaneSpec::new(
            16384,
            256,
            BitplaneLayout::MetalK8,
            BitplaneScale::F16,
        )?);
        let mut publication = Publication::new();
        publication.bind_backend(&backend)?;
        let mut merged = plan.clone();
        merged.requirements.push(crate::WeightRequirement {
            role: "auxiliary".into(),
            tensor_name: "auxiliary.weight".into(),
            storage_dtype: StorageDType::F32,
            source_shape: Shape::new(&[1])?,
            layout: WeightLayout::Identity,
            tied_to_role: None,
        });
        let bindings = merged
            .requirements
            .iter()
            .enumerate()
            .map(|(tensor_index, r)| TensorBinding {
                role: r.role.clone(),
                tensor_index,
            })
            .collect();
        publication.prepare_promoted(&merged, bindings, merged.requirements.len())?;
        for (index, r) in merged.requirements.iter().enumerate() {
            let operator = r.layout.output_shape(r.source_shape)?;
            if r.storage_dtype == StorageDType::U8 {
                let buffer = backend.upload_u8_classified(
                    operator,
                    &vec![0; 16384 * 256],
                    AllocationClass::Weight,
                )?;
                publication.stage_head(index, buffer, HeadPart::Planes(Rc::clone(&spec)))?;
            } else if r.storage_dtype == StorageDType::F16 && defect != Defect::MissingMetadata {
                let bytes = spec.metadata_bytes();
                let buffer = backend.upload_u8_classified(
                    Shape::new(&[bytes])?,
                    &vec![
                        0;
                        usize::try_from(bytes)
                            .map_err(|_| ExecutorError::Overflow("test metadata"))?
                    ],
                    AllocationClass::Weight,
                )?;
                let tag = if defect == Defect::WrongPair {
                    Rc::new(*spec)
                } else {
                    Rc::clone(&spec)
                };
                publication.stage_head(index, buffer, HeadPart::Metadata(tag))?;
            } else {
                let buffer = backend.allocate_f32_classified(operator, AllocationClass::Weight)?;
                publication.stage(
                    index,
                    LoadedTensor::new(
                        r.tensor_name.clone(),
                        r.storage_dtype,
                        r.source_shape,
                        operator,
                        StorageDType::F32,
                        buffer,
                    ),
                )?;
            }
        }
        assert!(matches!(
            publication.poll_step(&mut backend, [0; 32], [0; 32]),
            LoaderPoll::Pending
        ));
        let result = (0..16)
            .find_map(
                |_| match publication.poll_step(&mut backend, [0; 32], [0; 32]) {
                    LoaderPoll::Pending => None,
                    LoaderPoll::Ready(result) => Some(result),
                },
            )
            .ok_or(ExecutorError::BackendFailure("CPU fence pending"))?;
        let mut published = result.map_err(|error| error.cause)?;
        let weights = published.take_plan(plan)?;
        assert_eq!(published.owned_uploaded_bytes(), 4);
        let expected = if defect == Defect::MissingMetadata {
            spec.code_bytes() + spec.code_bytes() / 128 * 4
        } else {
            spec.assigned_bytes()
        };
        let total = weights.owned_uploaded_bytes();
        let bound = model.bind(weights)?;
        assert!(matches!(
            SequenceExecutor::new(
                backend,
                bound,
                SequenceExecutionLimits {
                    max_logical_tokens: 16
                }
            ),
            Err(ExecutorError::InvalidLayout(_))
        ));
        assert_eq!(total, expected + subplan_dense_bytes(plan)?);
        Ok(())
    }

    fn subplan_dense_bytes(plan: &crate::WeightPlan) -> Result<u64> {
        plan.requirements
            .iter()
            .filter(|r| r.storage_dtype == StorageDType::F32)
            .try_fold(0, |n, r| Ok(n + 4 * r.source_shape.element_count()?))
    }

    #[test]
    fn only_a_resolved_int8_lm_output_is_eligible() -> Result<()> {
        let config = parse_sequence_config(br#"{"hidden_size":256,"intermediate_size":256,"block_auto_adjust_ff_dim":false,"vocab_size":16384,"num_hidden_layers":1,"layer_types":["conv"],"conv_width":3,"tie_word_embeddings":true,"dtype":"float32","norm_eps":0.00001}"#)?;
        let auto = BitplaneHeadPolicy::Auto { expected_rows: 8 };
        for format in [
            WeightFormat::Dense,
            WeightFormat::TernaryV1,
            WeightFormat::Nf4V1,
            WeightFormat::Int8V1,
        ] {
            let plan = ModelWeightPlan::from_config_with_format(config.clone(), format)?;
            assert_eq!(
                plan.bitplane_request(auto).is_some(),
                format == WeightFormat::Int8V1
            );
            assert!(
                plan.bitplane_request(BitplaneHeadPolicy::Disabled)
                    .is_none()
            );
        }
        let non_head = HashMap::from([(
            "model.layers.0.feed_forward.w1.weight".into(),
            WeightFormat::Int8V1,
        )]);
        let mixed = ModelWeightPlan::from_config_with_quantization(
            config.clone(),
            WeightFormat::MixedV1,
            &non_head,
        )?;
        assert!(mixed.bitplane_request(auto).is_none());
        let classifier = ModelWeightPlan::from_config_classifier_with_format(
            config.clone(),
            3,
            WeightFormat::Int8V1,
        )?;
        assert!(classifier.bitplane_request(auto).is_none());
        let pointer =
            ModelWeightPlan::pointer_backbone(config, WeightFormat::Int8V1, &HashMap::new())?;
        assert!(pointer.bitplane_request(auto).is_none());
        Ok(())
    }

    #[test]
    fn split_charges_both_sources_and_outputs_before_reserving() -> Result<()> {
        let pair = Pair {
            codes: 0,
            scales: 1,
            vocab: 16384,
            width: 256,
            layout: BitplaneLayout::MetalK8,
        };
        let spec = BitplaneSpec::new(pair.vocab, pair.width, pair.layout, BitplaneScale::F16)?;
        let required = spec.code_bytes() + spec.code_bytes() / 128 * 4 + spec.assigned_bytes();
        assert!(matches!(
            pair.check_budget(BitplaneScale::F16, required - 1),
            Err(ExecutorError::ResourceLimit(_))
        ));
        assert_eq!(pair.check_budget(BitplaneScale::F16, required)?, spec);
        Ok(())
    }
}
