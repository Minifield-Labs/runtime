use super::{EncoderConfig, parse_encoder_config};
use crate::{
    LoadRequest, LoaderError, LoaderLimits, LoaderPoll, LoaderResourceReport, LoaderStage,
    ModelTypedWeights, ModelWeightPlan, ModelWeightRole, ResolvedWeight, TypedWeights,
    WeightFormat, WeightLoadTask, WeightPlan,
    loaders::safetensors::{CheckedHeader, inspect},
    sequence::weights::DenseDtypeResolver,
};
use minifield_engine_api::{
    AssetProvider, ExecutorError, InferenceCompletion, InferenceOps, Result,
};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PointerWeightRole {
    StartQuery,
    StartKey,
    EndQuery,
    EndKey,
}

impl PointerWeightRole {
    const ALL: [Self; 4] = [
        Self::StartQuery,
        Self::StartKey,
        Self::EndQuery,
        Self::EndKey,
    ];

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::StartQuery => "pointer.start_query",
            Self::StartKey => "pointer.start_key",
            Self::EndQuery => "pointer.end_query",
            Self::EndKey => "pointer.end_key",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EncoderWeightPlan {
    config: Box<EncoderConfig>,
    backbone: ModelWeightPlan,
}

impl EncoderWeightPlan {
    pub fn from_config_with_quantization(
        config: EncoderConfig,
        format: WeightFormat,
        overrides: &HashMap<String, WeightFormat>,
    ) -> Result<Self> {
        Self::from_config_with_quantization_and_dtype(config, format, overrides, None)
    }

    pub(crate) fn from_config_with_quantization_and_dtype(
        config: EncoderConfig,
        format: WeightFormat,
        overrides: &HashMap<String, WeightFormat>,
        dense_dtype: Option<DenseDtypeResolver<'_>>,
    ) -> Result<Self> {
        if config.backbone.is_composed() {
            return Err(ExecutorError::Unsupported(
                "pointer encoder requires complete sequence blocks",
            ));
        }
        if !(1..=4096).contains(&config.pointer_width) {
            return Err(ExecutorError::InvalidShape(
                "pointer projection width must be in 1..=4096",
            ));
        }
        let mut backbone = ModelWeightPlan::pointer_backbone_with_dtype(
            config.backbone.clone(),
            format,
            overrides,
            dense_dtype,
        )?;
        for role in PointerWeightRole::ALL {
            backbone.add_pointer_projection(role.name(), config.pointer_width, dense_dtype)?;
        }
        Ok(Self {
            config: Box::new(config),
            backbone,
        })
    }

    #[must_use]
    pub fn config(&self) -> &EncoderConfig {
        &self.config
    }
    #[must_use]
    pub fn generic_plan(&self) -> &WeightPlan {
        self.backbone.generic_plan()
    }

    #[must_use]
    pub const fn format(&self) -> WeightFormat {
        self.backbone.format()
    }
    #[must_use]
    pub fn role_quant(&self, role: ModelWeightRole) -> WeightFormat {
        self.backbone.role_quant(role)
    }
    pub fn physical_parameter_count(&self) -> Result<u64> {
        self.backbone.physical_parameter_count()
    }

    pub(crate) fn bind<Buffer>(
        &self,
        inner: TypedWeights<Buffer>,
    ) -> Result<EncoderTypedWeights<Buffer>> {
        let mut projections = [0; 4];
        for role in PointerWeightRole::ALL {
            projections[role as usize] = inner.index_for_role(role.name())?;
        }
        Ok(EncoderTypedWeights {
            config: self.config.clone(),
            backbone: self.backbone.bind(inner)?,
            projections,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EncoderLoadRequest {
    request: LoadRequest,
    plan: EncoderWeightPlan,
    checked_header: Option<CheckedHeader>,
}

impl EncoderLoadRequest {
    /// Discover the backbone storage from a checked header and select the pointer head.
    pub fn discover(
        config_bytes: Vec<u8>,
        expected_config_sha256: [u8; 32],
        asset: &[u8],
        expected_asset_sha256: [u8; 32],
        limits: LoaderLimits,
    ) -> Result<Self> {
        let stored = inspect(config_bytes.len(), asset, limits)?;
        let mut request = Self::with_dtype(
            config_bytes,
            expected_config_sha256,
            stored.header.parsed.asset_bytes,
            expected_asset_sha256,
            limits,
            stored.format,
            &stored.quantization,
            Some(&|name| stored.dense_dtypes.get(name).copied()),
        )?;
        request.checked_header = Some(stored.header);
        Ok(request)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_quantization(
        config_bytes: Vec<u8>,
        expected_config_sha256: [u8; 32],
        declared_asset_bytes: u64,
        expected_asset_sha256: [u8; 32],
        limits: LoaderLimits,
        format: WeightFormat,
        overrides: &HashMap<String, WeightFormat>,
    ) -> Result<Self> {
        Self::with_dtype(
            config_bytes,
            expected_config_sha256,
            declared_asset_bytes,
            expected_asset_sha256,
            limits,
            format,
            overrides,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_dtype(
        config_bytes: Vec<u8>,
        expected_config_sha256: [u8; 32],
        declared_asset_bytes: u64,
        expected_asset_sha256: [u8; 32],
        limits: LoaderLimits,
        format: WeightFormat,
        overrides: &HashMap<String, WeightFormat>,
        dense_dtype: Option<DenseDtypeResolver<'_>>,
    ) -> Result<Self> {
        limits.config_size(config_bytes.len())?;
        let config = parse_encoder_config(&config_bytes)?;
        let plan = EncoderWeightPlan::from_config_with_quantization_and_dtype(
            config,
            format,
            overrides,
            dense_dtype,
        )?;
        plan.generic_plan().validate_quantization(overrides)?;
        let request = LoadRequest {
            config_name: plan.generic_plan().config_name.clone(),
            config_bytes,
            expected_config_sha256,
            declared_asset_bytes,
            expected_asset_sha256,
            plan: plan.generic_plan().clone(),
            limits,
        };
        Ok(Self {
            request,
            plan,
            checked_header: None,
        })
    }
    #[must_use]
    pub fn plan(&self) -> &EncoderWeightPlan {
        &self.plan
    }
}

pub struct EncoderWeightLoadTask<Read, Fence, Buffer> {
    task: WeightLoadTask<Read, Fence, Buffer>,
    plan: EncoderWeightPlan,
}

impl<Read, Fence, Buffer> EncoderWeightLoadTask<Read, Fence, Buffer>
where
    Read: InferenceCompletion<Output = minifield_engine_api::AssetBytes>,
    Fence: InferenceCompletion<Output = ()>,
{
    pub fn begin(request: EncoderLoadRequest) -> core::result::Result<Self, LoaderError> {
        Ok(Self {
            plan: request.plan,
            task: WeightLoadTask::begin_checked(request.request, request.checked_header)?,
        })
    }
    #[must_use]
    pub const fn resource_report(&self) -> LoaderResourceReport {
        self.task.resource_report()
    }
    pub fn cancel(&mut self) -> core::result::Result<(), LoaderError> {
        self.task.cancel()
    }
    pub fn poll_step<P, B>(
        &mut self,
        provider: &mut P,
        backend: &mut B,
    ) -> LoaderPoll<EncoderTypedWeights<Buffer>>
    where
        P: AssetProvider<Read = Read>,
        B: InferenceOps<Buffer = Buffer, Fence = Fence>,
    {
        match self.task.poll_step(provider, backend) {
            LoaderPoll::Pending => LoaderPoll::Pending,
            LoaderPoll::Ready(Err(error)) => LoaderPoll::Ready(Err(error)),
            LoaderPoll::Ready(Ok(inner)) => {
                LoaderPoll::Ready(self.plan.bind(inner).map_err(|cause| LoaderError {
                    stage: LoaderStage::FinalFence,
                    cause,
                }))
            }
        }
    }
}

#[derive(Debug)]
pub struct EncoderTypedWeights<Buffer> {
    config: Box<EncoderConfig>,
    backbone: ModelTypedWeights<Buffer>,
    projections: [usize; 4],
}

impl<Buffer> EncoderTypedWeights<Buffer> {
    #[must_use]
    pub fn config(&self) -> &EncoderConfig {
        &self.config
    }

    #[must_use]
    pub fn inner(&self) -> &TypedWeights<Buffer> {
        self.backbone.inner()
    }

    #[must_use]
    pub fn backbone(&self) -> &ModelTypedWeights<Buffer> {
        &self.backbone
    }

    #[must_use]
    pub const fn format(&self) -> WeightFormat {
        self.backbone.format()
    }

    #[must_use]
    pub fn role_quant(&self, role: ModelWeightRole) -> WeightFormat {
        self.backbone.role_quant(role)
    }

    pub fn pointer(&self, role: PointerWeightRole) -> Result<&Buffer> {
        Ok(self.inner().tensors()[self.projections[role as usize]].buffer())
    }

    pub fn dense(&self, role: ModelWeightRole) -> Result<&Buffer> {
        self.backbone.buffer_for(role)
    }

    pub fn resolve(&self, role: ModelWeightRole) -> Result<ResolvedWeight<'_, Buffer>> {
        self.backbone.resolve(role)
    }
}
