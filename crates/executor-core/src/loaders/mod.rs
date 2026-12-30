//! Checked weight inventories, storage layouts and cooperative format loaders.

use std::collections::HashMap;

use minifield_engine_api::{
    CompletionPoll, DType, ExecutorError, MAX_TENSOR_REQUIREMENTS, Result, Shape,
    TensorRequirement, WeightUpload,
};

use crate::WeightFormat;

pub(crate) mod bitplane;
pub mod gguf;
mod publication;
pub mod safetensors;

pub use publication::{LoadedTensor, TypedWeights};
pub use safetensors::{
    LoadRequest, ParsedAsset, ParsedTensor, WeightLoadTask, parse_safetensors_header,
};

/// Explicit caller bounds for one model asset loader task.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LoaderLimits {
    pub max_asset_bytes: u64,
    pub max_header_bytes: u64,
    pub max_source_tensor_bytes: u64,
    pub max_retained_host_bytes: u64,
    pub max_tensor_name_bytes: usize,
    pub max_tensors: usize,
    pub max_rank: usize,
}

impl LoaderLimits {
    pub(crate) fn config_size(self, bytes: usize) -> Result<u64> {
        self.validate()?;
        let size = u64::try_from(bytes)
            .map_err(|_| ExecutorError::Overflow("config bytes length exceeds u64"))?;
        if size > self.max_retained_host_bytes {
            return Err(ExecutorError::ResourceLimit(
                "config bytes exceed retained host byte limit",
            ));
        }
        Ok(size)
    }

    pub fn validate(self) -> Result<()> {
        if self.max_asset_bytes < 8
            || self.max_header_bytes == 0
            || self.max_source_tensor_bytes == 0
            || self.max_retained_host_bytes == 0
            || self.max_tensor_name_bytes == 0
            || self.max_tensors == 0
            || self.max_rank > minifield_engine_api::MAX_RANK
        {
            return Err(ExecutorError::InvalidArgument(
                "loader limits must be nonzero and fit portable shapes",
            ));
        }
        Ok(())
    }
}

/// Source storage dtype. Dense F16/BF16 roles upload native on backends that
/// advertise support for the role shape, and expand to F32 otherwise. Canonical
/// packed code streams upload U8 unchanged and scales expand to F32.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StorageDType {
    F32,
    BF16,
    F16,
    U8,
}

impl StorageDType {
    #[must_use]
    pub const fn byte_width(self) -> u64 {
        self.as_dtype().byte_width()
    }

    /// Default promoted width when a backend cannot consume native 16-bit
    /// dense weights. Resolved upload widths use [`Self::byte_width`].
    #[must_use]
    pub const fn uploaded_byte_width(self) -> u64 {
        self.promoted_upload().byte_width()
    }

    pub(crate) const fn promoted_upload(self) -> Self {
        match self {
            Self::U8 => Self::U8,
            Self::F32 | Self::BF16 | Self::F16 => Self::F32,
        }
    }

    #[must_use]
    pub const fn as_dtype(self) -> DType {
        match self {
            Self::F32 => DType::F32,
            Self::BF16 => DType::BF16,
            Self::F16 => DType::F16,
            Self::U8 => DType::U8,
        }
    }
}

/// Conversion from source layout to the canonical operator layout, never a private repack.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WeightLayout {
    /// Preserve the source shape. Floating values are checked for finiteness
    /// and uploaded as F32. Generic plans may also upload opaque U8 bytes unchanged.
    Identity,
    /// Dense matrix or table eligible for native 2-byte storage when the
    /// backend supports the source dtype. Operator shape stays unchanged.
    Dense16,
    /// Four two-bit codes per byte. Lane value 3 is reserved.
    TernaryCodes,
    /// Two four-bit indices per byte. Every bit pattern is valid.
    Nf4Codes,
    /// Canonical signed byte stream. The value -128 is reserved.
    SignedInt8Codes,
    /// Stored convolution `[hidden, 1, width]` becomes `[hidden, width]`.
    ConvHiddenSingletonWidth,
}

impl WeightLayout {
    pub(crate) fn code_format(self) -> Option<WeightFormat> {
        match self {
            Self::TernaryCodes => Some(WeightFormat::TernaryV1),
            Self::Nf4Codes => Some(WeightFormat::Nf4V1),
            Self::SignedInt8Codes => Some(WeightFormat::Int8V1),
            Self::Identity | Self::Dense16 | Self::ConvHiddenSingletonWidth => None,
        }
    }

    pub(crate) fn for_codes(format: WeightFormat) -> Result<(Self, u64)> {
        match format {
            WeightFormat::TernaryV1 => Ok((Self::TernaryCodes, 32)),
            WeightFormat::Nf4V1 => Ok((Self::Nf4Codes, 64)),
            WeightFormat::Int8V1 => Ok((Self::SignedInt8Codes, 128)),
            WeightFormat::Dense | WeightFormat::MixedV1 => Err(ExecutorError::InvalidLayout(
                "packed tensor requires a resolved encoding",
            )),
        }
    }

    pub(crate) fn output_shape(self, source: Shape) -> Result<Shape> {
        if self == Self::ConvHiddenSingletonWidth {
            if source.rank() != 3 || source.dim(1)? != 1 {
                return Err(ExecutorError::InvalidShape(
                    "convolution source weight must be [hidden, 1, width]",
                ));
            }
            return Shape::new(&[source.dim(0)?, source.dim(2)?]);
        }
        if let Some(format) = self.code_format() {
            let (_, group_bytes) = Self::for_codes(format)?;
            if source.rank() != 2
                || source.dim(0)? == 0
                || source.dim(1)? == 0
                || !source.dim(1)?.is_multiple_of(group_bytes)
            {
                return Err(ExecutorError::InvalidShape(
                    "packed codes require rank two and complete group-128 rows",
                ));
            }
        }
        Ok(source)
    }
}

/// One logical model role bound to a physical stored tensor.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WeightRequirement {
    pub role: String,
    pub tensor_name: String,
    pub storage_dtype: StorageDType,
    pub source_shape: Shape,
    pub layout: WeightLayout,
    pub tied_to_role: Option<String>,
}

impl WeightRequirement {
    pub(crate) fn resolve_upload_dtype(
        &self,
        supports_native: impl FnOnce(StorageDType, Shape) -> bool,
    ) -> Result<StorageDType> {
        self.validate_storage()?;
        if self.layout == WeightLayout::Dense16 {
            if !matches!(self.storage_dtype, StorageDType::F16 | StorageDType::BF16) {
                return Err(ExecutorError::InvalidLayout(
                    "native dense layout requires 16-bit storage",
                ));
            }
            let shape = self.layout.output_shape(self.source_shape)?;
            if supports_native(self.storage_dtype, shape) {
                return Ok(self.storage_dtype);
            }
        }
        Ok(self.storage_dtype.promoted_upload())
    }

    fn validate_storage(&self) -> Result<()> {
        if self.layout.code_format().is_some() {
            if self.storage_dtype != StorageDType::U8 {
                return Err(ExecutorError::InvalidDType(
                    "packed code layout requires U8 storage",
                ));
            }
        } else if self.layout != WeightLayout::Identity && self.storage_dtype == StorageDType::U8 {
            return Err(ExecutorError::InvalidDType(
                "dense weight requires floating storage",
            ));
        }
        Ok(())
    }
}

/// Exact model inventory supplied before loading begins.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WeightPlan {
    pub config_name: String,
    pub requirements: Vec<WeightRequirement>,
}

impl WeightPlan {
    pub(crate) fn manifest_requirements(&self) -> Vec<TensorRequirement> {
        self.requirements
            .iter()
            .map(|item| TensorRequirement {
                role: item.role.clone(),
                tensor_name: item.tensor_name.clone(),
                dtype: item.storage_dtype.as_dtype(),
                shape: item.source_shape,
                tied_to_role: item.tied_to_role.clone(),
            })
            .collect()
    }

    pub(crate) fn validate(&self, limits: LoaderLimits) -> Result<()> {
        if self.config_name.is_empty() || self.requirements.is_empty() {
            return Err(ExecutorError::InvalidArgument(
                "weight plan requires a config name and at least one role",
            ));
        }
        if self.requirements.len() > MAX_TENSOR_REQUIREMENTS
            || self.physical_count() > limits.max_tensors
        {
            return Err(ExecutorError::ResourceLimit(
                "weight plan exceeds configured tensor count",
            ));
        }
        for requirement in &self.requirements {
            if requirement.role.is_empty()
                || requirement.tensor_name.is_empty()
                || requirement.role.len() > limits.max_tensor_name_bytes
                || requirement.tensor_name.len() > limits.max_tensor_name_bytes
                || requirement.source_shape.rank() as usize > limits.max_rank
            {
                return Err(ExecutorError::InvalidArgument(
                    "weight role name or rank exceeds configured loader limit",
                ));
            }
            requirement.validate_storage()?;
            if requirement.layout == WeightLayout::Dense16
                && (!matches!(
                    requirement.storage_dtype,
                    StorageDType::F16 | StorageDType::BF16
                ) || requirement.source_shape.rank() != 2)
            {
                return Err(ExecutorError::InvalidLayout(
                    "native dense layout requires rank-two 16-bit storage",
                ));
            }
            requirement.layout.output_shape(requirement.source_shape)?;
        }
        Ok(())
    }

    pub(crate) fn physical_count(&self) -> usize {
        self.requirements
            .iter()
            .filter(|item| item.tied_to_role.is_none())
            .count()
    }

    pub(crate) fn physical_parameter_count(&self) -> Result<u64> {
        self.requirements
            .iter()
            .filter(|item| item.tied_to_role.is_none())
            .try_fold(0_u64, |total, item| {
                total.checked_add(item.source_shape.element_count()?).ok_or(
                    ExecutorError::Overflow("physical parameter count overflows u64"),
                )
            })
    }

    /// Validate the complete inventory, not an individual component's view of a shared file.
    pub(crate) fn validate_quantization(
        &self,
        overrides: &HashMap<String, WeightFormat>,
    ) -> Result<()> {
        if overrides.is_empty() {
            return Ok(());
        }
        let mut matched = 0;
        for item in self
            .requirements
            .iter()
            .filter(|item| item.tied_to_role.is_none())
        {
            let name = &item.tensor_name;
            let (base, stored) = if let Some(format) = item.layout.code_format() {
                (
                    name.strip_suffix(".codes")
                        .ok_or(ExecutorError::InvalidLayout(
                            "packed tensor must name its code stream",
                        ))?,
                    format,
                )
            } else if name.strip_suffix(".scales").is_some() {
                continue;
            } else {
                (name.as_str(), WeightFormat::Dense)
            };
            if let Some(&declared) = overrides.get(base) {
                if declared != stored {
                    return Err(ExecutorError::InvalidLayout(
                        "tensor quantization disagrees with stored representation",
                    ));
                }
                matched += 1;
            }
        }
        if matched != overrides.len() {
            return Err(ExecutorError::UnexpectedTensor);
        }
        Ok(())
    }
}

/// Lifecycle phase reported with loader failures. Failures never publish partial weights.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LoaderStage {
    Begin,
    Backend,
    HeaderPrefix,
    Header,
    Inventory,
    TensorRead,
    TensorDecode,
    Upload,
    Identity,
    FinalFence,
    Cancelled,
}

pub(crate) fn upload_error_stage(error: &ExecutorError) -> LoaderStage {
    match error {
        ExecutorError::InvalidArgument(_)
        | ExecutorError::InvalidShape(_)
        | ExecutorError::InvalidDType(_)
        | ExecutorError::InvalidLayout(_) => LoaderStage::TensorDecode,
        _ => LoaderStage::Upload,
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LoaderError {
    pub stage: LoaderStage,
    pub cause: ExecutorError,
}

impl core::fmt::Display for LoaderError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(formatter, "loader {:?}: {}", self.stage, self.cause)
    }
}

impl std::error::Error for LoaderError {}

/// A failed tensor can still own earlier transfers. Keep the original error
/// until their retirement is confirmed, without permitting another upload.
struct UploadAbort<Buffer> {
    upload: Box<dyn WeightUpload<Buffer>>,
    original: LoaderError,
}

impl<Buffer> UploadAbort<Buffer> {
    fn new(upload: Box<dyn WeightUpload<Buffer>>, original: LoaderError) -> Self {
        Self { upload, original }
    }

    fn poll(&mut self) -> Option<LoaderError> {
        after_upload_abort(&self.original, self.upload.poll_abort())
    }
}

fn after_upload_abort(
    original: &LoaderError,
    retirement: CompletionPoll<()>,
) -> Option<LoaderError> {
    match retirement {
        CompletionPoll::Pending => None,
        CompletionPoll::Ready(Ok(())) => Some(original.clone()),
        CompletionPoll::Ready(Err(cause)) => Some(LoaderError {
            stage: LoaderStage::Upload,
            cause,
        }),
    }
}

#[derive(Debug)]
pub enum LoaderPoll<T> {
    Pending,
    Ready(core::result::Result<T, LoaderError>),
}

/// Logical loader-owned bytes. These are not allocator or RSS measurements.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LoaderResourceReport {
    pub retained_config_bytes: u64,
    pub retained_header_bytes: u64,
    pub retained_source_bytes: u64,
    pub decoded_f32_bytes: u64,
    pub pending_requested_bytes: u64,
}

impl LoaderResourceReport {
    pub fn total_loader_bytes(self) -> Result<u64> {
        self.retained_config_bytes
            .checked_add(self.retained_header_bytes)
            .and_then(|value| value.checked_add(self.retained_source_bytes))
            .and_then(|value| value.checked_add(self.decoded_f32_bytes))
            .and_then(|value| value.checked_add(self.pending_requested_bytes))
            .ok_or(ExecutorError::Overflow(
                "loader resource report total overflows u64",
            ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_upload_withholds_input_error_until_retirement_and_prioritizes_device_fault() {
        let input = LoaderError {
            stage: LoaderStage::TensorDecode,
            cause: ExecutorError::InvalidLayout("non-finite weight"),
        };
        assert_eq!(after_upload_abort(&input, CompletionPoll::Pending), None);
        assert_eq!(
            after_upload_abort(&input, CompletionPoll::Ready(Ok(()))),
            Some(input.clone())
        );
        let fault = ExecutorError::BackendFailure("transfer retirement failed");
        assert_eq!(
            after_upload_abort(&input, CompletionPoll::Ready(Err(fault.clone()))),
            Some(LoaderError {
                stage: LoaderStage::Upload,
                cause: fault,
            })
        );
    }
}
