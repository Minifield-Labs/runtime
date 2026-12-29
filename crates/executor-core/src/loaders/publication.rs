//! Format-independent staging, fence ownership and partitioning of immutable weights.

use std::{
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
};

use minifield_engine_api::{
    BackendIdentity, BackendLease, CompletionPoll, ExecutorError, FenceRetirement,
    InferenceCompletion, InferenceOps, Result, Shape, TensorBinding,
};

use super::bitplane::HeadPart;
use super::{
    LoaderError, LoaderPoll, LoaderStage, StorageDType, WeightLayout, WeightPlan, WeightRequirement,
};

/// One physical backend buffer with its source and actual device storage provenance.
#[derive(Debug)]
pub struct LoadedTensor<Buffer> {
    pub name: String,
    pub source_dtype: StorageDType,
    pub source_shape: Shape,
    pub operator_shape: Shape,
    upload_dtype: StorageDType,
    pub(crate) head: Option<HeadPart>,
    buffer: Buffer,
}

impl<Buffer> LoadedTensor<Buffer> {
    pub(crate) fn new(
        name: String,
        source_dtype: StorageDType,
        source_shape: Shape,
        operator_shape: Shape,
        buffer: Buffer,
    ) -> Self {
        let upload_dtype = match source_dtype {
            StorageDType::U8 => StorageDType::U8,
            StorageDType::F32 | StorageDType::BF16 | StorageDType::F16 => StorageDType::F32,
        };
        Self {
            name,
            source_dtype,
            source_shape,
            operator_shape,
            upload_dtype,
            head: None,
            buffer,
        }
    }

    #[must_use]
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// Actual device storage dtype for this physical weight buffer.
    #[must_use]
    pub const fn upload_dtype(&self) -> StorageDType {
        self.upload_dtype
    }

    fn uploaded_bytes(&self) -> Result<u64> {
        if let Some(part) = &self.head {
            return Ok(part.bytes());
        }
        self.operator_shape
            .element_count()?
            .checked_mul(self.upload_dtype.byte_width())
            .ok_or(ExecutorError::Overflow("owned weight bytes overflow u64"))
    }

    fn validate(&self, requirement: &WeightRequirement) -> Result<()> {
        if self.name != requirement.tensor_name
            || self.source_dtype != requirement.storage_dtype
            || self.source_shape != requirement.source_shape
            || self.operator_shape != requirement.layout.output_shape(requirement.source_shape)?
        {
            return Err(ExecutorError::InvalidLayout(
                "loaded tensor differs from its required storage or layout",
            ));
        }
        Ok(())
    }
}

#[derive(Debug)]
struct RoleBinding {
    index: usize,
    layout: WeightLayout,
    tied_to_role: Option<String>,
}

/// Fully published physical weights. Aliases point at the same tensor and never own bytes.
#[derive(Debug)]
pub struct TypedWeights<Buffer> {
    owner: Rc<()>,
    lease: BackendLease,
    config_name: Rc<str>,
    config_sha256: [u8; 32],
    asset_sha256: [u8; 32],
    tensors: Vec<LoadedTensor<Buffer>>,
    roles: BTreeMap<String, RoleBinding>,
    owned_uploaded_bytes: u64,
}

impl<Buffer> TypedWeights<Buffer> {
    #[must_use]
    pub fn backend(&self) -> BackendIdentity {
        self.lease.identity()
    }

    #[must_use]
    pub fn matches_backend_lease(&self, lease: &BackendLease) -> bool {
        self.lease.same_actual_instance(lease) && self.lease.identity() == lease.identity()
    }

    #[must_use]
    pub const fn config_sha256(&self) -> [u8; 32] {
        self.config_sha256
    }

    #[must_use]
    pub const fn asset_sha256(&self) -> [u8; 32] {
        self.asset_sha256
    }

    #[must_use]
    pub const fn owned_uploaded_bytes(&self) -> u64 {
        self.owned_uploaded_bytes
    }

    #[must_use]
    pub fn tensors(&self) -> &[LoadedTensor<Buffer>] {
        &self.tensors
    }

    pub(crate) fn index_for_role(&self, role: &str) -> Result<usize> {
        self.roles
            .get(role)
            .map(|binding| binding.index)
            .ok_or(ExecutorError::MissingRequiredTensor)
    }

    pub fn buffer_for_role(&self, role: &str) -> Result<&Buffer> {
        Ok(self.tensors[self.index_for_role(role)?].buffer())
    }

    #[must_use]
    pub fn same_actual_instance(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.owner, &other.owner)
    }

    /// A partition must contain an entire alias group. Validate the requested physical
    /// names, storage contracts and ties before moving any buffer, even on late errors.
    fn selection(&self, plan: &WeightPlan) -> Result<Vec<bool>> {
        if plan.config_name != self.config_name.as_ref() {
            return Err(ExecutorError::InvalidArgument(
                "weight partition has the wrong configuration",
            ));
        }
        if plan.requirements.is_empty() {
            return Ok(Vec::new());
        }
        let mut selected = vec![false; self.tensors.len()];
        let mut seen = BTreeSet::new();
        for item in &plan.requirements {
            if !seen.insert(item.role.as_str()) {
                return Err(ExecutorError::DuplicateName);
            }
            let binding = self
                .roles
                .get(&item.role)
                .ok_or(ExecutorError::MissingRequiredTensor)?;
            if binding.tied_to_role != item.tied_to_role || binding.layout != item.layout {
                return Err(ExecutorError::InvalidTie);
            }
            self.tensors[binding.index].validate(item)?;
            selected[binding.index] = true;
        }
        if plan.requirements.len() != self.roles.len() {
            for &role in &seen {
                let peer = if let Some(base) = role.strip_suffix(".codes") {
                    format!("{base}.scales")
                } else if let Some(base) = role.strip_suffix(".scales") {
                    format!("{base}.codes")
                } else {
                    continue;
                };
                if !seen.contains(peer.as_str()) {
                    return Err(ExecutorError::MissingRequiredTensor);
                }
            }
        }
        let selected_roles = self
            .roles
            .values()
            .filter(|binding| selected[binding.index])
            .count();
        if selected_roles != seen.len() {
            return Err(ExecutorError::InvalidTie);
        }
        Ok(selected)
    }

    pub(crate) fn validate_plan(&self, plan: &WeightPlan) -> Result<()> {
        if plan.requirements.len() != self.roles.len() {
            return Err(ExecutorError::UnexpectedTensor);
        }
        self.selection(plan).map(|_| ())
    }

    pub(crate) fn take_plan(&mut self, plan: &WeightPlan) -> Result<Self> {
        let selected = self.selection(plan)?;
        let mut part = Self {
            owner: Rc::clone(&self.owner),
            lease: self.lease.clone(),
            config_name: Rc::clone(&self.config_name),
            config_sha256: self.config_sha256,
            asset_sha256: self.asset_sha256,
            tensors: Vec::new(),
            roles: BTreeMap::new(),
            owned_uploaded_bytes: 0,
        };
        if plan.requirements.is_empty() {
            return Ok(part);
        }
        if self.roles.len() == plan.requirements.len() {
            part.tensors = core::mem::take(&mut self.tensors);
            part.roles = core::mem::take(&mut self.roles);
            part.owned_uploaded_bytes = core::mem::take(&mut self.owned_uploaded_bytes);
            return Ok(part);
        }

        let mut remap = Vec::with_capacity(selected.len());
        let mut count = 0;
        for (index, tensor) in self.tensors.iter().enumerate() {
            if selected[index] {
                remap.push(count);
                count += 1;
                part.owned_uploaded_bytes = part
                    .owned_uploaded_bytes
                    .checked_add(tensor.uploaded_bytes()?)
                    .ok_or(ExecutorError::Overflow(
                        "partition byte count overflows u64",
                    ))?;
            } else {
                remap.push(index - count);
            }
        }
        let remaining = self
            .owned_uploaded_bytes
            .checked_sub(part.owned_uploaded_bytes)
            .ok_or(ExecutorError::InvalidLayout(
                "partition exceeds owned bytes",
            ))?;
        part.tensors
            .try_reserve_exact(count)
            .map_err(|_| ExecutorError::ResourceLimit("weight partition allocation failed"))?;
        let mut index = 0;
        part.tensors.extend(self.tensors.extract_if(.., |_| {
            let take = selected[index];
            index += 1;
            take
        }));
        for (name, mut binding) in core::mem::take(&mut self.roles) {
            let take = selected[binding.index];
            binding.index = remap[binding.index];
            let roles = if take {
                &mut part.roles
            } else {
                &mut self.roles
            };
            roles.insert(name, binding);
        }
        self.owned_uploaded_bytes = remaining;
        Ok(part)
    }
}

enum Phase<Fence> {
    Staging,
    Waiting(Fence),
    Draining(Fence, LoaderError),
    Terminal,
}

/// Both format adapters stage by physical index and bind the actual backend lease
/// before uploads. Only the final successful fence can produce a `TypedWeights`.
pub(super) struct Publication<Fence, Buffer> {
    phase: Phase<Fence>,
    lease: Option<BackendLease>,
    retirement: Option<Rc<dyn FenceRetirement<Fence, Buffer>>>,
    config_name: Rc<str>,
    roles: BTreeMap<String, RoleBinding>,
    expected: Vec<WeightRequirement>,
    upload_dtypes: Vec<StorageDType>,
    slots: Vec<Option<LoadedTensor<Buffer>>>,
}

impl<Fence: InferenceCompletion<Output = ()>, Buffer> Publication<Fence, Buffer> {
    pub(super) fn new() -> Self {
        Self {
            phase: Phase::Staging,
            lease: None,
            retirement: None,
            config_name: Rc::from(""),
            roles: BTreeMap::new(),
            expected: Vec::new(),
            upload_dtypes: Vec::new(),
            slots: Vec::new(),
        }
    }

    pub(super) fn bind_backend<B: InferenceOps<Buffer = Buffer, Fence = Fence>>(
        &mut self,
        backend: &B,
    ) -> Result<()> {
        let observed = backend.lease();
        match &self.lease {
            None => {
                self.retirement = Some(backend.fence_retirement());
                self.lease = Some(observed);
                Ok(())
            }
            Some(bound) if !bound.same_actual_instance(&observed) => {
                Err(ExecutorError::WrongBackend)
            }
            Some(bound) if bound.identity() != observed.identity() => {
                Err(ExecutorError::StaleBuffer)
            }
            Some(_) => Ok(()),
        }
    }

    /// Resolve bindings without a native dense capability; all 16-bit dense
    /// weights promote to F32. Kept for direct publication tests.
    #[cfg(test)]
    pub(super) fn prepare(
        &mut self,
        plan: &WeightPlan,
        bindings: Vec<TensorBinding>,
        tensor_count: usize,
    ) -> Result<()> {
        self.prepare_with(plan, bindings, tensor_count, |_, _| false)
    }

    /// Resolve bindings independently of tensor table order. Validate alias direction,
    /// exact storage and all physical indexes before accepting any payloads. The
    /// capability callback decides native 16-bit dense storage once per physical
    /// tensor, so tied roles share one resolved width.
    pub(super) fn prepare_with<F>(
        &mut self,
        plan: &WeightPlan,
        bindings: Vec<TensorBinding>,
        tensor_count: usize,
        supports_native: F,
    ) -> Result<()>
    where
        F: Fn(StorageDType, Shape) -> bool,
    {
        if bindings.len() != plan.requirements.len()
            || tensor_count == 0
            || tensor_count != plan.physical_count()
        {
            return Err(ExecutorError::MissingRequiredTensor);
        }
        let mut indices = BTreeMap::new();
        for binding in bindings {
            if indices.insert(binding.role, binding.tensor_index).is_some() {
                return Err(ExecutorError::DuplicateName);
            }
        }
        let mut expected: Vec<Option<&WeightRequirement>> = vec![None; tensor_count];
        for item in &plan.requirements {
            let (role, index) = indices
                .remove_entry(&item.role)
                .ok_or(ExecutorError::MissingRequiredTensor)?;
            let slot = expected
                .get_mut(index)
                .ok_or(ExecutorError::MissingRequiredTensor)?;
            if let Some(target) = &item.tied_to_role {
                let canonical = slot.ok_or(ExecutorError::InvalidTie)?;
                if canonical.role != *target
                    || canonical.tensor_name != item.tensor_name
                    || canonical.source_shape != item.source_shape
                    || canonical.storage_dtype != item.storage_dtype
                    || canonical.layout != item.layout
                {
                    return Err(ExecutorError::InvalidTie);
                }
            } else if slot.replace(item).is_some() {
                return Err(ExecutorError::InvalidTie);
            }
            self.roles.insert(
                role,
                RoleBinding {
                    index,
                    layout: item.layout,
                    tied_to_role: item.tied_to_role.clone(),
                },
            );
        }
        self.config_name = Rc::from(plan.config_name.as_str());
        self.slots
            .try_reserve_exact(tensor_count)
            .map_err(|_| ExecutorError::ResourceLimit("staged tensor list allocation failed"))?;
        self.slots.resize_with(tensor_count, || None);
        self.expected = expected
            .into_iter()
            .map(|item| item.cloned().ok_or(ExecutorError::MissingRequiredTensor))
            .collect::<Result<_>>()?;
        let mut upload_dtypes = Vec::new();
        upload_dtypes
            .try_reserve_exact(tensor_count)
            .map_err(|_| ExecutorError::ResourceLimit("resolved weight list allocation failed"))?;
        for requirement in &self.expected {
            upload_dtypes.push(resolve_upload_dtype(requirement, &supports_native)?);
        }
        self.upload_dtypes = upload_dtypes;
        Ok(())
    }

    pub(super) fn role_index(&self, role: &str) -> Result<usize> {
        self.roles
            .get(role)
            .map(|binding| binding.index)
            .ok_or(ExecutorError::MissingRequiredTensor)
    }

    pub(super) fn requirement(&self, index: usize) -> &WeightRequirement {
        &self.expected[index]
    }

    pub(super) fn stage_head(
        &mut self,
        index: usize,
        buffer: Buffer,
        part: HeadPart,
    ) -> Result<()> {
        let expected = &self.expected[index];
        let mut tensor = LoadedTensor::new(
            expected.tensor_name.clone(),
            expected.storage_dtype,
            expected.source_shape,
            expected.layout.output_shape(expected.source_shape)?,
            buffer,
        );
        tensor.head = Some(part);
        self.stage(index, tensor)
    }

    pub(super) fn layout(&self, index: usize) -> WeightLayout {
        self.expected[index].layout
    }

    pub(super) fn upload_dtype(&self, index: usize) -> Result<StorageDType> {
        self.upload_dtypes
            .get(index)
            .copied()
            .ok_or(ExecutorError::MissingRequiredTensor)
    }

    pub(super) fn stage(&mut self, index: usize, mut tensor: LoadedTensor<Buffer>) -> Result<()> {
        let upload_dtype = self.upload_dtype(index)?;
        let slot = self
            .slots
            .get_mut(index)
            .ok_or(ExecutorError::MissingRequiredTensor)?;
        if slot.is_some() {
            return Err(ExecutorError::DuplicateName);
        }
        tensor.validate(&self.expected[index])?;
        tensor.upload_dtype = upload_dtype;
        *slot = Some(tensor);
        Ok(())
    }

    fn clear(&mut self) {
        self.slots.clear();
        self.expected.clear();
        self.roles.clear();
        self.upload_dtypes.clear();
        self.phase = Phase::Terminal;
    }

    /// Keep staging alive if cancellation cannot prove that queued work is terminal.
    fn abort(&mut self, error: LoaderError) -> Result<()> {
        match core::mem::replace(&mut self.phase, Phase::Terminal) {
            phase @ (Phase::Terminal | Phase::Draining(..)) => {
                self.phase = phase;
                return Err(ExecutorError::CompletionConsumed);
            }
            Phase::Waiting(mut fence) => {
                if let Err(cause) = fence.cancel()
                    && cause != ExecutorError::CompletionConsumed
                {
                    self.phase = Phase::Draining(fence, error);
                    return Err(cause);
                }
            }
            Phase::Staging => {}
        }
        self.clear();
        Ok(())
    }

    pub(super) fn cancel(&mut self) -> core::result::Result<(), LoaderError> {
        self.abort(LoaderError {
            stage: LoaderStage::Cancelled,
            cause: ExecutorError::Cancelled,
        })
        .map_err(|cause| LoaderError {
            stage: LoaderStage::Cancelled,
            cause,
        })
    }

    pub(super) fn fail(&mut self, error: LoaderError) -> LoaderPoll<TypedWeights<Buffer>> {
        let _ = self.abort(error.clone());
        if matches!(self.phase, Phase::Draining(..)) {
            LoaderPoll::Pending
        } else {
            LoaderPoll::Ready(Err(error))
        }
    }

    pub(super) fn poll_step<B: InferenceOps<Buffer = Buffer, Fence = Fence>>(
        &mut self,
        backend: &mut B,
        config_sha256: [u8; 32],
        asset_sha256: [u8; 32],
    ) -> LoaderPoll<TypedWeights<Buffer>> {
        if !matches!(self.phase, Phase::Draining(..) | Phase::Terminal)
            && let Err(cause) = self.bind_backend(backend)
        {
            return self.fail(LoaderError {
                stage: LoaderStage::Backend,
                cause,
            });
        }
        let final_error = |cause| LoaderError {
            stage: LoaderStage::FinalFence,
            cause,
        };
        match &mut self.phase {
            Phase::Staging => match backend.fence() {
                Ok(fence) => {
                    self.phase = Phase::Waiting(fence);
                    LoaderPoll::Pending
                }
                Err(cause) => self.fail(final_error(cause)),
            },
            Phase::Waiting(fence) => match fence.poll_step() {
                CompletionPoll::Pending => LoaderPoll::Pending,
                CompletionPoll::Ready(result) => {
                    let published = result
                        .map_err(final_error)
                        .and_then(|()| {
                            self.bind_backend(backend).map_err(|cause| LoaderError {
                                stage: LoaderStage::Backend,
                                cause,
                            })
                        })
                        .and_then(|()| {
                            self.publish(config_sha256, asset_sha256)
                                .map_err(final_error)
                        });
                    self.clear();
                    LoaderPoll::Ready(published)
                }
            },
            Phase::Draining(fence, error) => match fence.poll_step() {
                CompletionPoll::Pending => LoaderPoll::Pending,
                CompletionPoll::Ready(_) => {
                    let error = error.clone();
                    self.clear();
                    LoaderPoll::Ready(Err(error))
                }
            },
            Phase::Terminal => {
                LoaderPoll::Ready(Err(final_error(ExecutorError::CompletionConsumed)))
            }
        }
    }

    fn publish(
        &mut self,
        config_sha256: [u8; 32],
        asset_sha256: [u8; 32],
    ) -> Result<TypedWeights<Buffer>> {
        if self.slots.is_empty() {
            return Err(ExecutorError::MissingRequiredTensor);
        }
        let mut tensors = Vec::new();
        tensors
            .try_reserve_exact(self.slots.len())
            .map_err(|_| ExecutorError::ResourceLimit("published tensor allocation failed"))?;
        let mut owned_uploaded_bytes = 0_u64;
        for slot in self.slots.drain(..) {
            let tensor = slot.ok_or(ExecutorError::MissingRequiredTensor)?;
            owned_uploaded_bytes = owned_uploaded_bytes
                .checked_add(tensor.uploaded_bytes()?)
                .ok_or(ExecutorError::Overflow("owned weight bytes overflow u64"))?;
            tensors.push(tensor);
        }
        Ok(TypedWeights {
            owner: Rc::new(()),
            lease: self.lease.take().ok_or(ExecutorError::WrongBackend)?,
            config_name: Rc::clone(&self.config_name),
            config_sha256,
            asset_sha256,
            tensors,
            roles: core::mem::take(&mut self.roles),
            owned_uploaded_bytes,
        })
    }
}

fn resolve_upload_dtype<F>(
    requirement: &WeightRequirement,
    supports_native: &F,
) -> Result<StorageDType>
where
    F: Fn(StorageDType, Shape) -> bool,
{
    if requirement.layout.code_format().is_some() {
        if requirement.storage_dtype != StorageDType::U8 {
            return Err(ExecutorError::InvalidDType(
                "packed code layout requires U8 storage",
            ));
        }
        return Ok(StorageDType::U8);
    }
    if requirement.storage_dtype == StorageDType::U8 {
        return Err(ExecutorError::InvalidDType(
            "dense weight requires floating storage",
        ));
    }
    if requirement.layout == WeightLayout::Dense16 {
        if !matches!(
            requirement.storage_dtype,
            StorageDType::F16 | StorageDType::BF16
        ) {
            return Err(ExecutorError::InvalidLayout(
                "native dense layout requires 16-bit storage",
            ));
        }
        let operator_shape = requirement.layout.output_shape(requirement.source_shape)?;
        return Ok(
            if supports_native(requirement.storage_dtype, operator_shape) {
                requirement.storage_dtype
            } else {
                StorageDType::F32
            },
        );
    }
    Ok(StorageDType::F32)
}

impl<Fence, Buffer> Drop for Publication<Fence, Buffer> {
    fn drop(&mut self) {
        let phase = core::mem::replace(&mut self.phase, Phase::Terminal);
        let (Phase::Waiting(fence) | Phase::Draining(fence, _)) = phase else {
            return;
        };
        let retained = self
            .slots
            .drain(..)
            .flatten()
            .map(|tensor| tensor.buffer)
            .collect();
        if let Some(retirement) = self.retirement.take()
            && let Err(rejected) = retirement.retire(fence, retained)
        {
            retirement.quarantine_rejected(rejected);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use minifield_backend_cpu::{CpuBackend, CpuBuffer, CpuCompletion};
    use minifield_engine_api::{MemoryAssetProvider, ResourceLimits, Shape};
    use serde_json::json;
    use sha2::{Digest, Sha256};

    use super::Publication;
    use crate::{
        LoadRequest, LoaderLimits, LoaderPoll, StorageDType, TypedWeights, WeightFormat,
        WeightLayout, WeightLoadTask, WeightPlan, WeightRequirement,
        loaders::safetensors::inspect,
        sequence::{push, push_matmul},
    };

    fn limits() -> LoaderLimits {
        LoaderLimits {
            max_asset_bytes: 4096,
            max_header_bytes: 2048,
            max_source_tensor_bytes: 256,
            max_retained_host_bytes: 4096,
            max_tensor_name_bytes: 128,
            max_tensors: 8,
            max_rank: 4,
        }
    }

    fn asset(map: &str, scales: Option<u16>) -> Vec<u8> {
        let mut header = json!({
            "__metadata__":{"format":"minifield.mixed.v1","tensor_quantization":map},
            "audio.matrix.weight.codes":{"dtype":"U8","shape":[1,32],"data_offsets":[2,34]},
            "norm.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}
        });
        let mut payload = 0x3f80_u16.to_le_bytes().to_vec();
        payload.extend([0x55; 32]);
        if let Some(scale) = scales {
            header["audio.matrix.weight.scales"] =
                json!({"dtype":"F16","shape":[1,1],"data_offsets":[34,36]});
            payload.extend(scale.to_le_bytes());
        }
        let header = header.to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend(payload);
        bytes
    }

    fn plans() -> minifield_engine_api::Result<(WeightPlan, WeightPlan)> {
        let mut base = WeightPlan {
            config_name: "sequence".to_owned(),
            requirements: Vec::new(),
        };
        let mut packed = base.clone();
        push(
            &mut base.requirements,
            "norm",
            "norm.weight",
            StorageDType::BF16,
            &[1],
            WeightLayout::Identity,
            None,
        )?;
        let overrides =
            HashMap::from([("audio.matrix.weight".to_owned(), WeightFormat::TernaryV1)]);
        let mut quant = HashMap::new();
        for (name, tied) in [("audio.input", None), ("audio.output", Some("audio.input"))] {
            push_matmul(
                &mut packed.requirements,
                WeightFormat::MixedV1,
                &overrides,
                &mut quant,
                name,
                "audio.matrix.weight",
                StorageDType::BF16,
                &[1, 128],
                tied,
            )?;
        }
        Ok((base, packed))
    }

    fn load(
        bytes: Vec<u8>,
        backend: &mut CpuBackend,
    ) -> Result<TypedWeights<CpuBuffer>, Box<dyn std::error::Error>> {
        let (mut plan, packed) = plans()?;
        plan.requirements.extend(packed.requirements);
        let stored = inspect(2, &bytes, limits())?;
        let request = LoadRequest {
            config_name: "sequence".to_owned(),
            config_bytes: b"{}".to_vec(),
            expected_config_sha256: Sha256::digest(b"{}").into(),
            declared_asset_bytes: bytes.len() as u64,
            expected_asset_sha256: Sha256::digest(&bytes).into(),
            plan,
            limits: limits(),
        };
        let mut task = WeightLoadTask::begin_checked(request, Some(stored.header))?;
        let mut provider = MemoryAssetProvider::new(bytes, 4096);
        for _ in 0..24 {
            if let LoaderPoll::Ready(result) = task.poll_step(&mut provider, backend) {
                return Ok(result?);
            }
        }
        panic!("load did not terminate");
    }

    fn cpu() -> CpuBackend {
        CpuBackend::new(
            1,
            ResourceLimits {
                max_allocation_bytes: 4096,
                max_total_bytes: 4096,
                max_pending_operations: 4,
            },
        )
    }

    #[test]
    fn partition_moves_tied_streams_once_preserving_identity_and_byte_counts()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut backend = cpu();
        let bytes = asset(
            r#"{"audio.matrix.weight":"ternary-v1","norm.weight":"bf16"}"#,
            Some(0x3c00),
        );
        let digest: [u8; 32] = Sha256::digest(&bytes).into();
        let mut all = load(bytes, &mut backend)?;
        let (base, packed) = plans()?;
        assert_eq!(all.owned_uploaded_bytes(), 40);
        let mut invalid = packed.clone();
        invalid.requirements.pop();
        assert!(all.take_plan(&invalid).is_err());
        let mut incomplete = packed.clone();
        incomplete
            .requirements
            .retain(|item| item.storage_dtype == StorageDType::U8);
        assert!(all.take_plan(&incomplete).is_err());
        let mut invalid = packed.clone();
        invalid.requirements[2].tied_to_role = Some("audio.input.scales".to_owned());
        assert!(all.take_plan(&invalid).is_err());
        assert_eq!(all.owned_uploaded_bytes(), 40);
        let part = all.take_plan(&packed)?;
        assert!(all.take_plan(&packed).is_err());
        let remaining = all.take_plan(&base)?;
        assert!(all.tensors().is_empty());
        assert_eq!(all.owned_uploaded_bytes(), 0);
        assert_eq!(part.owned_uploaded_bytes(), 36);
        assert_eq!(remaining.owned_uploaded_bytes(), 4);
        assert!(part.same_actual_instance(&remaining));
        assert!(part.matches_backend_lease(&backend.lease()));
        assert!(!part.matches_backend_lease(&cpu().lease()));
        assert_eq!(part.asset_sha256(), digest);
        assert_eq!(
            remaining.config_sha256(),
            <[u8; 32]>::from(Sha256::digest(b"{}"))
        );
        for stream in ["codes", "scales"] {
            assert!(core::ptr::eq(
                part.buffer_for_role(&format!("audio.input.{stream}"))?,
                part.buffer_for_role(&format!("audio.output.{stream}"))?
            ));
        }
        assert_eq!(remaining.buffer_for_role("norm")?.as_slice(), &[1.0]);
        assert_eq!(
            part.buffer_for_role("audio.input.scales")?.as_slice(),
            &[1.0]
        );
        assert_eq!(backend.resource_report().resident_weight_bytes, 40);
        drop(part);
        assert_eq!(backend.resource_report().resident_weight_bytes, 4);
        Ok(())
    }

    #[test]
    fn declared_layout_and_dense_dtype_must_match_the_payload() {
        for (key, value) in [
            ("group_size", "64"),
            ("code_order", "device-private"),
            (
                "tensor_quantization",
                r#"{"audio.matrix.weight":"ternary-v1","norm.weight":"f32"}"#,
            ),
        ] {
            let mut header = json!({
                "__metadata__":{"format":"minifield.mixed.v1","tensor_quantization":r#"{"audio.matrix.weight":"ternary-v1"}"#},
                "audio.matrix.weight.codes":{"dtype":"U8","shape":[1,32],"data_offsets":[0,32]},
                "audio.matrix.weight.scales":{"dtype":"F16","shape":[1,1],"data_offsets":[32,34]},
                "norm.weight":{"dtype":"BF16","shape":[1],"data_offsets":[34,36]}
            });
            header["__metadata__"][key] = json!(value);
            let header = header.to_string();
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend(header.as_bytes());
            bytes.extend([0; 36]);
            assert!(inspect(2, &bytes, limits()).is_err(), "{key}");
        }
    }

    #[test]
    fn native_dense_resolution_honors_ties_and_rejects_wrong_storage()
    -> Result<(), Box<dyn std::error::Error>> {
        let shape = Shape::new(&[4, 2])?;
        let plan = WeightPlan {
            config_name: "sequence".to_owned(),
            requirements: vec![
                WeightRequirement {
                    role: "token_embedding".to_owned(),
                    tensor_name: "model.embed_tokens.weight".to_owned(),
                    storage_dtype: StorageDType::BF16,
                    source_shape: shape,
                    layout: WeightLayout::Dense16,
                    tied_to_role: None,
                },
                WeightRequirement {
                    role: "tied_lm_head".to_owned(),
                    tensor_name: "model.embed_tokens.weight".to_owned(),
                    storage_dtype: StorageDType::BF16,
                    source_shape: shape,
                    layout: WeightLayout::Dense16,
                    tied_to_role: Some("token_embedding".to_owned()),
                },
                WeightRequirement {
                    role: "embedding_norm".to_owned(),
                    tensor_name: "model.embedding_norm.weight".to_owned(),
                    storage_dtype: StorageDType::BF16,
                    source_shape: Shape::new(&[2])?,
                    layout: WeightLayout::Identity,
                    tied_to_role: None,
                },
            ],
        };
        let bindings = vec![
            minifield_engine_api::TensorBinding {
                role: "token_embedding".to_owned(),
                tensor_index: 0,
            },
            minifield_engine_api::TensorBinding {
                role: "tied_lm_head".to_owned(),
                tensor_index: 0,
            },
            minifield_engine_api::TensorBinding {
                role: "embedding_norm".to_owned(),
                tensor_index: 1,
            },
        ];
        let backend = cpu();
        let mut native: Publication<CpuCompletion<()>, CpuBuffer> = Publication::new();
        native.bind_backend(&backend)?;
        native.prepare_with(&plan, bindings.clone(), 2, |dtype, observed| {
            dtype == StorageDType::BF16 && observed == shape
        })?;
        assert_eq!(native.upload_dtype(0)?, StorageDType::BF16);
        assert_eq!(native.upload_dtype(1)?, StorageDType::F32);
        let mut promoted: Publication<CpuCompletion<()>, CpuBuffer> = Publication::new();
        promoted.bind_backend(&backend)?;
        promoted.prepare_with(&plan, bindings, 2, |_, _| false)?;
        assert_eq!(promoted.upload_dtype(0)?, StorageDType::F32);
        assert_eq!(promoted.upload_dtype(1)?, StorageDType::F32);
        for (layout, storage) in [
            (WeightLayout::Dense16, StorageDType::F32),
            (WeightLayout::Identity, StorageDType::U8),
        ] {
            let bad = WeightPlan {
                config_name: "sequence".to_owned(),
                requirements: vec![WeightRequirement {
                    role: "bad".to_owned(),
                    tensor_name: "bad.weight".to_owned(),
                    storage_dtype: storage,
                    source_shape: shape,
                    layout,
                    tied_to_role: None,
                }],
            };
            let mut publication: Publication<CpuCompletion<()>, CpuBuffer> = Publication::new();
            publication.bind_backend(&backend)?;
            assert!(
                publication
                    .prepare_with(
                        &bad,
                        vec![minifield_engine_api::TensorBinding {
                            role: "bad".to_owned(),
                            tensor_index: 0,
                        }],
                        1,
                        |_, _| false,
                    )
                    .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn corrupt_mixed_declarations_and_incomplete_or_nonfinite_pairs_never_publish() {
        let map = r#"{"audio.matrix.weight":"ternary-v1"}"#;
        let mut backend = cpu();
        for bytes in [
            asset(map, None),
            asset(map, Some(0x7c00)),
            asset(r#"{"audio.matrix.weight":"nf4-v1"}"#, Some(0)),
            asset(
                r#"{"audio.matrix.weight":"ternary-v1","absent":"f32"}"#,
                Some(0),
            ),
        ] {
            assert!(load(bytes, &mut backend).is_err());
            assert_eq!(backend.resource_report().resident_weight_bytes, 0);
        }
    }
}
