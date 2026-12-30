//! One sequential pass over an independently identified asset. Only the header
//! can span reads in memory. Payload windows go directly to a private writer.

use std::{collections::HashMap, rc::Rc};

use minifield_engine_api::{
    AssetBytes, AssetProvider, ByteRange, CompletionPoll, ExecutorError, FenceRetirement,
    InferenceCompletion, RangedWeightOps, Result, Shape, WeightChunk,
};
use sha2::{Digest, Sha256};

use super::{
    AssetIdentity, CheckedHeader, LoadRequest, LoadedTensor, LoaderError, LoaderLimits, LoaderPoll,
    LoaderStage, ParsedAsset, ParsedTensor, Publication, StorageDType, TypedWeights, WeightLayout,
    WeightPlan, at, check_asset_bytes, decode_dense_values, header, load_spec,
    prefix_payload_start, representation, validate_codes, validate_inventory, validate_pair,
    validate_request,
};

#[cfg(test)]
mod tests;

type Step<T> = core::result::Result<T, LoaderError>;

/// The cursor advances only when an exact completion has been hashed. Never
/// convert a file offset or a whole tensor extent to a host slice index.
struct Input<Read: InferenceCompletion<Output = AssetBytes>> {
    limits: LoaderLimits,
    asset_bytes: u64,
    window: u64,
    available: u64,
    offset: u64,
    hash: Sha256,
    pending: Option<Read>,
    header_len: Option<usize>,
    partial: Vec<u8>,
}

impl<Read: InferenceCompletion<Output = AssetBytes>> Input<Read> {
    fn new(limits: LoaderLimits, config: u64, asset_bytes: u64, window: u64) -> Result<Self> {
        if window == 0 || asset_bytes < 8 {
            return Err(ExecutorError::InvalidArgument(
                "ranged loading requires a nonempty window and a complete prefix",
            ));
        }
        Ok(Self {
            limits,
            asset_bytes,
            window,
            available: limits.max_retained_host_bytes - config,
            offset: 0,
            hash: Sha256::new(),
            pending: None,
            header_len: None,
            partial: Vec::new(),
        })
    }

    fn verify(&mut self, expected: [u8; 32]) -> Result<()> {
        if self.offset != self.asset_bytes {
            return Err(ExecutorError::InvalidArgument(
                "asset content digest mismatch",
            ));
        }
        AssetIdentity::Expected(expected)
            .finish(core::mem::take(&mut self.hash))
            .map(|_| ())
    }

    fn cancel(&mut self) -> Result<()> {
        if let Some(mut read) = self.pending.take() {
            read.cancel()?;
        }
        Ok(())
    }

    fn poll_read(
        &mut self,
        provider: &mut impl AssetProvider<Read = Read>,
        len: u64,
    ) -> Result<Option<AssetBytes>> {
        let range = ByteRange {
            offset: self.offset,
            len,
        };
        let Some(read) = &mut self.pending else {
            range.validate_within(self.asset_bytes)?;
            self.pending = Some(provider.read_range(range)?);
            return Ok(None);
        };
        let CompletionPoll::Ready(result) = read.poll_step() else {
            return Ok(None);
        };
        self.pending = None;
        let bytes = result?;
        if bytes.len() as u64 != len {
            return Err(ExecutorError::InvalidArgument(
                "asset completion length differs from requested range",
            ));
        }
        self.hash.update(bytes.as_slice());
        self.offset = range.end()?;
        Ok(Some(bytes))
    }

    // A single read needs no additional staging. For a split record, reserve
    // the assembly buffer and leave room for the provider's current result.
    fn poll_record(
        &mut self,
        provider: &mut impl AssetProvider<Read = Read>,
        len: usize,
    ) -> Result<Option<AssetBytes>> {
        let size = len as u64;
        if size > self.available || (size > self.window && size == self.available) {
            return Err(ExecutorError::ResourceLimit(
                "header and read window exceed retained host byte limit",
            ));
        }
        if size <= self.window {
            return self.poll_read(provider, size);
        }
        if self.partial.capacity() == 0 {
            self.partial
                .try_reserve_exact(len)
                .map_err(|_| ExecutorError::ResourceLimit("header allocation failed"))?;
        }
        let count = (size - self.partial.len() as u64)
            .min(self.window)
            .min(self.available - size);
        if let Some(bytes) = self.poll_read(provider, count)? {
            self.partial.extend_from_slice(bytes.as_slice());
            if self.partial.len() == len {
                return Ok(Some(AssetBytes::new(core::mem::take(&mut self.partial))));
            }
        }
        Ok(None)
    }

    fn poll_header(
        &mut self,
        provider: &mut impl AssetProvider<Read = Read>,
    ) -> Step<Option<(AssetBytes, u64)>> {
        let Some(len) = self.header_len else {
            let prefix = at(LoaderStage::HeaderPrefix);
            if let Some(bytes) = self.poll_record(provider, 8).map_err(prefix)? {
                let start = prefix_payload_start(bytes.as_slice(), self.asset_bytes, self.limits)
                    .map_err(at(LoaderStage::HeaderPrefix))?;
                self.header_len = Some(usize::try_from(start - 8).map_err(|_| {
                    at(LoaderStage::HeaderPrefix)(ExecutorError::Overflow(
                        "header length exceeds usize",
                    ))
                })?);
            }
            return Ok(None);
        };
        let Some(bytes) = self
            .poll_record(provider, len)
            .map_err(at(LoaderStage::Header))?
        else {
            return Ok(None);
        };
        // Keep charging the admitted metadata by its original serialized size
        // after releasing the JSON bytes, in addition to the config reservation.
        self.available -= len as u64;
        Ok(Some((bytes, 8 + len as u64)))
    }

    fn window_len(&self, storage: StorageDType, remaining: u64) -> Result<u64> {
        let source = storage.byte_width();
        let upload = storage.uploaded_byte_width();
        // One provider result, the F32 decode (packed bytes borrow the
        // result), and one private transfer copy with a four-byte minimum.
        let capacity = if storage == StorageDType::U8 {
            (self.available / 2).min(self.available.saturating_sub(4))
        } else {
            self.available / (source + 2 * upload)
        };
        let count = (remaining.min(self.window) / source).min(capacity);
        if count == 0 {
            return Err(ExecutorError::ResourceLimit(
                "weight window cannot stage one scalar",
            ));
        }
        Ok(count * source)
    }
}

impl<Read: InferenceCompletion<Output = AssetBytes>> Drop for Input<Read> {
    fn drop(&mut self) {
        let _ = self.cancel();
    }
}

struct Upload<B: RangedWeightOps> {
    // Register the outstanding fence with its originating backend before
    // abandoning the writer.
    pending: Transfer<B>,
    writer: B::WeightWriter,
    operator_shape: Shape,
}

struct Transfer<B: RangedWeightOps> {
    fence: Option<B::Fence>,
    retirement: Rc<B::FenceRetirement>,
}

impl<B: RangedWeightOps> Drop for Transfer<B> {
    fn drop(&mut self) {
        // The submission itself owns its destination and transfer storage.
        if let Some(fence) = self.fence.take()
            && let Err(rejected) = self.retirement.retire(fence, Vec::new())
        {
            self.retirement.quarantine_rejected(rejected);
        }
    }
}

struct Payload<B: RangedWeightOps> {
    tensors: Vec<ParsedTensor>,
    order: std::vec::IntoIter<usize>,
    upload: Option<Upload<B>>,
}

impl<B: RangedWeightOps> Payload<B> {
    fn new(parsed: ParsedAsset) -> Self {
        Self {
            order: parsed.sorted_tensor_indexes().into_iter(),
            tensors: parsed.tensors,
            upload: None,
        }
    }

    fn next_index(&self) -> Option<usize> {
        self.order.as_slice().first().copied()
    }

    // The physical index remains stable through every read and fence for this
    // tensor. The caller supplies its checked layout and the bound destination.
    fn poll_tensor<P: AssetProvider>(
        &mut self,
        input: &mut Input<P::Read>,
        provider: &mut P,
        backend: &B,
        layout: WeightLayout,
    ) -> Step<Option<LoadedTensor<B::Buffer>>> {
        let decode = LoaderStage::TensorDecode;
        let submit = LoaderStage::Upload;
        let index = self
            .next_index()
            .ok_or_else(|| at(decode)(ExecutorError::MissingRequiredTensor))?;
        let tensor = &mut self.tensors[index];
        let storage = tensor.storage_dtype;
        let dtype = storage.promoted_upload();
        if let Some(upload) = &mut self.upload
            && let Some(fence) = &mut upload.pending.fence
        {
            let CompletionPoll::Ready(result) = fence.poll_step() else {
                return Ok(None);
            };
            upload.pending.fence = None;
            result.map_err(at(submit))?;
            if input.offset != tensor.bytes.end().map_err(at(decode))? {
                return Ok(None);
            }
            let finished = self
                .upload
                .take()
                .ok_or_else(|| at(submit)(ExecutorError::CompletionConsumed))?;
            let buffer = backend.finish_weight(finished.writer).map_err(at(submit))?;
            self.order.next();
            return Ok(Some(LoadedTensor::new(
                core::mem::take(&mut tensor.name),
                storage,
                tensor.source_shape,
                finished.operator_shape,
                dtype,
                buffer,
            )));
        }
        let remaining = tensor.bytes.end().map_err(at(decode))? - input.offset;
        let len = input.window_len(storage, remaining).map_err(at(decode))?;
        let offset = input.offset - tensor.bytes.offset;
        let upload = if let Some(upload) = &mut self.upload {
            upload
        } else {
            let shape = layout
                .output_shape(tensor.source_shape)
                .map_err(at(decode))?;
            tensor.uploaded_byte_len(dtype).map_err(at(decode))?;
            self.upload.insert(Upload {
                operator_shape: shape,
                writer: backend
                    .begin_weight(shape, dtype.as_dtype())
                    .map_err(at(submit))?,
                pending: Transfer {
                    fence: None,
                    retirement: backend.fence_retirement(),
                },
            })
        };
        let Some(bytes) = input
            .poll_read(provider, len)
            .map_err(at(LoaderStage::TensorRead))?
        else {
            return Ok(None);
        };
        let values;
        let chunk = if storage == StorageDType::U8 {
            validate_codes(bytes.as_slice(), layout).map_err(at(decode))?;
            WeightChunk::U8(bytes.as_slice())
        } else {
            values = decode_dense_values(storage, bytes.as_slice()).map_err(at(decode))?;
            WeightChunk::F32(&values)
        };
        let destination = offset / storage.byte_width() * dtype.byte_width();
        upload.pending.fence = Some(
            backend
                .append_weight(&mut upload.writer, destination, chunk)
                .map_err(at(submit))?,
        );
        Ok(None)
    }
}

/// Cooperative `SafeTensors` load with an explicit maximum source read size.
/// The caller supplies a stable provider and independent expected digests. No
/// buffer is returned before all chunk fences, both hashes and publication pass.
pub struct RangedWeightLoadTask<Read: InferenceCompletion<Output = AssetBytes>, B: RangedWeightOps>
{
    payload: Option<Payload<B>>,
    publication: Publication<B::Fence, B::Buffer>,
    input: Option<Input<Read>>,
    plan: WeightPlan,
    config_hash: [u8; 32],
    asset_hash: [u8; 32],
}

impl<Read: InferenceCompletion<Output = AssetBytes>, B: RangedWeightOps>
    RangedWeightLoadTask<Read, B>
{
    /// `window_bytes` bounds every provider request, including header reads.
    /// The retained host limit also bounds the config, serialized inventory,
    /// provider result, decoded window and transfer copy together.
    pub fn begin(request: LoadRequest, window_bytes: u64) -> Step<Self> {
        let asset_hash = request.expected_asset_sha256;
        let (request, identity) = load_spec(request);
        let config = validate_request(&request, None, identity)?;
        let input = Input::new(
            request.limits,
            config,
            request.declared_asset_bytes,
            window_bytes,
        )
        .map_err(at(LoaderStage::Begin))?;
        Ok(Self {
            input: Some(input),
            plan: request.plan,
            payload: None,
            publication: Publication::new(),
            config_hash: request.expected_config_sha256,
            asset_hash,
        })
    }

    fn prepare(&mut self, mut parsed: ParsedAsset, limits: LoaderLimits) -> Result<()> {
        let declared = if parsed.metadata.contains_key("format")
            || parsed.metadata.contains_key("tensor_quantization")
        {
            let (format, overrides, _) = representation(&mut parsed)?;
            self.plan.validate_quantization(&overrides)?;
            Some((format, overrides))
        } else {
            validate_inventory(&mut parsed, None)?;
            None
        };
        let bindings = parsed.bindings(&self.plan, limits)?;
        self.publication
            .prepare_promoted(&self.plan, bindings, parsed.tensors.len())?;
        // Without a format marker, the caller's typed plan is authoritative.
        // Check the pair against that layout before reading either stream.
        let mut scales = HashMap::new();
        if declared.is_none() {
            for tensor in &parsed.tensors {
                if let Some(base) = tensor.name.strip_suffix(".scales") {
                    scales.insert(base, tensor);
                }
            }
        }
        for (index, tensor) in parsed.tensors.iter().enumerate() {
            let Some(base) = tensor.name.strip_suffix(".codes") else {
                continue;
            };
            let scheme = self.publication.layout(index).code_format().ok_or(
                ExecutorError::InvalidLayout("packed stream requires a code layout"),
            )?;
            if let Some((format, overrides)) = &declared {
                if scheme != *overrides.get(base).unwrap_or(format) {
                    return Err(ExecutorError::InvalidLayout(
                        "packed stream differs from its declared encoding",
                    ));
                }
            } else {
                let scale = scales
                    .get(base)
                    .ok_or(ExecutorError::MissingRequiredTensor)?;
                validate_pair(tensor, scale, scheme)?;
            }
        }
        self.plan.requirements = Vec::new();
        self.payload = Some(Payload::new(parsed));
        Ok(())
    }

    fn step(&mut self, provider: &mut impl AssetProvider<Read = Read>, backend: &B) -> Step<()> {
        self.publication
            .bind_backend(backend)
            .map_err(at(LoaderStage::Backend))?;
        let Some(input) = &mut self.input else {
            return Err(at(LoaderStage::Identity)(ExecutorError::CompletionConsumed));
        };
        let Some(payload) = &mut self.payload else {
            if let Some((bytes, start)) = input.poll_header(provider)? {
                let limits = input.limits;
                let parsed =
                    header::parse_inventory(bytes.as_slice(), start, input.asset_bytes, limits)
                        .map_err(at(LoaderStage::Inventory))?;
                self.prepare(parsed, limits)
                    .map_err(at(LoaderStage::Inventory))?;
            }
            return Ok(());
        };
        if let Some(index) = payload.next_index() {
            let layout = self.publication.layout(index);
            if let Some(tensor) = payload.poll_tensor(input, provider, backend, layout)? {
                self.publication
                    .stage(index, tensor)
                    .map_err(at(LoaderStage::Upload))?;
            }
        } else {
            input
                .verify(self.asset_hash)
                .map_err(at(LoaderStage::Identity))?;
            self.payload = None;
            self.input = None;
        }
        Ok(())
    }

    /// Advance one read, chunk submission, completion or publication step.
    pub fn poll_step(
        &mut self,
        provider: &mut impl AssetProvider<Read = Read>,
        backend: &mut B,
    ) -> LoaderPoll<TypedWeights<B::Buffer>> {
        if self.input.is_none() {
            return self
                .publication
                .poll_step(backend, self.config_hash, self.asset_hash);
        }
        match self.step(provider, backend) {
            Ok(()) => LoaderPoll::Pending,
            Err(error) => {
                self.payload = None;
                let failure = self.publication.fail(error);
                self.input = None;
                self.plan.requirements = Vec::new();
                failure
            }
        }
    }

    /// Cancel any pending provider read and retire unresolved submissions.
    pub fn cancel(&mut self) -> Step<()> {
        self.payload = None;
        self.plan.requirements = Vec::new();
        self.publication.cancel()?;
        if let Some(mut input) = self.input.take() {
            input.cancel().map_err(at(LoaderStage::Cancelled))?;
        }
        Ok(())
    }
}

/// One physical cursor, two private publications. The payload never changes
/// destinations while a read, writer or upload fence is outstanding.
pub(crate) struct PairedReader<B: RangedWeightOps, P: AssetProvider> {
    payload: Option<Payload<B>>,
    publications: [Publication<B::Fence, B::Buffer>; 2],
    first: Option<TypedWeights<B::Buffer>>,
    input: Input<P::Read>,
    provider: P,
    config_hash: [u8; 32],
    asset_hash: [u8; 32],
    routes: Vec<(usize, usize)>,
}

type Pair<Buffer> = [TypedWeights<Buffer>; 2];

impl<B: RangedWeightOps, P: AssetProvider> PairedReader<B, P> {
    pub(crate) fn new(
        provider: P,
        config: &[u8],
        asset_bytes: u64,
        asset_hash: [u8; 32],
        window: u64,
        limits: LoaderLimits,
    ) -> Result<Self> {
        let size = limits.config_size(config.len())?;
        check_asset_bytes(asset_bytes, limits)?;
        Ok(Self {
            input: Input::new(limits, size, asset_bytes, window)?,
            provider,
            config_hash: Sha256::digest(config).into(),
            asset_hash,
            payload: None,
            routes: Vec::new(),
            publications: [Publication::new(), Publication::new()],
            first: None,
        })
    }

    pub(crate) fn bind(&mut self, backends: [&B; 2]) -> Result<()> {
        if let Some(first) = &self.first {
            if !first.matches_backend_lease(&backends[0].lease()) {
                return Err(ExecutorError::StaleBuffer);
            }
        } else {
            self.publications[0].bind_backend(backends[0])?;
        }
        self.publications[1].bind_backend(backends[1])
    }

    pub(crate) fn poll_header(&mut self) -> Result<Option<super::StoredRepresentation>> {
        let Some((bytes, start)) = self
            .input
            .poll_header(&mut self.provider)
            .map_err(|e| e.cause)?
        else {
            return Ok(None);
        };
        let mut parsed = header::parse_inventory(
            bytes.as_slice(),
            start,
            self.input.asset_bytes,
            self.input.limits,
        )?;
        let (format, quantization, dense_dtypes) = representation(&mut parsed)?;
        let header = CheckedHeader::with_digest(parsed, &self.input.hash);
        Ok(Some(super::StoredRepresentation {
            header,
            format,
            quantization,
            dense_dtypes,
        }))
    }

    pub(crate) fn prepare(
        &mut self,
        parsed: ParsedAsset,
        merged: &WeightPlan,
        plans: [&WeightPlan; 2],
    ) -> Result<()> {
        merged.validate(self.input.limits)?;
        let bindings = parsed.bindings(merged, self.input.limits)?;
        // A late, wider stream must not fail staging admission only after
        // another lane has already allocated its entire share of the model.
        for tensor in &parsed.tensors {
            self.input
                .window_len(tensor.storage_dtype, tensor.bytes.len)?;
        }
        // Manifest validation emits one binding per requirement in plan order.
        // Preserve the original physical index even if the header and payload
        // orders differ from one another and from both stage inventories.
        let mut global = HashMap::with_capacity(bindings.len());
        for (binding, item) in bindings.into_iter().zip(&merged.requirements) {
            if item.tied_to_role.is_some() {
                return Err(ExecutorError::InvalidTie);
            }
            global.insert(item.role.as_str(), (binding, item));
        }
        let mut routes = vec![None; parsed.tensors.len()];
        for (stage, plan) in plans.into_iter().enumerate() {
            let mut local = Vec::with_capacity(plan.requirements.len());
            for item in &plan.requirements {
                let (mut binding, expected) = global
                    .remove(item.role.as_str())
                    .ok_or(ExecutorError::MissingRequiredTensor)?;
                if item != expected || plan.config_name != merged.config_name {
                    return Err(ExecutorError::InvalidLayout(
                        "stage binding differs from the complete inventory",
                    ));
                }
                routes[binding.tensor_index] = Some((stage, local.len()));
                binding.tensor_index = local.len();
                local.push(binding);
            }
            self.publications[stage].prepare_promoted(plan, local, plan.physical_count())?;
        }
        self.routes = routes
            .into_iter()
            .collect::<Option<_>>()
            .ok_or(ExecutorError::UnexpectedTensor)?;
        self.payload = Some(Payload::new(parsed));
        Ok(())
    }

    pub(crate) fn poll_weights(
        &mut self,
        backends: &mut [&mut B; 2],
    ) -> Result<Option<Pair<B::Buffer>>> {
        if let Some(payload) = &mut self.payload {
            if let Some(index) = payload.next_index() {
                let (stage, local) = self.routes[index];
                let publication = &mut self.publications[stage];
                let layout = publication.layout(local);
                if let Some(tensor) = payload
                    .poll_tensor(&mut self.input, &mut self.provider, backends[stage], layout)
                    .map_err(|e| e.cause)?
                {
                    publication.stage(local, tensor)?;
                }
            } else {
                self.input.verify(self.asset_hash)?;
                self.payload = None;
                self.routes = Vec::new();
            }
            return Ok(None);
        }

        let stage = usize::from(self.first.is_some());
        let LoaderPoll::Ready(result) =
            self.publications[stage].poll_step(backends[stage], self.config_hash, self.asset_hash)
        else {
            return Ok(None);
        };
        let weights = result.map_err(|e| e.cause)?;
        if let Some(first) = self.first.take() {
            Ok(Some([first, weights]))
        } else {
            self.first = Some(weights);
            Ok(None)
        }
    }

    pub(crate) fn cancel(&mut self) -> Result<()> {
        // Retire a pending chunk before provider cancellation can block. The
        // caller then drops both publications on their original retirement queues.
        self.payload = None;
        self.input.cancel()
    }
}
