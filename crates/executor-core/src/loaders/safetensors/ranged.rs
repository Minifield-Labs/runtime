//! One sequential pass over an independently identified asset. Only the header
//! can span reads in memory. Payload windows go directly to a private writer.

use std::{collections::HashMap, rc::Rc};

use minifield_engine_api::{
    AssetBytes, AssetProvider, ByteRange, CompletionPoll, ExecutorError, FenceRetirement,
    InferenceCompletion, RangedWeightOps, Result, WeightChunk,
};
use sha2::{Digest, Sha256};

use super::super::paired::PairedPublication;
use super::{
    CheckedHeader, LoadRequest, LoadedTensor, LoaderError, LoaderLimits, LoaderPoll, LoaderStage,
    ParsedAsset, ParsedTensor, Publication, StorageDType, TypedWeights, WeightPlan, at,
    decode_values, representation, validate_codes, validate_inventory, validate_pair,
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
        if asset_bytes > limits.max_asset_bytes {
            return Err(ExecutorError::ResourceLimit(
                "asset exceeds configured byte limit",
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
        if self.offset != self.asset_bytes
            || core::mem::take(&mut self.hash).finalize().as_slice() != expected
        {
            return Err(ExecutorError::InvalidArgument(
                "asset content digest mismatch",
            ));
        }
        Ok(())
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
    ) -> Step<Option<CheckedHeader>> {
        let Some(len) = self.header_len else {
            let prefix = at(LoaderStage::HeaderPrefix);
            if let Some(bytes) = self.poll_record(provider, 8).map_err(prefix)? {
                self.header_len = Some(
                    CheckedHeader::header_length(
                        bytes.as_slice(),
                        self.limits.max_retained_host_bytes - self.available,
                        self.asset_bytes,
                        self.limits,
                    )
                    .map_err(at(LoaderStage::HeaderPrefix))?,
                );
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
        CheckedHeader::from_parts(bytes.as_slice(), self.asset_bytes, self.limits)
            .map(Some)
            .map_err(at(LoaderStage::Inventory))
    }

    fn window_len(&self, storage: StorageDType, remaining: u64, copies: u64) -> Result<u64> {
        let source = storage.byte_width();
        let upload = storage.uploaded_byte_width();
        // One provider result, the F32 decode (packed bytes borrow the
        // result), and a private transfer per writer, each at least four bytes.
        let capacity = if storage == StorageDType::U8 {
            (self.available / (1 + copies)).min(self.available.saturating_sub(4 * copies))
        } else {
            self.available / (source + (1 + copies) * upload)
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
    writer: B::WeightWriter,
    pending: Transfer<B>,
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

struct Payload<B: RangedWeightOps, const N: usize = 1> {
    tensors: Vec<ParsedTensor>,
    order: std::vec::IntoIter<usize>,
    uploads: [Option<Upload<B>>; N],
}

impl<B: RangedWeightOps, const N: usize> Payload<B, N> {
    fn new(parsed: ParsedAsset) -> Self {
        Self {
            order: parsed.sorted_tensor_indexes().into_iter(),
            tensors: parsed.tensors,
            uploads: [const { None }; N],
        }
    }

    fn next_index(&self) -> Option<usize> {
        self.order.as_slice().first().copied()
    }

    // A completed lane must not be polled twice while the other is pending.
    fn poll_transfers(&mut self) -> Result<bool> {
        let mut pending = false;
        for upload in self.uploads.iter_mut().flatten() {
            if let Some(fence) = &mut upload.pending.fence {
                match fence.poll_step() {
                    CompletionPoll::Pending => pending = true,
                    CompletionPoll::Ready(result) => {
                        upload.pending.fence = None;
                        result?;
                    }
                }
            }
        }
        Ok(!pending)
    }

    fn finish_tensor(
        &mut self,
        index: usize,
        backends: [&B; N],
        publications: &mut [Publication<B::Fence, B::Buffer>; N],
        targets: impl Iterator<Item = (usize, usize)>,
    ) -> Step<()> {
        let submit = LoaderStage::Upload;
        let tensor = &mut self.tensors[index];
        let mut targets = targets.peekable();
        while let Some((lane, local)) = targets.next() {
            let upload = self.uploads[lane]
                .take()
                .ok_or_else(|| at(submit)(ExecutorError::CompletionConsumed))?;
            let buffer = backends[lane]
                .finish_weight(upload.writer)
                .map_err(at(submit))?;
            let name = if targets.peek().is_some() {
                tensor.name.clone()
            } else {
                core::mem::take(&mut tensor.name)
            };
            let shape = publications[lane]
                .layout(local)
                .output_shape(tensor.source_shape)
                .map_err(at(LoaderStage::TensorDecode))?;
            let loaded = LoadedTensor::new(
                name,
                tensor.storage_dtype,
                tensor.source_shape,
                shape,
                tensor.storage_dtype.promoted_upload(),
                buffer,
            );
            publications[lane]
                .stage(local, loaded)
                .map_err(at(submit))?;
        }
        self.order.next();
        Ok(())
    }

    // The physical index and all local slots stay fixed through every read
    // and transfer fence. A single-device load only carries one writer.
    fn poll_tensor<P: AssetProvider>(
        &mut self,
        input: &mut Input<P::Read>,
        provider: &mut P,
        backends: [&B; N],
        publications: &mut [Publication<B::Fence, B::Buffer>; N],
        slots: [Option<usize>; N],
    ) -> Step<()> {
        let decode = LoaderStage::TensorDecode;
        let submit = LoaderStage::Upload;
        let index = self
            .next_index()
            .ok_or_else(|| at(decode)(ExecutorError::MissingRequiredTensor))?;
        let targets = slots
            .into_iter()
            .enumerate()
            .filter_map(|(lane, slot)| slot.map(|slot| (lane, slot)));
        if self
            .uploads
            .iter()
            .flatten()
            .any(|upload| upload.pending.fence.is_some())
        {
            if self.poll_transfers().map_err(at(submit))?
                && input.offset == self.tensors[index].bytes.end().map_err(at(decode))?
            {
                self.finish_tensor(index, backends, publications, targets)?;
            }
            return Ok(());
        }
        let (first, slot) = targets
            .clone()
            .next()
            .ok_or_else(|| at(submit)(ExecutorError::MissingRequiredTensor))?;
        let layout = publications[first].layout(slot);
        let copies = slots.iter().flatten().count() as u64;
        let tensor = &self.tensors[index];
        let storage = tensor.storage_dtype;
        let dtype = storage.promoted_upload();
        let remaining = tensor.bytes.end().map_err(at(decode))? - input.offset;
        let len = input
            .window_len(storage, remaining, copies)
            .map_err(at(decode))?;
        let offset = input.offset - tensor.bytes.offset;
        if self.uploads[first].is_none() {
            let shape = layout
                .output_shape(tensor.source_shape)
                .map_err(at(decode))?;
            tensor.uploaded_byte_len(dtype).map_err(at(decode))?;
            for (lane, _) in targets {
                let backend = backends[lane];
                self.uploads[lane] = Some(Upload {
                    writer: backend
                        .begin_weight(shape, dtype.as_dtype())
                        .map_err(at(submit))?,
                    pending: Transfer {
                        fence: None,
                        retirement: backend.fence_retirement(),
                    },
                });
            }
        }
        let Some(bytes) = input
            .poll_read(provider, len)
            .map_err(at(LoaderStage::TensorRead))?
        else {
            return Ok(());
        };
        let values;
        let chunk = if storage == StorageDType::U8 {
            validate_codes(bytes.as_slice(), layout).map_err(at(decode))?;
            WeightChunk::U8(bytes.as_slice())
        } else {
            let count = usize::try_from(len / storage.byte_width())
                .map_err(|_| at(decode)(ExecutorError::Overflow("window exceeds usize")))?;
            values = decode_values(bytes.as_slice(), storage, count).map_err(at(decode))?;
            WeightChunk::F32(&values)
        };
        let destination = offset / storage.byte_width() * dtype.byte_width();
        for (lane, upload) in self.uploads.iter_mut().enumerate() {
            if let Some(upload) = upload {
                upload.pending.fence = Some(
                    backends[lane]
                        .append_weight(&mut upload.writer, destination, chunk)
                        .map_err(at(submit))?,
                );
            }
        }
        Ok(())
    }
}

/// Cooperative `SafeTensors` load with an explicit maximum source read size.
/// The caller supplies a stable provider and independent expected digests. No
/// buffer is returned before all chunk fences, both hashes and publication pass.
pub struct RangedWeightLoadTask<Read: InferenceCompletion<Output = AssetBytes>, B: RangedWeightOps>
{
    input: Option<Input<Read>>,
    plan: WeightPlan,
    payload: Option<Payload<B>>,
    publication: Publication<B::Fence, B::Buffer>,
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
        let config = validate_request(&request, None)?;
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
            asset_hash: request.expected_asset_sha256,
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
            if let Some(header) = input.poll_header(provider)? {
                let limits = input.limits;
                self.prepare(header.parsed, limits)
                    .map_err(at(LoaderStage::Inventory))?;
            }
            return Ok(());
        };
        if let Some(index) = payload.next_index() {
            payload.poll_tensor(
                input,
                provider,
                [backend],
                core::array::from_mut(&mut self.publication),
                [Some(index)],
            )?;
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
                self.input = None;
                self.payload = None;
                self.plan.requirements = Vec::new();
                self.publication.fail(error)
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
    input: Input<P::Read>,
    provider: P,
    config_hash: [u8; 32],
    asset_hash: [u8; 32],
    payload: Option<Payload<B, 2>>,
    publication: PairedPublication<B>,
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
        Ok(Self {
            input: Input::new(limits, size, asset_bytes, window)?,
            provider,
            config_hash: Sha256::digest(config).into(),
            asset_hash,
            payload: None,
            publication: PairedPublication::new(),
        })
    }

    pub(crate) fn bind(&mut self, backends: [&B; 2]) -> Result<()> {
        self.publication.bind(backends)
    }

    pub(crate) fn poll_header(&mut self) -> Result<Option<super::StoredRepresentation>> {
        let Some(mut header) = self
            .input
            .poll_header(&mut self.provider)
            .map_err(|e| e.cause)?
        else {
            return Ok(None);
        };
        let (format, quantization, dense_dtypes) = representation(&mut header.parsed)?;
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
        self.publication
            .prepare(merged, bindings, parsed.tensors.len(), plans)?;
        // A late, wider stream must not fail staging admission only after
        // another lane has already allocated its entire share of the model.
        for (index, tensor) in parsed.tensors.iter().enumerate() {
            let copies = self.publication.route(index)?.iter().flatten().count() as u64;
            self.input
                .window_len(tensor.storage_dtype, tensor.bytes.len, copies)?;
            tensor.uploaded_byte_len(tensor.storage_dtype.promoted_upload())?;
        }
        self.payload = Some(Payload::new(parsed));
        Ok(())
    }

    pub(crate) fn poll_weights(
        &mut self,
        backends: &mut [&mut B; 2],
    ) -> Result<Option<Pair<B::Buffer>>> {
        if let Some(payload) = &mut self.payload {
            if let Some(index) = payload.next_index() {
                let slots = self.publication.route(index)?;
                payload
                    .poll_tensor(
                        &mut self.input,
                        &mut self.provider,
                        backends.each_ref().map(|backend| &**backend),
                        &mut self.publication.stages,
                        slots,
                    )
                    .map_err(|e| e.cause)?;
            } else {
                self.input.verify(self.asset_hash)?;
                self.payload = None;
            }
            return Ok(None);
        }

        self.publication
            .poll_finish(backends, self.config_hash, self.asset_hash)
    }

    pub(crate) fn cancel(&mut self) -> Result<()> {
        // The caller drops both publications and any chunk transfer immediately.
        // Their retirement queues retain unconfirmed fences independently.
        self.input.cancel()
    }
}
