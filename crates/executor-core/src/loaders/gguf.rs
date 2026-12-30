//! Filesystem-free GGUF v3 index and cooperative weight ingestion.
//!
//! GGML dimensions run from the contiguous axis outward. The index reverses
//! them once; all geometry, aliases and plan comparisons use row-major shapes.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    rc::Rc,
};

use minifield_engine_api::{
    AllocationClass, CompletionPoll, ExecutorError, InferenceOps, MAX_RANK, Result, Shape,
    WEIGHT_CHUNK_BYTES, WeightPiece, WeightUpload,
};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::bitplane::{HeadRequest, Pair, Preparation};
use super::{
    LoadedTensor, UploadAbort, publication::Publication, safetensors::f16_to_f32,
    upload_error_stage,
};
use crate::{
    LayerKind, LoaderError, LoaderLimits, LoaderPoll, LoaderStage, ModelWeightPlan, NormStyle,
    NumericalMode, SequenceModelConfig, SequenceStorageDType, StorageDType, TypedWeights,
    WeightFormat, WeightLayout, WeightPlan, WeightRequirement,
};

mod bindings;
mod metadata;
#[cfg(test)]
mod tests;

const BLOCK: usize = 32;
const BLOCK_BYTES: usize = 34;
const GROUP: usize = 128;
const GROUP_BYTES: usize = GROUP / BLOCK * BLOCK_BYTES;

/// Leave quantized sources dense by default. Native INT8 repacking is lossy.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GgufOptions {
    pub repack_int8: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Encoding {
    F32,
    F16,
    BF16,
    Q8,
}

#[derive(Clone, Copy)]
enum Origin {
    Primary,
    Companion,
}

#[derive(Clone, Copy)]
struct Tensor {
    origin: Origin,
    shape: Shape,
    encoding: Encoding,
    offset: usize,
    len: usize,
}

impl Tensor {
    fn storage_dtype(self) -> StorageDType {
        match self.encoding {
            Encoding::F32 | Encoding::Q8 => StorageDType::F32,
            Encoding::F16 => StorageDType::F16,
            Encoding::BF16 => StorageDType::BF16,
        }
    }

    fn parse(cursor: &mut Cursor<'_>, alignment: usize, limits: LoaderLimits) -> Result<Self> {
        let rank =
            usize::try_from(cursor.u32()?).map_err(|_| ExecutorError::Overflow("GGUF rank"))?;
        if rank == 0 || rank > MAX_RANK {
            return Err(ExecutorError::InvalidShape("invalid GGUF rank"));
        }
        if rank > limits.max_rank {
            return Err(ExecutorError::ResourceLimit(
                "GGUF rank exceeds loader limit",
            ));
        }
        let mut dims = [0; MAX_RANK];
        for axis in dims[..rank].iter_mut().rev() {
            *axis = cursor.u64()?;
            if *axis == 0 {
                return Err(ExecutorError::InvalidShape("zero GGUF dimension"));
            }
        }
        let shape = Shape::new(&dims[..rank])?;
        let count = shape.element_count()?;
        let (encoding, len) = match cursor.u32()? {
            0 => (Encoding::F32, count.checked_mul(4)),
            1 => (Encoding::F16, count.checked_mul(2)),
            8 if dims[rank - 1] % 32 == 0 => (Encoding::Q8, (count / 32).checked_mul(34)),
            8 => {
                return Err(ExecutorError::InvalidShape(
                    "Q8_0 requires whole blocks per row",
                ));
            }
            30 => (Encoding::BF16, count.checked_mul(2)),
            _ => {
                return Err(ExecutorError::InvalidDType(
                    "unsupported GGUF tensor encoding",
                ));
            }
        };
        let len = len.ok_or(ExecutorError::Overflow("GGUF tensor byte length"))?;
        if len > limits.max_source_tensor_bytes {
            return Err(ExecutorError::ResourceLimit(
                "GGUF source tensor exceeds limit",
            ));
        }
        let offset = cursor.size()?;
        if offset % alignment != 0 {
            return Err(ExecutorError::InvalidLayout(
                "misaligned GGUF tensor offset",
            ));
        }
        Ok(Self {
            origin: Origin::Primary,
            shape,
            encoding,
            offset,
            len: usize::try_from(len)
                .map_err(|_| ExecutorError::Overflow("GGUF tensor byte length"))?,
        })
    }

    fn end(self) -> Result<usize> {
        self.offset
            .checked_add(self.len)
            .ok_or(ExecutorError::Overflow("GGUF tensor end"))
    }

    fn bytes(self, bytes: &[u8]) -> Result<&[u8]> {
        bytes
            .get(self.offset..self.end()?)
            .ok_or(ExecutorError::OutOfBounds("truncated GGUF tensor"))
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    limit: usize,
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn check(&self, count: usize) -> Result<usize> {
        let end = self
            .pos
            .checked_add(count)
            .ok_or(ExecutorError::Overflow("GGUF header offset"))?;
        if end > self.limit {
            return Err(ExecutorError::ResourceLimit(
                "GGUF header exceeds loader limit",
            ));
        }
        if end > self.bytes.len() {
            return Err(ExecutorError::OutOfBounds("truncated GGUF header"));
        }
        Ok(end)
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let end = self.check(count)?;
        let result = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(result)
    }

    fn read<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.take(N)?
            .try_into()
            .map_err(|_| ExecutorError::InvalidLayout("GGUF field width"))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read()?))
    }

    fn size(&mut self) -> Result<usize> {
        usize::try_from(self.u64()?).map_err(|_| ExecutorError::Overflow("GGUF size exceeds usize"))
    }

    fn text(&mut self, max_len: usize) -> Result<&'a str> {
        let len = self.size()?;
        if len > max_len {
            return Err(ExecutorError::ResourceLimit(
                "GGUF string exceeds loader limit",
            ));
        }
        std::str::from_utf8(self.take(len)?)
            .map_err(|_| ExecutorError::InvalidLayout("GGUF string is not UTF-8"))
    }

    fn name(&mut self, max_len: usize) -> Result<&'a str> {
        let name = self.text(max_len)?;
        if name.contains('\0') || name.split('.').any(str::is_empty) {
            return Err(ExecutorError::InvalidLayout("invalid GGUF name"));
        }
        Ok(name)
    }
}

fn reserved<T>(capacity: usize) -> Result<Vec<T>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(capacity)
        .map_err(|_| ExecutorError::ResourceLimit("GGUF allocation failed"))?;
    Ok(result)
}

/// Checked metadata and byte ranges only. The caller retains the source asset.
pub struct Gguf {
    limits: LoaderLimits,
    asset_len: u64,
    data_base: usize,
    // Only the public, detached index can later be given a different buffer.
    index_hash: Option<[u8; 32]>,
    metadata: BTreeMap<String, Value>,
    tensors: BTreeMap<String, Tensor>,
    frequencies: BTreeMap<String, Tensor>,
    rotary_widths: BTreeMap<String, metadata::RotaryGeometry>,
    stacks: BTreeMap<String, bindings::Stack>,
}

impl Gguf {
    pub fn parse(bytes: &[u8], limits: LoaderLimits) -> Result<Self> {
        limits.validate()?;
        if bytes.len() as u64 > limits.max_asset_bytes {
            return Err(ExecutorError::ResourceLimit(
                "GGUF asset exceeds loader limit",
            ));
        }
        let mut budget = limits.max_retained_host_bytes;
        let mut index = Self::index(bytes, limits, &mut budget)?;
        let mut digest = Sha256::new();
        digest.update(&bytes[..index.data_base]);
        index.index_hash = Some(index_digest(digest, &index.frequencies, bytes)?);
        Ok(index)
    }

    fn index(bytes: &[u8], limits: LoaderLimits, budget: &mut u64) -> Result<Self> {
        let mut cursor = Cursor {
            bytes,
            pos: 0,
            limit: usize::try_from(limits.max_header_bytes.min(limits.max_retained_host_bytes))
                .unwrap_or(usize::MAX),
        };
        if cursor.take(4)? != b"GGUF" || cursor.u32()? != 3 {
            return Err(ExecutorError::InvalidLayout(
                "expected little-endian GGUF v3",
            ));
        }
        let count = cursor.size()?;
        let kv_count = cursor.size()?;
        if count > limits.max_tensors {
            return Err(ExecutorError::ResourceLimit(
                "GGUF tensor count exceeds loader limit",
            ));
        }
        // Minimum sizes: a one-byte key and scalar, or a rank-one tensor with a one-byte name.
        cursor.check(
            count
                .checked_mul(33)
                .and_then(|n| n.checked_add(kv_count.checked_mul(14)?))
                .ok_or(ExecutorError::Overflow("GGUF directory size"))?,
        )?;
        let (metadata, alignment) = metadata::read(&mut cursor, kv_count, limits, budget)?;
        let mut entries = reserved(count)?;
        let mut names = BTreeSet::new();
        for _ in 0..count {
            let name = cursor.name(limits.max_tensor_name_bytes)?;
            if !names.insert(name) {
                return Err(ExecutorError::DuplicateName);
            }
            entries.push((name, Tensor::parse(&mut cursor, alignment, limits)?));
        }
        let data_base = cursor
            .pos
            .checked_next_multiple_of(alignment)
            .ok_or(ExecutorError::Overflow("GGUF data alignment"))?;
        cursor.check(data_base - cursor.pos)?;
        let mut tensors = BTreeMap::new();
        let mut frequencies = BTreeMap::new();
        entries.sort_unstable_by_key(|(_, tensor)| tensor.offset);
        let mut end = data_base;
        for (name, mut tensor) in entries {
            tensor.offset = data_base
                .checked_add(tensor.offset)
                .ok_or(ExecutorError::Overflow("GGUF tensor offset"))?;
            if tensor.offset < end {
                return Err(ExecutorError::InvalidLayout("overlapping GGUF tensors"));
            }
            end = tensor.end()?;
            if end > bytes.len() {
                return Err(ExecutorError::OutOfBounds("truncated GGUF tensor"));
            }
            let (canonical, frequency) = bindings::canonical(name, &mut tensor)?;
            let map = if frequency {
                &mut frequencies
            } else {
                &mut tensors
            };
            if map.insert(canonical, tensor).is_some() {
                return Err(ExecutorError::DuplicateName);
            }
        }
        let mut index = Self {
            limits,
            asset_len: bytes.len() as u64,
            data_base,
            index_hash: None,
            metadata,
            tensors,
            frequencies,
            rotary_widths: BTreeMap::new(),
            stacks: BTreeMap::new(),
        };
        index.validate_frequencies(bytes)?;
        Ok(index)
    }

    fn merge_companion(&mut self, companion: Self) -> Result<()> {
        if companion.tensors.is_empty() {
            return Err(ExecutorError::MissingRequiredTensor);
        }
        for (key, value) in companion.metadata {
            // These describe this file only. They must not replace root identity
            // or change the other directory's independently checked alignment.
            if !matches!(
                key.as_str(),
                "general.alignment" | "general.architecture" | "model_type"
            ) {
                self.insert_media_metadata(key, value)?;
            }
        }
        for (target, entries) in [
            (&mut self.tensors, companion.tensors),
            (&mut self.frequencies, companion.frequencies),
        ] {
            for (name, mut tensor) in entries {
                if !bindings::is_media(&name) {
                    return Err(ExecutorError::UnexpectedTensor);
                }
                tensor.origin = Origin::Companion;
                if target.insert(name, tensor).is_some() {
                    return Err(ExecutorError::DuplicateName);
                }
            }
        }
        for (name, geometry) in companion.rotary_widths {
            if self.rotary_widths.insert(name, geometry).is_some() {
                return Err(ExecutorError::DuplicateName);
            }
        }
        Ok(())
    }
}

// Optional frequency vectors are metadata stored in the data section. Bind
// those bytes as well as the aligned header before trusting the index again.
fn index_digest(
    mut hash: Sha256,
    frequencies: &BTreeMap<String, Tensor>,
    bytes: &[u8],
) -> Result<[u8; 32]> {
    for tensor in frequencies.values() {
        hash.update(tensor.bytes(bytes)?);
    }
    Ok(hash.finalize().into())
}

fn block_values(block: &[u8; BLOCK_BYTES]) -> Result<impl Iterator<Item = f32>> {
    let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    if !scale.is_finite() {
        return Err(ExecutorError::InvalidLayout("non-finite GGUF Q8_0 scale"));
    }
    Ok(block[2..]
        .iter()
        .map(move |byte| f32::from(i8::from_le_bytes([*byte])) * scale))
}

fn decode(tensor: Tensor, bytes: &[u8]) -> Result<Vec<f32>> {
    let raw = tensor.bytes(bytes)?;
    let mut values = reserved(
        usize::try_from(tensor.shape.element_count()?)
            .map_err(|_| ExecutorError::Overflow("GGUF decoded element count"))?,
    )?;
    match tensor.encoding {
        Encoding::F32 => {
            for word in raw.as_chunks::<4>().0 {
                let value = f32::from_le_bytes(*word);
                if !value.is_finite() {
                    return Err(ExecutorError::InvalidLayout("non-finite GGUF F32 value"));
                }
                values.push(value);
            }
        }
        Encoding::F16 => {
            for word in raw.as_chunks::<2>().0 {
                let value = f16_to_f32(u16::from_le_bytes(*word));
                if !value.is_finite() {
                    return Err(ExecutorError::InvalidLayout("non-finite GGUF F16 value"));
                }
                values.push(value);
            }
        }
        Encoding::BF16 => {
            for word in raw.as_chunks::<2>().0 {
                let value = f32::from_bits(u32::from(u16::from_le_bytes(*word)) << 16);
                if !value.is_finite() {
                    return Err(ExecutorError::InvalidLayout("non-finite GGUF BF16 value"));
                }
                values.push(value);
            }
        }
        Encoding::Q8 => {
            for block in raw.as_chunks::<BLOCK_BYTES>().0 {
                values.extend(block_values(block)?);
            }
        }
    }
    Ok(values)
}

fn repack(raw: &[u8]) -> Result<(Vec<u8>, Vec<f32>)> {
    let (groups, remainder) = raw.as_chunks::<GROUP_BYTES>();
    if !remainder.is_empty() {
        return Err(ExecutorError::InvalidShape("incomplete Q8_0 repack group"));
    }
    let mut codes = reserved(
        groups
            .len()
            .checked_mul(GROUP)
            .ok_or(ExecutorError::Overflow("INT8 codes"))?,
    )?;
    let mut scales = reserved(groups.len())?;
    let mut values = [0.0_f32; GROUP];
    for group in groups {
        let mut peak = 0.0_f32;
        for (row, block) in values
            .chunks_exact_mut(BLOCK)
            .zip(group.as_chunks::<BLOCK_BYTES>().0)
        {
            for (value, sample) in row.iter_mut().zip(block_values(block)?) {
                *value = sample;
                peak = peak.max(sample.abs());
            }
        }
        let scale = if peak > 0.0 { peak / 127.0 } else { 1.0 };
        scales.push(scale);
        for &value in &values {
            // Clamping reserves -128, including when the input Q8_0 code was -128.
            #[allow(clippy::cast_possible_truncation)]
            let q = (value / scale).round().clamp(-127.0, 127.0) as i8;
            codes.push(q.to_le_bytes()[0]);
        }
    }
    Ok((codes, scales))
}

struct Destination {
    index: usize,
    name: String,
    storage: StorageDType,
    upload: StorageDType,
    source: Shape,
    operator: Shape,
}

impl Destination {
    fn stage<B: InferenceOps>(
        self,
        buffer: B::Buffer,
        actual: StorageDType,
        publication: &mut Publication<B::Fence, B::Buffer>,
    ) -> Result<()> {
        publication.stage(
            self.index,
            LoadedTensor::new(
                self.name,
                self.storage,
                self.source,
                self.operator,
                actual,
                buffer,
            ),
        )
    }
}

struct Upload {
    tensor: Tensor,
    target: Destination,
    scales: Option<Destination>,
}

// Retain an existing shared slice for the public indexed API. Bundle loads
// move the original Vec allocations here; converting a Vec to Rc<[u8]> would
// allocate and copy the entire asset.
enum SourceBytes {
    Shared(Rc<[u8]>),
    Owned {
        bytes: Vec<u8>,
        companion: Option<Vec<u8>>,
    },
}

impl SourceBytes {
    fn parts(&self) -> (&[u8], Option<&[u8]>) {
        match self {
            Self::Shared(bytes) => (bytes, None),
            Self::Owned { bytes, companion } => (bytes, companion.as_deref()),
        }
    }

    fn for_origin(&self, origin: Origin) -> Result<&[u8]> {
        let (primary, companion) = self.parts();
        match origin {
            Origin::Primary => Ok(primary),
            Origin::Companion => companion.ok_or(ExecutorError::MissingRequiredTensor),
        }
    }
}

enum Head {
    Requested(HeadRequest),
    Admitted(Pair),
    Preparing(Box<Preparation>),
}

enum StagedValues {
    F32(Vec<f32>),
    U8(Vec<u8>),
    Dense16(Tensor),
}

impl StagedValues {
    fn len(&self) -> usize {
        match self {
            Self::F32(values) => values.len(),
            Self::U8(bytes) => bytes.len(),
            Self::Dense16(tensor) => tensor.len,
        }
    }

    fn piece<'a>(
        &'a self,
        source: &'a SourceBytes,
        offset: usize,
    ) -> Result<Option<(WeightPiece<'a>, usize)>> {
        match self {
            Self::F32(values) => {
                let Some(remaining) = values.len().checked_sub(offset) else {
                    return Ok(None);
                };
                let take = (WEIGHT_CHUNK_BYTES / std::mem::size_of::<f32>()).min(remaining);
                Ok((take > 0).then(|| (WeightPiece::F32(&values[offset..offset + take]), take)))
            }
            Self::U8(bytes) => {
                let Some(remaining) = bytes.len().checked_sub(offset) else {
                    return Ok(None);
                };
                let take = WEIGHT_CHUNK_BYTES.min(remaining);
                Ok((take > 0).then(|| (WeightPiece::U8(&bytes[offset..offset + take]), take)))
            }
            Self::Dense16(tensor) => {
                let bytes = tensor.bytes(source.for_origin(tensor.origin)?)?;
                let Some(remaining) = tensor.len.checked_sub(offset) else {
                    return Ok(None);
                };
                let take = WEIGHT_CHUNK_BYTES.min(remaining);
                let Some(end) = offset.checked_add(take) else {
                    return Ok(None);
                };
                let Some(raw) = bytes.get(offset..end) else {
                    return Ok(None);
                };
                Ok((take > 0).then(|| {
                    (
                        WeightPiece::Dense16(raw, tensor.storage_dtype().as_dtype()),
                        take,
                    )
                }))
            }
        }
    }
}

fn upload_error(cause: ExecutorError) -> LoaderError {
    LoaderError {
        stage: LoaderStage::Upload,
        cause,
    }
}

fn native_upload_error(cause: ExecutorError) -> LoaderError {
    LoaderError {
        stage: upload_error_stage(&cause),
        cause,
    }
}

struct PendingUpload<B: InferenceOps> {
    upload: Box<dyn WeightUpload<B::Buffer>>,
    dtype: StorageDType,
    values: StagedValues,
    offset: usize,
    target: Destination,
}

struct Source<B: InferenceOps> {
    bytes: SourceBytes,
    uploads: std::vec::IntoIter<Upload>,
    // Split streams are uploaded in separate polls, without decoding the group twice.
    pending_scales: Option<(Destination, Vec<f32>)>,
    pending_upload: Option<PendingUpload<B>>,
    head: Option<Head>,
    staging_budget: u64,
    digest: Sha256,
    hashed: [usize; 2],
}

impl<B: InferenceOps> Source<B> {
    /// Hash at most one 1 MiB slice; return true only when the full framed
    /// source extent is covered.
    fn advance_hash(&mut self) -> bool {
        let (primary, companion) = self.bytes.parts();
        // Cover gaps, metadata tensors and trailing padding in file order,
        // independent of plan order. Frame both files, but not legacy singles.
        for (bytes, hashed) in std::iter::once(primary)
            .chain(companion)
            .zip(&mut self.hashed)
        {
            if *hashed < bytes.len() {
                if *hashed == 0 && companion.is_some() {
                    self.digest.update((bytes.len() as u64).to_le_bytes());
                }
                let end = hashed.saturating_add(1 << 20).min(bytes.len());
                self.digest.update(&bytes[*hashed..end]);
                *hashed = end;
                return false;
            }
        }
        true
    }

    fn upload_values(
        &mut self,
        backend: &mut B,
        publication: &mut Publication<B::Fence, B::Buffer>,
        target: Destination,
        values: StagedValues,
    ) -> std::result::Result<(), LoaderError> {
        let decode_error = |cause| LoaderError {
            stage: LoaderStage::TensorDecode,
            cause,
        };
        let (dtype, bytes, native) = match &values {
            StagedValues::F32(values) => (
                StorageDType::F32,
                u64::try_from(values.len())
                    .map_err(|_| {
                        upload_error(ExecutorError::Overflow("GGUF F32 count overflows u64"))
                    })?
                    .checked_mul(4)
                    .ok_or_else(|| {
                        upload_error(ExecutorError::Overflow("GGUF F32 bytes overflow"))
                    })?,
                false,
            ),
            StagedValues::U8(codes) => (
                StorageDType::U8,
                u64::try_from(codes.len()).map_err(|_| {
                    upload_error(ExecutorError::Overflow("GGUF code bytes overflow u64"))
                })?,
                false,
            ),
            StagedValues::Dense16(tensor) => {
                if tensor.storage_dtype() != target.upload {
                    return Err(decode_error(ExecutorError::InvalidLayout(
                        "GGUF native upload dtype differs from source",
                    )));
                }
                let raw = tensor
                    .bytes(self.bytes.for_origin(tensor.origin).map_err(decode_error)?)
                    .map_err(decode_error)?;
                let bytes = u64::try_from(raw.len()).map_err(|_| {
                    upload_error(ExecutorError::Overflow("GGUF native bytes overflow u64"))
                })?;
                (tensor.storage_dtype(), bytes, true)
            }
        };
        let map_error: fn(ExecutorError) -> LoaderError = if native {
            native_upload_error
        } else {
            upload_error
        };
        let chunk_bytes = u64::try_from(WEIGHT_CHUNK_BYTES)
            .map_err(|_| upload_error(ExecutorError::Overflow("GGUF chunk bytes overflow u64")))?;
        if bytes >= chunk_bytes
            && let Some(upload) = backend
                .begin_weight_upload(target.operator, dtype.as_dtype())
                .map_err(map_error)?
        {
            self.pending_upload = Some(PendingUpload {
                upload,
                dtype,
                values,
                offset: 0,
                target,
            });
            return Ok(());
        }
        let buffer = match values {
            StagedValues::F32(values) => {
                backend.upload_f32_classified(target.operator, &values, AllocationClass::Weight)
            }
            StagedValues::U8(codes) => {
                backend.upload_u8_classified(target.operator, &codes, AllocationClass::Weight)
            }
            StagedValues::Dense16(tensor) => {
                let raw = tensor
                    .bytes(self.bytes.for_origin(tensor.origin).map_err(decode_error)?)
                    .map_err(decode_error)?;
                backend.upload_dense_weight(target.operator, dtype.as_dtype(), raw)
            }
        }
        .map_err(map_error)?;
        target
            .stage::<B>(buffer, dtype, publication)
            .map_err(upload_error)?;
        Ok(())
    }

    fn poll_pending_upload(
        &mut self,
        publication: &mut Publication<B::Fence, B::Buffer>,
    ) -> std::result::Result<(), LoaderError> {
        let missing = || upload_error(ExecutorError::BackendFailure("GGUF pending upload missing"));
        let pending = self.pending_upload.as_mut().ok_or_else(missing)?;
        let map_error: fn(ExecutorError) -> LoaderError =
            if matches!(&pending.values, StagedValues::Dense16(_)) {
                native_upload_error
            } else {
                upload_error
            };
        if pending.offset == pending.values.len() {
            match pending.upload.finish() {
                CompletionPoll::Pending => return Ok(()),
                CompletionPoll::Ready(Err(cause)) => return Err(map_error(cause)),
                CompletionPoll::Ready(Ok(buffer)) => {
                    let completed = self.pending_upload.take().ok_or_else(missing)?;
                    completed
                        .target
                        .stage::<B>(buffer, completed.dtype, publication)
                        .map_err(upload_error)?;
                    return Ok(());
                }
            }
        }
        let offset = pending.offset;
        let (piece, take) = pending
            .values
            .piece(&self.bytes, offset)
            .map_err(upload_error)?
            .ok_or_else(|| {
                upload_error(ExecutorError::BackendFailure("GGUF staged piece missing"))
            })?;
        match pending.upload.stage(piece) {
            CompletionPoll::Pending => Ok(()),
            CompletionPoll::Ready(Ok(())) => {
                pending.offset = offset.checked_add(take).ok_or_else(|| {
                    upload_error(ExecutorError::Overflow(
                        "GGUF staged offset overflows usize",
                    ))
                })?;
                Ok(())
            }
            CompletionPoll::Ready(Err(cause)) => Err(map_error(cause)),
        }
    }

    fn step(
        &mut self,
        backend: &mut B,
        publication: &mut Publication<B::Fence, B::Buffer>,
    ) -> std::result::Result<bool, LoaderError> {
        let decode_error = |cause| LoaderError {
            stage: LoaderStage::TensorDecode,
            cause,
        };
        let hash_done = self.advance_hash();
        match self.head.take() {
            Some(Head::Requested(request)) => {
                self.head = request
                    .bind(backend, publication)
                    .map_err(decode_error)?
                    .map(Head::Admitted);
            }
            Some(Head::Preparing(mut preparation)) => {
                if let Some(next) = preparation
                    .step(backend, publication)
                    .map_err(upload_error)?
                {
                    *preparation = next;
                    self.head = Some(Head::Preparing(preparation));
                }
                return Ok(false);
            }
            other => self.head = other,
        }
        if self.pending_upload.is_some() {
            self.poll_pending_upload(publication)?;
            return Ok(false);
        }
        let (target, values) = if let Some((target, values)) = self.pending_scales.take() {
            (target, StagedValues::F32(values))
        } else if let Some(Upload {
            tensor,
            target,
            scales,
        }) = self.uploads.next()
        {
            if let Some(scales_target) = scales {
                let source = self.bytes.for_origin(tensor.origin).map_err(decode_error)?;
                let (codes, values) =
                    repack(tensor.bytes(source).map_err(decode_error)?).map_err(decode_error)?;
                if let Some(Head::Admitted(pair)) = &self.head
                    && pair.codes == target.index
                {
                    if pair.scales != scales_target.index {
                        return Err(decode_error(ExecutorError::InvalidLayout(
                            "GGUF vocabulary pair mismatch",
                        )));
                    }
                    let encoding =
                        crate::bitplane::scale_encoding(&values).map_err(decode_error)?;
                    let preparation = pair
                        .prepare(
                            minifield_engine_api::AssetBytes::new(codes),
                            values,
                            encoding,
                            self.staging_budget,
                        )
                        .map_err(decode_error)?;
                    self.head = Some(Head::Preparing(Box::new(preparation)));
                    return Ok(false);
                }
                self.upload_values(backend, publication, target, StagedValues::U8(codes))?;
                self.pending_scales = Some((scales_target, values));
                return Ok(false);
            }
            if matches!(target.upload, StorageDType::F16 | StorageDType::BF16) {
                (target, StagedValues::Dense16(tensor))
            } else {
                let source = self.bytes.for_origin(tensor.origin).map_err(decode_error)?;
                (
                    target,
                    StagedValues::F32(decode(tensor, source).map_err(decode_error)?),
                )
            }
        } else {
            return Ok(hash_done);
        };
        self.upload_values(backend, publication, target, values)?;
        Ok(false)
    }
}

/// A lease-bound upload transaction. No weights are observable before the final fence.
pub struct GgufLoadTask<B: InferenceOps> {
    publication: Publication<B::Fence, B::Buffer>,
    source: Option<Source<B>>,
    abort: Option<UploadAbort<B::Buffer>>,
    config_hash: [u8; 32],
    asset_hash: [u8; 32],
}

impl<B: InferenceOps> GgufLoadTask<B> {
    pub fn begin(
        gguf: Gguf,
        bytes: Rc<[u8]>,
        plan: WeightPlan,
        options: GgufOptions,
    ) -> Result<Self> {
        if bytes.len() as u64 != gguf.asset_len {
            return Err(ExecutorError::InvalidArgument(
                "GGUF asset size differs from index",
            ));
        }
        let mut digest = Sha256::new();
        digest.update(&bytes[..gguf.data_base]);
        let index_hash = index_digest(digest.clone(), &gguf.frequencies, &bytes)?;
        if Some(index_hash) != gguf.index_hash {
            return Err(ExecutorError::InvalidArgument(
                "GGUF asset differs from indexed metadata",
            ));
        }
        let config_hash = if gguf.frequencies.is_empty() {
            index_hash
        } else {
            digest.clone().finalize().into()
        };
        Self::start(
            gguf.asset_len,
            gguf,
            SourceBytes::Shared(bytes),
            plan,
            options,
            digest,
            config_hash,
            &|_, _| false,
        )
    }

    /// The owner never releases or replaces either buffer between indexing and
    /// publication. Only the combined, validated inventory goes to the planner.
    pub(crate) fn begin_owned<P>(
        bytes: Vec<u8>,
        companion: Option<Vec<u8>>,
        config: Option<&Vec<u8>>,
        limits: LoaderLimits,
        options: GgufOptions,
        backend: &B,
        plan: impl FnOnce(&mut Gguf) -> Result<(P, WeightPlan)>,
    ) -> Result<(Self, P)> {
        limits.validate()?;
        // Only initialized bytes belong to the asset and its digest. Moving a
        // truncated Vec into the reader still retains the entire allocation.
        let (stored, retained) = std::iter::once(&bytes)
            .chain(companion.as_ref())
            .chain(config)
            .try_fold((0_u64, 0_u64), |(stored, retained), input| {
                Some((
                    stored.checked_add(input.len() as u64)?,
                    retained.checked_add(input.capacity() as u64)?,
                ))
            })
            .ok_or(ExecutorError::Overflow("GGUF bundle byte count"))?;
        if stored > limits.max_asset_bytes {
            return Err(ExecutorError::ResourceLimit(
                "GGUF bundle exceeds asset limit",
            ));
        }
        let mut budget = limits.max_retained_host_bytes.checked_sub(retained).ok_or(
            ExecutorError::ResourceLimit("GGUF sources exceed retained byte limit"),
        )?;
        let mut index = Gguf::index(&bytes, limits, &mut budget)?;
        let companion_header = if let Some(extra) = companion.as_deref() {
            // Debit both directories against one allowance before allocating
            // the second, including frequency vectors that won't be uploaded.
            let remaining = LoaderLimits {
                max_header_bytes: limits.max_header_bytes - index.data_base as u64,
                max_tensors: limits.max_tensors - index.tensors.len() - index.frequencies.len(),
                ..limits
            };
            let auxiliary = Gguf::index(extra, remaining, &mut budget)?;
            let header = &extra[..auxiliary.data_base];
            index.merge_companion(auxiliary)?;
            Some(header)
        } else {
            None
        };
        let primary_header = &bytes[..index.data_base];
        let (publication, plan) = plan(&mut index)?;
        let mut digest = Sha256::new();
        let config_hash = if let Some(header) = companion_header {
            let mut headers = Sha256::new();
            for part in [
                primary_header,
                header,
                config.map_or(&[][..], Vec::as_slice),
            ] {
                headers.update((part.len() as u64).to_le_bytes());
                headers.update(part);
            }
            headers.finalize().into()
        } else {
            digest.update(primary_header);
            digest.clone().finalize().into()
        };
        let sources = SourceBytes::Owned { bytes, companion };
        let task = Self::start(
            retained,
            index,
            sources,
            plan,
            options,
            digest,
            config_hash,
            &|dtype, shape| backend.supports_dense_weight(dtype.as_dtype(), shape),
        )?;
        Ok((task, publication))
    }

    #[allow(clippy::too_many_arguments)]
    fn start(
        retained: u64,
        gguf: Gguf,
        bytes: SourceBytes,
        plan: WeightPlan,
        options: GgufOptions,
        digest: Sha256,
        config_hash: [u8; 32],
        supports_native: &dyn Fn(StorageDType, Shape) -> bool,
    ) -> Result<Self> {
        let hashed = if bytes.parts().1.is_some() {
            0
        } else {
            gguf.data_base
        };
        let mut publication = Publication::new();
        let staging_budget = gguf.limits.max_retained_host_bytes.saturating_sub(retained);
        let uploads = gguf.prepare(plan, options, retained, &mut publication, supports_native)?;
        Ok(Self {
            publication,
            source: Some(Source {
                bytes,
                uploads: uploads.into_iter(),
                pending_scales: None,
                pending_upload: None,
                head: None,
                staging_budget,
                digest,
                hashed: [hashed, 0],
            }),
            abort: None,
            config_hash,
            asset_hash: [0; 32],
        })
    }

    pub(crate) fn select_head(&mut self, request: HeadRequest) -> Result<()> {
        let source = self
            .source
            .as_mut()
            .ok_or(ExecutorError::CompletionConsumed)?;
        source.head = Some(Head::Requested(request));
        Ok(())
    }

    pub fn cancel(&mut self) -> std::result::Result<(), LoaderError> {
        self.source = None;
        self.abort = None;
        self.publication.cancel()
    }

    pub fn poll_step(&mut self, backend: &mut B) -> LoaderPoll<TypedWeights<B::Buffer>> {
        if let Some(source) = &mut self.source {
            let step = self
                .publication
                .bind_backend(backend)
                .map_err(|cause| LoaderError {
                    stage: LoaderStage::Backend,
                    cause,
                })
                .and_then(|()| source.step(backend, &mut self.publication));
            match step {
                Ok(false) => return LoaderPoll::Pending,
                Err(error) => {
                    let pending = source.pending_upload.take();
                    self.source = None;
                    let Some(pending) = pending else {
                        return self.publication.fail(error);
                    };
                    self.abort = Some(UploadAbort::new(pending.upload, error));
                }
                Ok(true) => {
                    self.asset_hash = std::mem::take(&mut source.digest).finalize().into();
                    self.source = None;
                }
            }
        }
        // Drain the original transaction, not the backend supplied on a later poll.
        if let Some(abort) = &mut self.abort {
            let Some(error) = abort.poll() else {
                return LoaderPoll::Pending;
            };
            self.abort = None;
            return self.publication.fail(error);
        }
        self.publication
            .poll_step(backend, self.config_hash, self.asset_hash)
    }
}
