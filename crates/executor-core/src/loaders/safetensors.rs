//! Bounded, portable `SafeTensors` ingestion and completion-driven typed weight publication.
//!
//! This module owns format parsing and model inventory policy only. It has no filesystem,
//! networking, tokenizer, model-forward, or device-specific code.

use std::collections::{BTreeMap, HashMap};

use minifield_engine_api::{
    AllocationClass, AssetBytes, AssetManifest, AssetProvider, ByteRange, CompletionPoll,
    ExecutorError, InferenceCompletion, InferenceOps, Result, Shape, TensorRecord,
    WEIGHT_CHUNK_BYTES, WeightPiece, WeightUpload,
};
use sha2::{Digest, Sha256};

use super::bitplane::{HeadRequest, Pair, Preparation};
use super::{
    LoadedTensor, LoaderError, LoaderLimits, LoaderPoll, LoaderResourceReport, LoaderStage,
    StorageDType, TypedWeights, UploadAbort, WeightLayout, WeightPlan, publication::Publication,
    upload_error_stage,
};
use crate::WeightFormat;

mod header;
pub(crate) mod ranged;
pub(crate) mod stream;

pub use header::parse_safetensors_header;
pub use ranged::RangedWeightLoadTask;

impl StorageDType {
    fn parse(text: &str) -> Result<Self> {
        match text {
            "F32" => Ok(Self::F32),
            "BF16" => Ok(Self::BF16),
            "F16" => Ok(Self::F16),
            "U8" => Ok(Self::U8),
            "F64" => Err(ExecutorError::Unsupported(
                "F64 safetensors storage is unsupported by the F32 loader",
            )),
            _ => Err(ExecutorError::InvalidDType(
                "unknown or unsupported safetensors storage dtype",
            )),
        }
    }
}

/// Lower-level request for a caller-supplied inventory. Sequence and pointer
/// clients should use their typed constructors to derive this from checked geometry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LoadRequest {
    pub config_name: String,
    pub config_bytes: Vec<u8>,
    pub expected_config_sha256: [u8; 32],
    pub declared_asset_bytes: u64,
    pub expected_asset_sha256: [u8; 32],
    pub plan: WeightPlan,
    pub limits: LoaderLimits,
}

/// One physical tensor parsed from a `SafeTensors` header. Ranges are absolute asset ranges.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParsedTensor {
    pub name: String,
    pub storage_dtype: StorageDType,
    pub source_shape: Shape,
    pub bytes: ByteRange,
}

impl ParsedTensor {
    pub(crate) fn uploaded_byte_len(&self, upload: StorageDType) -> Result<u64> {
        self.source_shape
            .element_count()?
            .checked_mul(upload.byte_width())
            .ok_or(ExecutorError::Overflow("decoded bytes overflow u64"))
    }
}

/// A checked `SafeTensors` container header and exact physical payload inventory.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParsedAsset {
    pub header_bytes: u64,
    pub payload_start: u64,
    pub asset_bytes: u64,
    pub metadata: BTreeMap<String, String>,
    pub tensors: Vec<ParsedTensor>,
}

/// Bounded discovery shared by standalone requests and composite bundle admission.
pub(crate) struct StoredRepresentation {
    pub(crate) header: CheckedHeader,
    pub(crate) format: WeightFormat,
    pub(crate) quantization: HashMap<String, WeightFormat>,
    pub(crate) dense_dtypes: HashMap<String, StorageDType>,
}

pub(crate) fn inspect(
    config_bytes: usize,
    asset: &[u8],
    limits: LoaderLimits,
) -> Result<StoredRepresentation> {
    let mut header = CheckedHeader::from_asset(asset, config_bytes, limits)?;
    let (format, quantization, dense_dtypes) = representation(&mut header.parsed)?;
    Ok(StoredRepresentation {
        header,
        format,
        quantization,
        dense_dtypes,
    })
}

/// Admit an already-read `SafeTensors` header against the exact declared asset extent.
/// The caller hashes the prefix and header once during its single ordered traversal.
pub(crate) fn inspect_stream(
    config_bytes: usize,
    header: &[u8],
    declared_asset_bytes: u64,
    limits: LoaderLimits,
) -> Result<StoredRepresentation> {
    let header_bytes = u64::try_from(header.len())
        .map_err(|_| ExecutorError::Overflow("header length exceeds u64"))?;
    let mut header = CheckedHeader::from_header(
        header,
        header_bytes,
        declared_asset_bytes,
        config_bytes,
        limits,
    )?;
    let (format, quantization, dense_dtypes) = representation(&mut header.parsed)?;
    Ok(StoredRepresentation {
        header,
        format,
        quantization,
        dense_dtypes,
    })
}

fn format_from_metadata(metadata: &BTreeMap<String, String>) -> Result<WeightFormat> {
    match metadata.get("format").map(String::as_str) {
        None | Some("pt") => Ok(WeightFormat::Dense),
        Some("minifield.ternary.v1") => Ok(WeightFormat::TernaryV1),
        Some("minifield.nf4.v1") => Ok(WeightFormat::Nf4V1),
        Some("minifield.int8.v1") => Ok(WeightFormat::Int8V1),
        Some("minifield.mixed.v1") => Ok(WeightFormat::MixedV1),
        Some(_) => Err(ExecutorError::Unsupported("unrecognized weight format")),
    }
}

type Inventory<'a> = HashMap<&'a str, (&'a ParsedTensor, bool)>;
type Representation = (
    WeightFormat,
    HashMap<String, WeightFormat>,
    HashMap<String, StorageDType>,
);

fn quantization_parts(
    metadata: &BTreeMap<String, String>,
    inventory: Option<&Inventory<'_>>,
) -> Result<(HashMap<String, WeightFormat>, HashMap<String, StorageDType>)> {
    let Some(encoded) = metadata.get("tensor_quantization") else {
        return Ok((HashMap::new(), HashMap::new()));
    };
    let entries = header::parse_string_map(encoded)?;
    let mut overrides = HashMap::with_capacity(entries.len());
    let mut dense_dtypes = HashMap::new();
    for (mut name, level) in entries {
        if name.is_empty() {
            return Err(ExecutorError::InvalidArgument(
                "tensor_quantization contains an empty tensor name",
            ));
        }
        canonicalize(&mut name);
        let format = match level.as_str() {
            "ternary-v1" => WeightFormat::TernaryV1,
            "nf4-v1" => WeightFormat::Nf4V1,
            "int8-v1" => WeightFormat::Int8V1,
            "dense" => WeightFormat::Dense,
            "bf16" | "f16" | "f32" => {
                let expected = match level.as_str() {
                    "bf16" => StorageDType::BF16,
                    "f16" => StorageDType::F16,
                    _ => StorageDType::F32,
                };
                if let Some(inventory) = inventory {
                    let (tensor, _) = inventory
                        .get(name.as_str())
                        .ok_or(ExecutorError::MissingRequiredTensor)?;
                    if tensor.storage_dtype != expected {
                        return Err(ExecutorError::InvalidDType(
                            "dense quantization declaration differs from stored dtype",
                        ));
                    }
                }
                dense_dtypes.insert(name.clone(), expected);
                WeightFormat::Dense
            }
            _ => {
                return Err(ExecutorError::InvalidArgument(
                    "tensor_quantization requires a known packed scheme or dense dtype",
                ));
            }
        };
        if overrides.insert(name, format).is_some() {
            return Err(ExecutorError::DuplicateName);
        }
    }
    Ok((overrides, dense_dtypes))
}

fn quantization(
    metadata: &BTreeMap<String, String>,
    inventory: Option<&Inventory<'_>>,
) -> Result<HashMap<String, WeightFormat>> {
    Ok(quantization_parts(metadata, inventory)?.0)
}

/// Normalize only recognized sequence weight spellings. Offsets and the header
/// digest always refer to the original, unmodified asset.
fn canonicalize(name: &mut String) -> bool {
    let base = stream_base(name);
    let Some(root) = base.strip_suffix("model.norm.weight") else {
        for (alias, canonical) in [
            ("self_attn.o_proj.weight", "self_attn.out_proj.weight"),
            ("self_attn.q_norm.weight", "self_attn.q_layernorm.weight"),
            ("self_attn.k_norm.weight", "self_attn.k_layernorm.weight"),
            ("post_attention_norm.weight", "post_operator_norm.weight"),
            ("post_ffw_norm.weight", "post_ffn_norm.weight"),
        ] {
            if let Some(prefix) = base.strip_suffix(alias)
                && let Some((_, index)) = prefix
                    .strip_suffix('.')
                    .and_then(|layer| layer.rsplit_once("model.layers."))
                && !index.is_empty()
                && index.bytes().all(|byte| byte.is_ascii_digit())
            {
                name.replace_range(prefix.len()..base.len(), canonical);
                return true;
            }
        }
        return false;
    };
    if root.is_empty() || root.ends_with('.') {
        name.replace_range(root.len()..base.len(), "model.embedding_norm.weight");
        return true;
    }
    false
}

fn stream_base(name: &str) -> &str {
    name.strip_suffix(".codes")
        .or_else(|| name.strip_suffix(".scales"))
        .unwrap_or(name)
}

fn representation(parsed: &mut ParsedAsset) -> Result<Representation> {
    let format = format_from_metadata(&parsed.metadata)?;
    if format != WeightFormat::Dense
        && (parsed
            .metadata
            .get("group_size")
            .is_some_and(|size| size != "128")
            || parsed
                .metadata
                .get("code_order")
                .is_some_and(|order| order != "little-endian-byte-sequential"))
    {
        return Err(ExecutorError::InvalidLayout(
            "packed storage requires canonical byte order and group size 128",
        ));
    }
    if format == WeightFormat::MixedV1 && !parsed.metadata.contains_key("tensor_quantization") {
        return Err(ExecutorError::InvalidArgument(
            "mixed format requires tensor_quantization",
        ));
    }
    let (overrides, dense_dtypes) = validate_inventory(parsed, Some(format))?;
    Ok((format, overrides, dense_dtypes))
}

/// Both streams must use the same physical spelling before binding canonical names.
/// With no header format, an explicit typed plan supplies the encoding and shapes.
fn validate_inventory(
    parsed: &mut ParsedAsset,
    format: Option<WeightFormat>,
) -> Result<(HashMap<String, WeightFormat>, HashMap<String, StorageDType>)> {
    let mut inventory = HashMap::with_capacity(parsed.tensors.len());
    for tensor in &mut parsed.tensors {
        let alias = canonicalize(&mut tensor.name);
        if inventory
            .insert(tensor.name.as_str(), (&*tensor, alias))
            .is_some()
        {
            return Err(ExecutorError::DuplicateName);
        }
    }
    let (overrides, dense_dtypes) = quantization_parts(&parsed.metadata, Some(&inventory))?;
    if format == Some(WeightFormat::Dense) && overrides.values().any(|level| level.is_packed()) {
        return Err(ExecutorError::InvalidLayout(
            "packed declarations require a packed or mixed format",
        ));
    }
    let mut matched = 0;
    for (&name, &(tensor, alias)) in &inventory {
        if let Some(base) = name.strip_suffix(".scales") {
            if !inventory.contains_key(format!("{base}.codes").as_str()) {
                return Err(ExecutorError::MissingRequiredTensor);
            }
        } else if let Some(base) = name.strip_suffix(".codes") {
            let &(scales, scale_alias) = inventory
                .get(format!("{base}.scales").as_str())
                .ok_or(ExecutorError::MissingRequiredTensor)?;
            if alias != scale_alias || inventory.contains_key(base) {
                return Err(ExecutorError::DuplicateName);
            }
            let Some(format) = format else {
                continue;
            };
            let scheme = overrides.get(base).copied();
            matched += usize::from(scheme.is_some());
            validate_pair(tensor, scales, scheme.unwrap_or(format))?;
        } else if let Some(&declared) = overrides.get(name) {
            if declared != WeightFormat::Dense {
                return Err(ExecutorError::InvalidLayout(
                    "declared packed weight is stored as a dense tensor",
                ));
            }
            matched += 1;
        }
    }
    if matched != overrides.len() {
        return Err(ExecutorError::UnexpectedTensor);
    }
    Ok((overrides, dense_dtypes))
}

fn validate_pair(tensor: &ParsedTensor, scales: &ParsedTensor, scheme: WeightFormat) -> Result<()> {
    let (layout, group_bytes) = WeightLayout::for_codes(scheme)?;
    layout.output_shape(tensor.source_shape)?;
    if tensor.storage_dtype != StorageDType::U8
        || scales.storage_dtype != StorageDType::F16
        || scales.source_shape
            != Shape::new(&[
                tensor.source_shape.dim(0)?,
                tensor.source_shape.dim(1)? / group_bytes,
            ])?
    {
        return Err(ExecutorError::InvalidLayout(
            "packed code and scale tensors disagree with declared encoding",
        ));
    }
    Ok(())
}

/// Diagnostic marker lookup. Production discovery always uses caller-bounded `inspect`.
pub fn detect_weight_format(asset: &[u8]) -> Result<WeightFormat> {
    format_from_metadata(&sniff_metadata(asset)?)
}

/// Read string-encoded per-tensor storage declarations for diagnostics.
pub fn parse_tensor_quantization(asset: &[u8]) -> Result<HashMap<String, WeightFormat>> {
    quantization(&sniff_metadata(asset)?, None)
}

fn sniff_metadata(asset: &[u8]) -> Result<BTreeMap<String, String>> {
    const MAX_SNIFF_HEADER_BYTES: usize = 8 << 20;
    let (prefix, rest) = asset
        .split_first_chunk::<8>()
        .ok_or(ExecutorError::InvalidArgument(
            "asset is shorter than a safetensors prefix",
        ))?;
    let length = usize::try_from(u64::from_le_bytes(*prefix))
        .map_err(|_| ExecutorError::Overflow("header length exceeds usize"))?;
    if length > MAX_SNIFF_HEADER_BYTES {
        return Err(ExecutorError::ResourceLimit(
            "safetensors header exceeds sniff limit",
        ));
    }
    header::parse_metadata(rest.get(..length).ok_or(ExecutorError::OutOfBounds(
        "header extends beyond asset bytes",
    ))?)
}

/// A private parser result bound to the exact header bytes admitted for a request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CheckedHeader {
    pub(crate) parsed: ParsedAsset,
    digest: [u8; 32],
}

fn check_asset_bytes(asset_bytes: u64, limits: LoaderLimits) -> Result<()> {
    if asset_bytes > limits.max_asset_bytes {
        return Err(ExecutorError::ResourceLimit(
            "asset exceeds configured byte limit",
        ));
    }
    Ok(())
}

fn check_prefix_extent(asset_bytes: u64) -> Result<()> {
    if asset_bytes < 8 {
        return Err(ExecutorError::OutOfBounds(
            "asset is shorter than a safetensors prefix",
        ));
    }
    Ok(())
}

fn check_header_retained(config_size: u64, record_size: u64, limits: LoaderLimits) -> Result<()> {
    let retained = config_size
        .checked_add(record_size)
        .ok_or(ExecutorError::Overflow(
            "config and header retained bytes overflow u64",
        ))?;
    if retained > limits.max_retained_host_bytes {
        return Err(ExecutorError::ResourceLimit(
            "config and header exceed retained host byte limit",
        ));
    }
    Ok(())
}

fn prefix_payload_start(prefix: &[u8], asset_bytes: u64, limits: LoaderLimits) -> Result<u64> {
    let header_bytes = u64::from_le_bytes(
        prefix
            .try_into()
            .map_err(|_| ExecutorError::InvalidArgument("safetensors prefix is unreadable"))?,
    );
    header::payload_start(header_bytes, asset_bytes, limits)
}

impl CheckedHeader {
    fn from_parts(
        header: &[u8],
        payload_start: u64,
        asset_bytes: u64,
        limits: LoaderLimits,
    ) -> Result<Self> {
        let parsed = header::parse_inventory(header, payload_start, asset_bytes, limits)?;
        let mut hash = Sha256::new();
        hash.update(parsed.header_bytes.to_le_bytes());
        hash.update(header);
        Ok(Self::with_digest(parsed, &hash))
    }

    fn with_digest(parsed: ParsedAsset, prefix_and_header: &Sha256) -> Self {
        Self {
            parsed,
            digest: prefix_and_header.clone().finalize().into(),
        }
    }

    fn from_header(
        header: &[u8],
        header_bytes: u64,
        declared_asset_bytes: u64,
        config_bytes: usize,
        limits: LoaderLimits,
    ) -> Result<Self> {
        let config_size = limits.config_size(config_bytes)?;
        check_asset_bytes(declared_asset_bytes, limits)?;
        let payload_start = header::payload_start(header_bytes, declared_asset_bytes, limits)?;
        check_header_retained(config_size, header_bytes.max(8), limits)?;
        Self::from_parts(header, payload_start, declared_asset_bytes, limits)
    }

    fn from_asset(asset: &[u8], config_bytes: usize, limits: LoaderLimits) -> Result<Self> {
        let config_size = limits.config_size(config_bytes)?;
        let declared = u64::try_from(asset.len())
            .map_err(|_| ExecutorError::Overflow("asset length exceeds u64"))?;
        check_asset_bytes(declared, limits)?;
        check_prefix_extent(declared)?;
        let payload_start = prefix_payload_start(&asset[..8], declared, limits)?;
        check_header_retained(config_size, (payload_start - 8).max(8), limits)?;
        let end = usize::try_from(payload_start)
            .map_err(|_| ExecutorError::Overflow("header end exceeds usize"))?;
        Self::from_parts(&asset[8..end], payload_start, declared, limits)
    }

    fn verify(self, prefix_and_header: &Sha256) -> Result<ParsedAsset> {
        if prefix_and_header.clone().finalize().as_slice() != self.digest {
            return Err(ExecutorError::InvalidArgument(
                "asset header differs from discovered representation",
            ));
        }
        Ok(self.parsed)
    }
}

impl ParsedAsset {
    fn bindings(
        &self,
        plan: &WeightPlan,
        limits: LoaderLimits,
    ) -> Result<Vec<minifield_engine_api::TensorBinding>> {
        minifield_engine_api::validate_asset_manifest(
            &self.as_manifest(&plan.config_name),
            &plan.config_name,
            &plan.manifest_requirements(),
            minifield_engine_api::AssetLimits {
                max_asset_bytes: limits.max_asset_bytes,
                max_tensor_bytes: limits.max_source_tensor_bytes,
                max_tensors: limits.max_tensors,
            },
        )
    }

    fn sorted_tensor_indexes(&self) -> Vec<usize> {
        let mut indexes: Vec<usize> = (0..self.tensors.len()).collect();
        indexes.sort_unstable_by_key(|index| {
            let range = self.tensors[*index].bytes;
            // At equal starts, ordering by length is ordering by end.
            (range.offset, range.len)
        });
        indexes
    }

    pub(crate) fn as_manifest(&self, config_name: &str) -> AssetManifest {
        AssetManifest {
            config_name: config_name.to_owned(),
            asset_bytes: self.asset_bytes,
            tensors: self
                .tensors
                .iter()
                .map(|tensor| TensorRecord {
                    name: tensor.name.clone(),
                    dtype: tensor.storage_dtype.as_dtype(),
                    shape: tensor.source_shape,
                    bytes: tensor.bytes,
                })
                .collect(),
        }
    }
}

/// Decode one IEEE-754 half-precision value. Special encodings produce
/// non-finite f32 and are rejected by the caller's finite-value check.
pub(super) fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from(bits >> 10 & 0x1F);
    let mantissa = bits & 0x03FF;
    let value = if exponent == 0 {
        f32::from(mantissa) * 2f32.powi(-24)
    } else if exponent == 31 {
        f32::from_bits(0x7F80_0000 | (u32::from(mantissa) << 13))
    } else {
        f32::from_bits(((exponent + 112) << 23) | (u32::from(mantissa) << 13))
    };
    f32::from_bits(value.to_bits() | sign)
}

/// Decode retained slices and bounded transfer windows identically. Native
/// 16-bit uploads instead validate the original words before copying them.
fn decode_dense_values(dtype: StorageDType, bytes: &[u8]) -> Result<Vec<f32>> {
    fn finite_values<const WIDTH: usize>(
        bytes: &[u8],
        decode: impl Fn([u8; WIDTH]) -> f32,
    ) -> Result<Vec<f32>> {
        let (words, remainder) = bytes.as_chunks::<WIDTH>();
        if !remainder.is_empty() {
            return Err(ExecutorError::InvalidArgument(
                "dense tensor bytes differ from element width",
            ));
        }
        let mut values = Vec::new();
        values
            .try_reserve_exact(words.len())
            .map_err(|_| ExecutorError::ResourceLimit("decoded f32 allocation failed"))?;
        for &word in words {
            let value = decode(word);
            if !value.is_finite() {
                return Err(ExecutorError::InvalidLayout(
                    "decoded model tensor contains non-finite values",
                ));
            }
            values.push(value);
        }
        Ok(values)
    }

    match dtype {
        StorageDType::F32 => finite_values(bytes, |word| f32::from_bits(u32::from_le_bytes(word))),
        StorageDType::BF16 => finite_values(bytes, |word| {
            f32::from_bits(u32::from(u16::from_le_bytes(word)) << 16)
        }),
        StorageDType::F16 => finite_values(bytes, |word| f16_to_f32(u16::from_le_bytes(word))),
        StorageDType::U8 => Err(ExecutorError::InvalidDType(
            "u8 packed payloads upload byte-exact and never decode to f32",
        )),
    }
}

fn validate_codes(bytes: &[u8], layout: WeightLayout) -> Result<()> {
    if layout == WeightLayout::TernaryCodes
        && bytes.iter().any(|&byte| (byte & (byte >> 1)) & 0x55 != 0)
    {
        return Err(ExecutorError::InvalidArgument("ternary lane 3 is reserved"));
    }
    if layout == WeightLayout::SignedInt8Codes && bytes.contains(&128) {
        return Err(ExecutorError::InvalidArgument("INT8 -128 code is reserved"));
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Part {
    Prefix,
    Header { payload_start: u64 },
    Tensor(usize),
    TensorPiece { index: usize, offset: u64 },
}

impl Part {
    fn stage(self) -> LoaderStage {
        match self {
            Self::Prefix => LoaderStage::HeaderPrefix,
            Self::Header { .. } => LoaderStage::Header,
            Self::Tensor(_) | Self::TensorPiece { .. } => LoaderStage::TensorRead,
        }
    }
}

enum LoadPhase<Read, Buffer> {
    NeedPrefix,
    NeedHeader(u64),
    NeedTensor,
    Reading {
        part: Part,
        read: Read,
    },
    Staging,
    Aborting {
        upload: UploadAbort<Buffer>,
        read: Option<Read>,
    },
    Publishing(core::result::Result<[u8; 32], LoaderError>),
    Terminal,
}

struct LoadSpec {
    config_name: String,
    config_bytes: Vec<u8>,
    expected_config_sha256: [u8; 32],
    declared_asset_bytes: u64,
    plan: WeightPlan,
    limits: LoaderLimits,
}

#[derive(Clone, Copy)]
enum AssetIdentity {
    Expected([u8; 32]),
    Owned,
}

impl AssetIdentity {
    fn finish(self, hash: Sha256) -> Result<[u8; 32]> {
        let digest = hash.finalize().into();
        if matches!(self, Self::Expected(expected) if digest != expected) {
            return Err(ExecutorError::InvalidArgument(
                "asset content digest mismatch",
            ));
        }
        Ok(digest)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct StreamSeed<'a> {
    pub(crate) header: &'a [u8],
    pub(crate) provider_retained: u64,
}

struct StagedTensor<Buffer> {
    index: usize,
    source_dtype: StorageDType,
    upload_dtype: StorageDType,
    operator_shape: Shape,
    range: ByteRange,
    upload: Box<dyn WeightUpload<Buffer>>,
    pending: Option<PendingData>,
}

impl<Buffer> StagedTensor<Buffer> {
    fn native_dense16(&self) -> bool {
        matches!(self.upload_dtype, StorageDType::F16 | StorageDType::BF16)
    }
}

enum PendingData {
    F32 { values: Vec<f32>, source_len: u64 },
    U8 { bytes: AssetBytes, source_len: u64 },
    Dense16 { bytes: AssetBytes, source_len: u64 },
}

fn at(stage: LoaderStage) -> impl FnOnce(ExecutorError) -> LoaderError {
    move |cause| LoaderError { stage, cause }
}

fn native_upload_error(cause: ExecutorError) -> LoaderError {
    at(upload_error_stage(&cause))(cause)
}

fn load_spec(request: LoadRequest) -> (LoadSpec, AssetIdentity) {
    let identity = AssetIdentity::Expected(request.expected_asset_sha256);
    let spec = LoadSpec {
        config_name: request.config_name,
        config_bytes: request.config_bytes,
        expected_config_sha256: request.expected_config_sha256,
        declared_asset_bytes: request.declared_asset_bytes,
        plan: request.plan,
        limits: request.limits,
    };
    (spec, identity)
}

enum SafeHead {
    Requested(HeadRequest),
    Collect {
        pair: Pair,
        first: Option<AssetBytes>,
    },
    Preparing(Preparation),
}

/// A portable, poll-driven loader task. It owns staged weights until its final identity and fence
/// checks complete, so an error cannot expose a partially usable model.
pub struct WeightLoadTask<Read, Fence, Buffer> {
    // Release or retire uploads before a provider read can block while dropping.
    staged: Option<StagedTensor<Buffer>>,
    publication: Publication<Fence, Buffer>,
    phase: LoadPhase<Read, Buffer>,
    request: LoadSpec,
    identity: AssetIdentity,
    parsed: Option<ParsedAsset>,
    checked_header: Option<CheckedHeader>,
    sequence_inventory: bool,
    sorted_indexes: Vec<usize>,
    next_tensor: usize,
    hasher: Sha256,
    report: LoaderResourceReport,
    provider_retained: u64,
    head: Option<Box<SafeHead>>,
}

fn validate_request(
    request: &LoadSpec,
    checked_header: Option<&CheckedHeader>,
    identity: AssetIdentity,
) -> core::result::Result<u64, LoaderError> {
    let config_len = request
        .limits
        .config_size(request.config_bytes.len())
        .map_err(at(LoaderStage::Begin))?;
    request
        .plan
        .validate(request.limits)
        .map_err(at(LoaderStage::Begin))?;
    if request.config_name != request.plan.config_name {
        return Err(at(LoaderStage::Begin)(ExecutorError::InvalidArgument(
            "load request config name differs from weight plan",
        )));
    }
    if checked_header
        .is_some_and(|header| header.parsed.asset_bytes != request.declared_asset_bytes)
    {
        return Err(at(LoaderStage::Identity)(ExecutorError::InvalidArgument(
            "asset length differs from discovered representation",
        )));
    }
    check_asset_bytes(request.declared_asset_bytes, request.limits)
        .map_err(at(LoaderStage::Begin))?;
    if matches!(identity, AssetIdentity::Expected(_))
        && Sha256::digest(&request.config_bytes).as_slice() != request.expected_config_sha256
    {
        return Err(at(LoaderStage::Identity)(ExecutorError::InvalidArgument(
            "config content digest mismatch",
        )));
    }
    Ok(config_len)
}

impl<Read, Fence, Buffer> WeightLoadTask<Read, Fence, Buffer>
where
    Read: InferenceCompletion<Output = AssetBytes>,
    Fence: InferenceCompletion<Output = ()>,
{
    pub(crate) fn select_head(&mut self, request: Option<HeadRequest>) {
        self.head = request.map(|request| Box::new(SafeHead::Requested(request)));
    }

    pub fn begin(request: LoadRequest) -> core::result::Result<Self, LoaderError> {
        let (spec, identity) = load_spec(request);
        Self::begin_inner(spec, None, false, identity)
    }

    pub(crate) fn begin_checked(
        request: LoadRequest,
        checked_header: Option<CheckedHeader>,
    ) -> core::result::Result<Self, LoaderError> {
        let (spec, identity) = load_spec(request);
        Self::begin_inner(spec, checked_header, true, identity)
    }

    pub(crate) fn begin_owned(
        config_bytes: Vec<u8>,
        declared_asset_bytes: u64,
        plan: WeightPlan,
        limits: LoaderLimits,
        checked_header: Option<CheckedHeader>,
    ) -> core::result::Result<Self, LoaderError> {
        let config_name = plan.config_name.clone();
        let expected_config_sha256: [u8; 32] = Sha256::digest(&config_bytes).into();
        let spec = LoadSpec {
            config_name,
            config_bytes,
            expected_config_sha256,
            declared_asset_bytes,
            plan,
            limits,
        };
        Self::begin_inner(spec, checked_header, true, AssetIdentity::Owned)
    }

    pub(crate) fn begin_streamed<B: InferenceOps<Buffer = Buffer, Fence = Fence>>(
        config_bytes: Vec<u8>,
        declared_asset_bytes: u64,
        plan: WeightPlan,
        limits: LoaderLimits,
        checked_header: CheckedHeader,
        seed: StreamSeed<'_>,
        backend: &B,
    ) -> core::result::Result<Self, LoaderError> {
        let prefix = checked_header.parsed.header_bytes.to_le_bytes();
        let payload_start = checked_header.parsed.payload_start;
        let mut task = Self::begin_owned(
            config_bytes,
            declared_asset_bytes,
            plan,
            limits,
            Some(checked_header),
        )?;
        task.hasher.update(prefix);
        task.hasher.update(seed.header);
        task.accept_header(backend, seed.header, payload_start)
            .map_err(at(LoaderStage::Inventory))?;
        task.report.retained_source_bytes = seed.provider_retained;
        task.provider_retained = seed.provider_retained;
        Ok(task)
    }

    fn begin_inner(
        request: LoadSpec,
        checked_header: Option<CheckedHeader>,
        sequence_inventory: bool,
        identity: AssetIdentity,
    ) -> core::result::Result<Self, LoaderError> {
        let config_len = validate_request(&request, checked_header.as_ref(), identity)?;
        Ok(Self {
            request,
            identity,
            phase: LoadPhase::NeedPrefix,
            head: None,
            parsed: None,
            checked_header,
            sequence_inventory,
            publication: Publication::new(),
            sorted_indexes: Vec::new(),
            next_tensor: 0,
            staged: None,
            hasher: Sha256::new(),
            report: LoaderResourceReport {
                retained_config_bytes: config_len,
                ..LoaderResourceReport::default()
            },
            provider_retained: 0,
        })
    }

    #[must_use]
    pub const fn resource_report(&self) -> LoaderResourceReport {
        self.report
    }

    fn release_transient_host(&mut self) {
        self.head = None;
        self.checked_header = None;
        self.parsed = None;
        self.staged = None;
        self.request.config_bytes = Vec::new();
        self.request.plan.requirements = Vec::new();
        self.sorted_indexes = Vec::new();
        self.provider_retained = 0;
        self.report = LoaderResourceReport::default();
    }

    pub fn cancel(&mut self) -> core::result::Result<(), LoaderError> {
        let cancellation = self.publication.cancel();
        if !matches!(self.phase, LoadPhase::Publishing(_)) || cancellation.is_ok() {
            let phase = core::mem::replace(&mut self.phase, LoadPhase::Terminal);
            self.release_transient_host();
            let read = match phase {
                LoadPhase::Reading { read, .. } => Some(read),
                LoadPhase::Aborting { upload, read } => {
                    drop(upload);
                    read
                }
                _ => None,
            };
            if let Some(mut read) = read {
                read.cancel().map_err(|cause| LoaderError {
                    stage: LoaderStage::Cancelled,
                    cause,
                })?;
            }
        }
        cancellation
    }

    pub fn poll_step<P, Backend>(
        &mut self,
        provider: &mut P,
        backend: &mut Backend,
    ) -> LoaderPoll<TypedWeights<Buffer>>
    where
        P: AssetProvider<Read = Read>,
        Backend: InferenceOps<Buffer = Buffer, Fence = Fence>,
    {
        let result = match &mut self.phase {
            LoadPhase::Aborting { upload, .. } => match upload.poll() {
                None => LoaderPoll::Pending,
                Some(error) => self.publication.fail(error),
            },
            LoadPhase::Publishing(digest) => self.publication.poll_with_identity(
                backend,
                self.request.expected_config_sha256,
                digest.as_ref().copied(),
            ),
            LoadPhase::Terminal => {
                return LoaderPoll::Ready(Err(LoaderError {
                    stage: LoaderStage::FinalFence,
                    cause: ExecutorError::CompletionConsumed,
                }));
            }
            _ => {
                let step = self
                    .publication
                    .bind_backend(backend)
                    .map_err(|cause| LoaderError {
                        stage: LoaderStage::Backend,
                        cause,
                    })
                    .and_then(|()| self.step_inner(provider, backend));
                match step {
                    Ok(()) => LoaderPoll::Pending,
                    Err(error) => {
                        if let Some(staged) = self.staged.take() {
                            // Observe retirement before dropping a provider read, which
                            // may join a read-ahead worker on the host.
                            let read =
                                match core::mem::replace(&mut self.phase, LoadPhase::Terminal) {
                                    LoadPhase::Reading { read, .. }
                                        if self.report.pending_requested_bytes != 0 =>
                                    {
                                        Some(read)
                                    }
                                    _ => None,
                                };
                            self.phase = LoadPhase::Aborting {
                                upload: UploadAbort::new(staged.upload, error),
                                read,
                            };
                            self.head = None;
                            self.report.retained_source_bytes = self.provider_retained;
                            self.report.decoded_f32_bytes = 0;
                            return LoaderPoll::Pending;
                        }
                        self.publication.fail(error)
                    }
                }
            }
        };
        if matches!(result, LoaderPoll::Ready(_)) {
            self.phase = LoadPhase::Terminal;
            self.release_transient_host();
        }
        result
    }

    /// One provider request or completion per poll. Tensor order follows payload
    /// offsets for the streaming digest, independently of physical binding order.
    fn step_inner<P, B>(
        &mut self,
        provider: &mut P,
        backend: &mut B,
    ) -> core::result::Result<(), LoaderError>
    where
        P: AssetProvider<Read = Read>,
        B: InferenceOps<Buffer = Buffer, Fence = Fence>,
    {
        match &mut self.phase {
            LoadPhase::NeedPrefix => {
                check_prefix_extent(self.request.declared_asset_bytes)
                    .map_err(at(LoaderStage::HeaderPrefix))?;
                self.request_read(provider, Part::Prefix, ByteRange { offset: 0, len: 8 }, 0)?;
            }
            LoadPhase::NeedHeader(payload_start) => {
                let payload_start = *payload_start;
                let range = ByteRange {
                    offset: 8,
                    len: payload_start - 8,
                };
                self.request_read(provider, Part::Header { payload_start }, range, 0)?;
            }
            LoadPhase::NeedTensor => {
                if self.head.is_some() && self.advance_head(backend)? {
                    return Ok(());
                }
                if self.staged.is_some() {
                    self.request_staged_piece(provider)?;
                    return Ok(());
                }
                if let Some(&index) = self.sorted_indexes.get(self.next_tensor) {
                    let (range, uploaded) = {
                        let tensor = self
                            .parsed
                            .as_ref()
                            .and_then(|parsed| parsed.tensors.get(index))
                            .ok_or_else(|| {
                                at(LoaderStage::TensorRead)(ExecutorError::MissingRequiredTensor)
                            })?;
                        let uploaded = if matches!(self.head.as_deref(),Some(SafeHead::Collect {pair,..}) if index==pair.codes || index==pair.scales)
                        {
                            0
                        } else {
                            let upload = self
                                .publication
                                .upload_dtype(index)
                                .map_err(at(LoaderStage::TensorDecode))?;
                            tensor
                                .uploaded_byte_len(upload)
                                .map_err(at(LoaderStage::TensorDecode))?
                        };
                        (tensor.bytes, uploaded)
                    };
                    if uploaded >= WEIGHT_CHUNK_BYTES as u64
                        && self.begin_staged_tensor(backend, index)?
                    {
                        self.request_staged_piece(provider)?;
                        return Ok(());
                    }
                    self.request_read(provider, Part::Tensor(index), range, uploaded)?;
                } else {
                    let identity = self
                        .identity
                        .finish(core::mem::take(&mut self.hasher))
                        .map_err(at(LoaderStage::Identity));
                    self.phase = LoadPhase::Publishing(identity);
                    self.release_transient_host();
                }
            }
            LoadPhase::Reading { part, read } => {
                let part = *part;
                let CompletionPoll::Ready(result) = read.poll_step() else {
                    return Ok(());
                };
                let expected = core::mem::take(&mut self.report.pending_requested_bytes);
                let bytes = result.map_err(at(part.stage()))?;
                if bytes.len() as u64 != expected {
                    return Err(at(part.stage())(ExecutorError::InvalidArgument(
                        "asset completion length differs from requested range",
                    )));
                }
                self.hasher.update(bytes.as_slice());
                match part {
                    Part::Prefix => self
                        .accept_prefix(bytes.as_slice())
                        .map_err(at(LoaderStage::HeaderPrefix))?,
                    Part::Header { payload_start } => self
                        .accept_header(backend, bytes.as_slice(), payload_start)
                        .map_err(at(LoaderStage::Inventory))?,
                    Part::Tensor(index) => self.upload_tensor(backend, index, bytes)?,
                    Part::TensorPiece { index, offset } => {
                        self.accept_tensor_piece(index, offset, bytes)?;
                    }
                }
            }
            LoadPhase::Staging => self.stage_pending_piece()?,
            LoadPhase::Aborting { .. } | LoadPhase::Publishing(_) | LoadPhase::Terminal => {
                unreachable!("upload abort and publication are polled separately")
            }
        }
        Ok(())
    }

    fn begin_staged_tensor<B: InferenceOps<Buffer = Buffer>>(
        &mut self,
        backend: &mut B,
        index: usize,
    ) -> core::result::Result<bool, LoaderError> {
        let (source_dtype, source_shape, range) = {
            let tensor = self
                .parsed
                .as_ref()
                .and_then(|parsed| parsed.tensors.get(index))
                .ok_or_else(|| at(LoaderStage::TensorRead)(ExecutorError::MissingRequiredTensor))?;
            (tensor.storage_dtype, tensor.source_shape, tensor.bytes)
        };
        let layout = self.publication.layout(index);
        let upload_dtype = self
            .publication
            .upload_dtype(index)
            .map_err(at(LoaderStage::TensorDecode))?;
        let operator_shape = layout
            .output_shape(source_shape)
            .map_err(at(LoaderStage::TensorDecode))?;
        let native = matches!(upload_dtype, StorageDType::F16 | StorageDType::BF16);
        let Some(upload) = backend
            .begin_weight_upload(operator_shape, upload_dtype.as_dtype())
            .map_err(|cause| {
                if native {
                    native_upload_error(cause)
                } else {
                    at(LoaderStage::Upload)(cause)
                }
            })?
        else {
            return Ok(false);
        };
        self.staged = Some(StagedTensor {
            index,
            source_dtype,
            upload_dtype,
            operator_shape,
            range,
            upload,
            pending: None,
        });
        Ok(true)
    }

    fn request_staged_piece<P: AssetProvider<Read = Read>>(
        &mut self,
        provider: &mut P,
    ) -> core::result::Result<(), LoaderError> {
        let staged = self.staged.as_ref().ok_or_else(|| {
            at(LoaderStage::TensorRead)(ExecutorError::BackendFailure(
                "staged tensor state missing",
            ))
        })?;
        let ratio = staged.upload_dtype.byte_width() / staged.source_dtype.byte_width();
        let piece_source = u64::try_from(WEIGHT_CHUNK_BYTES).map_err(|_| {
            at(LoaderStage::TensorDecode)(ExecutorError::Overflow(
                "staged piece size overflows u64",
            ))
        })? / ratio;
        let piece_len = piece_source.min(staged.range.len);
        if piece_len == 0 {
            return Err(at(LoaderStage::TensorDecode)(ExecutorError::InvalidLayout(
                "staged tensor has no remaining bytes",
            )));
        }
        let decoded = piece_len.checked_mul(ratio).ok_or_else(|| {
            at(LoaderStage::TensorDecode)(ExecutorError::Overflow(
                "staged decoded piece overflows u64",
            ))
        })?;
        let range = ByteRange {
            offset: staged.range.offset,
            len: piece_len,
        };
        self.request_read(
            provider,
            Part::TensorPiece {
                index: staged.index,
                offset: staged.range.offset,
            },
            range,
            decoded,
        )
    }

    fn accept_tensor_piece(
        &mut self,
        index: usize,
        offset: u64,
        bytes: AssetBytes,
    ) -> core::result::Result<(), LoaderError> {
        let staged = self.staged.as_mut().ok_or_else(|| {
            at(LoaderStage::TensorRead)(ExecutorError::BackendFailure(
                "staged tensor state missing",
            ))
        })?;
        if staged.index != index || staged.range.offset != offset {
            return Err(at(LoaderStage::TensorRead)(ExecutorError::InvalidArgument(
                "staged tensor piece differs from expected order",
            )));
        }
        let source_len = u64::try_from(bytes.len()).map_err(|_| {
            at(LoaderStage::TensorDecode)(ExecutorError::Overflow(
                "staged source piece overflows u64",
            ))
        })?;
        let layout = self.publication.layout(index);
        let packed = staged.upload_dtype == StorageDType::U8;
        if packed {
            validate_codes(bytes.as_slice(), layout).map_err(at(LoaderStage::TensorDecode))?;
        }
        let pending = if packed || staged.native_dense16() {
            self.report.retained_source_bytes = self
                .report
                .retained_source_bytes
                .checked_add(source_len)
                .ok_or_else(|| {
                    at(LoaderStage::TensorDecode)(ExecutorError::Overflow(
                        "retained source bytes overflow u64",
                    ))
                })?;
            if packed {
                PendingData::U8 { bytes, source_len }
            } else {
                PendingData::Dense16 { bytes, source_len }
            }
        } else {
            let values = decode_dense_values(staged.source_dtype, bytes.as_slice())
                .map_err(at(LoaderStage::TensorDecode))?;
            let output_bytes = u64::try_from(values.len())
                .map_err(|_| {
                    at(LoaderStage::TensorDecode)(ExecutorError::Overflow(
                        "decoded value count overflows u64",
                    ))
                })?
                .checked_mul(4)
                .ok_or_else(|| {
                    at(LoaderStage::TensorDecode)(ExecutorError::Overflow(
                        "decoded bytes overflow u64",
                    ))
                })?;
            self.report.decoded_f32_bytes = output_bytes;
            PendingData::F32 { values, source_len }
        };
        staged.pending = Some(pending);
        self.phase = LoadPhase::Staging;
        Ok(())
    }

    fn stage_pending_piece(&mut self) -> core::result::Result<(), LoaderError> {
        let staged = self.staged.as_mut().ok_or_else(|| {
            at(LoaderStage::Upload)(ExecutorError::BackendFailure("staged tensor state missing"))
        })?;
        if let Some(piece) = staged.pending.take() {
            let (weight, source_len, native) = match &piece {
                PendingData::F32 { values, source_len } => {
                    (WeightPiece::F32(values), *source_len, false)
                }
                PendingData::U8 { bytes, source_len } => {
                    (WeightPiece::U8(bytes.as_slice()), *source_len, false)
                }
                PendingData::Dense16 { bytes, source_len } => (
                    WeightPiece::Dense16(bytes.as_slice(), staged.upload_dtype.as_dtype()),
                    *source_len,
                    true,
                ),
            };
            match staged.upload.stage(weight) {
                CompletionPoll::Pending => {
                    staged.pending = Some(piece);
                    return Ok(());
                }
                CompletionPoll::Ready(Err(cause)) => {
                    return Err(if native {
                        native_upload_error(cause)
                    } else {
                        at(LoaderStage::Upload)(cause)
                    });
                }
                CompletionPoll::Ready(Ok(())) => {
                    staged.range.offset =
                        staged.range.offset.checked_add(source_len).ok_or_else(|| {
                            at(LoaderStage::Upload)(ExecutorError::Overflow(
                                "staged tensor offset overflows u64",
                            ))
                        })?;
                    staged.range.len =
                        staged.range.len.checked_sub(source_len).ok_or_else(|| {
                            at(LoaderStage::Upload)(ExecutorError::BackendFailure(
                                "staged tensor range underflow",
                            ))
                        })?;
                    match &piece {
                        PendingData::F32 { .. } => self.report.decoded_f32_bytes = 0,
                        PendingData::U8 { .. } | PendingData::Dense16 { .. } => {
                            self.report.retained_source_bytes = self
                                .report
                                .retained_source_bytes
                                .checked_sub(source_len)
                                .ok_or_else(|| {
                                    at(LoaderStage::Upload)(ExecutorError::BackendFailure(
                                        "loader source accounting underflow",
                                    ))
                                })?;
                        }
                    }
                    if staged.range.len != 0 {
                        self.phase = LoadPhase::NeedTensor;
                        return Ok(());
                    }
                }
            }
        }
        self.finish_staged_tensor()
    }

    fn finish_staged_tensor(&mut self) -> core::result::Result<(), LoaderError> {
        let finished = self.staged.as_mut().ok_or_else(|| {
            at(LoaderStage::Upload)(ExecutorError::BackendFailure("staged tensor state missing"))
        })?;
        let native = finished.native_dense16();
        match finished.upload.finish() {
            CompletionPoll::Pending => Ok(()),
            CompletionPoll::Ready(Err(cause)) => Err(if native {
                native_upload_error(cause)
            } else {
                at(LoaderStage::Upload)(cause)
            }),
            CompletionPoll::Ready(Ok(buffer)) => {
                let staged = self.staged.take().ok_or_else(|| {
                    at(LoaderStage::Upload)(ExecutorError::BackendFailure(
                        "staged tensor state missing",
                    ))
                })?;
                let (name, source_shape) = {
                    let tensor = self
                        .parsed
                        .as_mut()
                        .and_then(|parsed| parsed.tensors.get_mut(staged.index))
                        .ok_or_else(|| {
                            at(LoaderStage::TensorRead)(ExecutorError::MissingRequiredTensor)
                        })?;
                    (core::mem::take(&mut tensor.name), tensor.source_shape)
                };
                self.publication
                    .stage(
                        staged.index,
                        LoadedTensor::new(
                            name,
                            staged.source_dtype,
                            source_shape,
                            staged.operator_shape,
                            staged.upload_dtype,
                            buffer,
                        ),
                    )
                    .map_err(at(LoaderStage::Upload))?;
                self.report.decoded_f32_bytes = 0;
                self.next_tensor += 1;
                self.phase = LoadPhase::NeedTensor;
                Ok(())
            }
        }
    }

    fn advance_head<B: InferenceOps<Buffer = Buffer, Fence = Fence>>(
        &mut self,
        backend: &mut B,
    ) -> core::result::Result<bool, LoaderError> {
        let Some(mut head) = self.head.take() else {
            return Ok(false);
        };
        let mut advanced = false;
        *head = match *head {
            SafeHead::Requested(request) => {
                let Some(pair) = request
                    .bind(backend, &self.publication)
                    .map_err(at(LoaderStage::Inventory))?
                else {
                    return Ok(false);
                };
                SafeHead::Collect { pair, first: None }
            }
            SafeHead::Preparing(preparation) => {
                let Some(next) = preparation
                    .step(backend, &mut self.publication)
                    .map_err(at(LoaderStage::Upload))?
                else {
                    self.report.retained_source_bytes = self.provider_retained;
                    self.report.decoded_f32_bytes = 0;
                    return Ok(true);
                };
                next.report(&mut self.report);
                self.report.retained_source_bytes = self
                    .report
                    .retained_source_bytes
                    .checked_add(self.provider_retained)
                    .ok_or_else(|| {
                        at(LoaderStage::Upload)(ExecutorError::Overflow(
                            "retained loader bytes overflow u64",
                        ))
                    })?;
                advanced = true;
                SafeHead::Preparing(next)
            }
            collecting @ SafeHead::Collect { .. } => collecting,
        };
        self.head = Some(head);
        Ok(advanced)
    }

    fn collect_head(&mut self, index: usize, bytes: AssetBytes) -> Result<()> {
        let Some(head) = self.head.as_deref_mut() else {
            return Err(ExecutorError::MissingRequiredTensor);
        };
        let SafeHead::Collect { pair, first } = head else {
            return Err(ExecutorError::MissingRequiredTensor);
        };
        let Some(previous) = first.take() else {
            self.report.retained_source_bytes = (bytes.len() as u64)
                .checked_add(self.provider_retained)
                .ok_or(ExecutorError::Overflow(
                    "retained loader bytes overflow u64",
                ))?;
            *first = Some(bytes);
            return Ok(());
        };
        let (codes, raw) = if index == pair.codes {
            (bytes, previous)
        } else {
            (previous, bytes)
        };
        let scales = &self
            .parsed
            .as_ref()
            .ok_or(ExecutorError::MissingRequiredTensor)?
            .tensors[pair.scales];
        let budget = self
            .request
            .limits
            .max_retained_host_bytes
            .checked_sub(self.report.retained_config_bytes)
            .and_then(|budget| budget.checked_sub(self.provider_retained))
            .ok_or(ExecutorError::ResourceLimit(
                "INT8 source and scale decode exceed host limit",
            ))?;
        let upload = self.publication.upload_dtype(pair.scales)?;
        let decoded = scales.uploaded_byte_len(upload)?;
        if (codes.len() as u64)
            .checked_add(raw.len() as u64)
            .and_then(|n| n.checked_add(decoded))
            .is_none_or(|n| n > budget)
        {
            return Err(ExecutorError::ResourceLimit(
                "INT8 source and scale decode exceed host limit",
            ));
        }
        let values = decode_dense_values(scales.storage_dtype, raw.as_slice())?;
        drop(raw);
        let preparation = pair.prepare(
            codes,
            values,
            minifield_engine_api::BitplaneScale::F16,
            budget,
        )?;
        preparation.report(&mut self.report);
        self.report.retained_source_bytes = self
            .report
            .retained_source_bytes
            .checked_add(self.provider_retained)
            .ok_or(ExecutorError::Overflow(
                "retained loader bytes overflow u64",
            ))?;
        *head = SafeHead::Preparing(preparation);
        Ok(())
    }

    fn request_read<P: AssetProvider<Read = Read>>(
        &mut self,
        provider: &mut P,
        part: Part,
        range: ByteRange,
        decoded: u64,
    ) -> core::result::Result<(), LoaderError> {
        let limits = self.request.limits;
        if matches!(part, Part::Prefix | Part::Header { .. }) {
            check_header_retained(self.report.retained_config_bytes, range.len, limits)
                .map_err(at(part.stage()))?;
        } else {
            let stage = LoaderStage::TensorDecode;
            let retained = self
                .report
                .retained_config_bytes
                .checked_add(self.report.retained_source_bytes)
                .and_then(|size| size.checked_add(range.len))
                .and_then(|size| size.checked_add(decoded))
                .ok_or_else(|| {
                    at(stage)(ExecutorError::Overflow(
                        "retained loader bytes overflow u64",
                    ))
                })?;
            if retained > limits.max_retained_host_bytes {
                return Err(at(stage)(ExecutorError::ResourceLimit(
                    "requested range and decoded staging exceed retained host byte limit",
                )));
            }
        }
        let read = provider.read_range(range).map_err(at(part.stage()))?;
        self.report.pending_requested_bytes = range.len;
        self.phase = LoadPhase::Reading { part, read };
        Ok(())
    }

    fn accept_prefix(&mut self, bytes: &[u8]) -> Result<()> {
        let payload_start = prefix_payload_start(
            bytes,
            self.request.declared_asset_bytes,
            self.request.limits,
        )?;
        self.phase = LoadPhase::NeedHeader(payload_start);
        Ok(())
    }

    fn accept_header<B: InferenceOps<Buffer = Buffer, Fence = Fence>>(
        &mut self,
        backend: &B,
        bytes: &[u8],
        payload_start: u64,
    ) -> Result<()> {
        self.report.retained_header_bytes = bytes.len() as u64;
        let limits = self.request.limits;
        let mut parsed = if let Some(header) = self.checked_header.take() {
            header.verify(&self.hasher)?
        } else {
            let mut parsed = header::parse_inventory(
                bytes,
                payload_start,
                self.request.declared_asset_bytes,
                limits,
            )?;
            if self.sequence_inventory {
                if parsed.metadata.contains_key("format")
                    || parsed.metadata.contains_key("tensor_quantization")
                {
                    let (_, overrides, _) = representation(&mut parsed)?;
                    self.request.plan.validate_quantization(&overrides)?;
                } else {
                    validate_inventory(&mut parsed, None)?;
                }
            }
            parsed
        };
        let bindings = parsed.bindings(&self.request.plan, limits)?;
        self.publication.prepare_with(
            &self.request.plan,
            bindings,
            parsed.tensors.len(),
            |dtype, shape| backend.supports_dense_weight(dtype.as_dtype(), shape),
        )?;
        self.request.plan.requirements = Vec::new();
        parsed.metadata.clear();
        self.sorted_indexes = parsed.sorted_tensor_indexes();
        self.parsed = Some(parsed);
        self.report.retained_header_bytes = 0;
        self.phase = LoadPhase::NeedTensor;
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn upload_tensor<B: InferenceOps<Buffer = Buffer>>(
        &mut self,
        backend: &mut B,
        index: usize,
        bytes: AssetBytes,
    ) -> core::result::Result<(), LoaderError> {
        if matches!(self.head.as_deref(),Some(SafeHead::Collect {pair,..}) if index==pair.codes || index==pair.scales)
        {
            self.collect_head(index, bytes)
                .map_err(at(LoaderStage::TensorDecode))?;
            self.next_tensor += 1;
            self.phase = LoadPhase::NeedTensor;
            return Ok(());
        }
        let bytes = bytes.as_slice();
        let tensor = self
            .parsed
            .as_mut()
            .and_then(|parsed| parsed.tensors.get_mut(index))
            .ok_or_else(|| at(LoaderStage::TensorRead)(ExecutorError::MissingRequiredTensor))?;
        let layout = self.publication.layout(index);
        let upload = self
            .publication
            .upload_dtype(index)
            .map_err(at(LoaderStage::TensorDecode))?;
        self.report.retained_source_bytes += tensor.bytes.len;
        let operator_shape = layout
            .output_shape(tensor.source_shape)
            .map_err(at(LoaderStage::TensorDecode))?;
        let buffer = match upload {
            StorageDType::U8 => {
                validate_codes(bytes, layout).map_err(at(LoaderStage::TensorDecode))?;
                backend
                    .upload_u8_classified(operator_shape, bytes, AllocationClass::Weight)
                    .map_err(at(LoaderStage::Upload))?
            }
            StorageDType::F16 | StorageDType::BF16 => backend
                .upload_dense_weight(operator_shape, upload.as_dtype(), bytes)
                .map_err(native_upload_error)?,
            StorageDType::F32 => {
                let values = decode_dense_values(tensor.storage_dtype, bytes)
                    .map_err(at(LoaderStage::TensorDecode))?;
                self.report.decoded_f32_bytes = tensor
                    .uploaded_byte_len(StorageDType::F32)
                    .map_err(at(LoaderStage::TensorDecode))?;
                backend
                    .upload_f32_classified(operator_shape, &values, AllocationClass::Weight)
                    .map_err(at(LoaderStage::Upload))?
            }
        };
        self.publication
            .stage(
                index,
                LoadedTensor::new(
                    core::mem::take(&mut tensor.name),
                    tensor.storage_dtype,
                    tensor.source_shape,
                    operator_shape,
                    upload,
                    buffer,
                ),
            )
            .map_err(at(LoaderStage::Upload))?;
        self.report.retained_source_bytes -= tensor.bytes.len;
        self.report.decoded_f32_bytes = 0;
        self.next_tensor += 1;
        self.phase = LoadPhase::NeedTensor;
        Ok(())
    }
}
