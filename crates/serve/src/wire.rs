//! MFRT framing. Only complete, bounded requests cross into the coordinator.

mod payload;
#[cfg(test)]
mod tests;

use minifield_engine_api::ResourceReport;
use minifield_executor_core::{
    KvPrecision, SequenceModelConfig,
    session::{GenerateParams, InputChunk, OutputChunk, OutputKind},
};
use serde::{Serialize, Serializer};
use std::{
    borrow::Cow,
    fmt,
    io::{self, Read, Write},
    path::PathBuf,
    str::FromStr,
};

const MAGIC: &[u8; 4] = b"MFRT";
const HEADER_LEN: usize = 28;
pub const MAX_PAYLOAD: usize = 16 * 1024 * 1024;
pub const MAX_TOKENS: u64 = 131_072;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum Version {
    V1 = 1,
    V2 = 2,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Device {
    Cpu,
    Cuda(u32),
    Metal,
    Wgpu,
}

impl FromStr for Device {
    type Err = Fault;

    fn from_str(value: &str) -> Result<Self, Fault> {
        match value {
            "cpu" => Ok(Self::Cpu),
            "metal" => Ok(Self::Metal),
            "wgpu" => Ok(Self::Wgpu),
            _ => value
                .strip_prefix("cuda:")
                .filter(|s| s.bytes().all(|b| b.is_ascii_digit()))
                .and_then(|ordinal| ordinal.parse().ok())
                .map(Self::Cuda)
                .ok_or(Fault::InvalidRequest),
        }
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => f.write_str("cpu"),
            Self::Cuda(ordinal) => write!(f, "cuda:{ordinal}"),
            Self::Metal => f.write_str("metal"),
            Self::Wgpu => f.write_str("wgpu"),
        }
    }
}

impl Serialize for Device {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Priority {
    Live,
    Speculative,
    Warmup,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Header {
    pub version: Version,
    pub op: u8,
    pub flags: u16,
    pub request_id: u64,
    pub session_id: u64,
    pub payload_len: u32,
}

#[derive(Debug)]
pub struct Request {
    pub header: Header,
    pub body: Op,
}

#[derive(Debug)]
pub struct LoadSource {
    pub path: PathBuf,
    pub companion: Option<PathBuf>,
    pub companion_config: Option<PathBuf>,
    // Only the asset reader knows whether even an explicit false is allowed.
    pub repack_int8: Option<bool>,
    pub kv_precision: Option<KvPrecision>,
    pub free_vram_reserve_bytes: Option<u64>,
    pub placement: Option<Placement>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Placement {
    pub continuation_device: Device,
    pub max_tokens: u64,
}

#[derive(Debug)]
pub enum Op {
    Load {
        model_id: String,
        source: LoadSource,
        device: Device,
    },
    Unload {
        model_id: String,
    },
    Inspect,
    Open {
        model_id: String,
        max_tokens: Option<u64>,
    },
    Prefill(InputChunk),
    Generate {
        params: GenerateParams,
        priority: Priority,
        credits: u32,
    },
    Snapshot,
    Restore {
        snapshot_id: u64,
    },
    Cancel {
        request_id: u64,
    },
    Close,
    Credit {
        grants: Vec<(u64, u32)>,
    },
    Fork {
        snapshot_id: Option<u64>,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Fault {
    UnsupportedVersion,
    InvalidRequest,
    ResourceLimit,
    NotFound,
    AlreadyExists,
    Busy,
    Unsupported,
    Cancelled,
    BackendFailure,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Rejection {
    pub header: Header,
    pub code: Fault,
    pub fatal: bool,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct ModelSummary<'a> {
    pub model_id: &'a str,
    pub device: Device,
    pub inputs: &'a [&'static str],
    pub outputs: &'a [&'static str],
    pub resident_bytes: u64,
    pub active_sessions: usize,
    pub max_tokens: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<u32>,
    #[serde(flatten)]
    pub placement: Option<ModelPlacement>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct ModelPlacement {
    pub continuation_device: Device,
    pub stages: [StageSummary; 2],
    #[serde(serialize_with = "digest")]
    pub config_sha256: [u8; 32],
    #[serde(serialize_with = "digest")]
    pub asset_sha256: [u8; 32],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct StageSummary {
    pub device: Device,
    pub start: usize,
    pub end: usize,
    pub weight_bytes: u64,
}

pub(crate) fn digest<S: Serializer>(bytes: &[u8; 32], serializer: S) -> Result<S::Ok, S::Error> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut text = [0; 64];
    for (pair, &byte) in text.chunks_exact_mut(2).zip(bytes) {
        pair[0] = HEX[usize::from(byte >> 4)];
        pair[1] = HEX[usize::from(byte & 15)];
    }
    serializer.serialize_str(str::from_utf8(&text).map_err(serde::ser::Error::custom)?)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AdapterType {
    #[cfg(any(feature = "wgpu", test))]
    DiscreteGpu,
    IntegratedGpu,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct Adapter {
    pub device_type: AdapterType,
    pub vendor: u32,
    pub device: u32,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct DeviceSummary {
    pub device: Device,
    pub resident_bytes: u64,
    pub peak_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter: Option<Adapter>,
    #[serde(flatten)]
    pub telemetry: Option<Telemetry>,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Telemetry {
    limit_bytes: u64,
    available: bool,
    resident_weight_bytes: u64,
    cache_bytes: u64,
    scratch_bytes: u64,
    staged_branch_bytes: u64,
    pending_operation_bytes: u64,
    pending_operations: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    dispatches: Option<u64>,
}

impl Telemetry {
    pub fn new(
        limit_bytes: u64,
        available: bool,
        report: ResourceReport,
        dispatches: Option<u64>,
    ) -> Self {
        Self {
            limit_bytes,
            available,
            resident_weight_bytes: report.resident_weight_bytes,
            cache_bytes: report.cache_bytes,
            scratch_bytes: report.scratch_bytes,
            staged_branch_bytes: report.staged_branch_bytes,
            pending_operation_bytes: report.pending_operation_bytes,
            pending_operations: report.pending_operations,
            dispatches,
        }
    }
}

impl DeviceSummary {
    /// Reserve the longest adapter label and full-width IDs even before first Load.
    pub fn maximum(device: Device) -> Self {
        Self {
            device,
            resident_bytes: u64::MAX,
            peak_bytes: u64::MAX,
            telemetry: Some(Telemetry {
                limit_bytes: u64::MAX,
                available: false,
                resident_weight_bytes: u64::MAX,
                cache_bytes: u64::MAX,
                scratch_bytes: u64::MAX,
                staged_branch_bytes: u64::MAX,
                pending_operation_bytes: u64::MAX,
                pending_operations: u32::MAX,
                dispatches: matches!(device, Device::Cuda(_)).then_some(u64::MAX),
            }),
            adapter: (device == Device::Wgpu).then_some(Adapter {
                device_type: AdapterType::IntegratedGpu,
                vendor: u32::MAX,
                device: u32::MAX,
            }),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct Inspection<'a> {
    pub models: &'a [ModelSummary<'a>],
    pub devices: &'a [DeviceSummary],
}

fn field<const N: usize>(bytes: &mut &[u8]) -> io::Result<[u8; N]> {
    let mut field = [0; N];
    bytes.read_exact(&mut field)?;
    Ok(field)
}

fn request_role(header: Header) -> Result<(), Fault> {
    if header.flags != 0 || header.request_id == 0 {
        return Err(Fault::InvalidRequest);
    }
    let session = match header.op {
        1..=4 | 9 | 11 => false,
        5..=8 | 10 | 12 => true,
        _ => return Err(Fault::Unsupported),
    };
    if session != (header.session_id != 0) {
        return Err(Fault::InvalidRequest);
    }
    Ok(())
}

pub fn read(
    input: &mut impl Read,
    bound: &mut Option<Version>,
) -> io::Result<Option<Result<Request, Rejection>>> {
    let mut bytes = [0; HEADER_LEN];
    let (first, rest) = bytes.split_at_mut(1);
    match input.read_exact(first) {
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        result => result?,
    }
    input.read_exact(rest)?;
    let mut fields = bytes.as_slice();
    let magic = field::<4>(&mut fields)?;
    let [requested, op] = field(&mut fields)?;
    // A malformed first header has no negotiated version. Unknown versions
    // receive the original v1 error; once bound, even errors use that version.
    let version = *bound.get_or_insert(if requested == Version::V2 as u8 {
        Version::V2
    } else {
        Version::V1
    });
    let header = Header {
        version,
        op,
        flags: u16::from_le_bytes(field(&mut fields)?),
        request_id: u64::from_le_bytes(field(&mut fields)?),
        session_id: u64::from_le_bytes(field(&mut fields)?),
        payload_len: u32::from_le_bytes(field(&mut fields)?),
    };
    let fatal = |code| {
        Ok(Some(Err(Rejection {
            header,
            code,
            fatal: true,
        })))
    };
    if &magic != MAGIC {
        return fatal(Fault::InvalidRequest);
    }
    if requested != version as u8 {
        return fatal(Fault::UnsupportedVersion);
    }
    if header.payload_len == 0 {
        return fatal(Fault::InvalidRequest);
    }
    let Ok(len) = usize::try_from(header.payload_len) else {
        return fatal(Fault::ResourceLimit);
    };
    if len > MAX_PAYLOAD {
        return fatal(Fault::ResourceLimit);
    }
    let body = if let Err(code) = request_role(header) {
        // Retain frame alignment without allocating an unusable body.
        let length = u64::from(header.payload_len);
        if io::copy(&mut input.take(length), &mut io::sink())? != length {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        Err(code)
    } else {
        let mut body = Vec::new();
        if body.try_reserve_exact(len).is_err() {
            return fatal(Fault::ResourceLimit);
        }
        body.resize(len, 0);
        input.read_exact(&mut body)?;
        payload::decode(version, op, &body)
    };
    Ok(Some(body.map(|body| Request { header, body }).map_err(
        |code| Rejection {
            header,
            code,
            fatal: false,
        },
    )))
}

/// Counting and encoding take exactly the same compact JSON path, including escapes.
struct Bounded<'a> {
    size: usize,
    destination: Option<&'a mut Vec<u8>>,
}

impl Write for Bounded<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let end = self
            .size
            .checked_add(bytes.len())
            .filter(|&n| n <= MAX_PAYLOAD)
            .ok_or(io::ErrorKind::FileTooLarge)?;
        if let Some(out) = &mut self.destination {
            if end > out.capacity() {
                let capacity = end.max(out.capacity().saturating_mul(2).clamp(64, MAX_PAYLOAD));
                out.try_reserve_exact(capacity - self.size)
                    .map_err(|_| io::ErrorKind::OutOfMemory)?;
            }
            out.extend_from_slice(bytes);
        }
        self.size = end;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn encode(value: &impl Serialize, destination: Option<&mut Vec<u8>>) -> Result<usize, Fault> {
    let mut writer = Bounded {
        size: 0,
        destination,
    };
    serde_json::to_writer(&mut writer, value).map_err(|e| {
        if e.is_io() {
            Fault::ResourceLimit
        } else {
            Fault::BackendFailure
        }
    })?;
    Ok(writer.size)
}

pub fn encoded_len(value: &impl Serialize) -> Result<usize, Fault> {
    encode(value, None)
}

#[derive(Debug)]
pub struct Frame {
    version: Version,
    op: u8,
    flags: u16,
    request_id: u64,
    session_id: u64,
    payload: Cow<'static, [u8]>,
}

impl Frame {
    fn new(header: Header, flags: u16, payload: Cow<'static, [u8]>) -> Self {
        Self {
            version: header.version,
            op: header.op,
            flags,
            request_id: header.request_id,
            session_id: header.session_id,
            payload,
        }
    }

    fn json(header: Header, flags: u16, value: &impl Serialize) -> Result<Self, Fault> {
        let mut bytes = Vec::new();
        encode(value, Some(&mut bytes))?;
        Ok(Self::new(header, flags, Cow::Owned(bytes)))
    }

    pub(crate) fn terminal_id(&self) -> Option<u64> {
        matches!(self.flags, 1 | 5).then_some(self.request_id)
    }

    pub(crate) fn payload(&self) -> &[u8] {
        &self.payload
    }

    pub(crate) fn write_header(&self, out: &mut impl Write) -> io::Result<()> {
        let len = u32::try_from(self.payload.len()).map_err(|_| io::ErrorKind::InvalidData)?;
        let mut bytes = [0; HEADER_LEN];
        let mut fields = bytes.as_mut_slice();
        fields.write_all(MAGIC)?;
        fields.write_all(&[self.version as u8, self.op])?;
        fields.write_all(&self.flags.to_le_bytes())?;
        fields.write_all(&self.request_id.to_le_bytes())?;
        fields.write_all(&self.session_id.to_le_bytes())?;
        fields.write_all(&len.to_le_bytes())?;
        out.write_all(&bytes)
    }

    #[cfg(test)]
    pub fn write_to(&self, out: &mut impl Write) -> io::Result<()> {
        self.write_header(out)?;
        out.write_all(self.payload())
    }
}

pub fn success(header: Header, value: &impl Serialize) -> Result<Frame, Fault> {
    Frame::json(header, 1, value)
}

pub fn error(header: Header, code: Fault) -> Frame {
    // Error delivery is allocation-free even when reporting a resource limit.
    let bytes: &[u8] = match code {
        Fault::UnsupportedVersion => br#"{"code":"unsupported_version"}"#,
        Fault::InvalidRequest => br#"{"code":"invalid_request"}"#,
        Fault::ResourceLimit => br#"{"code":"resource_limit"}"#,
        Fault::NotFound => br#"{"code":"not_found"}"#,
        Fault::AlreadyExists => br#"{"code":"already_exists"}"#,
        Fault::Busy => br#"{"code":"busy"}"#,
        Fault::Unsupported => br#"{"code":"unsupported"}"#,
        Fault::Cancelled => br#"{"code":"cancelled"}"#,
        Fault::BackendFailure => br#"{"code":"backend_failure"}"#,
    };
    Frame::new(header, 5, Cow::Borrowed(bytes))
}

// Compact decimal serialization needs at most 16 bytes per f32, plus a separator.
const SCORE_BYTES: usize = 17;

pub fn check_scores(output: OutputKind, config: &SequenceModelConfig) -> Result<(), Fault> {
    let width = match output {
        OutputKind::Logits if config.num_labels.is_none() => config.vocab_size,
        OutputKind::Classes => config.num_labels.unwrap_or_default(),
        _ => return Ok(()),
    };
    let width = usize::try_from(width).map_err(|_| Fault::ResourceLimit)?;
    if width > (MAX_PAYLOAD - br#"{"classes":[]}"#.len()) / SCORE_BYTES {
        return Err(Fault::ResourceLimit);
    }
    Ok(())
}

pub fn chunk(header: Header, output: OutputChunk) -> Result<Frame, Fault> {
    Frame::json(header, 2, &payload::Chunk::try_from(output)?)
}
