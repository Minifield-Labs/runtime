use crate::wire::{Fault, LoadSource, MAX_TOKENS};
use minifield_engine_api::MAX_TENSOR_REQUIREMENTS;
use minifield_executor_core::{
    KvOptions, LoaderLimits, SequenceExecutionOptions,
    session::{BundleOptions, BundleSource},
};
use std::{
    fs,
    io::{self, Read},
    path::Path,
};

const JSON_LIMIT: u64 = 16 << 20;
const COMPANION_JSON_LIMIT: u64 = 1 << 20;

pub(super) fn options(bytes: u64, gguf: bool) -> Result<BundleOptions, Fault> {
    let asset = bytes
        .checked_mul(2)
        .and_then(|size| size.checked_add(JSON_LIMIT))
        .ok_or(Fault::ResourceLimit)?;
    // GGUF charges all input allocations together plus one decoded tensor
    // (or repacked codes and scales). SafeTensors bounds the config, a range
    // read and its decoded staging in the same cap.
    let retained = asset.checked_add(bytes).ok_or(Fault::ResourceLimit)?;
    Ok(BundleOptions {
        loader: LoaderLimits {
            max_asset_bytes: asset,
            // Embedded GGUF tokenizer tables are part of the binary asset.
            max_header_bytes: if gguf { asset } else { JSON_LIMIT },
            max_source_tensor_bytes: bytes,
            max_retained_host_bytes: retained,
            max_tensor_name_bytes: 4096,
            max_tensors: MAX_TENSOR_REQUIREMENTS,
            max_rank: 4,
        },
        max_tokens: MAX_TOKENS,
        tokenizer_hash: [0; 32],
        execution: SequenceExecutionOptions::default(),
    })
}

fn directory(input: &LoadSource) -> Result<bool, Fault> {
    // Known children require search permission, not permission to list the directory.
    let directory = fs::metadata(&input.path)
        .map_err(|error| file_fault(error.kind()))?
        .is_dir();
    if directory && gguf_options(input) {
        return Err(Fault::InvalidRequest);
    }
    Ok(directory)
}

fn gguf_options(input: &LoadSource) -> bool {
    input.companion.is_some() || input.companion_config.is_some() || input.repack_int8.is_some()
}

#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
pub(super) fn pair_source(
    input: &LoadSource,
    route: Option<super::PairRoute>,
    continuation: crate::wire::Device,
) -> Result<(u64, Option<minifield_native_bundle::GgufFiles<'_>>), Fault> {
    let max_tokens = match (input.placement, route) {
        (Some(placement), None)
            if placement.continuation_device == continuation && !gguf_options(input) =>
        {
            placement.max_tokens
        }
        (None, Some(route)) if route.cut != Some(0) => route.max_tokens,
        _ => return Err(Fault::InvalidRequest),
    };
    if !(1..=MAX_TOKENS).contains(&max_tokens)
        || input.kv_precision.unwrap_or_default() != minifield_engine_api::KvPrecision::F32
        || (input.companion_config.is_some() && input.companion.is_none())
    {
        return Err(Fault::InvalidRequest);
    }

    // Explicit v2 placement always opens a directory. Only the operator
    // route inherits v1's metadata-based choice of loader.
    let files = if route.is_some() && !directory(input)? {
        Some(minifield_native_bundle::GgufFiles {
            primary: &input.path,
            companion: input.companion.as_deref(),
            config: input.companion_config.as_deref(),
            repack_int8: input.repack_int8.unwrap_or(false),
        })
    } else {
        None
    };
    Ok((max_tokens, files))
}

pub(super) fn read(
    input: &LoadSource,
    bytes: u64,
) -> Result<(BundleSource, BundleOptions, KvOptions), Fault> {
    let directory = directory(input)?;
    let options = options(bytes, !directory)?;
    let limit = options.loader.max_asset_bytes;
    let source = if directory {
        BundleSource::Safetensors {
            config: regular(&input.path.join("config.json"), JSON_LIMIT)?,
            weights: regular(&input.path.join("model.safetensors"), limit)?,
        }
    } else {
        gguf(input, limit)?
    };
    let defaults = KvOptions::default();
    let kv = KvOptions {
        precision: input.kv_precision.unwrap_or(defaults.precision),
        free_vram_reserve_bytes: input
            .free_vram_reserve_bytes
            .unwrap_or(defaults.free_vram_reserve_bytes),
    };
    Ok((source, options, kv))
}

pub(super) fn gguf(input: &LoadSource, limit: u64) -> Result<BundleSource, Fault> {
    let repack_int8 = input.repack_int8.unwrap_or(false);
    let bytes = regular(&input.path, limit)?;
    let Some(path) = &input.companion else {
        return Ok(BundleSource::Gguf { bytes, repack_int8 });
    };

    // Each descriptor is admitted against the unspent bytes before allocating.
    let remaining = limit - bytes.len() as u64;
    let companion = regular(path, remaining)?;
    let config_limit = COMPANION_JSON_LIMIT.min(remaining - companion.len() as u64);
    let config = input
        .companion_config
        .as_deref()
        .map(|path| regular(path, config_limit))
        .transpose()?;
    Ok(BundleSource::GgufPair {
        bytes,
        companion,
        config,
        repack_int8,
    })
}

fn file_fault(kind: io::ErrorKind) -> Fault {
    match kind {
        io::ErrorKind::OutOfMemory => Fault::ResourceLimit,
        io::ErrorKind::InvalidInput | io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof => {
            Fault::InvalidRequest
        }
        _ => Fault::NotFound,
    }
}

fn regular(path: &Path, limit: u64) -> Result<Vec<u8>, Fault> {
    let (file, size) =
        minifield_native_bundle::open_regular(path).map_err(|error| file_fault(error.kind()))?;
    read_bounded(file, size, limit)
}

pub(super) fn read_bounded(mut reader: impl Read, size: u64, limit: u64) -> Result<Vec<u8>, Fault> {
    if size > limit {
        return Err(Fault::ResourceLimit);
    }
    let length = usize::try_from(size).map_err(|_| Fault::ResourceLimit)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(length)
        .map_err(|_| Fault::ResourceLimit)?;
    reader
        .by_ref()
        .take(size)
        .read_to_end(&mut bytes)
        .map_err(|error| file_fault(error.kind()))?;
    if bytes.len() != length {
        return Err(Fault::InvalidRequest);
    }
    // Probe past the admitted extent without ever growing a full source Vec.
    if reader
        .read(&mut [0])
        .map_err(|error| file_fault(error.kind()))?
        != 0
    {
        return Err(Fault::ResourceLimit);
    }
    Ok(bytes)
}
