use crate::wire::{Fault, MAX_TOKENS};
use minifield_engine_api::MAX_TENSOR_REQUIREMENTS;
use minifield_executor_core::{
    LoaderLimits, SequenceExecutionOptions,
    session::{BundleOptions, BundleSource},
};
use std::{
    fs::{self, File},
    io::{self, Read},
    os::unix::fs::OpenOptionsExt,
    path::Path,
};

const JSON_LIMIT: u64 = 16 << 20;

pub(super) fn options(bytes: u64, gguf: bool) -> Result<BundleOptions, Fault> {
    let asset = bytes
        .checked_mul(2)
        .and_then(|size| size.checked_add(JSON_LIMIT))
        .ok_or(Fault::ResourceLimit)?;
    // GGUF retains the complete source alongside a decoded tensor. SafeTensors
    // bounds the config, a range read and its decoded staging in the same cap.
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

pub(super) fn read(path: &Path, bytes: u64) -> Result<(BundleSource, BundleOptions), Fault> {
    // Known children require search permission, not permission to list the directory.
    let directory = fs::metadata(path)
        .map_err(|error| file_fault(error.kind()))?
        .is_dir();
    let options = options(bytes, !directory)?;
    let limit = options.loader.max_asset_bytes;
    let source = if directory {
        BundleSource::Safetensors {
            config: regular(&path.join("config.json"), JSON_LIMIT)?,
            weights: regular(&path.join("model.safetensors"), limit)?,
        }
    } else {
        BundleSource::Gguf {
            bytes: regular(path, limit)?,
            repack_int8: false,
        }
    };
    Ok((source, options))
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
    // A path can become a FIFO even after a successful regular-file stat.
    // Never wait for a writer, and trust only the descriptor we will read.
    let file = File::options()
        .read(true)
        .custom_flags(libc::O_NONBLOCK | libc::O_NOCTTY)
        .open(path)
        .map_err(|error| file_fault(error.kind()))?;
    let metadata = file.metadata().map_err(|error| file_fault(error.kind()))?;
    if !metadata.is_file() {
        return Err(Fault::InvalidRequest);
    }
    read_bounded(file, metadata.len(), limit)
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
