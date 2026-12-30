//! Host-streamed `SafeTensors` admission for `BundleLoadTask`.

use std::{cell::RefCell, io::Read, rc::Rc};

use minifield_engine_api::{ExecutorError, Result};

use super::super::BundleOptions;
use super::{BundleAssetProvider, BundleLoadTask, Phase, Publication, Reader, prepare_safe};
use crate::{
    BitplaneHeadPolicy, KvOptions, LoaderLimits, StorageDType, WeightLoadTask,
    loaders::safetensors::{
        self, StreamSeed,
        stream::{StreamAssetProvider, read_stream_header, stream_readahead},
    },
};

fn max_tensor_retained(parsed: &safetensors::ParsedAsset) -> Result<u64> {
    parsed.tensors.iter().try_fold(0_u64, |max, tensor| {
        let upload = if tensor.storage_dtype == StorageDType::U8 {
            StorageDType::U8
        } else {
            StorageDType::F32
        };
        let uploaded = tensor.uploaded_byte_len(upload)?;
        let retained = tensor
            .bytes
            .len
            .checked_add(uploaded)
            .ok_or(ExecutorError::Overflow(
                "tensor retained bytes overflow u64",
            ))?;
        Ok(max.max(retained))
    })
}

impl<B: minifield_engine_api::EncoderOps> Reader<B> {
    fn begin_stream<R: Read + Send + 'static>(
        config: Vec<u8>,
        declared_bytes: u64,
        mut stream: R,
        limits: LoaderLimits,
        policy: BitplaneHeadPolicy,
        backend: &B,
    ) -> Result<(Self, Box<Publication<B::Buffer>>)> {
        let header = read_stream_header(&mut stream, declared_bytes, config.len(), limits)?;
        let stored = safetensors::inspect_stream(config.len(), &header, declared_bytes, limits)?;
        let (publication, plan, checked_header) = prepare_safe(&config, stored, limits)?;
        let head_requested = publication.head_request(policy).is_some();
        let max_tensor = max_tensor_retained(&checked_header.parsed)?;
        let payload_start = checked_header.parsed.payload_start;
        let payload_bytes = declared_bytes
            .checked_sub(payload_start)
            .ok_or(ExecutorError::Overflow("payload length underflows u64"))?;
        let readahead = stream_readahead(
            payload_bytes,
            config.len(),
            max_tensor,
            head_requested,
            limits,
        )?;
        let provider_retained = readahead.unwrap_or(0);
        let task = WeightLoadTask::begin_streamed(
            config,
            declared_bytes,
            plan,
            limits,
            checked_header,
            StreamSeed {
                header: &header,
                provider_retained,
            },
            backend,
        )
        .map_err(|error| error.cause)?;
        drop(header);
        let provider = StreamAssetProvider::new(
            stream,
            payload_start,
            declared_bytes,
            limits,
            readahead.is_some(),
        )?;
        Ok((
            Self::Safe {
                provider: BundleAssetProvider::Stream(provider),
                task: Box::new(task),
            },
            publication,
        ))
    }
}

impl<B: minifield_engine_api::EncoderOps> BundleLoadTask<B> {
    /// Stream a directory `SafeTensors` bundle from a host-owned bounded stream.
    /// The declared extent is consumed exactly; any trailing byte fails the load.
    /// Reads must be finite and cooperative; cancellation or drop may wait for an
    /// in-progress read to return.
    pub fn new_safetensors_stream<R>(
        backend: Rc<RefCell<B>>,
        config: Vec<u8>,
        declared_bytes: u64,
        stream: R,
        options: BundleOptions,
        kv: KvOptions,
    ) -> Result<Self>
    where
        R: Read + Send + 'static,
    {
        Self::new_safetensors_stream_with_bitplane_head(
            backend,
            config,
            declared_bytes,
            stream,
            options,
            kv,
            BitplaneHeadPolicy::Disabled,
        )
    }

    /// Stream a directory `SafeTensors` bundle with an explicit physical head policy.
    /// Reads must be finite and cooperative; cancellation or drop may wait for an
    /// in-progress read to return.
    pub fn new_safetensors_stream_with_bitplane_head<R>(
        backend: Rc<RefCell<B>>,
        config: Vec<u8>,
        declared_bytes: u64,
        stream: R,
        options: BundleOptions,
        kv: KvOptions,
        policy: BitplaneHeadPolicy,
    ) -> Result<Self>
    where
        R: Read + Send + 'static,
    {
        options.loader.validate()?;
        if options.max_tokens == 0 {
            return Err(ExecutorError::InvalidArgument(
                "bundle requires a positive token ceiling",
            ));
        }
        let (mut reader, publication) = {
            let backend = backend
                .try_borrow()
                .map_err(|_| ExecutorError::BackendFailure("bundle backend is busy"))?;
            backend.poll_retired_fences()?;
            Reader::begin_stream(
                config,
                declared_bytes,
                stream,
                options.loader,
                policy,
                &*backend,
            )?
        };
        if let Some(head) = publication.head_request(policy) {
            match &mut reader {
                Reader::Safe { task, .. } => task.select_head(Some(head)),
                Reader::Gguf(_) => {
                    return Err(ExecutorError::BackendFailure(
                        "streamed reader kind mismatch",
                    ));
                }
            }
        }
        Ok(Self {
            backend,
            options,
            phase: Phase::Reading(reader, publication),
            kv,
        })
    }
}
