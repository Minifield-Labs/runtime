//! Bounded host-stream asset provider for `SafeTensors` admission.

use std::{
    cell::Cell,
    io::{self, Read},
    rc::Rc,
};

#[cfg(not(target_arch = "wasm32"))]
use std::{
    io::Cursor,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, TryRecvError},
    },
    thread::JoinHandle,
};

use minifield_engine_api::{
    AssetBytes, AssetProvider, ByteRange, CompletionPoll, ExecutorError, InferenceCompletion,
    Result, WEIGHT_CHUNK_BYTES,
};

use super::{check_asset_bytes, check_header_retained, check_prefix_extent, prefix_payload_start};
use crate::loaders::LoaderLimits;

fn blank(len: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| ExecutorError::ResourceLimit("asset stream buffer allocation failed"))?;
    bytes.resize(len, 0);
    Ok(bytes)
}

fn read_exact<R: Read>(stream: &mut R, buffer: &mut [u8]) -> Result<()> {
    stream.read_exact(buffer).map_err(|error| {
        if error.kind() == io::ErrorKind::UnexpectedEof {
            ExecutorError::InvalidArgument("asset stream ended before declared length")
        } else {
            ExecutorError::BackendFailure("asset stream read failed")
        }
    })
}

fn eof_step(reader: &mut dyn Read) -> Result<bool> {
    let mut extra = [0_u8; 1];
    match reader.read(&mut extra) {
        Ok(0) => Ok(true),
        Ok(_) => Err(ExecutorError::ResourceLimit(
            "asset stream exceeds declared length",
        )),
        Err(error) if error.kind() == io::ErrorKind::Interrupted => Ok(false),
        Err(_) => Err(ExecutorError::BackendFailure("asset stream read failed")),
    }
}

/// Read the fixed prefix and bounded header synchronously, checking declared
/// asset and retained config/header limits before header allocation.
pub(crate) fn read_stream_header<R: Read>(
    stream: &mut R,
    declared_bytes: u64,
    config_len: usize,
    limits: LoaderLimits,
) -> Result<Vec<u8>> {
    let config_size = limits.config_size(config_len)?;
    check_asset_bytes(declared_bytes, limits)?;
    check_prefix_extent(declared_bytes)?;
    check_header_retained(config_size, 8, limits)?;
    let header_bytes = {
        let mut prefix = [0_u8; 8];
        read_exact(stream, &mut prefix)?;
        prefix_payload_start(&prefix, declared_bytes, limits)? - 8
    };
    check_header_retained(config_size, header_bytes, limits)?;
    let header_len = usize::try_from(header_bytes)
        .map_err(|_| ExecutorError::Overflow("header length exceeds address space"))?;
    let mut header = blank(header_len)?;
    read_exact(stream, &mut header)?;
    Ok(header)
}

/// Bounded producer read-ahead admitted only after reserving the largest
/// single-tensor source plus decoded staging and the retained head pair.
pub(crate) fn stream_readahead(
    payload_bytes: u64,
    config_len: usize,
    max_tensor_retained: u64,
    head_requested: bool,
    limits: LoaderLimits,
) -> Result<Option<u64>> {
    let config_size = limits.config_size(config_len)?;
    if cfg!(target_arch = "wasm32") || head_requested || payload_bytes == 0 {
        return Ok(None);
    }
    let chunk_limit = u64::try_from(WEIGHT_CHUNK_BYTES)
        .map_err(|_| ExecutorError::Overflow("asset stream chunk size overflows u64"))?;
    let reserve = chunk_limit
        .checked_mul(2)
        .ok_or(ExecutorError::Overflow("asset stream window overflows u64"))?
        .min(payload_bytes);
    let required = config_size
        .checked_add(max_tensor_retained)
        .and_then(|base| base.checked_add(reserve))
        .ok_or(ExecutorError::Overflow(
            "retained loader bytes overflow u64",
        ))?;
    if required > limits.max_retained_host_bytes {
        return Ok(None);
    }
    Ok(Some(reserve))
}

#[cfg(not(target_arch = "wasm32"))]
struct JoinGuard {
    cancelled: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl JoinGuard {
    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for JoinGuard {
    fn drop(&mut self) {
        self.cancel();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

// Check at the underlying read boundary, including retries inside read_exact
// and the final EOF probe. Cancellation only occurs after receiver disconnect.
#[cfg(not(target_arch = "wasm32"))]
struct ProducerReader {
    stream: Box<dyn Read + Send>,
    cancelled: Arc<AtomicBool>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Read for ProducerReader {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if self.cancelled.load(Ordering::Relaxed) {
            return Err(io::ErrorKind::ConnectionAborted.into());
        }
        self.stream.read(dst)
    }
}

enum Source {
    Direct(Box<dyn Read + Send>),
    #[cfg(not(target_arch = "wasm32"))]
    Prefetch {
        // Fields drop in declaration order: disconnect a blocked send before joining.
        rx: Receiver<Result<Vec<u8>>>,
        current: Cursor<Vec<u8>>,
        _worker: JoinGuard,
    },
}

impl Source {
    fn try_fill(&mut self, dst: &mut [u8]) -> Result<Option<usize>> {
        match self {
            Self::Direct(reader) => match reader.read(dst) {
                Ok(0) => Err(ExecutorError::InvalidArgument(
                    "asset stream ended before declared length",
                )),
                Ok(read) => Ok(Some(read)),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => Ok(None),
                Err(_) => Err(ExecutorError::BackendFailure("asset stream read failed")),
            },
            #[cfg(not(target_arch = "wasm32"))]
            Self::Prefetch { rx, current, .. } => {
                let len = current.get_ref().len();
                let pos = usize::try_from(current.position())
                    .map_err(|_| ExecutorError::Overflow("asset stream position exceeds usize"))?;
                if pos >= len {
                    *current = Cursor::new(Vec::new());
                    match rx.try_recv() {
                        Ok(result) => *current = Cursor::new(result?),
                        Err(TryRecvError::Empty) => return Ok(None),
                        Err(TryRecvError::Disconnected) => {
                            return Err(ExecutorError::BackendFailure(
                                "asset stream producer ended before verified EOF",
                            ));
                        }
                    }
                }
                current
                    .read(dst)
                    .map(Some)
                    .map_err(|_| ExecutorError::BackendFailure("asset stream read failed"))
            }
        }
    }

    fn eof(&mut self) -> Result<bool> {
        match self {
            Self::Direct(reader) => eof_step(reader.as_mut()),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Prefetch { .. } => Ok(true),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn spawn_producer(
    stream: Box<dyn Read + Send>,
    payload_bytes: u64,
) -> Result<(Receiver<Result<Vec<u8>>>, JoinGuard)> {
    let chunk_limit = u64::try_from(WEIGHT_CHUNK_BYTES)
        .map_err(|_| ExecutorError::Overflow("asset stream chunk size overflows u64"))?;
    let (sender, receiver) = mpsc::sync_channel(0);
    let cancelled = Arc::new(AtomicBool::new(false));
    let mut reader = ProducerReader {
        stream,
        cancelled: Arc::clone(&cancelled),
    };
    let handle = std::thread::Builder::new()
        .name("minifield-asset-stream".into())
        .spawn(move || {
            let mut remaining = payload_bytes;
            while remaining > 0 && !reader.cancelled.load(Ordering::Relaxed) {
                let result = (|| -> Result<Vec<u8>> {
                    let take_bytes = remaining.min(chunk_limit);
                    let take = usize::try_from(take_bytes).map_err(|_| {
                        ExecutorError::Overflow("asset stream chunk size exceeds usize")
                    })?;
                    let mut chunk = blank(take)?;
                    read_exact(&mut reader, &mut chunk)?;
                    remaining -= take_bytes;
                    if remaining == 0 {
                        while !eof_step(&mut reader)? {}
                    }
                    Ok(chunk)
                })();
                let failed = result.is_err();
                if sender.send(result).is_err() || failed {
                    break;
                }
            }
        })
        .map_err(|_| ExecutorError::BackendFailure("asset stream producer failed to start"))?;
    Ok((
        receiver,
        JoinGuard {
            cancelled,
            handle: Some(handle),
        },
    ))
}

/// Bounded streaming provider over a host-owned payload stream already
/// positioned after the pre-read and validated prefix/header. Without
/// read-ahead budget it serves checked direct ranges from the same descriptor.
/// Dropping the prefetched source (including cancelling an outstanding read)
/// disconnects the receiver and joins the producer. An in-progress host read
/// must finish, but the producer checks cancellation before each retry or probe.
pub(crate) struct StreamAssetProvider {
    declared_bytes: u64,
    next_offset: u64,
    max_read_bytes: u64,
    source: Rc<Cell<Option<Source>>>,
}

impl StreamAssetProvider {
    pub(crate) fn new<R: Read + Send + 'static>(
        mut stream: R,
        payload_start: u64,
        declared_bytes: u64,
        limits: LoaderLimits,
        prefetch: bool,
    ) -> Result<Self> {
        if payload_start > declared_bytes {
            return Err(ExecutorError::OutOfBounds(
                "header extends beyond declared asset bytes",
            ));
        }
        let payload_bytes = declared_bytes - payload_start;
        let max_read_bytes = limits
            .max_header_bytes
            .max(limits.max_source_tensor_bytes)
            .max(8);
        if payload_bytes == 0 {
            while !eof_step(&mut stream)? {}
        }
        #[cfg(not(target_arch = "wasm32"))]
        let source = if payload_bytes > 0 && prefetch {
            let (rx, worker) = spawn_producer(Box::new(stream), payload_bytes)?;
            Source::Prefetch {
                rx,
                current: Cursor::new(Vec::new()),
                _worker: worker,
            }
        } else {
            Source::Direct(Box::new(stream))
        };
        #[cfg(target_arch = "wasm32")]
        let source = {
            let _ = prefetch;
            Source::Direct(Box::new(stream))
        };
        Ok(Self {
            declared_bytes,
            next_offset: payload_start,
            max_read_bytes,
            source: Rc::new(Cell::new(Some(source))),
        })
    }
}

impl AssetProvider for StreamAssetProvider {
    type Read = StreamAssetRead;

    fn read_range(&mut self, range: ByteRange) -> Result<Self::Read> {
        range.validate_within(self.declared_bytes)?;
        if range.len == 0 {
            return Ok(StreamAssetRead::ready());
        }
        if range.offset != self.next_offset {
            return Err(ExecutorError::InvalidArgument(
                "asset provider ranges must be exact and increasing",
            ));
        }
        if range.len > self.max_read_bytes {
            return Err(ExecutorError::ResourceLimit(
                "asset read exceeds configured byte limit",
            ));
        }
        let end = range.end()?;
        let len = usize::try_from(range.len)
            .map_err(|_| ExecutorError::Overflow("asset range length exceeds usize"))?;
        let Some(source) = self.source.take() else {
            return Err(ExecutorError::BackendFailure(
                "asset stream has an outstanding read",
            ));
        };
        let output = blank(len)?;
        self.next_offset = end;
        Ok(StreamAssetRead {
            active: Some((Rc::clone(&self.source), source)),
            output,
            filled: 0,
            probe_eof: end == self.declared_bytes,
            result: None,
        })
    }
}

/// Poll completion that assembles one exact requested range from bounded chunks.
pub(crate) struct StreamAssetRead {
    active: Option<(Rc<Cell<Option<Source>>>, Source)>,
    output: Vec<u8>,
    filled: usize,
    probe_eof: bool,
    result: Option<Result<AssetBytes>>,
}

impl StreamAssetRead {
    fn ready() -> Self {
        Self {
            active: None,
            output: Vec::new(),
            filled: 0,
            probe_eof: false,
            result: Some(Ok(AssetBytes::new(Vec::new()))),
        }
    }

    fn complete_ok(&mut self) -> CompletionPoll<AssetBytes> {
        if let Some((slot, source)) = self.active.take() {
            slot.set(Some(source));
        }
        CompletionPoll::Ready(Ok(AssetBytes::new(core::mem::take(&mut self.output))))
    }

    fn fail(&mut self, error: ExecutorError) -> CompletionPoll<AssetBytes> {
        self.active = None;
        self.output = Vec::new();
        CompletionPoll::Ready(Err(error))
    }
}

impl InferenceCompletion for StreamAssetRead {
    type Output = AssetBytes;

    fn poll_step(&mut self) -> CompletionPoll<Self::Output> {
        if let Some(result) = self.result.take() {
            return CompletionPoll::Ready(result);
        }
        let Some((_, source)) = self.active.as_mut() else {
            return CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed));
        };
        if self.filled == self.output.len() {
            if self.probe_eof {
                match source.eof() {
                    Ok(true) => {}
                    Ok(false) => return CompletionPoll::Pending,
                    Err(error) => return self.fail(error),
                }
            }
            return self.complete_ok();
        }
        let remaining = self.output.len() - self.filled;
        let step = remaining.min(WEIGHT_CHUNK_BYTES);
        match source.try_fill(&mut self.output[self.filled..self.filled + step]) {
            Ok(Some(read)) => {
                self.filled += read;
                if self.filled == self.output.len() && !self.probe_eof {
                    return self.complete_ok();
                }
                CompletionPoll::Pending
            }
            Ok(None) => CompletionPoll::Pending,
            Err(error) => self.fail(error),
        }
    }

    fn cancel(&mut self) -> Result<()> {
        if self.active.is_some() || self.result.is_some() {
            self.active = None;
            self.output = Vec::new();
            self.result = Some(Err(ExecutorError::Cancelled));
            Ok(())
        } else {
            Err(ExecutorError::CompletionConsumed)
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    struct ControlledRead {
        calls: mpsc::Sender<()>,
        resume: Receiver<()>,
        pause_at_eof: bool,
        interrupt: bool,
    }

    impl Read for ControlledRead {
        fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
            self.calls.send(()).map_err(io::Error::other)?;
            if self.pause_at_eof {
                self.pause_at_eof = false;
                dst.fill(1);
                return Ok(dst.len());
            }
            // A second attempt fails immediately once the test drops the sender.
            self.resume.recv().map_err(io::Error::other)?;
            if self.interrupt {
                return Err(io::ErrorKind::Interrupted.into());
            }
            dst[0] = 1;
            Ok(1)
        }
    }

    #[test]
    fn producer_cancellation_stops_short_reads_and_interrupted_payload_or_eof()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        for (pause_at_eof, interrupt) in [(false, false), (false, true), (true, true)] {
            let (calls, entered) = mpsc::channel();
            let (resume, wait) = mpsc::channel();
            let reader = ControlledRead {
                calls,
                resume: wait,
                pause_at_eof,
                interrupt,
            };
            let (rx, worker) = spawn_producer(Box::new(reader), 2)?;
            if pause_at_eof {
                entered.recv()?;
            }
            entered.recv()?;
            drop(rx);
            worker.cancel();
            resume.send(())?;
            drop(resume);
            drop(worker);
            assert_eq!(entered.try_recv(), Err(TryRecvError::Disconnected));
        }
        Ok(())
    }

    #[test]
    fn stream_seed_binds_exact_header_bytes_before_payload()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        use super::super::{StreamSeed, inspect_stream};
        use crate::{
            LoaderError, LoaderPoll, LoaderStage, StorageDType, WeightLayout, WeightLoadTask,
            WeightPlan, WeightRequirement,
        };
        use minifield_backend_cpu::CpuBackend;
        use minifield_engine_api::{ResourceLimits, Shape};
        use sha2::{Digest, Sha256};

        let header = br#"{"table":{"dtype":"F16","shape":[1,1],"data_offsets":[0,2]}} "#;
        let mut changed = *header;
        let [.., padding] = &mut changed;
        *padding = b'\t';
        let config = b"{}";
        let payload = 1_u16.to_le_bytes(); // Smallest positive binary16 subnormal.
        let prefix = (header.len() as u64).to_le_bytes();
        let start = 8 + header.len() as u64;
        let declared = start + payload.len() as u64;
        let limits = LoaderLimits {
            max_asset_bytes: declared,
            max_header_bytes: header.len() as u64,
            max_source_tensor_bytes: payload.len() as u64,
            max_retained_host_bytes: (config.len() + header.len()) as u64,
            max_tensor_name_bytes: 16,
            max_tensors: 1,
            max_rank: 2,
        };
        let plan = WeightPlan {
            config_name: "stream".into(),
            requirements: vec![WeightRequirement {
                role: "table".into(),
                tensor_name: "table".into(),
                storage_dtype: StorageDType::F16,
                source_shape: Shape::new(&[1, 1])?,
                layout: WeightLayout::Dense16,
                tied_to_role: None,
            }],
        };
        let mut cpu = CpuBackend::new(
            1,
            ResourceLimits {
                max_allocation_bytes: 64,
                max_total_bytes: 64,
                max_pending_operations: 1,
            },
        );
        let checked = inspect_stream(config.len(), header, declared, limits)?.header;
        let admit = |seed: &[u8]| {
            WeightLoadTask::<StreamAssetRead, _, _>::begin_streamed(
                config.to_vec(),
                declared,
                plan.clone(),
                limits,
                checked.clone(),
                StreamSeed {
                    header: seed,
                    provider_retained: 0,
                },
                &cpu,
            )
        };
        assert!(matches!(
            admit(&changed),
            Err(LoaderError {
                stage: LoaderStage::Inventory,
                cause: ExecutorError::InvalidArgument(
                    "asset header differs from discovered representation"
                ),
            })
        ));

        let mut task = admit(header)?;
        let mut provider =
            StreamAssetProvider::new(Cursor::new(payload), start, declared, limits, false)?;
        let weights = (0..16)
            .find_map(|_| match task.poll_step(&mut provider, &mut cpu) {
                LoaderPoll::Pending => None,
                LoaderPoll::Ready(result) => Some(result),
            })
            .ok_or(ExecutorError::BackendFailure(
                "stream load did not terminate within 16 polls",
            ))??;
        let expected: [u8; 32] = Sha256::new()
            .chain_update(prefix)
            .chain_update(header)
            .chain_update(payload)
            .finalize()
            .into();
        assert_eq!(weights.asset_sha256(), expected);
        assert_eq!(weights.tensors()[0].upload_dtype(), StorageDType::F32);
        assert_eq!(
            weights.buffer_for_role("table")?.as_slice()[0].to_bits(),
            2_f32.powi(-24).to_bits(),
        );
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn bf16_stream_fixture(payload: u64) -> Result<(String, crate::WeightPlan, LoaderLimits)> {
        use crate::{StorageDType, WeightLayout, WeightPlan, WeightRequirement};
        use minifield_engine_api::Shape;

        let header = format!(
            r#"{{"table":{{"dtype":"BF16","shape":[8193,1024],"data_offsets":[0,{payload}]}}}}"#
        );
        let plan = WeightPlan {
            config_name: "stream".into(),
            requirements: vec![WeightRequirement {
                role: "table".into(),
                tensor_name: "table".into(),
                storage_dtype: StorageDType::BF16,
                source_shape: Shape::new(&[8193, 1024])?,
                layout: WeightLayout::Dense16,
                tied_to_role: None,
            }],
        };
        let limits = LoaderLimits {
            max_asset_bytes: 32 << 20,
            max_header_bytes: 1024,
            max_source_tensor_bytes: 32 << 20,
            max_retained_host_bytes: 96 << 20,
            max_tensor_name_bytes: 32,
            max_tensors: 1,
            max_rank: 2,
        };
        Ok((header, plan, limits))
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires native CUDA sm_80+"]
    fn cuda_safetensors_bad_bf16_tail_retires_before_same_lane_retry()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        use super::super::{StreamSeed, inspect_stream};
        use crate::{LoaderError, LoaderPoll, LoaderStage, WeightLoadTask};
        use minifield_backend_cuda::CudaBackend;
        use minifield_engine_api::{DType, InferenceOps, ResourceLimits};
        use std::time::{Duration, Instant};

        const TAIL: u64 = 2048;
        let chunk = u64::try_from(WEIGHT_CHUNK_BYTES)?;
        let payload = 2 * chunk + TAIL;
        let (header, plan, limits) = bf16_stream_fixture(payload)?;
        let start = 8 + u64::try_from(header.len())?;
        let declared = start + payload;
        let mut backend = CudaBackend::new_on_device(
            82,
            0,
            ResourceLimits {
                max_allocation_bytes: 64 << 20,
                max_total_bytes: 128 << 20,
                max_pending_operations: 64,
            },
        )?;
        let baseline = backend.resource_report();
        let config = b"{}";
        let retained = stream_readahead(payload, config.len(), 3 * payload, false, limits)?
            .ok_or(ExecutorError::ResourceLimit("fixture requires read-ahead"))?;
        for word in [0x7f80_u16, 0x3f80] {
            let source = io::repeat(0)
                .take(payload - 2)
                .chain(Cursor::new(word.to_le_bytes()));
            let mut provider = StreamAssetProvider::new(source, start, declared, limits, true)?;
            let stored = inspect_stream(config.len(), header.as_bytes(), declared, limits)?;
            let mut task = WeightLoadTask::begin_streamed(
                config.to_vec(),
                declared,
                plan.clone(),
                limits,
                stored.header,
                StreamSeed {
                    header: header.as_bytes(),
                    provider_retained: retained,
                },
                &backend,
            )?;

            if word == 0x7f80 {
                // Observe reservation before any copy is submitted; sampling the
                // report during the upload would help retire the work under test.
                assert!(matches!(
                    task.poll_step(&mut provider, &mut backend),
                    LoaderPoll::Pending
                ));
                assert_eq!(
                    backend.resource_report().pending_operation_bytes,
                    baseline.pending_operation_bytes + 2 * chunk
                );
            }
            let mut deferred_after_tail = false;
            let deadline = Instant::now() + Duration::from_secs(20);
            let result = loop {
                let before = task.resource_report().retained_source_bytes;
                match task.poll_step(&mut provider, &mut backend) {
                    LoaderPoll::Ready(result) => break result,
                    LoaderPoll::Pending => {
                        deferred_after_tail |= before == retained + TAIL
                            && task.resource_report().retained_source_bytes == retained;
                        assert!(Instant::now() < deadline, "SafeTensors upload stalled");
                        std::thread::yield_now();
                    }
                }
            };
            if word == 0x7f80 {
                assert!(
                    deferred_after_tail,
                    "asset error escaped before deferred retirement"
                );
                assert!(matches!(
                    result,
                    Err(LoaderError {
                        stage: LoaderStage::TensorDecode,
                        cause: ExecutorError::InvalidLayout(_),
                    })
                ));
            } else {
                let weights = result?;
                assert_eq!(weights.owned_uploaded_bytes(), payload);
                assert_eq!(
                    weights
                        .buffer_for_role("table")?
                        .descriptor()
                        .layout
                        .dtype(),
                    DType::BF16
                );
            }
        }
        assert_eq!(backend.resource_report(), baseline);
        Ok(())
    }
}
