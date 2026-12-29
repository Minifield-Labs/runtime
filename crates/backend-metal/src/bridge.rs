//! Audited native boundary. The caller validates tensor extents and shader parameters.
//! Shared allocations are initialized before encoding and read only after their
//! snapshot-copy command buffer reaches Completed. No CPU write touches queued storage.

use crate::{
    kernels::Kernel,
    packed::{Geometry, PipelineCaps},
};
use minifield_engine_api::{ExecutorError, Result};

#[cfg(target_os = "macos")]
mod native {
    use super::{ExecutorError, Geometry, Kernel, PipelineCaps, Result};
    use objc2::{rc::Retained, runtime::ProtocolObject};
    use objc2_metal::{
        MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus,
        MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState,
        MTLCreateSystemDefaultDevice, MTLDevice, MTLResourceOptions, MTLResourceUsage, MTLSize,
    };
    use std::{cell::RefCell, collections::BTreeMap, ptr::NonNull};

    mod library;

    // MTLCreateSystemDefaultDevice requires CoreGraphics to be loaded.
    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {}

    const fn threadgroup_dispatch(geometry: Geometry) -> ([usize; 3], usize) {
        match geometry {
            Geometry::Linear(_) => ([0, 0, 0], 0),
            Geometry::RmsNorm(rows) => ([rows, 1, 1], crate::packed::THREADS),
            Geometry::Simd32(groups) => (groups, crate::packed::SIMD_WIDTH),
            Geometry::Tile8(grid) => (grid.groups(), crate::packed::THREADS),
            Geometry::Gemv(groups) | Geometry::Mma(groups) => (groups, crate::packed::GEMV_THREADS),
            Geometry::AttentionFlash { groups, threads } | Geometry::Bitplane(groups, threads) => {
                (groups, threads)
            }
            Geometry::Argmax(groups) => (groups, crate::packed::THREADS),
        }
    }

    pub struct Device {
        gpu: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        pipelines: BTreeMap<Kernel, Pipeline>,
    }
    struct Pipeline {
        raw: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        caps: PipelineCaps,
    }
    pub struct Buffer(pub Retained<ProtocolObject<dyn MTLBuffer>>);
    pub struct Command {
        raw: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
        compute: RefCell<Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>>,
    }

    impl Device {
        pub fn new() -> Result<Self> {
            let device = MTLCreateSystemDefaultDevice().ok_or(ExecutorError::Unsupported(
                "native Metal device unavailable",
            ))?;
            let queue = device
                .newCommandQueue()
                .ok_or(ExecutorError::BackendFailure(
                    "Metal command queue creation failed",
                ))?;
            let pipelines = library::load(&device)?;
            Ok(Self {
                gpu: device,
                queue,
                pipelines,
            })
        }
        pub fn info(&self) -> (String, u64, u64) {
            (
                self.gpu.name().to_string(),
                self.gpu.registryID(),
                self.gpu.maxBufferLength() as u64,
            )
        }
        pub fn pipeline_caps(&self, kernel: Kernel) -> Result<PipelineCaps> {
            self.pipelines
                .get(&kernel)
                .map(|pipeline| pipeline.caps)
                .ok_or_else(|| {
                    if crate::kv::KERNELS.contains(&kernel) {
                        ExecutorError::Unsupported(
                            "packed Metal KV requires macOS 13 and Tier 2 argument buffers",
                        )
                    } else {
                        ExecutorError::BackendFailure("Metal pipeline missing")
                    }
                })
        }
        pub fn validate_dispatch(&self, kernel: Kernel, geometry: Geometry) -> Result<()> {
            let caps = self.pipeline_caps(kernel)?;
            match geometry {
                Geometry::Linear(threads) if threads == 0 || caps.max_threads == 0 => {
                    Err(ExecutorError::InvalidArgument("Metal linear grid is empty"))
                }
                Geometry::RmsNorm(rows) if rows == 0 || !caps.admits_rms_norm() => Err(
                    ExecutorError::Unsupported("Metal RMS group/pipeline is incompatible"),
                ),
                Geometry::Simd32(groups) if groups.contains(&0) || !caps.admits_simd32() => Err(
                    ExecutorError::Unsupported("Metal SIMD32 group/pipeline is incompatible"),
                ),
                Geometry::Tile8(_) if !caps.admits_tile8() => Err(ExecutorError::Unsupported(
                    "Metal tile8 pipeline/grid is incompatible",
                )),
                Geometry::Gemv(groups) | Geometry::Mma(groups)
                    if groups.contains(&0) || !caps.admits_gemv() =>
                {
                    Err(ExecutorError::Unsupported(
                        "Metal GEMV/MMA group/pipeline is incompatible",
                    ))
                }
                Geometry::AttentionFlash { groups, threads }
                    if groups.contains(&0) || !caps.admits_attention_flash(threads) =>
                {
                    Err(ExecutorError::Unsupported(
                        "Metal flash attention group/pipeline is incompatible",
                    ))
                }
                Geometry::Bitplane(groups, _)
                    if groups.contains(&0) || !crate::bitplane::admitted(kernel, caps) =>
                {
                    Err(ExecutorError::Unsupported(
                        "Metal bitplane group/pipeline is incompatible",
                    ))
                }
                Geometry::Argmax(groups) if groups.contains(&0) || !caps.admits_argmax() => Err(
                    ExecutorError::Unsupported("Metal argmax group/pipeline is incompatible"),
                ),
                _ => Ok(()),
            }
        }
        pub fn allocate(
            &self,
            length: usize,
            initial: Option<&[u8]>,
            zero_init: bool,
        ) -> Result<Buffer> {
            if let Some(bytes) = initial
                && bytes.len() > length
            {
                return Err(ExecutorError::OutOfBounds(
                    "Metal upload exceeds allocation",
                ));
            }
            let buffer = self
                .gpu
                .newBufferWithLength_options(length, MTLResourceOptions::StorageModeShared)
                .ok_or(ExecutorError::ResourceLimit(
                    "Metal buffer allocation failed",
                ))?;
            // SAFETY: this is a newly allocated shared buffer, not yet visible to a
            // command encoder. length is its actual allocation extent. Copy source
            // has at most length bytes and cannot overlap.
            unsafe {
                let dst = buffer.contents().as_ptr().cast::<u8>();
                if let Some(bytes) = initial {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
                    if bytes.len() < length {
                        std::ptr::write_bytes(dst.add(bytes.len()), 0, length - bytes.len());
                    }
                } else if zero_init {
                    std::ptr::write_bytes(dst, 0, length);
                }
            }
            Ok(Buffer(buffer))
        }
        pub fn command(&self) -> Result<Command> {
            self.queue
                .commandBuffer()
                .map(|raw| Command {
                    raw,
                    compute: RefCell::new(None),
                })
                .ok_or(ExecutorError::BackendFailure(
                    "Metal command buffer creation failed",
                ))
        }
        pub fn dispatch(
            &self,
            command: &Command,
            kernel: Kernel,
            buffers: &[&Buffer],
            params: &[u32],
            geometry: Geometry,
            pages: &[crate::kv::Access<'_>],
        ) -> Result<()> {
            let pipeline = self
                .pipelines
                .get(&kernel)
                .ok_or(ExecutorError::BackendFailure("Metal pipeline missing"))?;
            let mut compute = command.compute.borrow_mut();
            if compute.is_none() {
                *compute = Some(command.raw.computeCommandEncoder().ok_or(
                    ExecutorError::BackendFailure("Metal compute encoder creation failed"),
                )?);
            }
            let encoder = compute.as_ref().ok_or(ExecutorError::BackendFailure(
                "Metal compute encoder missing",
            ))?;
            encoder.setComputePipelineState(&pipeline.raw);
            // SAFETY: the finite operation's checked geometry establishes every
            // shader access bound. The batch retains the immutable directories
            // bound directly and every page accessed through their GPU addresses.
            // useResource declares those indirect hazards to Metal. setBytes copies
            // the immutable parameter or descriptor array before returning.
            let param_index = if kernel == Kernel::KvAppendInt8Indirect {
                10
            } else {
                8
            };
            unsafe {
                for access in pages {
                    let usage = if access.write {
                        MTLResourceUsage::Write
                    } else {
                        MTLResourceUsage::Read
                    };
                    for page in access.pages() {
                        encoder.useResource_usage(ProtocolObject::from_ref(&*page.raw.0), usage);
                    }
                }
                for (index, buffer) in buffers.iter().enumerate() {
                    encoder.setBuffer_offset_atIndex(Some(&buffer.0), 0, index);
                }
                // All declared slots must be bound, even those the descriptor
                // table never selects. Only retain each real destination once.
                if kernel == Kernel::KvAppendInt8Indirect {
                    for index in buffers.len()..param_index {
                        encoder.setBuffer_offset_atIndex(Some(&buffers[2].0), 0, index);
                    }
                }
                encoder.setBytes_length_atIndex(
                    NonNull::from(params).cast(),
                    std::mem::size_of_val(params),
                    param_index,
                );
                match geometry {
                    Geometry::Linear(threads) => {
                        encoder.dispatchThreads_threadsPerThreadgroup(
                            MTLSize {
                                width: threads,
                                height: 1,
                                depth: 1,
                            },
                            MTLSize {
                                width: pipeline.caps.max_threads.min(256),
                                height: 1,
                                depth: 1,
                            },
                        );
                    }
                    other => {
                        let (groups, threads) = threadgroup_dispatch(other);
                        encoder.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize {
                                width: groups[0],
                                height: groups[1],
                                depth: groups[2],
                            },
                            MTLSize {
                                width: threads,
                                height: 1,
                                depth: 1,
                            },
                        );
                    }
                }
            }
            Ok(())
        }
        #[allow(clippy::unused_self)] // Common bridge API also supports the non-macOS stub.
        pub fn copy(
            &self,
            command: &Command,
            output: &Buffer,
            input: &Buffer,
            length: usize,
        ) -> Result<()> {
            command.end_compute();
            let encoder = command
                .raw
                .blitCommandEncoder()
                .ok_or(ExecutorError::BackendFailure(
                    "Metal blit encoder creation failed",
                ))?;
            // SAFETY: callers checked distinct storage and both byte extents.
            unsafe {
                encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    &input.0, 0, &output.0, 0, length,
                );
            }
            encoder.endEncoding();
            Ok(())
        }
    }
    impl Command {
        fn end_compute(&self) {
            if let Some(encoder) = self.compute.borrow_mut().take() {
                encoder.endEncoding();
            }
        }
        pub fn commit(&self) {
            self.end_compute();
            self.raw.commit();
        }
        pub fn poll(&self) -> Option<Result<()>> {
            match self.raw.status() {
                MTLCommandBufferStatus::Completed => Some(Ok(())),
                MTLCommandBufferStatus::Error => Some(Err(ExecutorError::BackendFailure(
                    "Metal command execution failed",
                ))),
                _ => None,
            }
        }
    }
    impl Drop for Command {
        fn drop(&mut self) {
            self.end_compute();
        }
    }
    impl Buffer {
        pub fn gpu_address(&self) -> Result<u64> {
            // Only packed KV pages reach this path. Reservation requires the
            // pipelines gated on macOS 13 and Tier 2 in library::load.
            let address = self.0.gpuAddress();
            if address == 0 || address.checked_add(self.0.length() as u64).is_none() {
                return Err(ExecutorError::Unsupported(
                    "invalid Metal buffer GPU address",
                ));
            }
            Ok(address)
        }
        pub fn read_completed(&self, length: usize, command: &Command) -> Result<Vec<u8>> {
            match command.poll() {
                Some(Ok(())) => {}
                Some(Err(error)) => return Err(error),
                None => {
                    return Err(ExecutorError::BackendFailure(
                        "Metal readback precedes completion",
                    ));
                }
            }
            if length > self.0.length() {
                return Err(ExecutorError::OutOfBounds(
                    "Metal readback exceeds allocation",
                ));
            }
            // SAFETY: this allocation is private readback staging. The only writer
            // was the snapshot blit, whose command is confirmed complete; future
            // commands cannot reference this allocation. length <= allocation.
            let bytes = unsafe {
                std::slice::from_raw_parts(self.0.contents().as_ptr().cast::<u8>(), length)
            };
            Ok(bytes.to_vec())
        }
    }
}
#[cfg(target_os = "macos")]
pub use native::*;

#[cfg(not(target_os = "macos"))]
// Match the real native bridge signatures while rejecting construction on other targets.
#[allow(clippy::unused_self, clippy::unnecessary_wraps)]
mod unsupported {
    use super::{ExecutorError, Geometry, Kernel, PipelineCaps, Result};
    pub struct Device;
    pub struct Buffer;
    pub struct Command;
    fn unavailable<T>() -> Result<T> {
        Err(ExecutorError::Unsupported("native Metal requires macOS"))
    }
    impl Device {
        pub fn new() -> Result<Self> {
            unavailable()
        }
        pub fn info(&self) -> (String, u64, u64) {
            (String::new(), 0, 0)
        }
        pub fn pipeline_caps(&self, _: Kernel) -> Result<PipelineCaps> {
            unavailable()
        }
        pub fn validate_dispatch(&self, _: Kernel, _: Geometry) -> Result<()> {
            unavailable()
        }
        pub fn allocate(&self, _: usize, _: Option<&[u8]>, _: bool) -> Result<Buffer> {
            unavailable()
        }
        pub fn command(&self) -> Result<Command> {
            unavailable()
        }
        pub fn dispatch(
            &self,
            _: &Command,
            _: Kernel,
            _: &[&Buffer],
            _: &[u32],
            _: Geometry,
            _: &[crate::kv::Access<'_>],
        ) -> Result<()> {
            unavailable()
        }
        pub fn copy(&self, _: &Command, _: &Buffer, _: &Buffer, _: usize) -> Result<()> {
            unavailable()
        }
    }
    impl Command {
        pub fn commit(&self) {}
        pub fn poll(&self) -> Option<Result<()>> {
            Some(unavailable())
        }
    }
    impl Buffer {
        pub fn gpu_address(&self) -> Result<u64> {
            unavailable()
        }
        pub fn read_completed(&self, _: usize, _: &Command) -> Result<Vec<u8>> {
            unavailable()
        }
    }
}
#[cfg(not(target_os = "macos"))]
pub use unsupported::*;
