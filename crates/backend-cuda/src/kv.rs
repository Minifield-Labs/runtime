//! Packed causal KV. The VMM owner retains each referenced table and mapping
//! through stream retirement, including tables reached only through descriptors.

use crate::{CudaBackend, CudaBuffer, kernels::Kernel, p, product};
use minifield_engine_api::{
    DType, ExecutorError, GqaSpec, KvLayout, KvOps, KvOptions, KvRead, KvSlot, KvStats, KvWrite,
    Result, VerificationStatus,
};

fn append_warps(layout: KvLayout, rows: u32) -> Result<u32> {
    p(product(
        u64::from(rows),
        u64::from(layout.kv_heads()) * u64::from(layout.head_dim() / 64),
    )?)
}

impl CudaBackend {
    fn validate_kv_inputs(
        &self,
        writes: &[KvWrite<'_>],
        keys: &CudaBuffer,
        values: &CudaBuffer,
    ) -> Result<()> {
        self.check(keys, DType::F32)?;
        self.check(values, DType::F32)?;
        if keys.descriptor.allocation == values.descriptor.allocation {
            return Err(ExecutorError::InvalidArgument("CUDA KV inputs alias"));
        }
        KvWrite::validate_batch(
            writes,
            keys.descriptor.layout.shape(),
            values.descriptor.layout.shape(),
        )
    }
}

impl KvOps<CudaBuffer> for CudaBackend {
    fn reserve(&self, layout: KvLayout, options: KvOptions) -> Result<KvSlot> {
        self.reserve_kv(layout, options)
    }

    fn reserve_branch(&self, src: &KvSlot, base: u32, options: KvOptions) -> Result<KvSlot> {
        self.reserve_kv_branch(src, base, options)
    }

    fn resize(&self, slot: &KvSlot, rows: u32) -> Result<()> {
        self.resize_kv(slot, rows)
    }

    fn copy_range(&self, src: &KvSlot, dst: &KvSlot, start: u32, rows: u32) -> Result<()> {
        self.copy_kv_range(src, dst, start, rows)
    }

    fn stats(&self, slot: &KvSlot) -> Result<KvStats> {
        self.kv_stats(slot)
    }

    fn kv_append_int8(
        &self,
        write: KvWrite<'_>,
        keys: &CudaBuffer,
        values: &CudaBuffer,
    ) -> Result<()> {
        self.validate_kv_inputs(std::slice::from_ref(&write), keys, values)?;
        let layout = write.slot.layout();
        let warps = append_warps(layout, write.rows)?;
        if self.graph_control().is_some() {
            // Recording only describes the write. The graph commits it after
            // successful enqueue, both on capture and on every replay.
            return self.graph_kv_append(write, |table, control| {
                self.device.launch(
                    Kernel::GreedyKvAppendInt8,
                    &[keys, values, table, control],
                    &[
                        warps,
                        layout.kv_heads(),
                        layout.head_dim(),
                        layout.capacity(),
                        write.layer,
                    ],
                    [warps.div_ceil(4), 1, 1],
                    [128, 1, 1],
                    0,
                )
            });
        }
        let storage = self.kv_storage(write.slot)?;
        self.with_kv_pins(|| {
            let table = self.kv_table(write.slot, write.slot.backed_rows())?;
            self.device.launch(
                Kernel::KvAppendInt8,
                &[keys, values, &table],
                &[
                    warps,
                    layout.kv_heads(),
                    layout.head_dim(),
                    layout.capacity(),
                    write.layer,
                    write.start,
                    write.input_offset,
                ],
                [warps.div_ceil(4), 1, 1],
                [128, 1, 1],
                0,
            )
        })?;
        write.commit(storage);
        Ok(())
    }

    fn kv_append_int8_indirect(
        &self,
        writes: &[KvWrite<'_>],
        keys: &CudaBuffer,
        values: &CudaBuffer,
    ) -> Result<()> {
        if self.graph_control().is_some() {
            let [write] = writes else {
                return Err(ExecutorError::InvalidArgument(
                    "CUDA graph requires one KV write",
                ));
            };
            return self.kv_append_int8(*write, keys, values);
        }
        self.validate_kv_inputs(writes, keys, values)?;
        for write in writes {
            self.kv_storage(write.slot)?;
        }
        let layout = writes[0].slot.layout();
        let count = u32::try_from(writes.len())
            .map_err(|_| ExecutorError::ResourceLimit("CUDA KV write count exceeds u32"))?;
        let total = writes.iter().try_fold(0_u32, |n, w| {
            n.checked_add(w.rows)
                .ok_or(ExecutorError::Overflow("CUDA KV row count overflows"))
        })?;
        let warps = append_warps(layout, total)?;
        // Sorted row prefixes let a warp find its write without padding every
        // slot to the longest append or uploading one record per input row.
        let mut descriptors = Vec::new();
        descriptors
            .try_reserve_exact(writes.len().checked_mul(7).ok_or(ExecutorError::Overflow(
                "CUDA KV descriptor count overflows",
            ))?)
            .map_err(|_| {
                ExecutorError::ResourceLimit("CUDA KV descriptors exceed host capacity")
            })?;
        self.with_kv_pins(|| {
            let mut first = 0;
            for write in writes {
                let table = self.kv_table(write.slot, write.slot.backed_rows())?;
                let [lo, hi] = self.kv_table_words(&table)?;
                descriptors.extend_from_slice(&[
                    first,
                    lo,
                    hi,
                    write.slot.layout().capacity(),
                    write.layer,
                    write.start,
                    write.input_offset,
                ]);
                first += write.rows;
            }
            let records = self.stage_u32(&descriptors)?;
            self.device.launch(
                Kernel::KvAppendInt8Indirect,
                &[keys, values, &records],
                &[warps, layout.kv_heads(), layout.head_dim(), count],
                [warps.div_ceil(4), 1, 1],
                [128, 1, 1],
                0,
            )
        })?;
        for write in writes {
            write.commit(self.kv_storage(write.slot)?);
        }
        Ok(())
    }

    fn causal_gqa_int8(
        &self,
        out: &mut CudaBuffer,
        query: &CudaBuffer,
        read: KvRead<'_>,
        spec: GqaSpec,
    ) -> Result<()> {
        self.attend_int8(out, query, read, spec, None)
    }

    fn decode_int8_row(
        &self,
        out: &mut CudaBuffer,
        [query, key, value]: [&CudaBuffer; 3],
        write: KvWrite<'_>,
        read: KvRead<'_>,
        spec: GqaSpec,
        _status: &mut VerificationStatus,
    ) -> Result<()> {
        self.attend_int8(out, query, read, spec, Some((write, [key, value])))
    }
}

impl CudaBackend {
    fn attend_int8(
        &self,
        out: &CudaBuffer,
        query: &CudaBuffer,
        read: KvRead<'_>,
        spec: GqaSpec,
        append: Option<(KvWrite<'_>, [&CudaBuffer; 2])>,
    ) -> Result<()> {
        self.check(query, DType::F32)?;
        let shape = out.descriptor.layout.shape();
        self.output(out, shape)?;
        Self::distinct(out, &[query])?;
        let tracing = self.graph_control().is_some();
        let query_shape = query.descriptor.layout.shape();
        if let Some((write, kv)) = append {
            read.append_for_decode(self, write, kv, [query_shape, shape], spec)?;
        } else if tracing {
            read.validate_pending_append(query_shape, shape, spec)?;
        } else {
            read.validate(query_shape, shape, spec)?;
        }
        let layout = read.slot.layout();
        let heads = spec.query_heads().heads();
        let warps = p(u64::from(read.rows) * u64::from(heads))?;
        let mut words = [
            warps,
            layout.kv_heads(),
            layout.head_dim(),
            layout.capacity(),
            read.layer,
            0,
            heads,
            spec.window_size().unwrap_or(0),
            read.query_offset,
            read.output_offset,
            0,
        ];
        if tracing {
            // The control position determines both ends of the visible range.
            return self.graph_kv_attention(read, spec, |table, control| {
                self.device.launch(
                    Kernel::GreedyAttentionFlashInt8,
                    &[out, query, table, control],
                    &words,
                    [warps.div_ceil(4), 1, 1],
                    [128, 1, 1],
                    0,
                )
            });
        }
        words[5] = read.query_start;
        words[10] = read.first_visible;
        self.with_kv_pins(|| {
            let table = self.kv_table(read.slot, read.slot.backed_rows())?;
            self.device.launch(
                Kernel::AttentionFlashInt8,
                &[out, query, &table],
                &words,
                [warps.div_ceil(4), 1, 1],
                [128, 1, 1],
                0,
            )
        })
    }
}

#[cfg(all(test, target_os = "linux"))]
const KV_BACKING: minifield_engine_api::KvBacking = minifield_engine_api::KvBacking::CudaStatic;

#[cfg(all(test, target_os = "linux"))]
fn reserve_for_test(gpu: &CudaBackend, layout: KvLayout, options: KvOptions) -> Result<KvSlot> {
    gpu.reserve_static_kv(layout, options)
}

#[cfg(all(test, target_os = "linux"))]
fn cuda() -> CudaBackend {
    CudaBackend::new(
        77,
        minifield_engine_api::ResourceLimits {
            max_allocation_bytes: 64 << 20,
            max_total_bytes: 256 << 20,
            max_pending_operations: 64,
        },
    )
    .unwrap_or_else(|err| panic!("CUDA initialization: {err}"))
}

#[cfg(all(test, target_os = "linux"))]
fn wait<C: minifield_engine_api::InferenceCompletion>(mut completion: C) -> C::Output {
    use minifield_engine_api::CompletionPoll;
    let start = std::time::Instant::now();
    loop {
        match completion.poll_step() {
            CompletionPoll::Ready(result) => {
                return result.unwrap_or_else(|err| panic!("CUDA completion: {err}"));
            }
            CompletionPoll::Pending => {
                assert!(start.elapsed().as_secs() < 20, "CUDA completion deadline");
                std::thread::yield_now();
            }
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
#[path = "../tests/parity/kv.rs"]
mod static_kv;
