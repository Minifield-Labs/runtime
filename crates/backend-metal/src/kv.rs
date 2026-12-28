//! A slot owns a stable page-major pool between its first and last live row.
//! Only a divergent branch copies packed rows; ordinary growth never moves KV.
use crate::{Kernel, MetalBackend, MetalBuffer, p, packed::Geometry};
use minifield_engine_api::{
    AllocationClass, DType, ExecutorError, GqaSpec, InferenceOps, KvBacking, KvLayout, KvOps,
    KvOptions, KvRead, KvSlot, KvStats, KvWrite, Result, Shape,
};
use std::cell::{Ref, RefCell};

pub(crate) const MAX_WRITES: usize = 8;
const DESCRIPTOR_WORDS: usize = 9;
pub(crate) const TABLE_WORDS: usize = MAX_WRITES * DESCRIPTOR_WORDS;

#[derive(Default)]
struct Pool(RefCell<Option<MetalBuffer>>);

impl Pool {
    fn buffer(&self) -> Result<Ref<'_, MetalBuffer>> {
        Ref::filter_map(self.0.borrow(), Option::as_ref)
            .map_err(|_| ExecutorError::OutOfBounds("Metal KV pool has no backing"))
    }
}

fn groups(layout: KvLayout) -> usize {
    (layout.kv_heads() * layout.groups()) as usize
}

// Mirrors KvDescriptor in kv.metal. The page stride and layer base are byte
// offsets. The pool byte extent was narrowed at reservation.
fn descriptor(w: KvWrite<'_>, binding: u32) -> Result<[u32; DESCRIPTOR_WORDS]> {
    let l = w.slot.layout();
    Ok([
        l.head_dim(),
        l.kv_heads(),
        l.capacity(),
        p(l.page_bytes())?,
        p(l.layer_bytes() * u64::from(w.layer))?,
        w.start,
        w.input_offset,
        w.rows,
        binding,
    ])
}

impl MetalBackend {
    fn kv_pool<'a>(&self, slot: &'a KvSlot) -> Result<&'a Pool> {
        slot.storage::<Pool>(&self.lease())
    }

    fn validate_append(
        &self,
        writes: &[KvWrite<'_>],
        keys: &MetalBuffer,
        values: &MetalBuffer,
    ) -> Result<()> {
        self.check(keys, DType::F32)?;
        self.check(values, DType::F32)?;
        Self::distinct(keys, &[values])?;
        KvWrite::validate_batch(
            writes,
            keys.descriptor.layout.shape(),
            values.descriptor.layout.shape(),
        )
    }
}

impl KvOps<MetalBuffer> for MetalBackend {
    fn reserve(&self, layout: KvLayout, options: KvOptions) -> Result<KvSlot> {
        options.validate_packed()?;
        p(layout.capacity_bytes())?;
        self.device
            .limits
            .validate_allocation(layout.capacity_bytes(), 0)?;
        for kernel in [
            Kernel::KvAppendInt8,
            Kernel::KvAppendInt8Indirect,
            Kernel::KvCopyRange,
            Kernel::AttentionFlashInt8,
        ] {
            self.device
                .raw
                .validate_dispatch(kernel, Geometry::Simd32([1; 3]))?;
        }
        KvSlot::new(self.lease(), layout, Pool::default())
    }

    fn resize(&self, slot: &KvSlot, rows: u32) -> Result<()> {
        let pool = self.kv_pool(slot)?;
        let layout = slot.layout();
        layout.bytes_for_rows(rows)?;
        let mut backing = pool.0.borrow_mut();
        if rows == 0 {
            *backing = None;
        } else if backing.is_none() {
            *backing = Some(self.allocate_uninit(
                Shape::new(&[layout.capacity_bytes()])?,
                DType::U8,
                AllocationClass::Cache,
            )?);
        }
        slot.commit_resize(rows, pool);
        Ok(())
    }

    fn copy_range(&self, src: &KvSlot, dst: &KvSlot, start: u32, rows: u32) -> Result<()> {
        let from = self.kv_pool(src)?;
        let to = self.kv_pool(dst)?;
        src.validate_copy(dst, start, rows)?;
        let l = src.layout();
        self.device.encode(
            Kernel::KvCopyRange,
            &[&*to.buffer()?, &*from.buffer()?],
            &[
                l.head_dim(),
                l.kv_heads(),
                l.capacity(),
                p(l.page_bytes())?,
                p(l.layer_bytes())?,
                start,
            ],
            Geometry::Simd32([groups(l), rows as usize, l.layers() as usize]),
        )?;
        dst.commit_copy(start, rows, to);
        Ok(())
    }

    fn kv_append_int8(
        &self,
        write: KvWrite<'_>,
        keys: &MetalBuffer,
        values: &MetalBuffer,
    ) -> Result<()> {
        let pool = self.kv_pool(write.slot)?;
        self.validate_append(std::slice::from_ref(&write), keys, values)?;
        self.device.encode(
            Kernel::KvAppendInt8,
            &[keys, values, &*pool.buffer()?],
            &descriptor(write, 0)?,
            Geometry::Simd32([groups(write.slot.layout()), write.rows as usize, 1]),
        )?;
        write.commit(pool);
        Ok(())
    }

    fn kv_append_int8_indirect(
        &self,
        writes: &[KvWrite<'_>],
        keys: &MetalBuffer,
        values: &MetalBuffer,
    ) -> Result<()> {
        if writes.len() > MAX_WRITES {
            return Err(ExecutorError::ResourceLimit(
                "Metal KV indirect table exceeds eight writes",
            ));
        }
        self.validate_append(writes, keys, values)?;
        let mut table = [0; TABLE_WORDS];
        // Batch validation guarantees a nonempty list with a common head shape.
        let mut pools = [self.kv_pool(writes[0].slot)?; MAX_WRITES];
        let mut destinations: [Option<Ref<'_, MetalBuffer>>; MAX_WRITES] =
            std::array::from_fn(|_| None);
        let mut bindings = 0;
        let mut rows = 0;
        for (i, w) in writes.iter().enumerate() {
            if i > 0 {
                pools[i] = self.kv_pool(w.slot)?;
            }
            let binding = if let Some(previous) = writes[..i]
                .iter()
                .position(|other| other.slot.same_slot(w.slot))
            {
                table[previous * DESCRIPTOR_WORDS + DESCRIPTOR_WORDS - 1]
            } else {
                destinations[bindings] = Some(pools[i].buffer()?);
                bindings += 1;
                p((bindings - 1) as u64)?
            };
            let start = i * DESCRIPTOR_WORDS;
            table[start..start + DESCRIPTOR_WORDS].copy_from_slice(&descriptor(*w, binding)?);
            rows = rows.max(w.rows);
        }
        let mut buffers = [keys; MAX_WRITES + 2];
        buffers[1] = values;
        for (target, buffer) in buffers[2..].iter_mut().zip(destinations.iter().flatten()) {
            *target = buffer;
        }
        let grid = [groups(writes[0].slot.layout()), rows as usize, writes.len()];
        self.device.encode(
            Kernel::KvAppendInt8Indirect,
            &buffers[..2 + bindings],
            &table,
            Geometry::Simd32(grid),
        )?;
        for (w, pool) in writes.iter().zip(pools) {
            w.commit(pool);
        }
        Ok(())
    }

    fn causal_gqa_int8(
        &self,
        out: &mut MetalBuffer,
        query: &MetalBuffer,
        read: KvRead<'_>,
        spec: GqaSpec,
    ) -> Result<()> {
        let pool = self.kv_pool(read.slot)?;
        self.check(query, DType::F32)?;
        let output = out.descriptor.layout.shape();
        self.output(out, output)?;
        Self::distinct(out, &[query])?;
        read.validate(query.descriptor.layout.shape(), output, spec)?;
        let l = read.slot.layout();
        let heads = spec.query_heads().heads();
        let words = [
            l.head_dim(),
            l.kv_heads(),
            l.capacity(),
            p(l.page_bytes())?,
            p(l.layer_bytes() * u64::from(read.layer))?,
            read.query_start,
            read.query_offset,
            read.rows,
            read.output_offset,
            heads,
            spec.window_size().unwrap_or(0),
        ];
        self.device.encode(
            Kernel::AttentionFlashInt8,
            &[out, query, &*pool.buffer()?],
            &words,
            Geometry::Simd32([
                heads as usize,
                read.rows as usize,
                l.head_dim().div_ceil(256) as usize,
            ]),
        )
    }

    fn stats(&self, slot: &KvSlot) -> Result<KvStats> {
        let pool = self.kv_pool(slot)?;
        let backed_rows = slot.backed_rows();
        let payload_bytes = slot.layout().bytes_for_rows(backed_rows)?;
        let physical_bytes = pool.0.borrow().as_ref().map_or(0, |b| b.allocation.bytes);
        Ok(KvStats {
            backing: KvBacking::Metal,
            capacity_bytes: slot.layout().capacity_bytes(),
            virtual_bytes: 0,
            payload_bytes,
            physical_bytes,
            table_bytes: 0,
            padding_bytes: physical_bytes - payload_bytes,
            backed_rows,
        })
    }
}
