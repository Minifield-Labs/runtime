//! Flat physical page references and a versioned Metal 3 address directory.
//! Growth replaces the directory, never an existing page.
use crate::{Allocation, Bucket, Kernel, MetalBackend, MetalBuffer, p, packed::Geometry};
use minifield_engine_api::{
    AllocationClass, DType, ExecutorError, GqaSpec, InferenceOps, KV_PAGE_ROWS, KvBacking,
    KvLayout, KvOps, KvOptions, KvRead, KvSlot, KvStats, KvWrite, Result, Shape,
    VerificationStatus,
};
use std::{
    cell::{Ref, RefCell},
    rc::Rc,
};

pub(super) const KERNELS: [Kernel; 4] = [
    Kernel::KvAppendInt8,
    Kernel::KvAppendInt8Indirect,
    Kernel::KvCopyRange,
    Kernel::AttentionFlashInt8,
];

pub(crate) const MAX_WRITES: usize = 8;
const DESCRIPTOR_WORDS: usize = 8;
pub(crate) const TABLE_WORDS: usize = MAX_WRITES * DESCRIPTOR_WORDS;

#[derive(Default)]
struct Pool(RefCell<Pages>);

#[derive(Default)]
struct Pages {
    entries: Vec<Rc<Allocation>>,
    directory: Option<MetalBuffer>,
}

pub(super) struct Access<'a> {
    pub(super) slot: &'a KvSlot,
    pub(super) write: bool,
    backing: Ref<'a, Pages>,
}

impl Access<'_> {
    pub(super) fn pages(&self) -> &[Rc<Allocation>] {
        // A destination can share its prefix with a read-only source in
        // this very dispatch. Never declare those pages writable to Metal.
        let first = if self.write {
            self.slot.protected_rows() / KV_PAGE_ROWS
        } else {
            0
        };
        // A live branch can keep more pages protected than remain after a trim.
        self.backing
            .entries
            .get(first as usize..)
            .unwrap_or_default()
    }

    fn directory(&self) -> Result<&MetalBuffer> {
        self.backing
            .directory
            .as_ref()
            .ok_or(ExecutorError::OutOfBounds("Metal KV pool has no backing"))
    }
}

impl Pool {
    fn access<'a>(&'a self, slot: &'a KvSlot, write: bool) -> Access<'a> {
        Access {
            slot,
            write,
            backing: self.0.borrow(),
        }
    }
}

fn groups(layout: KvLayout) -> usize {
    (layout.kv_heads() * layout.groups()) as usize
}

// Mirrors KvDescriptor in kv.metal. Layer offsets are relative to a page.
fn descriptor(w: KvWrite<'_>, binding: u32) -> Result<[u32; DESCRIPTOR_WORDS]> {
    let l = w.slot.layout();
    Ok([
        l.head_dim(),
        l.kv_heads(),
        l.capacity(),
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

    fn grow_pages(&self, pages: &mut Pages, layout: KvLayout, count: u32) -> Result<()> {
        let old = pages.entries.len();
        let additional = count as usize - old;
        // The current directory and all in-flight versions are still charged.
        self.device.reap();
        let live = self.device.accounting.borrow().report.total_owned_bytes()?;
        let with_pages = live
            .checked_add(layout.page_bytes() * additional as u64)
            .ok_or(ExecutorError::Overflow("Metal KV growth overflows"))?;
        let bytes = u64::from(count) * 8;
        self.device.limits.validate_allocation(bytes, with_pages)?;
        let length = usize::try_from(bytes).map_err(|_| {
            ExecutorError::ResourceLimit("Metal KV directory exceeds address space")
        })?;
        let mut addresses = Vec::new();
        addresses
            .try_reserve_exact(length)
            .map_err(|_| ExecutorError::ResourceLimit("Metal KV directory staging failed"))?;
        pages
            .entries
            .try_reserve(additional)
            .map_err(|_| ExecutorError::ResourceLimit("Metal KV page reservation failed"))?;
        let result = (|| {
            for _ in 0..additional {
                pages.entries.push(self.device.alloc(
                    layout.page_bytes(),
                    Bucket::Classified(AllocationClass::Cache),
                    None,
                    false,
                )?);
            }
            for page in &pages.entries {
                addresses.extend_from_slice(&page.raw.gpu_address()?.to_le_bytes());
            }
            self.allocate(
                Shape::new(&[bytes])?,
                DType::U8,
                AllocationClass::Cache,
                Some(&addresses),
            )
        })();
        match result {
            Ok(directory) => {
                pages.directory = Some(directory);
                Ok(())
            }
            Err(error) => {
                pages.entries.truncate(old);
                Err(error)
            }
        }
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
        p(layout.page_bytes())?;
        self.device
            .limits
            .validate_allocation(layout.page_bytes(), 0)?;
        for kernel in KERNELS {
            self.device
                .raw
                .validate_dispatch(kernel, Geometry::Simd32([1; 3]))?;
        }
        KvSlot::new(self.lease(), layout, Pool::default())
    }

    fn reserve_branch(&self, src: &KvSlot, base: u32, options: KvOptions) -> Result<KvSlot> {
        let source = self.kv_pool(src)?;
        let shared = src.validate_branch(base)?;
        let dst = self.reserve(src.layout(), options)?;
        let pool = self.kv_pool(&dst)?;
        let count = shared / KV_PAGE_ROWS;
        {
            let mut pages = pool.0.borrow_mut();
            pages
                .entries
                .try_reserve_exact(count as usize)
                .map_err(|_| {
                    ExecutorError::ResourceLimit("Metal KV shared page reservation failed")
                })?;
            pages
                .entries
                .extend_from_slice(&source.0.borrow().entries[..count as usize]);
            self.grow_pages(&mut pages, src.layout(), count)?;
        }
        dst.commit_resize(shared, pool);
        dst.share_prefix(src, shared, pool)?;
        Ok(dst)
    }

    fn resize(&self, slot: &KvSlot, rows: u32) -> Result<()> {
        let pool = self.kv_pool(slot)?;
        let layout = slot.layout();
        layout.bytes_for_rows(rows)?;
        let count = rows.div_ceil(KV_PAGE_ROWS);
        let mut pages = pool.0.borrow_mut();
        if count == 0 {
            *pages = Pages::default();
        } else if count as usize > pages.entries.len() {
            self.grow_pages(&mut pages, layout, count)?;
        } else {
            // Never allocate on trim. The unreachable directory suffix is
            // replaced before regrowth can expose a different page address.
            pages.entries.truncate(count as usize);
        }
        slot.commit_resize(rows, pool);
        Ok(())
    }

    fn copy_range(&self, src: &KvSlot, dst: &KvSlot, start: u32, rows: u32) -> Result<()> {
        let from = self.kv_pool(src)?;
        let to = self.kv_pool(dst)?;
        let first = src.copy_start(dst, start, rows)?;
        let tail = rows - (first - start);
        if tail != 0 {
            let l = src.layout();
            let access = [to.access(dst, true), from.access(src, false)];
            self.device.encode_with_pages(
                Kernel::KvCopyRange,
                &[access[0].directory()?, access[1].directory()?],
                &[
                    l.head_dim(),
                    l.kv_heads(),
                    l.capacity(),
                    p(l.layer_bytes())?,
                    first,
                ],
                Geometry::Simd32([groups(l), tail as usize, l.layers() as usize]),
                &access,
            )?;
        }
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
        let access = pool.access(write.slot, true);
        self.device.encode_with_pages(
            Kernel::KvAppendInt8,
            &[keys, values, access.directory()?],
            &descriptor(write, 0)?,
            Geometry::Simd32([groups(write.slot.layout()), write.rows as usize, 1]),
            std::slice::from_ref(&access),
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
        let mut destinations = Vec::with_capacity(writes.len());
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
                destinations.push(pools[i].access(w.slot, true));
                p((destinations.len() - 1) as u64)?
            };
            let start = i * DESCRIPTOR_WORDS;
            table[start..start + DESCRIPTOR_WORDS].copy_from_slice(&descriptor(*w, binding)?);
            rows = rows.max(w.rows);
        }
        let mut buffers = [keys; MAX_WRITES + 2];
        buffers[1] = values;
        for (target, access) in buffers[2..].iter_mut().zip(&destinations) {
            *target = access.directory()?;
        }
        let grid = [groups(writes[0].slot.layout()), rows as usize, writes.len()];
        self.device.encode_with_pages(
            Kernel::KvAppendInt8Indirect,
            &buffers[..2 + destinations.len()],
            &table,
            Geometry::Simd32(grid),
            &destinations,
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
        self.attend_int8(out, query, read, spec, None)
    }

    fn decode_int8_row(
        &self,
        out: &mut MetalBuffer,
        [query, key, value]: [&MetalBuffer; 3],
        write: KvWrite<'_>,
        read: KvRead<'_>,
        spec: GqaSpec,
        _status: &mut VerificationStatus,
    ) -> Result<()> {
        self.attend_int8(out, query, read, spec, Some((write, [key, value])))
    }

    fn stats(&self, slot: &KvSlot) -> Result<KvStats> {
        let pool = self.kv_pool(slot)?;
        let backed_rows = slot.backed_rows();
        let payload_bytes = slot.layout().bytes_for_rows(backed_rows)?;
        let pages = pool.0.borrow();
        let physical_bytes = pages.entries.len() as u64 * slot.layout().page_bytes();
        Ok(KvStats {
            backing: KvBacking::Metal,
            capacity_bytes: slot.layout().capacity_bytes(),
            virtual_bytes: 0,
            payload_bytes,
            physical_bytes,
            table_bytes: pages.directory.as_ref().map_or(0, |b| b.allocation.bytes),
            padding_bytes: physical_bytes - payload_bytes,
            backed_rows,
        })
    }
}

impl MetalBackend {
    fn attend_int8(
        &self,
        out: &MetalBuffer,
        query: &MetalBuffer,
        read: KvRead<'_>,
        spec: GqaSpec,
        append: Option<(KvWrite<'_>, [&MetalBuffer; 2])>,
    ) -> Result<()> {
        let pool = self.kv_pool(read.slot)?;
        self.check(query, DType::F32)?;
        let output = out.descriptor.layout.shape();
        self.output(out, output)?;
        Self::distinct(out, &[query])?;
        let input = query.descriptor.layout.shape();
        if let Some((write, kv)) = append {
            read.append_for_decode(self, write, kv, [input, output], spec)?;
        } else {
            read.validate(input, output, spec)?;
        }
        let l = read.slot.layout();
        let heads = spec.query_heads().heads();
        let words = [
            l.head_dim(),
            l.kv_heads(),
            l.capacity(),
            p(l.layer_bytes() * u64::from(read.layer))?,
            read.query_start,
            read.query_offset,
            read.rows,
            read.output_offset,
            heads,
            spec.window_size().unwrap_or(0),
        ];
        let access = pool.access(read.slot, false);
        self.device.encode_with_pages(
            Kernel::AttentionFlashInt8,
            &[out, query, access.directory()?],
            &words,
            Geometry::Simd32([
                heads as usize,
                read.rows as usize,
                l.head_dim().div_ceil(256) as usize,
            ]),
            std::slice::from_ref(&access),
        )
    }
}
