//! Page-backed CPU KV storage and a scalar, streaming packed GQA reference.

use super::{CpuBackend, CpuBuffer, dispatch::RowErrors, storage::check_finite};
use minifield_engine_api::{
    ExecutorError, GqaSpec, KV_GROUP_SIZE, KV_PAGE_ROWS, KvBacking, KvLayout, KvOps, KvOptions,
    KvRead, KvSlot, KvStats, KvWrite, Result, VerificationStatus,
};
use std::{cell::RefCell, rc::Rc};

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;

struct Pages {
    layout: KvLayout,
    buffers: RefCell<Vec<Rc<CpuBuffer>>>,
}

// Slot validation excludes every shared page before the first write. Never
// detach a page implicitly: that would bypass both admission and accounting.
fn private_bytes(page: &mut Rc<CpuBuffer>) -> Result<&mut [u8]> {
    let buffer = Rc::get_mut(page).ok_or(ExecutorError::BackendFailure(
        "CPU KV destination page is shared",
    ))?;
    Ok(&mut buffer.bytes)
}

// KvLayout checks that all byte offsets fit usize. Each allocation starts at
// a page boundary, so ask for the offsets relative to the first page.
struct Row {
    page: usize,
    codes: [usize; 2],
    scales: [usize; 2],
}

impl Row {
    #[allow(clippy::cast_possible_truncation)]
    fn new(layout: KvLayout, layer: u32, position: u32, head: u32) -> Result<Self> {
        let row = if layout.circular() {
            position % layout.capacity()
        } else {
            position
        };
        let offsets = layout.offsets(layer, row % KV_PAGE_ROWS, head)?;
        Ok(Self {
            page: (row / KV_PAGE_ROWS) as usize,
            codes: [offsets.k_codes as usize, offsets.v_codes as usize],
            scales: [offsets.k_scales as usize, offsets.v_scales as usize],
        })
    }
}

impl CpuBackend {
    fn pages<'a>(&self, slot: &'a KvSlot) -> Result<&'a Pages> {
        slot.storage::<Pages>(&self.lease())
    }
}

impl KvOps<CpuBuffer> for CpuBackend {
    fn reserve(&self, layout: KvLayout, options: KvOptions) -> Result<KvSlot> {
        self.check_submit()?;
        options.validate_packed()?;
        KvSlot::new(
            self.lease(),
            layout,
            Pages {
                layout,
                buffers: RefCell::default(),
            },
        )
    }

    fn reserve_branch(&self, src: &KvSlot, base: u32, options: KvOptions) -> Result<KvSlot> {
        let source = self.pages(src)?;
        let shared = src.validate_branch(base)?;
        let count = (shared / KV_PAGE_ROWS) as usize;
        let dst = self.reserve(source.layout, options)?;
        let storage = self.pages(&dst)?;
        {
            let mut pages = storage.buffers.borrow_mut();
            pages
                .try_reserve_exact(count)
                .map_err(|_| ExecutorError::ResourceLimit("CPU KV page list allocation failed"))?;
            pages.extend_from_slice(&source.buffers.borrow()[..count]);
        }
        dst.commit_resize(shared, storage);
        dst.share_prefix(src, shared, storage)?;
        Ok(dst)
    }

    fn resize(&self, slot: &KvSlot, rows: u32) -> Result<()> {
        let storage = self.pages(slot)?;
        let layout = storage.layout;
        let bytes = layout.bytes_for_rows(rows)?;
        let mut pages = storage.buffers.borrow_mut();
        let old = pages.len();
        let count = rows.div_ceil(KV_PAGE_ROWS) as usize;
        if count > old {
            self.check_submit()?;
            self.admit_cache_growth(
                layout.page_bytes(),
                bytes - old as u64 * layout.page_bytes(),
            )?;
            pages
                .try_reserve(count - old)
                .map_err(|_| ExecutorError::ResourceLimit("CPU KV page list allocation failed"))?;
            for _ in old..count {
                match self.allocate_cache_page(layout.page_bytes()) {
                    Ok(page) => pages.push(Rc::new(page)),
                    Err(error) => {
                        pages.truncate(old);
                        return Err(error);
                    }
                }
            }
        } else {
            pages.truncate(count);
        }
        slot.commit_resize(rows, storage);
        Ok(())
    }

    fn stats(&self, slot: &KvSlot) -> Result<KvStats> {
        let storage = self.pages(slot)?;
        let backed_rows = slot.backed_rows();
        let payload_bytes = storage.layout.bytes_for_rows(backed_rows)?;
        Ok(KvStats {
            backing: KvBacking::Cpu,
            capacity_bytes: storage.layout.capacity_bytes(),
            virtual_bytes: 0,
            payload_bytes,
            physical_bytes: payload_bytes,
            table_bytes: 0,
            padding_bytes: 0,
            backed_rows,
        })
    }

    fn copy_range(&self, src: &KvSlot, dst: &KvSlot, start: u32, rows: u32) -> Result<()> {
        self.check_submit()?;
        let source = self.pages(src)?;
        let target = self.pages(dst)?;
        let first = src.copy_start(dst, start, rows)?;
        let from = source.buffers.borrow();
        let mut to = target.buffers.borrow_mut();
        let layout = source.layout;
        for position in first..start + rows {
            for layer in 0..layout.layers() {
                for head in 0..layout.kv_heads() {
                    let row = Row::new(layout, layer, position, head)?;
                    let input = &from[row.page].bytes;
                    let output = private_bytes(&mut to[row.page])?;
                    for (offsets, len) in [
                        (row.codes, layout.head_dim() as usize),
                        (row.scales, 2 * layout.groups() as usize),
                    ] {
                        for offset in offsets {
                            output[offset..offset + len]
                                .copy_from_slice(&input[offset..offset + len]);
                        }
                    }
                }
            }
        }
        dst.commit_copy(start, rows, target);
        Ok(())
    }

    fn kv_append_int8(
        &self,
        write: KvWrite<'_>,
        keys: &CpuBuffer,
        values: &CpuBuffer,
    ) -> Result<()> {
        self.kv_append_int8_indirect(std::slice::from_ref(&write), keys, values)
    }

    fn kv_append_int8_indirect(
        &self,
        writes: &[KvWrite<'_>],
        keys: &CpuBuffer,
        values: &CpuBuffer,
    ) -> Result<()> {
        self.append_int8(writes, keys, values, &mut RowErrors::eager())
    }

    fn causal_gqa_int8(
        &self,
        out: &mut CpuBuffer,
        query: &CpuBuffer,
        read: KvRead<'_>,
        spec: GqaSpec,
    ) -> Result<()> {
        let storage = self.check_int8_read(out, query, read, spec, false)?;
        Self::attend_int8(storage, out, query, read, spec, &mut RowErrors::eager())
    }

    fn decode_int8_row(
        &self,
        out: &mut CpuBuffer,
        [query, key, value]: [&CpuBuffer; 3],
        write: KvWrite<'_>,
        read: KvRead<'_>,
        spec: GqaSpec,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        if write.rows != 1
            || write.start != read.query_start
            || write.layer != read.layer
            || !std::ptr::eq(write.slot, read.slot)
        {
            return Err(ExecutorError::InvalidArgument(
                "mismatched packed decode row",
            ));
        }
        let storage = self.check_int8_read(out, query, read, spec, true)?;
        self.append_int8(&[write], key, value, &mut RowErrors::qualified(status))?;
        if status.check(0).is_ok() {
            Self::attend_int8(
                storage,
                out,
                query,
                read,
                spec,
                &mut RowErrors::qualified(status),
            )?;
        }
        if status.check(0).is_err() {
            let width = spec.query_heads().heads() as usize * storage.layout.head_dim() as usize;
            let start = read.output_offset as usize * width;
            out.values[start..start + width].fill(0.);
        }
        Ok(())
    }
}

impl CpuBackend {
    fn append_int8(
        &self,
        writes: &[KvWrite<'_>],
        keys: &CpuBuffer,
        values: &CpuBuffer,
        errors: &mut RowErrors<'_>,
    ) -> Result<()> {
        self.check_submit()?;
        self.check_f32_layout(keys)?;
        self.check_f32_layout(values)?;
        if keys.descriptor.allocation == values.descriptor.allocation {
            return Err(ExecutorError::InvalidArgument("CPU KV inputs alias"));
        }
        KvWrite::validate_batch(
            writes,
            keys.descriptor.layout.shape(),
            values.descriptor.layout.shape(),
        )?;
        // At this threshold the rounded half becomes infinity. Check all
        // selected rows before changing even the first destination.
        for write in writes {
            let layout = self.pages(write.slot)?.layout;
            let width = layout.kv_heads() as usize * layout.head_dim() as usize;
            let start = write.input_offset as usize * width;
            let end = start + write.rows as usize * width;
            for input in [keys, values] {
                for x in &input.values[start..end] {
                    if !x.is_finite() {
                        return errors.reject(0, "CPU KV input contains a non-finite value");
                    }
                    if x.abs() >= 65520.0 * 127.0 {
                        return errors.reject_error(
                            0,
                            ExecutorError::InvalidArgument("CPU KV scale overflows binary16"),
                        );
                    }
                }
            }
        }
        for write in writes {
            let storage = self.pages(write.slot)?;
            let layout = storage.layout;
            let mut pages = storage.buffers.borrow_mut();
            let dim = layout.head_dim() as usize;
            for t in 0..write.rows {
                let input_row = (write.input_offset + t) as usize * layout.kv_heads() as usize;
                for head in 0..layout.kv_heads() {
                    let row = Row::new(layout, write.layer, write.start + t, head)?;
                    let base = (input_row + head as usize) * dim;
                    let page = private_bytes(&mut pages[row.page])?;
                    for (stream, input) in [keys, values].into_iter().enumerate() {
                        pack(
                            page,
                            row.codes[stream],
                            row.scales[stream],
                            &input.values[base..base + dim],
                        );
                    }
                }
            }
            write.commit(storage);
        }
        Ok(())
    }

    fn check_int8_read<'a>(
        &self,
        out: &CpuBuffer,
        query: &CpuBuffer,
        read: KvRead<'a>,
        spec: GqaSpec,
        pending: bool,
    ) -> Result<&'a Pages> {
        self.check_submit()?;
        let storage = self.pages(read.slot)?;
        self.check_f32_layout(query)?;
        self.check_output_layout(out, out.descriptor.layout.shape())?;
        if out.descriptor.allocation == query.descriptor.allocation {
            return Err(ExecutorError::InvalidArgument(
                "CPU KV output aliases query",
            ));
        }
        let input = query.descriptor.layout.shape();
        let output = out.descriptor.layout.shape();
        if pending {
            read.validate_pending_append(input, output, spec)?;
        } else {
            read.validate(input, output, spec)?;
        }
        Ok(storage)
    }

    #[allow(clippy::cast_precision_loss)]
    fn attend_int8(
        storage: &Pages,
        out: &mut CpuBuffer,
        query: &CpuBuffer,
        read: KvRead<'_>,
        spec: GqaSpec,
        errors: &mut RowErrors<'_>,
    ) -> Result<()> {
        let pages = storage.buffers.borrow();
        let dim = storage.layout.head_dim() as usize;
        let heads = spec.query_heads().heads();
        let width = heads as usize * dim;
        for (buffer, offset) in [(query, read.query_offset), (&*out, read.output_offset)] {
            let start = offset as usize * width;
            if let Err(error) =
                check_finite(&buffer.values[start..start + read.rows as usize * width])
            {
                return errors.reject_error(0, error);
            }
        }
        let scale = 1.0 / (dim as f32).sqrt();
        for t in 0..read.rows {
            let end = read.query_start + t + 1;
            let first = spec
                .window_size()
                .map_or(0, |window| end.saturating_sub(window));
            for h in 0..heads {
                let q_base = ((read.query_offset + t) as usize * heads as usize + h as usize) * dim;
                let out_base =
                    ((read.output_offset + t) as usize * heads as usize + h as usize) * dim;
                let q = &query.values[q_base..q_base + dim];
                let acc = &mut out.values[out_base..out_base + dim];
                acc.fill(0.0);
                let mut maximum = f32::NEG_INFINITY;
                let mut normalizer = 0.0;
                for position in first..end {
                    let row =
                        Row::new(storage.layout, read.layer, position, h / spec.group_size())?;
                    let page = &pages[row.page].bytes;
                    let mut dot = 0.0;
                    unpack(page, row.codes[0], row.scales[0], dim, |i, key| {
                        dot += q[i] * key;
                    });
                    let score = dot * scale;
                    if !score.is_finite() {
                        return errors.reject(0, "non-finite packed GQA score");
                    }
                    let (keep, weight) = if score > maximum {
                        let keep = (maximum - score).exp();
                        maximum = score;
                        (keep, 1.0)
                    } else {
                        (1.0, (score - maximum).exp())
                    };
                    normalizer = normalizer * keep + weight;
                    unpack(page, row.codes[1], row.scales[1], dim, |i, value| {
                        acc[i] = acc[i] * keep + weight * value;
                    });
                }
                for value in acc {
                    *value /= normalizer;
                    if !value.is_finite() {
                        return errors.reject(0, "non-finite packed GQA output");
                    }
                }
            }
        }
        Ok(())
    }
}

// Nonnegative scales only. Subnormals use units of 2^-24. For normals
// round discarded mantissa bits with ties to even, carrying into exponent.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn half_bits(value: f32) -> u16 {
    if value < f32::from_bits(113 << 23) {
        return (value * 16_777_216.0).round_ties_even() as u16;
    }
    let bits = value.to_bits() - (112 << 23);
    ((bits + 0xfff + ((bits >> 13) & 1)) >> 13) as u16
}

fn widen(bits: u16) -> f32 {
    match bits >> 10 {
        0 => f32::from(bits) / 16_777_216.0,
        31 => f32::NAN,
        _ => f32::from_bits((u32::from(bits) << 13) + (112 << 23)),
    }
}

const GROUP: usize = KV_GROUP_SIZE as usize;

#[allow(clippy::cast_possible_truncation)]
fn pack(page: &mut [u8], codes: usize, scales: usize, values: &[f32]) {
    for (group, input) in values.chunks_exact(GROUP).enumerate() {
        let max = input.iter().fold(0.0_f32, |m, x| m.max(x.abs()));
        let bits = half_bits(max / 127.0);
        let offset = scales + 2 * group;
        page[offset..offset + 2].copy_from_slice(&bits.to_le_bytes());
        let dest = &mut page[codes + group * GROUP..][..GROUP];
        let scale = widen(bits);
        if scale == 0.0 {
            dest.fill(0);
        } else {
            for (byte, x) in dest.iter_mut().zip(input) {
                let code = (x / scale).round().clamp(-127.0, 127.0) as i8;
                *byte = code.to_ne_bytes()[0];
            }
        }
    }
}

fn unpack(page: &[u8], codes: usize, scales: usize, dim: usize, mut visit: impl FnMut(usize, f32)) {
    for (group, bytes) in page[codes..codes + dim].chunks_exact(GROUP).enumerate() {
        let offset = scales + 2 * group;
        let scale = widen(u16::from_le_bytes([page[offset], page[offset + 1]]));
        for (lane, &byte) in bytes.iter().enumerate() {
            visit(
                group * GROUP + lane,
                f32::from(i8::from_ne_bytes([byte])) * scale,
            );
        }
    }
}
