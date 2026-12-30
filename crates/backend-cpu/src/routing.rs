//! Routing with caller-owned selection space and a sticky submission fault.

use super::{CpuBackend, CpuBuffer};
use minifield_engine_api::{
    BankRef, ExecutorError, IndexedRows, OperationKind, Result, RouterSpec, Routes, RoutesMut,
    Shape,
};

fn matrix(buffer: &CpuBuffer) -> Result<(u64, u64)> {
    let shape = buffer.descriptor.layout.shape();
    if shape.rank() != 2 || shape.dim(0)? == 0 || shape.dim(1)? == 0 {
        return Err(ExecutorError::InvalidShape(
            "expected nonempty routing matrix",
        ));
    }
    Ok((shape.dim(0)?, shape.dim(1)?))
}

fn input(cpu: &CpuBackend, buffer: &CpuBuffer, rows: u64, width: u64) -> Result<()> {
    cpu.check_f32_layout(buffer)?;
    if buffer.descriptor.layout.shape() != Shape::new(&[rows, width])? {
        return Err(ExecutorError::InvalidShape(
            "unexpected routing input shape",
        ));
    }
    Ok(())
}

fn extent(value: u64) -> Result<usize> {
    usize::try_from(value).map_err(|_| ExecutorError::Overflow("routing extent exceeds usize"))
}

fn select(logits: &[f32], ids: &mut [f32], probs: &mut [f32]) -> bool {
    let mut max = f32::NEG_INFINITY;
    for &value in logits {
        if !value.is_finite() {
            return false;
        }
        max = max.max(value);
    }
    // The denominator affects rounded probability ties. Match the native
    // 32-lane strided sum and butterfly, retaining only lane zero's inputs.
    let mut partial = [0.0_f32; 32];
    for (i, &value) in logits.iter().enumerate() {
        partial[i % 32] += (value - max).exp();
    }
    for stride in [16, 8, 4, 2, 1] {
        let (lo, hi) = partial.split_at_mut(stride);
        for (dst, src) in lo.iter_mut().zip(hi) {
            *dst += *src;
        }
    }
    let total = partial[0];
    // Insert after ties, visiting exact F32 IDs in increasing order. Keep
    // only the best L pairs in the caller's output slots.
    let mut id = 0.0;
    for (i, &value) in logits.iter().enumerate() {
        let prob = (value - max).exp() / total;
        let used = i.min(ids.len());
        let pos = probs[..used].partition_point(|&p| p >= prob);
        if pos < ids.len() {
            let end = used.min(ids.len() - 1);
            ids.copy_within(pos..end, pos + 1);
            probs.copy_within(pos..end, pos + 1);
            ids[pos] = id;
            probs[pos] = prob;
        }
        id += 1.0;
    }
    // Accumulate selected mass serially in rank order before sorting by ID.
    let mut sum = 0.0_f32;
    for &prob in &*probs {
        sum += prob;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return false;
    }
    for i in 0..ids.len() {
        probs[i] /= sum;
        let mut j = i;
        while j > 0 && ids[j - 1] > ids[j] {
            ids.swap(j - 1, j);
            probs.swap(j - 1, j);
            j -= 1;
        }
    }
    true
}

pub(super) fn softmax_topk(
    cpu: &CpuBackend,
    dst: RoutesMut<'_, CpuBuffer>,
    logits: &CpuBuffer,
    spec: RouterSpec,
) -> Result<()> {
    cpu.check_operation(OperationKind::SoftmaxTopk)?;
    let RoutesMut { ids, probs, fault } = dst;
    let (rows, _) = matrix(logits)?;
    input(cpu, logits, rows, spec.experts().into())?;
    let shape = Shape::new(&[rows, spec.selected().into()])?;
    cpu.check_output_layout(ids, shape)?;
    cpu.check_output_layout(probs, shape)?;
    cpu.check_output_layout(fault, Shape::new(&[1])?)?;
    let selected = spec.selected() as usize;
    for ((row, ids), probs) in logits
        .values
        .chunks_exact(spec.experts() as usize)
        .zip(ids.values.chunks_exact_mut(selected))
        .zip(probs.values.chunks_exact_mut(selected))
    {
        if !select(row, ids, probs) {
            ids.fill(f32::NAN);
            probs.fill(f32::NAN);
            fault.values[0] = 1.0;
        }
    }
    Ok(())
}

fn expert_index(id: f32, experts: u32) -> Option<usize> {
    if !(0.0..16_777_216.0).contains(&id) || id.fract() != 0.0 {
        return None;
    }
    // F32 values in [2^23, 2^24) have unit spacing. Shift smaller IDs
    // into that range to read their integer bits without a lossy cast.
    let base = 8_388_608.0_f32;
    let index = if id < base {
        (id + base).to_bits() - base.to_bits()
    } else {
        (1 << 23) + (id.to_bits() - base.to_bits())
    };
    (index < experts).then_some(index as usize)
}

fn check_bank(
    cpu: &CpuBackend,
    bank: &BankRef<'_, CpuBuffer>,
    rows: u64,
    inner: u64,
) -> Result<()> {
    match bank {
        BankRef::Dense(weights) => input(cpu, weights, rows, inner),
        BankRef::Nf4 { codes, scales } => {
            cpu.check_u8_buffer(codes)?;
            if !inner.is_multiple_of(128) || matrix(codes)? != (rows, inner / 2) {
                return Err(ExecutorError::InvalidShape("invalid indexed NF4 codes"));
            }
            input(cpu, scales, rows, inner / 128)
        }
    }
}

fn dot(bank: &BankRef<'_, CpuBuffer>, row: usize, x: &[f32]) -> f32 {
    // Full physical shapes were checked, so even the last row and group
    // fit the corresponding slice. No logical dense offset for packed data.
    match bank {
        BankRef::Dense(weights) => {
            let start = row * x.len();
            weights.values[start..start + x.len()]
                .iter()
                .zip(x)
                .map(|(w, v)| w * v)
                .sum()
        }
        BankRef::Nf4 { codes, scales } => {
            let bytes = x.len() / 2;
            let groups = x.len() / 128;
            minifield_kernels_simd::nf4_row_dot(
                &codes.bytes[row * bytes..(row + 1) * bytes],
                &scales.values[row * groups..(row + 1) * groups],
                x,
            )
        }
    }
}

pub(super) fn indexed_linear(
    cpu: &CpuBackend,
    out: &mut CpuBuffer,
    x: &CpuBuffer,
    routes: Routes<'_, CpuBuffer>,
    bank: &BankRef<'_, CpuBuffer>,
    rows: IndexedRows,
    spec: RouterSpec,
) -> Result<()> {
    cpu.check_operation(OperationKind::IndexedLinear)?;
    let Routes { ids, fault } = routes;
    let (count, _) = matrix(ids)?;
    input(cpu, ids, count, spec.selected().into())?;
    let total = ids.descriptor.layout.shape().element_count()?;
    let (_, inner) = matrix(x)?;
    let (_, width) = matrix(out)?;
    let (inputs, intermediate, repeat) = match rows {
        IndexedRows::Broadcast => (count, width, spec.selected() as usize),
        IndexedRows::PerRoute => (total, inner, 1),
    };
    if intermediate != u64::from(spec.width()) {
        return Err(ExecutorError::InvalidShape("wrong expert width"));
    }
    input(cpu, x, inputs, inner)?;
    cpu.check_output_layout(out, Shape::new(&[total, width])?)?;
    cpu.check_output_layout(fault, Shape::new(&[1])?)?;
    let bank_rows = width
        .checked_mul(spec.experts().into())
        .ok_or(ExecutorError::Overflow("indexed bank row count"))?;
    check_bank(cpu, bank, bank_rows, inner)?;
    let inner = extent(inner)?;
    let width = extent(width)?;
    for (i, dst) in out.values.chunks_exact_mut(width).enumerate() {
        let Some(expert) = expert_index(ids.values[i], spec.experts()) else {
            dst.fill(f32::NAN);
            fault.values[0] = 1.0;
            continue;
        };
        let start = (i / repeat) * inner;
        let src = &x.values[start..start + inner];
        for (column, value) in dst.iter_mut().enumerate() {
            *value = dot(bank, expert * width + column, src);
            if !value.is_finite() {
                fault.values[0] = 1.0;
            }
        }
    }
    Ok(())
}

pub(super) fn weighted_rows(
    cpu: &CpuBackend,
    out: &mut CpuBuffer,
    values: &CpuBuffer,
    probs: &CpuBuffer,
    fault: &mut CpuBuffer,
) -> Result<()> {
    cpu.check_operation(OperationKind::WeightedRows)?;
    let (rows, selected) = matrix(probs)?;
    cpu.check_f32_layout(probs)?;
    let (_, width) = matrix(values)?;
    let total = probs.descriptor.layout.shape().element_count()?;
    input(cpu, values, total, width)?;
    cpu.check_output_layout(out, Shape::new(&[rows, width])?)?;
    cpu.check_output_layout(fault, Shape::new(&[1])?)?;
    let width = extent(width)?;
    let mut sources = values.values.chunks_exact(width);
    for (row, weights) in out
        .values
        .chunks_exact_mut(width)
        .zip(probs.values.chunks_exact(extent(selected)?))
    {
        row.fill(0.0);
        for (weight, src) in weights.iter().zip(&mut sources) {
            for (dst, value) in row.iter_mut().zip(src) {
                *dst += weight * value;
            }
        }
        if row.iter().any(|x| !x.is_finite()) {
            fault.values[0] = 1.0;
        }
    }
    Ok(())
}
