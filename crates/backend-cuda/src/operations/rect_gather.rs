//! Paired full-row copies with ordered fallback for strided or overlapping writes.

use crate::{CudaBackend, CudaBuffer, kernels::Kernel, p, product};
use minifield_engine_api::{
    DType, ExecutorError, InferenceOps, PairedRect, RectCopy2d, Result, Shape,
};

// Both kernels require a u32 count. The ordinary strided kernel also computes
// absolute element indices in u32, so check those before allowing fallback.
fn span(r: RectCopy2d, inputs: [Shape; 2], outputs: [Shape; 2]) -> Result<Option<[u32; 3]>> {
    let count = p(product(r.rows(), r.columns())?)?;
    let mut contiguous = true;
    for (input, output) in inputs.into_iter().zip(outputs) {
        r.validate(input, output)?;
        if count == 0 {
            continue;
        }
        for (shape, row, column) in [
            (input, r.source_row(), r.source_column()),
            (output, r.destination_row(), r.destination_column()),
        ] {
            let width = shape.dim(1)?;
            let last_row = product(row + r.rows() - 1, width)?;
            let last = last_row
                .checked_add(column + r.columns() - 1)
                .ok_or(ExecutorError::Overflow("CUDA rectangle index overflows"))?;
            p(last)?;
            contiguous &= width == r.columns();
        }
    }
    if count == 0 {
        return Ok(Some([0; 3]));
    }
    if !contiguous {
        return Ok(None);
    }
    Ok(Some([
        p(product(r.source_row(), r.columns())?)?,
        p(product(r.destination_row(), r.columns())?)?,
        count,
    ]))
}

fn parameters(spans: [[u32; 3]; 3]) -> Option<[u32; 13]> {
    // CUDA buffers bind whole cuMemAlloc allocations, never offset views.
    let vector = spans.iter().flatten().all(|n| n % 4 == 0);
    let mut words = [0; 13];
    words[12] = u32::from(vector);
    let mut blocks = 0;
    for (i, &[src, dst, count]) in spans.iter().enumerate() {
        for &[_, prior, len] in &spans[..i] {
            if count != 0 && len != 0 && dst <= prior + (len - 1) && prior <= dst + (count - 1) {
                return None;
            }
        }
        // At most three times ceil(u32::MAX / 256) blocks, even in scalar mode.
        blocks += count.div_ceil(if vector { 1024 } else { 256 });
        words[4 * i..4 * i + 4].copy_from_slice(&[src, dst, count, blocks]);
    }
    Some(words)
}

impl CudaBackend {
    pub(super) fn dispatch_rect_pairs(
        &self,
        [left, right]: [&mut CudaBuffer; 2],
        pairs: &[PairedRect<'_, CudaBuffer>],
    ) -> Result<()> {
        if pairs.is_empty() {
            return Ok(());
        }
        self.writable(left, DType::F32)?;
        self.writable(right, DType::F32)?;
        Self::distinct(left, &[right])?;
        let outputs = [Self::shape(left), Self::shape(right)];
        for group in pairs.chunks(3) {
            let mut inputs = [group[0].0; 3];
            let mut spans = [[0; 3]; 3];
            let mut contiguous = true;
            for (i, &(sources, rect)) in group.iter().enumerate() {
                for source in sources {
                    self.check(source, DType::F32)?;
                }
                Self::distinct(left, &sources)?;
                Self::distinct(right, &sources)?;
                inputs[i] = sources;
                if let Some(range) = span(rect, sources.map(Self::shape), outputs)? {
                    spans[i] = range;
                } else {
                    contiguous = false;
                }
            }
            if contiguous && let Some(words) = parameters(spans) {
                if words[11] != 0 {
                    let [[k0, v0], [k1, v1], [k2, v2]] = inputs;
                    self.device.launch(
                        Kernel::RectGather,
                        &[left, right, k0, v0, k1, v1, k2, v2],
                        &words,
                        [words[11], 2, 1],
                        [256, 1, 1],
                        0,
                    )?;
                }
            } else {
                for &([a, b], rect) in group {
                    if rect.rows() == 0 || rect.columns() == 0 {
                        continue;
                    }
                    self.copy_rect_2d(left, a, rect)?;
                    self.copy_rect_2d(right, b, rect)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{RectCopy2d, Result, Shape, parameters, span};

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires real native CUDA device"]
    fn paired_rows_reject_aliases_before_launch() -> Result<()> {
        use super::{CudaBackend, CudaBuffer, ExecutorError, InferenceOps};
        use minifield_engine_api::ResourceLimits;

        let mut gpu = CudaBackend::new(
            77,
            ResourceLimits {
                max_total_bytes: 1 << 24,
                max_allocation_bytes: 1 << 22,
                max_pending_operations: 16,
            },
        )?;
        let shape = Shape::new(&[3, 8])?;
        let mut keys = gpu.allocate_f32(shape)?;
        let mut values = gpu.allocate_f32(shape)?;
        let source = gpu.allocate_f32(shape)?;
        let alias = |buffer: &CudaBuffer| CudaBuffer {
            descriptor: buffer.descriptor,
            lease: buffer.lease.clone(),
            allocation: buffer.allocation.clone(),
            graph: None,
        };
        let mut same = alias(&keys);
        let row = |dst| RectCopy2d::new(0, 0, dst, 0, 1, 8);
        let first = ([&source; 2], row(0));
        gpu.reset_dispatch_counts();
        assert!(matches!(
            gpu.copy_rect_pairs([&mut keys, &mut same], &[first]),
            Err(ExecutorError::Unsupported(_))
        ));
        let other = alias(&values);
        for inputs in [[&source, &same], [&other, &source]] {
            let group = [first, ([&source; 2], row(1)), (inputs, row(2))];
            assert!(matches!(
                gpu.copy_rect_pairs([&mut keys, &mut values], &group),
                Err(ExecutorError::Unsupported(_))
            ));
        }
        assert_eq!(gpu.dispatch_total(), 0);
        Ok(())
    }

    #[test]
    fn paired_ranges_require_disjoint_full_rows_and_addressable_elements() -> Result<()> {
        let full = Shape::new(&[65_536, 65_536])?;
        let wider = Shape::new(&[65_536, 65_537])?;
        let last = RectCopy2d::new(0, 0, 65_535, 0, 1, 65_536);
        assert!(span(last, [full; 2], [full, wider]).is_err());
        assert_eq!(span(last, [wider, full], [full; 2])?, None);
        let all = RectCopy2d::new(0, 0, 0, 0, 65_536, 65_536);
        assert!(span(all, [full; 2], [full; 2]).is_err());
        let tail = [0, 0xffff_0000, 65_536];
        assert_eq!(span(last, [full; 2], [full; 2])?, Some(tail));
        assert!(parameters([tail, [0, 0, 4], tail]).is_none());
        assert_eq!(
            parameters([[4, 8, 1028], [0, 0, 8], [0; 3]]),
            Some([4, 8, 1028, 2, 0, 0, 8, 3, 0, 0, 0, 3, 1])
        );
        assert_eq!(
            parameters([[4, 8, 1028], [1, 0, 8], [0; 3]]),
            Some([4, 8, 1028, 5, 1, 0, 8, 6, 0, 0, 0, 6, 0])
        );
        Ok(())
    }
}
