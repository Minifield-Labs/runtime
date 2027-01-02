use super::{CudaBackend, cuda, read};
use minifield_engine_api::{ExecutorError, InferenceOps, RectCopy2d, Result, Shape};
use std::collections::BTreeMap;

fn page(width: u64, tag: u32) -> Vec<f32> {
    (0..5 * width)
        .map(|i| {
            let bits = match i % width {
                0 => 0x8000_0000,
                1 => tag + 1,
                2 => 0x7fc0_1234 + tag,
                _ => 0x3f80_0000 + (tag << 16) + i as u32,
            };
            f32::from_bits(bits)
        })
        .collect()
}

fn check(
    gpu: &mut CudaBackend,
    width: u64,
    spans: &[(usize, RectCopy2d)],
    gathers: Option<u64>,
) -> Result<()> {
    let input = Shape::new(&[5, width])?;
    let output = Shape::new(&[20, width])?;
    let mut expected = [-17., 23.].map(|sentinel| vec![sentinel; (20 * width) as usize]);
    let mut keys = gpu.upload_f32(output, &expected[0])?;
    let mut values = gpu.upload_f32(output, &expected[1])?;
    {
        let host = [0, 2, 4].map(|tag| [page(width, tag), page(width, tag + 1)]);
        let sources = host
            .iter()
            .map(|[k, v]| Ok([gpu.upload_f32(input, k)?, gpu.upload_f32(input, v)?]))
            .collect::<Result<Vec<_>>>()?;
        let mut pairs = Vec::with_capacity(spans.len());
        for &(index, rect) in spans {
            pairs.push((sources[index].each_ref(), rect));
            for (dst, src) in expected.iter_mut().zip(&host[index]) {
                for row in 0..rect.rows() {
                    let from = ((rect.source_row() + row) * width + rect.source_column()) as usize;
                    let to = ((rect.destination_row() + row) * width + rect.destination_column())
                        as usize;
                    let n = rect.columns() as usize;
                    dst[to..to + n].copy_from_slice(&src[from..from + n]);
                }
            }
        }
        gpu.reset_dispatch_counts();
        gpu.copy_rect_pairs([&mut keys, &mut values], &pairs)?;
    } // Release all input handles before requesting either readback.
    if spans.is_empty() {
        assert_eq!(gpu.dispatch_total(), 0);
    } else {
        let dispatch = match gathers {
            Some(count) => ("rect_gather", count),
            None => ("rect_copy", 2 * spans.len() as u64),
        };
        assert_eq!(gpu.dispatch_counts(), BTreeMap::from([dispatch]));
    }
    for (channel, (buffer, want)) in [&keys, &values].into_iter().zip(expected).enumerate() {
        let got = read(gpu, buffer);
        assert_eq!(got.len(), want.len());
        for (i, (actual, target)) in got.into_iter().zip(want).enumerate() {
            assert_eq!(
                actual.to_bits(),
                target.to_bits(),
                "width={width} {spans:?} channel={channel} index={i}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires real native CUDA device"]
fn paired_rows_preserve_bits_and_write_order() -> Result<()> {
    let mut gpu = cuda();
    for width in [260, 257] {
        let rows = |src, dst, n| RectCopy2d::new(src, 0, dst, 0, n, width);
        let spans = [
            (0, rows(1, 1, 3)),
            (1, rows(0, 8, 5)),
            (2, rows(3, 5, 2)),
            (0, rows(4, 14, 1)),
            (0, rows(0, 16, 2)),
        ];
        for n in [0_usize, 1, 2, 3, 5] {
            check(&mut gpu, width, &spans[..n], Some(n.div_ceil(3) as u64))?;
        }
        let overlap = [spans[0], spans[1], (2, rows(0, 2, 3))];
        check(&mut gpu, width, &overlap, None)?;
        let partial = (1, RectCopy2d::new(1, 3, 2, 7, 3, width - 9));
        check(
            &mut gpu,
            width,
            &[spans[0], partial, (2, rows(2, 4, 2))],
            None,
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires real native CUDA device"]
fn paired_rows_reject_bad_ranges_and_foreign_buffers() -> Result<()> {
    let mut gpu = cuda();
    let mut other = cuda();
    let shape = Shape::new(&[3, 8])?;
    let source = gpu.allocate_f32(shape)?;
    let mut keys = gpu.allocate_f32(shape)?;
    let mut values = gpu.allocate_f32(shape)?;
    let mut foreign = other.allocate_f32(shape)?;
    let full = RectCopy2d::new(0, 0, 0, 0, 3, 8);
    let inputs = [&source, &source];
    for rect in [
        RectCopy2d::new(2, 0, 0, 0, 2, 8),
        RectCopy2d::new(0, 0, 2, 0, 2, 8),
    ] {
        assert!(matches!(
            gpu.copy_rect_pairs([&mut keys, &mut values], &[(inputs, rect)]),
            Err(ExecutorError::OutOfBounds(_))
        ));
    }
    assert_eq!(
        gpu.copy_rect_pairs([&mut keys, &mut values], &[([&source, &foreign], full)]),
        Err(ExecutorError::WrongBackend)
    );
    assert_eq!(
        gpu.copy_rect_pairs([&mut keys, &mut foreign], &[(inputs, full)]),
        Err(ExecutorError::WrongBackend)
    );
    Ok(())
}
