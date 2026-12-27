//! Compare both paths against the original native batch, never a one-row replay.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::float_cmp
)]

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use minifield_engine_api::{
    AllocationClass, BitplaneScale, CompletionPoll, ExecutorError, InferenceCompletion,
    InferenceOps, ResourceLimits, Result, Shape, TokenIds,
};
use minifield_executor_core::{BitplaneHeadPolicy as Policy, PreparedInt8Head};

use super::{Device, counts, device, with_limits};

type Buffer = <Device as InferenceOps>::Buffer;
type Head = PreparedInt8Head<Buffer>;

fn wait<C: InferenceCompletion>(mut work: C) -> Result<C::Output> {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let status = work.poll_step();
        assert!(Instant::now() < deadline, "native completion deadline");
        if let CompletionPoll::Ready(result) = status {
            return result;
        }
        std::thread::yield_now();
    }
}

fn read(gpu: &Device, buffer: &Buffer) -> Result<Vec<f32>> {
    wait(gpu.read_f32_async(buffer)?)
}

fn same(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
            "mismatch at {index}: auto={a:?}, packed={b:?}"
        );
    }
}

fn launches(gpu: &Device, before: &BTreeMap<String, u64>, expected: &[&str]) {
    let mut delta = counts(gpu);
    for (name, count) in before {
        *delta.get_mut(name).expect("counter retained") -= count;
    }
    delta.retain(|_, n| *n != 0);
    assert_eq!(
        delta,
        expected.iter().map(|&key| (key.to_owned(), 1)).collect()
    );
}

struct Weights {
    v: u64,
    k: u64,
    codes: Vec<u8>,
    scales: Vec<f32>,
}

impl Weights {
    fn uniform(v: u64, k: u64, code: i8) -> Self {
        Self {
            v,
            k,
            codes: vec![code.cast_unsigned(); (v * k) as usize],
            scales: vec![1.; (v * k / 128) as usize],
        }
    }

    fn varied(v: u64, k: u64) -> Self {
        let mut data = Self::uniform(v, k, 0);
        let mut seed = 179_u32;
        for code in &mut data.codes {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            *code = ((seed % 255) as u8).wrapping_sub(127);
        }
        for (i, scale) in data.scales.iter_mut().enumerate() {
            *scale = [0., -0., -0.25, 0.03125, 0.5, 1.5, -1., 0.000_061_035_156][i % 8];
        }
        data
    }

    fn row(&mut self, id: usize) -> &mut [u8] {
        &mut self.codes[id * self.k as usize..(id + 1) * self.k as usize]
    }

    fn prepare(&self, gpu: &mut Device, policy: Policy) -> Result<Head> {
        Head::upload(gpu, self.v, self.k, &self.codes, &self.scales, policy)
    }

    fn pair(&self, gpu: &mut Device) -> Result<Pair> {
        self.pair_for(gpu, 8)
    }

    fn pair_for(&self, gpu: &mut Device, expected_rows: u64) -> Result<Pair> {
        let baseline = gpu.resource_report().resident_weight_bytes;
        let head = self.prepare(gpu, Policy::Auto { expected_rows })?;
        let split = screens(expected_rows) && self.v >= 16_384 && self.k.is_multiple_of(256);
        assert_eq!(head.spec().is_some(), split);
        if !split {
            assert_eq!(head.assigned_bytes(), self.v * self.k / 32 * 33);
        }
        assert_eq!(
            gpu.resource_report().resident_weight_bytes - baseline,
            head.assigned_bytes()
        );
        let codes = gpu.upload_u8_classified(
            Shape::new(&[self.v, self.k])?,
            &self.codes,
            AllocationClass::Weight,
        )?;
        let scales = gpu.upload_f32_classified(
            Shape::new(&[self.v, self.k / 128])?,
            &self.scales,
            AllocationClass::Weight,
        )?;
        Ok(Pair {
            v: self.v,
            k: self.k,
            head,
            codes,
            scales,
        })
    }
}

struct Pair {
    v: u64,
    k: u64,
    head: Head,
    codes: Buffer,
    scales: Buffer,
}

// Independent boundary oracle for the native dispatch matrix.
fn screens(t: u64) -> bool {
    let first = if cfg!(target_os = "linux") { 4 } else { 8 };
    (first..=16).contains(&t)
}

struct Outcome {
    ids: Vec<f32>,
    diagnostics: Vec<f32>,
}

impl Pair {
    fn compare(&self, gpu: &mut Device, x: &[f32], mask: Option<&[u64]>) -> Result<Outcome> {
        let t = x.len() as u64 / self.k;
        let input = gpu.upload_f32(Shape::new(&[t, self.k])?, x)?;
        let mut logits = gpu.allocate_f32(Shape::new(&[t, self.v])?)?;
        let mut expected = gpu.allocate_f32(Shape::new(&[t])?)?;
        let mut output = gpu.allocate_f32(Shape::new(&[t])?)?;
        let before = counts(gpu);
        gpu.packed_linear(&mut logits, &input, &self.codes, &self.scales)?;
        if let Some(words) = mask {
            gpu.argmax_masked(&mut expected, &logits, words)?;
        } else {
            gpu.argmax(&mut expected, &logits)?;
        }
        let packed = if t < 8 {
            "packed_linear_gemv"
        } else {
            "packed_linear_mma"
        };
        #[cfg(target_os = "macos")]
        let reduction = ["argmax_blocks_simd", "argmax_final_simd"];
        #[cfg(target_os = "linux")]
        let reduction = ["argmax_blocks_warp", "argmax_final_warp"];
        if t > 0 && self.v >= 4096 {
            launches(gpu, &before, &[packed, reduction[0], reduction[1]]);
        }
        let screened = self.head.spec().is_some() && screens(t);
        let mut diagnostics = if screened {
            Some(gpu.allocate_f32(Shape::new(&[t, 3])?)?)
        } else {
            None
        };
        let before = counts(gpu);
        self.head
            .argmax(gpu, &mut output, &input, t, mask, diagnostics.as_mut())?;
        if t == 0 {
            launches(gpu, &before, &[]);
            wait(gpu.fence()?)?;
            return Ok(Outcome {
                ids: vec![],
                diagnostics: vec![],
            });
        }
        if screened {
            launches(
                gpu,
                &before,
                &[
                    "bitplane_prep",
                    "bitplane_screen",
                    "bitplane_seed",
                    "bitplane_emit",
                    "bitplane_exact",
                    "bitplane_final",
                ],
            );
        } else if self.v >= 4096 {
            let projection = if self.head.spec().is_some() {
                "bitplane_linear"
            } else {
                packed
            };
            launches(gpu, &before, &[projection, reduction[0], reduction[1]]);
        }
        let ids = read(gpu, &output)?;
        same(&ids, &read(gpu, &expected)?);
        let mut exact = gpu.allocate_f32(Shape::new(&[t, self.v])?)?;
        let before = counts(gpu);
        self.head.linear(gpu, &mut exact, &input)?;
        if self.head.spec().is_some() {
            launches(gpu, &before, &["bitplane_linear"]);
        }
        same(&read(gpu, &exact)?, &read(gpu, &logits)?);
        let diagnostics = if let Some(buffer) = diagnostics {
            let data = read(gpu, &buffer)?;
            let allowed = (0..self.v.div_ceil(8))
                .filter(|tile| {
                    (tile * 8..(tile * 8 + 8).min(self.v)).any(|row| {
                        mask.is_none_or(|m| m[(row / 64) as usize] & (1 << (row % 64)) != 0)
                    })
                })
                .count() as f32;
            for entry in data.chunks_exact(3) {
                assert_eq!(entry[0], allowed);
                assert!((0.0..=allowed).contains(&entry[1]) && entry[1].fract() == 0.);
                assert!(matches!(entry[2], 0. | 1.));
            }
            data
        } else {
            vec![]
        };
        Ok(Outcome { ids, diagnostics })
    }

    fn gather(&self, gpu: &mut Device) -> Result<()> {
        let ids = [0, 7, 8, self.v as u32 - 1, 7];
        let selectors = gpu.upload_f32(Shape::new(&[5])?, &ids.map(|id| id as f32))?;
        let mut expected = gpu.allocate_f32(Shape::new(&[5, self.k])?)?;
        let mut output = gpu.allocate_f32(Shape::new(&[5, self.k])?)?;
        gpu.packed_gather_rows(
            &mut expected,
            &self.codes,
            &self.scales,
            TokenIds::Host(&ids),
        )?;
        for source in [TokenIds::<Device>::Host(&ids), TokenIds::Device(&selectors)] {
            let before = counts(gpu);
            self.head.gather_rows(gpu, &mut output, source)?;
            launches(gpu, &before, &["bitplane_gather"]);
            same(&read(gpu, &output)?, &read(gpu, &expected)?);
        }
        assert!(
            self.head
                .gather_rows(gpu, &mut output, TokenIds::Host(&[self.v as u32; 5]))
                .is_err()
        );
        Ok(())
    }
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires native CUDA sm_80+"]
fn exact_heads_do_not_quantize_activations_with_cuda_int8_enabled() -> Result<()> {
    let mut gpu = Device::new_with_options(
        83,
        ResourceLimits {
            max_allocation_bytes: 32 << 20,
            max_total_bytes: 128 << 20,
            max_pending_operations: 64,
        },
        minifield_backend_cuda::CudaOptions {
            int8_decode: true,
            int8_prefill: true,
            ..minifield_backend_cuda::CudaOptions::default()
        },
    )?;
    let weights = Weights::varied(16_384, 256);
    let canonical = weights.prepare(&mut gpu, Policy::Disabled)?;
    let split = weights.prepare(&mut gpu, Policy::Auto { expected_rows: 8 })?;
    assert!(split.spec().is_some());
    for rows in [1, 16] {
        let values = (0..rows * weights.k)
            .map(|i| ((i * 13 % 509) as f32 - 254.) / 257.)
            .collect::<Vec<_>>();
        let input = gpu.upload_f32(Shape::new(&[rows, weights.k])?, &values)?;
        let mut logits = gpu.allocate_f32(Shape::new(&[rows, weights.v])?)?;
        let mut winner = gpu.allocate_f32(Shape::new(&[rows])?)?;
        let before = counts(&gpu);
        canonical.linear(&gpu, &mut logits, &input)?;
        launches(
            &gpu,
            &before,
            &[if rows == 1 {
                "packed_linear_gemv"
            } else {
                "packed_linear_mma"
            }],
        );
        let expected = read(&gpu, &logits)?;
        gpu.argmax(&mut winner, &logits)?;
        let ids = read(&gpu, &winner)?;
        split.linear(&gpu, &mut logits, &input)?;
        same(&read(&gpu, &logits)?, &expected);
        for head in [&canonical, &split] {
            head.argmax(&mut gpu, &mut winner, &input, rows, None, None)?;
            same(&read(&gpu, &winner)?, &ids);
        }
    }
    Ok(())
}

fn width_admission(gpu: &mut Device) -> Result<()> {
    let weights = Weights::varied(16_384, 256);
    let mut mask = [0_u64; 256];
    mask[0] = 3;
    mask[255] = 1 << 63;
    for rows in [1, 3, 4, 7, 8, 16, 17] {
        let pair = weights.pair_for(gpu, rows)?;
        let x = vec![0.125; (rows * weights.k) as usize];
        pair.compare(gpu, &x, None)?;
        pair.compare(gpu, &x, Some(&mask))?;
        if rows == 1 {
            // A wider call cannot convert the already uploaded canonical head.
            pair.compare(gpu, &x.repeat(8), None)?;
        }
    }
    Ok(())
}

fn varied_batches(gpu: &mut Device) -> Result<()> {
    for (v, k, batches) in [
        (32_768, 1024, vec![1, 3, 4, 7, 8, 9, 16]),
        (16_384, 256, (1..=16).collect()),
        (42_030, 768, vec![1, 8, 17]),
        (16_383, 256, vec![1]),
        (16_384, 128, vec![4]),
        (16_384, 384, vec![8]),
        (71, 256, vec![47, 345]),
    ] {
        let mut weights = Weights::varied(v, k);
        if k == 768 {
            weights.scales[2] = 0.123_456_79;
            weights.scales[3] = f32::from_bits(1);
            weights.scales[4] = 65504.;
        }
        let pair = weights.pair(gpu)?;
        if let Some(spec) = pair.head.spec() {
            assert_eq!(
                spec.scale(),
                if k == 768 {
                    BitplaneScale::F32
                } else {
                    BitplaneScale::F16
                }
            );
            pair.gather(gpu)?;
        }
        for t in batches {
            let x = (0..t * k)
                .map(|i| (((i * 65537 + 13) % 997) as f32 - 498.) / 503.)
                .collect::<Vec<_>>();
            let result = pair.compare(gpu, &x, None)?;
            assert!(result.ids.iter().all(|id| id.is_finite()));
        }
    }
    Ok(())
}

fn adversarial_batches(gpu: &mut Device) -> Result<()> {
    let mut weights = Weights::uniform(32_768, 1024, -16);
    // Tied maxima in different reduction blocks, including the last tile.
    weights.row(63).fill(96);
    weights.row(32_767).fill(96);
    weights.row(64).fill(80);
    let pair = weights.pair(gpu)?;
    let mut sparse = [0_u64; 512];
    sparse[0] = 1 | (1 << 31) | (1 << 32) | (1 << 63);
    sparse[1] = 1;
    sparse[511] = 1 << 63;
    let mut banned = sparse;
    banned[0] &= !(1 << 63);
    banned[511] = 0;
    for t in [1, 3, 4, 7, 8, 16] {
        let mut x = vec![1.; t * 1024];
        for mask in [None, Some(sparse.as_slice())] {
            assert_eq!(pair.compare(gpu, &x, mask)?.ids, vec![63.; t]);
        }
        assert_eq!(pair.compare(gpu, &x, Some(&banned))?.ids, vec![64.; t]);
        x.fill(0.);
        let ties = pair.compare(gpu, &x, None)?;
        assert_eq!(ties.ids, vec![0.; t]);
        if screens(t as u64) {
            assert!(ties.diagnostics.chunks_exact(3).all(|d| d[1] == 4096.));
        } else {
            assert!(ties.diagnostics.is_empty());
        }
        x.fill(1.);
        for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            x[t * 1024 - 1] = poison;
            for mask in [None, Some(sparse.as_slice())] {
                let result = pair.compare(gpu, &x, mask)?;
                assert!(result.ids[t - 1].is_nan());
                assert!(result.ids[..t - 1].iter().all(|&id| id == 63.));
                if screens(t as u64) {
                    let last = &result.diagnostics[3 * (t - 1)..];
                    assert_eq!(last[1], last[0]);
                    assert_eq!(last[2], 1.);
                } else {
                    assert!(result.diagnostics.is_empty());
                }
            }
        }
    }
    Ok(())
}

fn masks_and_ties(gpu: &mut Device) -> Result<()> {
    let mut weights = Weights::uniform(16_385, 256, -16);
    weights.row(16_384).fill(127);
    weights.row(31).fill(96);
    weights.row(8191).fill(96);
    let pair = weights.pair(gpu)?;
    let x = [1.; 8 * 256];
    let full = [u64::MAX; 257]; // 63 dirty tail bits.
    for mask in [None, Some(full.as_slice())] {
        let result = pair.compare(gpu, &x, mask)?;
        assert_eq!(result.ids, [16_384.; 8]);
        for row in result.diagnostics.chunks_exact(3) {
            assert!(row[1] > 0. && row[1] < row[0] && row[2] == 0., "{row:?}");
        }
    }
    let mut mask = full;
    mask[256] &= !1;
    assert_eq!(pair.compare(gpu, &x, Some(&mask))?.ids, [31.; 8]);
    let mut sparse = [0; 257];
    for id in [0, 31, 32, 63, 64, 16_384] {
        sparse[id / 64] |= 1 << (id % 64);
    }
    assert_eq!(pair.compare(gpu, &x, Some(&sparse))?.ids, [16_384.; 8]);
    sparse.fill(0);
    sparse[1] = 1;
    assert_eq!(pair.compare(gpu, &x, Some(&sparse))?.ids, [64.; 8]);
    sparse[1] = 0;
    for t in [1, 3, 4, 7, 8] {
        let empty = pair.compare(gpu, &x[..t * 256], Some(&sparse))?;
        assert!(empty.ids.iter().all(|id| id.is_nan()));
        assert!(empty.diagnostics.chunks_exact(3).all(|d| d[1] == 0.));
    }
    let tie = pair.compare(gpu, &[0.; 256 * 16], None)?;
    assert_eq!(tie.ids, [0.; 16]);
    assert!(tie.diagnostics.chunks_exact(3).all(|d| d[1] == 2049.));
    Ok(())
}

fn ranking(gpu: &mut Device) -> Result<()> {
    let mut w = Weights::uniform(16_384, 256, -127);
    // Row 0's high estimate is 32, but its exact sum is 16. Row 8000's
    // high estimate is 16, but both positive residuals lift it to 30.
    w.row(0)[..2].copy_from_slice(&[16, 0]);
    w.row(8000)[..2].fill(15);
    let mut x = [0.; 256];
    x[..2].fill(1.);
    let batch = x.repeat(8);
    let mut check = |weights: &Weights, winner: f32| -> Result<()> {
        let pair = weights.pair(gpu)?;
        assert_eq!(pair.compare(gpu, &x, None)?.ids, [winner]);
        assert_eq!(pair.compare(gpu, &batch, None)?.ids, [winner; 8]);
        Ok(())
    };
    check(&w, 8000.)?;
    w.row(0).fill((-1_i8).cast_unsigned());
    w.row(8000).fill((-1_i8).cast_unsigned());
    w.scales[0] = 1_f32.next_up();
    check(&w, 8000.)?;
    w.scales[0] = -0.;
    w.scales[16_000] = 0.;
    check(&w, 0.)?;
    // Cancellation within one float4 leaves a positive term below the
    // smallest half residual: CUDA GEMV and dual-half MMA must disagree.
    let mut w = Weights::uniform(16_384, 256, 0);
    w.row(1)[..2].fill(1);
    w.row(1)[128] = 1;
    let pair = w.pair(gpu)?;
    x[..2].copy_from_slice(&[1., -1.]);
    x[128] = 1. / 67_108_864.;
    let gemv = pair.compare(gpu, &x.repeat(7), None)?;
    let mma = pair.compare(gpu, &x.repeat(8), None)?;
    assert_eq!(gemv.ids, [1.; 7]);
    #[cfg(target_os = "linux")]
    assert_eq!(mma.ids, [0.; 8]);
    #[cfg(target_os = "macos")]
    assert!(mma.ids.iter().all(|id| id.is_finite()));
    Ok(())
}

fn unsafe_rows(gpu: &mut Device) -> Result<()> {
    let mut w = Weights::uniform(16_384, 256, 1);
    let pair = w.pair(gpu)?;
    let mut batch = [1.; 8 * 256];
    for (i, value) in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        70_000.,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
    ]
    .into_iter()
    .enumerate()
    {
        batch[(i + 1) * 256] = value;
    }
    let result = pair.compare(gpu, &batch, None)?;
    assert_eq!(result.ids[0], 0.);
    for i in 1..4 {
        assert!(result.ids[i].is_nan());
        assert_eq!(&result.diagnostics[3 * i..3 * i + 3], &[2048., 2048., 1.]);
        pair.compare(gpu, &batch[i * 256..(i + 1) * 256], None)?;
    }
    assert_eq!(pair.compare(gpu, &[1.; 256], None)?.ids, [0.]);
    w.scales[128] = f32::MAX;
    let overflow = w.pair(gpu)?;
    let mut mask = [u64::MAX; 256];
    mask[1] &= !1;
    for t in [1, 3, 4, 7, 8, 16] {
        let input = vec![2.; 256 * t];
        assert!(
            overflow
                .compare(gpu, &input, None)?
                .ids
                .iter()
                .all(|id| id.is_nan())
        );
        assert_eq!(overflow.compare(gpu, &input, Some(&mask))?.ids, vec![0.; t]);
    }
    Ok(())
}

fn invalid_masked_inputs(gpu: &mut Device) -> Result<()> {
    let weights = Weights::uniform(16_384, 256, 1);
    let head = weights.prepare(gpu, Policy::Auto { expected_rows: 1 })?;
    assert!(head.spec().is_none());
    let mut output = gpu.allocate_f32(Shape::new(&[1])?)?;
    let wrong = gpu.allocate_f32(Shape::new(&[1, 128])?)?;
    let mut other = device();
    let foreign = other.allocate_f32(Shape::new(&[1, 256])?)?;
    let mask = [u64::MAX; 256];
    wait(gpu.fence()?)?;
    let before = counts(gpu);
    let memory = gpu.resource_report();
    let peak = gpu.peak_accounted_bytes()?;
    assert!(matches!(
        head.argmax(gpu, &mut output, &wrong, 1, Some(&mask), None),
        Err(ExecutorError::InvalidShape(_))
    ));
    assert!(matches!(
        head.argmax(gpu, &mut output, &foreign, 1, Some(&mask), None),
        Err(ExecutorError::WrongBackend)
    ));
    launches(gpu, &before, &[]);
    assert_eq!(gpu.resource_report(), memory);
    assert_eq!(gpu.peak_accounted_bytes()?, peak);
    Ok(())
}

fn invalid_destinations(gpu: &mut Device) -> Result<()> {
    let weights = Weights::uniform(16_384, 256, 1);
    let mut other = device();
    for expected_rows in [1, 8] {
        let head = weights.prepare(gpu, Policy::Auto { expected_rows })?;
        for rows in [1, 8, 17] {
            let input = gpu.allocate_f32(Shape::new(&[rows, weights.k])?)?;
            let mut wrong = gpu.allocate_f32(Shape::new(&[rows + 1])?)?;
            let mut foreign = other.allocate_f32(Shape::new(&[rows])?)?;
            let before = counts(gpu);
            for invalid in [&mut wrong, &mut foreign] {
                assert!(head.argmax(gpu, invalid, &input, rows, None, None).is_err());
            }
            launches(gpu, &before, &[]);
        }
    }
    Ok(())
}

fn rejection_and_retirement(gpu: &mut Device) -> Result<()> {
    let weights = Weights::uniform(16_384, 256, 1);
    assert!(weights.prepare(gpu, Policy::default())?.spec().is_none());
    let pair = weights.pair(gpu)?;
    pair.compare(gpu, &[], None)?;
    let mut out = gpu.allocate_f32(Shape::new(&[1])?)?;
    let input = gpu.upload_f32(Shape::new(&[1, 256])?, &[1.; 256])?;
    let mut wrong = gpu.allocate_f32(Shape::new(&[2])?)?;
    let mut diag = gpu.allocate_f32(Shape::new(&[1, 3])?)?;
    let batch = gpu.upload_f32(Shape::new(&[8, 256])?, &[1.; 8 * 256])?;
    let mut batch_out = gpu.allocate_f32(Shape::new(&[8])?)?;
    let bytes =
        gpu.upload_u8_classified(Shape::new(&[1, 256])?, &[0; 256], AllocationClass::Scratch)?;
    let mut other = device();
    let foreign = other.allocate_f32(Shape::new(&[1, 256])?)?;
    let before = counts(gpu);
    for invalid in [&wrong, &bytes, &foreign] {
        assert!(
            pair.head
                .argmax(gpu, &mut out, invalid, 1, None, None)
                .is_err()
        );
    }
    for mask in [&[0; 255][..], &[0; 257][..]] {
        assert!(
            pair.head
                .argmax(gpu, &mut out, &input, 1, Some(mask), None)
                .is_err()
        );
    }
    assert!(
        pair.head
            .argmax(gpu, &mut out, &input, 2, None, None)
            .is_err()
    );
    assert!(
        pair.head
            .argmax(gpu, &mut wrong, &input, 1, None, None)
            .is_err()
    );
    assert!(
        pair.head
            .argmax(gpu, &mut out, &input, 1, None, Some(&mut wrong))
            .is_err()
    );
    assert!(matches!(
        pair.head
            .argmax(gpu, &mut out, &input, 1, None, Some(&mut diag)),
        Err(ExecutorError::Unsupported(_))
    ));
    assert!(matches!(
        gpu.bitplane_argmax(
            &mut out,
            &input,
            pair.head.split().expect("split head"),
            1,
            None,
            Some(&mut diag)
        ),
        Err(ExecutorError::Unsupported(_))
    ));
    assert!(
        pair.head
            .argmax(gpu, &mut batch_out, &batch, 8, None, Some(&mut diag))
            .is_err()
    );
    launches(gpu, &before, &[]);
    pair.head.argmax(gpu, &mut out, &input, 1, None, None)?;
    pair.head
        .argmax(gpu, &mut batch_out, &batch, 8, None, None)?;
    drop(pair);
    assert!(gpu.resource_report().resident_weight_bytes > 0);
    let fence = gpu.fence()?;
    wait(fence)?;
    assert_eq!(read(gpu, &out)?, [0.]);
    assert_eq!(read(gpu, &batch_out)?, [0.; 8]);
    assert_eq!(gpu.resource_report().resident_weight_bytes, 0);
    let head = weights.prepare(gpu, Policy::Auto { expected_rows: 8 })?;
    head.argmax(gpu, &mut out, &input, 1, None, None)?;
    drop(gpu.read_f32_async(&out)?);
    wait(gpu.fence()?)?;
    gpu.advance_generation()?;
    let mut fresh = gpu.allocate_f32(Shape::new(&[1])?)?;
    let x = gpu.allocate_f32(Shape::new(&[1, 256])?)?;
    assert!(head.argmax(gpu, &mut fresh, &x, 1, None, None).is_err());
    let mut limited = with_limits(ResourceLimits {
        max_allocation_bytes: 1 << 22,
        max_total_bytes: (1 << 22) + 16_384 * 36 - 1,
        max_pending_operations: 4,
    });
    assert!(
        weights
            .prepare(&mut limited, Policy::Auto { expected_rows: 8 })
            .is_err()
    );
    assert_eq!(limited.resource_report().resident_weight_bytes, 0);
    Ok(())
}

pub(super) fn matrix(mut gpu: Device) -> Result<()> {
    // Run before any valid selection can warm the pool or raise the scratch peak.
    invalid_masked_inputs(&mut gpu)?;
    width_admission(&mut gpu)?;
    invalid_destinations(&mut gpu)?;
    varied_batches(&mut gpu)?;
    adversarial_batches(&mut gpu)?;
    masks_and_ties(&mut gpu)?;
    ranking(&mut gpu)?;
    unsafe_rows(&mut gpu)?;
    rejection_and_retirement(&mut gpu)
}
