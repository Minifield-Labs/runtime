//! Direct kernel qualification. No model or generation task runs in these timings.
use crate::measure::{Counts, Device, Options, Result, complete, delta, summary};
use minifield_engine_api::{
    AllocationClass, DecodeAttentionOps, DecodeBatchOps, DecodeConvOps, DecodeDenseOps,
    DecodePackedOps, GatedShortConvSpec, GqaSpec, InferenceOps, Shape, VerificationStatus,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Case {
    mode: &'static str,
    format: &'static str,
    t: usize,
    k: usize,
    n: usize,
    offset: usize,
    window: usize,
}

fn expected(device: &str, c: Case, batch: bool) -> Counts {
    let mut counts = Counts::new();
    let calls = if batch { 1 } else { c.t as u64 };
    match c.mode {
        "split" => {
            let long = (1..=c.t)
                .filter(|i| (c.offset + i) >= 256 && (c.window == 0 || c.window >= 256))
                .count();
            let launches = |n: usize| if batch { u64::from(n != 0) } else { n as u64 };
            if long < c.t {
                counts.insert("attention_flash_warp", launches(c.t - long));
            }
            if long > 0 {
                for name in ["attention_flash_splitk", "attention_flash_reduce"] {
                    counts.insert(name, launches(long));
                }
            }
            counts.insert("rect_copy", 2 * calls);
        }
        "conv" => {
            if calls == c.t as u64 && c.n > 1 {
                counts.insert("conv_step", calls);
            } else {
                counts.insert("conv_gate", calls);
                counts.insert("conv", calls);
            }
        }
        _ => {
            let pair = matches!(c.mode, "pair" | "fused_pair");
            let name = if c.mode == "dense" {
                if device == "wgpu" {
                    "gemv"
                } else if !c.k.is_multiple_of(4) || c.k < 64 {
                    "dense_linear"
                } else {
                    "dense_linear_gemv"
                }
            } else if device == "wgpu" {
                match c.mode {
                    "pair" => "packed_gemv_pair_nf4",
                    "down" => "packed_swiglu_gemv_nf4",
                    _ => "packed_gemv_nf4",
                }
            } else if device == "cuda:0" && c.k >= 1024 && c.n <= 2048 {
                if pair {
                    "packed_pair_gemv_k4"
                } else {
                    "packed_linear_gemv_k4"
                }
            } else if pair {
                "packed_pair_gemv"
            } else {
                "packed_linear_gemv"
            };
            counts.insert(name, calls);
        }
    }
    counts
}

fn validate(
    device: &str,
    case: Case,
    measured: Case,
    batch: bool,
    counts: &Counts,
    bits: &[u32],
    reference: &[u32],
) -> Result<()> {
    if case != measured
        || bits.is_empty()
        || bits != reference
        || (device != "cpu" && *counts != expected(device, case, batch))
    {
        return Err(
            format!("invalid {case:?} batch={batch} dispatch or result: {counts:?}").into(),
        );
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn evidence_must_be_from_matched_arms() {
    let c = Case {
        mode: "single",
        format: "nf4",
        t: 8,
        k: 128,
        n: 13,
        offset: 0,
        window: 0,
    };
    let good = expected("wgpu", c, true);
    let check = |other, counts: &Counts, words: &[u32]| {
        validate("wgpu", c, other, true, counts, words, &[1, 2])
    };
    assert!(check(c, &good, &[1, 2]).is_ok());
    assert!(
        check(
            Case {
                format: "int8",
                ..c
            },
            &good,
            &[1, 2]
        )
        .is_err()
    );
    assert!(check(Case { n: 14, ..c }, &good, &[1, 2]).is_err());
    assert!(check(Case { t: 7, ..c }, &good, &[1, 2]).is_err());
    assert!(check(c, &Counts::new(), &[1, 2]).is_err());
    assert!(check(c, &expected("wgpu", c, false), &[1, 2]).is_err());
    assert!(check(c, &good, &[1, 3]).is_err());
    assert!(check(c, &delta(&good, &good), &[1, 2]).is_err());
}

fn shape(n: usize, k: usize) -> minifield_engine_api::Result<Shape> {
    Shape::new(&[n as u64, k as u64])
}
fn data(n: usize, start: usize) -> Vec<f32> {
    (start..start + n)
        .map(|i| {
            f32::from(u8::try_from((i * 41 + i / 3 + 17) % 101).unwrap_or_default()) / 53. - 0.93
        })
        .collect()
}

fn weights<B: InferenceOps>(b: &mut B, c: Case) -> Result<Vec<B::Buffer>> {
    let mut w = Vec::new();
    if c.mode == "dense" || c.mode == "conv" {
        let (rows, width) = if c.mode == "conv" {
            (c.k, c.n)
        } else {
            (c.n, c.k)
        };
        let mut values = data(rows * width, 37);
        if c.mode == "conv" && width > 2 {
            values[..3].copy_from_slice(&[1e8, -1e8, 1.]);
        }
        if c.mode == "dense" {
            values.copy_within(0..width, width);
        }
        w.push(b.upload_f32_classified(shape(rows, width)?, &values, AllocationClass::Weight)?);
    } else if c.mode != "split" {
        let (left, right) = c.format.split_once('+').unwrap_or((c.format, c.format));
        let operands = if matches!(c.mode, "pair" | "fused_pair") {
            2
        } else {
            1
        };
        for (salt, format) in [left, right].into_iter().take(operands).enumerate() {
            let (per, pattern) = match format {
                "nf4" => (2, [0x70, 0x3f, 0xbd]),
                "int8" => (1, [0x89, 0x3f, 0x09]),
                "ternary" => (4, [0x19, 0x86, 0x42]),
                _ => return Err("invalid storage".into()),
            };
            let codes: Vec<_> = (0..c.k * c.n / per)
                .map(|i| pattern[(i + salt + i / 17) % 3])
                .collect();
            let scales: Vec<_> = (0..c.k * c.n / 128)
                .map(|i| {
                    if (i + salt).is_multiple_of(2) {
                        0.013
                    } else {
                        0.024
                    }
                })
                .collect();
            w.push(b.upload_u8_classified(
                shape(c.n, c.k / per)?,
                &codes,
                AllocationClass::Weight,
            )?);
            w.push(b.upload_f32_classified(
                shape(c.n, c.k / 128)?,
                &scales,
                AllocationClass::Weight,
            )?);
        }
    }
    Ok(w)
}

type Launch<B> = fn(
    &mut Arm<<B as InferenceOps>::Buffer>,
    &B,
    &[<B as InferenceOps>::Buffer],
    bool,
) -> Result<()>;

macro_rules! launch {
    ($backend:ident,$batch:ident,$case:expr,$plain:ident,$verify:ident,$($arg:expr),+) => {
        if $batch {
            let mut status=VerificationStatus::default();
            $backend.$verify($($arg,)+ &mut status)?;
            status.check($case.t-1)?;
        } else {$backend.$plain($($arg),+)?;}
    }
}

struct Arm<T> {
    case: Case,
    inputs: Vec<Vec<T>>,
    outputs: Vec<Vec<T>>,
    state: Vec<T>,
    len: u64,
}
impl<T> Arm<T> {
    fn stage<B: InferenceOps<Buffer = T>>(b: &mut B, c: Case, batch: bool) -> Result<Self> {
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        let mut state = Vec::new();
        let rows = if batch { c.t } else { 1 };
        let (widths, out) = match c.mode {
            "conv" => (vec![3 * c.k], c.k),
            "split" => (vec![4 * c.k, 2 * c.k, 2 * c.k], 4 * c.k),
            "down" => (vec![c.k, c.k], c.n),
            _ => (vec![c.k], c.n),
        };
        for i in (0..c.t).step_by(rows) {
            let mut x = Vec::new();
            for (j, &k) in widths.iter().enumerate() {
                x.push(b.upload_f32(shape(rows, k)?, &data(rows * k, i * k + 11 * j))?);
            }
            inputs.push(x);
            let mut y = vec![b.allocate_f32(shape(rows, out)?)?];
            if c.mode == "pair" {
                y.push(b.allocate_f32(shape(rows, out)?)?);
            }
            outputs.push(y);
        }
        if c.mode == "conv" {
            let mut h = data((c.n - 1) * c.k, 23);
            if c.n > 2 {
                h[0] = 1.;
                h[c.k] = 1.;
            }
            state.push(b.upload_f32(shape(c.n - 1, c.k)?, &h)?);
        }
        if c.mode == "split" {
            for j in [17, 41] {
                state.push(b.upload_f32(
                    shape(c.t + c.offset, 2 * c.k)?,
                    &data((c.t + c.offset) * 2 * c.k, j),
                )?);
            }
        }
        Ok(Self {
            case: c,
            inputs,
            outputs,
            state,
            len: c.offset as u64,
        })
    }
    fn dense<B: DecodeDenseOps<Buffer = T>>(&mut self, b: &B, w: &[T], batch: bool) -> Result<()> {
        for (input, out) in self.inputs.iter().zip(&mut self.outputs) {
            launch!(
                b,
                batch,
                self.case,
                linear,
                verify_linear,
                &mut out[0],
                &input[0],
                &w[0]
            );
        }
        Ok(())
    }
    fn packed<B: DecodePackedOps<Buffer = T>>(
        &mut self,
        b: &B,
        w: &[T],
        batch: bool,
    ) -> Result<()> {
        for (input, out) in self.inputs.iter().zip(&mut self.outputs) {
            match self.case.mode {
                "single" => launch!(
                    b,
                    batch,
                    self.case,
                    packed_linear,
                    verify_packed_linear,
                    &mut out[0],
                    &input[0],
                    &w[0],
                    &w[1]
                ),
                "pair" => {
                    let (left, right) = out.split_at_mut(1);
                    launch!(
                        b,
                        batch,
                        self.case,
                        packed_linear_pair,
                        verify_packed_linear_pair,
                        &mut left[0],
                        &mut right[0],
                        &input[0],
                        &w[0],
                        &w[1],
                        &w[2],
                        &w[3]
                    );
                }
                "down" => launch!(
                    b,
                    batch,
                    self.case,
                    packed_swiglu_linear,
                    verify_packed_swiglu_linear,
                    &mut out[0],
                    &input[0],
                    &input[1],
                    &w[0],
                    &w[1]
                ),
                "fused_pair" => launch!(
                    b,
                    batch,
                    self.case,
                    packed_swiglu_pair,
                    verify_packed_swiglu_pair,
                    &mut out[0],
                    &input[0],
                    &w[0],
                    &w[1],
                    &w[2],
                    &w[3]
                ),
                _ => return Err("unknown packed operation".into()),
            }
        }
        Ok(())
    }
    fn conv<B: DecodeConvOps<Buffer = T>>(&mut self, b: &B, w: &[T], batch: bool) -> Result<()> {
        let spec = GatedShortConvSpec::new(self.case.k.try_into()?, self.case.n.try_into()?)?;
        for (input, out) in self.inputs.iter().zip(&mut self.outputs) {
            launch!(
                b,
                batch,
                self.case,
                gated_short_convolution,
                verify_gated_short_convolution,
                &mut out[0],
                &input[0],
                &w[0],
                &mut self.state[0],
                spec
            );
        }
        Ok(())
    }
    fn attention<B: DecodeAttentionOps<Buffer = T>>(
        &mut self,
        b: &B,
        _weights: &[T],
        batch: bool,
    ) -> Result<()> {
        let mut spec = GqaSpec::new(4, 2, self.case.k.try_into()?)?;
        if self.case.window != 0 {
            spec = spec.with_window(self.case.window.try_into()?)?;
        }
        let (key, value) = self.state.split_at_mut(1);
        for (input, out) in self.inputs.iter().zip(&mut self.outputs) {
            launch!(
                b,
                batch,
                self.case,
                causal_gqa,
                verify_causal_gqa,
                &mut out[0],
                &input[0],
                &input[1],
                &input[2],
                &mut key[0],
                &mut value[0],
                &mut self.len,
                spec
            );
        }
        Ok(())
    }
    fn read<B: InferenceOps<Buffer = T>>(&self, b: &B) -> Result<Vec<u32>> {
        let mut bits = Vec::new();
        for j in 0..self.outputs[0].len() {
            for out in &self.outputs {
                readback(b, &out[j], &mut bits)?;
            }
        }
        for item in &self.state {
            readback(b, item, &mut bits)?;
        }
        if self.case.mode == "split" && self.len != (self.case.offset + self.case.t) as u64 {
            return Err("incorrect KV length".into());
        }
        Ok(bits)
    }
}
fn readback<B: InferenceOps>(b: &B, item: &B::Buffer, bits: &mut Vec<u32>) -> Result<()> {
    for x in complete(b.read_f32_async(item)?)? {
        if !x.is_finite() {
            return Err("nonfinite operation output".into());
        }
        bits.push(x.to_bits());
    }
    Ok(())
}

fn measure<B: Device>(b: &mut B, c: Case, opts: Options<'_>, execute: Launch<B>) -> Result<Value> {
    let w = weights(b, c)?;
    if opts.cycles == 0 && c.t == 7 {
        let mut invalid = Arm::stage(b, c, true)?;
        invalid.outputs[0][0] = b.allocate_f32(shape(c.t + 1, 1)?)?;
        if execute(&mut invalid, b, &w, true).is_ok() {
            return Err("invalid output geometry accepted".into());
        }
    }
    let mut pairs = Vec::new();
    let mut warmups = Vec::new();
    let mut times = [Vec::new(), Vec::new()];
    let repetitions = if opts.cycles == 0 { 1 } else { 4 };
    for i in 0..opts.warmups + opts.cycles.max(1) {
        let mut arms = [Arm::stage(b, c, false)?, Arm::stage(b, c, true)?];
        let mut pair = json!({"first":if i%2==0 {"serial"}else{"batch"}});
        let mut reference = None;
        for index in [i % 2, 1 - i % 2] {
            let batch = index == 1;
            let arm = &mut arms[index];
            let mut seconds = 0.;
            let mut samples = Vec::new();
            for rep in 0..repetitions {
                if rep > 0 && !arm.state.is_empty() {
                    *arm = Arm::stage(b, c, batch)?;
                }
                complete(b.fence()?)?;
                let before = b.counts();
                let start = Instant::now();
                execute(arm, b, &w, batch)?;
                complete(b.fence()?)?;
                let elapsed = start.elapsed().as_secs_f64();
                let counts = delta(&before, &b.counts());
                let bits = arm.read(b)?;
                validate(
                    B::NAME,
                    c,
                    arm.case,
                    batch,
                    &counts,
                    &bits,
                    reference.as_deref().unwrap_or(&bits),
                )?;
                if reference.is_none() {
                    reference = Some(bits);
                }
                seconds += elapsed;
                samples.push(json!({"seconds":elapsed,"dispatch":counts}));
            }
            if i >= opts.warmups {
                times[index].push(seconds);
            }
            pair[if batch { "batch" } else { "serial" }] =
                json!({"seconds":seconds,"samples":samples});
        }
        let mut hash = Sha256::new();
        for v in reference.ok_or("missing reference")? {
            hash.update(v.to_le_bytes());
        }
        pair["output_sha256"] = json!(format!("{:x}", hash.finalize()));
        if i < opts.warmups {
            warmups.push(pair);
        } else {
            pairs.push(pair);
        }
    }
    let control = c.t == 1
        || (c.mode == "split" && (c.window == 255 || c.offset + c.t < 256))
        || (c.mode == "dense" && B::NAME != "wgpu" && !c.k.is_multiple_of(4));
    Ok(
        json!({"operation":c.mode,"format":c.format,"T":c.t,"K":c.k,"N":c.n,"offset":c.offset,"window":c.window,"control":control,"repetitions":repetitions,"warmups":warmups,"pairs":pairs,"latency":summary(&times)}),
    )
}

fn attention_widths(device: &str) -> [usize; 2] {
    // CPU recomputes the attention dot for every output channel.
    // Keep all visibility boundaries even in compact workspace tests.
    if cfg!(debug_assertions) && device == "cpu" {
        [4, 8]
    } else {
        [64, 128]
    }
}

fn packed_cases(
    device: &str,
    base: Case,
    mut record: impl FnMut(Case) -> Result<()>,
) -> Result<()> {
    let shapes: &[(usize, usize)] = match device {
        "cuda" => &[(384, 31), (1024, 257), (1024, 2051)],
        "cpu" => &[(128, 13)],
        _ => &[(128, 13), (384, 4097)],
    };
    for &(k, n) in shapes {
        for format in ["nf4", "int8", "ternary"] {
            if device == "wgpu" && format != "nf4" {
                continue;
            }
            for mode in ["single", "pair", "down", "fused_pair"] {
                if device == "wgpu" && mode == "fused_pair" {
                    continue;
                }
                record(Case {
                    mode,
                    format,
                    k,
                    n,
                    ..base
                })?;
            }
        }
        if device == "metal" {
            for format in [
                "nf4+int8",
                "nf4+ternary",
                "int8+nf4",
                "int8+ternary",
                "ternary+nf4",
                "ternary+int8",
            ] {
                for mode in ["pair", "fused_pair"] {
                    record(Case {
                        mode,
                        format,
                        k,
                        n,
                        ..base
                    })?;
                }
            }
        }
    }
    Ok(())
}

pub fn run<B: Device + DecodeBatchOps>(
    b: &mut B,
    name: &str,
    opts: Options<'_>,
) -> Result<Vec<Value>> {
    let device = B::NAME.split(':').next().ok_or("missing device")?;
    let (prefix, op) = name.split_once('_').ok_or("invalid operation")?;
    if prefix != device {
        return Err("operation requires a different device".into());
    }
    let mut results = Vec::new();
    let ts: &[usize] = if device == "cuda" {
        &[1, 4, 5, 7, 8, 9, 16]
    } else {
        &[1, 7, 8, 9, 16]
    };
    for &t in ts {
        let base = Case {
            mode: "dense",
            format: "f32",
            t,
            k: 128,
            n: 13,
            offset: 0,
            window: 0,
        };
        let mut record = |c: Case| -> Result<()> {
            let launch: Launch<B> = match c.mode {
                "dense" => Arm::dense::<B>,
                "split" => Arm::attention::<B>,
                "conv" => Arm::conv::<B>,
                _ => Arm::packed::<B>,
            };
            results.push(measure(b, c, opts, launch)?);
            Ok(())
        };
        match (device, op) {
            (_, "dense") => {
                for (k, n) in [
                    (128, 13),
                    (127, 37),
                    (384, if device == "cpu" { 29 } else { 4097 }),
                ] {
                    record(Case { k, n, ..base })?;
                }
            }
            ("metal" | "cuda" | "cpu", "packed") | ("wgpu", "nf4") => {
                packed_cases(device, base, record)?;
            }
            ("wgpu" | "cpu", "conv") => {
                for n in [3, 19] {
                    record(Case {
                        k: 67,
                        n,
                        mode: "conv",
                        ..base
                    })?;
                }
            }
            ("cuda" | "cpu", "split") => {
                for k in attention_widths(device) {
                    for (offset, window) in [(254, 0), (345, 0), (255, 256), (254, 255)] {
                        record(Case {
                            k,
                            n: 4,
                            offset,
                            window,
                            mode: "split",
                            ..base
                        })?;
                    }
                }
            }
            _ => return Err("unsupported device operation".into()),
        }
    }
    Ok(results)
}
