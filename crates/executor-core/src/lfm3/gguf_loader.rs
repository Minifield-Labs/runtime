//! Filesystem-free GGUF v3 parser and LFM3-Audio-2B weight loaders.
//!
//! Supports `GGML_TYPE_F32` (0) and `GGML_TYPE_Q8_0` (8) tensors, matching the official
//! `LFM3-Audio-2B-Q8_0.gguf` and `mmproj-LFM3-Audio-2B-Q8_0.gguf` artifacts.

use super::{
    DepthformerWeights, Lfm3AttnWeights, Lfm3BackboneConfig, Lfm3BackboneWeights, Lfm3ConvWeights,
    Lfm3FfnWeights, Lfm3LayerKind, Lfm3LayerOpWeights, Lfm3LayerWeights, LinearWeight,
    LiquidCodecWeights,
};
use minifield_engine_api::{AllocationClass, ExecutorError, InferenceOps, Result, Shape};
use std::collections::BTreeMap;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_Q8_0: u32 = 8;
const Q8_0_BLOCK_ELEMS: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 34;

/// How quantized (`Q8_0`) linear and embedding tensors are uploaded to the backend.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GgufQuantMode {
    /// Dequantize `Q8_0` blocks directly to dense `F32` for exact reference parity checks.
    DenseF32,
    /// Repack `Q8_0` (group-32) into native `minifield.int8.v1` (group-128) whenever `in_dim % 128 == 0`.
    RepackInt8,
}

/// Parsed GGUF tensor descriptor pointing into the caller's byte buffer.
#[derive(Clone, Debug)]
pub struct GgufTensorMeta {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub data_offset: usize,
    pub data_len: usize,
}

/// Parsed GGUF v3 file index over a borrowed byte slice.
pub struct GgufFile<'a> {
    bytes: &'a [u8],
    tensors: BTreeMap<String, GgufTensorMeta>,
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(ExecutorError::Overflow("GGUF cursor overflow"))?;
        if end > self.bytes.len() {
            return Err(ExecutorError::InvalidLayout("GGUF buffer truncated"));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_str(&mut self) -> Result<String> {
        let len = usize::try_from(self.read_u64()?)
            .map_err(|_| ExecutorError::Overflow("GGUF string length exceeds usize"))?;
        let raw = self.take(len)?;
        Ok(String::from_utf8_lossy(raw).into_owned())
    }

    fn skip_value(&mut self, vtype: u32) -> Result<Option<u64>> {
        match vtype {
            0 | 1 | 7 => {
                let b = self.take(1)?;
                Ok(Some(u64::from(b[0])))
            }
            2 | 3 => {
                let b = self.take(2)?;
                Ok(Some(u64::from(u16::from_le_bytes([b[0], b[1]]))))
            }
            4..=6 => {
                let v = self.read_u32()?;
                Ok(Some(u64::from(v)))
            }
            8 => {
                let len = usize::try_from(self.read_u64()?)
                    .map_err(|_| ExecutorError::Overflow("GGUF string length exceeds usize"))?;
                let _ = self.take(len)?;
                Ok(None)
            }
            9 => {
                let elem_type = self.read_u32()?;
                let count = usize::try_from(self.read_u64()?)
                    .map_err(|_| ExecutorError::Overflow("GGUF array length exceeds usize"))?;
                for _ in 0..count {
                    let _ = self.skip_value(elem_type)?;
                }
                Ok(None)
            }
            10..=12 => {
                let v = self.read_u64()?;
                Ok(Some(v))
            }
            _ => Err(ExecutorError::InvalidLayout("unknown GGUF metadata type")),
        }
    }
}

/// Convert IEEE 754 binary16 bits to `f32`.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let val = (mant as f32) * f32::from_bits(0x3380_0000); // 2^-24
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

fn tensor_byte_len(ggml_type: u32, elem_count: u64) -> Result<usize> {
    let count = usize::try_from(elem_count)
        .map_err(|_| ExecutorError::Overflow("tensor element count exceeds usize"))?;
    match ggml_type {
        GGML_TYPE_F32 => count
            .checked_mul(4)
            .ok_or(ExecutorError::Overflow("F32 tensor byte length overflows")),
        GGML_TYPE_Q8_0 => {
            if count % Q8_0_BLOCK_ELEMS != 0 {
                return Err(ExecutorError::InvalidLayout(
                    "Q8_0 element count must be a multiple of 32",
                ));
            }
            (count / Q8_0_BLOCK_ELEMS)
                .checked_mul(Q8_0_BLOCK_BYTES)
                .ok_or(ExecutorError::Overflow("Q8_0 tensor byte length overflows"))
        }
        _ => Err(ExecutorError::InvalidDType(
            "unsupported GGUF tensor type (only F32 and Q8_0 are supported)",
        )),
    }
}

/// Parse a GGUF v3 binary buffer into an indexed tensor map.
pub fn parse_gguf(bytes: &[u8]) -> Result<GgufFile<'_>> {
    let mut cur = Cursor::new(bytes);
    if cur.take(4)? != GGUF_MAGIC {
        return Err(ExecutorError::InvalidLayout("invalid GGUF magic header"));
    }
    let version = cur.read_u32()?;
    if version != 3 {
        return Err(ExecutorError::InvalidLayout("only GGUF v3 is supported"));
    }
    let n_tensors = usize::try_from(cur.read_u64()?)
        .map_err(|_| ExecutorError::Overflow("GGUF tensor count exceeds usize"))?;
    let n_kv = usize::try_from(cur.read_u64()?)
        .map_err(|_| ExecutorError::Overflow("GGUF KV count exceeds usize"))?;

    let mut alignment = 32_usize;
    for _ in 0..n_kv {
        let key = cur.read_str()?;
        let vtype = cur.read_u32()?;
        let num = cur.skip_value(vtype)?;
        if key == "general.alignment"
            && let Some(a) = num
        {
            let a_usize = usize::try_from(a)
                .map_err(|_| ExecutorError::Overflow("GGUF alignment exceeds usize"))?;
            if a_usize > 0 {
                alignment = a_usize;
            }
        }
    }

    let mut raw_entries = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = cur.read_str()?;
        let n_dims = usize::try_from(cur.read_u32()?)
            .map_err(|_| ExecutorError::Overflow("GGUF rank exceeds usize"))?;
        let mut dims = Vec::with_capacity(n_dims);
        let mut elems = 1_u64;
        for _ in 0..n_dims {
            let d = cur.read_u64()?;
            elems = elems.checked_mul(d).ok_or(ExecutorError::Overflow(
                "GGUF tensor element count overflows",
            ))?;
            dims.push(d);
        }
        let ggml_type = cur.read_u32()?;
        let rel_offset = usize::try_from(cur.read_u64()?)
            .map_err(|_| ExecutorError::Overflow("GGUF tensor offset exceeds usize"))?;
        let data_len = tensor_byte_len(ggml_type, elems)?;
        raw_entries.push((name, dims, ggml_type, rel_offset, data_len));
    }

    let data_base = cur
        .pos
        .checked_add(alignment - 1)
        .ok_or(ExecutorError::Overflow("GGUF data alignment overflows"))?
        / alignment
        * alignment;

    let mut tensors = BTreeMap::new();
    for (name, dims, ggml_type, rel_offset, data_len) in raw_entries {
        let data_offset = data_base
            .checked_add(rel_offset)
            .ok_or(ExecutorError::Overflow("GGUF tensor data offset overflows"))?;
        let end = data_offset
            .checked_add(data_len)
            .ok_or(ExecutorError::Overflow("GGUF tensor end offset overflows"))?;
        if end > bytes.len() {
            return Err(ExecutorError::OutOfBounds(
                "GGUF tensor data exceeds buffer length",
            ));
        }
        tensors.insert(
            name.clone(),
            GgufTensorMeta {
                name,
                dims,
                ggml_type,
                data_offset,
                data_len,
            },
        );
    }

    Ok(GgufFile { bytes, tensors })
}

fn decode_raw_f32(raw: &[u8], ggml_type: u32, expected_elems: usize) -> Result<Vec<f32>> {
    match ggml_type {
        GGML_TYPE_F32 => {
            if raw.len() != expected_elems * 4 {
                return Err(ExecutorError::InvalidShape("F32 tensor byte size mismatch"));
            }
            let mut out = Vec::new();
            out.try_reserve_exact(expected_elems)
                .map_err(|_| ExecutorError::ResourceLimit("F32 decode allocation failed"))?;
            for w in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([w[0], w[1], w[2], w[3]]));
            }
            Ok(out)
        }
        GGML_TYPE_Q8_0 => {
            if expected_elems % Q8_0_BLOCK_ELEMS != 0 {
                return Err(ExecutorError::InvalidShape(
                    "Q8_0 element count not divisible by 32",
                ));
            }
            let n_blocks = expected_elems / Q8_0_BLOCK_ELEMS;
            if raw.len() != n_blocks * Q8_0_BLOCK_BYTES {
                return Err(ExecutorError::InvalidShape(
                    "Q8_0 tensor byte size mismatch",
                ));
            }
            let mut out = Vec::new();
            out.try_reserve_exact(expected_elems)
                .map_err(|_| ExecutorError::ResourceLimit("Q8_0 decode allocation failed"))?;
            for blk in raw.chunks_exact(Q8_0_BLOCK_BYTES) {
                let scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for &q_byte in &blk[2..] {
                    let q = i8::from_ne_bytes([q_byte]);
                    out.push(f32::from(q) * scale);
                }
            }
            Ok(out)
        }
        _ => Err(ExecutorError::InvalidDType("unsupported GGUF tensor type")),
    }
}

#[allow(clippy::cast_possible_truncation)]
fn repack_q8_0_to_int8_g128(
    raw: &[u8],
    out_dim: usize,
    in_dim: usize,
) -> Result<(Vec<u8>, Vec<f32>)> {
    if in_dim % 128 != 0 {
        return Err(ExecutorError::InvalidShape(
            "INT8 group-128 repack requires in_dim divisible by 128",
        ));
    }
    let total_elems = out_dim
        .checked_mul(in_dim)
        .ok_or(ExecutorError::Overflow("repack element count overflows"))?;
    let groups_per_row = in_dim / 128;
    let total_groups = out_dim
        .checked_mul(groups_per_row)
        .ok_or(ExecutorError::Overflow("repack group count overflows"))?;
    let expected_bytes = (total_elems / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;
    if raw.len() != expected_bytes {
        return Err(ExecutorError::InvalidShape(
            "Q8_0 byte length mismatch during INT8 repack",
        ));
    }

    let mut codes = Vec::new();
    codes
        .try_reserve_exact(total_elems)
        .map_err(|_| ExecutorError::ResourceLimit("INT8 codes allocation failed"))?;
    let mut scales = Vec::new();
    scales
        .try_reserve_exact(total_groups)
        .map_err(|_| ExecutorError::ResourceLimit("INT8 scales allocation failed"))?;

    let mut group_vals = [0.0_f32; 128];
    for group_raw in raw.chunks_exact(4 * Q8_0_BLOCK_BYTES) {
        let mut max_abs = 0.0_f32;
        for (bi, blk) in group_raw.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
            let scale = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let base = bi * Q8_0_BLOCK_ELEMS;
            for (j, &q_byte) in blk[2..].iter().enumerate() {
                let v = f32::from(i8::from_ne_bytes([q_byte])) * scale;
                group_vals[base + j] = v;
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
        }
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        let inv = if max_abs > 0.0 { 127.0 / max_abs } else { 0.0 };
        scales.push(scale);
        for &v in &group_vals {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            codes.push(q.to_ne_bytes()[0]);
        }
    }
    Ok((codes, scales))
}

impl<'a> GgufFile<'a> {
    /// Look up tensor metadata by exact name.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&GgufTensorMeta> {
        self.tensors.get(name)
    }

    fn tensor_data(&self, name: &str) -> Result<(&GgufTensorMeta, &'a [u8])> {
        let meta = self
            .tensors
            .get(name)
            .ok_or(ExecutorError::MissingRequiredTensor)?;
        let slice = &self.bytes[meta.data_offset..meta.data_offset + meta.data_len];
        Ok((meta, slice))
    }

    /// Decode a GGUF tensor to host `Vec<f32>` verifying total element count matches `target_shape`.
    pub fn read_f32_vec(&self, name: &str, target_shape: &[u64]) -> Result<Vec<f32>> {
        let (meta, raw) = self.tensor_data(name)?;
        let expected = usize::try_from(Shape::new(target_shape)?.element_count()?)
            .map_err(|_| ExecutorError::Overflow("target shape count exceeds usize"))?;
        decode_raw_f32(raw, meta.ggml_type, expected)
    }

    /// Upload a dense F32 tensor into the backend.
    pub fn upload_f32<B: InferenceOps>(
        &self,
        backend: &mut B,
        name: &str,
        target_shape: &[u64],
    ) -> Result<B::Buffer> {
        let values = self.read_f32_vec(name, target_shape)?;
        backend.upload_f32_classified(Shape::new(target_shape)?, &values, AllocationClass::Weight)
    }

    /// Upload a 2D linear/embedding weight `[out_dim, in_dim]`, optionally repacking `Q8_0` to native INT8.
    pub fn upload_linear<B: InferenceOps>(
        &self,
        backend: &mut B,
        name: &str,
        out_dim: u64,
        in_dim: u64,
        mode: GgufQuantMode,
    ) -> Result<LinearWeight<B>> {
        let (meta, raw) = self.tensor_data(name)?;
        let out_u = usize::try_from(out_dim)
            .map_err(|_| ExecutorError::Overflow("out_dim exceeds usize"))?;
        let in_u =
            usize::try_from(in_dim).map_err(|_| ExecutorError::Overflow("in_dim exceeds usize"))?;
        if mode == GgufQuantMode::RepackInt8
            && meta.ggml_type == GGML_TYPE_Q8_0
            && in_dim % 128 == 0
        {
            let (codes, scales) = repack_q8_0_to_int8_g128(raw, out_u, in_u)?;
            let code_buf = backend.upload_u8_classified(
                Shape::new(&[out_dim, in_dim])?,
                &codes,
                AllocationClass::Weight,
            )?;
            let scale_buf = backend.upload_f32_classified(
                Shape::new(&[out_dim, in_dim / 128])?,
                &scales,
                AllocationClass::Weight,
            )?;
            return Ok(LinearWeight::Packed {
                codes: code_buf,
                scales: scale_buf,
            });
        }
        let values = decode_raw_f32(raw, meta.ggml_type, out_u * in_u)?;
        let buf = backend.upload_f32_classified(
            Shape::new(&[out_dim, in_dim])?,
            &values,
            AllocationClass::Weight,
        )?;
        Ok(LinearWeight::Dense(buf))
    }

    /// Upload `count` equal contiguous slices `[out_dim, in_dim]` from a stacked tensor.
    pub fn upload_linear_slices<B: InferenceOps>(
        &self,
        backend: &mut B,
        name: &str,
        count: usize,
        out_dim: u64,
        in_dim: u64,
        mode: GgufQuantMode,
    ) -> Result<Vec<LinearWeight<B>>> {
        let (meta, raw) = self.tensor_data(name)?;
        let out_u = usize::try_from(out_dim)
            .map_err(|_| ExecutorError::Overflow("out_dim exceeds usize"))?;
        let in_u =
            usize::try_from(in_dim).map_err(|_| ExecutorError::Overflow("in_dim exceeds usize"))?;
        let slice_elems = out_u
            .checked_mul(in_u)
            .ok_or(ExecutorError::Overflow("slice element count overflows"))?;
        let slice_bytes = tensor_byte_len(
            meta.ggml_type,
            u64::try_from(slice_elems)
                .map_err(|_| ExecutorError::Overflow("slice elems exceeds u64"))?,
        )?;
        if raw.len() != count * slice_bytes {
            return Err(ExecutorError::InvalidShape(
                "stacked GGUF tensor byte length mismatch",
            ));
        }
        let mut weights = Vec::with_capacity(count);
        for i in 0..count {
            let slice = &raw[i * slice_bytes..(i + 1) * slice_bytes];
            if mode == GgufQuantMode::RepackInt8
                && meta.ggml_type == GGML_TYPE_Q8_0
                && in_dim % 128 == 0
            {
                let (codes, scales) = repack_q8_0_to_int8_g128(slice, out_u, in_u)?;
                let code_buf = backend.upload_u8_classified(
                    Shape::new(&[out_dim, in_dim])?,
                    &codes,
                    AllocationClass::Weight,
                )?;
                let scale_buf = backend.upload_f32_classified(
                    Shape::new(&[out_dim, in_dim / 128])?,
                    &scales,
                    AllocationClass::Weight,
                )?;
                weights.push(LinearWeight::Packed {
                    codes: code_buf,
                    scales: scale_buf,
                });
            } else {
                let values = decode_raw_f32(slice, meta.ggml_type, slice_elems)?;
                let buf = backend.upload_f32_classified(
                    Shape::new(&[out_dim, in_dim])?,
                    &values,
                    AllocationClass::Weight,
                )?;
                weights.push(LinearWeight::Dense(buf));
            }
        }
        Ok(weights)
    }
}

/// Load the 24-layer LFM3 backbone from `LFM3-Audio-2B-Q8_0.gguf`.
#[allow(clippy::too_many_lines)]
pub fn load_lfm3_backbone_gguf<B: InferenceOps>(
    backend: &mut B,
    gguf_bytes: &[u8],
    cfg: &Lfm3BackboneConfig,
    mode: GgufQuantMode,
) -> Result<Lfm3BackboneWeights<B>> {
    cfg.validate()?;
    let gguf = parse_gguf(gguf_bytes)?;
    let h = u64::from(cfg.hidden_size);
    let ffn = u64::from(cfg.ffn_size);
    let q_dim = u64::from(cfg.query_heads) * u64::from(cfg.head_dim);
    let kv_dim = u64::from(cfg.kv_heads) * u64::from(cfg.head_dim);
    let d = u64::from(cfg.head_dim);

    let embed_tokens = Some(gguf.upload_linear(
        backend,
        "token_embd.weight",
        u64::from(cfg.vocab_size),
        h,
        mode,
    )?);

    let mut layers = Vec::with_capacity(cfg.layers.len());
    for (i, &kind) in cfg.layers.iter().enumerate() {
        let operator_norm = gguf.upload_f32(backend, &format!("blk.{i}.attn_norm.weight"), &[h])?;
        let post_operator_norm = if cfg.use_sandwich_norm {
            Some(gguf.upload_f32(
                backend,
                &format!("blk.{i}.post_attention_norm.weight"),
                &[h],
            )?)
        } else {
            None
        };

        let op = match kind {
            Lfm3LayerKind::ShortConv => Lfm3LayerOpWeights::ShortConv(Lfm3ConvWeights {
                in_proj: gguf.upload_linear(
                    backend,
                    &format!("blk.{i}.shortconv.in_proj.weight"),
                    3 * h,
                    h,
                    mode,
                )?,
                conv_kernel: gguf.upload_f32(
                    backend,
                    &format!("blk.{i}.shortconv.conv.weight"),
                    &[h, u64::from(cfg.conv_width)],
                )?,
                out_proj: gguf.upload_linear(
                    backend,
                    &format!("blk.{i}.shortconv.out_proj.weight"),
                    h,
                    h,
                    mode,
                )?,
            }),
            Lfm3LayerKind::FullAttention | Lfm3LayerKind::SlidingAttention => {
                let gate_proj = if cfg.use_attn_gate {
                    Some(gguf.upload_linear(
                        backend,
                        &format!("blk.{i}.attn_gate.weight"),
                        u64::from(cfg.query_heads),
                        h,
                        mode,
                    )?)
                } else {
                    None
                };
                Lfm3LayerOpWeights::Attention(Lfm3AttnWeights {
                    q_proj: gguf.upload_linear(
                        backend,
                        &format!("blk.{i}.attn_q.weight"),
                        q_dim,
                        h,
                        mode,
                    )?,
                    k_proj: gguf.upload_linear(
                        backend,
                        &format!("blk.{i}.attn_k.weight"),
                        kv_dim,
                        h,
                        mode,
                    )?,
                    v_proj: gguf.upload_linear(
                        backend,
                        &format!("blk.{i}.attn_v.weight"),
                        kv_dim,
                        h,
                        mode,
                    )?,
                    o_proj: gguf.upload_linear(
                        backend,
                        &format!("blk.{i}.attn_output.weight"),
                        h,
                        q_dim,
                        mode,
                    )?,
                    q_norm: gguf.upload_f32(
                        backend,
                        &format!("blk.{i}.attn_q_norm.weight"),
                        &[d],
                    )?,
                    k_norm: gguf.upload_f32(
                        backend,
                        &format!("blk.{i}.attn_k_norm.weight"),
                        &[d],
                    )?,
                    gate_proj,
                })
            }
        };

        let ffn_norm = gguf.upload_f32(backend, &format!("blk.{i}.ffn_norm.weight"), &[h])?;
        let post_ffn_norm = if cfg.use_sandwich_norm {
            Some(gguf.upload_f32(backend, &format!("blk.{i}.post_ffw_norm.weight"), &[h])?)
        } else {
            None
        };
        let ffn_w = Lfm3FfnWeights {
            w1: gguf.upload_linear(backend, &format!("blk.{i}.ffn_gate.weight"), ffn, h, mode)?,
            w3: gguf.upload_linear(backend, &format!("blk.{i}.ffn_up.weight"), ffn, h, mode)?,
            w2: gguf.upload_linear(backend, &format!("blk.{i}.ffn_down.weight"), h, ffn, mode)?,
        };
        layers.push(Lfm3LayerWeights {
            operator_norm,
            post_operator_norm,
            op,
            ffn_norm,
            post_ffn_norm,
            ffn: ffn_w,
        });
    }

    let final_norm = gguf.upload_f32(backend, "output_norm.weight", &[h])?;
    Ok(Lfm3BackboneWeights {
        embed_tokens,
        layers,
        final_norm,
    })
}

/// Load the 3-layer `MaskGIT` Depthformer from `mmproj-LFM3-Audio-2B-Q8_0.gguf`.
#[allow(clippy::too_many_lines)]
pub fn load_depthformer_gguf<B: InferenceOps>(
    backend: &mut B,
    mmproj_bytes: &[u8],
    cfg: &Lfm3BackboneConfig,
    lm_hidden: u32,
    mode: GgufQuantMode,
) -> Result<DepthformerWeights<B>> {
    cfg.validate()?;
    let gguf = parse_gguf(mmproj_bytes)?;
    let n_cb = 12_usize;
    let n_vocab = u64::from(cfg.vocab_size);
    let h = u64::from(cfg.hidden_size);
    let lm_h = u64::from(lm_hidden);
    let ffn = u64::from(cfg.ffn_size);
    let q_dim = u64::from(cfg.query_heads) * u64::from(cfg.head_dim);
    let kv_dim = u64::from(cfg.kv_heads) * u64::from(cfg.head_dim);
    let d = u64::from(cfg.head_dim);

    let proj_in_weight =
        gguf.upload_linear(backend, "a.gen.code.proj_in.weight", 12 * h, lm_h, mode)?;
    let proj_in_bias = gguf.upload_f32(backend, "a.gen.code.proj_in.bias", &[12 * h])?;
    let mask_embd = gguf.upload_f32(backend, "a.gen.code.mask_embd", &[1, h])?;
    let codebook_embds =
        gguf.upload_linear_slices(backend, "a.gen.code.embd.weight", n_cb, n_vocab, h, mode)?;
    let out_embds = gguf.upload_linear_slices(
        backend,
        "a.gen.code.out_embd.weight",
        n_cb,
        n_vocab,
        lm_h,
        mode,
    )?;

    let mut layers = Vec::with_capacity(cfg.layers.len());
    for i in 0..cfg.layers.len() {
        let lp = format!("a.gen.code.blk.{i}");
        let operator_norm = gguf.upload_f32(backend, &format!("{lp}.ln1.weight"), &[h])?;
        let gate_proj = if cfg.use_attn_gate {
            Some(gguf.upload_linear(
                backend,
                &format!("{lp}.attn_gate.weight"),
                u64::from(cfg.query_heads),
                h,
                mode,
            )?)
        } else {
            None
        };
        let attn = Lfm3AttnWeights {
            q_proj: gguf.upload_linear(backend, &format!("{lp}.attn_q.weight"), q_dim, h, mode)?,
            k_proj: gguf.upload_linear(backend, &format!("{lp}.attn_k.weight"), kv_dim, h, mode)?,
            v_proj: gguf.upload_linear(backend, &format!("{lp}.attn_v.weight"), kv_dim, h, mode)?,
            o_proj: gguf.upload_linear(
                backend,
                &format!("{lp}.attn_out.weight"),
                h,
                q_dim,
                mode,
            )?,
            q_norm: gguf.upload_f32(backend, &format!("{lp}.attn_q_norm.weight"), &[d])?,
            k_norm: gguf.upload_f32(backend, &format!("{lp}.attn_k_norm.weight"), &[d])?,
            gate_proj,
        };
        let ffn_norm = gguf.upload_f32(backend, &format!("{lp}.ln2.weight"), &[h])?;
        let ffn_w = Lfm3FfnWeights {
            w1: gguf.upload_linear(backend, &format!("{lp}.ffn_gate.weight"), ffn, h, mode)?,
            w3: gguf.upload_linear(backend, &format!("{lp}.ffn_up.weight"), ffn, h, mode)?,
            w2: gguf.upload_linear(backend, &format!("{lp}.ffn_down.weight"), h, ffn, mode)?,
        };
        layers.push(Lfm3LayerWeights {
            operator_norm,
            post_operator_norm: None,
            op: Lfm3LayerOpWeights::Attention(attn),
            ffn_norm,
            post_ffn_norm: None,
            ffn: ffn_w,
        });
    }

    let final_norm = gguf.upload_f32(backend, "a.gen.code.output_norm.weight", &[h])?;
    let head_norm = gguf.upload_f32(backend, "a.gen.code.head_norm.weight", &[12, h])?;

    Ok(DepthformerWeights {
        proj_in_weight,
        proj_in_bias,
        mask_embd,
        codebook_embds,
        out_embds,
        backbone: Lfm3BackboneWeights {
            embed_tokens: None,
            layers,
            final_norm,
        },
        head_norm,
    })
}

/// Load the 8-layer `LiquidCodec` decoder from `mmproj-LFM3-Audio-2B-Q8_0.gguf`.
#[allow(clippy::too_many_lines)]
pub fn load_liquid_codec_gguf<B: InferenceOps>(
    backend: &mut B,
    mmproj_bytes: &[u8],
    cfg: &Lfm3BackboneConfig,
    mode: GgufQuantMode,
) -> Result<LiquidCodecWeights<B>> {
    cfg.validate()?;
    let gguf = parse_gguf(mmproj_bytes)?;
    let h = u64::from(cfg.hidden_size);
    let ffn = u64::from(cfg.ffn_size);
    let q_dim = u64::from(cfg.query_heads) * u64::from(cfg.head_dim);
    let kv_dim = u64::from(cfg.kv_heads) * u64::from(cfg.head_dim);
    let d = u64::from(cfg.head_dim);

    let quant_codebook = gguf.read_f32_vec("a.gen.wav.quant.first.codebook.weight", &[2016, 4])?;
    let quant_out_weight = gguf.upload_linear(
        backend,
        "a.gen.wav.quant.first.out_proj.weight",
        256,
        48,
        GgufQuantMode::DenseF32,
    )?;
    let quant_out_bias = gguf.upload_f32(backend, "a.gen.wav.quant.first.out_proj.bias", &[256])?;
    let tfm_in_weight =
        gguf.upload_linear(backend, "a.gen.wav.tfm.in_proj.weight", h, 256, mode)?;
    let tfm_in_bias = gguf.upload_f32(backend, "a.gen.wav.tfm.in_proj.bias", &[h])?;

    let mut layers = Vec::with_capacity(cfg.layers.len());
    for (i, &kind) in cfg.layers.iter().enumerate() {
        let lp = format!("a.gen.wav.tfm.blk.{i}");
        let operator_norm = gguf.upload_f32(backend, &format!("{lp}.ln1.weight"), &[h])?;
        let post_operator_norm = if cfg.use_sandwich_norm {
            Some(gguf.upload_f32(backend, &format!("{lp}.attn_post_norm.weight"), &[h])?)
        } else {
            None
        };
        let op = match kind {
            Lfm3LayerKind::ShortConv => Lfm3LayerOpWeights::ShortConv(Lfm3ConvWeights {
                in_proj: gguf.upload_linear(
                    backend,
                    &format!("{lp}.conv_pw1.weight"),
                    3 * h,
                    h,
                    mode,
                )?,
                conv_kernel: gguf.upload_f32(
                    backend,
                    &format!("{lp}.conv_dw.weight"),
                    &[h, u64::from(cfg.conv_width)],
                )?,
                out_proj: gguf.upload_linear(
                    backend,
                    &format!("{lp}.conv_pw2.weight"),
                    h,
                    h,
                    mode,
                )?,
            }),
            Lfm3LayerKind::FullAttention | Lfm3LayerKind::SlidingAttention => {
                let gate_proj = if cfg.use_attn_gate {
                    Some(gguf.upload_linear(
                        backend,
                        &format!("{lp}.attn_gate.weight"),
                        u64::from(cfg.query_heads),
                        h,
                        mode,
                    )?)
                } else {
                    None
                };
                Lfm3LayerOpWeights::Attention(Lfm3AttnWeights {
                    q_proj: gguf.upload_linear(
                        backend,
                        &format!("{lp}.attn_q.weight"),
                        q_dim,
                        h,
                        mode,
                    )?,
                    k_proj: gguf.upload_linear(
                        backend,
                        &format!("{lp}.attn_k.weight"),
                        kv_dim,
                        h,
                        mode,
                    )?,
                    v_proj: gguf.upload_linear(
                        backend,
                        &format!("{lp}.attn_v.weight"),
                        kv_dim,
                        h,
                        mode,
                    )?,
                    o_proj: gguf.upload_linear(
                        backend,
                        &format!("{lp}.attn_out.weight"),
                        h,
                        q_dim,
                        mode,
                    )?,
                    q_norm: gguf.upload_f32(backend, &format!("{lp}.attn_q_norm.weight"), &[d])?,
                    k_norm: gguf.upload_f32(backend, &format!("{lp}.attn_k_norm.weight"), &[d])?,
                    gate_proj,
                })
            }
        };
        let ffn_norm = gguf.upload_f32(backend, &format!("{lp}.ln2.weight"), &[h])?;
        let post_ffn_norm = if cfg.use_sandwich_norm {
            Some(gguf.upload_f32(backend, &format!("{lp}.ffn_post_norm.weight"), &[h])?)
        } else {
            None
        };
        let ffn_w = Lfm3FfnWeights {
            w1: gguf.upload_linear(backend, &format!("{lp}.ffn_gate.weight"), ffn, h, mode)?,
            w3: gguf.upload_linear(backend, &format!("{lp}.ffn_up.weight"), ffn, h, mode)?,
            w2: gguf.upload_linear(backend, &format!("{lp}.ffn_down.weight"), h, ffn, mode)?,
        };
        layers.push(Lfm3LayerWeights {
            operator_norm,
            post_operator_norm,
            op,
            ffn_norm,
            post_ffn_norm,
            ffn: ffn_w,
        });
    }

    let final_norm = gguf.upload_f32(backend, "a.gen.wav.tfm.output_norm.weight", &[h])?;
    let tfm_out_weight =
        gguf.upload_linear(backend, "a.gen.wav.tfm.out_proj.weight", 1282, h, mode)?;
    let tfm_out_bias = gguf.upload_f32(backend, "a.gen.wav.tfm.out_proj.bias", &[1282])?;

    Ok(LiquidCodecWeights {
        quant_codebook,
        quant_out_weight,
        quant_out_bias,
        tfm_in_weight,
        tfm_in_bias,
        backbone: Lfm3BackboneWeights {
            embed_tokens: None,
            layers,
            final_norm,
        },
        tfm_out_weight,
        tfm_out_bias,
    })
}

#[cfg(test)]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::expect_used
)]
mod tests {
    use super::*;

    #[test]
    fn f16_conversion_handles_normal_zero_and_subnormal() {
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0_f32.to_bits());
        assert_eq!(f16_to_f32(0x3C00).to_bits(), 1.0_f32.to_bits());
        assert_eq!(f16_to_f32(0xBC00).to_bits(), (-1.0_f32).to_bits());
        assert!((f16_to_f32(0x3800) - 0.5).abs() < 1e-6);
        assert!((f16_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-12);
    }

    #[test]
    fn gguf_v3_parses_f32_and_repacks_q8_0_to_g128() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3_u32.to_le_bytes()); // version
        buf.extend_from_slice(&2_u64.to_le_bytes()); // 2 tensors
        buf.extend_from_slice(&0_u64.to_le_bytes()); // 0 kv

        // Tensor 0: "bias" [4] F32 at offset 0
        buf.extend_from_slice(&4_u64.to_le_bytes());
        buf.extend_from_slice(b"bias");
        buf.extend_from_slice(&1_u32.to_le_bytes());
        buf.extend_from_slice(&4_u64.to_le_bytes());
        buf.extend_from_slice(&GGML_TYPE_F32.to_le_bytes());
        buf.extend_from_slice(&0_u64.to_le_bytes());

        // Tensor 1: "w" [128, 1] Q8_0 at offset 32 (aligned)
        buf.extend_from_slice(&1_u64.to_le_bytes());
        buf.extend_from_slice(b"w");
        buf.extend_from_slice(&2_u32.to_le_bytes());
        buf.extend_from_slice(&128_u64.to_le_bytes());
        buf.extend_from_slice(&1_u64.to_le_bytes());
        buf.extend_from_slice(&GGML_TYPE_Q8_0.to_le_bytes());
        buf.extend_from_slice(&32_u64.to_le_bytes());

        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        // Data for "bias"
        for v in [1.5_f32, -2.0, 0.25, 4.0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.resize(buf.len() + 16, 0); // pad to offset 32

        // Data for "w": 4 Q8_0 blocks (128 values), scale = 0.5 (f16 0x3800)
        for bi in 0..4_i8 {
            buf.extend_from_slice(&0x3800_u16.to_le_bytes());
            for j in 0..32_i8 {
                let q = (bi * 10 + j - 20).clamp(-127, 127);
                buf.push(q.to_ne_bytes()[0]);
            }
        }

        let gguf = parse_gguf(&buf).expect("parse");
        let bias = gguf.read_f32_vec("bias", &[4]).expect("bias");
        assert_eq!(bias, vec![1.5, -2.0, 0.25, 4.0]);

        let dense = gguf.read_f32_vec("w", &[1, 128]).expect("dense");
        assert_eq!(dense.len(), 128);
        assert!((dense[0] - (-10.0)).abs() < 1e-5);

        let (_, raw_w) = gguf.tensor_data("w").expect("raw_w");
        let (codes, scales) = repack_q8_0_to_int8_g128(raw_w, 1, 128).expect("repack");
        assert_eq!(codes.len(), 128);
        assert_eq!(scales.len(), 1);
        for (i, &want) in dense.iter().enumerate() {
            let got = f32::from(i8::from_ne_bytes([codes[i]])) * scales[0];
            assert!(
                (want - got).abs() < 0.25,
                "mismatch at {i}: {want} vs {got}"
            );
        }
    }
}
