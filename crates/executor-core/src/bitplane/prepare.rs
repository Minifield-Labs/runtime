//! Checked row-at-a-time conversion. No full-precision dequantized matrix.

use minifield_engine_api::{BitplaneLayout, BitplaneScale, BitplaneSpec, ExecutorError, Result};

/// Return the binary16 encoding only if every discarded bit is zero. An
/// exact subnormal has exponent -24..-15 and mantissa in units of 2^-24.
pub(super) fn exact_half(value: f32) -> Option<u16> {
    let bits = value.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let fraction = bits & 0x007f_ffff;
    let magnitude = match (bits >> 23) & 255 {
        0 if fraction == 0 => 0,
        e @ 103..=112 => {
            let significand = fraction | 0x0080_0000;
            let shift = 126 - e;
            if significand.trailing_zeros() < shift {
                return None;
            }
            significand >> shift
        }
        e @ 113..=142 if fraction.trailing_zeros() >= 13 => ((e - 112) << 10) | (fraction >> 13),
        _ => return None,
    };
    u16::try_from(sign | magnitude).ok()
}

pub(crate) fn scale_encoding(scales: &[f32]) -> Result<BitplaneScale> {
    let mut encoding = BitplaneScale::F16;
    for &scale in scales {
        if !scale.is_finite() {
            return Err(ExecutorError::InvalidArgument("nonfinite INT8 scale"));
        }
        if encoding == BitplaneScale::F16 && exact_half(scale).is_none() {
            encoding = BitplaneScale::F32;
        }
    }
    Ok(encoding)
}

// A squared binary32 scale is exact in binary64. Even the smallest positive
// square and largest finite square stay normal. Enclose multiplication by the
// integer sum and each positive addition separately, including an add too
// small to affect the rounded sum. Preserve an exactly zero certificate.
#[allow(clippy::cast_possible_truncation)]
pub(super) fn residual_norms(row: &[u8], scales: &[f32]) -> [f32; 8] {
    let span = row.len() / 8;
    std::array::from_fn(|j| {
        let mut sum = 0.0_f64;
        let mut start = j * span;
        let end = start + span;
        while start < end {
            let group = start / 128;
            let stop = end.min((group + 1) * 128);
            let mut squares = 0_i32;
            for &code in &row[start..stop] {
                let d = i32::from(code & 15) - 8;
                squares += d * d;
            }
            let scale = f64::from(scales[group]);
            if squares != 0 && scale != 0.0 {
                let term = (scale * scale * f64::from(squares)).next_up();
                sum = (sum + term).next_up();
            }
            start = stop;
        }
        if sum == 0.0 {
            return 0.0;
        }
        let upper = sum.sqrt().next_up();
        let rounded = upper as f32;
        if f64::from(rounded) < upper {
            rounded.next_up()
        } else {
            rounded
        }
    })
}

fn storage(bytes: u64) -> Result<Vec<u8>> {
    let len =
        usize::try_from(bytes).map_err(|_| ExecutorError::Overflow("bitplane allocation size"))?;
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| ExecutorError::ResourceLimit("bitplane host allocation"))?;
    data.resize(len, 0);
    Ok(data)
}

/// Both buffers use final physical offsets, even when a loader poll ends
/// partway through a tile. The two vectors transfer directly to upload.
pub(crate) struct SplitBuilder {
    spec: BitplaneSpec,
    width: usize,
    next: usize,
    codes: Vec<u8>,
    metadata: Vec<u8>,
}

impl SplitBuilder {
    pub(crate) fn new(spec: BitplaneSpec) -> Result<Self> {
        Ok(Self {
            spec,
            width: usize::try_from(spec.width())
                .map_err(|_| ExecutorError::Overflow("bitplane width"))?,
            next: 0,
            codes: storage(spec.code_bytes())?,
            metadata: storage(spec.metadata_bytes())?,
        })
    }

    pub(crate) fn push(&mut self, codes: &[u8], scales: &[f32]) -> Result<()> {
        let width = self.width;
        let rows = self.codes.len() / width;
        if !codes.len().is_multiple_of(width)
            || codes.len() / width > rows - self.next
            || scales.len() != codes.len() / 128
        {
            return Err(ExecutorError::InvalidShape("invalid bitplane row chunk"));
        }
        if codes.contains(&128) {
            return Err(ExecutorError::InvalidArgument("reserved INT8 code"));
        }
        let offset = rows * 32;
        let groups = width / 128;
        let scale_bytes = &mut self.metadata[offset..];
        match self.spec.scale() {
            BitplaneScale::F16 => {
                for (dst, &scale) in scale_bytes[self.next * groups * 2..]
                    .chunks_exact_mut(2)
                    .zip(scales)
                {
                    let bits = exact_half(scale).ok_or(ExecutorError::InvalidArgument(
                        "scale is not exact binary16",
                    ))?;
                    dst.copy_from_slice(&bits.to_le_bytes());
                }
            }
            BitplaneScale::F32 => {
                for (dst, &scale) in scale_bytes[self.next * groups * 4..]
                    .chunks_exact_mut(4)
                    .zip(scales)
                {
                    if !scale.is_finite() {
                        return Err(ExecutorError::InvalidArgument("nonfinite INT8 scale"));
                    }
                    dst.copy_from_slice(&scale.to_le_bytes());
                }
            }
        }
        let half = self.codes.len() / 2;
        let (high, low) = self.codes.split_at_mut(half);
        for (row, group_scales) in codes.chunks_exact(width).zip(scales.chunks_exact(groups)) {
            let r = self.next;
            let norms = residual_norms(row, group_scales);
            for (dest, norm) in self.metadata[r * 32..][..32].chunks_exact_mut(4).zip(norms) {
                dest.copy_from_slice(&norm.to_le_bytes());
            }
            for (dest, pair) in low[r * (width / 2)..].iter_mut().zip(row.chunks_exact(2)) {
                *dest = (pair[0] & 15) | (pair[1] << 4);
            }
            let tile = r / 8 * 8;
            let count = (rows - tile).min(8);
            let base = tile * (width / 2);
            match self.spec.layout() {
                BitplaneLayout::MetalK8 => pack_high::<8>(row, &mut high[base..], r - tile, count),
                BitplaneLayout::CudaK32 => pack_high::<32>(row, &mut high[base..], r - tile, count),
            }
            self.next += 1;
        }
        Ok(())
    }

    pub(crate) fn finish(self) -> Result<(Vec<u8>, Vec<u8>)> {
        if self.next != self.codes.len() / self.width {
            return Err(ExecutorError::InvalidShape("incomplete bitplane head"));
        }
        Ok((self.codes, self.metadata))
    }
}

fn pack_high<const K: usize>(row: &[u8], tile: &mut [u8], n: usize, rows: usize) {
    let bytes = K / 2;
    for (src, fragment) in row.chunks_exact(K).zip(tile.chunks_exact_mut(rows * bytes)) {
        let dst = &mut fragment[n * bytes..][..bytes];
        for (p, out) in dst.iter_mut().enumerate() {
            let k = if K == 8 {
                2 * p
            } else {
                4 * (p / 4) + 16 * ((p / 2) % 2) + 2 * (p % 2)
            };
            *out = (src[k] >> 4) | (src[k + 1] & 240);
        }
    }
}
