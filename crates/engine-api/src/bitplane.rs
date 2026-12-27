//! Physical, backend-neutral contracts for a prepared signed group-128 head.

use crate::{ExecutorError, Result};

/// High-plane fragment order. Each eight-row tile contains successive K
/// fragments with only valid rows in the final tile. In each byte the earlier
/// K value occupies bits 0..4. The low plane is always row-major.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BitplaneLayout {
    /// Eight consecutive columns per row, transposed when loaded as operand B.
    MetalK8,
    /// Four little-endian words per row. Word j has columns 4j..4j+4
    /// followed by 16+4j..20+4j of a 32-column fragment.
    CudaK32,
}

impl BitplaneLayout {
    /// Whether a greedy invocation screens tiles instead of projecting every row.
    /// Loaders check the expected rows; split kernels check the actual rows.
    #[must_use]
    pub const fn screens(self, tokens: u64) -> bool {
        let minimum = match self {
            Self::CudaK32 => 4,
            Self::MetalK8 => 8,
        };
        tokens >= minimum && tokens <= BitplaneSpec::MAX_TOKENS
    }
}

/// Exact encoding of the row-major group scales.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BitplaneScale {
    F16,
    F32,
}

impl BitplaneScale {
    #[must_use]
    pub const fn bytes(self) -> u64 {
        match self {
            Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

/// Checked physical extents for a split vocabulary matrix.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BitplaneSpec {
    vocab: u64,
    width: u64,
    layout: BitplaneLayout,
    scale: BitplaneScale,
}

impl BitplaneSpec {
    pub const MIN_VOCAB: u64 = 16_384;
    pub const MAX_VOCAB: u64 = 1 << 24;
    pub const TILE_ROWS: u64 = 8;
    pub const MAX_TOKENS: u64 = 16;

    /// Shape admission only. Construction additionally checks byte extents.
    #[must_use]
    pub const fn eligible(vocab: u64, width: u64) -> bool {
        vocab >= Self::MIN_VOCAB
            && vocab <= Self::MAX_VOCAB
            && width != 0
            && width.is_multiple_of(256)
    }

    pub fn new(
        vocab: u64,
        width: u64,
        layout: BitplaneLayout,
        scale: BitplaneScale,
    ) -> Result<Self> {
        if !Self::eligible(vocab, width) {
            return Err(ExecutorError::InvalidShape(
                "ineligible bitplane head dimensions",
            ));
        }
        let spec = Self {
            vocab,
            width,
            layout,
            scale,
        };
        // Scale bytes are at most 1/32 of the code extent. The row bound
        // also limits rho to 2^29 bytes, so the metadata alone cannot overflow.
        let codes = vocab
            .checked_mul(width)
            .ok_or(ExecutorError::Overflow("bitplane code bytes"))?;
        // K32 indexes both planes by unsigned 32-bit byte offset. A full
        // 2^32-byte allocation still has a representable last byte.
        if layout == BitplaneLayout::CudaK32 && codes > 1 << 32 {
            return Err(ExecutorError::Overflow("K32 bitplane byte offset"));
        }
        codes
            .checked_add(spec.metadata_bytes())
            .ok_or(ExecutorError::Overflow("bitplane total bytes"))?;
        Ok(spec)
    }

    #[must_use]
    pub const fn vocab(self) -> u64 {
        self.vocab
    }

    #[must_use]
    pub const fn width(self) -> u64 {
        self.width
    }

    #[must_use]
    pub const fn layout(self) -> BitplaneLayout {
        self.layout
    }

    #[must_use]
    pub const fn scale(self) -> BitplaneScale {
        self.scale
    }

    #[must_use]
    pub const fn code_bytes(self) -> u64 {
        self.vocab * self.width
    }

    /// First byte after the little-endian F32 `[V,8]` residual norms.
    #[must_use]
    pub const fn scale_offset(self) -> u64 {
        self.vocab * 32
    }

    #[must_use]
    pub const fn metadata_bytes(self) -> u64 {
        self.scale_offset() + self.code_bytes() / 128 * self.scale.bytes()
    }

    #[must_use]
    pub const fn assigned_bytes(self) -> u64 {
        self.code_bytes() + self.metadata_bytes()
    }
}

/// Borrowed pair of opaque U8 buffers: `[V,K]` high then low halves and
/// `[metadata_bytes]` norms then little-endian scales. Backends must check
/// physical shapes, access, layout and ownership before issuing operations.
pub struct BitplaneHeadRef<'a, B> {
    spec: BitplaneSpec,
    codes: &'a B,
    metadata: &'a B,
}

impl<B> Copy for BitplaneHeadRef<'_, B> {}
impl<B> Clone for BitplaneHeadRef<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, B> BitplaneHeadRef<'a, B> {
    #[must_use]
    pub const fn new(spec: BitplaneSpec, codes: &'a B, metadata: &'a B) -> Self {
        Self {
            spec,
            codes,
            metadata,
        }
    }

    #[must_use]
    pub const fn spec(self) -> BitplaneSpec {
        self.spec
    }

    #[must_use]
    pub const fn codes(self) -> &'a B {
        self.codes
    }

    #[must_use]
    pub const fn metadata(self) -> &'a B {
        self.metadata
    }
}

#[cfg(test)]
mod tests {
    use super::BitplaneLayout::{CudaK32, MetalK8};

    #[test]
    fn screening_is_limited_to_native_batch_windows() {
        for (tokens, cuda, metal) in [
            (0, false, false),
            (1, false, false),
            (3, false, false),
            (4, true, false),
            (7, true, false),
            (8, true, true),
            (16, true, true),
            (17, false, false),
        ] {
            assert_eq!(CudaK32.screens(tokens), cuda, "CUDA T={tokens}");
            assert_eq!(MetalK8.screens(tokens), metal, "Metal T={tokens}");
        }
    }
}
