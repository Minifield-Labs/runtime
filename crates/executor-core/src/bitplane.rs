//! Load-time selection of one physical representation for an INT8 head.

mod prepare;
#[cfg(test)]
mod tests;

use minifield_engine_api::{
    AllocationClass, BitplaneHeadRef, BitplaneSpec, ExecutorError, InferenceOps, Result, Shape,
    TokenIds,
};
pub(crate) use prepare::{SplitBuilder, scale_encoding};

/// Whether loaders may replace canonical signed group-128 vocabulary weights.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum BitplaneHeadPolicy {
    /// Store original codes and F32 group scales.
    #[default]
    Disabled,
    /// Split only if the expected greedy batch can screen on this backend.
    Auto {
        /// Rows projected together, not prompt length or context capacity.
        /// Use one for ordinary last-position sequence decoding.
        expected_rows: u64,
    },
}

/// Device-owned signed group-128 vocabulary matrix. There is no parallel
/// canonical upload or retained host copy when split storage is selected.
pub struct PreparedInt8Head<B> {
    codes: B,
    metadata: B,
    vocab: u64,
    spec: Option<BitplaneSpec>,
    assigned: u64,
}

impl<B> PreparedInt8Head<B> {
    /// Upload row-major signed two's-complement `[V,K]` bytes and finite
    /// decoded `[V,K/128]` scales on the supplied backend. A failure after
    /// choosing a layout is terminal, never a second upload in another format.
    pub fn upload(
        backend: &mut impl InferenceOps<Buffer = B>,
        vocab: u64,
        width: u64,
        codes: &[u8],
        scales: &[f32],
        policy: BitplaneHeadPolicy,
    ) -> Result<Self> {
        let shape = Shape::new(&[vocab, width])?;
        let count = shape.element_count()?;
        if count == 0
            || !width.is_multiple_of(128)
            || codes.len() as u64 != count
            || scales.len() as u64 != count / 128
        {
            return Err(ExecutorError::InvalidShape("invalid signed group-128 head"));
        }
        let cap = backend.capabilities().max_allocation_bytes;
        if count > cap {
            return Err(ExecutorError::ResourceLimit(
                "head exceeds device allocation limit",
            ));
        }
        let class = AllocationClass::Weight;
        if let BitplaneHeadPolicy::Auto { expected_rows } = policy
            && BitplaneSpec::eligible(vocab, width)
            && let Some(layout) = backend.bitplane_head_layout()
            && layout.screens(expected_rows)
        {
            let spec = BitplaneSpec::new(vocab, width, layout, scale_encoding(scales)?)?;
            // For K>=256 both physical buffers are bounded by V*K bytes.
            let mut builder = SplitBuilder::new(spec)?;
            builder.push(codes, scales)?;
            let (planes, metadata) = builder.finish()?;
            let codes = backend.upload_u8_classified(shape, &planes, class)?;
            drop(planes);
            let metadata = backend.upload_u8_classified(
                Shape::new(&[spec.metadata_bytes()])?,
                &metadata,
                class,
            )?;
            Ok(Self {
                codes,
                metadata,
                vocab,
                spec: Some(spec),
                assigned: spec.assigned_bytes(),
            })
        } else {
            if codes.contains(&128) || scales.iter().any(|s| !s.is_finite()) {
                return Err(ExecutorError::InvalidArgument(
                    "invalid signed group-128 payload",
                ));
            }
            let assigned = count
                .checked_add(count / 32)
                .ok_or(ExecutorError::Overflow("canonical head bytes"))?;
            let codes = backend.upload_u8_classified(shape, codes, class)?;
            let metadata =
                backend.upload_f32_classified(Shape::new(&[vocab, width / 128])?, scales, class)?;
            Ok(Self {
                codes,
                metadata,
                vocab,
                spec: None,
                assigned,
            })
        }
    }

    /// Effective representation. `None` identifies ordinary canonical storage.
    #[must_use]
    pub const fn spec(&self) -> Option<BitplaneSpec> {
        self.spec
    }

    /// Bytes assigned to both weight streams, including norms if present.
    #[must_use]
    pub const fn assigned_bytes(&self) -> u64 {
        self.assigned
    }

    /// Borrow the physical pair without cloning either backend buffer.
    #[must_use]
    pub fn split(&self) -> Option<BitplaneHeadRef<'_, B>> {
        self.spec
            .map(|spec| BitplaneHeadRef::new(spec, &self.codes, &self.metadata))
    }

    /// Emit all `[T,V]` scores using native packed arithmetic.
    pub fn linear(
        &self,
        backend: &impl InferenceOps<Buffer = B>,
        output: &mut B,
        input: &B,
    ) -> Result<()> {
        match self.split() {
            Some(head) => backend.bitplane_linear(output, input, head),
            None => backend.packed_head_linear(output, input, &self.codes, &self.metadata),
        }
    }

    /// Exact tied embedding lookup from host or device token ids.
    pub fn gather_rows<A: InferenceOps<Buffer = B>>(
        &self,
        backend: &A,
        output: &mut B,
        ids: TokenIds<'_, A>,
    ) -> Result<()> {
        match self.split() {
            Some(head) => backend.bitplane_gather_rows(output, head, ids),
            None => backend.packed_gather_rows(output, &self.codes, &self.metadata, ids),
        }
    }

    /// Select the first native packed maximum per input row. Optional `[T,3]`
    /// device diagnostics are available only for screened split invocations.
    /// Other batches use exact full projection followed by ordinary reduction.
    pub fn argmax(
        &self,
        backend: &mut impl InferenceOps<Buffer = B>,
        output: &mut B,
        input: &B,
        tokens: u64,
        mask: Option<&[u64]>,
        diagnostics: Option<&mut B>,
    ) -> Result<()> {
        if self.vocab > BitplaneSpec::MAX_VOCAB {
            return Err(ExecutorError::Unsupported(
                "vocabulary exceeds exact F32 index range",
            ));
        }
        if mask.is_some_and(|words| words.len() as u64 != self.vocab.div_ceil(64)) {
            return Err(ExecutorError::InvalidArgument(
                "invalid vocabulary mask length",
            ));
        }
        if let Some(head) = self.split() {
            return backend.bitplane_argmax(output, input, head, tokens, mask, diagnostics);
        }
        if diagnostics.is_some() {
            return Err(ExecutorError::Unsupported(
                "tile diagnostics require screened selection",
            ));
        }
        backend.packed_argmax(
            output,
            input,
            &self.codes,
            &self.metadata,
            [tokens, self.vocab],
            mask,
        )
    }
}
