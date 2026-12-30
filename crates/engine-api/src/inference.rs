//! Finite backend-neutral inference operations.

use std::rc::Rc;

use crate::{
    AllocationClass, BackendCapabilities, BackendIdentity, BackendLease, BitplaneHeadRef,
    BitplaneLayout, ByteRange, CenteredSpectrumSpec, CompletionPoll, Conv2dStride2Spec, DType,
    DeltaSpec, ExecutorError, FenceRetirement, GatedShortConvSpec, GqaSpec, GreedyDecision,
    GreedyStep, HarmonicSource, HarmonicSpec, InferenceCompletion, PackedHeadSpec, PreciseTemporal,
    RectCopy2d, ResourceReport, Result, RotarySpec, RouterSpec, Shape, TemporalWindowSpec,
    TensorLayout, TokenId,
};

fn dense16_mask(dtype: DType) -> Result<u16> {
    match dtype {
        DType::F16 => Ok(0x7c00_u16),
        DType::BF16 => Ok(0x7f80_u16),
        _ => Err(ExecutorError::InvalidDType(
            "dense weight requires F16 or BF16",
        )),
    }
}

fn validate_dense16_words(mask: u16, bytes: &[u8]) -> Result<()> {
    let (chunks, _) = bytes.as_chunks::<2>();
    if chunks
        .iter()
        .any(|chunk| (u16::from_le_bytes(*chunk) & mask) == mask)
    {
        return Err(ExecutorError::InvalidLayout(
            "dense weight contains non-finite values",
        ));
    }
    Ok(())
}

fn validate_dense_weight_bytes(shape: Shape, dtype: DType, bytes: &[u8]) -> Result<()> {
    if shape.rank() != 2 {
        return Err(ExecutorError::InvalidShape(
            "dense weight requires rank two",
        ));
    }
    let mask = dense16_mask(dtype)?;
    let expected = shape
        .element_count()?
        .checked_mul(dtype.byte_width())
        .ok_or(ExecutorError::Overflow("dense weight byte count overflows"))?;
    if u64::try_from(bytes.len()).ok() != Some(expected) {
        return Err(ExecutorError::InvalidArgument(
            "dense weight byte extent differs from shape",
        ));
    }
    validate_dense16_words(mask, bytes)
}

/// Maximum byte payload of one staged weight upload piece.
pub const WEIGHT_CHUNK_BYTES: usize = 8 << 20;

/// One bounded piece borrowed only for a call to [`WeightUpload::stage`].
pub enum WeightPiece<'a> {
    F32(&'a [f32]),
    U8(&'a [u8]),
    /// Raw little-endian F16 or BF16 dense weight bytes.
    Dense16(&'a [u8], DType),
}

impl WeightPiece<'_> {
    /// Check that a bounded, nonempty piece contains complete finite 16-bit words.
    pub fn validate_dense16(&self) -> Result<()> {
        let Self::Dense16(bytes, dtype) = self else {
            return Err(ExecutorError::InvalidDType(
                "staged piece is not dense 16-bit",
            ));
        };
        let mask = dense16_mask(*dtype)?;
        if bytes.is_empty() || bytes.len() > WEIGHT_CHUNK_BYTES || !bytes.len().is_multiple_of(2) {
            return Err(ExecutorError::InvalidArgument(
                "invalid dense weight piece length",
            ));
        }
        validate_dense16_words(mask, bytes)
    }
}

/// Owned staged weight upload transaction for one classified F32, U8, or raw
/// dense16 buffer.
///
/// Each stage call supplies exactly [`WEIGHT_CHUNK_BYTES`] bytes, except a
/// nonempty final short tail. Dense16 pieces carry even byte lengths and match
/// the destination F16 or BF16 dtype. `Pending` requires retrying the same
/// piece and forbids supplying new bytes first. The backend does not retain the
/// caller's borrow between polls. A stage advances only on `Ready(Ok(()))`.
/// `finish` returns the buffer only after every byte was
/// staged and all staged copies completed without error. A stage or finish
/// error, successful finish, or abort permanently ends staging and publication:
/// further calls to stage or finish report `CompletionConsumed`. Dropping the
/// handle abandons work without waiting; the backend retains any storage and
/// charges still needed by submitted work.
pub trait WeightUpload<Buffer> {
    fn stage(&mut self, piece: WeightPiece<'_>) -> CompletionPoll<()>;
    fn finish(&mut self) -> CompletionPoll<Buffer>;

    /// Prevent publication and cooperatively observe retirement of this upload's copies.
    ///
    /// May be called on an active upload or after a terminal stage or finish
    /// error. Yields `Pending` until every submission has retired or failed.
    /// The first terminal result reports the first device error encountered
    /// while observing retirement, even if a later boundary proved storage was safe
    /// to release. The backend retains any unconfirmed storage and charges.
    /// Returns `Ready(Ok(()))` if no such error occurred, including when there
    /// was no transfer to retire. After the error is reported, subsequent
    /// polls may return `Ready(Ok(()))` once retirement is confirmed. Aborting
    /// does not report unrelated stage or finish errors or affect a buffer
    /// already returned by `finish`.
    fn poll_abort(&mut self) -> CompletionPoll<()>;
}

/// A borrowed window already in the operator's final contiguous storage format.
/// Unlike a staged [`WeightPiece`], it has an explicit destination offset at
/// [`RangedWeightOps::append_weight`] and no fixed piece size or native 16-bit variant.
#[derive(Clone, Copy)]
pub enum WeightChunk<'a> {
    F32(&'a [f32]),
    U8(&'a [u8]),
}

impl WeightChunk<'_> {
    /// Validate an append to a contiguous weight and return the new byte cursor.
    pub fn checked_end(
        self,
        layout: TensorLayout,
        written_bytes: u64,
        offset_bytes: u64,
    ) -> Result<u64> {
        let (dtype, size) = match self {
            Self::F32(values) => (DType::F32, std::mem::size_of_val(values)),
            Self::U8(bytes) => (DType::U8, bytes.len()),
        };
        if dtype != layout.dtype() {
            return Err(ExecutorError::InvalidDType("weight chunk dtype differs"));
        }
        if size == 0 || offset_bytes != written_bytes || offset_bytes % dtype.byte_width() != 0 {
            return Err(ExecutorError::InvalidLayout("invalid weight chunk range"));
        }
        let end = ByteRange {
            offset: offset_bytes,
            len: u64::try_from(size)
                .map_err(|_| ExecutorError::Overflow("weight chunk exceeds u64"))?,
        }
        .end()?;
        if end > layout.byte_extent() {
            return Err(ExecutorError::OutOfBounds("weight chunk exceeds storage"));
        }
        if matches!(self, Self::F32(values) if !values.iter().all(|value| value.is_finite())) {
            return Err(ExecutorError::InvalidArgument("non-finite weight"));
        }
        Ok(end)
    }
}

/// Optional sequential upload into one private, backend-owned immutable weight.
/// Dropping the writer discards the weight. Unconfirmed submissions must retain
/// the destination and any staging storage until safe retirement.
pub trait RangedWeightOps: InferenceOps {
    /// Opaque, single-use destination bound to this instance and generation.
    type WeightWriter;

    /// Reserve a nonempty F32 or U8 weight, charging its full size up front.
    fn begin_weight(&self, shape: Shape, dtype: DType) -> Result<Self::WeightWriter>;

    /// Append finite values or raw bytes exactly at the next destination byte.
    /// The source is borrowed only for this call; the returned fence observes
    /// backend-owned work. Poll it to success before another append or finish.
    /// An append error invalidates the writer; discard it on failure or cancellation.
    fn append_weight(
        &self,
        writer: &mut Self::WeightWriter,
        offset_bytes: u64,
        chunk: WeightChunk<'_>,
    ) -> Result<Self::Fence>;

    /// Expose read-only storage only after successful, gap-free completion.
    fn finish_weight(&self, writer: Self::WeightWriter) -> Result<Self::Buffer>;
}

/// Row selector source for gather operations.
///
/// `Host` carries caller-held token ids. `Device` points at a backend-resident
/// f32 `[T]` buffer of exact integer row indices, typically produced by
/// [`InferenceOps::argmax`], so a sampled token can feed an embedding gather
/// without a host roundtrip. A non-finite device id produces a non-finite
/// output row on deferred backends; backends that validate operands eagerly
/// may reject it at call time instead.
#[derive(Clone, Copy)]
pub enum TokenIds<'a, B: InferenceOps + ?Sized> {
    Host(&'a [u32]),
    Device(&'a B::Buffer),
}

/// Contiguous F32 operands for [`InferenceOps::relative_attention`]. Query rows
/// are `[R,H*D]`. Keys and values are `[L,H*D]`, old rows first, followed by
/// the current `R` rows. Positions are already projected to `[2*L-1,H*D]`.
/// Both biases are `[H,D]`, shared across rows.
pub struct RelativeAttention<'a, T> {
    pub query: &'a T,
    pub key: &'a T,
    pub value: &'a T,
    pub positions: &'a T,
    pub content_bias: &'a T,
    pub position_bias: &'a T,
}

/// Dimensions inferred from the operands of [`RelativeAttention`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RelativeAttentionSpec {
    /// Current query count `R`.
    pub rows: u64,
    /// Total visible key and value count `L`, including the current rows.
    pub memory: u64,
    pub heads: u64,
    pub head_dim: u64,
}

impl<T> RelativeAttention<'_, T> {
    /// Check exact matrix shapes and F32 byte extents. Backends still check
    /// buffer access, ownership, layout, dtype and device limits.
    pub fn validate_shapes(
        &self,
        output: &T,
        shape: impl Fn(&T) -> Shape,
    ) -> Result<RelativeAttentionSpec> {
        let query = shape(self.query);
        let key = shape(self.key);
        let bias = shape(self.content_bias);
        if query.rank() != 2 || key.rank() != 2 || bias.rank() != 2 {
            return Err(ExecutorError::InvalidShape(
                "relative attention requires matrices",
            ));
        }
        let rows = query.dim(0)?;
        let memory = key.dim(0)?;
        let heads = bias.dim(0)?;
        let head_dim = bias.dim(1)?;
        if rows == 0 || memory < rows || heads == 0 || head_dim == 0 {
            return Err(ExecutorError::InvalidShape(
                "invalid relative attention dimensions",
            ));
        }
        let width = bias.element_count()?;
        let position_rows = memory
            .checked_add(memory - 1)
            .ok_or(ExecutorError::Overflow("relative position count"))?;
        let positions = Shape::new(&[position_rows, width])?;
        // The projected position table is at least as large as every other operand.
        positions
            .element_count()?
            .checked_mul(DType::F32.byte_width())
            .ok_or(ExecutorError::Overflow("relative position bytes"))?;
        if query.dim(1)? != width
            || key.dim(1)? != width
            || shape(output) != query
            || shape(self.value) != key
            || shape(self.positions) != positions
            || shape(self.position_bias) != bias
        {
            return Err(ExecutorError::InvalidShape(
                "relative attention operand shape mismatch",
            ));
        }
        Ok(RelativeAttentionSpec {
            rows,
            memory,
            heads,
            head_dim,
        })
    }
}

/// F32 operands for [`InferenceOps::causal_depthwise_silu`]. Raw rows are `[N,C]`
/// and oldest-to-current taps are `[C,W]`. Both histories are `[W-1,C]`, including
/// empty `[0,C]` buffers for a single tap. Initialize the first history to zero.
pub struct FilterStep<'a, T> {
    pub raw: &'a T,
    pub taps: &'a T,
    pub prior: &'a T,
    pub next: &'a mut T,
}

/// F32 operands for [`InferenceOps::gated_delta`]. Each filtered row packs queries
/// and keys of shape `[A,K]` each followed by values `[B,V]`. Step and mix are
/// `[N,B]`, log rate and step bias `[B]`, and both matrices `[B*K,V]` in head
/// order. Initialize the first matrix to zero.
pub struct DeltaStep<'a, T> {
    pub filtered: &'a T,
    pub step: &'a T,
    pub mix: &'a T,
    pub log_rate: &'a T,
    pub step_bias: &'a T,
    pub prior: &'a T,
    pub next: &'a mut T,
}

/// Expert-major `[E*O,J]` matrices, dense F32 or canonical low-nibble-first NF4.
#[derive(Clone, Copy)]
pub enum BankRef<'a, T> {
    Dense(&'a T),
    /// U8 `[E*O,J/2]` codes with F32 `[E*O,J/128]` group scales.
    Nf4 {
        codes: &'a T,
        scales: &'a T,
    },
}

/// Row layout and direction of an indexed projection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IndexedRows {
    /// Expand `[N,J]` to `[N*L,O]` with `O` equal to the expert width.
    Broadcast,
    /// Contract `[N*L,J]` to `[N*L,O]` with `J` equal to the expert width.
    PerRoute,
}

/// Paired F32 `[N,L]` outputs and a writable F32 `[1]` fault flag. Initialize
/// the flag to zero once per submission and share it across all routing calls.
/// Reject the submission on completion if nonzero. No operation clears it.
pub struct RoutesMut<'a, T> {
    pub ids: &'a mut T,
    pub probs: &'a mut T,
    pub fault: &'a mut T,
}

/// F32 `[N,L]` exact integer selectors and the same sticky flag as [`RoutesMut`].
pub struct Routes<'a, T> {
    pub ids: &'a T,
    pub fault: &'a mut T,
}

/// Elementwise activation for [`InferenceOps::signal_rows`].
#[derive(Clone, Copy)]
pub enum SignalActivation<'a, T> {
    /// Multiply negative values by a finite, nonnegative slope.
    LeakyRelu { negative_slope: f32 },
    /// `x * tanh(softplus(x))` with numerically stable softplus.
    Mish,
    /// `0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))`, not exact-erf GELU.
    GeluTanh,
    /// `x + sin(alpha[c]*x)^2 / (alpha[c] + epsilon)` with signed F32 `[C]`
    /// coefficients and finite positive epsilon.
    Snake { alpha: &'a T, epsilon: f32 },
    /// Hyperbolic tangent.
    Tanh,
}

/// F32 operands for [`InferenceOps::modulate_rows`]. Broadcast each `[C]`
/// vector across all rows of the `[T,C]` input.
#[derive(Clone, Copy)]
pub enum RowModulation<'a, T> {
    /// Center each row and divide by `sqrt(population_variance + epsilon)`,
    /// then multiply by `1 + scale[c]` and add `shift[c]`. Both vectors are
    /// `[C]` and epsilon must be finite and positive.
    Normalize {
        shift: &'a T,
        scale: &'a T,
        epsilon: f32,
    },
    /// `skip[t,c] + gate[c] * input[t,c]` with `[T,C]` skip and `[C]` gate.
    Residual { skip: &'a T, gate: &'a T },
}

/// Finite, backend-neutral inference operation contract.
///
/// Implementors own buffer storage and expose pollable fence/readback completion types.
/// A device backend may enqueue kernel methods; it retains every queued source, destination, and
/// staging buffer until the next submitted fence or readback completion releases it. Shared model
/// code must poll those completions and must not require a backend-wide blocking read or sync.
/// This intentionally names only model-execution primitives; it is not a tensor graph or general
/// expression system.
pub trait InferenceOps {
    type Buffer;
    type Fence: InferenceCompletion<Output = ()>;
    type Readback: InferenceCompletion<Output = Vec<f32>>;
    type FenceRetirement: FenceRetirement<Self::Fence, Self::Buffer> + 'static;

    fn identity(&self) -> BackendIdentity;

    /// Return this backend's non-forgeable actual-instance lease and current generation.
    fn lease(&self) -> BackendLease;

    /// Optional packed causal cache operations. Absence isn't permission to change precision.
    fn kv_ops(&self) -> Option<&dyn crate::KvOps<Self::Buffer>> {
        None
    }

    /// Return the backend-owned retirement queue for unresolved submission fences.
    fn fence_retirement(&self) -> Rc<Self::FenceRetirement>;
    /// Advance backend-owned abandoned fence retirement without a blocking synchronization.
    fn poll_retired_fences(&self) -> Result<()>;
    fn capabilities(&self) -> BackendCapabilities;
    fn resource_report(&self) -> ResourceReport;

    /// Current free bytes on a separately managed device, after driver allocations.
    /// Return `None` only when no independent device budget applies. A failed
    /// driver query must propagate its error rather than disabling admission.
    fn driver_free_bytes(&self) -> Result<Option<u64>> {
        Ok(None)
    }

    /// On a physical headroom shortage, drop only idle device scratch.
    /// Never reclaim pending work or live allocations. A `true` result means
    /// the caller should query driver free space again, not assume any gain.
    fn release_idle_device_scratch(&self) -> Result<bool> {
        Ok(false)
    }

    /// Live charges for a new reservation. Exclude idle storage only if the
    /// allocator reclaims it as needed before enforcing its aggregate limit.
    /// This does not make that storage physically free for `driver_free_bytes`.
    fn admission_report(&self) -> Result<ResourceReport> {
        Ok(self.resource_report())
    }

    /// Highest total backend-accounted storage since construction, including
    /// completion results and physical pools. Driver memory isn't included.
    fn peak_accounted_bytes(&self) -> Result<u64> {
        Err(ExecutorError::Unsupported(
            "backend has no peak resource counter",
        ))
    }
    fn advance_generation(&mut self) -> Result<()>;

    /// Optionally submit one whole, exclusive, unmasked greedy append. The
    /// caller validates the prefix, reserves history and supplies its stable
    /// F32 `[1]` sample. The callback consumes that ID before overwriting it
    /// with the next argmax, and advances host metadata exactly once.
    ///
    /// Validate the anchor, backend generation, live model and dispatch geometry
    /// before reuse. Invoke `record` synchronously only on a miss, propagate any
    /// error, and retain all bound storage through ordinary fence retirement.
    /// Never keep the callback or a borrow after returning. Only `Replayed`
    /// requires the caller to advance metadata; only `Declined` permits fallback.
    /// Return `Rejected` only for admission errors before any callback or
    /// enqueue. Ordinary `Err` may have queued work and requires retirement.
    fn try_greedy_step<F>(
        &mut self,
        _step: GreedyStep<'_>,
        _sampled: &mut Self::Buffer,
        _record: F,
    ) -> Result<GreedyDecision>
    where
        Self: Sized,
        F: FnOnce(&mut Self, &mut Self::Buffer) -> Result<()>,
    {
        Ok(GreedyDecision::Declined)
    }

    /// Allocate an f32 buffer with an explicit lifetime/accounting class.
    fn allocate_f32_classified(
        &mut self,
        shape: Shape,
        class: AllocationClass,
    ) -> Result<Self::Buffer>;

    /// Allocate classified writable U8 storage with unspecified initial
    /// contents. Fully overwrite it before reading any bytes.
    fn allocate_u8_classified(
        &mut self,
        shape: Shape,
        class: AllocationClass,
    ) -> Result<Self::Buffer> {
        let _ = (shape, class);
        Err(ExecutorError::Unsupported("byte allocation unavailable"))
    }

    /// Upload f32 values into an explicitly classified backend-owned buffer.
    fn upload_f32_classified(
        &mut self,
        shape: Shape,
        values: &[f32],
        class: AllocationClass,
    ) -> Result<Self::Buffer>;

    /// Upload raw bytes into an explicitly classified backend-owned buffer.
    /// Used for opaque packed payloads such as ternary code streams; the bytes
    /// are not interpreted as scalars by the buffer contract.
    fn upload_u8_classified(
        &mut self,
        shape: Shape,
        bytes: &[u8],
        class: AllocationClass,
    ) -> Result<Self::Buffer>;

    /// Whether this backend stores dense matrix or table weights natively in
    /// `dtype` instead of promoting them to F32. Only F16 and BF16 may be
    /// admitted, and only for rank-two weight operands. A true result promises
    /// that [`InferenceOps::upload_dense_weight`] produces a weight-classified
    /// buffer accepted by `linear` (and `gather_rows` for rank-two tables) with
    /// F32 activations and outputs. The default promotes every dense weight.
    fn supports_dense_weight(&self, _dtype: DType, _shape: Shape) -> bool {
        false
    }

    /// Validate a rank-two little-endian F16 or BF16 dense weight payload:
    /// exact byte extent, finite values, valid subnormals and no all-ones
    /// exponent. Direct uploads call this before allocation; staged uploads
    /// validate each [`WeightPiece::Dense16`] payload with the same finite
    /// rules before writing it. Descriptor faults return `InvalidShape` or
    /// `InvalidDType`, an extent mismatch returns `InvalidArgument`, and
    /// non-finite weight encoding returns `InvalidLayout`.
    fn validate_dense_weight(shape: Shape, dtype: DType, bytes: &[u8]) -> Result<()>
    where
        Self: Sized,
    {
        validate_dense_weight_bytes(shape, dtype, bytes)
    }

    /// Upload little-endian dense weight words without promotion. Backends
    /// must validate the payload with [`InferenceOps::validate_dense_weight`]
    /// before allocating weight-classified storage, keep the exact element
    /// dtype in the buffer descriptor, and reject invalid input using those
    /// error classes. The default rejects the operation.
    fn upload_dense_weight(
        &mut self,
        shape: Shape,
        dtype: DType,
        bytes: &[u8],
    ) -> Result<Self::Buffer> {
        let _ = (shape, dtype, bytes);
        Err(ExecutorError::Unsupported(
            "native dense weight upload is unsupported by backend",
        ))
    }

    /// Whether this backend may accept staged weight uploads. Hosts use this
    /// only to choose between a transaction and portable direct uploads.
    fn supports_staged_upload(&self) -> bool {
        false
    }

    /// Begin one classified `Weight` upload transaction for F32, U8, or raw
    /// F16/BF16 dense weights. The returned handle owns the transaction and
    /// does not borrow the backend across polls.
    ///
    /// `Ok(None)` means the backend is portable or declines under current
    /// pressure before starting; callers then use the direct upload path.
    /// Backends return `Err` for unexpected validation, allocation or driver
    /// failures. Direct uploads validate dense payloads before allocation;
    /// staged dense16 pieces are validated before writing each piece and the
    /// destination is published only through `finish`. No incomplete
    /// destination is exposed to other operations.
    fn begin_weight_upload(
        &mut self,
        _shape: Shape,
        _dtype: DType,
    ) -> Result<Option<Box<dyn WeightUpload<Self::Buffer>>>> {
        Ok(None)
    }

    /// Allocate transient work storage. Model/prefix loaders must use the classified form.
    fn allocate_f32(&mut self, shape: Shape) -> Result<Self::Buffer> {
        self.allocate_f32_classified(shape, AllocationClass::Scratch)
    }

    /// Allocate f32 storage whose initial contents are unspecified. Callers
    /// must fully overwrite the buffer before any consumer reads it. The
    /// default forwards to the zero-initializing classified allocation;
    /// backends that pay a per-allocation zeroing cost can override it.
    fn allocate_f32_uninit(
        &mut self,
        shape: Shape,
        class: AllocationClass,
    ) -> Result<Self::Buffer> {
        self.allocate_f32_classified(shape, class)
    }

    /// Upload transient work storage. Model/prefix loaders must use the classified form.
    fn upload_f32(&mut self, shape: Shape, values: &[f32]) -> Result<Self::Buffer> {
        self.upload_f32_classified(shape, values, AllocationClass::Scratch)
    }

    /// Submit a completion boundary without forcing a device-wide synchronous wait.
    fn fence(&self) -> Result<Self::Fence>;

    /// Submit host-visible f32 readback. The completion owns output until polling is ready;
    /// a device backend retains source storage and its staging buffer until that point.
    fn read_f32_async(&self, buffer: &Self::Buffer) -> Result<Self::Readback>;

    fn copy(&self, output: &mut Self::Buffer, input: &Self::Buffer) -> Result<()>;

    /// Copy one checked rectangular range between distinct packed rank-two buffers.
    /// Overlap on the same physical allocation is unsupported until a separately qualified
    /// view/alias contract exists.
    fn copy_rect_2d(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        rectangle: RectCopy2d,
    ) -> Result<()>;

    /// Copy `elements` consecutive F32 bit patterns starting at `source_offset`
    /// (in elements) into a distinct output of exactly that size. Both tensors
    /// must be nonempty and contiguous, with independently chosen positive
    /// ranks. See [`crate::validate_f32_span`] for shape and range checks.
    fn copy_f32_span(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        source_offset: u64,
        elements: u64,
    ) -> Result<()> {
        let _ = (output, input, source_offset, elements);
        Err(ExecutorError::Unsupported("F32 span copy unavailable"))
    }

    /// Row-wise argmax over f32 `[T, V]` logits: `output[t]` is the index of
    /// the first strict maximum in row `t`, written as an exact f32 integer,
    /// or NaN when the row contains any non-finite element. `output` is f32
    /// `[T]`. `V` must be at most `1 << 24` so indices stay exactly
    /// representable. The NaN marker lets a tiny readback double as the
    /// finiteness check for the whole logits row.
    fn argmax(&self, output: &mut Self::Buffer, input: &Self::Buffer) -> Result<()>;

    /// `argmax` with a per-element candidate mask: only positions whose bit
    /// is set in `mask` may win. `mask` is one bit per element, LSB-first
    /// inside each u64 word (`mask[i / 64]` bit `i % 64`); its length must be
    /// `ceil(width / 64)`. Non-finite values at allowed positions still
    /// poison the row to NaN; masked-out values are skipped entirely. A row
    /// with no allowed candidate produces NaN. The default implementation
    /// reports `Unsupported` rather than silently ignoring the constraint.
    fn argmax_masked(
        &self,
        _output: &mut Self::Buffer,
        _input: &Self::Buffer,
        _mask: &[u64],
    ) -> Result<()> {
        Err(ExecutorError::Unsupported(
            "masked argmax is not implemented for this backend",
        ))
    }

    /// Gather F32 rows from a table. `table` is F32, or a native F16/BF16
    /// table from [`InferenceOps::upload_dense_weight`] on a backend that
    /// advertises it; selected values widen to F32 output.
    fn gather_rows(
        &self,
        output: &mut Self::Buffer,
        table: &Self::Buffer,
        ids: TokenIds<'_, Self>,
    ) -> Result<()>;

    /// Column-wise gather over a contiguous f32 `[rows, width]` input:
    /// `output[r, k] = input[r, columns[k]]`. `output` is f32
    /// `[rows, columns.len()]`. Caller order and duplicate column ids are
    /// preserved, so `columns` acts as a typed selector list. An empty
    /// `columns` is a valid no-op producing `[rows, 0]` output. Out-of-range
    /// ids are rejected. Unlike [`InferenceOps::gather_rows`], ids always
    /// arrive as host `TokenId`s; callers needing only a few columns can use
    /// this to avoid a full-width host readback.
    fn gather_columns(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        columns: &[TokenId],
    ) -> Result<()>;

    /// Gather packed ternary rows and dequantize them into an f32 `[ids, K]` output.
    ///
    /// `codes` is a U8 `[rows, K/4]` buffer in `minifield.ternary.v1` layout: each
    /// group of 128 weights occupies 32 consecutive bytes, and weight `j` of a
    /// group sits at byte `j / 4`, bits `2 * (j % 4)`. `scales` is the f32
    /// `[rows, K/128]` group-scale stream decoded from the packed file's FP16
    /// scales. Decoded weight `w = (code - 1) * scale`.
    fn packed_gather_rows(
        &self,
        output: &mut Self::Buffer,
        codes: &Self::Buffer,
        scales: &Self::Buffer,
        ids: TokenIds<'_, Self>,
    ) -> Result<()>;

    /// Stable F32 softmax over each full `[N,E]` logits row. Take the largest
    /// L probabilities (lower ID first on ties), renormalize by their sum and
    /// return pairs in increasing ID order. Nonfinite logits poison the row
    /// with NaNs and set the submission fault to one.
    fn softmax_topk(
        &self,
        _dst: RoutesMut<'_, Self::Buffer>,
        _logits: &Self::Buffer,
        _spec: RouterSpec,
    ) -> Result<()> {
        Err(ExecutorError::Unsupported("softmax selection unavailable"))
    }

    /// Project each row through only its selected matrices. Route `(n,l)`
    /// writes row `n*L+l`. Invalid IDs produce a NaN row without a bank read.
    /// Invalid IDs and nonfinite results set the submission fault to one.
    fn indexed_linear(
        &self,
        _out: &mut Self::Buffer,
        _x: &Self::Buffer,
        _routes: Routes<'_, Self::Buffer>,
        _bank: BankRef<'_, Self::Buffer>,
        _rows: IndexedRows,
        _spec: RouterSpec,
    ) -> Result<()> {
        Err(ExecutorError::Unsupported("indexed projection unavailable"))
    }

    /// Combine `[N*L,H]` rows with `[N,L]` probabilities in supplied order
    /// into `[N,H]`. Nonfinite weights or results set the same `[1]` fault.
    fn weighted_rows(
        &self,
        _out: &mut Self::Buffer,
        _values: &Self::Buffer,
        _probs: &Self::Buffer,
        _fault: &mut Self::Buffer,
    ) -> Result<()> {
        Err(ExecutorError::Unsupported("weighted reduction unavailable"))
    }

    /// Packed ternary linear: `output[t, r] = sum_k input[t, k] * w[r, k]` where
    /// `w` is the `minifield.ternary.v1` dequantization of `codes`/`scales` as
    /// documented on [`InferenceOps::packed_gather_rows`]. `input` is f32
    /// `[T, K]`, `codes` is U8 `[R, K/4]`, `scales` is f32 `[R, K/128]`, and
    /// `output` is f32 `[T, R]`. Group scales apply inside each 128-weight
    /// group, matching the reference dequantized matvec.
    fn packed_linear(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        codes: &Self::Buffer,
        scales: &Self::Buffer,
    ) -> Result<()>;

    /// Project a canonical packed vocabulary head with the same arithmetic as
    /// [`InferenceOps::packed_argmax`], without optional activation quantization.
    fn packed_head_linear(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        codes: &Self::Buffer,
        scales: &Self::Buffer,
    ) -> Result<()> {
        self.packed_linear(output, input, codes, scales)
    }

    /// Canonical packed projection to `[tokens, vocab]` followed by first
    /// maximum per row. Native backends validate the destination and stage
    /// the optional allow mask before recording the projection.
    fn packed_argmax(
        &mut self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        codes: &Self::Buffer,
        scales: &Self::Buffer,
        logits: [u64; 2],
        mask: Option<&[u64]>,
    ) -> Result<()> {
        let mut scores =
            self.allocate_f32_uninit(Shape::new(&logits)?, AllocationClass::Scratch)?;
        self.packed_head_linear(&mut scores, input, codes, scales)?;
        match mask {
            Some(words) => self.argmax_masked(output, &scores, words),
            None => self.argmax(output, &scores),
        }
    }

    /// Advertising a layout guarantees all three prepared-head operations,
    /// including masked selection and both host and device row selectors.
    fn bitplane_head_layout(&self) -> Option<BitplaneLayout> {
        None
    }

    /// Exact native packed first maximum for F32 `[tokens,K]`.
    /// Output is F32 `[tokens]`. Mask and poison follow `argmax_masked`.
    /// Only batches admitted by [`BitplaneLayout::screens`] may screen tiles.
    /// Those calls accept optional F32 `[tokens,3]` diagnostics for eligible
    /// tile count, verified tile count and the exact-fallback flag. Other
    /// batches use full projection and reduction, and reject diagnostics as
    /// unsupported.
    fn bitplane_argmax(
        &self,
        _output: &mut Self::Buffer,
        _input: &Self::Buffer,
        _head: BitplaneHeadRef<'_, Self::Buffer>,
        _tokens: u64,
        _mask: Option<&[u64]>,
        _diagnostics: Option<&mut Self::Buffer>,
    ) -> Result<()> {
        Err(ExecutorError::Unsupported("bitplane selection unavailable"))
    }

    /// Full projection `[T,K]` to `[T,V]` with native packed arithmetic.
    fn bitplane_linear(
        &self,
        _output: &mut Self::Buffer,
        _input: &Self::Buffer,
        _head: BitplaneHeadRef<'_, Self::Buffer>,
    ) -> Result<()> {
        Err(ExecutorError::Unsupported(
            "bitplane projection unavailable",
        ))
    }

    /// Gather complete F32 rows from a prepared tied embedding.
    fn bitplane_gather_rows(
        &self,
        _output: &mut Self::Buffer,
        _head: BitplaneHeadRef<'_, Self::Buffer>,
        _ids: TokenIds<'_, Self>,
    ) -> Result<()> {
        Err(ExecutorError::Unsupported("bitplane gather unavailable"))
    }

    /// Paired packed ternary linear over one shared input:
    /// `out_a[t, r] = sum_k input[t, k] * wa[r, k]` and
    /// `out_b[t, r] = sum_k input[t, k] * wb[r, k]`. Both weight sets share the
    /// `minifield.ternary.v1` layout and must have identical `[R, K]` shapes, so
    /// `out_a` and `out_b` have identical `[T, R]` shapes. Semantically equal to
    /// two `packed_linear` calls; backends may issue them as one dispatch.
    #[allow(clippy::too_many_arguments)]
    fn packed_linear_pair(
        &self,
        out_a: &mut Self::Buffer,
        out_b: &mut Self::Buffer,
        input: &Self::Buffer,
        codes_a: &Self::Buffer,
        scales_a: &Self::Buffer,
        codes_b: &Self::Buffer,
        scales_b: &Self::Buffer,
    ) -> Result<()>;

    /// Packed ternary linear over an on-the-fly `SiLU(gate) * up` activation:
    /// `output[t, r] = sum_k (silu(gate[t,k]) * up[t,k]) * w[r, k]` where `w` is
    /// the `minifield.ternary.v1` dequantization of `codes`/`scales`. `gate` and
    /// `up` are f32 `[T, K]`, `codes` is U8 `[R, K/4]`, `scales` is f32
    /// `[R, K/128]`, and `output` is f32 `[T, R]`. Semantically equal to a
    /// `swiglu` into scratch followed by `packed_linear`.
    fn packed_swiglu_linear(
        &self,
        output: &mut Self::Buffer,
        gate: &Self::Buffer,
        up: &Self::Buffer,
        codes: &Self::Buffer,
        scales: &Self::Buffer,
    ) -> Result<()>;

    /// Paired packed linear over one shared input with a fused `SwiGLU`
    /// epilogue: `output[t, r] = silu(a[t, r]) * b[t, r]` where `a` and `b`
    /// are the `packed_linear` results of `input` against `codes_a`/`scales_a`
    /// and `codes_b`/`scales_b` respectively. Both weight sets share the
    /// `minifield.ternary.v1` layout and must have identical `[R, K]` shapes,
    /// and `output` is f32 `[T, R]`. Semantically equal to
    /// `packed_linear_pair` followed by `swiglu`; backends may fuse the
    /// activation into the projection epilogue.
    #[allow(clippy::too_many_arguments)]
    fn packed_swiglu_pair(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        codes_a: &Self::Buffer,
        scales_a: &Self::Buffer,
        codes_b: &Self::Buffer,
        scales_b: &Self::Buffer,
    ) -> Result<()>;

    /// Whether this backend consumes ternary code streams repacked into the
    /// two-weight LUT2 layout. When true, loaders may call
    /// `repack_ternary_lut2` once per packed stream at load and route the
    /// resulting buffers to the `*_lut2` ops. False keeps everything on the
    /// raw `minifield.ternary.v1` decode.
    fn supports_ternary_lut2(&self) -> bool {
        false
    }

    /// Rearrange one `minifield.ternary.v1` code stream into the backend's
    /// two-weight LUT2 layout: each pair of two-bit codes becomes a nibble
    /// indexing an activation pair table. Lossless, same byte count, done
    /// once per tensor at load. The result is only meaningful to the
    /// `*_lut2` ops; it is not interchangeable with raw ternary codes.
    fn repack_ternary_lut2(&mut self, codes: &Self::Buffer) -> Result<Self::Buffer> {
        let _ = codes;
        Err(ExecutorError::Unsupported(
            "ternary lut2 repack is unsupported by backend",
        ))
    }

    /// `packed_linear` over a LUT2-repacked ternary code stream. Callers must
    /// keep the raw `codes` stream for paths that decode it directly. The
    /// default rejects the layout; supporting backends override.
    fn packed_linear_lut2(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        codes: &Self::Buffer,
        scales: &Self::Buffer,
    ) -> Result<()> {
        let _ = (output, input, codes, scales);
        Err(ExecutorError::Unsupported(
            "packed lut2 linear is unsupported by backend",
        ))
    }

    /// `packed_swiglu_pair` over LUT2-repacked ternary code streams: the
    /// shared activation table is built once and consumed by both streams.
    /// Same call contract as `packed_swiglu_pair` with LUT2 codes in place of
    /// raw ternary codes.
    #[allow(clippy::too_many_arguments)]
    fn packed_swiglu_pair_lut2(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        codes_a: &Self::Buffer,
        scales_a: &Self::Buffer,
        codes_b: &Self::Buffer,
        scales_b: &Self::Buffer,
    ) -> Result<()> {
        let _ = (output, input, codes_a, scales_a, codes_b, scales_b);
        Err(ExecutorError::Unsupported(
            "packed lut2 swiglu pair is unsupported by backend",
        ))
    }

    /// Fused residual add plus row RMS norm: `sum = left + right` and
    /// `normed` is the row RMS norm of `sum` scaled by `weight`, with `sum`
    /// and `normed` as distinct `[T, C]` outputs. `left`, `right` are
    /// `[T, C]` inputs and `weight` is `[C]`. Semantically equal to `add`
    /// followed by `row_rms_norm` over the sum.
    fn add_row_rms_norm(
        &self,
        sum: &mut Self::Buffer,
        normed: &mut Self::Buffer,
        left: &Self::Buffer,
        right: &Self::Buffer,
        weight: &Self::Buffer,
        epsilon: f32,
    ) -> Result<()>;

    /// Fused per-head RMS norm plus split-half rotary for query and key rows:
    /// `query_out` is `rope(head_rms_norm(query, query_weight))` and `key_out`
    /// is `rope(head_rms_norm(key, key_weight))`, evaluated per `[token, head]`
    /// row with `positions` per token. `rope` carries the query head geometry
    /// and theta; `key_value_heads` carries the key head geometry. Semantically
    /// equal to `head_rms_norm` then `split_half_rotary` on each tensor.
    #[allow(clippy::too_many_arguments)]
    fn qk_norm_rope(
        &self,
        query_out: &mut Self::Buffer,
        key_out: &mut Self::Buffer,
        query: &Self::Buffer,
        key: &Self::Buffer,
        query_weight: &Self::Buffer,
        key_weight: &Self::Buffer,
        positions: &[u64],
        rope: RotarySpec,
        key_value_heads: PackedHeadSpec,
        epsilon: f32,
    ) -> Result<()>;
    fn add(
        &self,
        output: &mut Self::Buffer,
        left: &Self::Buffer,
        right: &Self::Buffer,
    ) -> Result<()>;
    /// Equal shapes. Compute left + scale * right with a finite scale.
    fn scaled_add(
        &self,
        output: &mut Self::Buffer,
        left: &Self::Buffer,
        right: &Self::Buffer,
        scale: f32,
    ) -> Result<()> {
        let _ = (output, left, right, scale);
        Err(ExecutorError::Unsupported("scaled addition is unsupported"))
    }

    /// Upper bound in F32 elements for temporary storage in one [`Self::cross_gqa`]
    /// call, excluding its operands. Supply positive query and memory row bounds
    /// and a windowless spec. The default reserves the full score matrix.
    /// Backends with other storage requirements should override this estimate.
    fn cross_gqa_workspace(&self, rows: u64, memory: u64, spec: GqaSpec) -> Result<u64> {
        rows.checked_mul(u64::from(spec.query_heads().heads()))
            .and_then(|queries| queries.checked_mul(memory))
            .ok_or(ExecutorError::Overflow("cross attention workspace"))
    }

    /// Each query attends to every row of immutable, nonempty K/V memory.
    /// Query and memory lengths are independent. No rotary or window is applied.
    fn cross_gqa(
        &self,
        output: &mut Self::Buffer,
        query: &Self::Buffer,
        key: &Self::Buffer,
        value: &Self::Buffer,
        spec: GqaSpec,
    ) -> Result<()> {
        let _ = (output, query, key, value, spec);
        Err(ExecutorError::Unsupported("cross attention is unsupported"))
    }

    fn multiply(
        &self,
        output: &mut Self::Buffer,
        left: &Self::Buffer,
        right: &Self::Buffer,
    ) -> Result<()>;
    /// Dense projection `output[t, r] = sum_k input[t, k] * weight[r, k]`.
    /// `input` and `output` are F32. `weight` is F32, or a native F16/BF16
    /// buffer from [`InferenceOps::upload_dense_weight`] on a backend that
    /// advertises it. Activations and accumulation stay F32.
    fn linear(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        weight: &Self::Buffer,
    ) -> Result<()>;
    fn row_rms_norm(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        epsilon: f32,
    ) -> Result<()>;

    /// Apply RMS normalization independently to every [token, head] row.
    fn head_rms_norm(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        heads: PackedHeadSpec,
        epsilon: f32,
    ) -> Result<()>;

    /// Split-half rotary embedding for packed `[tokens, heads * head_dim]` values.
    fn split_half_rotary(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        positions: &[u64],
        spec: RotarySpec,
    ) -> Result<()>;

    /// Rotate a contiguous prefix of each packed head at one scalar position per token.
    /// For `R = spec.rotary_dim()`, rotate `(i, i + R/2)` for `i < R/2`, preserving
    /// `[R, head_dim)` bit for bit. Convert positions and indices to F32 and compute
    /// `position * (1 / theta^(2*i/R))` in F32 before taking sine and cosine.
    fn prefix_rotary(
        &self,
        out: &mut Self::Buffer,
        input: &Self::Buffer,
        positions: &[u64],
        spec: RotarySpec,
    ) -> Result<()> {
        let _ = (out, input, positions, spec);
        Err(ExecutorError::Unsupported("prefix rotary is unsupported"))
    }

    /// Apply a causal per-channel filter then `SiLU` to nonempty rows, producing
    /// `[N,C]`. Save the final `W-1` raw rows of prior followed by raw in next.
    fn causal_depthwise_silu(
        &self,
        out: &mut Self::Buffer,
        op: FilterStep<'_, Self::Buffer>,
    ) -> Result<()> {
        let _ = (out, op);
        Err(ExecutorError::Unsupported("causal filter is unsupported"))
    }

    /// For each row in order, decay the matrix, predict with the L2-normalized
    /// key, then add the key times the sigmoid-gated prediction error. Read
    /// `[N,B*V]` with the normalized query scaled by `1/sqrt(K)` after correction.
    /// Require nonempty input and save the final matrix separately from prior.
    fn gated_delta(
        &self,
        out: &mut Self::Buffer,
        op: DeltaStep<'_, Self::Buffer>,
        spec: DeltaSpec,
    ) -> Result<()> {
        let _ = (out, op, spec);
        Err(ExecutorError::Unsupported("gated delta is unsupported"))
    }

    /// Attend over all `L >= R > 0` memory rows independently per head.
    /// For query `i` and key `j`, score the sum of the content-biased query
    /// dotted with key `j` and the position-biased query dotted with position
    /// `R-1-i+j`, divided by `sqrt(D)`. Apply stable softmax over `j` and
    /// write the weighted values to a separate contiguous F32 `[R,H*D]`
    /// output. No mask or cache update. Defaults to `Unsupported`.
    fn relative_attention(
        &self,
        output: &mut Self::Buffer,
        input: RelativeAttention<'_, Self::Buffer>,
    ) -> Result<()> {
        let _ = (output, input);
        Err(ExecutorError::Unsupported("relative attention unavailable"))
    }

    /// Append packed K/V rows to the supplied caches and calculate causal GQA output.
    /// The cache length changes only after all shapes and input bounds have been accepted.
    #[allow(clippy::too_many_arguments)]
    fn causal_gqa(
        &self,
        output: &mut Self::Buffer,
        query: &Self::Buffer,
        key: &Self::Buffer,
        value: &Self::Buffer,
        key_cache: &mut Self::Buffer,
        value_cache: &mut Self::Buffer,
        cache_len: &mut u64,
        spec: GqaSpec,
    ) -> Result<()>;

    /// Apply B*V gated short convolution and update a [width-1, hidden] rolling
    /// U history. `projection` is the fused `[tokens, 3 * hidden]` in-projection
    /// output: token `t`'s B, C, and V rows sit at offsets `t * 3h + {0, h, 2h}`.
    fn gated_short_convolution(
        &self,
        output: &mut Self::Buffer,
        projection: &Self::Buffer,
        kernel: &Self::Buffer,
        history: &mut Self::Buffer,
        spec: GatedShortConvSpec,
    ) -> Result<()>;

    /// Apply SiLU(gate) * up elementwise over equal contiguous layouts.
    fn swiglu(
        &self,
        output: &mut Self::Buffer,
        gate: &Self::Buffer,
        up: &Self::Buffer,
    ) -> Result<()>;

    /// Sandwich post-norm plus residual add: `output = residual + rms_norm(input, weight, epsilon)`.
    /// `output`, `residual`, and `input` have shape `[T, C]`; `weight` has shape `[C]`.
    fn rms_norm_add(
        &self,
        output: &mut Self::Buffer,
        residual: &Self::Buffer,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        epsilon: f32,
    ) -> Result<()> {
        let _ = (output, residual, input, weight, epsilon);
        Err(ExecutorError::Unsupported(
            "rms_norm_add is unsupported by backend",
        ))
    }

    /// Per-head sigmoid output gate: `output[t, h * d + c] = input[t, h * d + c] * sigmoid(gate[t, h])`.
    /// `input` and `output` have packed shape `[T, H * D]`; `gate` has shape `[T, H]`.
    fn sigmoid_gate_heads(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        gate: &Self::Buffer,
        heads: PackedHeadSpec,
    ) -> Result<()> {
        let _ = (output, input, gate, heads);
        Err(ExecutorError::Unsupported(
            "sigmoid_gate_heads is unsupported by backend",
        ))
    }

    /// Row-wise `LayerNorm` over `[T, C]` with `[C]` weight and `[C]` bias:
    /// `output[t, c] = (input[t, c] - mean) * rsqrt(var + epsilon) * weight[c] + bias[c]`.
    fn layer_norm(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        bias: &Self::Buffer,
        epsilon: f32,
    ) -> Result<()> {
        let _ = (output, input, weight, bias, epsilon);
        Err(ExecutorError::Unsupported(
            "layer_norm is unsupported by backend",
        ))
    }

    /// Broadcast `[N]` bias onto `[T, N]` input: `output[t, c] = input[t, c] + bias[c]`.
    fn add_bias(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        bias: &Self::Buffer,
    ) -> Result<()> {
        let _ = (output, input, bias);
        Err(ExecutorError::Unsupported(
            "add_bias is unsupported by backend",
        ))
    }

    /// Exact-erf GELU elementwise over equal contiguous layouts:
    /// `0.5 * x * (1.0 + erf(x / sqrt(2)))`.
    fn gelu(&self, output: &mut Self::Buffer, input: &Self::Buffer) -> Result<()> {
        let _ = (output, input);
        Err(ExecutorError::Unsupported("gelu is unsupported by backend"))
    }

    /// Elementwise `SiLU` over equal contiguous layouts: `x / (1.0 + exp(-x))`.
    fn silu(&self, output: &mut Self::Buffer, input: &Self::Buffer) -> Result<()> {
        let _ = (output, input);
        Err(ExecutorError::Unsupported("silu is unsupported by backend"))
    }

    /// Extract a contiguous F32 tile `[M,K*C]` from time-major `[T,C]`.
    /// Require `M > 0` and `first_row + M <= spec.output_rows(T)`.
    /// For `u = first_row + m`, column `k*C + c` of row `m` samples channel
    /// `c` at `u*stride + k*dilation` in the repeated, zero-padded sequence.
    /// Tile boundaries never introduce padding. Defaults to `Unsupported`.
    fn temporal_windows(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        spec: TemporalWindowSpec,
        first_row: u64,
    ) -> Result<()> {
        let _ = (output, input, spec, first_row);
        Err(ExecutorError::Unsupported("temporal windows unavailable"))
    }

    /// Evaluate a [`PreciseTemporal`] projection into a distinct allocation.
    /// Preserve f64 through normalization, accumulation and activation.
    /// Zero norms and nonfinite results must fail or poison the result.
    fn precise_temporal(
        &self,
        output: &mut Self::Buffer,
        step: PreciseTemporal<'_, Self::Buffer>,
    ) -> Result<()> {
        let _ = (output, step);
        Err(ExecutorError::Unsupported("precise projection unavailable"))
    }

    /// Emit F32 `[F*hop,H]` into a distinct allocation. For one-based partial
    /// `h`, sum F32 `(pitch*h/sample_rate) % 1` in frame order in f64. Add
    /// `hop*sum` to the prior phase modulo one, saving the last phase even
    /// when unvoiced. Round the sine to F32 and repeat it for the whole hop.
    /// Above the strict voiced threshold mix it at `amplitude` with noise at
    /// `voiced_noise`; otherwise emit only noise at `amplitude/unvoiced_divisor`.
    /// Index the noise table by absolute sample modulo `N`.
    fn harmonic_source(
        &self,
        output: &mut Self::Buffer,
        source: HarmonicSource<'_, Self::Buffer>,
        spec: HarmonicSpec,
    ) -> Result<()> {
        let _ = (output, source, spec);
        Err(ExecutorError::Unsupported("harmonic source unavailable"))
    }

    /// Reflect `[S,1]` by `N/2` samples at each end without repeating the
    /// boundary samples. Apply a periodic Hann window at each hop and write
    /// unnormalized one-sided DFT rows, real bins then imaginary (negative
    /// sine) bins. Use contiguous F32 buffers, a distinct destination and
    /// the read-only `[N,3]` plan from [`CenteredSpectrumSpec::coefficients`].
    fn centered_spectrum(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        plan: &Self::Buffer,
        spec: CenteredSpectrumSpec,
    ) -> Result<()> {
        let _ = (output, input, plan, spec);
        Err(ExecutorError::Unsupported("centered spectrum unavailable"))
    }

    /// Synthesize contiguous F32 rows of log magnitudes followed by phase
    /// parameters using the same plan as [`Self::centered_spectrum`]. Cap
    /// exponentiated magnitudes at `magnitude_limit` and take the sine of
    /// each phase parameter as radians. Invert with `1/N` scaling, overlap
    /// Hann-windowed frames, divide by summed squared windows and trim `N/2`
    /// samples at each end. Write to a distinct allocation. Nonfinite inputs
    /// or a zero denominator must fail or poison the result.
    fn centered_waveform(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        plan: &Self::Buffer,
        spec: CenteredSpectrumSpec,
        magnitude_limit: f32,
    ) -> Result<()> {
        let _ = (output, input, plan, spec, magnitude_limit);
        Err(ExecutorError::Unsupported("centered waveform unavailable"))
    }

    /// Replace negative elements with zero over equal nonempty contiguous F32
    /// layouts. Preserve `NaN` and positive infinity. Defaults to `Unsupported`.
    fn relu(&self, output: &mut Self::Buffer, input: &Self::Buffer) -> Result<()> {
        let _ = (output, input);
        Err(ExecutorError::Unsupported("relu is unsupported"))
    }

    /// Reduce contiguous F32 `[R,H]` to nonempty `[floor(R/width),H]`.
    /// Sum each column in row order over disjoint groups of `width > 0` rows,
    /// then divide once by `width` in F32. Ignore an incomplete final group.
    /// Defaults to `Unsupported`.
    fn mean_pool_rows(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        width: u64,
    ) -> Result<()> {
        let _ = (output, input, width);
        Err(ExecutorError::Unsupported("row mean pooling unavailable"))
    }

    /// Write a distinct copy of nonempty contiguous F32 `[T,C]`, replacing
    /// the first `rows` (`1..=T`) with the column minima over all `T` input
    /// rows. The first minimum wins ties. A nonfinite value anywhere must
    /// fail the operation or make that column's minimum nonfinite.
    fn prefix_min_rows(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        rows: u64,
    ) -> Result<()> {
        let _ = (output, input, rows);
        Err(ExecutorError::Unsupported("prefix row minima unavailable"))
    }

    /// Apply `activation` to nonempty contiguous F32 `[T,C]` input, writing
    /// a separate output of the same shape. Defaults to `Unsupported`.
    fn signal_rows(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        activation: SignalActivation<'_, Self::Buffer>,
    ) -> Result<()> {
        let _ = (output, input, activation);
        Err(ExecutorError::Unsupported("signal activation unavailable"))
    }

    /// Divide each nonempty contiguous F32 `[T,C]` row by
    /// `max(sqrt(sum(x²)), epsilon)` with finite positive epsilon. Write a
    /// separate output of the same shape. Defaults to `Unsupported`.
    fn normalize_rows(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        epsilon: f32,
    ) -> Result<()> {
        let _ = (output, input, epsilon);
        Err(ExecutorError::Unsupported("L2 normalization unavailable"))
    }

    /// Apply channel modulation to nonempty contiguous F32 `[T,C]` input.
    /// Output must match the input shape and not alias any operand.
    /// Defaults to `Unsupported`.
    fn modulate_rows(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        mode: RowModulation<'_, Self::Buffer>,
    ) -> Result<()> {
        let _ = (output, input, mode);
        Err(ExecutorError::Unsupported("row modulation unavailable"))
    }

    /// 3x3 stride-2 padding-1 2D convolution in NCHW layout:
    /// `[C_in, H, W]` to `[C_out, (H + 1) / 2, (W + 1) / 2]`, supporting standard
    /// (`groups = 1`, weight `[C_out, C_in, 3, 3]`) or depthwise (`groups = C_in`,
    /// weight `[C_out, 1, 3, 3]`), plus `[C_out]` bias and optional `SiLU`.
    fn conv2d_3x3_stride2(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        bias: &Self::Buffer,
        spec: Conv2dStride2Spec,
    ) -> Result<()> {
        let _ = (output, input, weight, bias, spec);
        Err(ExecutorError::Unsupported(
            "conv2d_3x3_stride2 is unsupported by backend",
        ))
    }
}
