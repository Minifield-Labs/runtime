//! Backend identity, capability declarations, and finite operation descriptors.

use std::{cell::Cell, rc::Rc};

use crate::{DType, DTypeSet, ExecutorError, Result, Shape};

/// Backend family is separate from numerical precision and operation support.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BackendKind {
    Cpu,
    Wasm,
    Cuda,
    Metal,
    Other(u16),
}

/// Identity for one backend instance and lifetime generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BackendIdentity {
    pub kind: BackendKind,
    pub ordinal: u32,
    pub owner: u64,
    pub generation: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Reservation {
    Free,
    Held,
    Contended,
}

/// Opaque actual-instance lease returned only by a backend implementation.
///
/// Public diagnostic identity fields may collide across independently created backends. The private
/// token distinguishes those instances while preserving the backend's own generation semantics.
#[derive(Clone, Debug)]
pub struct BackendLease {
    identity: BackendIdentity,
    actual: Rc<Cell<Reservation>>,
}

impl BackendLease {
    #[must_use]
    pub fn new(identity: BackendIdentity) -> Self {
        Self {
            identity,
            actual: Rc::new(Cell::new(Reservation::Free)),
        }
    }

    #[must_use]
    pub fn with_identity(&self, identity: BackendIdentity) -> Self {
        Self {
            identity,
            actual: Rc::clone(&self.actual),
        }
    }

    #[must_use]
    pub const fn identity(&self) -> BackendIdentity {
        self.identity
    }

    #[must_use]
    pub fn same_actual_instance(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.actual, &other.actual)
    }

    /// Whether any cooperative task holds this instance's admission guard.
    /// This scheduling hint neither acquires the guard nor indicates device completion.
    #[must_use]
    pub fn is_reserved(&self) -> bool {
        self.actual.get() != Reservation::Free
    }

    /// Reserve the right to budget future allocations on this instance. Returns
    /// `None` while another cooperative task holds the reservation and hints
    /// that it should yield at a safe boundary. This does not charge storage
    /// or replace lease validation and allocator checks.
    #[must_use]
    pub fn try_reserve(&self) -> Option<BackendReservation> {
        if self.is_reserved() {
            self.actual.set(Reservation::Contended);
            return None;
        }
        self.actual.set(Reservation::Held);
        Some(BackendReservation(Rc::clone(&self.actual)))
    }
}

/// Exclusive admission guard shared by all leases of one actual backend.
/// Dropping it releases the reservation, not any already allocated storage.
#[derive(Debug)]
pub struct BackendReservation(Rc<Cell<Reservation>>);

impl BackendReservation {
    /// Whether a competing acquisition failed during this reservation.
    /// The hint lasts until release, even if the waiter has since cancelled.
    #[must_use]
    pub fn is_contended(&self) -> bool {
        self.0.get() == Reservation::Contended
    }

    /// Check the underlying instance, independently of generation.
    #[must_use]
    pub fn covers(&self, lease: &BackendLease) -> bool {
        Rc::ptr_eq(&self.0, &lease.actual)
    }
}

impl Drop for BackendReservation {
    fn drop(&mut self) {
        self.0.set(Reservation::Free);
    }
}

/// Explicit numerical role precision. No backend name implies a precision choice.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PrecisionPolicy {
    pub weights: DType,
    pub activations: DType,
    pub cache: DType,
    pub accumulation: DType,
}

/// Finite inference operations. This is intentionally not a general tensor graph.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum OperationKind {
    Copy,
    RectCopy2d,
    GatherRows,
    Add,
    Multiply,
    Linear,
    RowRmsNorm,
    Embedding,
    Rotary,
    GroupedQueryAttention,
    GatedShortConvolution,
    SwiGlu,
    LmProjection,
    PackedGatherRows,
    PackedLinear,
    AddRowRmsNorm,
    PackedLinearPair,
    PackedSwigluLinear,
    PackedSwigluPair,
    QkNormRope,
    Argmax,
    GatherColumns,
    RmsNormAdd,
    SigmoidGateHeads,
    LayerNorm,
    AddBias,
    Gelu,
    Silu,
    Conv2dStride2,
    ScaledAdd,
    CrossAttention,
    CenteredGluConvolution,
    PrefixRotary,
    CausalDepthwiseSilu,
    GatedDelta,
    SoftmaxTopk,
    IndexedLinear,
    WeightedRows,
    TemporalWindows,
    Relu,
    MeanPoolRows,
    SignalRows,
    NormalizeRows,
    ModulateRows,
    RelativeAttention,
    PreciseTemporal,
    HarmonicSource,
    CenteredSpectrum,
    CenteredWaveform,
    CopyF32Span,
    PrefixMinRows,
}

impl OperationKind {
    const fn bit(self) -> u64 {
        1_u64 << (self as u8)
    }
}

/// A bitset of operations whose semantics a backend has implemented.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OperationSet(u64);

impl OperationSet {
    #[must_use]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[must_use]
    pub const fn with(self, operation: OperationKind) -> Self {
        Self(self.0 | operation.bit())
    }

    #[must_use]
    pub const fn contains(self, operation: OperationKind) -> bool {
        (self.0 & operation.bit()) != 0
    }
}

/// Checked rectangle for a row-major two-dimensional range copy.
///
/// The descriptor carries coordinates only. Backends still validate ownership,
/// generation, dtype, layout, bounds, destination access, and alias policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RectCopy2d {
    source_row: u64,
    source_column: u64,
    destination_row: u64,
    destination_column: u64,
    rows: u64,
    columns: u64,
}

impl RectCopy2d {
    /// Construct a finite rectangle. Zero rows or columns are valid no-op ranges.
    #[must_use]
    pub const fn new(
        source_row: u64,
        source_column: u64,
        destination_row: u64,
        destination_column: u64,
        rows: u64,
        columns: u64,
    ) -> Self {
        Self {
            source_row,
            source_column,
            destination_row,
            destination_column,
            rows,
            columns,
        }
    }

    #[must_use]
    pub const fn source_row(self) -> u64 {
        self.source_row
    }
    #[must_use]
    pub const fn source_column(self) -> u64 {
        self.source_column
    }
    #[must_use]
    pub const fn destination_row(self) -> u64 {
        self.destination_row
    }
    #[must_use]
    pub const fn destination_column(self) -> u64 {
        self.destination_column
    }
    #[must_use]
    pub const fn rows(self) -> u64 {
        self.rows
    }
    #[must_use]
    pub const fn columns(self) -> u64 {
        self.columns
    }

    /// Validate the rectangle against source and destination two-dimensional shapes.
    pub fn validate(self, source: Shape, destination: Shape) -> Result<()> {
        if source.rank() != 2 || destination.rank() != 2 {
            return Err(ExecutorError::InvalidShape(
                "rectangular copy requires rank-two source and destination",
            ));
        }
        let source_row_end =
            self.source_row
                .checked_add(self.rows)
                .ok_or(ExecutorError::Overflow(
                    "rectangular source row end overflows u64",
                ))?;
        let source_column_end =
            self.source_column
                .checked_add(self.columns)
                .ok_or(ExecutorError::Overflow(
                    "rectangular source column end overflows u64",
                ))?;
        let destination_row_end =
            self.destination_row
                .checked_add(self.rows)
                .ok_or(ExecutorError::Overflow(
                    "rectangular destination row end overflows u64",
                ))?;
        let destination_column_end =
            self.destination_column
                .checked_add(self.columns)
                .ok_or(ExecutorError::Overflow(
                    "rectangular destination column end overflows u64",
                ))?;
        if source_row_end > source.dim(0)?
            || source_column_end > source.dim(1)?
            || destination_row_end > destination.dim(0)?
            || destination_column_end > destination.dim(1)?
        {
            return Err(ExecutorError::OutOfBounds(
                "rectangular copy range exceeds source or destination shape",
            ));
        }
        Ok(())
    }
}

/// Expert count, routes per input row and intermediate width of each expert.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RouterSpec {
    experts: u32,
    selected: u32,
    width: u32,
}

impl RouterSpec {
    pub fn new(experts: u32, selected: u32, width: u32) -> Result<Self> {
        if selected == 0 || selected > experts || experts > 1 << 24 || width == 0 {
            return Err(ExecutorError::InvalidArgument(
                "routing requires 1 <= selected <= experts <= 2^24 and positive width",
            ));
        }
        Ok(Self {
            experts,
            selected,
            width,
        })
    }

    #[must_use]
    pub const fn experts(self) -> u32 {
        self.experts
    }

    #[must_use]
    pub const fn selected(self) -> u32 {
        self.selected
    }

    #[must_use]
    pub const fn width(self) -> u32 {
        self.width
    }
}

/// Packed `[tokens, heads * head_dim]` descriptor for finite attention and rotary kernels.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PackedHeadSpec {
    heads: u32,
    head_dim: u32,
}

impl PackedHeadSpec {
    pub fn new(heads: u32, head_dim: u32) -> Result<Self> {
        if heads == 0 || head_dim == 0 {
            return Err(ExecutorError::InvalidArgument(
                "head count and head dimension must be nonzero",
            ));
        }
        Ok(Self { heads, head_dim })
    }

    #[must_use]
    pub const fn heads(self) -> u32 {
        self.heads
    }
    #[must_use]
    pub const fn head_dim(self) -> u32 {
        self.head_dim
    }

    pub fn packed_width(self) -> Result<u64> {
        u64::from(self.heads)
            .checked_mul(u64::from(self.head_dim))
            .ok_or(ExecutorError::Overflow("packed head width overflows u64"))
    }

    pub fn validate_packed(self, shape: Shape) -> Result<u64> {
        if shape.rank() != 2 {
            return Err(ExecutorError::InvalidShape(
                "packed head tensor must be rank two",
            ));
        }
        if shape.dim(1)? != self.packed_width()? {
            return Err(ExecutorError::InvalidShape(
                "packed head tensor width differs from descriptor",
            ));
        }
        shape.dim(0)
    }
}

/// Packed query/key and value geometry for a causal filter and delta update.
/// Each key serves a contiguous group of value heads.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaSpec {
    key: PackedHeadSpec,
    value: PackedHeadSpec,
    taps: u32,
    epsilon_bits: u32,
    channels: u64,
}

impl DeltaSpec {
    pub fn new(
        key: PackedHeadSpec,
        value: PackedHeadSpec,
        taps: u32,
        l2_epsilon: f32,
    ) -> Result<Self> {
        if !value.heads().is_multiple_of(key.heads()) {
            return Err(ExecutorError::InvalidShape(
                "value heads must be a multiple of key heads",
            ));
        }
        if taps == 0 || !l2_epsilon.is_finite() || l2_epsilon <= 0.0 {
            return Err(ExecutorError::InvalidArgument(
                "delta taps and L2 epsilon must be finite and positive",
            ));
        }
        let values = value.packed_width()?;
        let channels = key
            .packed_width()?
            .checked_mul(2)
            .and_then(|width| width.checked_add(values))
            .ok_or(ExecutorError::Overflow("delta channel count"))?;
        for (width, rows) in [(channels, taps), (values, key.head_dim())] {
            width
                .checked_mul(u64::from(rows))
                .and_then(|n| n.checked_mul(DType::F32.byte_width()))
                .ok_or(ExecutorError::Overflow("delta filter or matrix extent"))?;
        }
        Ok(Self {
            key,
            value,
            taps,
            epsilon_bits: l2_epsilon.to_bits(),
            channels,
        })
    }

    #[must_use]
    pub const fn key(self) -> PackedHeadSpec {
        self.key
    }

    #[must_use]
    pub const fn value(self) -> PackedHeadSpec {
        self.value
    }

    #[must_use]
    pub const fn taps(self) -> u32 {
        self.taps
    }

    #[must_use]
    pub const fn l2_epsilon(self) -> f32 {
        f32::from_bits(self.epsilon_bits)
    }

    #[must_use]
    pub const fn channels(self) -> u64 {
        self.channels
    }
}

/// Checked `RoPE` geometry. The operation determines the pairing and frequency basis.
///
/// `split_half_rotary` and `qk_norm_rope` rotate pairs `(i, i + head_dim / 2)`
/// for `i < rotary_dim / 2` with `inv_freq = 1 / theta^(2 * i / head_dim)`.
/// `prefix_rotary` uses `rotary_dim` instead of `head_dim` in both formulas.
/// All coordinates outside the selected pairs pass through unchanged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RotarySpec {
    heads: PackedHeadSpec,
    theta: f32,
    rotary_dim: u32,
}

impl RotarySpec {
    pub fn new(heads: PackedHeadSpec, theta: f32) -> Result<Self> {
        Self::new_partial(heads, theta, heads.head_dim())
    }

    pub fn new_partial(heads: PackedHeadSpec, theta: f32, rotary_dim: u32) -> Result<Self> {
        if heads.head_dim() % 2 != 0 {
            return Err(ExecutorError::InvalidShape(
                "split-half RoPE requires an even head dimension",
            ));
        }
        if !theta.is_finite() || theta <= 0.0 {
            return Err(ExecutorError::InvalidArgument(
                "RoPE theta must be finite and positive",
            ));
        }
        if rotary_dim == 0 || rotary_dim > heads.head_dim() || rotary_dim % 2 != 0 {
            return Err(ExecutorError::InvalidArgument(
                "RoPE rotary_dim must be even and in 1..=head_dim",
            ));
        }
        Ok(Self {
            heads,
            theta,
            rotary_dim,
        })
    }

    #[must_use]
    pub const fn heads(self) -> PackedHeadSpec {
        self.heads
    }
    #[must_use]
    pub const fn theta(self) -> f32 {
        self.theta
    }
    #[must_use]
    pub const fn rotary_dim(self) -> u32 {
        self.rotary_dim
    }
}

/// Grouped-query attention descriptor. Each key/value head serves a contiguous group
/// of query heads; repeated physical KV buffers are deliberately unsupported.
///
/// With no window, causal queries attend to all keys up to and including the query
/// position, and complete-sequence queries attend to their entire active segment.
/// `Some(w)` additionally requires `q - k < w` for causal keys `k <= q` (including
/// cached positions), or `|q - k| < w` in the same segment for bidirectional queries.
/// The window is nonzero; a window of one permits only the query's own position.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GqaSpec {
    query_heads: PackedHeadSpec,
    key_value_heads: PackedHeadSpec,
    window_size: Option<u32>,
}

impl GqaSpec {
    pub fn new(query_heads: u32, key_value_heads: u32, head_dim: u32) -> Result<Self> {
        if key_value_heads == 0 || query_heads == 0 || query_heads % key_value_heads != 0 {
            return Err(ExecutorError::InvalidShape(
                "query heads must be a nonzero multiple of key/value heads",
            ));
        }
        let query_heads = PackedHeadSpec::new(query_heads, head_dim)?;
        let key_value_heads = PackedHeadSpec::new(key_value_heads, head_dim)?;
        Ok(Self {
            query_heads,
            key_value_heads,
            window_size: None,
        })
    }

    pub fn with_window(self, window: u32) -> Result<Self> {
        if window == 0 {
            return Err(ExecutorError::InvalidArgument(
                "GQA sliding window must be nonzero",
            ));
        }
        Ok(Self {
            window_size: Some(window),
            ..self
        })
    }

    #[must_use]
    pub const fn query_heads(self) -> PackedHeadSpec {
        self.query_heads
    }
    #[must_use]
    pub const fn key_value_heads(self) -> PackedHeadSpec {
        self.key_value_heads
    }
    #[must_use]
    pub const fn group_size(self) -> u32 {
        self.query_heads.heads() / self.key_value_heads.heads()
    }
    #[must_use]
    pub const fn window_size(self) -> Option<u32> {
        self.window_size
    }
}

/// Time-major cross-correlation windows. Repeat each input row `repeat` times
/// before zero padding. Stride, dilation and both pads count repeated rows.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TemporalWindowSpec {
    pub kernel: u64,
    pub stride: u64,
    pub dilation: u64,
    pub repeat: u64,
    pub pad_left: u64,
    pub pad_right: u64,
}

impl TemporalWindowSpec {
    /// Number of complete windows in the padded sequence, before tiling.
    pub fn output_rows(self, input_rows: u64) -> Result<u64> {
        if input_rows == 0
            || self.kernel == 0
            || self.stride == 0
            || self.dilation == 0
            || self.repeat == 0
        {
            return Err(ExecutorError::InvalidShape(
                "temporal windows require positive rows, kernel, stride, dilation and repeat",
            ));
        }
        let padded = input_rows
            .checked_mul(self.repeat)
            .and_then(|n| n.checked_add(self.pad_left))
            .and_then(|n| n.checked_add(self.pad_right))
            .ok_or(ExecutorError::Overflow("padded temporal length"))?;
        let effective = (self.kernel - 1)
            .checked_mul(self.dilation)
            .and_then(|n| n.checked_add(1))
            .ok_or(ExecutorError::Overflow("effective temporal kernel"))?;
        let last_start = padded
            .checked_sub(effective)
            .ok_or(ExecutorError::InvalidShape(
                "temporal kernel exceeds padded input",
            ))?;
        // Effective width is at least one, so the count fits and the last
        // tap of every window lies at or before padded - 1.
        Ok(last_start / self.stride + 1)
    }

    /// Width of each flattened window, with channels contiguous within a tap.
    pub fn output_columns(self, channels: u64) -> Result<u64> {
        if self.kernel == 0 || channels == 0 {
            return Err(ExecutorError::InvalidShape(
                "temporal windows require positive kernel and channels",
            ));
        }
        self.kernel
            .checked_mul(channels)
            .ok_or(ExecutorError::Overflow("temporal window columns"))
    }
}

/// Checked 3x3 stride-2 padding-1 2D convolution descriptor in NCHW layout.
///
/// Maps `[in_channels, height, width]` to `[out_channels, (height + 1) / 2, (width + 1) / 2]`.
/// Supports standard (`depthwise = false`, weight `[out_channels, in_channels, 3, 3]`) and
/// depthwise (`depthwise = true`, `in_channels == out_channels`, weight `[out_channels, 1, 3, 3]`)
/// forms, with `[out_channels]` bias and optional `SiLU` activation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Conv2dStride2Spec {
    in_channels: u32,
    out_channels: u32,
    height: u32,
    width: u32,
    depthwise: bool,
    silu: bool,
}

impl Conv2dStride2Spec {
    pub fn new(
        in_channels: u32,
        out_channels: u32,
        height: u32,
        width: u32,
        depthwise: bool,
        silu: bool,
    ) -> Result<Self> {
        if in_channels == 0 || out_channels == 0 || height == 0 || width == 0 {
            return Err(ExecutorError::InvalidArgument(
                "Conv2d channels and spatial dimensions must be nonzero",
            ));
        }
        if depthwise && in_channels != out_channels {
            return Err(ExecutorError::InvalidShape(
                "depthwise Conv2d requires in_channels == out_channels",
            ));
        }
        Ok(Self {
            in_channels,
            out_channels,
            height,
            width,
            depthwise,
            silu,
        })
    }

    #[must_use]
    pub const fn in_channels(self) -> u32 {
        self.in_channels
    }
    #[must_use]
    pub const fn out_channels(self) -> u32 {
        self.out_channels
    }
    #[must_use]
    pub const fn height(self) -> u32 {
        self.height
    }
    #[must_use]
    pub const fn width(self) -> u32 {
        self.width
    }
    #[must_use]
    pub const fn depthwise(self) -> bool {
        self.depthwise
    }
    #[must_use]
    pub const fn silu(self) -> bool {
        self.silu
    }
    #[must_use]
    pub const fn out_height(self) -> u32 {
        self.height.div_ceil(2)
    }
    #[must_use]
    pub const fn out_width(self) -> u32 {
        self.width.div_ceil(2)
    }

    pub fn input_shape(self) -> Result<Shape> {
        Shape::new(&[
            u64::from(self.in_channels),
            u64::from(self.height),
            u64::from(self.width),
        ])
    }

    pub fn output_shape(self) -> Result<Shape> {
        Shape::new(&[
            u64::from(self.out_channels),
            u64::from(self.out_height()),
            u64::from(self.out_width()),
        ])
    }

    pub fn weight_shape(self) -> Result<Shape> {
        let group_in = if self.depthwise { 1 } else { self.in_channels };
        Shape::new(&[u64::from(self.out_channels), u64::from(group_in), 3, 3])
    }
}

/// Checked gated short-convolution descriptor. Kernel taps are oldest-to-current.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GatedShortConvSpec {
    hidden: u32,
    width: u32,
}

impl GatedShortConvSpec {
    pub fn new(hidden: u32, width: u32) -> Result<Self> {
        if hidden == 0 || width == 0 {
            return Err(ExecutorError::InvalidArgument(
                "short convolution hidden width and kernel width must be nonzero",
            ));
        }
        Ok(Self { hidden, width })
    }

    #[must_use]
    pub const fn hidden(self) -> u32 {
        self.hidden
    }
    #[must_use]
    pub const fn width(self) -> u32 {
        self.width
    }

    pub fn history_rows(self) -> Result<u64> {
        u64::from(self.width)
            .checked_sub(1)
            .ok_or(ExecutorError::Overflow(
                "short convolution history underflows",
            ))
    }
}

/// Backend capability declaration resolved once at model load.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BackendCapabilities {
    pub dtypes: DTypeSet,
    pub operations: OperationSet,
    pub precision: PrecisionPolicy,
    pub max_rank: u8,
    pub max_elements: u64,
    pub max_allocation_bytes: u64,
    pub supports_nonblocking_completion: bool,
}

impl BackendCapabilities {
    /// Reject a format, operation, rank, or allocation unsupported by this backend.
    pub fn validate(
        self,
        dtype: DType,
        operation: OperationKind,
        rank: u8,
        elements: u64,
        byte_len: u64,
    ) -> Result<()> {
        if !self.dtypes.contains(dtype) {
            return Err(ExecutorError::InvalidDType(
                "dtype is unsupported by backend",
            ));
        }
        if !self.operations.contains(operation) {
            return Err(ExecutorError::Unsupported(
                "operation is unsupported by backend",
            ));
        }
        if rank > self.max_rank {
            return Err(ExecutorError::InvalidShape(
                "rank exceeds backend capability",
            ));
        }
        if elements > self.max_elements {
            return Err(ExecutorError::ResourceLimit(
                "element count exceeds backend capability",
            ));
        }
        if byte_len > self.max_allocation_bytes {
            return Err(ExecutorError::ResourceLimit(
                "allocation exceeds backend capability",
            ));
        }
        Ok(())
    }
}
