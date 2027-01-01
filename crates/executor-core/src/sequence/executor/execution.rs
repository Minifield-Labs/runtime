//! The shared layer recorder. Only sequence mixing differs between causal and
//! complete passes. Activations are indices into the current submission's arena.

mod batch;
mod branches;
mod delta;
mod routing;

use super::bitplane::TokenOutput;
use super::prefix_task::{CausalState, Prior, Submission};
use super::verification::Saved;
use super::{
    ExecutorError, InferenceOps, LayerCache, LayerWeightRole as Role, ModelContext,
    ModelTypedWeights, ModelWeightRole, NormStyle, PrefixStorage, Rc, RectCopy2d, ResolvedWeight,
    Result, SequenceLut2Mode, Shape, TokenId, TokenIds, layer_role,
    paged_attention::{append_attention, causal_attention},
    scratch::{Scratch, compute, compute_pair},
    shape,
    storage::overwrite_cache,
};
use crate::sequence::weights::Branches;
use crate::sequence::work::Pass;
use crate::sequence::{FeedForward, Gate, Mixer, RotaryBasis};
use minifield_engine_api::{DecodeBatchOps, PackedHeadSpec, VerificationStatus};

// A causal-only backend need not implement any verification kernels. Capture
// just the qualified operations when constructing a verification recorder.
macro_rules! decode_ops {
    ($backend:ident; $($name:ident => $method:ident($($ty:ty),*);)*) => {
        #[allow(clippy::type_complexity)]
        pub(super) struct DecodeOps<'a, $backend: InferenceOps> {
            pub(super) status: &'a mut VerificationStatus,
            pub(super) saved: Option<&'a mut [Saved]>,
            $(pub(super) $name: fn(&$backend, $($ty,)* &mut VerificationStatus) -> Result<()>,)*
        }
        impl<'a, $backend: DecodeBatchOps> DecodeOps<'a, $backend> {
            fn new(status: &'a mut VerificationStatus, saved: Option<&'a mut [Saved]>) -> Self {
                Self { status, saved, $($name: $backend::$method,)* }
            }
        }
        impl<$backend: InferenceOps> DecodeOps<'_, $backend> {
            fn local<'s>(&self, status: &'s mut VerificationStatus) -> DecodeOps<'s, $backend> {
                DecodeOps { status, saved: None, $($name: self.$name,)* }
            }
        }
    };
}

decode_ops! { B;
    head_rms_norm => verify_head_rms_norm(&mut B::Buffer, &B::Buffer, &B::Buffer, PackedHeadSpec, f32);
    cross_gqa => verify_cross_gqa(&mut B::Buffer, &B::Buffer, &B::Buffer, &B::Buffer, GqaSpec);
    linear => verify_linear(&mut B::Buffer, &B::Buffer, &B::Buffer);
    packed_linear => verify_packed_linear(&mut B::Buffer, &B::Buffer, &B::Buffer, &B::Buffer);
    packed_head_linear => verify_packed_head_linear(&mut B::Buffer, &B::Buffer, &B::Buffer, &B::Buffer);
    packed_linear_pair => verify_packed_linear_pair(&mut B::Buffer, &mut B::Buffer, &B::Buffer, &B::Buffer, &B::Buffer, &B::Buffer, &B::Buffer);
    packed_swiglu_linear => verify_packed_swiglu_linear(&mut B::Buffer, &B::Buffer, &B::Buffer, &B::Buffer, &B::Buffer);
    swiglu => verify_swiglu(&mut B::Buffer, &B::Buffer, &B::Buffer);
    row_rms_norm => verify_row_rms_norm(&mut B::Buffer, &B::Buffer, &B::Buffer, f32);
    add_row_rms_norm => verify_add_row_rms_norm(&mut B::Buffer, &mut B::Buffer, &B::Buffer, &B::Buffer, &B::Buffer, f32);
    rms_norm_add => verify_rms_norm_add(&mut B::Buffer, &B::Buffer, &B::Buffer, &B::Buffer, f32);
    sigmoid_gate_heads => verify_sigmoid_gate_heads(&mut B::Buffer, &B::Buffer, &B::Buffer, PackedHeadSpec);
    qk_norm_rope => verify_qk_norm_rope(&mut B::Buffer, &mut B::Buffer, &B::Buffer, &B::Buffer, &B::Buffer, &B::Buffer, &[u64], RotarySpec, PackedHeadSpec, f32);
    split_half_rotary => verify_split_half_rotary(&mut B::Buffer, &B::Buffer, &[u64], RotarySpec);
    causal_gqa => verify_causal_gqa(&mut B::Buffer, &B::Buffer, &B::Buffer, &B::Buffer, &mut B::Buffer, &mut B::Buffer, &mut u64, GqaSpec);
    gated_short_convolution => verify_gated_short_convolution(&mut B::Buffer, &B::Buffer, &B::Buffer, &mut B::Buffer, GatedShortConvSpec);
}

macro_rules! dispatch {
    ($ops:expr, $backend:ident, $method:ident, $($arg:expr),+ $(,)?) => {
        match $ops.as_mut() {
            Some(ops) => (ops.$method)($backend, $($arg,)+ ops.status),
            None => $backend.$method($($arg),+),
        }
    };
}
pub(super) use dispatch;
use minifield_engine_api::{EncoderOps, EncoderSegments, GatedShortConvSpec, GqaSpec, RotarySpec};

pub(crate) const LAYERS_PER_STEP: usize = 4;
pub(super) const PACKED_PREFILL_ROWS: u64 = 96;

type CenteredConvolution<B, Buffer> =
    fn(&B, &mut Buffer, &Buffer, &Buffer, &EncoderSegments, GatedShortConvSpec) -> Result<()>;
type GluConvolution<B, Buffer> =
    fn(&B, &mut Buffer, &Buffer, &Buffer, &Buffer, &EncoderSegments, f32) -> Result<()>;
type BidirectionalAttention<B, Buffer> =
    fn(&B, &mut Buffer, &Buffer, &Buffer, &Buffer, &EncoderSegments, GqaSpec) -> Result<()>;

/// Only these operations require an encoder-capable backend. Capture them
/// when constructing a complete task; causal-only adapters need no dummy ops.
pub(super) struct CompleteOps<B: InferenceOps> {
    depthwise: GluConvolution<B, B::Buffer>,
    convolution: CenteredConvolution<B, B::Buffer>,
    attention: BidirectionalAttention<B, B::Buffer>,
}

impl<B: EncoderOps> CompleteOps<B> {
    pub(super) fn new() -> Self {
        Self {
            depthwise: B::centered_glu_convolution,
            convolution: B::centered_gated_convolution,
            attention: B::bidirectional_gqa,
        }
    }
}

enum Mode<'a, B: InferenceOps> {
    BatchedCausal {
        members: &'a mut [Submission<B>],
        positions: &'a [u64],
    },
    Causal {
        layers: &'a mut [LayerCache<B>],
        prior: Option<Prior<'a, B>>,
        fault: Option<&'a mut B::Buffer>,
        memory: &'a mut Vec<super::MemoryLayer<B>>,
        positions: &'a [u64],
    },
    Complete {
        segments: &'a EncoderSegments,
        ops: &'a CompleteOps<B>,
    },
}

pub(super) enum Input<'a, B: InferenceOps> {
    Mixed(&'a [super::batch::Row<B>]),
    Tokens(TokenIds<'a, B>),
    Embeddings(&'a [f32]),
    Device(&'a B::Buffer),
}

pub(crate) struct LayerCursor {
    next_layer: usize,
    residual: usize,
    normalized: usize,
}

pub(super) struct Recorder<'a, B: InferenceOps> {
    backend: &'a mut B,
    weights: &'a ModelTypedWeights<B::Buffer>,
    context: Option<&'a ModelContext<B>>,
    scratch: &'a mut Scratch<B::Buffer>,
    mode: Mode<'a, B>,
    verification: Option<DecodeOps<'a, B>>,
    rows: u64,
}

pub(super) fn positions(
    config: &super::SequenceModelConfig,
    base: u64,
    rows: u64,
) -> Result<Vec<u64>> {
    if !config.has_attention() {
        return Ok(Vec::new());
    }
    let end = base
        .checked_add(rows)
        .ok_or(ExecutorError::Overflow("rotary position overflows u64"))?;
    let mut positions = Vec::new();
    positions
        .try_reserve_exact(
            usize::try_from(rows)
                .map_err(|_| ExecutorError::Overflow("row count exceeds usize"))?,
        )
        .map_err(|_| ExecutorError::ResourceLimit("rotary positions allocation failed"))?;
    positions.extend(base..end);
    Ok(positions)
}

pub(crate) fn encode_tokens<B: EncoderOps>(
    backend: &mut B,
    weights: &ModelTypedWeights<B::Buffer>,
    tokens: &[TokenId],
    segments: &EncoderSegments,
    scratch: &mut Scratch<B::Buffer>,
    cursor: &mut Option<LayerCursor>,
) -> Result<Option<usize>> {
    Recorder {
        backend,
        weights,
        context: None,
        verification: None,
        scratch,
        mode: Mode::Complete {
            segments,
            ops: &CompleteOps::new(),
        },
        rows: tokens.len() as u64,
    }
    .advance(
        cursor,
        Input::Tokens(TokenIds::Host(tokens)),
        true,
        LAYERS_PER_STEP,
    )
}

impl<'a, B: InferenceOps> Recorder<'a, B> {
    pub(super) fn causal(
        context: &'a ModelContext<B>,
        backend: &'a mut B,
        scratch: &'a mut Scratch<B::Buffer>,
        CausalState {
            state,
            prior,
            fault,
        }: CausalState<'a, B>,
        positions: &'a [u64],
        rows: u64,
    ) -> Self {
        if scratch.attention_rows == 0 && !positions.is_empty() {
            // Admission checked this absolute end before creating positions.
            scratch.attention_rows = context.attention_rows(state.length + rows, rows);
        }
        Self {
            backend,
            weights: &context.weights,
            context: Some(context),
            scratch,
            verification: None,
            mode: Mode::Causal {
                layers: &mut state.layers,
                prior,
                fault,
                memory: &mut state.memory,
                positions,
            },
            rows,
        }
    }

    pub(super) fn complete(
        context: &'a ModelContext<B>,
        backend: &'a mut B,
        scratch: &'a mut Scratch<B::Buffer>,
        segments: &'a EncoderSegments,
        ops: &'a CompleteOps<B>,
    ) -> Self {
        Self {
            backend,
            weights: &context.weights,
            context: Some(context),
            scratch,
            verification: None,
            mode: Mode::Complete { segments, ops },
            rows: segments.ids().len() as u64,
        }
    }

    pub(super) fn verify(
        mut self,
        cursor: &mut Option<LayerCursor>,
        ids: &[TokenId],
        status: &'a mut VerificationStatus,
        saved: &'a mut [Saved],
    ) -> Result<Option<usize>>
    where
        B: DecodeBatchOps,
    {
        self.verification = Some(DecodeOps::new(status, Some(saved)));
        let Some(normalized) = self.advance(
            cursor,
            Input::Tokens(TokenIds::Host(ids)),
            true,
            LAYERS_PER_STEP,
        )?
        else {
            return Ok(None);
        };
        let scores = self.project_scores(normalized)?;
        self.scratch.release(normalized)?;
        Ok(Some(scores))
    }

    fn project_scores(&mut self, normalized: usize) -> Result<usize> {
        let role = self.weights.output_role();
        let width = u64::from(self.weights.output_width());
        let extent = shape(self.rows, width)?;
        let scores = if let Some(head) = self.weights.prepared_head(self.backend, role)? {
            // Wide native projections can switch to MMA. Verification must
            // follow the same reduction order as a one-token greedy append.
            let hidden = u64::from(self.weights.config().hidden_size);
            if self.rows == 1 {
                compute(self.backend, self.scratch, extent, |b, out, s| {
                    b.bitplane_linear(out, s.buffer(normalized)?, head)
                })?
            } else {
                let (scores, ()) = self.scratch.record(self.backend, extent, |b, out, s| {
                    for row in 0..self.rows {
                        let input = compute(b, s, shape(1, hidden)?, |b, dst, s| {
                            b.copy_rect_2d(
                                dst,
                                s.buffer(normalized)?,
                                RectCopy2d::new(row, 0, 0, 0, 1, hidden),
                            )
                        })?;
                        let logits = compute(b, s, shape(1, width)?, |b, dst, s| {
                            b.bitplane_linear(dst, s.buffer(input)?, head)
                        })?;
                        b.copy_rect_2d(
                            out,
                            s.buffer(logits)?,
                            RectCopy2d::new(0, 0, row, 0, 1, width),
                        )?;
                        s.release(logits)?;
                        s.release(input)?;
                    }
                    Ok(())
                })?;
                scores
            }
        } else {
            let weight = self.weights.resolve(role)?;
            compute(self.backend, self.scratch, extent, |b, out, s| {
                head_linear(
                    b,
                    out,
                    s.buffer(normalized)?,
                    &weight,
                    &mut self.verification,
                )
            })?
        };
        Ok(scores)
    }

    fn normalize(
        &mut self,
        x: usize,
        extent: Shape,
        role: ModelWeightRole,
        epsilon: f32,
    ) -> Result<usize> {
        let weight = self.weights.buffer_for(role)?;
        if matches!(self.weights.branches, Branches::Append) {
            let bias = self.weights.buffer_for(match role {
                ModelWeightRole::EmbeddingNorm => ModelWeightRole::EmbeddingNormBias,
                ModelWeightRole::Layer {
                    index,
                    role: Role::OperatorNorm,
                } => layer_role(index, Role::OperatorNormBias),
                ModelWeightRole::Layer {
                    index,
                    role: Role::FfnNorm,
                } => layer_role(index, Role::FfnNormBias),
                _ => return Err(ExecutorError::InvalidArgument("invalid layer norm role")),
            })?;
            return compute(self.backend, self.scratch, extent, |b, out, s| {
                b.layer_norm(out, s.buffer(x)?, weight, bias, epsilon)
            });
        }
        compute(self.backend, self.scratch, extent, |b, out, s| {
            dispatch!(
                self.verification,
                b,
                row_rms_norm,
                out,
                s.buffer(x)?,
                weight,
                epsilon
            )
        })
    }

    fn gather(&mut self, ids: TokenIds<'_, B>, extent: Shape) -> Result<usize> {
        let weights = self.weights;
        compute(self.backend, self.scratch, extent, |b, out, _| {
            let role = ModelWeightRole::TokenEmbedding;
            if let Some(head) = weights.prepared_head(b, role)? {
                return b.bitplane_gather_rows(out, head, ids);
            }
            match weights.resolve(role)? {
                ResolvedWeight::Dense(table) => b.gather_rows(out, table, ids),
                ResolvedWeight::Packed { codes, scales } => {
                    b.packed_gather_rows(out, codes, scales, ids)
                }
            }
        })
    }

    fn start(&mut self, input: Input<'_, B>) -> Result<LayerCursor> {
        let config = self.weights.config();
        let extent = shape(self.rows, u64::from(config.hidden_size))?;
        let residual = match input {
            Input::Embeddings(values) => self.scratch.upload(self.backend, extent, values)?,
            // A full copy checks the actual lease, generation, dtype and exact
            // matrix shape before using the immutable source as a residual.
            Input::Device(rows) => compute(self.backend, self.scratch, extent, |b, out, _| {
                b.copy(out, rows)
            })?,
            Input::Tokens(ids) => self.gather(ids, extent)?,
            Input::Mixed(rows) => self.mixed(rows, extent)?,
        };
        let first = self.first_norm(0);
        let epsilon = config.block_norm_epsilon;
        let continuation = self.weights.stage_start() != 0;
        let normalized = if continuation && config.norm_style == NormStyle::PreNorm {
            // Match the unsplit reduction order: a standalone norm can group
            // squares differently. Keep the original transferred residual.
            let zero = self.scratch.zeroed(self.backend, extent)?;
            let (sum, normalized) = self.add_normalize([residual, zero], extent, first, epsilon)?;
            self.scratch.release(sum)?;
            normalized
        } else {
            self.normalize(residual, extent, first, epsilon)?
        };
        Ok(LayerCursor {
            next_layer: 0,
            residual,
            normalized,
        })
    }

    /// Carry both residual and already-normalized input across slice boundaries.
    /// A stage cut returns all raw residual rows. Only the terminal stage may
    /// shrink the final FFN and apply the output normalization.
    pub(super) fn advance(
        &mut self,
        cursor: &mut Option<LayerCursor>,
        input: Input<'_, B>,
        all_rows: bool,
        budget: usize,
    ) -> Result<Option<usize>> {
        let mut current = match cursor.take() {
            Some(current) => current,
            None => self.start(input)?,
        };
        let config = self.weights.config();
        let hidden = u64::from(config.hidden_size);
        let all_rows = all_rows || matches!(self.weights.branches, Branches::Append);
        let end = config
            .layers
            .len()
            .min(current.next_layer.saturating_add(budget));
        while current.next_layer < end {
            let index = current.next_layer;
            let extent = shape(self.rows, hidden)?;
            if let Branches::Expanded { ffn_scale, .. } = self.weights.branches {
                let down = self.feed_forward(index, current.normalized, self.rows, true)?;
                self.scratch.release(current.normalized)?;
                (current.residual, current.normalized) = self.scaled_residual_norm(
                    [current.residual, down],
                    extent,
                    ffn_scale,
                    layer_role(index, Role::OperatorNorm),
                    config.block_norm_epsilon,
                )?;
            }
            let block = config.block(index)?;
            let op = self.mix(index, current.normalized, block.mixer)?;
            self.scratch.release(current.normalized)?;
            let next = match self.weights.branches {
                Branches::Standard | Branches::Append => Role::FfnNorm,
                Branches::Expanded { .. } => Role::ConvNorm,
                Branches::Cross { .. } => Role::CrossNorm,
            };
            let (mut residual, mut operand) = self.residual_norm(
                [current.residual, op],
                extent,
                layer_role(index, Role::PostOperatorNorm),
                layer_role(index, next),
                config.block_norm_epsilon,
            )?;
            let extra = match self.weights.branches {
                Branches::Standard | Branches::Append => None,
                Branches::Expanded { epsilon, .. } => {
                    Some(self.depthwise(index, operand, epsilon)?)
                }
                Branches::Cross { kv_heads, .. } => {
                    Some(self.cross_attention(index, operand, kv_heads)?)
                }
            };
            if let Some(branch) = extra {
                self.scratch.release(operand)?;
                (residual, operand) = self.residual_norm(
                    [residual, branch],
                    extent,
                    layer_role(index, Role::PostOperatorNorm),
                    layer_role(index, Role::FfnNorm),
                    config.block_norm_epsilon,
                )?;
            }
            current.next_layer += 1;
            let last = current.next_layer == config.layers.len();
            let cut = last && !self.weights.is_terminal();
            let rows = if last && !cut && !all_rows {
                1
            } else {
                self.rows
            };
            let (residual, down) = self.ffn_branch(index, residual, operand, rows, block.ffn)?;
            let post = layer_role(index, Role::PostFfnNorm);
            if cut {
                return self.residual_sum([residual, down], extent, post).map(Some);
            }
            let (next, epsilon) = if last {
                (ModelWeightRole::EmbeddingNorm, config.norm_epsilon)
            } else {
                (
                    self.first_norm(current.next_layer),
                    config.block_norm_epsilon,
                )
            };
            let output = shape(rows, hidden)?;
            (current.residual, current.normalized) = match self.weights.branches {
                Branches::Expanded { ffn_scale, .. } => {
                    self.scaled_residual_norm([residual, down], output, ffn_scale, next, epsilon)?
                }
                _ => self.residual_norm([residual, down], output, post, next, epsilon)?,
            };
        }
        if current.next_layer < config.layers.len() {
            *cursor = Some(current);
            return Ok(None);
        }
        self.scratch.release(current.residual)?;
        Ok(Some(current.normalized))
    }

    // Stage cuts and separate input norms need the unfused residual.
    fn residual_sum(
        &mut self,
        [residual, down]: [usize; 2],
        extent: Shape,
        post: ModelWeightRole,
    ) -> Result<usize> {
        let sum = match self.weights.config().norm_style {
            NormStyle::PreNorm => compute(self.backend, self.scratch, extent, |b, out, s| {
                b.add(out, s.buffer(residual)?, s.buffer(down)?)
            })?,
            NormStyle::SandwichNorm => self.post_norm_add([residual, down], extent, post)?,
        };
        self.scratch.release(residual)?;
        self.scratch.release(down)?;
        Ok(sum)
    }

    fn mix(&mut self, index: usize, operand: usize, mixer: Mixer) -> Result<usize> {
        match mixer {
            Mixer::ShortConv => self.convolution(index, operand),
            Mixer::GatedDelta(spec) => self.delta(index, operand, spec),
            Mixer::Full { gate, basis } => self.attention(index, operand, false, gate, basis),
            Mixer::Sliding { gate, basis } => self.attention(index, operand, true, gate, basis),
        }
    }

    fn ffn_branch(
        &mut self,
        index: usize,
        mut residual: usize,
        mut operand: usize,
        rows: u64,
        ffn: FeedForward,
    ) -> Result<(usize, usize)> {
        let hidden = u64::from(self.weights.config().hidden_size);
        if rows < self.rows {
            residual = last_row(self.backend, self.scratch, residual, self.rows, hidden)?;
            if ffn == FeedForward::Dense {
                operand = last_row(self.backend, self.scratch, operand, self.rows, hidden)?;
            }
        }
        // Routing faults on discarded rows must still invalidate the submission.
        let mut down = match ffn {
            FeedForward::Dense => self.feed_forward(index, operand, rows, false)?,
            FeedForward::RoutedShared(spec) => {
                let shared = self.feed_forward(index, operand, self.rows, false)?;
                self.routed(index, operand, self.rows, shared, spec)?
            }
        };
        self.scratch.release(operand)?;
        if rows < self.rows && ffn != FeedForward::Dense {
            down = last_row(self.backend, self.scratch, down, self.rows, hidden)?;
        }
        Ok((residual, down))
    }

    fn post_norm_add(
        &mut self,
        [residual, branch]: [usize; 2],
        extent: Shape,
        post: ModelWeightRole,
    ) -> Result<usize> {
        let weight = self.weights.buffer_for(post)?;
        let epsilon = self.weights.config().block_norm_epsilon;
        compute(self.backend, self.scratch, extent, |b, out, s| {
            dispatch!(
                self.verification,
                b,
                rms_norm_add,
                out,
                s.buffer(residual)?,
                s.buffer(branch)?,
                weight,
                epsilon,
            )
        })
    }

    fn add_normalize(
        &mut self,
        [residual, branch]: [usize; 2],
        extent: Shape,
        next: ModelWeightRole,
        epsilon: f32,
    ) -> Result<(usize, usize)> {
        let norm = self.weights.buffer_for(next)?;
        compute_pair(
            self.backend,
            self.scratch,
            [extent; 2],
            |b, sum, normalized, s| {
                dispatch!(
                    self.verification,
                    b,
                    add_row_rms_norm,
                    sum,
                    normalized,
                    s.buffer(residual)?,
                    s.buffer(branch)?,
                    norm,
                    epsilon,
                )
            },
        )
    }

    fn residual_norm(
        &mut self,
        [residual, branch]: [usize; 2],
        extent: Shape,
        post: ModelWeightRole,
        next: ModelWeightRole,
        epsilon: f32,
    ) -> Result<(usize, usize)> {
        if self.weights.config().norm_style == NormStyle::SandwichNorm
            || matches!(self.weights.branches, Branches::Append)
        {
            let sum = self.residual_sum([residual, branch], extent, post)?;
            return Ok((sum, self.normalize(sum, extent, next, epsilon)?));
        }
        let outputs = self.add_normalize([residual, branch], extent, next, epsilon)?;
        self.scratch.release(residual)?;
        self.scratch.release(branch)?;
        Ok(outputs)
    }

    fn project(&mut self, input: usize, extent: Shape, role: ModelWeightRole) -> Result<usize> {
        let weight = self.weights.resolve(role)?;
        compute(self.backend, self.scratch, extent, |b, out, s| {
            linear(b, out, s.buffer(input)?, &weight, &mut self.verification)
        })
    }

    fn project_pair(
        &mut self,
        input: usize,
        extent: Shape,
        roles: [ModelWeightRole; 2],
    ) -> Result<(usize, usize)> {
        let [first, second] = roles;
        let a = self.weights.resolve(first)?;
        let b = self.weights.resolve(second)?;
        compute_pair(
            self.backend,
            self.scratch,
            [extent; 2],
            |backend, left, right, s| {
                let input = s.buffer(input)?;
                match (a, b) {
                    (
                        ResolvedWeight::Packed { codes, scales },
                        ResolvedWeight::Packed {
                            codes: other,
                            scales: other_scales,
                        },
                    ) if self.weights.role_quant(first) == self.weights.role_quant(second) => {
                        dispatch!(
                            self.verification,
                            backend,
                            packed_linear_pair,
                            left,
                            right,
                            input,
                            codes,
                            scales,
                            other,
                            other_scales,
                        )
                    }
                    (a, b) => {
                        linear(backend, left, input, &a, &mut self.verification)?;
                        linear(backend, right, input, &b, &mut self.verification)
                    }
                }
            },
        )
    }

    fn convolution(&mut self, index: usize, operand: usize) -> Result<usize> {
        let config = self.weights.config();
        let hidden = u64::from(config.hidden_size);
        let extent = shape(self.rows, hidden)?;
        let spec = GatedShortConvSpec::new(
            config.hidden_size,
            config
                .conv_width
                .ok_or(ExecutorError::InvalidShape("missing convolution width"))?,
        )?;
        let projection = self.project(
            operand,
            shape(self.rows, hidden * 3)?,
            layer_role(index, Role::ConvInProjection),
        )?;
        let kernel = self
            .weights
            .buffer_for(layer_role(index, Role::ConvKernel))?;
        let mixed = if matches!(self.mode, Mode::BatchedCausal { .. }) {
            self.mix_rows(hidden, |b, s, state, row, ops| {
                let LayerCache::Conv { history } = &mut state.layers[index] else {
                    return Err(ExecutorError::InvalidArgument(
                        "expected convolution history",
                    ));
                };
                let history = Rc::get_mut(history).ok_or(ExecutorError::BackendFailure(
                    "shared convolution destination",
                ))?;
                let input = batch::slice(b, s, projection, row, hidden * 3)?;
                let result = compute(b, s, shape(1, hidden)?, |b, out, s| {
                    (ops.gated_short_convolution)(
                        b,
                        out,
                        s.buffer(input)?,
                        kernel,
                        &mut history.buffer,
                        spec,
                        ops.status,
                    )
                })?;
                s.release(input)?;
                Ok(result)
            })?
        } else {
            compute(self.backend, self.scratch, extent, |b, out, s| {
                let input = s.buffer(projection)?;
                match &mut self.mode {
                    Mode::BatchedCausal { .. } => unreachable!(),
                    Mode::Causal { layers, .. } => {
                        let LayerCache::Conv { history } = &mut layers[index] else {
                            return Err(ExecutorError::InvalidArgument(
                                "expected convolution history",
                            ));
                        };
                        let history = Rc::get_mut(history).ok_or(ExecutorError::BackendFailure(
                            "shared convolution destination",
                        ))?;
                        dispatch!(
                            self.verification,
                            b,
                            gated_short_convolution,
                            out,
                            input,
                            kernel,
                            &mut history.buffer,
                            spec
                        )
                    }
                    Mode::Complete { segments, ops } => {
                        (ops.convolution)(b, out, input, kernel, segments, spec)
                    }
                }
            })?
        };
        if let Some(saved) = self
            .verification
            .as_mut()
            .and_then(|ops| ops.saved.as_deref_mut())
            && self.rows > 1
            && config.conv_width != Some(1)
        {
            saved[index] = Saved::Conv(projection);
        } else {
            self.scratch.release(projection)?;
        }
        let output = self.project(mixed, extent, layer_role(index, Role::ConvOutProjection))?;
        self.scratch.release(mixed)?;
        Ok(output)
    }

    fn attention(
        &mut self,
        index: usize,
        operand: usize,
        sliding: bool,
        gate: Gate,
        basis: RotaryBasis,
    ) -> Result<usize> {
        let config = self.weights.config();
        let mut spec = GqaSpec::new(
            config.attention_heads,
            config.key_value_heads,
            config.head_dim,
        )?;
        let (theta, dim) = if sliding {
            spec = spec.with_window(
                config
                    .sliding_window
                    .ok_or(ExecutorError::InvalidShape("missing attention window"))?,
            )?;
            (config.sliding_rope_theta, config.sliding_rope_dim)
        } else {
            (config.rope_theta, config.rope_dim)
        };
        let query_shape = shape(self.rows, spec.query_heads().packed_width()?)?;
        let kv_shape = shape(self.rows, spec.key_value_heads().packed_width()?)?;
        let query = self.project(
            operand,
            query_shape,
            layer_role(index, Role::QueryProjection),
        )?;
        let (key, value) = self.project_pair(
            operand,
            kv_shape,
            [
                layer_role(index, Role::KeyProjection),
                layer_role(index, Role::ValueProjection),
            ],
        )?;
        let mut attended = if matches!(self.weights.branches, Branches::Append) {
            let query = self.bias(query, query_shape, index, Role::QueryBias)?;
            let value = self.bias(value, kv_shape, index, Role::ValueBias)?;
            let Mode::Causal { layers, .. } = &mut self.mode else {
                return Err(ExecutorError::Unsupported(
                    "append requires cached attention",
                ));
            };
            let output = append_attention(
                self.backend,
                self.scratch,
                &mut layers[index],
                [query, key, value],
                query_shape,
                spec,
            )?;
            self.scratch.release(query)?;
            self.scratch.release(key)?;
            self.scratch.release(value)?;
            output
        } else {
            self.rotary_attention(
                index,
                [query, key, value],
                query_shape,
                spec,
                (theta, dim, basis),
            )?
        };
        let heads = match gate {
            Gate::None => None,
            Gate::Head => Some(spec.query_heads()),
            Gate::Element => Some(PackedHeadSpec::new(
                u32::try_from(spec.query_heads().packed_width()?)
                    .map_err(|_| ExecutorError::Overflow("element gate width"))?,
                1,
            )?),
        };
        if let Some(heads) = heads {
            attended = self.gate(
                operand,
                attended,
                query_shape,
                layer_role(index, Role::AttentionGate),
                heads,
            )?;
        }
        let extent = shape(self.rows, u64::from(config.hidden_size))?;
        let output = self.project(attended, extent, layer_role(index, Role::OutputProjection))?;
        self.scratch.release(attended)?;
        self.bias(output, extent, index, Role::OutputBias)
    }

    fn rotary_attention(
        &mut self,
        index: usize,
        [query, key, value]: [usize; 3],
        query_shape: Shape,
        spec: GqaSpec,
        (theta, dim, basis): (f32, u32, RotaryBasis),
    ) -> Result<usize> {
        let (rotated_query, rotated_key) =
            self.rotate(index, [query, key], spec, theta, dim, basis)?;
        let projected = [rotated_query, rotated_key, value];
        let attended = match &mut self.mode {
            Mode::BatchedCausal { .. } => self.batched_attention(index, projected, spec)?,
            Mode::Causal { layers, .. } => causal_attention(
                self.backend,
                self.scratch,
                &mut layers[index],
                (&mut self.verification, index),
                projected,
                query_shape,
                spec,
            )?,
            Mode::Complete { segments, ops } => {
                compute(self.backend, self.scratch, query_shape, |b, out, s| {
                    (ops.attention)(
                        b,
                        out,
                        s.buffer(rotated_query)?,
                        s.buffer(rotated_key)?,
                        s.buffer(value)?,
                        segments,
                        spec,
                    )
                })?
            }
        };
        self.scratch.release(rotated_query)?;
        if !self
            .verification
            .as_ref()
            .and_then(|ops| ops.saved.as_deref())
            .is_some_and(|saved| matches!(saved[index], Saved::Sliding(..)))
        {
            self.scratch.release(rotated_key)?;
            self.scratch.release(value)?;
        }
        Ok(attended)
    }

    fn gate(
        &mut self,
        operand: usize,
        input: usize,
        extent: Shape,
        role: ModelWeightRole,
        heads: PackedHeadSpec,
    ) -> Result<usize> {
        let width = u64::from(heads.heads());
        let logits = self.project(operand, shape(extent.dim(0)?, width)?, role)?;
        let gated = compute(self.backend, self.scratch, extent, |b, out, s| {
            dispatch!(
                self.verification,
                b,
                sigmoid_gate_heads,
                out,
                s.buffer(input)?,
                s.buffer(logits)?,
                heads,
            )
        })?;
        self.scratch.release(logits)?;
        self.scratch.release(input)?;
        Ok(gated)
    }

    fn batched_attention(
        &mut self,
        index: usize,
        [query, key, value]: [usize; 3],
        spec: GqaSpec,
    ) -> Result<usize> {
        let q = spec.query_heads().packed_width()?;
        let kv = spec.key_value_heads().packed_width()?;
        self.mix_rows(q, |b, s, state, row, ops| {
            let inputs = [
                batch::slice(b, s, query, row, q)?,
                batch::slice(b, s, key, row, kv)?,
                batch::slice(b, s, value, row, kv)?,
            ];
            let output = causal_attention(
                b,
                s,
                &mut state.layers[index],
                (&mut Some(ops), index),
                inputs,
                shape(1, q)?,
                spec,
            )?;
            for input in inputs {
                s.release(input)?;
            }
            Ok(output)
        })
    }

    fn rotate(
        &mut self,
        index: usize,
        [query, key]: [usize; 2],
        spec: GqaSpec,
        theta: f32,
        dim: u32,
        basis: RotaryBasis,
    ) -> Result<(usize, usize)> {
        let config = self.weights.config();
        let positions = match &self.mode {
            Mode::Causal { positions, .. } | Mode::BatchedCausal { positions, .. } => *positions,
            Mode::Complete { segments, .. } => segments.positions(),
        };
        let rope = RotarySpec::new_partial(spec.query_heads(), theta, dim)?;
        let query_shape = shape(self.rows, spec.query_heads().packed_width()?)?;
        let kv_shape = shape(self.rows, spec.key_value_heads().packed_width()?)?;
        if basis == RotaryBasis::Prefix {
            let mut rotate = |input, extent, role, rotary: RotarySpec| {
                let values = if config.qk_norm {
                    let gain = self.weights.buffer_for(layer_role(index, role))?;
                    let normalized = compute(self.backend, self.scratch, extent, |b, out, s| {
                        b.head_rms_norm(
                            out,
                            s.buffer(input)?,
                            gain,
                            rotary.heads(),
                            config.block_norm_epsilon,
                        )
                    })?;
                    self.scratch.release(input)?;
                    normalized
                } else {
                    input
                };
                let output = compute(self.backend, self.scratch, extent, |b, out, s| {
                    b.prefix_rotary(out, s.buffer(values)?, positions, rotary)
                })?;
                self.scratch.release(values)?;
                Ok::<_, ExecutorError>(output)
            };
            return Ok((
                rotate(query, query_shape, Role::QueryNorm, rope)?,
                rotate(
                    key,
                    kv_shape,
                    Role::KeyNorm,
                    RotarySpec::new_partial(spec.key_value_heads(), theta, dim)?,
                )?,
            ));
        }
        let rotated = compute_pair(
            self.backend,
            self.scratch,
            [query_shape, kv_shape],
            |backend, query_out, key_out, s| {
                if config.qk_norm {
                    dispatch!(
                        self.verification,
                        backend,
                        qk_norm_rope,
                        query_out,
                        key_out,
                        s.buffer(query)?,
                        s.buffer(key)?,
                        self.weights
                            .buffer_for(layer_role(index, Role::QueryNorm))?,
                        self.weights.buffer_for(layer_role(index, Role::KeyNorm))?,
                        positions,
                        rope,
                        spec.key_value_heads(),
                        config.block_norm_epsilon,
                    )
                } else {
                    dispatch!(
                        self.verification,
                        backend,
                        split_half_rotary,
                        query_out,
                        s.buffer(query)?,
                        positions,
                        rope
                    )?;
                    dispatch!(
                        self.verification,
                        backend,
                        split_half_rotary,
                        key_out,
                        s.buffer(key)?,
                        positions,
                        RotarySpec::new_partial(spec.key_value_heads(), theta, dim)?,
                    )
                }
            },
        )?;
        self.scratch.release(query)?;
        self.scratch.release(key)?;
        Ok(rotated)
    }

    fn packed_prefill(
        &mut self,
        operand: usize,
        roles: [ModelWeightRole; 3],
        extent: Shape,
        hidden: Shape,
    ) -> Result<Option<usize>> {
        let [gate, up, down] = roles;
        // Packed tiled fusion avoids computing the activation in every down tile.
        // Short-row kernels instead consume the two projection outputs directly.
        if self.weights.role_quant(gate) == self.weights.role_quant(up)
            && let (
                ResolvedWeight::Packed {
                    codes: gc,
                    scales: gs,
                },
                ResolvedWeight::Packed {
                    codes: uc,
                    scales: us,
                },
                ResolvedWeight::Packed {
                    codes: dc,
                    scales: ds,
                },
            ) = (
                self.weights.resolve(gate)?,
                self.weights.resolve(up)?,
                self.weights.resolve(down)?,
            )
        {
            let lut = self
                .context
                .filter(|ctx| ctx.lut2_mode.get() != SequenceLut2Mode::Off);
            let pair = lut
                .filter(|ctx| ctx.lut2_mode.get() == SequenceLut2Mode::Auto)
                .and_then(|ctx| ctx.lut2_codes.get(&gate).zip(ctx.lut2_codes.get(&up)));
            let activated = compute(self.backend, self.scratch, extent, |b, out, s| match pair {
                Some((g, u)) => b.packed_swiglu_pair_lut2(out, s.buffer(operand)?, g, gs, u, us),
                None => b.packed_swiglu_pair(out, s.buffer(operand)?, gc, gs, uc, us),
            })?;
            let output = compute(self.backend, self.scratch, hidden, |b, out, s| {
                match lut.and_then(|ctx| ctx.lut2_codes.get(&down)) {
                    Some(codes) => b.packed_linear_lut2(out, s.buffer(activated)?, codes, ds),
                    None => b.packed_linear(out, s.buffer(activated)?, dc, ds),
                }
            })?;
            self.scratch.release(activated)?;
            return Ok(Some(output));
        }
        Ok(None)
    }

    fn feed_forward(
        &mut self,
        index: usize,
        operand: usize,
        rows: u64,
        leading: bool,
    ) -> Result<usize> {
        let config = self.weights.config();
        let extent = shape(rows, u64::from(config.effective_intermediate_size))?;
        let hidden = shape(rows, u64::from(config.hidden_size))?;
        if matches!(self.weights.branches, Branches::Append) {
            let up = self.project(operand, extent, layer_role(index, Role::FfnW1))?;
            let up = self.bias(up, extent, index, Role::FfnBias1)?;
            let activated = compute(self.backend, self.scratch, extent, |b, out, s| {
                b.gelu(out, s.buffer(up)?)
            })?;
            self.scratch.release(up)?;
            let down = self.project(activated, hidden, layer_role(index, Role::FfnW2))?;
            self.scratch.release(activated)?;
            return self.bias(down, hidden, index, Role::FfnBias2);
        }
        let [gate, up, down] = if leading {
            [Role::LeadingW1, Role::LeadingW3, Role::LeadingW2]
        } else {
            [Role::FfnW1, Role::FfnW3, Role::FfnW2]
        }
        .map(|role| layer_role(index, role));
        // Use the actual FFN extent: scores-only passes can prune the last
        // layer to one row. The tiled helper doesn't implement verification.
        let short = matches!(rows, 32 | 64)
            && !leading
            && self.verification.is_none()
            && matches!(self.mode, Mode::Causal { .. })
            && self.context.is_some_and(|ctx| ctx.short_int8_ffn);
        if (rows >= PACKED_PREFILL_ROWS || short)
            && let Some(out) = self.packed_prefill(operand, [gate, up, down], extent, hidden)?
        {
            return Ok(out);
        }
        let (gate, up) = self.project_pair(operand, extent, [gate, up])?;
        let [gate_bias, up_bias, down_bias] = if leading {
            [Role::LeadingBias1, Role::LeadingBias3, Role::LeadingBias2]
        } else {
            [Role::FfnBias1, Role::FfnBias3, Role::FfnBias2]
        };
        let gate = self.bias(gate, extent, index, gate_bias)?;
        let up = self.bias(up, extent, index, up_bias)?;
        let output = match self.weights.resolve(down)? {
            ResolvedWeight::Packed { codes, scales } => {
                compute(self.backend, self.scratch, hidden, |b, out, s| {
                    dispatch!(
                        self.verification,
                        b,
                        packed_swiglu_linear,
                        out,
                        s.buffer(gate)?,
                        s.buffer(up)?,
                        codes,
                        scales
                    )
                })?
            }
            ResolvedWeight::Dense(weight) => {
                let activated = compute(self.backend, self.scratch, extent, |b, out, s| {
                    dispatch!(
                        self.verification,
                        b,
                        swiglu,
                        out,
                        s.buffer(gate)?,
                        s.buffer(up)?
                    )
                })?;
                let output = compute(self.backend, self.scratch, hidden, |b, out, s| {
                    dispatch!(
                        self.verification,
                        b,
                        linear,
                        out,
                        s.buffer(activated)?,
                        weight
                    )
                })?;
                self.scratch.release(activated)?;
                output
            }
        };
        self.scratch.release(gate)?;
        self.scratch.release(up)?;
        self.bias(output, hidden, index, down_bias)
    }
}

fn linear<B: InferenceOps>(
    backend: &B,
    output: &mut B::Buffer,
    input: &B::Buffer,
    weight: &ResolvedWeight<'_, B::Buffer>,
    verification: &mut Option<DecodeOps<'_, B>>,
) -> Result<()> {
    match weight {
        ResolvedWeight::Dense(weight) => {
            dispatch!(verification, backend, linear, output, input, weight)
        }
        ResolvedWeight::Packed { codes, scales } => {
            dispatch!(
                verification,
                backend,
                packed_linear,
                output,
                input,
                codes,
                scales
            )
        }
    }
}

// Vocabulary storage must not change which activation arithmetic is used.
// Only internal projections opt into activation quantization.
pub(super) fn head_linear<B: InferenceOps>(
    backend: &B,
    output: &mut B::Buffer,
    input: &B::Buffer,
    weight: &ResolvedWeight<'_, B::Buffer>,
    verification: &mut Option<DecodeOps<'_, B>>,
) -> Result<()> {
    match weight {
        ResolvedWeight::Dense(weight) => {
            dispatch!(verification, backend, linear, output, input, weight)
        }
        ResolvedWeight::Packed { codes, scales } => {
            dispatch!(
                verification,
                backend,
                packed_head_linear,
                output,
                input,
                codes,
                scales
            )
        }
    }
}

fn last_row<B: InferenceOps>(
    backend: &mut B,
    scratch: &mut Scratch<B::Buffer>,
    input: usize,
    rows: u64,
    width: u64,
) -> Result<usize> {
    let last = compute(backend, scratch, shape(1, width)?, |b, out, s| {
        b.copy_rect_2d(
            out,
            s.buffer(input)?,
            RectCopy2d::new(rows - 1, 0, 0, 0, 1, width),
        )
    })?;
    scratch.release(input)?;
    Ok(last)
}

pub(super) fn score<B: InferenceOps>(
    context: &ModelContext<B>,
    backend: &mut B,
    state: &mut PrefixStorage<B>,
    scratch: &mut Scratch<B::Buffer>,
    normalized: usize,
    rows: u64,
) -> Result<()> {
    let last = if rows > 1 {
        // The full normalized slot remains live for its own requested readback.
        let hidden = u64::from(context.config().hidden_size);
        compute(backend, scratch, shape(1, hidden)?, |b, out, s| {
            b.copy_rect_2d(
                out,
                s.buffer(normalized)?,
                RectCopy2d::new(rows - 1, 0, 0, 0, 1, hidden),
            )
        })?
    } else {
        normalized
    };
    let role = context.weights.output_role();
    let logits = state
        .next_logits
        .logits_mut(backend, u64::from(context.weights.output_width()))?;
    let input = scratch.buffer(last)?;
    if let Some(head) = context.weights.prepared_head(backend, role)? {
        backend.bitplane_linear(&mut logits.buffer, input, head)?;
    } else {
        head_linear(
            backend,
            &mut logits.buffer,
            input,
            &context.weights.resolve(role)?,
            &mut None,
        )?;
    }
    if rows > 1 {
        scratch.release(last)?;
    }
    Ok(())
}

pub(super) fn append_tokens<B: InferenceOps>(
    context: &ModelContext<B>,
    backend: &mut B,
    CausalState {
        state,
        prior,
        fault,
    }: CausalState<'_, B>,
    tokens: &[TokenId],
    ids: TokenIds<'_, B>,
    output: TokenOutput,
    scratch: &mut Scratch<B::Buffer>,
) -> Result<()> {
    let rows = tokens.len() as u64;
    let base = state.length;
    let length = context.checked_length(base, rows)?;
    if !scratch.discard_cache {
        state.reserve_tokens(tokens.len())?;
    }
    let positions = positions(context.config(), base, rows)?;
    let normalized = Recorder::causal(
        context,
        backend,
        scratch,
        CausalState {
            state,
            prior,
            fault,
        },
        &positions,
        rows,
    )
    .advance(&mut None, Input::Tokens(ids), false, usize::MAX)?
    .ok_or(ExecutorError::BackendFailure("incomplete token pass"))?;
    let projected = match output {
        TokenOutput::Cache => false,
        TokenOutput::Greedy if context.weights.has_prepared_head() => {
            state.next_logits.defer(
                backend,
                scratch.buffer(normalized)?,
                u64::from(context.config().hidden_size),
            )?;
            // Charge the projection when selection actually records it.
            false
        }
        TokenOutput::Greedy | TokenOutput::Scores => {
            score(context, backend, state, scratch, normalized, 1)?;
            true
        }
    };
    scratch.release(normalized)?;
    finish_append(
        context,
        state,
        tokens,
        length,
        projected,
        scratch.discard_cache,
    )
}

pub(super) fn finish_append<B: InferenceOps>(
    context: &ModelContext<B>,
    state: &mut PrefixStorage<B>,
    tokens: &[TokenId],
    length: u64,
    produce_logits: bool,
    discard_cache: bool,
) -> Result<()> {
    let base = state.length;
    let rows = tokens.len() as u64;
    if !discard_cache {
        state.tokens_mut()?.extend_from_slice(tokens);
        state.length = length;
    }
    let mut work = context.work.get();
    work.record(
        &context.weights,
        rows,
        Pass::Causal {
            base,
            source_rows: state.source_length()?,
            all_rows: false,
            scores: produce_logits.then(|| context.weights.output_width()),
        },
    );
    context.work.set(work);
    Ok(())
}

/// The single sampled f32 is both the finiteness check and a device gather ID.
pub(super) fn sample_epilogue<B: InferenceOps>(
    backend: &mut B,
    state: &mut PrefixStorage<B>,
    mask: Option<&[u64]>,
) -> Result<()> {
    if state.sampled.is_none() {
        state.sampled = Some(overwrite_cache(backend, Shape::new(&[1])?)?);
    }
    let (Some(logits), Some(sampled)) = (state.next_logits.as_ref(), state.sampled.as_mut()) else {
        return Err(ExecutorError::BackendFailure(
            "token pass produced no logits boundary",
        ));
    };
    match mask {
        Some(mask) => backend.argmax_masked(&mut sampled.buffer, &logits.buffer, mask)?,
        None => backend.argmax(&mut sampled.buffer, &logits.buffer)?,
    }
    state.sampled_id = None;
    Ok(())
}
