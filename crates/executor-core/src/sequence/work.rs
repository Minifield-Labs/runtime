//! Content-free work accounting for recorded sequence passes.

use super::{
    FeedForward, Gate, Mixer, SequenceModelConfig,
    weights::{Branches, ModelTypedWeights},
};
use minifield_engine_api::{DeltaSpec, EncoderSegments};

/// Dense-equivalent matrix, attention and convolution work. A multiply-add counts
/// as two FLOPs. Excludes normalization, elementwise ops, decoding and transfers.
pub const FLOPS_ESTIMATOR_VERSION: &str = "sequence-dense-equivalent/1";

/// Monotone counters shared by all views of a loaded component. Count recording,
/// not publication: later device failures can make an inference estimate partial.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct InferenceWork {
    pub forward_passes: u64,
    pub token_positions_processed: u64,
    pub estimated_flops: u128,
}

#[derive(Clone, Copy)]
pub(super) enum Pass<'a> {
    Verification {
        base: u64,
    },
    Causal {
        base: u64,
        source_rows: u64,
        all_rows: bool,
        scores: Option<u32>,
    },
    Complete {
        segments: &'a EncoderSegments,
        pointer: Option<(u64, u32)>,
    },
}

// Sum min(base+i, window) over i in 1..=rows, using a ramp and a plateau.
fn causal_pairs(base: u64, rows: u64, window: u64) -> u128 {
    let ramp = u128::from(rows.min(window.saturating_sub(base)));
    ramp * u128::from(base) + ramp * (ramp + 1) / 2 + (u128::from(rows) - ramp) * u128::from(window)
}

fn segment_pairs(segments: &EncoderSegments, window: u64) -> (u128, u128) {
    let mut full = 0;
    let mut sliding = 0;
    for run in segments
        .ids()
        .chunk_by(|a, b| a == b)
        .filter(|run| run[0] != 0)
    {
        let n = run.len() as u128;
        let distance = (n - 1).min(u128::from(window.saturating_sub(1)));
        full += n * n;
        // Diagonal plus two triangles of nonzero width, clipped at W-1.
        sliding += n + distance * (n - 1) + distance * (n - distance);
    }
    (full, sliding)
}

fn delta_work(spec: DeltaSpec, hidden: u128, rows: u128) -> u128 {
    let channels = u128::from(spec.channels());
    let heads = u128::from(spec.value().heads());
    let values = heads * u128::from(spec.value().head_dim());
    // Packed input, gate, step, mix and output projections.
    let projections = 2 * hidden * (channels + 2 * values + 2 * heads);
    let filter = 2 * channels * u128::from(spec.taps());
    // Two matrix-vector products and one rank-one update per value head.
    let recurrence = 6 * values * u128::from(spec.key().head_dim());
    (projections + filter + recurrence).saturating_mul(rows)
}

fn branch_work<T>(weights: &ModelTypedWeights<T>, count: u128, pass: Pass<'_>) -> u128 {
    let config = weights.config();
    let hidden = u128::from(config.hidden_size);
    let intermediate = u128::from(config.effective_intermediate_size);
    let query = u128::from(config.attention_heads) * u128::from(config.head_dim);
    let mut bridge = 0_u128;
    // Count the extra MLP and both pointwise projections on complete
    // segments. For cross attention the bridge and source K/V run only once.
    let extra = match (weights.branches, pass) {
        (Branches::Expanded { width, .. }, Pass::Complete { .. }) => (6 * (intermediate + hidden)
            + 2 * u128::from(width))
        .saturating_mul(hidden)
        .saturating_mul(count),
        (
            Branches::Cross {
                source_width,
                kv_heads,
            },
            Pass::Causal {
                base, source_rows, ..
            },
        ) => {
            let source = u128::from(source_rows);
            let mut layer = (4 * query)
                .saturating_mul(count)
                .saturating_mul(hidden + source);
            if base == 0 {
                bridge = (2 * u128::from(source_width) * hidden).saturating_mul(source);
                let width = u128::from(kv_heads) * u128::from(config.head_dim);
                layer = layer.saturating_add((4 * width * hidden).saturating_mul(source));
            }
            layer
        }
        _ => 0,
    };
    bridge.saturating_add(extra.saturating_mul(config.layers.len() as u128))
}

impl InferenceWork {
    /// Difference from an earlier snapshot of this same executor.
    #[must_use]
    pub fn since(self, earlier: Self) -> Self {
        Self {
            forward_passes: self.forward_passes.saturating_sub(earlier.forward_passes),
            token_positions_processed: self
                .token_positions_processed
                .saturating_sub(earlier.token_positions_processed),
            estimated_flops: self.estimated_flops.saturating_sub(earlier.estimated_flops),
        }
    }

    // Reprojecting a retained hidden row runs no backbone and consumes no tokens.
    pub(super) fn record_vocabulary_projection(&mut self, config: &SequenceModelConfig) {
        let flops = 2 * u128::from(config.hidden_size) * u128::from(config.vocab_size);
        self.estimated_flops = self.estimated_flops.saturating_add(flops);
    }

    pub(super) fn record<T>(&mut self, weights: &ModelTypedWeights<T>, rows: u64, pass: Pass<'_>) {
        let config = weights.config();
        let count = u128::from(rows);
        let hidden = u128::from(config.hidden_size);
        let heads = u128::from(config.attention_heads);
        let query = heads * u128::from(config.head_dim);
        let kv = u128::from(config.key_value_heads) * u128::from(config.head_dim);
        let intermediate = u128::from(config.effective_intermediate_size);
        let window = u64::from(config.sliding_window.unwrap_or_default());
        let append = weights.branches == Branches::Append;
        let ((full, sliding), last_rows, mut flops) = match pass {
            Pass::Verification { base } => (
                (
                    causal_pairs(base, rows, u64::MAX),
                    causal_pairs(base, rows, window),
                ),
                count,
                2 * hidden * count * u128::from(config.vocab_size),
            ),
            Pass::Causal { base, .. } if append => {
                let pairs = count.saturating_mul(u128::from(base) + count);
                ((pairs, 0), count, 0)
            }
            Pass::Causal {
                base,
                all_rows,
                scores,
                ..
            } => (
                (
                    causal_pairs(base, rows, u64::MAX),
                    causal_pairs(base, rows, window),
                ),
                if all_rows { count } else { 1 },
                2 * hidden * u128::from(scores.unwrap_or_default()),
            ),
            Pass::Complete { segments, pointer } => (
                segment_pairs(segments, window),
                count,
                pointer.map_or(0, |(questions, width)| {
                    let queries = u128::from(questions);
                    let projections = (queries + count).saturating_mul(hidden);
                    projections
                        .saturating_add(queries * count)
                        .saturating_mul(4 * u128::from(width))
                }),
            ),
        };
        flops = flops.saturating_add(branch_work(weights, count, pass));
        // Two dense projections for GELU, three for the gated FFN.
        let dense_per_row = (if append { 4 } else { 6 }) * hidden * intermediate;
        for (index, block) in config.blocks().enumerate() {
            let mixing = match block.mixer {
                Mixer::ShortConv => {
                    let taps = u128::from(config.conv_width.unwrap_or_default());
                    (8 * hidden + 2 * taps)
                        .saturating_mul(hidden)
                        .saturating_mul(count)
                }
                Mixer::GatedDelta(spec) => delta_work(spec, hidden, count),
                Mixer::Full { gate, .. } | Mixer::Sliding { gate, .. } => {
                    let pairs = if matches!(block.mixer, Mixer::Full { .. }) {
                        full
                    } else {
                        sliding
                    };
                    let gate_width = match gate {
                        Gate::None => 0,
                        Gate::Head => heads,
                        Gate::Element => query,
                    };
                    (4 * (query + kv) + 2 * gate_width)
                        .saturating_mul(hidden)
                        .saturating_mul(count)
                        .saturating_add((4 * query).saturating_mul(pairs))
                }
            };
            let ffn = match block.ffn {
                FeedForward::Dense => {
                    let rows = if index + 1 == config.layers.len() {
                        last_rows
                    } else {
                        count
                    };
                    dense_per_row.saturating_mul(rows)
                }
                FeedForward::RoutedShared(spec) => {
                    // Even the final block routes every row to detect numerical faults.
                    let selected = u128::from(spec.selected()) * u128::from(spec.width());
                    let controls = u128::from(spec.experts()) + 1;
                    (2 * hidden * (controls + 3 * (intermediate + selected))).saturating_mul(count)
                }
            };
            flops = flops.saturating_add(mixing).saturating_add(ffn);
        }
        // A continuation adds its local layer and head work to the same pass.
        if weights.stage_start() == 0 {
            self.forward_passes = self.forward_passes.saturating_add(1);
            self.token_positions_processed = self.token_positions_processed.saturating_add(rows);
        }
        self.estimated_flops = self.estimated_flops.saturating_add(flops);
    }
}
