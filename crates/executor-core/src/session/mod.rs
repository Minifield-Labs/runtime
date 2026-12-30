//! Resident models and independent, cooperative inference sessions.
//!
//! Supply one backend handle per device lane. Loading a bundle publishes its complete graph
//! after upload; opening a session shares those weights, not another session's mutable cursor.

use crate::{
    EncoderInput, LoaderLimits, PointerOutput, SequenceExecutionOptions, StorageDType, WeightFormat,
};

pub(crate) mod checkpoint;
#[cfg(test)]
mod fixtures;
mod load;
pub(crate) mod media;
mod resident;
pub(crate) mod schema;
mod shared_prefix;
mod state;
mod step;
#[cfg(test)]
mod tests;

pub use crate::codec::Sampling;
pub use crate::sequence::executor::MAX_DECODE_BATCH;
pub use crate::sequence::stage::placement::{PlacementPolicy, StageBudget, StagePlan, StageReport};
pub use load::{BundleLoadTask, PlacedLoadTask, PlacedSource};
pub use resident::ResidentModel;
pub use state::Session;

use resident::{Graph, Views};

#[cfg(test)]
pub(crate) fn synthesis_fixture()
-> std::rc::Rc<crate::codec::synthesis::Synthesis<minifield_backend_cpu::CpuBackend>> {
    let model = fixtures::load(fixtures::Fixture::text().synthesis().source())
        .unwrap_or_else(|error| panic!("loading synthesis fixture: {error:?}"));
    model
        .graph
        .synthesis
        .clone()
        .unwrap_or_else(|| panic!("missing synthesis component"))
}

/// Owned assets. The task releases source storage on cancellation or completion.
pub enum BundleSource {
    Safetensors {
        config: Vec<u8>,
        weights: Vec<u8>,
    },
    Gguf {
        bytes: Vec<u8>,
        repack_int8: bool,
    },
    /// Primary sequence and explicitly supplied media container, optionally
    /// completed by a bounded JSON declaration for missing media fields.
    GgufPair {
        bytes: Vec<u8>,
        companion: Vec<u8>,
        config: Option<Vec<u8>>,
        repack_int8: bool,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BundleOptions {
    pub loader: LoaderLimits,
    /// Host ceiling for the logical cursor, intersected with declared model positions.
    pub max_tokens: u64,
    /// Supplied by the host for identity reporting; use zeroes without a tokenizer.
    pub tokenizer_hash: [u8; 32],
    pub execution: SequenceExecutionOptions,
}

/// Whole-bundle evidence, including auxiliary towers. A tied table contributes only once.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BundleInventory {
    /// Logical, unpacked trainable scalars. Scale streams and runtime repacks are excluded.
    pub parameter_count: u64,
    /// Unique admitted floating representations, including those of packed scales.
    pub formats: Vec<StorageDType>,
    /// Actual matrix schemes, not the outer container or its mixed-format marker.
    pub packed: Vec<WeightFormat>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelCapabilities {
    pub inputs: Vec<&'static str>,
    pub outputs: Vec<&'static str>,
    pub max_tokens: u64,
    pub sample_rate: Option<u32>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SessionLimits {
    pub max_tokens: u64,
}

/// Whether stepped token prefills may reuse another open's committed results.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PrefixSharing {
    /// Always compute independent requests, even on equal inputs.
    #[default]
    Isolated,
    /// Share exact token-prefill matches within one resident model and limit.
    /// Use only across trusted clients: timing and allocation changes reveal hits.
    Resident,
}

pub type SnapshotId = u64;

/// Rows are time-major. Pointer input is a single complete, segmented request.
#[derive(Clone, Debug, PartialEq)]
pub enum InputChunk {
    Tokens(Vec<u32>),
    /// Feed every token, retaining the post-feed rows at strictly increasing
    /// zero-based indices within this input for the next conditioned PCM request.
    ConditionedTokens {
        tokens: Vec<u32>,
        indices: Vec<u32>,
    },
    Embeddings(Vec<Vec<f32>>),
    Mel(Vec<Vec<f32>>),
    /// One visibility block. Trim counts refer to rows after the temporal stem.
    MelBlock {
        frames: Vec<Vec<f32>>,
        trim_left: u64,
        trim_right: u64,
        /// First retained encoder row, independent of the root cursor.
        position: u64,
        /// Start fresh encoder history at position zero without resetting the root.
        reset: bool,
    },
    Codes(Vec<Vec<u32>>),
    Pointer(EncoderInput),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OutputKind {
    Tokens,
    Logits,
    Classes,
    Pointers,
    Codes,
    Pcm,
    /// Consume the queued rows in one advancing transaction. Supply a draw limit
    /// and the same seed throughout the turn, leaving other sampling fields at
    /// their defaults. Use zero minimum on the first or final call, otherwise
    /// the draw limit. A zero limit only drains an active turn with no new rows.
    ConditionedPcm {
        min_steps: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GenerateParams {
    pub output: OutputKind,
    pub max_steps: Option<u64>,
    pub sampling: Sampling,
    /// Commit the selected token or feedback after each advancing prediction.
    pub advance: bool,
    /// Emit the remaining waveform overlap and end this decoder stream.
    pub finish: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SessionStep {
    Prefilled,
    Generated {
        chunk: Option<OutputChunk>,
        done: bool,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum OutputChunk {
    Token(u32),
    Logits(Vec<f32>),
    Classes(Vec<f32>),
    Pointers(PointerOutput),
    Codes(Vec<u32>),
    Pcm { pcm: Vec<i16>, sample_rate: u32 },
}
