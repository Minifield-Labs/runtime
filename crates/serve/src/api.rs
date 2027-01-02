//! Owned messages only: sockets stay with the host, backend handles with their lane.

use std::{
    collections::BTreeMap,
    io,
    os::unix::net::UnixStream,
    path::PathBuf,
    sync::{Arc, mpsc::SyncSender},
};

use minifield_executor_core::session::{GenerateParams, InputChunk, PrefixSharing, SessionStep};

use crate::wire::{Adapter, Device, Fault, Frame, LoadSource, ModelPlacement, Rejection, Request};

pub(crate) const WRITER_CAPACITY: usize = 16;

// Operator-only replay policy. It never appears in a request or reply.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PairRoute {
    pub max_tokens: u64,
    pub cut: Option<usize>,
}

#[derive(Debug)]
pub(crate) struct Config {
    pub socket: PathBuf,
    pub kernel_cache: Arc<minifield_engine_api::KernelCacheConfig>,
    pub limits: BTreeMap<Device, u64>,
    pub cuda_pair: Option<[Device; 2]>,
    pub pair_route: Option<PairRoute>,
    pub max_sessions: usize,
    pub max_sessions_per_model: usize,
    pub prefix_sharing: PrefixSharing,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct Key {
    pub client: u64,
    pub request: u64,
}

#[derive(Debug)]
pub(crate) struct Work {
    pub key: Key,
    pub session: u64,
    pub action: Action,
}

#[derive(Debug)]
pub(crate) struct DecodeTurn {
    pub key: Key,
    pub session: u64,
    pub start: Option<GenerateParams>,
}

#[derive(Debug)]
pub(crate) struct DecodeReply {
    pub key: Key,
    pub session: u64,
    pub result: Result<Outcome, Fault>,
    // Only unfinished rows still attached to the same shared operation.
    pub joined: bool,
}

#[derive(Debug)]
pub(crate) enum Action {
    Load {
        model_id: String,
        source: LoadSource,
        route: Option<PairRoute>,
    },
    Unload(String),
    Open {
        model_id: String,
        max_tokens: u64,
        sharing: PrefixSharing,
    },
    Fork {
        source: u64,
        snapshot: Option<u64>,
    },
    Prefill(InputChunk),
    Generate(GenerateParams),
    Decode(Vec<DecodeTurn>),
    Poll,
    Retire,
    Snapshot,
    Restore(u64),
    Cancel,
    Close,
}

#[derive(Debug)]
pub(crate) enum Outcome {
    Loaded {
        inputs: Vec<&'static str>,
        outputs: Vec<&'static str>,
        max_tokens: u64,
        sample_rate: Option<u32>,
        resident_bytes: u64,
        placement: Option<Box<ModelPlacement>>,
    },
    // A bounded quantum ended, but its continuation can run immediately.
    Yielded,
    // The backend may still be waiting for an asynchronous completion.
    Pending,
    // Another paired operation owns the allowance for both devices.
    WaitingForStage,
    // The next quantum can start an independent root append.
    Backbone,
    Decode(Vec<DecodeReply>),
    Step(SessionStep),
    Snapshot(u64),
    Ack,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct Stats {
    pub resident_bytes: u64,
    pub peak_bytes: u64,
    pub report: minifield_engine_api::ResourceReport,
    pub dispatches: Option<u64>,
    pub adapter: Option<Adapter>,
}

#[derive(Debug)]
pub(crate) struct PairStats {
    pub continuation: Stats,
    pub reserved: bool,
    // Abandoned work still needs a retirement poll even if the lane goes idle.
    pub retire: bool,
}

#[derive(Debug)]
pub(crate) struct Reply {
    pub device: Device,
    pub key: Key,
    pub result: Result<Outcome, Fault>,
    pub stats: Stats,
    pub pair: Option<Box<PairStats>>,
}

pub(crate) enum Event {
    Connected {
        client: u64,
        writer: SyncSender<Frame>,
        stream: UnixStream,
    },
    Request {
        client: u64,
        request: Request,
    },
    Rejected {
        client: u64,
        rejection: Rejection,
    },
    // Slot return only. The transport retires the ID on the terminal write,
    // so it may already have been reused when the coordinator gets this.
    Written {
        client: u64,
    },
    Disconnected {
        client: u64,
    },
    Completed(Reply),
    LaneFailed(Device),
    ListenerFailed(io::Error),
    Shutdown,
}
