#![forbid(unsafe_code)]
#![allow(clippy::missing_errors_doc)]
//! Browser demo harness for cooperative WebGPU inference.
//!
//! The host page fetches the bundle bytes and hands them to [`load`]; the
//! executor, tokenizer, and generation loop all live here in Rust. Every
//! completion is pumped cooperatively: when a poll is pending we yield one
//! macrotask so the browser can resolve WebGPU device-timeline promises.

use minifield_backend_wgpu::WgpuBackend;
use minifield_executor_core::{SequencePrefix, session::Session};
use minifield_text_tokenizer::Tokenizer;
use wasm_bindgen::prelude::wasm_bindgen;

mod classifier;
mod constrained;
mod generation;
mod interop;
mod loading;
mod pointer;
mod telemetry;
pub use telemetry::{configure_telemetry, flush_telemetry};

pub use loading::{load, load_classifier};
pub use pointer::{WebPointerEncoder, WebTokenizer, load_pointer_encoder, load_tokenizer};

const MAX_LOGICAL_TOKENS: usize = 512;

/// Loaded session plus tokenizer, ready for repeated `generate` calls.
#[wasm_bindgen]
pub struct WebDemo {
    telemetry: telemetry::BrowserTelemetry,
    session: Session<WgpuBackend>,
    tokenizer: Tokenizer,
    /// Prefilled KV snapshot for the tool-call prompt's fixed system block,
    /// keyed by the exact system text. `generate_json` appends the short
    /// per-call tail onto this instead of re-prefilling the tool list.
    tool_prefix: Option<(String, SequencePrefix<WgpuBackend>)>,
}

/// Independent classifier; prompts already contain their exact chat template.
#[wasm_bindgen]
pub struct WebClassifier {
    telemetry: telemetry::BrowserTelemetry,
    classes: u32,
    session: Session<WgpuBackend>,
    tokenizer: Tokenizer,
}
