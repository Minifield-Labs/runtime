//! A paired-capable causal root with both native media endpoints.

#[path = "../../../executor-core/src/session/fixtures/synthesis.rs"]
mod synthesis;

use super::bundle::{Bundle, VOCAB, WIDTH};
use serde_json::json;
use synthesis::Fixture;

pub fn fixture() -> Bundle {
    let mut root = Bundle::new(false, true);
    root.config["tie_word_embeddings"] = json!(false);
    root.config["num_hidden_layers"] = json!(2);
    root.config["layer_types"] = json!(["full_attention", "full_attention"]);
    root.feed_forward("", 1, WIDTH);
    root.attention("", 1);
    root.tensor("lm_head.weight", &[VOCAB, WIDTH]);

    let Bundle { config, tensors } = root;
    let endpoints = Fixture { config, tensors }.streamed_to(WIDTH).synthesis();
    Bundle {
        config: endpoints.config,
        tensors: endpoints.tensors,
    }
}
