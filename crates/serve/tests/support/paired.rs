//! The same two full-attention layers and independent head exercise both hosts.

use super::bundle::{Bundle, VOCAB, WIDTH};
use serde_json::json;

pub const PROMPT: [u32; 5] = [1, 5, 2, 9, 4];
pub const LONG_CONTEXT: u64 = 32_768;

pub fn fixture() -> Bundle {
    let mut bundle = Bundle::new(false, true);
    bundle.config["max_position_embeddings"] = json!(LONG_CONTEXT);
    bundle.config["tie_word_embeddings"] = json!(false);
    bundle.config["num_hidden_layers"] = json!(2);
    bundle.config["layer_types"] = json!(["full_attention", "full_attention"]);
    bundle.feed_forward("", 1, WIDTH);
    bundle.attention("", 1);
    bundle.tensor("lm_head.weight", &[VOCAB, WIDTH]);
    bundle
}

pub fn compare(actual: &[f32], expected: &[f32]) {
    let best = |row: &[f32]| (1..VOCAB).fold(0, |i, j| if row[i] >= row[j] { i } else { j });
    assert_eq!(actual.len(), VOCAB);
    assert_eq!(expected.len(), VOCAB);
    assert!(expected.iter().any(|&x| (x - expected[0]).abs() > 1e-5));
    assert_eq!(best(actual), best(expected));
    for (&a, &b) in actual.iter().zip(expected) {
        assert!((a - b).abs() <= 2e-5 + 2e-5 * b.abs(), "{a} vs {b}");
    }
}
