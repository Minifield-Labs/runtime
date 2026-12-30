//! Sparse, exactly packable inventory shared by stepped and explicit-view tests.
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub(super) const H: usize = 128;
pub(super) type Tensors = BTreeMap<String, (Vec<usize>, Vec<f32>)>;

fn matrix(rows: usize, cols: usize, values: &[(usize, usize, f32)]) -> (Vec<usize>, Vec<f32>) {
    let mut data = vec![0.; rows * cols];
    for &(row, col, value) in values {
        data[row * cols + col] = value;
    }
    (vec![rows, cols], data)
}

fn projection(rows: usize, cols: usize, shift: usize) -> (Vec<usize>, Vec<f32>) {
    let mut data = vec![0.; rows * cols];
    let active = if cols == H { 6 } else { cols };
    for (i, row) in data.chunks_exact_mut(cols).take(12).enumerate() {
        row[(i + shift) % active] = [0.125, -0.25, 0.1875][(i + i / 6) % 3];
    }
    (vec![rows, cols], data)
}

pub(super) fn fixture() -> (Value, Tensors) {
    let config = json!({
        "hidden_size": H, "intermediate_size": 3, "block_auto_adjust_ff_dim": false,
        "num_hidden_layers": 2, "layer_types": ["gated_delta", "full_attention"],
        "gated_delta": {"key_heads":1, "key_dim":2, "value_heads":2, "value_dim":3,
                        "kernel_size":3, "l2_epsilon":0.003},
        "attention_output": {"gate":"element", "rotary_basis":"prefix"},
        "feed_forward": {"kind":"routed_shared", "experts":3, "selected":2, "expert_width":H},
        "num_attention_heads":2, "num_key_value_heads":1, "head_dim":6,
        "rope_dim":4, "rope_theta":16., "qk_norm":true, "dtype":"float32",
        "norm_eps":0.00001, "block_norm_eps":0.02, "vocab_size":4,
        "tie_word_embeddings":false, "max_position_embeddings":64
    });
    let mut tensors = Tensors::new();
    let mut put = |role: &str, tensor| {
        assert!(tensors.insert(format!("{role}.weight"), tensor).is_none());
    };
    let mut table = vec![0.; 4 * H];
    for (row, values) in table.chunks_exact_mut(H).zip([
        [1., -0.25, 0.5, -0.75, 0.25, 0.5],
        [-0.75, 0.5, 1., 0.25, -0.5, 0.75],
        [0.5, 1., -0.75, -0.5, 0.5, -0.25],
    ]) {
        row[..6].copy_from_slice(&values);
    }
    table[4 * H - 1] = 1.;
    put("model.embed_tokens", (vec![4, H], table));
    put("model.embedding_norm", (vec![H], vec![0.75; H]));
    put("lm_head", projection(4, H, 1));
    for layer in 0..2 {
        let mut add = |name: &str, t| put(&format!("model.layers.{layer}.{name}"), t);
        add("operator_norm", (vec![H], vec![1.; H]));
        add("ffn_norm", (vec![H], vec![1.25; H]));
        add(
            "feed_forward.router",
            matrix(3, H, &[(0, 0, 0.25), (2, 0, -0.25)]),
        );
        add("feed_forward.shared_gate", matrix(1, H, &[(0, 0, 0.5)]));
        add("feed_forward.w1", projection(3, H, 1));
        add("feed_forward.w3", projection(3, H, 2));
        add("feed_forward.w2", projection(H, 3, 0));
        // Three distinct paths, including the last row in the expansion banks.
        for (name, entries) in [
            (
                "w1",
                [(0, 1, 0.25), (H + 1, 2, -0.25), (3 * H - 1, 3, 0.25)],
            ),
            (
                "w3",
                [(0, 0, -0.25), (H + 1, 1, 0.25), (3 * H - 1, 0, 0.25)],
            ),
            (
                "w2",
                [(1, 0, 0.25), (H + 2, 1, 0.25), (2 * H + 3, H - 1, -0.25)],
            ),
        ] {
            add(
                &format!("feed_forward.experts.{name}"),
                matrix(3 * H, H, &entries),
            );
        }
    }
    let mut delta = |name: &str, t| put(&format!("model.layers.0.delta.{name}"), t);
    delta("qkv", projection(10, H, 0));
    delta("gate", projection(6, H, 1));
    delta("step", projection(2, H, 2));
    delta("mix", projection(2, H, 3));
    delta("out", projection(H, 6, 1));
    delta("conv", (vec![10, 1, 3], [0.25, -0.5, 1.].repeat(10)));
    delta("norm", (vec![3], vec![0.75, 1., 1.25]));
    delta("log_rate", (vec![2], vec![-0.5, 0.25]));
    delta("step_bias", (vec![2], vec![0.5, -0.25]));
    let mut attn = |name: &str, t| put(&format!("model.layers.1.self_attn.{name}"), t);
    attn("q_proj", projection(12, H, 1));
    attn("k_proj", projection(6, H, 2));
    attn("v_proj", projection(6, H, 3));
    attn("gate_proj", projection(12, H, 4));
    attn("out_proj", projection(H, 12, 0));
    attn("q_layernorm", (vec![6], vec![1.; 6]));
    attn("k_layernorm", (vec![6], vec![0.75; 6]));
    (config, tensors)
}
