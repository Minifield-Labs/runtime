use super::{BundleSource, Fixture, LoaderLimits, Result, json};
use crate::{loaders::safetensors, session::schema::BundlePlan};

impl Fixture {
    pub(in crate::session) fn plan(self, limits: LoaderLimits) -> Result<BundlePlan> {
        let BundleSource::Safetensors { config, weights } = self.source() else {
            unreachable!()
        };
        let stored = safetensors::inspect(config.len(), &weights, limits)?;
        BundlePlan::safetensors(
            &config,
            &stored.header.parsed,
            stored.format,
            stored.quantization,
            limits,
        )
    }

    pub fn synthesis(mut self) -> Self {
        let root = self.tensors["model.embed_tokens.weight"].0[1];
        self.config["causal_synthesis"] = json!({
            "conditioning":{
                "input_width":root, "intermediate_size":5, "text_vocab_size":5,
                "audio_bos_token_id":3, "text_eos_token_id":4,
                "activation":"relu", "l2_epsilon":0.0002
            },
            "sequence":{
                "hidden_size":6, "intermediate_size":9, "block_auto_adjust_ff_dim":false,
                "num_hidden_layers":1, "layer_types":["full_attention"],
                "num_attention_heads":1, "num_key_value_heads":1, "head_dim":6,
                "rope_dim":6, "rope_theta":512, "qk_norm":false,
                "norm_style":"pre_norm", "norm_eps":0.002, "block_norm_eps":0.003,
                "dtype":"float32", "vocab_size":8, "tie_word_embeddings":false,
                "max_position_embeddings":96
            },
            "sampling":{
                "eos_token_id":7, "eos_allowed":"first_or_final", "discard_last_draw":true,
                "max_draws":5, "temperature":0.9, "repetition_window":3, "repetition_penalty":1.2
            },
            "stream":{
                "chunk_codes":4, "prefix_codes":2, "silence_code":6, "floor_frames":1,
                "notch_center_frames":3, "notch_half_samples":7, "pad_first_nonfinal":true
            }
        });
        self.linear("causal_synthesis.conditioning.input", 5, root);
        self.linear("causal_synthesis.conditioning.output", 6, 5);
        self.tensor("causal_synthesis.conditioning.text.weight", &[5, 6]);
        self.tensor(
            "causal_synthesis.sequence.model.embed_tokens.weight",
            &[8, 6],
        );
        self.tensor("causal_synthesis.sequence.lm_head.weight", &[8, 6]);
        self.tensor(
            "causal_synthesis.sequence.model.embedding_norm.weight",
            &[6],
        );
        let layer = "causal_synthesis.sequence.model.layers.0";
        for norm in ["operator_norm", "ffn_norm"] {
            self.tensor(&format!("{layer}.{norm}.weight"), &[6]);
        }
        for role in ["q", "k", "v", "out"] {
            self.tensor(&format!("{layer}.self_attn.{role}_proj.weight"), &[6, 6]);
        }
        for (role, shape) in [("w1", [9, 6]), ("w2", [6, 9]), ("w3", [9, 6])] {
            self.tensor(&format!("{layer}.feed_forward.{role}.weight"), &shape);
        }

        // Retained prompt + rolling history + the longest final residue (five codes).
        self.config["condition"] = json!({
            "bands":3, "speaker_width":5, "prompt_codes":3, "prompt_frames":9,
            "flow_noise_frames":48, "source_noise_samples":37, "harmonics":3
        });
        self.tensors.insert(
            "condition.prompt_codes".into(),
            (vec![3], vec![1.0, 5.0, 2.0]),
        );
        self.tensor("condition.prompt_mel", &[9, 3]);
        self.tensor("condition.speaker", &[5]);
        self.tensor("condition.flow_noise", &[48, 3]);
        self.tensor("condition.source_noise", &[37, 3]);
        self.flow();
        self.harmonic();
        self
    }

    fn flow(&mut self) {
        self.config["flow"] = json!({
            "dtype":"float32", "feature_size":3, "frames_per_code":3, "lookahead":2,
            "speaker_size":5, "speaker_l2_eps":0.0001, "vocab_size":7,
            "encoder":{
                "attention_visibility":"append", "cache_order":"old_first",
                "block_norm_eps":0.001, "norm_eps":0.003, "code_layers":1, "frame_layers":1,
                "feed_forward_activation":"silu", "final_padding":"zero_after_input_scale",
                "hidden_size":4, "history_codes":8, "input_scale":"sqrt_width",
                "intermediate_size":7, "lookahead_left_kernel":2, "negative_slope":0.03,
                "num_attention_heads":2, "position_base":256, "position_embedding":"relative_shift",
                "upsample_kernel":3, "upsampling":"nearest_left_conv"
            },
            "estimator":{
                "adaptive_norm_eps":0.0001, "attention_visibility":"append",
                "block_order":["attention","convolution","feed_forward"], "cache_order":"new_first",
                "conv_activation":"mish", "conv_kernel":2, "conv_norm_eps":0.002,
                "feed_forward_activation":"gelu_tanh", "head_dim":3, "hidden_size":6,
                "history_frames":24, "input_order":["state","mean","speaker","condition"],
                "intermediate_size":8, "modulation_activation":"silu",
                "modulation_order":["attention","feed_forward","convolution"],
                "num_attention_heads":2, "num_hidden_layers":2, "qk_norm_eps":0.003,
                "time_activation":"silu", "time_base":512, "time_basis":"cos_then_sin",
                "time_scale":20, "time_size":4
            },
            "solver":{
                "guidance":0.4, "method":"euler", "noise_offset":"retained_frames",
                "noise_scale":0.8, "schedule":"one_minus_half_cosine", "steps":2
            }
        });
        self.tensor("flow.embedding.weight", &[7, 4]);
        self.linear("flow.speaker", 3, 5);
        self.linear("flow.encoder.lookahead.right", 4, 12);
        self.linear("flow.encoder.lookahead.left", 4, 8);
        self.linear("flow.encoder.upsample", 4, 12);
        for rate in ["code", "frame"] {
            let prefix = format!("flow.encoder.{rate}");
            self.linear(&format!("{prefix}.input"), 4, 4);
            self.affine_norm(&format!("{prefix}.input_norm"), 4);
            let layer = format!("{prefix}.layers.0");
            self.flow_projections(&layer, 4, 7);
            for norm in ["attention_norm", "ffn_norm"] {
                self.affine_norm(&format!("{layer}.{norm}"), 4);
            }
            for bias in ["content_bias", "position_bias"] {
                self.tensor(&format!("{layer}.attention.{bias}"), &[2, 2]);
            }
            self.tensor(&format!("{layer}.attention.position_proj.weight"), &[4, 4]);
        }
        self.affine_norm("flow.encoder.output_norm", 4);
        self.linear("flow.encoder.output", 3, 4);
        self.linear("flow.estimator.input", 6, 12);
        self.linear("flow.estimator.time_in", 6, 4);
        self.linear("flow.estimator.time_out", 6, 6);
        for index in 0..2 {
            let layer = format!("flow.estimator.layers.{index}");
            self.flow_projections(&layer, 6, 8);
            self.linear(&format!("{layer}.modulation"), 54, 6);
            for norm in ["attention.q_norm", "attention.k_norm"] {
                self.affine_norm(&format!("{layer}.{norm}"), 3);
            }
            self.linear(&format!("{layer}.convolution.input"), 6, 12);
            self.linear(&format!("{layer}.convolution.output"), 6, 12);
            self.affine_norm(&format!("{layer}.convolution.norm"), 6);
        }
        self.linear("flow.estimator.output_modulation", 12, 6);
        self.linear("flow.estimator.output", 3, 6);
    }

    fn affine_norm(&mut self, name: &str, width: usize) {
        for suffix in ["weight", "bias"] {
            self.tensor(&format!("{name}.{suffix}"), &[width]);
        }
    }

    fn flow_projections(&mut self, layer: &str, width: usize, inner: usize) {
        for role in ["q", "k", "v", "out"] {
            self.linear(&format!("{layer}.attention.{role}_proj"), width, width);
        }
        self.linear(&format!("{layer}.feed_forward.input"), inner, width);
        self.linear(&format!("{layer}.feed_forward.output"), width, inner);
    }

    fn harmonic(&mut self) {
        self.config["harmonic"] = json!({
            "input_size":3, "width":8, "sample_rate":7200, "frame_hop":12,
            "input_right_kernel":3, "output_left_kernel":3, "stage_slope":0.2,
            "output_limit":0.9, "output_slope":0.05, "block_frames":3, "drain_frames":1,
            "pitch":{
                "activation":"elu", "left_kernels":[2,3], "output":"abs",
                "right_kernel":2, "weight_norm":"per_output_f64", "width":4
            },
            "oscillator":{
                "amplitude":0.3, "mix_activation":"tanh", "partials":3, "phase":"frame_end_f64",
                "unvoiced_divisor":2, "voiced_noise":0.02, "voiced_threshold":3
            },
            "spectral":{
                "center":"reflect", "fft_size":8, "hop":2, "magnitude":"exp",
                "magnitude_limit":8, "phase":"sin", "window":"periodic_hann"
            },
            "snake_epsilon":0.0001, "bank_kernels":[3,5], "pair_dilations":[[1,1],[2,1]],
            "stages":[
                {"reflect_left":0, "repeat":2, "source_bank_kernel":3, "source_kernel":6,
                 "source_left":2, "source_stride":3, "up_kernel":4, "width":4},
                {"reflect_left":1, "repeat":3, "source_bank_kernel":5, "source_kernel":1,
                 "source_left":0, "source_stride":1, "up_kernel":5, "width":2}
            ]
        });
        for (index, columns) in [6, 8, 12].into_iter().enumerate() {
            let layer = format!("harmonic.pitch.layers.{index}");
            self.tensor(&format!("{layer}.direction"), &[4, columns]);
            self.calibration(&format!("{layer}.gain"), 4);
            self.tensor(&format!("{layer}.bias"), &[4]);
        }
        // Keep the oscillator voiced even before the first nonzero mel frame.
        self.tensor("harmonic.pitch.output.weight", &[1, 4]);
        self.tensors
            .insert("harmonic.pitch.output.bias".into(), (vec![1], vec![18.0]));
        self.linear("harmonic.mix", 1, 3);
        self.linear("harmonic.input", 8, 9);
        for (index, width, up, down, kernel) in [(0, 4, 32, 60, 3), (1, 2, 20, 10, 5)] {
            let stage = format!("harmonic.stages.{index}");
            self.linear(&format!("{stage}.up"), width, up);
            self.linear(&format!("{stage}.down"), width, down);
            for (bank, taps) in [("source_bank", kernel), ("banks.0", 3), ("banks.1", 5)] {
                for pair in 0..2 {
                    for side in ["first", "second"] {
                        let name = format!("{stage}.{bank}.pairs.{pair}.{side}");
                        self.linear(&name, width, taps * width);
                        self.calibration(&format!("{name}.alpha"), width);
                    }
                }
            }
        }
        self.linear("harmonic.output", 10, 6);
    }

    fn calibration(&mut self, name: &str, width: usize) {
        self.tensor(name, &[width]);
        let Some((_, values)) = self.tensors.get_mut(name) else {
            unreachable!()
        };
        for value in values {
            *value += 0.75;
        }
    }
}
