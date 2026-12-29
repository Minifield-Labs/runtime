use super::{Bundle, WIDTH};
use serde_json::json;

impl Bundle {
    pub(super) fn linear(&mut self, name: &str, out: usize, input: usize) {
        self.tensor(&format!("{name}.weight"), &[out, input]);
        self.tensor(&format!("{name}.bias"), &[out]);
    }

    pub fn decoder(composed: bool) -> Self {
        let mut bundle = Self::new(true, composed);
        bundle.config["codec"] = json!({
            "codebook_count":2,"codebook_size":4,"fsq_dim":2,"levels":[2,2],
            "frame_stack":3,"n_fft":8,"hop_length":2,"sample_rate":8000
        });
        bundle.tensor("codec.input_proj.weight", &[WIDTH, 4]);
        bundle.tensor("codec.output_proj.weight", &[10, WIDTH]);
        if composed {
            let mut predictor = bundle.tower("predictor.sequence.", false, WIDTH);
            predictor["use_cache"] = json!(false);
            bundle.config["predictor"] = json!({
                "codebook_count":2,"vocab_size":5,"eos_code":4,
                "sequence":predictor,"reveal_schedule":[1,1]
            });
            bundle.linear("predictor.proj_in", 2 * WIDTH, WIDTH);
            bundle.tensor("predictor.mask_embd.weight", &[1, WIDTH]);
            bundle.tensor("predictor.head_norm.weight", &[2, WIDTH]);
            for book in 0..2 {
                let name = format!("predictor.codebook_embds.{book}.weight");
                bundle.tensor(&name, &[5, WIDTH]);
                // Two opposite pairs outrank or tie the last (EOS) row at every reveal.
                // Top-two sampling remains stochastic but has exactly the requested length.
                let Some((_, values)) = bundle.tensors.get_mut(&name) else {
                    unreachable!()
                };
                for i in 0..2 * WIDTH {
                    values[i + 2 * WIDTH] = -values[i];
                }
                values[4 * WIDTH..].fill(0.0);
                bundle.tensor(&format!("predictor.out_embds.{book}.weight"), &[5, WIDTH]);
            }
        }
        bundle
    }
}
