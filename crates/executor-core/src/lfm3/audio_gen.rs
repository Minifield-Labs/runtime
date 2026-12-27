//! LFM3-Audio-2B speech generation: `MaskGIT` Depthformer, `LiquidCodec`, streaming iSTFT, and TTS executor.

use super::{
    Lfm3BackboneConfig, Lfm3BackboneExecutor, Lfm3BackboneSnapshot, Lfm3BackboneWeights,
    LinearWeight,
};
use minifield_engine_api::{
    AllocationClass, CompletionPoll, EncoderOps, ExecutorError, InferenceCompletion, InferenceOps,
    RectCopy2d, Result, Shape, TokenIds,
};
use std::f64::consts::PI;

pub const N_CODEBOOKS: usize = 12;
pub const AUDIO_VOCAB: usize = 2017;
pub const EOS_CODE: i32 = 2016;
pub const MASKGIT_SCHEDULE: [usize; 3] = [4, 4, 4];
pub const CODEC_FRAME_STACK: usize = 6;
pub const CODEC_SAMPLE_RATE: u32 = 24_000;
pub const CODEC_N_FFT: usize = 1280;
pub const CODEC_HOP_LENGTH: usize = 320;
pub const CODEC_N_BINS: usize = CODEC_N_FFT / 2 + 1;

fn wait_completion<C: InferenceCompletion>(mut c: C) -> Result<C::Output> {
    loop {
        match c.poll_step() {
            CompletionPoll::Ready(res) => return res,
            CompletionPoll::Pending => std::hint::spin_loop(),
        }
    }
}

fn read_f32_sync<B: InferenceOps>(backend: &B, buf: &B::Buffer) -> Result<Vec<f32>> {
    wait_completion(backend.read_f32_async(buf)?)
}

fn sync_fence<B: InferenceOps>(backend: &B) -> Result<()> {
    wait_completion(backend.fence()?)
}

/// `MaskGIT` sampling hyperparameters for one 80 ms speech frame (12 codebooks).
#[derive(Clone, Debug)]
pub struct MaskGitConfig {
    pub temp: f32,
    pub top_k: usize,
    pub rep_penalty: f32,
    pub rep_window: usize,
    /// When set, reveals codebooks in this deterministic order instead of shuffling.
    pub fixed_order: Option<[usize; N_CODEBOOKS]>,
}

impl Default for MaskGitConfig {
    fn default() -> Self {
        Self {
            temp: 1.0,
            top_k: 128,
            rep_penalty: 1.1,
            rep_window: 4096,
            fixed_order: None,
        }
    }
}

impl MaskGitConfig {
    /// Deterministic greedy sampling for parity verification against reference implementations.
    #[must_use]
    pub const fn greedy_deterministic() -> Self {
        Self {
            temp: 0.0,
            top_k: 1,
            rep_penalty: 1.0,
            rep_window: 0,
            fixed_order: Some([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
        }
    }
}

/// Backend-owned weights for the 3-layer `MaskGIT` Depthformer.
pub struct DepthformerWeights<B: InferenceOps> {
    pub proj_in_weight: LinearWeight<B>,
    pub proj_in_bias: B::Buffer,
    pub mask_embd: B::Buffer,                 // [1, 1024]
    pub codebook_embds: Vec<LinearWeight<B>>, // 12 x [2017, 1024] (tied input + output head)
    pub out_embds: Vec<LinearWeight<B>>,      // 12 x [2017, 2048] (feedback to 24L backbone)
    pub backbone: Lfm3BackboneWeights<B>,
    pub head_norm: B::Buffer, // [12, 1024] per-codebook RMSNorm weights
}

/// Result of sampling one 80 ms speech frame from the Depthformer.
pub struct DepthformerFrameOutput<B: InferenceOps> {
    pub codes: [i32; N_CODEBOOKS],
    pub is_eos: bool,
    pub feedback_embd: Option<B::Buffer>,
    pub pass0_logits: Vec<f32>,
}

/// 3-layer bidirectional `MaskGIT` Depthformer executor.
pub struct DepthformerExecutor<B: InferenceOps> {
    backbone: Lfm3BackboneExecutor<B>,
    proj_in_weight: LinearWeight<B>,
    proj_in_bias: B::Buffer,
    mask_embd: B::Buffer,
    codebook_embds: Vec<LinearWeight<B>>,
    out_embds: Vec<LinearWeight<B>>,
    head_norm: B::Buffer,
    ones_hidden: B::Buffer,
    lm_hidden: u32,
}

impl<B: EncoderOps> DepthformerExecutor<B> {
    pub fn new(
        backend: &mut B,
        cfg: Lfm3BackboneConfig,
        weights: DepthformerWeights<B>,
        lm_hidden: u32,
    ) -> Result<Self> {
        if weights.codebook_embds.len() != N_CODEBOOKS || weights.out_embds.len() != N_CODEBOOKS {
            return Err(ExecutorError::InvalidShape(
                "Depthformer requires exactly 12 codebook embedding tables",
            ));
        }
        let h = u64::from(cfg.hidden_size);
        let ones_hidden = backend.upload_f32_classified(
            Shape::new(&[h])?,
            &vec![1.0_f32; usize::try_from(h).map_err(|_| ExecutorError::Overflow("h"))?],
            AllocationClass::Weight,
        )?;
        let backbone = Lfm3BackboneExecutor::new(backend, cfg, weights.backbone, 16)?;
        Ok(Self {
            backbone,
            proj_in_weight: weights.proj_in_weight,
            proj_in_bias: weights.proj_in_bias,
            mask_embd: weights.mask_embd,
            codebook_embds: weights.codebook_embds,
            out_embds: weights.out_embds,
            head_norm: weights.head_norm,
            ones_hidden,
            lm_hidden,
        })
    }

    /// Run one bidirectional `MaskGIT` Depthformer pass, returning `[12 * 2017]` logits.
    #[allow(clippy::cast_sign_loss)]
    pub fn forward_pass(
        &self,
        backend: &mut B,
        h_state: &B::Buffer,
        known_codes: &[i32; N_CODEBOOKS],
    ) -> Result<Vec<f32>> {
        let h = u64::from(self.backbone.config().hidden_size);
        let n_cb = u64::try_from(N_CODEBOOKS).map_err(|_| ExecutorError::Overflow("n_cb"))?;
        let n_vocab = u64::try_from(AUDIO_VOCAB).map_err(|_| ExecutorError::Overflow("vocab"))?;

        // Project h_state [1, 2048] -> [1, 12 * 1024] + bias, then reshape to [12, 1024].
        let mut proj_lin =
            backend.allocate_f32_uninit(Shape::new(&[1, n_cb * h])?, AllocationClass::Scratch)?;
        let mut proj_flat =
            backend.allocate_f32_uninit(Shape::new(&[1, n_cb * h])?, AllocationClass::Scratch)?;
        self.proj_in_weight
            .project(backend, &mut proj_lin, h_state)?;
        backend.add_bias(&mut proj_flat, &proj_lin, &self.proj_in_bias)?;

        let mut proj_2d =
            backend.allocate_f32_uninit(Shape::new(&[n_cb, h])?, AllocationClass::Scratch)?;
        let mut tok_or_mask =
            backend.allocate_f32_uninit(Shape::new(&[n_cb, h])?, AllocationClass::Scratch)?;
        let mut row_tmp =
            backend.allocate_f32_uninit(Shape::new(&[1, h])?, AllocationClass::Scratch)?;

        for (cb_idx, &code) in known_codes.iter().enumerate() {
            let cb = u64::try_from(cb_idx).map_err(|_| ExecutorError::Overflow("cb"))?;
            backend.copy_rect_2d(
                &mut proj_2d,
                &proj_flat,
                RectCopy2d::new(0, cb * h, cb, 0, 1, h),
            )?;
            if code >= 0 {
                let id = u32::try_from(code)
                    .map_err(|_| ExecutorError::OutOfBounds("negative audio code"))?;
                match &self.codebook_embds[cb_idx] {
                    LinearWeight::Dense(table) => {
                        backend.gather_rows(&mut row_tmp, table, TokenIds::Host(&[id]))?;
                    }
                    LinearWeight::Packed { codes, scales } => {
                        backend.packed_gather_rows(
                            &mut row_tmp,
                            codes,
                            scales,
                            TokenIds::Host(&[id]),
                        )?;
                    }
                }
                backend.copy_rect_2d(
                    &mut tok_or_mask,
                    &row_tmp,
                    RectCopy2d::new(0, 0, cb, 0, 1, h),
                )?;
            } else {
                backend.copy_rect_2d(
                    &mut tok_or_mask,
                    &self.mask_embd,
                    RectCopy2d::new(0, 0, cb, 0, 1, h),
                )?;
            }
        }

        let mut depth_inp =
            backend.allocate_f32_uninit(Shape::new(&[n_cb, h])?, AllocationClass::Scratch)?;
        backend.add(&mut depth_inp, &proj_2d, &tok_or_mask)?;

        // 3 bidirectional attention layers + output_norm.
        let cur = self
            .backbone
            .forward_embeddings_bidirectional(backend, &depth_inp, n_cb)?;

        // Per-codebook RMSNorm: normalize with ones, then multiply by [12, 1024] head_norm.
        let mut unit_norm =
            backend.allocate_f32_uninit(Shape::new(&[n_cb, h])?, AllocationClass::Scratch)?;
        let mut head_normed =
            backend.allocate_f32_uninit(Shape::new(&[n_cb, h])?, AllocationClass::Scratch)?;
        backend.row_rms_norm(
            &mut unit_norm,
            &cur,
            &self.ones_hidden,
            self.backbone.config().norm_eps,
        )?;
        backend.multiply(&mut head_normed, &unit_norm, &self.head_norm)?;

        // Per-codebook tied output head [2017, 1024] -> [12, 2017].
        let mut cb_logits =
            backend.allocate_f32_uninit(Shape::new(&[1, n_vocab])?, AllocationClass::Scratch)?;
        let mut all_logits =
            backend.allocate_f32_uninit(Shape::new(&[n_cb, n_vocab])?, AllocationClass::Scratch)?;
        for cb_idx in 0..N_CODEBOOKS {
            let cb = u64::try_from(cb_idx).map_err(|_| ExecutorError::Overflow("cb"))?;
            backend.copy_rect_2d(
                &mut row_tmp,
                &head_normed,
                RectCopy2d::new(cb, 0, 0, 0, 1, h),
            )?;
            self.codebook_embds[cb_idx].project(backend, &mut cb_logits, &row_tmp)?;
            backend.copy_rect_2d(
                &mut all_logits,
                &cb_logits,
                RectCopy2d::new(0, 0, cb, 0, 1, n_vocab),
            )?;
        }

        read_f32_sync(backend, &all_logits)
    }

    /// Sum per-codebook feedback embeddings into `[1, 2048]` for the next backbone step.
    pub fn feedback_embedding(
        &self,
        backend: &mut B,
        codes: &[i32; N_CODEBOOKS],
    ) -> Result<B::Buffer> {
        let lm_h = u64::from(self.lm_hidden);
        let row_s = Shape::new(&[1, lm_h])?;
        let mut acc = backend.allocate_f32_classified(row_s, AllocationClass::Scratch)?;
        let mut next_acc = backend.allocate_f32_uninit(row_s, AllocationClass::Scratch)?;
        let mut row = backend.allocate_f32_uninit(row_s, AllocationClass::Scratch)?;

        for (cb_idx, &code) in codes.iter().enumerate() {
            let id = u32::try_from(code)
                .map_err(|_| ExecutorError::OutOfBounds("negative feedback audio code"))?;
            match &self.out_embds[cb_idx] {
                LinearWeight::Dense(table) => {
                    backend.gather_rows(&mut row, table, TokenIds::Host(&[id]))?;
                }
                LinearWeight::Packed { codes: c, scales } => {
                    backend.packed_gather_rows(&mut row, c, scales, TokenIds::Host(&[id]))?;
                }
            }
            if cb_idx == 0 {
                backend.copy(&mut acc, &row)?;
            } else {
                backend.add(&mut next_acc, &acc, &row)?;
                std::mem::swap(&mut acc, &mut next_acc);
            }
        }
        Ok(acc)
    }

    /// Sample one complete 12-codebook speech frame via 3-pass `MaskGIT` (`[4, 4, 4]`).
    pub fn sample_frame(
        &self,
        backend: &mut B,
        h_state: &B::Buffer,
        history: &[[i32; N_CODEBOOKS]],
        cfg: &MaskGitConfig,
        rng: &mut u64,
        build_eos_feedback: bool,
    ) -> Result<DepthformerFrameOutput<B>> {
        let mut order = cfg
            .fixed_order
            .unwrap_or([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
        if cfg.fixed_order.is_none() {
            // Fisher-Yates shuffle matching random codebook reveal order.
            for i in (1..N_CODEBOOKS).rev() {
                let j = next_rand_usize(rng, i + 1);
                order.swap(i, j);
            }
        }

        let mut codes = [-1_i32; N_CODEBOOKS];
        let mut pass0_logits = Vec::new();
        let mut k = 0_usize;

        for (pass_idx, &n_pick) in MASKGIT_SCHEDULE.iter().enumerate() {
            let mut logits = self.forward_pass(backend, h_state, &codes)?;
            if pass_idx == 0 {
                pass0_logits.clone_from(&logits);
            }
            for _ in 0..n_pick {
                let cb = order[k];
                k += 1;
                let slice = &mut logits[cb * AUDIO_VOCAB..(cb + 1) * AUDIO_VOCAB];
                apply_rep_penalty(slice, history, cb, cfg.rep_penalty, cfg.rep_window);
                codes[cb] = sample_code(slice, cfg.temp, cfg.top_k, rng);
            }
        }

        let is_eos = codes.contains(&EOS_CODE);
        if is_eos {
            codes = [EOS_CODE; N_CODEBOOKS];
        }
        let feedback_embd = if !is_eos || build_eos_feedback {
            Some(self.feedback_embedding(backend, &codes)?)
        } else {
            None
        };

        Ok(DepthformerFrameOutput {
            codes,
            is_eos,
            feedback_embd,
            pass0_logits,
        })
    }
}

fn next_rand_u64(state: &mut u64) -> u64 {
    // SplitMix64 PRNG (deterministic, zero external crates).
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[allow(clippy::cast_possible_truncation)]
fn next_rand_usize(state: &mut u64, bound: usize) -> usize {
    (next_rand_u64(state) as usize) % bound
}

#[allow(clippy::cast_precision_loss)]
fn next_rand_f32(state: &mut u64) -> f32 {
    ((next_rand_u64(state) >> 40) as f32) / ((1_u32 << 24) as f32)
}

fn apply_rep_penalty(
    logits: &mut [f32],
    history: &[[i32; N_CODEBOOKS]],
    cb: usize,
    rep_penalty: f32,
    rep_window: usize,
) {
    if rep_penalty <= 1.0 || rep_window == 0 || history.is_empty() {
        return;
    }
    let start = history.len().saturating_sub(rep_window);
    let mut seen = vec![false; logits.len()];
    for frame in &history[start..] {
        let c = frame[cb];
        if let Ok(idx) = usize::try_from(c)
            && idx < logits.len()
            && !seen[idx]
        {
            seen[idx] = true;
            logits[idx] = if logits[idx] > 0.0 {
                logits[idx] / rep_penalty
            } else {
                logits[idx] * rep_penalty
            };
        }
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn sample_code(logits: &[f32], temp: f32, top_k: usize, rng: &mut u64) -> i32 {
    if temp <= 0.0 {
        let mut best_i = 0_usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as i32;
    }

    let mut threshold = f32::NEG_INFINITY;
    if top_k > 0 && top_k < logits.len() {
        let mut sorted = logits.to_vec();
        sorted.select_nth_unstable_by(top_k - 1, |a, b| b.total_cmp(a));
        threshold = sorted[top_k - 1];
    }

    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v >= threshold && v > max_v {
            max_v = v;
        }
    }

    let inv_t = 1.0 / temp;
    let mut probs = vec![0.0_f32; logits.len()];
    let mut sum = 0.0_f32;
    for (i, &v) in logits.iter().enumerate() {
        if v >= threshold {
            let p = ((v - max_v) * inv_t).exp();
            probs[i] = p;
            sum += p;
        }
    }
    if sum <= 0.0 || !sum.is_finite() {
        return 0;
    }
    let mut target = next_rand_f32(rng) * sum;
    for (i, &p) in probs.iter().enumerate() {
        target -= p;
        if target <= 0.0 {
            return i as i32;
        }
    }
    (logits.len() - 1) as i32
}

/// Exact streaming iSTFT (`n_fft = 1280`, `hop_length = 320`, periodic Hann window)
/// matching `llama.cpp`'s `mtmd_audio_streaming_istft` bit-for-bit.
#[derive(Clone, Debug)]
pub struct StreamingIstft {
    n_fft: usize,
    hop_length: usize,
    n_bins: usize,
    hann: Vec<f32>,
    overlap_buffer: Vec<f32>,
    window_sum_buffer: Vec<f32>,
    padding_to_remove: usize,
    // Precomputed twiddles for mixed-radix 5 x 256 IFFT (1280 = 5 * 256).
    twiddle_256: Vec<(f64, f64)>,
    twiddle_1280: Vec<(f64, f64)>,
}

impl StreamingIstft {
    /// Create a streaming iSTFT for `LiquidCodec` (`n_fft = 1280`, `hop_length = 320`).
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn liquid_codec() -> Self {
        let n_fft = CODEC_N_FFT;
        let hop_length = CODEC_HOP_LENGTH;
        let n_bins = CODEC_N_BINS;
        let mut hann = Vec::with_capacity(n_fft);
        for i in 0..n_fft {
            let w = 0.5 * (1.0 - (2.0 * PI * (i as f64) / (n_fft as f64)).cos());
            hann.push(w as f32);
        }
        let mut twiddle_256 = Vec::with_capacity(128);
        for k in 0..128_usize {
            let ang = 2.0 * PI * (k as f64) / 256.0;
            twiddle_256.push((ang.cos(), ang.sin()));
        }
        let mut twiddle_1280 = Vec::with_capacity(n_fft);
        for k in 0..n_fft {
            let ang = 2.0 * PI * (k as f64) / (n_fft as f64);
            twiddle_1280.push((ang.cos(), ang.sin()));
        }
        Self {
            n_fft,
            hop_length,
            n_bins,
            hann,
            overlap_buffer: vec![0.0_f32; n_fft],
            window_sum_buffer: vec![0.0_f32; n_fft],
            padding_to_remove: (n_fft - hop_length) / 2,
            twiddle_256,
            twiddle_1280,
        }
    }

    pub fn reset(&mut self) {
        self.overlap_buffer.fill(0.0);
        self.window_sum_buffer.fill(0.0);
        self.padding_to_remove = (self.n_fft - self.hop_length) / 2;
    }

    /// Process one polar STFT frame (`log_mag [641]`, `phase [641]`) and emit up to 320 PCM samples.
    #[allow(clippy::cast_possible_truncation)]
    pub fn process_polar_frame(&mut self, log_mag: &[f32], phase: &[f32]) -> Result<Vec<f32>> {
        if log_mag.len() != self.n_bins || phase.len() != self.n_bins {
            return Err(ExecutorError::InvalidShape(
                "polar STFT frame length does not match n_bins",
            ));
        }
        let mut spec_re = vec![0.0_f64; self.n_fft];
        let mut spec_im = vec![0.0_f64; self.n_fft];
        for j in 0..self.n_bins {
            let mag = f64::from(log_mag[j].exp());
            let ph = f64::from(phase[j]);
            spec_re[j] = mag * ph.cos();
            spec_im[j] = mag * ph.sin();
        }
        for j in 1..(self.n_bins - 1) {
            let m = self.n_fft - j;
            spec_re[m] = spec_re[j];
            spec_im[m] = -spec_im[j];
        }

        let time_re = self.ifft_1280_real(&spec_re, &spec_im);
        for (j, &sample) in time_re.iter().enumerate().take(self.n_fft) {
            let w = self.hann[j];
            self.window_sum_buffer[j] += w * w;
            self.overlap_buffer[j] += (sample as f32) * w;
        }

        let mut output = Vec::with_capacity(self.hop_length);
        for i in 0..self.hop_length {
            let ws = self.window_sum_buffer[i];
            let s = if ws > 1e-8 {
                self.overlap_buffer[i] / ws
            } else {
                self.overlap_buffer[i]
            };
            output.push(s);
        }

        self.overlap_buffer.copy_within(self.hop_length.., 0);
        let tail_start = self.n_fft - self.hop_length;
        self.overlap_buffer[tail_start..].fill(0.0);
        self.window_sum_buffer.copy_within(self.hop_length.., 0);
        self.window_sum_buffer[tail_start..].fill(0.0);

        let to_remove = self.padding_to_remove.min(output.len());
        self.padding_to_remove -= to_remove;
        if to_remove > 0 {
            output.drain(0..to_remove);
        }
        Ok(output)
    }

    /// Flush remaining overlap samples and drop the centered-iSTFT right padding (`480` samples).
    pub fn flush_trimmed(&mut self) -> Vec<f32> {
        let mut output = Vec::new();
        let mut remaining = self.n_fft - self.hop_length;
        while remaining > 0 {
            let chunk = remaining.min(self.hop_length);
            for i in 0..chunk {
                let ws = self.window_sum_buffer[i];
                let s = if ws > 1e-8 {
                    self.overlap_buffer[i] / ws
                } else {
                    self.overlap_buffer[i]
                };
                output.push(s);
            }
            self.overlap_buffer.copy_within(chunk.., 0);
            let tail = self.n_fft - chunk;
            self.overlap_buffer[tail..].fill(0.0);
            self.window_sum_buffer.copy_within(chunk.., 0);
            self.window_sum_buffer[tail..].fill(0.0);
            remaining -= chunk;
        }
        let n_trim = (self.n_fft - self.hop_length) / 2;
        let keep = output.len().saturating_sub(n_trim);
        output.truncate(keep);
        output
    }

    /// Mixed-radix 5 x 256 complex inverse FFT returning the real part divided by `1280`.
    fn ifft_1280_real(&self, x_re: &[f64], x_im: &[f64]) -> Vec<f64> {
        // Cooley-Tukey decomposition: N = 5 * 256.
        // X_r[k] = sum_{m=0}^{255} x[5*m + r] * exp(+2*pi*i * k * m / 256)
        let mut sub_re = [[0.0_f64; 256]; 5];
        let mut sub_im = [[0.0_f64; 256]; 5];
        for r in 0..5_usize {
            for m in 0..256_usize {
                let idx = 5 * m + r;
                sub_re[r][m] = x_re[idx];
                sub_im[r][m] = x_im[idx];
            }
            self.ifft_256_unscaled(&mut sub_re[r], &mut sub_im[r]);
        }

        // Combine: out[n] = (1/1280) * sum_{r=0}^{4} W_1280^(n * r) * sub[r][n % 256]
        let inv_n = 1.0 / 1280.0;
        let mut out = vec![0.0_f64; 1280];
        for (n, slot) in out.iter_mut().enumerate() {
            let k = n & 255;
            let mut acc_re = sub_re[0][k];
            for r in 1..5_usize {
                let tw_idx = (n * r) % 1280;
                let (wr, wi) = self.twiddle_1280[tw_idx];
                acc_re += wr * sub_re[r][k] - wi * sub_im[r][k];
            }
            *slot = acc_re * inv_n;
        }
        out
    }

    #[allow(clippy::cast_possible_truncation)]
    fn ifft_256_unscaled(&self, re: &mut [f64; 256], im: &mut [f64; 256]) {
        // Bit-reversal permutation for N = 256 (8 bits).
        for i in 0..256_usize {
            let j = usize::from((i as u8).reverse_bits());
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2_usize;
        while len <= 256 {
            let half = len / 2;
            let step = 256 / len;
            let mut start = 0_usize;
            while start < 256 {
                for j in 0..half {
                    let (wr, wi) = self.twiddle_256[j * step];
                    let u_re = re[start + j];
                    let u_im = im[start + j];
                    let v_re = re[start + j + half];
                    let v_im = im[start + j + half];
                    let t_re = wr * v_re - wi * v_im;
                    let t_im = wr * v_im + wi * v_re;
                    re[start + j] = u_re + t_re;
                    im[start + j] = u_im + t_im;
                    re[start + j + half] = u_re - t_re;
                    im[start + j + half] = u_im - t_im;
                }
                start += len;
            }
            len *= 2;
        }
    }
}

/// Backend-owned weights for the 8-layer `LiquidCodec` decoder.
pub struct LiquidCodecWeights<B: InferenceOps> {
    pub quant_codebook: Vec<f32>, // host [2016 * 4] FSQ level table
    pub quant_out_weight: LinearWeight<B>,
    pub quant_out_bias: B::Buffer,
    pub tfm_in_weight: LinearWeight<B>,
    pub tfm_in_bias: B::Buffer,
    pub backbone: Lfm3BackboneWeights<B>,
    pub tfm_out_weight: LinearWeight<B>,
    pub tfm_out_bias: B::Buffer,
}

/// Streaming state snapshot for [`LiquidCodecExecutor`].
#[derive(Clone, Debug)]
pub struct LiquidCodecSnapshot {
    backbone: Lfm3BackboneSnapshot,
    istft: StreamingIstft,
}

/// Streaming 8-layer `LiquidCodec` + iSTFT executor (`12` codes/frame -> `24 kHz` PCM).
pub struct LiquidCodecExecutor<B: InferenceOps> {
    quant_codebook: Vec<f32>,
    quant_out_weight: LinearWeight<B>,
    quant_out_bias: B::Buffer,
    tfm_in_weight: LinearWeight<B>,
    tfm_in_bias: B::Buffer,
    backbone: Lfm3BackboneExecutor<B>,
    tfm_out_weight: LinearWeight<B>,
    tfm_out_bias: B::Buffer,
    istft: StreamingIstft,
}

impl<B: InferenceOps> LiquidCodecExecutor<B> {
    pub fn new(
        backend: &mut B,
        cfg: Lfm3BackboneConfig,
        weights: LiquidCodecWeights<B>,
    ) -> Result<Self> {
        if weights.quant_codebook.len() != 2016 * 4 {
            return Err(ExecutorError::InvalidShape(
                "LiquidCodec FSQ codebook must have shape [2016, 4]",
            ));
        }
        // Sliding window is 30 -> prefix = 29; allocate 128-row cache so compaction only runs every ~16 frames.
        let backbone = Lfm3BackboneExecutor::new(backend, cfg, weights.backbone, 128)?;
        Ok(Self {
            quant_codebook: weights.quant_codebook,
            quant_out_weight: weights.quant_out_weight,
            quant_out_bias: weights.quant_out_bias,
            tfm_in_weight: weights.tfm_in_weight,
            tfm_in_bias: weights.tfm_in_bias,
            backbone,
            tfm_out_weight: weights.tfm_out_weight,
            tfm_out_bias: weights.tfm_out_bias,
            istft: StreamingIstft::liquid_codec(),
        })
    }

    pub fn reset(&mut self, backend: &mut B) -> Result<()> {
        self.backbone.reset_cache(backend)?;
        self.istft.reset();
        Ok(())
    }

    pub fn snapshot_state(&self, backend: &B) -> Result<LiquidCodecSnapshot> {
        Ok(LiquidCodecSnapshot {
            backbone: self.backbone.snapshot_state(backend)?,
            istft: self.istft.clone(),
        })
    }

    pub fn restore_state(&mut self, backend: &mut B, snap: &LiquidCodecSnapshot) -> Result<()> {
        self.backbone.restore_state(backend, &snap.backbone)?;
        self.istft = snap.istft.clone();
        Ok(())
    }

    /// Decode `frames` (`N x 12` codes in `0..2016`) into `(pcm_24khz, polar_stft, codec_ms, istft_ms)`.
    pub fn decode_frames(
        &mut self,
        backend: &mut B,
        frames: &[[i32; N_CODEBOOKS]],
    ) -> Result<(Vec<f32>, Vec<f32>, f64, f64)> {
        if frames.is_empty() {
            return Ok((Vec::new(), Vec::new(), 0.0, 0.0));
        }
        let t0 = std::time::Instant::now();
        let n_frames = frames.len();
        let n_frames_u64 =
            u64::try_from(n_frames).map_err(|_| ExecutorError::Overflow("n_frames"))?;
        let n_pos = n_frames_u64
            .checked_mul(
                u64::try_from(CODEC_FRAME_STACK).map_err(|_| ExecutorError::Overflow("fs"))?,
            )
            .ok_or(ExecutorError::Overflow("n_pos"))?;
        let h = u64::from(self.backbone.config().hidden_size);

        // FSQ lookup: each code -> 4 floats, 12 codebooks -> 48 floats per frame.
        let mut q_host = Vec::with_capacity(n_frames * 48);
        for frame in frames {
            for &code in frame {
                let idx = usize::try_from(code)
                    .map_err(|_| ExecutorError::OutOfBounds("negative codec code"))?;
                if idx >= 2016 {
                    return Err(ExecutorError::OutOfBounds(
                        "codec code must be in 0..2016 (EOS must not be passed to LiquidCodec)",
                    ));
                }
                q_host.extend_from_slice(&self.quant_codebook[idx * 4..(idx + 1) * 4]);
            }
        }
        let q_buf = backend.upload_f32_classified(
            Shape::new(&[n_frames_u64, 48])?,
            &q_host,
            AllocationClass::Scratch,
        )?;

        let mut q_out_lin = backend
            .allocate_f32_uninit(Shape::new(&[n_frames_u64, 256])?, AllocationClass::Scratch)?;
        let mut q_out = backend
            .allocate_f32_uninit(Shape::new(&[n_frames_u64, 256])?, AllocationClass::Scratch)?;
        self.quant_out_weight
            .project(backend, &mut q_out_lin, &q_buf)?;
        backend.add_bias(&mut q_out, &q_out_lin, &self.quant_out_bias)?;

        let mut in_lin = backend
            .allocate_f32_uninit(Shape::new(&[n_frames_u64, h])?, AllocationClass::Scratch)?;
        let mut in_proj = backend
            .allocate_f32_uninit(Shape::new(&[n_frames_u64, h])?, AllocationClass::Scratch)?;
        self.tfm_in_weight.project(backend, &mut in_lin, &q_out)?;
        backend.add_bias(&mut in_proj, &in_lin, &self.tfm_in_bias)?;

        // Nearest-exact upsampling: repeat each frame 6 times -> [6 * n_frames, 512].
        let mut upsampled =
            backend.allocate_f32_uninit(Shape::new(&[n_pos, h])?, AllocationClass::Scratch)?;
        for f in 0..n_frames_u64 {
            for s in
                0..u64::try_from(CODEC_FRAME_STACK).map_err(|_| ExecutorError::Overflow("fs"))?
            {
                backend.copy_rect_2d(
                    &mut upsampled,
                    &in_proj,
                    RectCopy2d::new(f, 0, f * 6 + s, 0, 1, h),
                )?;
            }
        }

        let hidden = self
            .backbone
            .forward_embeddings(backend, &upsampled, n_pos, true)?;

        let polar_w =
            u64::try_from(2 * CODEC_N_BINS).map_err(|_| ExecutorError::Overflow("bins"))?;
        let mut polar_lin = backend
            .allocate_f32_uninit(Shape::new(&[n_pos, polar_w])?, AllocationClass::Scratch)?;
        let mut polar_buf = backend
            .allocate_f32_uninit(Shape::new(&[n_pos, polar_w])?, AllocationClass::Scratch)?;
        self.tfm_out_weight
            .project(backend, &mut polar_lin, &hidden)?;
        backend.add_bias(&mut polar_buf, &polar_lin, &self.tfm_out_bias)?;

        let polar = read_f32_sync(backend, &polar_buf)?;
        let codec_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = std::time::Instant::now();
        let stride = 2 * CODEC_N_BINS;
        let mut pcm = Vec::with_capacity(n_frames * CODEC_FRAME_STACK * CODEC_HOP_LENGTH);
        for frame_polar in polar.chunks_exact(stride) {
            let log_mag = &frame_polar[..CODEC_N_BINS];
            let phase = &frame_polar[CODEC_N_BINS..];
            let chunk = self.istft.process_polar_frame(log_mag, phase)?;
            pcm.extend_from_slice(&chunk);
        }
        let istft_ms = t1.elapsed().as_secs_f64() * 1e3;

        Ok((pcm, polar, codec_ms, istft_ms))
    }

    /// Flush remaining iSTFT tail (with right padding trimmed) and reset streaming state.
    pub fn flush(&mut self, backend: &mut B) -> Result<Vec<f32>> {
        let tail = self.istft.flush_trimmed();
        self.reset(backend)?;
        Ok(tail)
    }
}

/// Per-frame timing breakdown for end-to-end LFM3-Audio speech generation.
#[derive(Clone, Copy, Debug, Default)]
pub struct SpeechFrameTimings {
    pub depthformer_ms: f64,
    pub codec_ms: f64,
    pub istft_ms: f64,
    pub backbone_ms: f64,
    pub total_ms: f64,
}

/// Complete output of one 80 ms speech generation step.
#[derive(Clone, Debug)]
pub struct SpeechFrameRecord {
    pub codes: [i32; N_CODEBOOKS],
    pub is_eos: bool,
    pub pcm_samples: usize,
    pub timings: SpeechFrameTimings,
}

/// Full end-to-end LFM3-Audio TTS result.
#[derive(Clone, Debug)]
pub struct TtsGenerationOutput {
    pub prefill_ms: f64,
    pub frames: Vec<SpeechFrameRecord>,
    pub pcm_24khz: Vec<f32>,
    pub first_h_state: Vec<f32>,
    pub first_polar_stft: Vec<f32>,
    pub stopped_by_eos: bool,
}

/// Full streaming snapshot across 24L backbone, `LiquidCodec`, iSTFT, and code history.
#[derive(Clone, Debug)]
pub struct Lfm3AudioTtsSnapshot {
    lm: Lfm3BackboneSnapshot,
    codec: LiquidCodecSnapshot,
    history: Vec<[i32; N_CODEBOOKS]>,
}

/// End-to-end LFM3-Audio-2B TTS executor (24L backbone + 3L Depthformer + 8L `LiquidCodec` + iSTFT).
pub struct Lfm3AudioTtsExecutor<B: InferenceOps> {
    lm: Lfm3BackboneExecutor<B>,
    depthformer: DepthformerExecutor<B>,
    codec: LiquidCodecExecutor<B>,
    history: Vec<[i32; N_CODEBOOKS]>,
}

impl<B: EncoderOps> Lfm3AudioTtsExecutor<B> {
    pub fn new(
        lm: Lfm3BackboneExecutor<B>,
        depthformer: DepthformerExecutor<B>,
        codec: LiquidCodecExecutor<B>,
    ) -> Self {
        Self {
            lm,
            depthformer,
            codec,
            history: Vec::new(),
        }
    }

    pub fn reset(&mut self, backend: &mut B) -> Result<()> {
        self.lm.reset_cache(backend)?;
        self.codec.reset(backend)?;
        self.history.clear();
        Ok(())
    }

    pub fn snapshot_state(&self, backend: &B) -> Result<Lfm3AudioTtsSnapshot> {
        Ok(Lfm3AudioTtsSnapshot {
            lm: self.lm.snapshot_state(backend)?,
            codec: self.codec.snapshot_state(backend)?,
            history: self.history.clone(),
        })
    }

    pub fn restore_state(&mut self, backend: &mut B, snap: &Lfm3AudioTtsSnapshot) -> Result<()> {
        self.lm.restore_state(backend, &snap.lm)?;
        self.codec.restore_state(backend, &snap.codec)?;
        self.history.clone_from(&snap.history);
        Ok(())
    }

    /// Prefill prompt token IDs into the 24L backbone and return the last hidden state `[1, H]`.
    pub fn prefill_prompt(&mut self, backend: &mut B, prompt_tokens: &[u32]) -> Result<B::Buffer> {
        if prompt_tokens.is_empty() {
            return Err(ExecutorError::InvalidArgument(
                "prompt_tokens must not be empty",
            ));
        }
        let t = u64::try_from(prompt_tokens.len())
            .map_err(|_| ExecutorError::Overflow("prompt length"))?;
        let h = u64::from(self.lm.config().hidden_size);
        let emb = self.lm.embed_tokens(backend, prompt_tokens)?;
        let out = self.lm.forward_embeddings(backend, &emb, t, true)?;
        let mut last =
            backend.allocate_f32_uninit(Shape::new(&[1, h])?, AllocationClass::Scratch)?;
        backend.copy_rect_2d(&mut last, &out, RectCopy2d::new(t - 1, 0, 0, 0, 1, h))?;
        Ok(last)
    }

    /// Run end-to-end TTS generation for up to `max_frames` 80 ms speech frames (stopping on EOS).
    pub fn generate_tts(
        &mut self,
        backend: &mut B,
        prompt_tokens: &[u32],
        max_frames: usize,
        cfg: &MaskGitConfig,
        seed: u64,
    ) -> Result<TtsGenerationOutput> {
        self.reset(backend)?;
        let pre_t0 = std::time::Instant::now();
        let mut h_state = self.prefill_prompt(backend, prompt_tokens)?;
        sync_fence(backend)?;
        let prefill_ms = pre_t0.elapsed().as_secs_f64() * 1e3;
        let first_h_state = read_f32_sync(backend, &h_state)?;

        let mut rng = seed;
        let mut frames = Vec::with_capacity(max_frames);
        let mut pcm_24khz = Vec::new();
        let mut first_polar_stft = Vec::new();
        let mut stopped_by_eos = false;

        for frame_idx in 0..max_frames {
            let step_t0 = std::time::Instant::now();

            let df_t0 = std::time::Instant::now();
            let sampled = self.depthformer.sample_frame(
                backend,
                &h_state,
                &self.history,
                cfg,
                &mut rng,
                false,
            )?;
            sync_fence(backend)?;
            let depthformer_ms = df_t0.elapsed().as_secs_f64() * 1e3;

            if sampled.is_eos {
                stopped_by_eos = true;
                frames.push(SpeechFrameRecord {
                    codes: sampled.codes,
                    is_eos: true,
                    pcm_samples: 0,
                    timings: SpeechFrameTimings {
                        depthformer_ms,
                        codec_ms: 0.0,
                        istft_ms: 0.0,
                        backbone_ms: 0.0,
                        total_ms: step_t0.elapsed().as_secs_f64() * 1e3,
                    },
                });
                break;
            }

            self.history.push(sampled.codes);

            let (frame_pcm, polar, codec_ms, istft_ms) =
                self.codec.decode_frames(backend, &[sampled.codes])?;
            if frame_idx == 0 {
                first_polar_stft = polar;
            }
            let pcm_samples = frame_pcm.len();
            pcm_24khz.extend_from_slice(&frame_pcm);

            let mut backbone_ms = 0.0;
            if frame_idx + 1 < max_frames
                && let Some(fb) = &sampled.feedback_embd
            {
                let lm_t0 = std::time::Instant::now();
                h_state = self.lm.forward_embeddings(backend, fb, 1, true)?;
                sync_fence(backend)?;
                backbone_ms = lm_t0.elapsed().as_secs_f64() * 1e3;
            }

            frames.push(SpeechFrameRecord {
                codes: sampled.codes,
                is_eos: false,
                pcm_samples,
                timings: SpeechFrameTimings {
                    depthformer_ms,
                    codec_ms,
                    istft_ms,
                    backbone_ms,
                    total_ms: step_t0.elapsed().as_secs_f64() * 1e3,
                },
            });
        }

        if !pcm_24khz.is_empty() {
            let tail = self.codec.flush(backend)?;
            pcm_24khz.extend_from_slice(&tail);
        }

        Ok(TtsGenerationOutput {
            prefill_ms,
            frames,
            pcm_24khz,
            first_h_state,
            first_polar_stft,
            stopped_by_eos,
        })
    }
}

/// Encode mono F32 PCM (`[-1.0, 1.0]`) as a 16-bit signed PCM WAV byte vector.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn write_wav_i16(pcm: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (pcm.len() * 2) as u32;
    let riff_size = 36_u32.saturating_add(data_bytes);
    let mut out = Vec::with_capacity(44 + pcm.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes()); // PCM chunk size
    out.extend_from_slice(&1_u16.to_le_bytes()); // PCM format
    out.extend_from_slice(&1_u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&2_u16.to_le_bytes()); // block align
    out.extend_from_slice(&16_u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in pcm {
        let clamped = s.clamp(-1.0, 1.0);
        let q = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

#[cfg(test)]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::expect_used
)]
mod tests {
    use super::*;

    #[test]
    fn streaming_istft_reconstructs_sine_wave_and_exact_frame_length() {
        let mut istft = StreamingIstft::liquid_codec();
        let n_frames = 12_usize; // 2 speech frames = 12 STFT frames = 3840 samples = 160 ms
        let freq_bin = 16_usize; // 16 * 24000 / 1280 = 300 Hz
        let total_len = n_frames * CODEC_HOP_LENGTH + CODEC_N_FFT;
        let signal: Vec<f64> = (0..total_len)
            .map(|n| (2.0 * PI * (freq_bin as f64) * (n as f64) / (CODEC_N_FFT as f64)).cos())
            .collect();

        // Build exact centered Hann-windowed STFT for `n_frames` frames.
        let mut pcm = Vec::new();
        for f in 0..n_frames {
            let offset = f * CODEC_HOP_LENGTH;
            let mut log_mag = vec![-30.0_f32; CODEC_N_BINS];
            let mut phase = vec![0.0_f32; CODEC_N_BINS];
            for k in 0..CODEC_N_BINS {
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                for n in 0..CODEC_N_FFT {
                    let w = 0.5 * (1.0 - (2.0 * PI * (n as f64) / (CODEC_N_FFT as f64)).cos());
                    let x = signal[offset + n] * w;
                    let ang = -2.0 * PI * (k as f64) * (n as f64) / (CODEC_N_FFT as f64);
                    re += x * ang.cos();
                    im += x * ang.sin();
                }
                let mag = (re * re + im * im).sqrt().max(1e-12);
                log_mag[k] = mag.ln() as f32;
                phase[k] = im.atan2(re) as f32;
            }
            let chunk = istft.process_polar_frame(&log_mag, &phase).expect("frame");
            pcm.extend_from_slice(&chunk);
        }
        let tail = istft.flush_trimmed();
        pcm.extend_from_slice(&tail);

        // Centered iSTFT over 12 STFT frames produces exactly 12 * 320 = 3840 samples.
        assert_eq!(pcm.len(), n_frames * CODEC_HOP_LENGTH);

        // Interior samples (away from boundary padding) must match the original cosine within 1e-4.
        let pad = (CODEC_N_FFT - CODEC_HOP_LENGTH) / 2;
        for i in 640..(pcm.len() - 640) {
            let want = signal[i + pad] as f32;
            assert!(
                (pcm[i] - want).abs() < 1e-4,
                "iSTFT mismatch at {i}: got {} want {want}",
                pcm[i]
            );
        }
    }

    #[test]
    fn single_speech_frame_emits_1920_samples_80ms() {
        let mut istft = StreamingIstft::liquid_codec();
        let log_mag = vec![-10.0_f32; CODEC_N_BINS];
        let phase = vec![0.0_f32; CODEC_N_BINS];
        let mut pcm = Vec::new();
        for _ in 0..CODEC_FRAME_STACK {
            pcm.extend_from_slice(&istft.process_polar_frame(&log_mag, &phase).expect("frame"));
        }
        pcm.extend_from_slice(&istft.flush_trimmed());
        assert_eq!(pcm.len(), 1920);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn synthetic_lfm3_tts_generates_frames_and_supports_rollback() {
        use crate::lfm3::{
            Lfm3AttnWeights, Lfm3ConvWeights, Lfm3FfnWeights, Lfm3LayerKind, Lfm3LayerOpWeights,
            Lfm3LayerWeights,
        };
        use minifield_backend_cpu::CpuBackend;
        use minifield_engine_api::ResourceLimits;

        let mut backend = CpuBackend::new(
            1,
            ResourceLimits {
                max_allocation_bytes: 32 << 20,
                max_total_bytes: 128 << 20,
                max_pending_operations: 512,
            },
        );

        let make_dense = |b: &mut CpuBackend, r: u64, c: u64, scale: f32| {
            let vals: Vec<f32> = (0..(r * c) as usize)
                .map(|i| (((i * 11 + 5) % 17) as f32 - 8.0) * scale)
                .collect();
            LinearWeight::Dense(
                b.upload_f32_classified(
                    Shape::new(&[r, c]).expect("s"),
                    &vals,
                    AllocationClass::Weight,
                )
                .expect("w"),
            )
        };
        let ones = |b: &mut CpuBackend, n: u64| {
            b.upload_f32_classified(
                Shape::new(&[n]).expect("s"),
                &vec![1.0_f32; n as usize],
                AllocationClass::Weight,
            )
            .expect("ones")
        };
        let zeros = |b: &mut CpuBackend, n: u64| {
            b.upload_f32_classified(
                Shape::new(&[n]).expect("s"),
                &vec![0.0_f32; n as usize],
                AllocationClass::Weight,
            )
            .expect("zeros")
        };

        let build_layer = |b: &mut CpuBackend,
                           kind: Lfm3LayerKind,
                           h: u64,
                           ffn: u64,
                           q_heads: u64,
                           kv_heads: u64,
                           head_dim: u64,
                           conv_w: u64,
                           sandwich: bool| {
            let op = match kind {
                Lfm3LayerKind::ShortConv => Lfm3LayerOpWeights::ShortConv(Lfm3ConvWeights {
                    in_proj: make_dense(b, 3 * h, h, 0.02),
                    conv_kernel: b
                        .upload_f32_classified(
                            Shape::new(&[h, conv_w]).expect("s"),
                            &vec![0.1_f32; (h * conv_w) as usize],
                            AllocationClass::Weight,
                        )
                        .expect("ck"),
                    out_proj: make_dense(b, h, h, 0.02),
                }),
                Lfm3LayerKind::FullAttention | Lfm3LayerKind::SlidingAttention => {
                    Lfm3LayerOpWeights::Attention(Lfm3AttnWeights {
                        q_proj: make_dense(b, q_heads * head_dim, h, 0.02),
                        k_proj: make_dense(b, kv_heads * head_dim, h, 0.02),
                        v_proj: make_dense(b, kv_heads * head_dim, h, 0.02),
                        o_proj: make_dense(b, h, q_heads * head_dim, 0.02),
                        q_norm: ones(b, head_dim),
                        k_norm: ones(b, head_dim),
                        gate_proj: Some(make_dense(b, q_heads, h, 0.02)),
                    })
                }
            };
            Lfm3LayerWeights {
                operator_norm: ones(b, h),
                post_operator_norm: sandwich.then(|| ones(b, h)),
                op,
                ffn_norm: ones(b, h),
                post_ffn_norm: sandwich.then(|| ones(b, h)),
                ffn: Lfm3FfnWeights {
                    w1: make_dense(b, ffn, h, 0.02),
                    w3: make_dense(b, ffn, h, 0.02),
                    w2: make_dense(b, h, ffn, 0.02),
                },
            }
        };

        // Tiny 2-layer LM (H=16, FFN=32, Q=4, KV=2, D=4).
        let lm_cfg = Lfm3BackboneConfig {
            hidden_size: 16,
            ffn_size: 32,
            vocab_size: 64,
            query_heads: 4,
            kv_heads: 2,
            head_dim: 4,
            conv_width: 3,
            sliding_window: 8,
            full_attn_theta: 1_000_000.0,
            full_attn_rotary_dim: 2,
            sliding_attn_theta: 10_000.0,
            sliding_attn_rotary_dim: 4,
            norm_eps: 1e-5,
            use_sandwich_norm: true,
            use_attn_gate: true,
            layers: vec![Lfm3LayerKind::ShortConv, Lfm3LayerKind::FullAttention],
        };
        let lm_w = Lfm3BackboneWeights {
            embed_tokens: Some(make_dense(&mut backend, 64, 16, 0.05)),
            layers: vec![
                build_layer(
                    &mut backend,
                    Lfm3LayerKind::ShortConv,
                    16,
                    32,
                    4,
                    2,
                    4,
                    3,
                    true,
                ),
                build_layer(
                    &mut backend,
                    Lfm3LayerKind::FullAttention,
                    16,
                    32,
                    4,
                    2,
                    4,
                    3,
                    true,
                ),
            ],
            final_norm: ones(&mut backend, 16),
        };
        let lm = Lfm3BackboneExecutor::new(&mut backend, lm_cfg, lm_w, 64).expect("lm");

        // Tiny 1-layer Depthformer (H=8, FFN=16, Q=2, KV=1, D=4, vocab=2017).
        let df_cfg = Lfm3BackboneConfig {
            hidden_size: 8,
            ffn_size: 16,
            vocab_size: 2017,
            query_heads: 2,
            kv_heads: 1,
            head_dim: 4,
            conv_width: 1,
            sliding_window: 12,
            full_attn_theta: 1_000_000.0,
            full_attn_rotary_dim: 4,
            sliding_attn_theta: 1_000_000.0,
            sliding_attn_rotary_dim: 4,
            norm_eps: 1e-5,
            use_sandwich_norm: false,
            use_attn_gate: true,
            layers: vec![Lfm3LayerKind::FullAttention],
        };
        // Bias codebook embeddings slightly so greedy never picks EOS_CODE=2016 in this synthetic test.
        let mut codebook_embds = Vec::with_capacity(N_CODEBOOKS);
        let mut out_embds = Vec::with_capacity(N_CODEBOOKS);
        for cb in 0..N_CODEBOOKS {
            let mut vals = vec![0.0_f32; AUDIO_VOCAB * 8];
            for j in 0..8 {
                vals[(cb * 7 + 3) * 8 + j] = 0.5;
            }
            codebook_embds.push(LinearWeight::Dense(
                backend
                    .upload_f32_classified(
                        Shape::new(&[AUDIO_VOCAB as u64, 8]).expect("s"),
                        &vals,
                        AllocationClass::Weight,
                    )
                    .expect("cb_e"),
            ));
            out_embds.push(make_dense(&mut backend, AUDIO_VOCAB as u64, 16, 0.01));
        }
        let df_w = DepthformerWeights {
            proj_in_weight: make_dense(&mut backend, 12 * 8, 16, 0.05),
            proj_in_bias: zeros(&mut backend, 12 * 8),
            mask_embd: backend
                .upload_f32_classified(
                    Shape::new(&[1, 8]).expect("s"),
                    &[0.1; 8],
                    AllocationClass::Weight,
                )
                .expect("mask"),
            codebook_embds,
            out_embds,
            backbone: Lfm3BackboneWeights {
                embed_tokens: None,
                layers: vec![build_layer(
                    &mut backend,
                    Lfm3LayerKind::FullAttention,
                    8,
                    16,
                    2,
                    1,
                    4,
                    1,
                    false,
                )],
                final_norm: ones(&mut backend, 8),
            },
            head_norm: backend
                .upload_f32_classified(
                    Shape::new(&[12, 8]).expect("s"),
                    &[1.0_f32; 96],
                    AllocationClass::Weight,
                )
                .expect("hn"),
        };
        let depthformer = DepthformerExecutor::new(&mut backend, df_cfg, df_w, 16).expect("df");

        // Tiny 2-layer LiquidCodec (H=8, FFN=16, Q=2, KV=1, D=4, W=12).
        let codec_cfg = Lfm3BackboneConfig {
            hidden_size: 8,
            ffn_size: 16,
            vocab_size: 0,
            query_heads: 2,
            kv_heads: 1,
            head_dim: 4,
            conv_width: 3,
            sliding_window: 12,
            full_attn_theta: 1_000_000.0,
            full_attn_rotary_dim: 4,
            sliding_attn_theta: 1_000_000.0,
            sliding_attn_rotary_dim: 4,
            norm_eps: 1e-5,
            use_sandwich_norm: true,
            use_attn_gate: true,
            layers: vec![Lfm3LayerKind::ShortConv, Lfm3LayerKind::SlidingAttention],
        };
        let codec_w = LiquidCodecWeights {
            quant_codebook: vec![0.1_f32; 2016 * 4],
            quant_out_weight: make_dense(&mut backend, 256, 48, 0.01),
            quant_out_bias: zeros(&mut backend, 256),
            tfm_in_weight: make_dense(&mut backend, 8, 256, 0.01),
            tfm_in_bias: zeros(&mut backend, 8),
            backbone: Lfm3BackboneWeights {
                embed_tokens: None,
                layers: vec![
                    build_layer(
                        &mut backend,
                        Lfm3LayerKind::ShortConv,
                        8,
                        16,
                        2,
                        1,
                        4,
                        3,
                        true,
                    ),
                    build_layer(
                        &mut backend,
                        Lfm3LayerKind::SlidingAttention,
                        8,
                        16,
                        2,
                        1,
                        4,
                        3,
                        true,
                    ),
                ],
                final_norm: ones(&mut backend, 8),
            },
            tfm_out_weight: make_dense(&mut backend, 1282, 8, 0.01),
            tfm_out_bias: backend
                .upload_f32_classified(
                    Shape::new(&[1282]).expect("s"),
                    &[-5.0_f32; 1282],
                    AllocationClass::Weight,
                )
                .expect("tob"),
        };
        let codec = LiquidCodecExecutor::new(&mut backend, codec_cfg, codec_w).expect("codec");

        let mut tts = Lfm3AudioTtsExecutor::new(lm, depthformer, codec);
        let cfg = MaskGitConfig::greedy_deterministic();

        // 1-frame generation produces exactly 1920 samples (80 ms at 24 kHz) and valid WAV.
        let one = tts
            .generate_tts(&mut backend, &[1, 2, 3], 1, &cfg, 42)
            .expect("one");
        assert_eq!(one.frames.len(), 1);
        assert!(!one.stopped_by_eos);
        assert_eq!(one.pcm_24khz.len(), 1920);
        let wav = write_wav_i16(&one.pcm_24khz, CODEC_SAMPLE_RATE);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(wav.len(), 44 + 1920 * 2);

        // Snapshot/rollback across LM + Codec + iSTFT reproduces bit-identical PCM.
        tts.reset(&mut backend).expect("reset");
        let h0 = tts.prefill_prompt(&mut backend, &[1, 2, 3]).expect("pre");
        let snap = tts.snapshot_state(&backend).expect("snap");
        let mut rng_a = 42_u64;
        let s_a = tts
            .depthformer
            .sample_frame(&mut backend, &h0, &[], &cfg, &mut rng_a, false)
            .expect("sa");
        let (pcm_a, _, _, _) = tts
            .codec
            .decode_frames(&mut backend, &[s_a.codes])
            .expect("pa");

        tts.restore_state(&mut backend, &snap).expect("restore");
        let mut rng_b = 42_u64;
        let s_b = tts
            .depthformer
            .sample_frame(&mut backend, &h0, &[], &cfg, &mut rng_b, false)
            .expect("sb");
        let (pcm_b, _, _, _) = tts
            .codec
            .decode_frames(&mut backend, &[s_b.codes])
            .expect("pb");
        assert_eq!(s_a.codes, s_b.codes);
        assert_eq!(pcm_a, pcm_b);
    }
}
