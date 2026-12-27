//! Backend-generic LFM3 backbone, audio encoder, projector, and Detector E executors.

use super::{
    AudioEncoderConfig, AudioEncoderWeights, AudioProjectorConfig, AudioProjectorWeights,
    Lfm3BackboneConfig, Lfm3BackboneWeights, Lfm3LayerKind, Lfm3LayerOpWeights, LinearWeight,
    TurnDetectorWeights,
};
use minifield_engine_api::{
    AllocationClass, CompletionPoll, Conv2dStride2Spec, EncoderOps, EncoderSegments, ExecutorError,
    GatedShortConvSpec, GqaSpec, InferenceCompletion, InferenceOps, PackedHeadSpec, RectCopy2d,
    Result, RotarySpec, Shape, TokenIds,
};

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

struct KvCacheState<B: InferenceOps> {
    key_cache: B::Buffer,
    value_cache: B::Buffer,
    len: u64,
    cap: u64,
}

enum LayerCacheState<B: InferenceOps> {
    Conv(B::Buffer),
    Attn(KvCacheState<B>),
}

/// Host-side snapshot of one layer's streaming state for speculative rollback.
#[derive(Clone, Debug)]
enum LayerCacheSnapshot {
    Conv(Vec<f32>),
    Attn {
        key_rows: Vec<f32>,
        value_rows: Vec<f32>,
        len: u64,
    },
}

/// Complete streaming state snapshot for [`Lfm3BackboneExecutor`].
#[derive(Clone, Debug)]
pub struct Lfm3BackboneSnapshot {
    position: u64,
    layers: Vec<LayerCacheSnapshot>,
}

/// Generic LFM3 / LFM2-audio hybrid conv + GQA backbone executor.
pub struct Lfm3BackboneExecutor<B: InferenceOps> {
    config: Lfm3BackboneConfig,
    weights: Lfm3BackboneWeights<B>,
    caches: Vec<LayerCacheState<B>>,
    position: u64,
}

impl<B: InferenceOps> Lfm3BackboneExecutor<B> {
    /// Construct an executor with persistent streaming caches sized to `max_cache_len`.
    pub fn new(
        backend: &mut B,
        config: Lfm3BackboneConfig,
        weights: Lfm3BackboneWeights<B>,
        max_cache_len: u64,
    ) -> Result<Self> {
        config.validate()?;
        if weights.layers.len() != config.layers.len() {
            return Err(ExecutorError::InvalidShape(
                "LFM3 layer weight count differs from config",
            ));
        }
        let h = u64::from(config.hidden_size);
        let kv_w = u64::from(config.kv_heads) * u64::from(config.head_dim);
        let hist_rows = u64::from(config.conv_width.saturating_sub(1));
        let mut caches = Vec::with_capacity(config.layers.len());
        for &kind in &config.layers {
            match kind {
                Lfm3LayerKind::ShortConv => {
                    let hist = backend.allocate_f32_classified(
                        Shape::new(&[hist_rows, h])?,
                        AllocationClass::Cache,
                    )?;
                    caches.push(LayerCacheState::Conv(hist));
                }
                Lfm3LayerKind::FullAttention | Lfm3LayerKind::SlidingAttention => {
                    let cap = max_cache_len.max(1);
                    let kc = backend.allocate_f32_classified(
                        Shape::new(&[cap, kv_w])?,
                        AllocationClass::Cache,
                    )?;
                    let vc = backend.allocate_f32_classified(
                        Shape::new(&[cap, kv_w])?,
                        AllocationClass::Cache,
                    )?;
                    caches.push(LayerCacheState::Attn(KvCacheState {
                        key_cache: kc,
                        value_cache: vc,
                        len: 0,
                        cap,
                    }));
                }
            }
        }
        Ok(Self {
            config,
            weights,
            caches,
            position: 0,
        })
    }

    #[must_use]
    pub fn config(&self) -> &Lfm3BackboneConfig {
        &self.config
    }

    #[must_use]
    pub fn weights(&self) -> &Lfm3BackboneWeights<B> {
        &self.weights
    }

    /// Reset all streaming caches and position to zero.
    pub fn reset_cache(&mut self, backend: &mut B) -> Result<()> {
        let h = u64::from(self.config.hidden_size);
        let hist_rows = u64::from(self.config.conv_width.saturating_sub(1));
        for cache in &mut self.caches {
            match cache {
                LayerCacheState::Conv(hist) => {
                    *hist = backend.allocate_f32_classified(
                        Shape::new(&[hist_rows, h])?,
                        AllocationClass::Cache,
                    )?;
                }
                LayerCacheState::Attn(kv) => {
                    kv.len = 0;
                }
            }
        }
        self.position = 0;
        Ok(())
    }

    /// Current streaming token position.
    #[must_use]
    pub fn position(&self) -> u64 {
        self.position
    }

    /// Capture a host-side snapshot of all streaming conv/KV caches and position.
    pub fn snapshot_state(&self, backend: &B) -> Result<Lfm3BackboneSnapshot> {
        let kv_w = u64::from(self.config.kv_heads) * u64::from(self.config.head_dim);
        let mut layers = Vec::with_capacity(self.caches.len());
        for cache in &self.caches {
            match cache {
                LayerCacheState::Conv(hist) => {
                    layers.push(LayerCacheSnapshot::Conv(read_f32_sync(backend, hist)?));
                }
                LayerCacheState::Attn(kv) => {
                    let active = usize::try_from(
                        kv.len
                            .checked_mul(kv_w)
                            .ok_or(ExecutorError::Overflow("kv snapshot size overflows"))?,
                    )
                    .map_err(|_| ExecutorError::Overflow("kv snapshot size exceeds usize"))?;
                    if active == 0 {
                        layers.push(LayerCacheSnapshot::Attn {
                            key_rows: Vec::new(),
                            value_rows: Vec::new(),
                            len: 0,
                        });
                    } else {
                        let k_all = read_f32_sync(backend, &kv.key_cache)?;
                        let v_all = read_f32_sync(backend, &kv.value_cache)?;
                        layers.push(LayerCacheSnapshot::Attn {
                            key_rows: k_all[..active].to_vec(),
                            value_rows: v_all[..active].to_vec(),
                            len: kv.len,
                        });
                    }
                }
            }
        }
        Ok(Lfm3BackboneSnapshot {
            position: self.position,
            layers,
        })
    }

    /// Restore all streaming conv/KV caches and position from a prior snapshot.
    pub fn restore_state(&mut self, backend: &mut B, snap: &Lfm3BackboneSnapshot) -> Result<()> {
        if snap.layers.len() != self.caches.len() {
            return Err(ExecutorError::InvalidShape(
                "LFM3 snapshot layer count differs from executor",
            ));
        }
        let h = u64::from(self.config.hidden_size);
        let hist_rows = u64::from(self.config.conv_width.saturating_sub(1));
        let kv_w = u64::from(self.config.kv_heads) * u64::from(self.config.head_dim);
        for (cache, saved) in self.caches.iter_mut().zip(&snap.layers) {
            match (cache, saved) {
                (LayerCacheState::Conv(hist), LayerCacheSnapshot::Conv(vals)) => {
                    *hist = backend.upload_f32_classified(
                        Shape::new(&[hist_rows, h])?,
                        vals,
                        AllocationClass::Cache,
                    )?;
                }
                (
                    LayerCacheState::Attn(kv),
                    LayerCacheSnapshot::Attn {
                        key_rows,
                        value_rows,
                        len,
                    },
                ) => {
                    if *len > kv.cap {
                        return Err(ExecutorError::OutOfBounds(
                            "LFM3 snapshot KV length exceeds cache capacity",
                        ));
                    }
                    if *len > 0 {
                        let k_src = backend.upload_f32_classified(
                            Shape::new(&[*len, kv_w])?,
                            key_rows,
                            AllocationClass::Scratch,
                        )?;
                        let v_src = backend.upload_f32_classified(
                            Shape::new(&[*len, kv_w])?,
                            value_rows,
                            AllocationClass::Scratch,
                        )?;
                        backend.copy_rect_2d(
                            &mut kv.key_cache,
                            &k_src,
                            RectCopy2d::new(0, 0, 0, 0, *len, kv_w),
                        )?;
                        backend.copy_rect_2d(
                            &mut kv.value_cache,
                            &v_src,
                            RectCopy2d::new(0, 0, 0, 0, *len, kv_w),
                        )?;
                    }
                    kv.len = *len;
                }
                _ => {
                    return Err(ExecutorError::InvalidLayout(
                        "LFM3 snapshot layer kind mismatch",
                    ));
                }
            }
        }
        self.position = snap.position;
        Ok(())
    }

    /// Gather token IDs `[T]` -> `[T, H]` embeddings using `weights.embed_tokens`.
    pub fn embed_tokens(&self, backend: &mut B, token_ids: &[u32]) -> Result<B::Buffer> {
        let t = u64::try_from(token_ids.len())
            .map_err(|_| ExecutorError::Overflow("token_ids length overflows u64"))?;
        let h = u64::from(self.config.hidden_size);
        let mut out =
            backend.allocate_f32_uninit(Shape::new(&[t, h])?, AllocationClass::Scratch)?;
        match self.weights.embed_tokens.as_ref() {
            Some(LinearWeight::Dense(table)) => {
                backend.gather_rows(&mut out, table, TokenIds::Host(token_ids))?;
            }
            Some(LinearWeight::Packed { codes, scales }) => {
                backend.packed_gather_rows(&mut out, codes, scales, TokenIds::Host(token_ids))?;
            }
            None => return Err(ExecutorError::MissingRequiredTensor),
        }
        Ok(out)
    }

    /// Run a forward pass over continuous `[T, H]` embeddings, returning final-normed `[T, H]`.
    ///
    /// When `use_cache` is false, runs stateless causal forward over `0..T` (Detector E mode).
    /// When `use_cache` is true, appends to and updates persistent streaming caches.
    #[allow(clippy::too_many_lines)]
    pub fn forward_embeddings(
        &mut self,
        backend: &mut B,
        input: &B::Buffer,
        tokens: u64,
        use_cache: bool,
    ) -> Result<B::Buffer> {
        let h = u64::from(self.config.hidden_size);
        let ffn = u64::from(self.config.ffn_size);
        let q_w = u64::from(self.config.query_heads) * u64::from(self.config.head_dim);
        let kv_w = u64::from(self.config.kv_heads) * u64::from(self.config.head_dim);
        let q_heads = PackedHeadSpec::new(self.config.query_heads, self.config.head_dim)?;
        let kv_heads = PackedHeadSpec::new(self.config.kv_heads, self.config.head_dim)?;
        let conv_spec = GatedShortConvSpec::new(self.config.hidden_size, self.config.conv_width)?;

        let full_rope = RotarySpec::new_partial(
            q_heads,
            self.config.full_attn_theta,
            self.config.full_attn_rotary_dim,
        )?;
        let swa_rope = RotarySpec::new_partial(
            q_heads,
            self.config.sliding_attn_theta,
            self.config.sliding_attn_rotary_dim,
        )?;
        let full_gqa = GqaSpec::new(
            self.config.query_heads,
            self.config.kv_heads,
            self.config.head_dim,
        )?;
        let swa_gqa = full_gqa.with_window(self.config.sliding_window)?;

        let start_pos = if use_cache { self.position } else { 0 };
        let positions: Vec<u64> = (start_pos..start_pos + tokens).collect();

        let hidden_s = Shape::new(&[tokens, h])?;
        let mut hidden = backend.allocate_f32_uninit(hidden_s, AllocationClass::Scratch)?;
        backend.copy(&mut hidden, input)?;

        let mut normed = backend.allocate_f32_uninit(hidden_s, AllocationClass::Scratch)?;
        let mut next_hidden = backend.allocate_f32_uninit(hidden_s, AllocationClass::Scratch)?;
        let mut op_out = backend.allocate_f32_uninit(hidden_s, AllocationClass::Scratch)?;

        // Reusable scratch buffers across layers.
        let mut conv_proj =
            backend.allocate_f32_uninit(Shape::new(&[tokens, 3 * h])?, AllocationClass::Scratch)?;
        let mut conv_mid = backend.allocate_f32_uninit(hidden_s, AllocationClass::Scratch)?;
        let mut q_buf =
            backend.allocate_f32_uninit(Shape::new(&[tokens, q_w])?, AllocationClass::Scratch)?;
        let mut k_buf =
            backend.allocate_f32_uninit(Shape::new(&[tokens, kv_w])?, AllocationClass::Scratch)?;
        let mut v_buf =
            backend.allocate_f32_uninit(Shape::new(&[tokens, kv_w])?, AllocationClass::Scratch)?;
        let mut q_rot =
            backend.allocate_f32_uninit(Shape::new(&[tokens, q_w])?, AllocationClass::Scratch)?;
        let mut k_rot =
            backend.allocate_f32_uninit(Shape::new(&[tokens, kv_w])?, AllocationClass::Scratch)?;
        let mut attn_buf =
            backend.allocate_f32_uninit(Shape::new(&[tokens, q_w])?, AllocationClass::Scratch)?;
        let mut gated_out =
            backend.allocate_f32_uninit(Shape::new(&[tokens, q_w])?, AllocationClass::Scratch)?;
        let mut head_gates = backend.allocate_f32_uninit(
            Shape::new(&[tokens, u64::from(self.config.query_heads)])?,
            AllocationClass::Scratch,
        )?;

        let ffn_s = Shape::new(&[tokens, ffn])?;
        let mut ffn_act = backend.allocate_f32_uninit(ffn_s, AllocationClass::Scratch)?;
        let mut ffn_s1 = backend.allocate_f32_uninit(ffn_s, AllocationClass::Scratch)?;
        let mut ffn_s2 = backend.allocate_f32_uninit(ffn_s, AllocationClass::Scratch)?;

        for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
            backend.row_rms_norm(
                &mut normed,
                &hidden,
                &layer.operator_norm,
                self.config.norm_eps,
            )?;

            match &layer.op {
                Lfm3LayerOpWeights::ShortConv(conv) => {
                    conv.in_proj.project(backend, &mut conv_proj, &normed)?;
                    if use_cache {
                        let LayerCacheState::Conv(hist) = &mut self.caches[layer_idx] else {
                            return Err(ExecutorError::BackendFailure("conv cache mismatch"));
                        };
                        backend.gated_short_convolution(
                            &mut conv_mid,
                            &conv_proj,
                            &conv.conv_kernel,
                            hist,
                            conv_spec,
                        )?;
                    } else {
                        let mut tmp_hist = backend.allocate_f32_classified(
                            Shape::new(&[u64::from(self.config.conv_width.saturating_sub(1)), h])?,
                            AllocationClass::Scratch,
                        )?;
                        backend.gated_short_convolution(
                            &mut conv_mid,
                            &conv_proj,
                            &conv.conv_kernel,
                            &mut tmp_hist,
                            conv_spec,
                        )?;
                    }
                    conv.out_proj.project(backend, &mut op_out, &conv_mid)?;
                }
                Lfm3LayerOpWeights::Attention(attn) => {
                    let is_swa = self.config.layers[layer_idx] == Lfm3LayerKind::SlidingAttention;
                    let rope = if is_swa { swa_rope } else { full_rope };
                    let gqa = if is_swa { swa_gqa } else { full_gqa };

                    attn.q_proj.project(backend, &mut q_buf, &normed)?;
                    LinearWeight::project_pair(
                        &attn.k_proj,
                        &attn.v_proj,
                        backend,
                        &mut k_buf,
                        &mut v_buf,
                        &normed,
                    )?;
                    backend.qk_norm_rope(
                        &mut q_rot,
                        &mut k_rot,
                        &q_buf,
                        &k_buf,
                        &attn.q_norm,
                        &attn.k_norm,
                        &positions,
                        rope,
                        kv_heads,
                        self.config.norm_eps,
                    )?;

                    if use_cache {
                        let LayerCacheState::Attn(kv) = &mut self.caches[layer_idx] else {
                            return Err(ExecutorError::BackendFailure("attn cache mismatch"));
                        };
                        if is_swa {
                            let prefix = u64::from(self.config.sliding_window).saturating_sub(1);
                            if prefix > 0 && kv.len > prefix && kv.len + tokens > kv.cap {
                                let start_row = kv.len - prefix;
                                let mut tmp_k = backend.allocate_f32_uninit(
                                    Shape::new(&[prefix, kv_w])?,
                                    AllocationClass::Scratch,
                                )?;
                                let mut tmp_v = backend.allocate_f32_uninit(
                                    Shape::new(&[prefix, kv_w])?,
                                    AllocationClass::Scratch,
                                )?;
                                backend.copy_rect_2d(
                                    &mut tmp_k,
                                    &kv.key_cache,
                                    RectCopy2d::new(start_row, 0, 0, 0, prefix, kv_w),
                                )?;
                                backend.copy_rect_2d(
                                    &mut tmp_v,
                                    &kv.value_cache,
                                    RectCopy2d::new(start_row, 0, 0, 0, prefix, kv_w),
                                )?;
                                backend.copy_rect_2d(
                                    &mut kv.key_cache,
                                    &tmp_k,
                                    RectCopy2d::new(0, 0, 0, 0, prefix, kv_w),
                                )?;
                                backend.copy_rect_2d(
                                    &mut kv.value_cache,
                                    &tmp_v,
                                    RectCopy2d::new(0, 0, 0, 0, prefix, kv_w),
                                )?;
                                kv.len = prefix;
                            }
                        }
                        backend.causal_gqa(
                            &mut attn_buf,
                            &q_rot,
                            &k_rot,
                            &v_buf,
                            &mut kv.key_cache,
                            &mut kv.value_cache,
                            &mut kv.len,
                            gqa,
                        )?;
                    } else {
                        let mut scratch_k = backend.allocate_f32_uninit(
                            Shape::new(&[tokens, kv_w])?,
                            AllocationClass::Scratch,
                        )?;
                        let mut scratch_v = backend.allocate_f32_uninit(
                            Shape::new(&[tokens, kv_w])?,
                            AllocationClass::Scratch,
                        )?;
                        let mut tmp_len = 0_u64;
                        backend.causal_gqa(
                            &mut attn_buf,
                            &q_rot,
                            &k_rot,
                            &v_buf,
                            &mut scratch_k,
                            &mut scratch_v,
                            &mut tmp_len,
                            gqa,
                        )?;
                    }

                    if let Some(gate_proj) = &attn.gate_proj {
                        gate_proj.project(backend, &mut head_gates, &normed)?;
                        backend.sigmoid_gate_heads(
                            &mut gated_out,
                            &attn_buf,
                            &head_gates,
                            q_heads,
                        )?;
                        attn.o_proj.project(backend, &mut op_out, &gated_out)?;
                    } else {
                        attn.o_proj.project(backend, &mut op_out, &attn_buf)?;
                    }
                }
            }

            if let Some(post_norm) = &layer.post_operator_norm {
                backend.rms_norm_add(
                    &mut next_hidden,
                    &hidden,
                    &op_out,
                    post_norm,
                    self.config.norm_eps,
                )?;
            } else {
                backend.add(&mut next_hidden, &hidden, &op_out)?;
            }
            std::mem::swap(&mut hidden, &mut next_hidden);

            // FFN block
            backend.row_rms_norm(&mut normed, &hidden, &layer.ffn_norm, self.config.norm_eps)?;
            LinearWeight::project_swiglu_pair(
                &layer.ffn.w1,
                &layer.ffn.w3,
                backend,
                &mut ffn_act,
                &normed,
                &mut ffn_s1,
                &mut ffn_s2,
            )?;
            layer.ffn.w2.project(backend, &mut op_out, &ffn_act)?;

            if let Some(post_norm) = &layer.post_ffn_norm {
                backend.rms_norm_add(
                    &mut next_hidden,
                    &hidden,
                    &op_out,
                    post_norm,
                    self.config.norm_eps,
                )?;
            } else {
                backend.add(&mut next_hidden, &hidden, &op_out)?;
            }
            std::mem::swap(&mut hidden, &mut next_hidden);
        }

        if use_cache {
            self.position = self
                .position
                .checked_add(tokens)
                .ok_or(ExecutorError::Overflow("LFM3 position overflow"))?;
        }

        backend.row_rms_norm(
            &mut normed,
            &hidden,
            &self.weights.final_norm,
            self.config.norm_eps,
        )?;
        Ok(normed)
    }
}

impl<B: EncoderOps> Lfm3BackboneExecutor<B> {
    /// Run a stateless bidirectional forward pass over `[T, H]` embeddings, returning final-normed `[T, H]`.
    ///
    /// Used by the 3-layer `MaskGIT` Depthformer where all 12 codebook positions attend to each other.
    #[allow(clippy::too_many_lines)]
    pub fn forward_embeddings_bidirectional(
        &self,
        backend: &mut B,
        input: &B::Buffer,
        tokens: u64,
    ) -> Result<B::Buffer> {
        let h = u64::from(self.config.hidden_size);
        let ffn = u64::from(self.config.ffn_size);
        let q_w = u64::from(self.config.query_heads) * u64::from(self.config.head_dim);
        let kv_w = u64::from(self.config.kv_heads) * u64::from(self.config.head_dim);
        let q_heads = PackedHeadSpec::new(self.config.query_heads, self.config.head_dim)?;
        let kv_heads = PackedHeadSpec::new(self.config.kv_heads, self.config.head_dim)?;

        let full_rope = RotarySpec::new_partial(
            q_heads,
            self.config.full_attn_theta,
            self.config.full_attn_rotary_dim,
        )?;
        let full_gqa = GqaSpec::new(
            self.config.query_heads,
            self.config.kv_heads,
            self.config.head_dim,
        )?;
        let tokens_usize = usize::try_from(tokens)
            .map_err(|_| ExecutorError::Overflow("bidirectional tokens exceeds usize"))?;
        let segments = EncoderSegments::single(tokens_usize)?;
        let positions: Vec<u64> = (0..tokens).collect();

        let hidden_s = Shape::new(&[tokens, h])?;
        let mut hidden = backend.allocate_f32_uninit(hidden_s, AllocationClass::Scratch)?;
        backend.copy(&mut hidden, input)?;

        let mut normed = backend.allocate_f32_uninit(hidden_s, AllocationClass::Scratch)?;
        let mut next_hidden = backend.allocate_f32_uninit(hidden_s, AllocationClass::Scratch)?;
        let mut op_out = backend.allocate_f32_uninit(hidden_s, AllocationClass::Scratch)?;

        let mut q_buf =
            backend.allocate_f32_uninit(Shape::new(&[tokens, q_w])?, AllocationClass::Scratch)?;
        let mut k_buf =
            backend.allocate_f32_uninit(Shape::new(&[tokens, kv_w])?, AllocationClass::Scratch)?;
        let mut v_buf =
            backend.allocate_f32_uninit(Shape::new(&[tokens, kv_w])?, AllocationClass::Scratch)?;
        let mut q_rot =
            backend.allocate_f32_uninit(Shape::new(&[tokens, q_w])?, AllocationClass::Scratch)?;
        let mut k_rot =
            backend.allocate_f32_uninit(Shape::new(&[tokens, kv_w])?, AllocationClass::Scratch)?;
        let mut attn_buf =
            backend.allocate_f32_uninit(Shape::new(&[tokens, q_w])?, AllocationClass::Scratch)?;
        let mut gated_out =
            backend.allocate_f32_uninit(Shape::new(&[tokens, q_w])?, AllocationClass::Scratch)?;
        let mut head_gates = backend.allocate_f32_uninit(
            Shape::new(&[tokens, u64::from(self.config.query_heads)])?,
            AllocationClass::Scratch,
        )?;

        let ffn_s = Shape::new(&[tokens, ffn])?;
        let mut ffn_act = backend.allocate_f32_uninit(ffn_s, AllocationClass::Scratch)?;
        let mut ffn_s1 = backend.allocate_f32_uninit(ffn_s, AllocationClass::Scratch)?;
        let mut ffn_s2 = backend.allocate_f32_uninit(ffn_s, AllocationClass::Scratch)?;

        for layer in &self.weights.layers {
            backend.row_rms_norm(
                &mut normed,
                &hidden,
                &layer.operator_norm,
                self.config.norm_eps,
            )?;

            match &layer.op {
                Lfm3LayerOpWeights::Attention(attn) => {
                    attn.q_proj.project(backend, &mut q_buf, &normed)?;
                    LinearWeight::project_pair(
                        &attn.k_proj,
                        &attn.v_proj,
                        backend,
                        &mut k_buf,
                        &mut v_buf,
                        &normed,
                    )?;
                    backend.qk_norm_rope(
                        &mut q_rot,
                        &mut k_rot,
                        &q_buf,
                        &k_buf,
                        &attn.q_norm,
                        &attn.k_norm,
                        &positions,
                        full_rope,
                        kv_heads,
                        self.config.norm_eps,
                    )?;
                    backend.bidirectional_gqa(
                        &mut attn_buf,
                        &q_rot,
                        &k_rot,
                        &v_buf,
                        &segments,
                        full_gqa,
                    )?;
                    if let Some(gate_proj) = &attn.gate_proj {
                        gate_proj.project(backend, &mut head_gates, &normed)?;
                        backend.sigmoid_gate_heads(
                            &mut gated_out,
                            &attn_buf,
                            &head_gates,
                            q_heads,
                        )?;
                        attn.o_proj.project(backend, &mut op_out, &gated_out)?;
                    } else {
                        attn.o_proj.project(backend, &mut op_out, &attn_buf)?;
                    }
                }
                Lfm3LayerOpWeights::ShortConv(_) => {
                    return Err(ExecutorError::InvalidArgument(
                        "bidirectional forward only supports attention layers",
                    ));
                }
            }

            if let Some(post_norm) = &layer.post_operator_norm {
                backend.rms_norm_add(
                    &mut next_hidden,
                    &hidden,
                    &op_out,
                    post_norm,
                    self.config.norm_eps,
                )?;
            } else {
                backend.add(&mut next_hidden, &hidden, &op_out)?;
            }
            std::mem::swap(&mut hidden, &mut next_hidden);

            backend.row_rms_norm(&mut normed, &hidden, &layer.ffn_norm, self.config.norm_eps)?;
            LinearWeight::project_swiglu_pair(
                &layer.ffn.w1,
                &layer.ffn.w3,
                backend,
                &mut ffn_act,
                &normed,
                &mut ffn_s1,
                &mut ffn_s2,
            )?;
            layer.ffn.w2.project(backend, &mut op_out, &ffn_act)?;

            if let Some(post_norm) = &layer.post_ffn_norm {
                backend.rms_norm_add(
                    &mut next_hidden,
                    &hidden,
                    &op_out,
                    post_norm,
                    self.config.norm_eps,
                )?;
            } else {
                backend.add(&mut next_hidden, &hidden, &op_out)?;
            }
            std::mem::swap(&mut hidden, &mut next_hidden);
        }

        backend.row_rms_norm(
            &mut normed,
            &hidden,
            &self.weights.final_norm,
            self.config.norm_eps,
        )?;
        Ok(normed)
    }
}

/// Streaming 8x Conv2d downsampler + 17L LFM2 audio encoder executor.
pub struct AudioEncoderExecutor<B: InferenceOps> {
    config: AudioEncoderConfig,
    downsampler: super::AudioDownsamplerWeights<B>,
    lfm: Lfm3BackboneExecutor<B>,
}

impl<B: InferenceOps> AudioEncoderExecutor<B> {
    pub fn new(
        backend: &mut B,
        config: AudioEncoderConfig,
        weights: AudioEncoderWeights<B>,
        max_cache_len: u64,
    ) -> Result<Self> {
        let lfm =
            Lfm3BackboneExecutor::new(backend, config.lfm.clone(), weights.lfm, max_cache_len)?;
        Ok(Self {
            config,
            downsampler: weights.downsampler,
            lfm,
        })
    }

    /// Encode `[128, num_frames]` log-mel features (`height = mel_bins`, `width = num_frames`)
    /// into `[num_frames / 8, 768]` audio embeddings.
    #[allow(clippy::too_many_lines)]
    pub fn encode_mel(
        &mut self,
        backend: &mut B,
        mel_frames: &[f32],
        num_frames: u32,
        use_cache: bool,
    ) -> Result<(B::Buffer, u64)> {
        let mel_bins = self.config.mel_bins;
        let c = self.config.stem_channels;
        let in_spec = Conv2dStride2Spec::new(1, c, mel_bins, num_frames, false, true)?;
        let mel_buf = backend.upload_f32_classified(
            in_spec.input_shape()?,
            mel_frames,
            AllocationClass::Scratch,
        )?;
        let mut x1 =
            backend.allocate_f32_uninit(in_spec.output_shape()?, AllocationClass::Scratch)?;
        backend.conv2d_3x3_stride2(
            &mut x1,
            &mel_buf,
            &self.downsampler.conv_in_weight,
            &self.downsampler.conv_in_bias,
            in_spec,
        )?;

        let mid_spec =
            Conv2dStride2Spec::new(c, c, in_spec.out_height(), in_spec.out_width(), true, false)?;
        let mut x2 =
            backend.allocate_f32_uninit(mid_spec.output_shape()?, AllocationClass::Scratch)?;
        backend.conv2d_3x3_stride2(
            &mut x2,
            &x1,
            &self.downsampler.conv_mid_weight,
            &self.downsampler.conv_mid_bias,
            mid_spec,
        )?;

        // Pointwise 1x1 `lin_mid` + bias + SiLU: transpose [C, H2*W2] -> [H2*W2, C], project, transpose back.
        let h2 = usize::try_from(mid_spec.out_height())
            .map_err(|_| ExecutorError::Overflow("h2 exceeds usize"))?;
        let w2 = usize::try_from(mid_spec.out_width())
            .map_err(|_| ExecutorError::Overflow("w2 exceeds usize"))?;
        let c_usize = usize::try_from(c).map_err(|_| ExecutorError::Overflow("c exceeds usize"))?;
        let hw2 = h2 * w2;
        let x2_host = read_f32_sync(backend, &x2)?;
        let mut x2_t = vec![0.0_f32; hw2 * c_usize];
        for ch in 0..c_usize {
            for pos in 0..hw2 {
                x2_t[pos * c_usize + ch] = x2_host[ch * hw2 + pos];
            }
        }
        let x2_t_s = Shape::new(&[
            u64::try_from(hw2).map_err(|_| ExecutorError::Overflow("hw2"))?,
            u64::from(c),
        ])?;
        let x2_t_buf = backend.upload_f32_classified(x2_t_s, &x2_t, AllocationClass::Scratch)?;
        let mut lin_mid_out = backend.allocate_f32_uninit(x2_t_s, AllocationClass::Scratch)?;
        let mut lin_mid_b = backend.allocate_f32_uninit(x2_t_s, AllocationClass::Scratch)?;
        let mut lin_mid_act = backend.allocate_f32_uninit(x2_t_s, AllocationClass::Scratch)?;
        self.downsampler
            .lin_mid_weight
            .project(backend, &mut lin_mid_out, &x2_t_buf)?;
        backend.add_bias(&mut lin_mid_b, &lin_mid_out, &self.downsampler.lin_mid_bias)?;
        backend.silu(&mut lin_mid_act, &lin_mid_b)?;
        let lin_mid_host = read_f32_sync(backend, &lin_mid_act)?;
        let mut x2_nchw = vec![0.0_f32; c_usize * hw2];
        for ch in 0..c_usize {
            for pos in 0..hw2 {
                x2_nchw[ch * hw2 + pos] = lin_mid_host[pos * c_usize + ch];
            }
        }
        let x2_nchw_buf = backend.upload_f32_classified(
            mid_spec.output_shape()?,
            &x2_nchw,
            AllocationClass::Scratch,
        )?;

        let end_spec = Conv2dStride2Spec::new(
            c,
            c,
            mid_spec.out_height(),
            mid_spec.out_width(),
            true,
            false,
        )?;
        let mut x3 =
            backend.allocate_f32_uninit(end_spec.output_shape()?, AllocationClass::Scratch)?;
        backend.conv2d_3x3_stride2(
            &mut x3,
            &x2_nchw_buf,
            &self.downsampler.conv_end_weight,
            &self.downsampler.conv_end_bias,
            end_spec,
        )?;

        // Pointwise 1x1 `lin_end` + bias + SiLU, then flatten [C, H3, W3] -> [H3, C * W3].
        let h3 = usize::try_from(end_spec.out_height())
            .map_err(|_| ExecutorError::Overflow("h3 exceeds usize"))?;
        let w3 = usize::try_from(end_spec.out_width())
            .map_err(|_| ExecutorError::Overflow("w3 exceeds usize"))?;
        let hw3 = h3 * w3;
        let x3_host = read_f32_sync(backend, &x3)?;
        let mut x3_t = vec![0.0_f32; hw3 * c_usize];
        for ch in 0..c_usize {
            for pos in 0..hw3 {
                x3_t[pos * c_usize + ch] = x3_host[ch * hw3 + pos];
            }
        }
        let x3_t_s = Shape::new(&[
            u64::try_from(hw3).map_err(|_| ExecutorError::Overflow("hw3"))?,
            u64::from(c),
        ])?;
        let x3_t_buf = backend.upload_f32_classified(x3_t_s, &x3_t, AllocationClass::Scratch)?;
        let mut lin_end_out = backend.allocate_f32_uninit(x3_t_s, AllocationClass::Scratch)?;
        let mut lin_end_b = backend.allocate_f32_uninit(x3_t_s, AllocationClass::Scratch)?;
        let mut lin_end_act = backend.allocate_f32_uninit(x3_t_s, AllocationClass::Scratch)?;
        self.downsampler
            .lin_end_weight
            .project(backend, &mut lin_end_out, &x3_t_buf)?;
        backend.add_bias(&mut lin_end_b, &lin_end_out, &self.downsampler.lin_end_bias)?;
        backend.silu(&mut lin_end_act, &lin_end_b)?;
        let lin_end_host = read_f32_sync(backend, &lin_end_act)?;

        // Flatten [C, H3=mel_bins/8, W3=num_frames/8] -> [W3, C * H3] matching PyTorch
        // `hidden_states.flatten(1, 2)` -> `lin_out` -> `.transpose(1, 2)`.
        let flat_w = c_usize * h3;
        let mut flat = vec![0.0_f32; w3 * flat_w];
        for t in 0..w3 {
            for ch in 0..c_usize {
                for f in 0..h3 {
                    let pos = f * w3 + t;
                    flat[t * flat_w + ch * h3 + f] = lin_end_host[pos * c_usize + ch];
                }
            }
        }
        let w3_u64 = u64::try_from(w3).map_err(|_| ExecutorError::Overflow("w3"))?;
        let flat_buf = backend.upload_f32_classified(
            Shape::new(&[
                w3_u64,
                u64::try_from(flat_w).map_err(|_| ExecutorError::Overflow("flat_w"))?,
            ])?,
            &flat,
            AllocationClass::Scratch,
        )?;

        let enc_h = u64::from(self.config.lfm.hidden_size);
        let stem_s = Shape::new(&[w3_u64, enc_h])?;
        let mut stem_lin = backend.allocate_f32_uninit(stem_s, AllocationClass::Scratch)?;
        let mut stem_out = backend.allocate_f32_uninit(stem_s, AllocationClass::Scratch)?;
        self.downsampler
            .lin_out_weight
            .project(backend, &mut stem_lin, &flat_buf)?;
        backend.add_bias(&mut stem_out, &stem_lin, &self.downsampler.lin_out_bias)?;

        let encoded = self
            .lfm
            .forward_embeddings(backend, &stem_out, w3_u64, use_cache)?;
        Ok((encoded, w3_u64))
    }
}

/// Per-stage wall-clock timings (milliseconds) for one Detector E step.
#[derive(Clone, Copy, Debug, Default)]
pub struct TurnStepTimings {
    pub encoder_ms: f64,
    pub projector_ms: f64,
    pub backbone_ms: f64,
    pub readout_ms: f64,
    pub sync_ms: f64,
    pub total_ms: f64,
}

/// Output of one Detector E streaming turn-detection step.
#[derive(Clone, Debug)]
pub struct TurnStepOutput {
    pub logits: [f32; 8],
    pub argmax: usize,
    pub seq_len: u64,
    pub timings: TurnStepTimings,
}

/// Complete Detector E streaming turn-detection executor (`audio_encoder` + `audio_projector` + 24L `LFM3` + 8-way readout).
pub struct TurnDetectorExecutor<B: InferenceOps> {
    audio_encoder: AudioEncoderExecutor<B>,
    projector_cfg: AudioProjectorConfig,
    projector: AudioProjectorWeights<B>,
    lm: Lfm3BackboneExecutor<B>,
    readout_weight: B::Buffer,
}

impl<B: InferenceOps> TurnDetectorExecutor<B> {
    pub fn new(
        backend: &mut B,
        enc_cfg: AudioEncoderConfig,
        proj_cfg: AudioProjectorConfig,
        lm_cfg: Lfm3BackboneConfig,
        weights: TurnDetectorWeights<B>,
    ) -> Result<Self> {
        let audio_encoder = AudioEncoderExecutor::new(backend, enc_cfg, weights.audio_encoder, 64)?;
        let lm = Lfm3BackboneExecutor::new(backend, lm_cfg, weights.language_model, 512)?;
        Ok(Self {
            audio_encoder,
            projector_cfg: proj_cfg,
            projector: weights.audio_projector,
            lm,
            readout_weight: weights.readout_weight,
        })
    }

    /// Project `[T, 768]` audio encoder outputs -> `[T, 2048]` LM embeddings.
    pub fn project_audio(
        &self,
        backend: &mut B,
        audio_hidden: &B::Buffer,
        tokens: u64,
    ) -> Result<B::Buffer> {
        let in_d = u64::from(self.projector_cfg.in_dim);
        let mid_d = u64::from(self.projector_cfg.mid_dim);
        let out_d = u64::from(self.projector_cfg.out_dim);

        let mut ln =
            backend.allocate_f32_uninit(Shape::new(&[tokens, in_d])?, AllocationClass::Scratch)?;
        backend.layer_norm(
            &mut ln,
            audio_hidden,
            &self.projector.layer_norm_weight,
            &self.projector.layer_norm_bias,
            self.projector_cfg.norm_eps,
        )?;
        let mut l1 =
            backend.allocate_f32_uninit(Shape::new(&[tokens, mid_d])?, AllocationClass::Scratch)?;
        let mut l1b =
            backend.allocate_f32_uninit(Shape::new(&[tokens, mid_d])?, AllocationClass::Scratch)?;
        let mut gelu =
            backend.allocate_f32_uninit(Shape::new(&[tokens, mid_d])?, AllocationClass::Scratch)?;
        self.projector
            .linear_1_weight
            .project(backend, &mut l1, &ln)?;
        backend.add_bias(&mut l1b, &l1, &self.projector.linear_1_bias)?;
        backend.gelu(&mut gelu, &l1b)?;

        let mut l2 =
            backend.allocate_f32_uninit(Shape::new(&[tokens, out_d])?, AllocationClass::Scratch)?;
        let mut l2b =
            backend.allocate_f32_uninit(Shape::new(&[tokens, out_d])?, AllocationClass::Scratch)?;
        self.projector
            .linear_2_weight
            .project(backend, &mut l2, &gelu)?;
        backend.add_bias(&mut l2b, &l2, &self.projector.linear_2_bias)?;
        Ok(l2b)
    }

    /// Run one complete Detector E step:
    /// `mel_frames [num_frames, 128]` -> `audio_encoder` -> `audio_projector` ->
    /// assemble `[prefix_ids, (optional prior history), embed(playing), 4x audio, embed(':')]` ->
    /// stateless 24L LFM3 forward (`use_cache = false`) -> 8-way readout logits `'A'..'H'`.
    pub fn run_step(
        &mut self,
        backend: &mut B,
        prefix_ids: &[u32],
        mel_frames: &[f32],
        num_frames: u32,
        playing: bool,
        history_steps: usize,
    ) -> Result<TurnStepOutput> {
        let total_t0 = std::time::Instant::now();

        let t0 = std::time::Instant::now();
        let (audio_hidden, audio_tokens) = self
            .audio_encoder
            .encode_mel(backend, mel_frames, num_frames, false)?;
        sync_fence(backend)?;
        let encoder_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = std::time::Instant::now();
        let projected = self.project_audio(backend, &audio_hidden, audio_tokens)?;
        sync_fence(backend)?;
        let projector_ms = t1.elapsed().as_secs_f64() * 1e3;

        // Assemble [prefix_ids | history_steps * 6 | playing_tok | audio_tokens | ':'].
        let h = u64::from(self.lm.config().hidden_size);
        let prefix_len =
            u64::try_from(prefix_ids.len()).map_err(|_| ExecutorError::Overflow("prefix_len"))?;
        let step_len = 1 + audio_tokens + 1;
        let total_steps = u64::try_from(history_steps + 1)
            .map_err(|_| ExecutorError::Overflow("history_steps"))?;
        let seq_len = prefix_len + total_steps * step_len;

        let prefix_emb = self.lm.embed_tokens(backend, prefix_ids)?;
        let play_tok = if playing { 25_u32 } else { 24_u32 };
        let delim_emb = self.lm.embed_tokens(backend, &[play_tok, 34_u32])?;

        let mut seq_emb =
            backend.allocate_f32_uninit(Shape::new(&[seq_len, h])?, AllocationClass::Scratch)?;
        backend.copy_rect_2d(
            &mut seq_emb,
            &prefix_emb,
            RectCopy2d::new(0, 0, 0, 0, prefix_len, h),
        )?;
        for s in 0..total_steps {
            let base_row = prefix_len + s * step_len;
            backend.copy_rect_2d(
                &mut seq_emb,
                &delim_emb,
                RectCopy2d::new(0, 0, base_row, 0, 1, h),
            )?;
            backend.copy_rect_2d(
                &mut seq_emb,
                &projected,
                RectCopy2d::new(0, 0, base_row + 1, 0, audio_tokens, h),
            )?;
            backend.copy_rect_2d(
                &mut seq_emb,
                &delim_emb,
                RectCopy2d::new(1, 0, base_row + 1 + audio_tokens, 0, 1, h),
            )?;
        }

        let t2 = std::time::Instant::now();
        let lm_out = self
            .lm
            .forward_embeddings(backend, &seq_emb, seq_len, false)?;
        sync_fence(backend)?;
        let backbone_ms = t2.elapsed().as_secs_f64() * 1e3;

        let t3 = std::time::Instant::now();
        let mut last_row =
            backend.allocate_f32_uninit(Shape::new(&[1, h])?, AllocationClass::Scratch)?;
        backend.copy_rect_2d(
            &mut last_row,
            &lm_out,
            RectCopy2d::new(seq_len - 1, 0, 0, 0, 1, h),
        )?;
        let mut logits_buf =
            backend.allocate_f32_uninit(Shape::new(&[1, 8])?, AllocationClass::Scratch)?;
        backend.linear(&mut logits_buf, &last_row, &self.readout_weight)?;
        let readout_ms = t3.elapsed().as_secs_f64() * 1e3;

        let t4 = std::time::Instant::now();
        let logits_vec = read_f32_sync(backend, &logits_buf)?;
        let sync_ms = t4.elapsed().as_secs_f64() * 1e3;
        let total_ms = total_t0.elapsed().as_secs_f64() * 1e3;

        let mut logits = [0.0_f32; 8];
        logits.copy_from_slice(&logits_vec[..8]);
        let mut argmax = 0_usize;
        let mut best = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best {
                best = v;
                argmax = i;
            }
        }

        Ok(TurnStepOutput {
            logits,
            argmax,
            seq_len,
            timings: TurnStepTimings {
                encoder_ms,
                projector_ms,
                backbone_ms,
                readout_ms,
                sync_ms,
                total_ms,
            },
        })
    }
}

#[cfg(test)]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::expect_used
)]
mod tests {
    use super::*;
    use crate::lfm3::{Lfm3AttnWeights, Lfm3ConvWeights, Lfm3FfnWeights, Lfm3LayerWeights};
    use minifield_backend_cpu::CpuBackend;
    use minifield_engine_api::ResourceLimits;

    fn tiny_limits() -> ResourceLimits {
        ResourceLimits {
            max_allocation_bytes: 16 << 20,
            max_total_bytes: 64 << 20,
            max_pending_operations: 64,
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn synthetic_lfm3_backbone_cached_matches_stateless_forward() {
        let mut backend = CpuBackend::new(1, tiny_limits());
        let cfg = Lfm3BackboneConfig {
            hidden_size: 16,
            ffn_size: 32,
            vocab_size: 64,
            query_heads: 4,
            kv_heads: 2,
            head_dim: 4,
            conv_width: 3,
            sliding_window: 2,
            full_attn_theta: 1_000_000.0,
            full_attn_rotary_dim: 2,
            sliding_attn_theta: 10_000.0,
            sliding_attn_rotary_dim: 4,
            norm_eps: 1e-5,
            use_sandwich_norm: true,
            use_attn_gate: true,
            layers: vec![
                Lfm3LayerKind::ShortConv,
                Lfm3LayerKind::FullAttention,
                Lfm3LayerKind::SlidingAttention,
            ],
        };

        let make_dense = |b: &mut CpuBackend, r: u64, c: u64, scale: f32| {
            let vals: Vec<f32> = (0..(r * c) as usize)
                .map(|i| (((i * 7 + 3) % 13) as f32 - 6.0) * scale)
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

        let layers = vec![
            Lfm3LayerWeights {
                operator_norm: ones(&mut backend, 16),
                post_operator_norm: Some(ones(&mut backend, 16)),
                op: Lfm3LayerOpWeights::ShortConv(Lfm3ConvWeights {
                    in_proj: make_dense(&mut backend, 48, 16, 0.05),
                    conv_kernel: backend
                        .upload_f32_classified(
                            Shape::new(&[16, 3]).expect("s"),
                            &[0.2; 48],
                            AllocationClass::Weight,
                        )
                        .expect("ker"),
                    out_proj: make_dense(&mut backend, 16, 16, 0.05),
                }),
                ffn_norm: ones(&mut backend, 16),
                post_ffn_norm: Some(ones(&mut backend, 16)),
                ffn: Lfm3FfnWeights {
                    w1: make_dense(&mut backend, 32, 16, 0.05),
                    w3: make_dense(&mut backend, 32, 16, 0.05),
                    w2: make_dense(&mut backend, 16, 32, 0.05),
                },
            },
            Lfm3LayerWeights {
                operator_norm: ones(&mut backend, 16),
                post_operator_norm: Some(ones(&mut backend, 16)),
                op: Lfm3LayerOpWeights::Attention(Lfm3AttnWeights {
                    q_proj: make_dense(&mut backend, 16, 16, 0.05),
                    k_proj: make_dense(&mut backend, 8, 16, 0.05),
                    v_proj: make_dense(&mut backend, 8, 16, 0.05),
                    o_proj: make_dense(&mut backend, 16, 16, 0.05),
                    q_norm: ones(&mut backend, 4),
                    k_norm: ones(&mut backend, 4),
                    gate_proj: Some(make_dense(&mut backend, 4, 16, 0.05)),
                }),
                ffn_norm: ones(&mut backend, 16),
                post_ffn_norm: Some(ones(&mut backend, 16)),
                ffn: Lfm3FfnWeights {
                    w1: make_dense(&mut backend, 32, 16, 0.05),
                    w3: make_dense(&mut backend, 32, 16, 0.05),
                    w2: make_dense(&mut backend, 16, 32, 0.05),
                },
            },
            Lfm3LayerWeights {
                operator_norm: ones(&mut backend, 16),
                post_operator_norm: Some(ones(&mut backend, 16)),
                op: Lfm3LayerOpWeights::Attention(Lfm3AttnWeights {
                    q_proj: make_dense(&mut backend, 16, 16, 0.05),
                    k_proj: make_dense(&mut backend, 8, 16, 0.05),
                    v_proj: make_dense(&mut backend, 8, 16, 0.05),
                    o_proj: make_dense(&mut backend, 16, 16, 0.05),
                    q_norm: ones(&mut backend, 4),
                    k_norm: ones(&mut backend, 4),
                    gate_proj: Some(make_dense(&mut backend, 4, 16, 0.05)),
                }),
                ffn_norm: ones(&mut backend, 16),
                post_ffn_norm: Some(ones(&mut backend, 16)),
                ffn: Lfm3FfnWeights {
                    w1: make_dense(&mut backend, 32, 16, 0.05),
                    w3: make_dense(&mut backend, 32, 16, 0.05),
                    w2: make_dense(&mut backend, 16, 32, 0.05),
                },
            },
        ];

        let weights = Lfm3BackboneWeights {
            embed_tokens: Some(make_dense(&mut backend, 64, 16, 0.1)),
            layers,
            final_norm: ones(&mut backend, 16),
        };
        let mut exec = Lfm3BackboneExecutor::new(&mut backend, cfg, weights, 16).expect("exec");

        let full_emb = exec
            .embed_tokens(&mut backend, &[1, 5, 12, 3])
            .expect("emb");
        let stateless = exec
            .forward_embeddings(&mut backend, &full_emb, 4, false)
            .expect("stateless");
        let want = stateless.as_slice().to_vec();

        // Now run 2 + 1 + 1 cached and verify exact parity!
        exec.reset_cache(&mut backend).expect("reset");
        let e0 = exec.embed_tokens(&mut backend, &[1, 5]).expect("e0");
        let o0 = exec
            .forward_embeddings(&mut backend, &e0, 2, true)
            .expect("o0");
        let e1 = exec.embed_tokens(&mut backend, &[12]).expect("e1");
        let o1 = exec
            .forward_embeddings(&mut backend, &e1, 1, true)
            .expect("o1");
        let e2 = exec.embed_tokens(&mut backend, &[3]).expect("e2");
        let o2 = exec
            .forward_embeddings(&mut backend, &e2, 1, true)
            .expect("o2");

        let mut got = Vec::new();
        got.extend_from_slice(o0.as_slice());
        got.extend_from_slice(o1.as_slice());
        got.extend_from_slice(o2.as_slice());

        for (i, (&a, &b)) in want.iter().zip(&got).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5,
                "cached vs stateless mismatch at {i}: {a} vs {b}"
            );
        }

        // Snapshot/rollback test: snapshot after [1, 5], diverge with [9, 10], restore, replay [12, 3].
        exec.reset_cache(&mut backend).expect("reset2");
        let e0 = exec.embed_tokens(&mut backend, &[1, 5]).expect("e0");
        let _ = exec
            .forward_embeddings(&mut backend, &e0, 2, true)
            .expect("o0");
        let snap = exec.snapshot_state(&backend).expect("snap");
        let diverge = exec.embed_tokens(&mut backend, &[9, 10, 11]).expect("div");
        let _ = exec
            .forward_embeddings(&mut backend, &diverge, 3, true)
            .expect("div_out");
        exec.restore_state(&mut backend, &snap).expect("restore");
        assert_eq!(exec.position(), 2);
        let tail = exec.embed_tokens(&mut backend, &[12, 3]).expect("tail");
        let replayed = exec
            .forward_embeddings(&mut backend, &tail, 2, true)
            .expect("replayed");
        for (i, (&a, &b)) in want[32..64].iter().zip(replayed.as_slice()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5,
                "snapshot rollback mismatch at {i}: {a} vs {b}"
            );
        }
    }
}
