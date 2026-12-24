//! Lightweight native CUDA microbenchmark for LFM3-Audio and Detector E shapes.
//!
//! Runs >= 2 warmups and >= 5 measured cycles per workload on GPU 0 and prints
//! a JSON summary with median, min, and max milliseconds.

#[cfg(target_os = "linux")]
#[allow(clippy::expect_used)]
fn sync_gpu(gpu: &minifield_backend_cuda::CudaBackend) {
    use minifield_engine_api::{CompletionPoll, InferenceCompletion, InferenceOps};
    let mut fence = gpu.fence().expect("fence");
    loop {
        match fence.poll_step() {
            CompletionPoll::Ready(res) => {
                res.expect("fence");
                return;
            }
            CompletionPoll::Pending => std::hint::spin_loop(),
        }
    }
}

#[cfg(target_os = "linux")]
fn measure(
    gpu: &minifield_backend_cuda::CudaBackend,
    name: &str,
    warmups: usize,
    cycles: usize,
    mut body: impl FnMut(&minifield_backend_cuda::CudaBackend),
) {
    use std::time::Instant;
    for _ in 0..warmups {
        body(gpu);
        sync_gpu(gpu);
    }
    let mut samples = Vec::with_capacity(cycles);
    for _ in 0..cycles {
        let t0 = Instant::now();
        body(gpu);
        sync_gpu(gpu);
        samples.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    samples.sort_by(f64::total_cmp);
    let median = samples[samples.len() / 2];
    let min = samples[0];
    let max = samples[samples.len() - 1];
    println!(
        "{{\"workload\":\"{name}\",\"median_ms\":{median:.3},\"min_ms\":{min:.3},\"max_ms\":{max:.3}}}"
    );
}

#[cfg(target_os = "linux")]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::expect_used,
    clippy::too_many_lines
)]
fn run_bench() {
    use minifield_backend_cuda::CudaBackend;
    use minifield_engine_api::{
        AllocationClass, GatedShortConvSpec, GqaSpec, InferenceOps, PackedHeadSpec, ResourceLimits,
        RotarySpec, Shape,
    };

    let limits = ResourceLimits {
        max_allocation_bytes: 2 << 30,
        max_total_bytes: 6 << 30,
        max_pending_operations: 256,
    };
    let mut gpu = CudaBackend::new(1, limits).expect("CUDA device 0 required");
    let info = gpu.device_info().clone();

    println!(
        "{{\"device\":\"{}\",\"sm\":\"sm_{}{}\",\"driver\":{}}}",
        info.name, info.compute_major, info.compute_minor, info.driver_version
    );

    // 1. LFM3 24L shapes: H=2048, FFN=7680, D=128, Q=16, KV=4, L=7, W=256 (T=1 and T=128)
    for (label, tokens) in [("lfm3_t1", 1_u64), ("lfm3_t128", 128_u64)] {
        let x = gpu
            .allocate_f32(Shape::new(&[tokens, 2048]).expect("s"))
            .expect("x");
        let w_ffn_c = gpu
            .upload_u8_classified(
                Shape::new(&[7680, 2048]).expect("s"),
                &vec![1_u8; 7680 * 2048],
                AllocationClass::Weight,
            )
            .expect("wc");
        let w_ffn_s = gpu
            .upload_f32_classified(
                Shape::new(&[7680, 16]).expect("s"),
                &vec![0.01_f32; 7680 * 16],
                AllocationClass::Weight,
            )
            .expect("ws");
        let mut ffn_out = gpu
            .allocate_f32(Shape::new(&[tokens, 7680]).expect("s"))
            .expect("fo");
        measure(
            &gpu,
            &format!("{label}_int8_swiglu_pair_2048x7680"),
            2,
            5,
            |b| {
                b.packed_swiglu_pair(&mut ffn_out, &x, &w_ffn_c, &w_ffn_s, &w_ffn_c, &w_ffn_s)
                    .expect("swiglu_pair");
            },
        );

        let q_s = Shape::new(&[tokens, 2048]).expect("s");
        let kv_s = Shape::new(&[tokens, 512]).expect("s");
        let q = gpu.allocate_f32(q_s).expect("q");
        let k = gpu.allocate_f32(kv_s).expect("k");
        let v = gpu.allocate_f32(kv_s).expect("v");
        let mut kc = gpu
            .allocate_f32_classified(Shape::new(&[512, 512]).expect("s"), AllocationClass::Cache)
            .expect("kc");
        let mut vc = gpu
            .allocate_f32_classified(Shape::new(&[512, 512]).expect("s"), AllocationClass::Cache)
            .expect("vc");
        let mut attn_out = gpu.allocate_f32(q_s).expect("ao");
        let gqa = GqaSpec::new(16, 4, 128)
            .expect("gqa")
            .with_window(256)
            .expect("w");
        let init_len = if tokens == 1 { 255_u64 } else { 0_u64 };
        measure(&gpu, &format!("{label}_gqa_q16_kv4_d128_w256"), 2, 5, |b| {
            let mut len = init_len;
            b.causal_gqa(&mut attn_out, &q, &k, &v, &mut kc, &mut vc, &mut len, gqa)
                .expect("gqa");
        });

        let proj = gpu
            .allocate_f32(Shape::new(&[tokens, 6144]).expect("s"))
            .expect("proj");
        let ker = gpu
            .allocate_f32_classified(Shape::new(&[2048, 7]).expect("s"), AllocationClass::Weight)
            .expect("ker");
        let mut hist = gpu
            .allocate_f32_classified(Shape::new(&[6, 2048]).expect("s"), AllocationClass::Cache)
            .expect("hist");
        let mut conv_out = gpu.allocate_f32(q_s).expect("co");
        let conv_spec = GatedShortConvSpec::new(2048, 7).expect("cs");
        measure(&gpu, &format!("{label}_short_conv_h2048_l7"), 2, 5, |b| {
            b.gated_short_convolution(&mut conv_out, &proj, &ker, &mut hist, conv_spec)
                .expect("conv");
        });

        let q_h = PackedHeadSpec::new(16, 128).expect("qh");
        let kv_h = PackedHeadSpec::new(4, 128).expect("kvh");
        let rope = RotarySpec::new_partial(q_h, 1_000_000.0, 64).expect("rope");
        let q_in = gpu.allocate_f32(q_s).expect("qi");
        let k_in = gpu.allocate_f32(kv_s).expect("ki");
        let qw = gpu
            .allocate_f32(Shape::new(&[128]).expect("s"))
            .expect("qw");
        let kw = gpu
            .allocate_f32(Shape::new(&[128]).expect("s"))
            .expect("kw");
        let mut qo = gpu.allocate_f32(q_s).expect("qo");
        let mut ko = gpu.allocate_f32(kv_s).expect("ko");
        let pos: Vec<u64> = (0..tokens).collect();
        measure(&gpu, &format!("{label}_qk_norm_rope_d128_p64"), 2, 5, |b| {
            b.qk_norm_rope(
                &mut qo, &mut ko, &q_in, &k_in, &qw, &kw, &pos, rope, kv_h, 1e-5,
            )
            .expect("qk_norm_rope");
        });
    }

    // 2. Audio Encoder: H=768, D=96, Q=8, KV=4, W=32, T=32
    {
        let q = gpu
            .allocate_f32(Shape::new(&[32, 768]).expect("s"))
            .expect("q");
        let k = gpu
            .allocate_f32(Shape::new(&[32, 384]).expect("s"))
            .expect("k");
        let v = gpu
            .allocate_f32(Shape::new(&[32, 384]).expect("s"))
            .expect("v");
        let mut kc = gpu
            .allocate_f32(Shape::new(&[64, 384]).expect("s"))
            .expect("kc");
        let mut vc = gpu
            .allocate_f32(Shape::new(&[64, 384]).expect("s"))
            .expect("vc");
        let mut out = gpu
            .allocate_f32(Shape::new(&[32, 768]).expect("s"))
            .expect("o");
        let spec = GqaSpec::new(8, 4, 96)
            .expect("gqa")
            .with_window(32)
            .expect("w");
        measure(&gpu, "audio_enc_t32_gqa_q8_kv4_d96_w32", 2, 5, |b| {
            let mut len = 0_u64;
            b.causal_gqa(&mut out, &q, &k, &v, &mut kc, &mut vc, &mut len, spec)
                .expect("gqa");
        });
    }

    // 3. Depthformer: H=1024, D=32, Q=32, KV=8, T=12
    {
        let q = gpu
            .allocate_f32(Shape::new(&[12, 1024]).expect("s"))
            .expect("q");
        let k = gpu
            .allocate_f32(Shape::new(&[12, 256]).expect("s"))
            .expect("k");
        let v = gpu
            .allocate_f32(Shape::new(&[12, 256]).expect("s"))
            .expect("v");
        let mut kc = gpu
            .allocate_f32(Shape::new(&[32, 256]).expect("s"))
            .expect("kc");
        let mut vc = gpu
            .allocate_f32(Shape::new(&[32, 256]).expect("s"))
            .expect("vc");
        let mut out = gpu
            .allocate_f32(Shape::new(&[12, 1024]).expect("s"))
            .expect("o");
        let spec = GqaSpec::new(32, 8, 32).expect("gqa");
        measure(&gpu, "depthformer_t12_gqa_q32_kv8_d32", 2, 5, |b| {
            let mut len = 0_u64;
            b.causal_gqa(&mut out, &q, &k, &v, &mut kc, &mut vc, &mut len, spec)
                .expect("gqa");
        });
    }

    // 4. Liquid-Codec: H=512, D=64, Q=8, KV=2, W=30, T=6
    {
        let q = gpu
            .allocate_f32(Shape::new(&[6, 512]).expect("s"))
            .expect("q");
        let k = gpu
            .allocate_f32(Shape::new(&[6, 128]).expect("s"))
            .expect("k");
        let v = gpu
            .allocate_f32(Shape::new(&[6, 128]).expect("s"))
            .expect("v");
        let mut kc = gpu
            .allocate_f32(Shape::new(&[64, 128]).expect("s"))
            .expect("kc");
        let mut vc = gpu
            .allocate_f32(Shape::new(&[64, 128]).expect("s"))
            .expect("vc");
        let mut out = gpu
            .allocate_f32(Shape::new(&[6, 512]).expect("s"))
            .expect("o");
        let spec = GqaSpec::new(8, 2, 64)
            .expect("gqa")
            .with_window(30)
            .expect("w");
        measure(&gpu, "liquid_codec_t6_gqa_q8_kv2_d64_w30", 2, 5, |b| {
            let mut len = 24_u64;
            b.causal_gqa(&mut out, &q, &k, &v, &mut kc, &mut vc, &mut len, spec)
                .expect("gqa");
        });
    }

    // 5. Argmax V=128000
    {
        let logits = gpu
            .allocate_f32(Shape::new(&[1, 128_000]).expect("s"))
            .expect("logits");
        let mut out = gpu.allocate_f32(Shape::new(&[1]).expect("s")).expect("out");
        measure(&gpu, "argmax_t1_v128000", 2, 5, |b| {
            b.argmax(&mut out, &logits).expect("argmax");
        });
    }
}

fn main() {
    #[cfg(target_os = "linux")]
    run_bench();
    #[cfg(not(target_os = "linux"))]
    eprintln!("cuda_bench requires Linux with a native CUDA GPU");
}
