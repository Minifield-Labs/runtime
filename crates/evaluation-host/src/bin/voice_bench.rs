//! Voice benchmark and Detector E native INT8 parity runner.
//!
//! ```text
//! minifield-voice-bench --mode towers [--warmups 2] [--cycles 5]
//! minifield-voice-bench --mode detector --detector-dir <DIR> [--input-json <JSON>] [--seq-lens 84,150,240,318] [--warmups 2] [--cycles 5]
//! ```

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::too_many_lines
)]

use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{
    AllocationClass, CompletionPoll, InferenceCompletion, InferenceOps, ResourceLimits, Shape,
};
use minifield_executor_core::lfm3::{
    AudioEncoderConfig, AudioProjectorConfig, Lfm3AttnWeights, Lfm3BackboneConfig,
    Lfm3BackboneExecutor, Lfm3BackboneWeights, Lfm3ConvWeights, Lfm3FfnWeights, Lfm3LayerKind,
    Lfm3LayerOpWeights, Lfm3LayerWeights, LinearWeight, TurnDetectorExecutor,
    load_turn_detector_weights,
};
use serde::Deserialize;
use serde_json::json;
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

type BenchResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct CliArgs {
    mode: String,
    backend: String,
    detector_dir: Option<PathBuf>,
    input_json: Option<PathBuf>,
    seq_lens: Vec<usize>,
    warmups: usize,
    cycles: usize,
}

#[derive(Deserialize)]
struct DetectorInputJson {
    prefix_ids: Vec<u32>,
    mel_frames: Vec<f32>,
    num_frames: u32,
    #[serde(default)]
    playing: bool,
    #[serde(default)]
    history_steps: usize,
}

fn parse_args() -> BenchResult<CliArgs> {
    let mut args = std::env::args().skip(1);
    let mut mode = "towers".to_owned();
    let mut backend = if cfg!(all(feature = "cuda", target_os = "linux")) {
        "cuda".to_owned()
    } else {
        "cpu".to_owned()
    };
    let mut detector_dir = None;
    let mut input_json = None;
    let mut seq_lens = vec![84_usize, 150, 240, 318];
    let mut warmups = 2_usize;
    let mut cycles = 5_usize;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--mode" => mode = args.next().ok_or("--mode requires a value")?,
            "--backend" => backend = args.next().ok_or("--backend requires a value")?,
            "--detector-dir" => {
                detector_dir = Some(PathBuf::from(
                    args.next().ok_or("--detector-dir requires a path")?,
                ));
            }
            "--input-json" => {
                input_json = Some(PathBuf::from(
                    args.next().ok_or("--input-json requires a path")?,
                ));
            }
            "--seq-lens" => {
                let raw = args.next().ok_or("--seq-lens requires a value")?;
                seq_lens = raw
                    .split(',')
                    .map(|s| s.trim().parse::<usize>())
                    .collect::<std::result::Result<Vec<_>, _>>()?;
            }
            "--warmups" => {
                warmups = args.next().ok_or("--warmups requires a number")?.parse()?;
            }
            "--cycles" => {
                cycles = args.next().ok_or("--cycles requires a number")?.parse()?;
            }
            other => return Err(format!("unknown argument: {other}").into()),
        }
    }
    Ok(CliArgs {
        mode,
        backend,
        detector_dir,
        input_json,
        seq_lens,
        warmups,
        cycles,
    })
}

fn limits() -> ResourceLimits {
    ResourceLimits {
        max_allocation_bytes: 2 << 30,
        max_total_bytes: 10 << 30,
        max_pending_operations: 4096,
    }
}

fn sync_backend<B: InferenceOps>(backend: &B) -> BenchResult<()> {
    let mut fence = backend.fence()?;
    loop {
        match fence.poll_step() {
            CompletionPoll::Ready(res) => return Ok(res?),
            CompletionPoll::Pending => std::hint::spin_loop(),
        }
    }
}

fn load_shards(dir: &Path) -> BenchResult<Vec<Vec<u8>>> {
    let mut paths: Vec<PathBuf> = fs::read_dir(dir)?
        .filter_map(std::result::Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    paths.sort();
    if paths.is_empty() {
        return Err(format!("no .safetensors shards found in {}", dir.display()).into());
    }
    let mut shards = Vec::with_capacity(paths.len());
    for p in paths {
        shards.push(fs::read(p)?);
    }
    Ok(shards)
}

fn make_synth_packed<B: InferenceOps>(
    backend: &mut B,
    out_dim: u64,
    in_dim: u64,
) -> BenchResult<LinearWeight<B>> {
    if in_dim % 128 == 0 {
        let codes = vec![1_u8; usize::try_from(out_dim * in_dim)?];
        let scales = vec![0.01_f32; usize::try_from(out_dim * (in_dim / 128))?];
        Ok(LinearWeight::Packed {
            codes: backend.upload_u8_classified(
                Shape::new(&[out_dim, in_dim])?,
                &codes,
                AllocationClass::Weight,
            )?,
            scales: backend.upload_f32_classified(
                Shape::new(&[out_dim, in_dim / 128])?,
                &scales,
                AllocationClass::Weight,
            )?,
        })
    } else {
        let vals = vec![0.01_f32; usize::try_from(out_dim * in_dim)?];
        Ok(LinearWeight::Dense(backend.upload_f32_classified(
            Shape::new(&[out_dim, in_dim])?,
            &vals,
            AllocationClass::Weight,
        )?))
    }
}

fn build_synth_backbone<B: InferenceOps>(
    backend: &mut B,
    cfg: &Lfm3BackboneConfig,
) -> BenchResult<Lfm3BackboneWeights<B>> {
    let h = u64::from(cfg.hidden_size);
    let ffn = u64::from(cfg.ffn_size);
    let q_dim = u64::from(cfg.query_heads) * u64::from(cfg.head_dim);
    let kv_dim = u64::from(cfg.kv_heads) * u64::from(cfg.head_dim);
    let d = u64::from(cfg.head_dim);
    let ones_h = vec![1.0_f32; usize::try_from(h)?];
    let ones_d = vec![1.0_f32; usize::try_from(d)?];
    let conv_k = vec![0.1_f32; usize::try_from(h * u64::from(cfg.conv_width))?];

    let mut layers = Vec::with_capacity(cfg.layers.len());
    for &kind in &cfg.layers {
        let operator_norm =
            backend.upload_f32_classified(Shape::new(&[h])?, &ones_h, AllocationClass::Weight)?;
        let post_operator_norm = if cfg.use_sandwich_norm {
            Some(backend.upload_f32_classified(
                Shape::new(&[h])?,
                &ones_h,
                AllocationClass::Weight,
            )?)
        } else {
            None
        };
        let op = match kind {
            Lfm3LayerKind::ShortConv => Lfm3LayerOpWeights::ShortConv(Lfm3ConvWeights {
                in_proj: make_synth_packed(backend, 3 * h, h)?,
                conv_kernel: backend.upload_f32_classified(
                    Shape::new(&[h, u64::from(cfg.conv_width)])?,
                    &conv_k,
                    AllocationClass::Weight,
                )?,
                out_proj: make_synth_packed(backend, h, h)?,
            }),
            Lfm3LayerKind::FullAttention | Lfm3LayerKind::SlidingAttention => {
                Lfm3LayerOpWeights::Attention(Lfm3AttnWeights {
                    q_proj: make_synth_packed(backend, q_dim, h)?,
                    k_proj: make_synth_packed(backend, kv_dim, h)?,
                    v_proj: make_synth_packed(backend, kv_dim, h)?,
                    o_proj: make_synth_packed(backend, h, q_dim)?,
                    q_norm: backend.upload_f32_classified(
                        Shape::new(&[d])?,
                        &ones_d,
                        AllocationClass::Weight,
                    )?,
                    k_norm: backend.upload_f32_classified(
                        Shape::new(&[d])?,
                        &ones_d,
                        AllocationClass::Weight,
                    )?,
                    gate_proj: if cfg.use_attn_gate {
                        Some(make_synth_packed(backend, u64::from(cfg.query_heads), h)?)
                    } else {
                        None
                    },
                })
            }
        };
        let ffn_norm =
            backend.upload_f32_classified(Shape::new(&[h])?, &ones_h, AllocationClass::Weight)?;
        let post_ffn_norm = if cfg.use_sandwich_norm {
            Some(backend.upload_f32_classified(
                Shape::new(&[h])?,
                &ones_h,
                AllocationClass::Weight,
            )?)
        } else {
            None
        };
        let ffn_w = Lfm3FfnWeights {
            w1: make_synth_packed(backend, ffn, h)?,
            w3: make_synth_packed(backend, ffn, h)?,
            w2: make_synth_packed(backend, h, ffn)?,
        };
        layers.push(Lfm3LayerWeights {
            operator_norm,
            post_operator_norm,
            op,
            ffn_norm,
            post_ffn_norm,
            ffn: ffn_w,
        });
    }
    let final_norm =
        backend.upload_f32_classified(Shape::new(&[h])?, &ones_h, AllocationClass::Weight)?;
    Ok(Lfm3BackboneWeights {
        embed_tokens: None,
        layers,
        final_norm,
    })
}

fn bench_tower<B: InferenceOps>(
    backend: &mut B,
    name: &str,
    cfg: Lfm3BackboneConfig,
    tokens: u64,
    use_cache: bool,
    warmups: usize,
    cycles: usize,
) -> BenchResult<()> {
    let h = u64::from(cfg.hidden_size);
    let weights = build_synth_backbone(backend, &cfg)?;
    let mut exec = Lfm3BackboneExecutor::new(backend, cfg, weights, 512)?;
    let input =
        backend.allocate_f32_classified(Shape::new(&[tokens, h])?, AllocationClass::Scratch)?;

    for _ in 0..warmups {
        exec.reset_cache(backend)?;
        let _ = exec.forward_embeddings(backend, &input, tokens, use_cache)?;
        sync_backend(backend)?;
    }

    let mut samples = Vec::with_capacity(cycles);
    for _ in 0..cycles {
        exec.reset_cache(backend)?;
        sync_backend(backend)?;
        let t0 = Instant::now();
        let _ = exec.forward_embeddings(backend, &input, tokens, use_cache)?;
        sync_backend(backend)?;
        samples.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    samples.sort_by(f64::total_cmp);
    let median = samples[samples.len() / 2];
    let min = samples[0];
    let max = samples[samples.len() - 1];
    let peak_mib = backend.peak_accounted_bytes().unwrap_or(0) as f64 / (1024.0 * 1024.0);
    println!(
        "{}",
        json!({
            "tower": name,
            "tokens": tokens,
            "cached": use_cache,
            "median_ms": (median * 1000.0).round() / 1000.0,
            "min_ms": (min * 1000.0).round() / 1000.0,
            "max_ms": (max * 1000.0).round() / 1000.0,
            "peak_vram_mib": (peak_mib * 10.0).round() / 10.0,
        })
    );
    Ok(())
}

fn run_towers<B: InferenceOps>(mut backend: B, warmups: usize, cycles: usize) -> BenchResult<()> {
    bench_tower(
        &mut backend,
        "lfm3_24l_t1_decode",
        Lfm3BackboneConfig::lfm3_24l(),
        1,
        true,
        warmups,
        cycles,
    )?;
    bench_tower(
        &mut backend,
        "lfm3_24l_t128_prefill",
        Lfm3BackboneConfig::lfm3_24l(),
        128,
        false,
        warmups,
        cycles,
    )?;
    bench_tower(
        &mut backend,
        "audio_enc_17l_t4",
        Lfm3BackboneConfig::audio_encoder_17l(),
        4,
        true,
        warmups,
        cycles,
    )?;
    bench_tower(
        &mut backend,
        "audio_enc_17l_t32",
        Lfm3BackboneConfig::audio_encoder_17l(),
        32,
        false,
        warmups,
        cycles,
    )?;
    bench_tower(
        &mut backend,
        "depthformer_3l_t12",
        Lfm3BackboneConfig::depthformer_3l(),
        12,
        false,
        warmups,
        cycles,
    )?;
    bench_tower(
        &mut backend,
        "liquid_codec_8l_t6",
        Lfm3BackboneConfig::liquid_codec_8l(),
        6,
        true,
        warmups,
        cycles,
    )?;
    Ok(())
}

fn run_detector<B: InferenceOps>(mut backend: B, cli: &CliArgs) -> BenchResult<()> {
    let dir = cli
        .detector_dir
        .as_deref()
        .ok_or("--mode detector requires --detector-dir")?;
    let load_t0 = Instant::now();
    let shards = load_shards(dir)?;
    let enc_cfg = AudioEncoderConfig::lfm3_omni();
    let proj_cfg = AudioProjectorConfig::lfm3_omni_audio();
    let lm_cfg = Lfm3BackboneConfig::lfm3_24l();
    let weights = load_turn_detector_weights(&mut backend, &shards, &enc_cfg, &proj_cfg, &lm_cfg)?;
    sync_backend(&backend)?;
    let load_ms = load_t0.elapsed().as_secs_f64() * 1e3;
    let weight_mib = backend.resource_report().resident_weight_bytes as f64 / (1024.0 * 1024.0);
    println!(
        "{}",
        json!({
            "event": "detector_loaded",
            "load_ms": (load_ms * 10.0).round() / 10.0,
            "weight_vram_mib": (weight_mib * 10.0).round() / 10.0,
        })
    );

    let mut exec = TurnDetectorExecutor::new(&mut backend, enc_cfg, proj_cfg, lm_cfg, weights)?;

    if let Some(input_path) = &cli.input_json {
        let raw = fs::read_to_string(input_path)?;
        let inp: DetectorInputJson = serde_json::from_str(&raw)?;
        let cold = exec.run_step(
            &mut backend,
            &inp.prefix_ids,
            &inp.mel_frames,
            inp.num_frames,
            inp.playing,
            inp.history_steps,
        )?;
        for _ in 0..cli.warmups {
            let _ = exec.run_step(
                &mut backend,
                &inp.prefix_ids,
                &inp.mel_frames,
                inp.num_frames,
                inp.playing,
                inp.history_steps,
            )?;
        }
        let mut totals = Vec::with_capacity(cli.cycles);
        let mut last = cold.clone();
        for _ in 0..cli.cycles {
            last = exec.run_step(
                &mut backend,
                &inp.prefix_ids,
                &inp.mel_frames,
                inp.num_frames,
                inp.playing,
                inp.history_steps,
            )?;
            totals.push(last.timings.total_ms);
        }
        totals.sort_by(f64::total_cmp);
        let peak_mib = backend.peak_accounted_bytes().unwrap_or(0) as f64 / (1024.0 * 1024.0);
        println!(
            "{}",
            json!({
                "mode": "detector_input_json",
                "seq_len": last.seq_len,
                "argmax": last.argmax,
                "logits": last.logits,
                "cold_total_ms": (cold.timings.total_ms * 1000.0).round() / 1000.0,
                "warm_median_ms": (totals[totals.len() / 2] * 1000.0).round() / 1000.0,
                "warm_min_ms": (totals[0] * 1000.0).round() / 1000.0,
                "warm_max_ms": (totals[totals.len() - 1] * 1000.0).round() / 1000.0,
                "last_breakdown_ms": {
                    "encoder": (last.timings.encoder_ms * 1000.0).round() / 1000.0,
                    "projector": (last.timings.projector_ms * 1000.0).round() / 1000.0,
                    "backbone": (last.timings.backbone_ms * 1000.0).round() / 1000.0,
                    "readout": (last.timings.readout_ms * 1000.0).round() / 1000.0,
                    "sync": (last.timings.sync_ms * 1000.0).round() / 1000.0,
                },
                "peak_vram_mib": (peak_mib * 10.0).round() / 10.0,
            })
        );
        return Ok(());
    }

    let prefix_ids: Vec<u32> = (100..178).collect();
    let mel_frames = vec![0.1_f32; 32 * 128];
    for &target_seq in &cli.seq_lens {
        let history_steps = target_seq.saturating_sub(prefix_ids.len() + 6) / 6;
        let cold = exec.run_step(
            &mut backend,
            &prefix_ids,
            &mel_frames,
            32,
            false,
            history_steps,
        )?;
        for _ in 0..cli.warmups {
            let _ = exec.run_step(
                &mut backend,
                &prefix_ids,
                &mel_frames,
                32,
                false,
                history_steps,
            )?;
        }
        let mut totals = Vec::with_capacity(cli.cycles);
        let mut last = cold.clone();
        for _ in 0..cli.cycles {
            last = exec.run_step(
                &mut backend,
                &prefix_ids,
                &mel_frames,
                32,
                false,
                history_steps,
            )?;
            totals.push(last.timings.total_ms);
        }
        totals.sort_by(f64::total_cmp);
        let peak_mib = backend.peak_accounted_bytes().unwrap_or(0) as f64 / (1024.0 * 1024.0);
        println!(
            "{}",
            json!({
                "mode": "detector_sweep",
                "seq_len": last.seq_len,
                "argmax": last.argmax,
                "cold_total_ms": (cold.timings.total_ms * 1000.0).round() / 1000.0,
                "warm_median_ms": (totals[totals.len() / 2] * 1000.0).round() / 1000.0,
                "warm_min_ms": (totals[0] * 1000.0).round() / 1000.0,
                "warm_max_ms": (totals[totals.len() - 1] * 1000.0).round() / 1000.0,
                "last_breakdown_ms": {
                    "encoder": (last.timings.encoder_ms * 1000.0).round() / 1000.0,
                    "projector": (last.timings.projector_ms * 1000.0).round() / 1000.0,
                    "backbone": (last.timings.backbone_ms * 1000.0).round() / 1000.0,
                    "readout": (last.timings.readout_ms * 1000.0).round() / 1000.0,
                    "sync": (last.timings.sync_ms * 1000.0).round() / 1000.0,
                },
                "peak_vram_mib": (peak_mib * 10.0).round() / 10.0,
            })
        );
    }
    Ok(())
}

fn main() -> BenchResult<()> {
    let cli = parse_args()?;
    match (cli.backend.as_str(), cli.mode.as_str()) {
        ("cpu", "towers") => run_towers(CpuBackend::new(92, limits()), cli.warmups, cli.cycles),
        ("cpu", "detector") => run_detector(CpuBackend::new(92, limits()), &cli),
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        ("cuda", "towers") => run_towers(
            minifield_backend_cuda::CudaBackend::new(92, limits())?,
            cli.warmups,
            cli.cycles,
        ),
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        ("cuda", "detector") => run_detector(
            minifield_backend_cuda::CudaBackend::new(92, limits())?,
            &cli,
        ),
        _ => Err(format!(
            "unsupported backend/mode combination: {} / {}",
            cli.backend, cli.mode
        )
        .into()),
    }
}
