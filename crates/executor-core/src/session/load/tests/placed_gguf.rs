//! The same GGUF bytes through the single-device and placed session APIs.
#![allow(clippy::expect_used)]

use super::{
    BundleLoadTask, BundleSource, CompletionPoll, CpuBackend, Digest, EncoderOps, ExecutorError,
    Fixture, InferenceCompletion, InferenceOps, InputChunk, OutputChunk, OutputKind, Rc, RefCell,
    ResidentModel, ResourceLimits, Result, Sha256, StorageDType, Tensors, WeightFormat,
    after_feedback, backend, companion_file, framed_hash, gguf_file_with_bf16, metadata, options,
    run, scores, until_ready,
};
use crate::session::{BundleOptions, PlacedLoadTask, PlacementPolicy, StageBudget};
use minifield_engine_api::{BackendKind, RangedWeightOps, ResourceReport};

const LIMITS: ResourceLimits = ResourceLimits {
    max_allocation_bytes: 32 << 20,
    max_total_bytes: 128 << 20,
    max_pending_operations: 4096,
};
const POLICY: PlacementPolicy = PlacementPolicy {
    budgets: [StageBudget::new(LIMITS); 2],
    max_context_tokens: 64,
    max_step_rows: 3,
    cut: Some(1),
};
// Four Q8 groups plus a partial group; neither a dense matrix nor the table fits.
const WINDOW: u64 = 557;
type Lanes<B> = [Rc<RefCell<B>>; 2];

fn lanes() -> Lanes<CpuBackend> {
    [41, 42].map(|owner| Rc::new(RefCell::new(CpuBackend::new(owner, LIMITS))))
}

#[derive(Clone, Copy)]
enum Media {
    None,
    Predictor,
    Waveform,
}

struct Bundle {
    source: BundleSource,
    hashes: [[u8; 32]; 2],
    parameters: u64,
    resident: [u64; 2],
    options: BundleOptions,
}

fn tensors(independent: bool, media: Media) -> Tensors {
    let mut f = Fixture::wide(128);
    let second: Tensors = f
        .tensors
        .iter()
        .filter_map(|(name, tensor)| {
            let role = name.strip_prefix("model.layers.0.")?;
            Some((format!("model.layers.1.{role}"), tensor.clone()))
        })
        .collect();
    f.tensors.extend(second);
    if independent {
        let (shape, mut table) = f.tensors["model.embed_tokens.weight"].clone();
        table.rotate_left(128);
        f.tensors.insert("lm_head.weight".into(), (shape, table));
    }
    if !matches!(media, Media::None) {
        f = f.predictor_width(128);
    }
    if matches!(media, Media::Waveform) {
        // The decoder is a private narrow sequence, not the causal root.
        f.tensors.extend(
            Fixture::text()
                .codec()
                .separate_decoder()
                .tensors
                .into_iter()
                .filter(|(name, _)| name.starts_with("codec.")),
        );
    }
    f.tensors
}

fn bundle(independent: bool, repack_int8: bool, media: Media) -> Bundle {
    let tensors = tensors(independent, media);
    let mut parameters = 0;
    let mut resident = [
        0,
        if matches!(media, Media::None) {
            0
        } else {
            128 * 4
        },
    ];
    for (name, (_, values)) in &tensors {
        let elements = values.len() as u64;
        parameters += elements;
        let table = name == "model.embed_tokens.weight";
        let quantized = table
            || name == "lm_head.weight"
            || name == "model.layers.1.self_attn.v_proj.weight"
            || name.starts_with("predictor.codebook_embds.")
            || name.starts_with("predictor.out_embds.");
        let bytes = if repack_int8 && quantized {
            elements + elements / 128 * 4
        } else {
            elements * 4
        };
        let entry = table || name.starts_with("model.layers.0.");
        resident[usize::from(!entry)] += bytes;
        if table && !independent {
            resident[1] += bytes;
        }
    }
    let (root, extra): (Tensors, Tensors) = tensors
        .into_iter()
        .partition(|(name, _)| name.starts_with("model.") || name == "lm_head.weight");
    let mut fields = metadata(128, false, Some("primary"));
    fields
        .iter_mut()
        .find(|(name, _, _)| name == "ordinary.block_count")
        .expect("layer count")
        .2 = 2_u32.to_le_bytes().to_vec();
    let (mut bytes, base) =
        gguf_file_with_bf16(root, fields, Some("model.layers.0.self_attn.k_proj.weight"));
    let mut settings = options();
    settings.tokenizer_hash = [37; 32];
    let (source, hashes, capacity) = if extra.is_empty() {
        let hashes = [
            Sha256::digest(&bytes[..base]).into(),
            Sha256::digest(&bytes).into(),
        ];
        let capacity = bytes.capacity();
        (BundleSource::Gguf { bytes, repack_int8 }, hashes, capacity)
    } else {
        let (mut companion, other, config) = companion_file(extra, independent);
        bytes.extend([0x88, 0xaa]);
        companion.extend([0xbb, 0x99, 0x77]);
        let hashes = [
            framed_hash(&[
                &bytes[..base],
                &companion[..other],
                config.as_deref().unwrap_or_default(),
            ]),
            framed_hash(&[&bytes, &companion]),
        ];
        let capacity =
            bytes.capacity() + companion.capacity() + config.as_ref().map_or(0, Vec::capacity);
        (
            BundleSource::GgufPair {
                bytes,
                companion,
                config,
                repack_int8,
            },
            hashes,
            capacity,
        )
    };
    // Less spare host storage than even one 128x128 half-precision projection.
    settings.loader.max_retained_host_bytes = capacity as u64 + 8192;
    Bundle {
        source,
        hashes,
        parameters,
        resident,
        options: settings,
    }
}

fn place<B: EncoderOps + RangedWeightOps>(
    devices: &Lanes<B>,
    b: Bundle,
    policy: PlacementPolicy,
    window: u64,
) -> Result<ResidentModel<B>> {
    let mut task = PlacedLoadTask::new_gguf(devices.clone(), b.source, b.options, policy, window)?;
    until_ready(|| task.poll_step())
}

fn compare<B: EncoderOps + RangedWeightOps>(
    devices: &Lanes<B>,
    independent: bool,
    repack: bool,
    media: Media,
) -> Result<ResidentModel<B>> {
    let make = || bundle(independent, repack, media);
    let b = make();
    let mut settings = b.options;
    settings.loader = options().loader;
    let mut single = BundleLoadTask::new(Rc::clone(&devices[0]), b.source, settings)?;
    let serial = until_ready(|| single.poll_step())?;
    let placed = place(devices, make(), POLICY, WINDOW)?;
    assert_eq!(placed.config(), serial.config());
    assert_eq!(placed.capabilities(), serial.capabilities());
    assert_eq!(placed.format(), serial.format());
    assert_eq!(placed.inventory(), serial.inventory());
    assert_eq!(placed.tokenizer_hash(), settings.tokenizer_hash);
    for model in [&serial, &placed] {
        assert_eq!([model.config_hash(), model.weights_hash()], b.hashes);
    }
    let inventory = placed.inventory().expect("inventory");
    assert_eq!(inventory.parameter_count, b.parameters);
    for dtype in [StorageDType::F32, StorageDType::F16, StorageDType::BF16] {
        assert!(inventory.formats.contains(&dtype));
    }
    assert_eq!(inventory.packed.contains(&WeightFormat::Int8V1), repack);
    let plan = placed.placement().expect("placed");
    assert_eq!(plan.stages.map(|stage| stage.weight_bytes), b.resident);
    assert_eq!(placed.resident_bytes(), b.resident.iter().sum::<u64>());
    for (lane, stage) in devices.iter().zip(plan.stages) {
        assert_eq!(stage.identity, lane.borrow().identity());
    }
    if plan.stages[0].identity.kind == BackendKind::Cpu {
        let duplicate = if independent {
            0
        } else if repack {
            6 * (128 + 4)
        } else {
            6 * 128 * 4
        };
        assert_eq!(placed.resident_bytes(), serial.resident_bytes() + duplicate);
        let mut live = b.resident;
        live[0] += serial.resident_bytes();
        assert_eq!(
            devices
                .each_ref()
                .map(|d| d.borrow().resource_report().resident_weight_bytes),
            live
        );
    }
    let input = || InputChunk::Tokens(vec![1, 5, 0, 2, 3]);
    let expected = scores(&serial, input())?;
    assert!(
        expected
            .windows(2)
            .any(|pair| (pair[0] - pair[1]).abs() > 0.01)
    );
    assert_eq!(scores(&placed, input())?, expected);
    if !matches!(media, Media::None) {
        let frame = run(&serial, input(), OutputKind::Codes)?;
        assert_eq!(run(&placed, input(), OutputKind::Codes)?, frame);
        assert_eq!(after_feedback(&placed)?, after_feedback(&serial)?);
        let OutputChunk::Codes(ids) = frame else {
            panic!("expected a predicted frame");
        };
        assert_eq!(ids.len(), 2);
        if matches!(media, Media::Waveform) {
            let decode = |codes| {
                let chunk = InputChunk::Codes(vec![codes]);
                let samples = run(&serial, chunk.clone(), OutputKind::Pcm)?;
                assert_eq!(run(&placed, chunk, OutputKind::Pcm)?, samples);
                assert!(
                    matches!(&samples, OutputChunk::Pcm { pcm, sample_rate: 8000 } if pcm.len() == 4)
                );
                Ok::<_, ExecutorError>(samples)
            };
            // Each binary coordinate of code 3 is zero. The predictor is
            // allowed to select a silent frame, so check both controls.
            let silence = OutputChunk::Pcm {
                pcm: vec![0; 4],
                sample_rate: 8000,
            };
            assert_eq!(decode(vec![3, 3])?, silence);
            assert_ne!(decode(vec![1, 3])?, silence);
            let predicted = decode(ids)?;
            for model in [&serial, &placed] {
                assert_eq!(run(model, input(), OutputKind::Pcm)?, predicted);
            }
        }
    }
    Ok(placed)
}

#[test]
fn mixed_tables_stacks_and_private_decoder_match_serial() -> Result<()> {
    for (independent, repack, media) in [
        (false, false, Media::None),
        (true, true, Media::None),
        (true, false, Media::Predictor),
        (true, true, Media::Waveform),
        (false, true, Media::Waveform),
    ] {
        drop(compare(&lanes(), independent, repack, media)?);
    }
    Ok(())
}

fn released(devices: &Lanes<CpuBackend>) -> Result<()> {
    for device in devices {
        let lane = device.borrow();
        lane.poll_retired_fences()?;
        assert!(!lane.lease().is_reserved());
        assert_eq!(lane.resource_report(), ResourceReport::default());
    }
    Ok(())
}

#[test]
fn admission_checks_each_lane_and_window_before_any_upload() -> Result<()> {
    let make = || bundle(false, true, Media::None);
    let devices = lanes();
    let b = make();
    assert!(matches!(
        BundleLoadTask::new(backend(), b.source, b.options),
        Err(ExecutorError::ResourceLimit(_))
    ));
    let model = place(&lanes(), make(), POLICY, WINDOW)?;
    let mut exact = POLICY;
    for (budget, stage) in exact
        .budgets
        .iter_mut()
        .zip(model.placement().expect("pair").stages)
    {
        budget.limits.max_total_bytes = stage.accounted_peak_bytes;
    }
    for index in 0..2 {
        let mut short = exact;
        short.budgets[index].limits.max_total_bytes -= 1;
        assert!(matches!(
            place(&devices, make(), short, WINDOW),
            Err(ExecutorError::ResourceLimit(_))
        ));
    }
    for (repack, window) in [(false, 127), (true, 135)] {
        assert!(matches!(
            place(&devices, bundle(false, repack, Media::None), POLICY, window),
            Err(ExecutorError::ResourceLimit(_))
        ));
    }
    let mut b = make();
    let BundleSource::Gguf { bytes, .. } = &mut b.source else {
        unreachable!()
    };
    b.options.loader.max_retained_host_bytes = bytes.capacity() as u64 + 387;
    assert!(matches!(
        place(&devices, b, POLICY, WINDOW),
        Err(ExecutorError::ResourceLimit(_))
    ));
    let (shared, _, _) = super::pair(Fixture::text().codec(), false, false);
    let shared = PlacedLoadTask::new_gguf(devices.clone(), shared, options(), POLICY, WINDOW)
        .and_then(|mut task| until_ready(|| task.poll_step()));
    assert!(matches!(shared, Err(ExecutorError::Unsupported(_))));
    let mut b = bundle(false, false, Media::Waveform);
    let BundleSource::GgufPair { companion, .. } = &mut b.source else {
        unreachable!()
    };
    companion.truncate(companion.len() - 4);
    assert!(matches!(
        place(&devices, b, POLICY, WINDOW),
        Err(ExecutorError::OutOfBounds(_))
    ));
    let mut b = make();
    let BundleSource::Gguf { bytes, .. } = &mut b.source else {
        unreachable!()
    };
    let name = b"blk.1.attn_v.weight";
    let offset = bytes
        .windows(name.len())
        .position(|s| s == name)
        .expect("last projection")
        + name.len()
        + 4
        + 2 * 8
        + 4;
    bytes[offset..offset + 8].copy_from_slice(&(u64::MAX - 31).to_le_bytes());
    assert!(matches!(
        place(&devices, b, POLICY, WINDOW),
        Err(ExecutorError::Overflow(_))
    ));
    released(&devices)?;
    assert!(
        devices
            .iter()
            .all(|d| d.borrow().peak_accounted_bytes() == 0)
    );
    let placed = place(&devices, make(), exact, WINDOW)?;
    assert_eq!(
        devices
            .each_ref()
            .map(|d| d.borrow().resource_report().resident_weight_bytes),
        placed
            .placement()
            .expect("pair")
            .stages
            .map(|s| s.weight_bytes)
    );
    Ok(())
}

#[test]
fn malformed_final_block_cancel_and_stale_lease_retire_before_retry() -> Result<()> {
    let devices = lanes();
    let make = || bundle(false, true, Media::None);
    let start =
        |b: Bundle| PlacedLoadTask::new_gguf(devices.clone(), b.source, b.options, POLICY, WINDOW);
    let mut b = make();
    let BundleSource::Gguf { bytes, .. } = &mut b.source else {
        unreachable!()
    };
    bytes.resize(2 << 20, 0x77);
    b.options.loader = options().loader;
    let mut task = start(b)?;
    assert!(matches!(task.poll_step(), CompletionPoll::Pending));
    assert!(devices.iter().all(|d| !d.borrow().lease().is_reserved()));
    devices[0].borrow_mut().advance_generation()?;
    assert!(matches!(
        task.poll_step(),
        CompletionPoll::Ready(Err(ExecutorError::StaleBuffer))
    ));
    released(&devices)?;

    for repack in [false, true] {
        let mut b = bundle(false, repack, Media::None);
        let BundleSource::Gguf { bytes, .. } = &mut b.source else {
            unreachable!()
        };
        let last = bytes.len() - 34;
        bytes[last..last + 2].copy_from_slice(&0x7e00_u16.to_le_bytes());
        assert!(matches!(
            place(&devices, b, POLICY, WINDOW),
            Err(ExecutorError::InvalidLayout(_))
        ));
        assert!(
            devices
                .iter()
                .all(|d| d.borrow().peak_accounted_bytes() > 128 * 128 * 4)
        );
        released(&devices)?;
    }
    for cancel in [true, false] {
        let mut task = start(make())?;
        until_ready(|| {
            assert!(matches!(task.poll_step(), CompletionPoll::Pending));
            if devices
                .iter()
                .all(|d| d.borrow().resource_report().pending_operations > 0)
            {
                CompletionPoll::Ready(Ok(()))
            } else {
                CompletionPoll::Pending
            }
        })?;
        if cancel {
            task.cancel()?;
            assert!(matches!(
                task.poll_step(),
                CompletionPoll::Ready(Err(ExecutorError::Cancelled))
            ));
        } else {
            devices[1].borrow_mut().advance_generation()?;
            assert!(matches!(
                task.poll_step(),
                CompletionPoll::Ready(Err(ExecutorError::StaleBuffer))
            ));
        }
        released(&devices)?;
    }
    drop(compare(&devices, false, true, Media::None)?);
    released(&devices)
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires two native CUDA devices"]
fn paired_endpoint_cuda_gguf() -> Result<()> {
    use minifield_backend_cuda::CudaBackend;
    assert!(std::env::var_os("MINIFIELD_REQUIRE_GPU").is_some());
    let devices = [0, 1].map(|ordinal| {
        Rc::new(RefCell::new(
            CudaBackend::new_on_device(91 + u64::from(ordinal), ordinal, LIMITS)
                .expect("native CUDA ordinal"),
        ))
    });
    assert_eq!(
        devices.each_ref().map(|d| d.borrow().identity().ordinal),
        [0, 1]
    );
    for independent in [false, true] {
        let model = compare(&devices, independent, true, Media::Waveform)?;
        for d in &devices {
            d.borrow().reset_dispatch_counts();
        }
        let logits = scores(&model, InputChunk::Tokens(vec![0, 5]))?;
        assert!(logits.iter().all(|x| x.is_finite()));
        let [entry, exit] = devices.each_ref().map(|d| d.borrow().dispatch_counts());
        assert!(entry.get("packed_gather").is_some_and(|&count| count > 0));
        assert!(
            exit.iter()
                .any(|(name, &count)| name.starts_with("packed_linear") && count > 0)
        );
    }
    Ok(())
}
