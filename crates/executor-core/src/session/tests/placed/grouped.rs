//! Compare the paired token schedule with serial execution of the same signed layers.

use super::super::{
    BundleLoadTask, EncoderOps, Session,
    prefill::{bits, ids, signed_source},
};
use super::{
    Delivery, InputChunk, LIMITS, PlacedLoadTask, PlacementPolicy, Rc, RefCell, ResidentModel,
    Sampling, StageBudget, complete, lanes, open, options, prefill, source, token,
};
use minifield_engine_api::{RangedWeightOps, ResourceLimits};

const CONTEXT: u64 = 1024;
const BUDGET: u64 = 32 << 20;
// Cut after sliding attention. Disqualify the entry mixer or the terminal FFN alone.
const MIXER: &str = "model.layers.1.self_attn.gate_proj.weight";
const DOWN: &str = "model.layers.2.feed_forward.w2.weight";

fn pair<B: EncoderOps + RangedWeightOps>(
    devices: &[Rc<RefCell<B>>; 2],
    dense: Option<&str>,
    max_step_rows: u64,
) -> ResidentModel<B> {
    let mut opts = options();
    opts.max_tokens = CONTEXT;
    let budget = StageBudget::new(ResourceLimits {
        max_total_bytes: BUDGET,
        ..LIMITS
    });
    let policy = PlacementPolicy {
        budgets: [budget; 2],
        max_context_tokens: CONTEXT,
        max_step_rows,
        cut: Some(2),
    };
    let input = source(signed_source(dense), Delivery::Exact);
    complete(PlacedLoadTask::new(devices.clone(), input, opts, policy).expect("paired load"))
}

fn append<B: EncoderOps>(
    model: &ResidentModel<B>,
    session: &mut Session<B>,
    input: InputChunk,
    rows: u64,
    passes: u64,
) {
    let start = session.position();
    let before = model.placement_work().expect("paired work");
    let total = session.inference_work();
    prefill(session, input);
    let work = model.placement_work().expect("paired work").since(before);
    assert_eq!(work, session.inference_work().since(total));
    assert_eq!(work.forward_passes, passes, "rows {rows}");
    assert_eq!(work.token_positions_processed, rows);
    assert_eq!(session.position(), start + rows);
}

fn compare<B: EncoderOps>(actual: &mut Session<B>, serial: &mut Session<B>) {
    assert_eq!(actual.position(), serial.position());
    assert_eq!(bits(actual), bits(serial));
    assert_eq!(
        token(actual, Sampling::default()),
        token(serial, Sampling::default())
    );
    assert_eq!(actual.position(), serial.position());
    assert_eq!(bits(actual), bits(serial));
}

fn standalone<B: EncoderOps>(lane: &Rc<RefCell<B>>, dense: Option<&str>) -> ResidentModel<B> {
    let mut opts = options();
    opts.max_tokens = CONTEXT;
    complete(BundleLoadTask::new(Rc::clone(lane), signed_source(dense), opts).expect("load"))
}

#[test]
fn paired_large_envelope_keeps_cpu_quanta_and_exact_continuation() {
    let devices = lanes(LIMITS);
    for dense in [None, Some(MIXER), Some(DOWN)] {
        let single = standalone(&devices[0], dense);
        let mut serial = open(&single);
        prefill(&mut serial, ids(65));
        let model = pair(&devices, dense, 64);
        let mut actual = open(&model);
        assert!(!actual.graph.paired().expect("pair").joins_token_prefill());
        append(&model, &mut actual, ids(65), 65, 3);
        compare(&mut actual, &mut serial);
    }
}

#[cfg(target_os = "linux")]
mod native {
    use super::super::{CompletionPoll, ExecutorError, InferenceOps, until_ready};
    use super::{
        BUDGET, DOWN, InputChunk, LIMITS, MIXER, Rc, RefCell, ResidentModel, Session, append, bits,
        compare, ids, open, pair, prefill, standalone,
    };
    use minifield_backend_cuda::CudaBackend;
    use minifield_engine_api::{AllocationClass, Shape};

    type Devices = [Rc<RefCell<CudaBackend>>; 2];
    type Model = ResidentModel<CudaBackend>;
    type Stream = Session<CudaBackend>;

    // Finish one ordinary quantum at a time on the same two ordinals, so even
    // a heterogeneous pair never compares arithmetic from different devices.
    fn serial(session: &mut Stream, rows: usize) {
        let InputChunk::Tokens(tokens) = ids(rows) else {
            unreachable!()
        };
        for chunk in tokens.chunks(32) {
            prefill(session, InputChunk::Tokens(chunk.to_vec()));
        }
    }

    fn measured(
        devices: &Devices,
        model: &Model,
        input: InputChunk,
        rows: usize,
        passes: u64,
    ) -> Stream {
        let mut actual = open(model);
        for device in devices {
            device.borrow().reset_dispatch_counts();
        }
        append(model, &mut actual, input, rows as u64, passes);
        let [entry, exit] = devices.each_ref().map(|d| d.borrow().dispatch_counts());
        // Entry: two FFNs and one K/V pair. Exit: one K/V pair and one
        // FFN, pruned to a single row on the terminal scores-only pass.
        let one = u64::from(rows % 32 == 1);
        let full = passes - one;
        assert_eq!(entry["packed_pair_mma"], 3 * full);
        assert_eq!(exit["packed_pair_mma"], 2 * full - (1 - one));
        assert_eq!(entry.get("packed_pair_gemv").copied().unwrap_or(0), 3 * one);
        assert_eq!(exit["packed_pair_gemv"], 1 + one);
        actual
    }

    fn boundaries(devices: &Devices, model: &Model, control: &Model, wide: bool) {
        // On the matched tier use the original, unsplit executor as well.
        // A serial two-stage control alone could hide a bad residual cut.
        let single = wide.then(|| standalone(&devices[0], None));
        for (n, joined) in [
            (64, 2),
            (65, 2),
            (96, 2),
            (97, 3),
            (128, 3),
            (129, 3),
            (545, 10),
        ] {
            let mut reference = open(control);
            serial(&mut reference, n);
            let passes = if wide { joined } else { n.div_ceil(32) as u64 };
            let mut actual = measured(devices, model, ids(n), n, passes);
            if let Some(single) = &single {
                let mut ordinary = open(single);
                let before = ordinary.inference_work();
                prefill(&mut ordinary, ids(n));
                assert_eq!(
                    ordinary.inference_work().since(before).forward_passes,
                    passes
                );
                compare(&mut actual.fork().expect("paired branch"), &mut ordinary);
            }
            compare(&mut actual, &mut reference);
        }
        for input in [
            InputChunk::Embeddings(vec![vec![0.25; 128]; 65]),
            InputChunk::Mel(vec![vec![0.25; 128]; 65]),
        ] {
            let mut reference = open(control);
            prefill(&mut reference, input.clone());
            let mut actual = measured(devices, model, input, 65, 3);
            compare(&mut actual, &mut reference);
        }
    }

    fn rollback(devices: &Devices, model: &Model, control: &Model, wide: bool) {
        let mut parent = open(model);
        prefill(&mut parent, ids(480));
        let saved = bits(&mut parent);
        let mut reference = open(control);
        serial(&mut reference, 480);
        serial(&mut reference, 129);
        for pressure in [false, true] {
            let mut child = parent.fork().expect("fork");
            let before = child.inference_work();
            child.prefill(ids(129)).expect("admit");
            let target = if pressure { 1 } else { 2 };
            until_ready(|| {
                assert!(matches!(child.poll(), CompletionPoll::Pending));
                assert_eq!(child.position(), 480);
                let work = child.inference_work().since(before);
                if work.forward_passes == target {
                    let rows = if wide { 64 } else { 32 };
                    assert_eq!(work.token_positions_processed, target * rows);
                    CompletionPoll::Ready(Ok(()))
                } else {
                    CompletionPoll::Pending
                }
            })
            .expect("entry issue");
            if pressure {
                // The backend has room, but the continuation's placement
                // allowance cannot cover this charge plus the next wave.
                let charge = devices[1]
                    .borrow_mut()
                    .allocate_f32_classified(
                        Shape::new(&[1, BUDGET / 4]).expect("shape"),
                        AllocationClass::Cache,
                    )
                    .expect("live cache");
                assert!(matches!(
                    until_ready(|| child.poll()),
                    Err(ExecutorError::ResourceLimit(_))
                ));
                drop(charge);
                assert_eq!(child.inference_work().since(before).forward_passes, 1);
            } else {
                child.cancel().expect("cancel overlapping wave");
            }
            assert_eq!(child.position(), 480);
            assert_eq!(bits(&mut child), saved);
            append(model, &mut child, ids(129), 129, if wide { 3 } else { 5 });
            compare(&mut child, &mut reference.fork().expect("serial branch"));
            assert_eq!(bits(&mut parent), saved);
        }
    }

    #[test]
    #[ignore = "requires two native CUDA devices"]
    fn paired_endpoint_cuda_grouped_prefill() {
        assert!(std::env::var_os("MINIFIELD_REQUIRE_GPU").is_some());
        let devices = [0, 1].map(|ordinal| {
            let backend = CudaBackend::new_on_device(101 + u64::from(ordinal), ordinal, LIMITS)
                .expect("native CUDA ordinal");
            Rc::new(RefCell::new(backend))
        });
        let wide = devices.iter().all(|d| d.borrow().prefers_short_int8_ffn());
        let model = pair(&devices, None, 64);
        let stages = model.placement().expect("placement").stages;
        assert_eq!(stages.map(|s| s.identity.ordinal), [0, 1]);
        let root = open(&model);
        assert_eq!(
            root.graph.paired().expect("pair").joins_token_prefill(),
            wide
        );
        let control = pair(&devices, None, 32);
        boundaries(&devices, &model, &control, wide);
        rollback(&devices, &model, &control, wide);
        let mixed = [MIXER, DOWN]
            .into_iter()
            .map(|role| pair(&devices, Some(role), 64));
        for fallback in std::iter::once(control).chain(mixed) {
            let mut reference = open(&fallback);
            serial(&mut reference, 97);
            let mut actual = measured(&devices, &fallback, ids(97), 97, 4);
            assert!(!actual.graph.paired().expect("pair").joins_token_prefill());
            compare(&mut actual, &mut reference);
        }
    }
}
