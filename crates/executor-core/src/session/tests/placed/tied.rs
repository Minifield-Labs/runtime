use super::{
    BundleSource, CompletionPoll, Delivery, ExecutorError, Fixture, InferenceCompletion,
    InferenceOps, InputChunk, LIMITS, PlacedLoadTask, PlacementPolicy, ResourceReport, Sampling,
    complete, fixture, json, lanes, load, open, options, peek, placed, policy, prefill, reports,
    source, token, until_ready,
};
use serde_json::Value;

const TABLE: &str = "model.embed_tokens.weight";
const PACKED: &[(&str, &str)] = &[(TABLE, "int8-v1")];

fn tied() -> Fixture {
    let (mut config, mut tensors) = fixture();
    config["tie_word_embeddings"] = json!(true);
    tensors.remove("lm_head.weight").expect("independent head");
    Fixture { config, tensors }
}

// Put the scale stream first and the signed codes last, separated by both
// layers. The provider in source() requires contiguous, single-pass reads.
fn reordered(f: Fixture) -> BundleSource {
    let BundleSource::Safetensors {
        config,
        mut weights,
    } = f.safe(PACKED)
    else {
        unreachable!()
    };
    let len = u64::from_le_bytes(weights[..8].try_into().expect("header length"));
    let end = 8 + usize::try_from(len).expect("fixture size");
    let mut header: Value = serde_json::from_slice(&weights[8..end]).expect("header");
    let codes = "model.embed_tokens.weight.codes";
    let range = &header[codes]["data_offsets"];
    assert_eq!(range[0], 0);
    let size = range[1].as_u64().expect("code bytes");
    let payload = &mut weights[end..];
    payload.rotate_left(usize::try_from(size).expect("table size"));
    let total = payload.len() as u64;
    for (name, entry) in header.as_object_mut().expect("tensor directory") {
        if name == codes {
            entry["data_offsets"] = json!([total - size, total]);
        } else if let Some(offsets) = entry.get_mut("data_offsets") {
            for offset in offsets.as_array_mut().expect("tensor extent") {
                *offset = json!(offset.as_u64().expect("offset") - size);
            }
        }
    }
    let bytes = serde_json::to_vec(&header).expect("reordered header");
    weights[..8].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
    weights.splice(8..end, bytes);
    BundleSource::Safetensors { config, weights }
}

#[test]
fn tied_table_counts_once_but_resides_on_both_lanes_and_matches_serial_decode() {
    for packed in [false, true] {
        let mut f = tied();
        if !packed {
            f.config["dtype"] = json!("float16");
        }
        let elements = f.tensors[TABLE].1.len() as u64;
        let table_bytes = if packed {
            elements + 4 * (elements / 128)
        } else {
            4 * elements
        };
        let mut parameters = 0;
        let mut expected = [table_bytes; 2];
        for (name, (_, values)) in &f.tensors {
            parameters += values.len() as u64;
            if name != TABLE {
                let lane = usize::from(!name.starts_with("model.layers.0."));
                expected[lane] += 4 * values.len() as u64;
            }
        }
        let serial = load(f.clone().safe(if packed { PACKED } else { &[] })).expect("single lane");
        let bundle = if packed { reordered(f) } else { f.source() };
        let input = source(bundle, Delivery::Exact);
        let digest = input.expected_asset_sha256;
        let devices = lanes(LIMITS);
        let request = PlacementPolicy {
            max_step_rows: 3,
            ..policy(1)
        };
        let model = complete(
            PlacedLoadTask::new(devices.clone(), input, options(), request).expect("admit pair"),
        );
        assert_eq!(model.weights_hash(), digest);
        assert_eq!(model.config_hash(), serial.config_hash());
        assert_eq!(model.inventory(), serial.inventory());
        assert_eq!(
            model.inventory().expect("inventory").parameter_count,
            parameters
        );
        assert_eq!(
            model.resident_bytes(),
            serial.resident_bytes() + table_bytes
        );
        assert_eq!(model.resident_bytes(), expected.iter().sum::<u64>());
        assert_eq!(reports(&devices).map(|r| r.resident_weight_bytes), expected);
        assert_eq!(
            model
                .placement()
                .expect("pair")
                .stages
                .map(|s| s.weight_bytes),
            expected
        );

        let mut actual = open(&model);
        let mut reference = open(&serial);
        for stream in [&mut actual, &mut reference] {
            prefill(stream, InputChunk::Tokens(vec![2, 1, 3, 0, 2, 0, 1, 2]));
        }
        assert_eq!(actual.position(), 8);
        assert_eq!(peek(&mut actual), peek(&mut reference));
        assert_eq!(
            token(&mut actual, Sampling::default()),
            token(&mut reference, Sampling::default())
        );
        assert_eq!(actual.position(), 9);
        assert_eq!(peek(&mut actual), peek(&mut reference));
    }
}

#[test]
fn tied_admission_matches_two_physical_tables_and_rolls_back_both_lanes() {
    // Size each budget independently using an explicit head of identical geometry.
    let (config, tensors) = fixture();
    let explicit = Fixture { config, tensors }.safe(&[PACKED[0], ("lm_head.weight", "int8-v1")]);
    let control = placed(&lanes(LIMITS), explicit, 1);
    let stages = control.placement().expect("independent tables").stages;
    let mut exact = policy(1);
    for (budget, stage) in exact.budgets.iter_mut().zip(stages) {
        budget.limits.max_total_bytes = stage.accounted_peak_bytes;
        budget.limits.max_allocation_bytes = stage.accounted_peak_bytes;
    }
    let devices = lanes(LIMITS);
    let start = |request, delivery| {
        PlacedLoadTask::new(
            devices.clone(),
            source(reordered(tied()), delivery),
            options(),
            request,
        )
        .expect("begin load")
    };
    let released = || {
        for lane in &devices {
            lane.borrow().poll_retired_fences().expect("retire");
            assert!(!lane.borrow().lease().is_reserved());
        }
        assert_eq!(reports(&devices), [ResourceReport::default(); 2]);
    };
    for lane in 0..2 {
        let mut short = exact;
        short.budgets[lane].limits.max_total_bytes -= 1;
        short.budgets[1 - lane].limits = LIMITS;
        let mut task = start(short, Delivery::Exact);
        assert!(matches!(
            until_ready(|| task.poll_step()),
            Err(ExecutorError::ResourceLimit(_))
        ));
        released();
        assert!(
            devices
                .iter()
                .all(|d| d.borrow().peak_accounted_bytes() == 0)
        );
    }
    let mut task = start(exact, Delivery::Exact);
    // Both copies of the first stream are live, but the codes haven't arrived.
    until_ready(|| {
        assert!(matches!(task.poll_step(), CompletionPoll::Pending));
        if reports(&devices)
            .iter()
            .all(|r| r.resident_weight_bytes > 0)
        {
            CompletionPoll::Ready(Ok(()))
        } else {
            CompletionPoll::Pending
        }
    })
    .expect("replicated scale stream");
    task.cancel().expect("cancel candidate");
    assert!(matches!(
        task.poll_step(),
        CompletionPoll::Ready(Err(ExecutorError::Cancelled))
    ));
    released();

    // The final code remains legal when changed, but no longer matches the digest.
    let mut task = start(exact, Delivery::Changed);
    assert!(matches!(
        until_ready(|| task.poll_step()),
        Err(ExecutorError::InvalidArgument(_))
    ));
    released();
    let model = complete(start(exact, Delivery::Exact));
    assert_eq!(model.resident_bytes(), control.resident_bytes());
    drop(model);
    released();
}
