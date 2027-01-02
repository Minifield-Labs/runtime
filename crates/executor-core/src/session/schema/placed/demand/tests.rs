use super::*;
use crate::session::fixtures::{Fixture, backend, options};
use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::ResourceLimits;
use serde_json::json;

fn endpoints(fixture: Fixture) -> Result<PlacedEnds> {
    Ok(fixture.plan(options().loader)?.split_placed()?.1)
}

#[test]
fn paired_media_distinguishes_replay_from_cached_strides() -> Result<()> {
    let lanes = [backend(), backend()];
    let mut fixture = Fixture::text().audio();
    fixture.config["audio"]["sequence"]["max_position_embeddings"] = json!(7);
    let cached = endpoints(fixture.clone())?;
    let [entry, exit] = cached.extras(&lanes, 32)?;
    // One convolution history and one full K/V page, plus the retained
    // pre-edge generation. An append can replace both generations.
    let history = 2 * 4 * 4 + 7 * 4 * 8;
    assert_eq!(entry.history_bytes, 2 * history);
    assert_eq!(entry.append_bytes, 2 * history);
    assert_eq!(exit.mel_replay_rows, 1);
    fixture.config["audio"]["sequence"]["use_cache"] = json!(false);
    let complete = endpoints(fixture)?;
    let [entry, exit] = complete.extras(&lanes, 32)?;
    assert_eq!((entry.history_bytes, entry.append_bytes), (0, 0));
    assert_eq!(exit.mel_replay_rows, 7);
    // Complete replay retains its segment but no nested cache.
    let [short, _] = complete.extras(&lanes, 3)?;
    assert!(short.host_bytes < entry.host_bytes);
    Ok(())
}

#[test]
fn paired_media_uses_book_and_spectral_positions_independently() -> Result<()> {
    let lanes = [backend(), backend()];
    let predictor = endpoints(Fixture::text().predictor_width(8))?;
    let [_, one] = predictor.extras(&lanes, 1)?;
    let [_, many] = predictor.extras(&lanes, 32)?;
    assert_eq!(one.scratch_bytes, many.scratch_bytes);
    assert_eq!(many.history_bytes, 0);
    assert_eq!(many.generated_weight_bytes, 8 * 4);
    let decoder = endpoints(Fixture::text().codec().separate_decoder())?;
    let [_, one] = decoder.extras(&lanes, 1)?;
    let [_, many] = decoder.extras(&lanes, 48)?;
    assert_eq!(one.history_bytes, 2 * 4 * 8);
    assert_eq!(many.history_bytes, 64 * 4 * 8);
    assert_eq!(many.generated_weight_bytes, 0);
    assert!(many.host_bytes > one.host_bytes);
    Ok(())
}

#[test]
fn paired_media_checks_indivisible_stem_against_entry_allocator() -> Result<()> {
    let ends = endpoints(Fixture::text().audio())?;
    let lane = |limit| {
        Rc::new(RefCell::new(CpuBackend::new(
            47,
            ResourceLimits {
                max_allocation_bytes: limit,
                max_total_bytes: 1 << 20,
                max_pending_operations: 4,
            },
        )))
    };
    // 64 output rows permit 512 raw frames, each of width three.
    let raw = 512 * 3 * 4;
    let lanes = [lane(raw), lane(raw - 1)];
    ends.extras(&lanes, 64)?;
    let [entry, exit] = lanes;
    let reversed = [exit, entry];
    assert!(matches!(
        ends.extras(&reversed, 64),
        Err(ExecutorError::ResourceLimit(_))
    ));
    assert_eq!(
        reversed
            .each_ref()
            .map(|lane| lane.borrow().peak_accounted_bytes()),
        [0; 2]
    );
    Ok(())
}

#[test]
fn paired_media_rejects_unindexable_work_before_upload() -> Result<()> {
    let lanes = [backend(), backend()];
    let mut fixture = Fixture::text().audio();
    fixture.config["audio"]["sequence"]["max_position_embeddings"] = json!(u32::MAX);
    let audio = endpoints(fixture)?;
    assert!(matches!(
        audio.extras(&lanes, u64::from(u32::MAX)),
        Err(ExecutorError::Overflow(_))
    ));
    let decoder = endpoints(Fixture::text().codec().separate_decoder())?;
    assert!(matches!(
        decoder.extras(&lanes, u64::MAX),
        Err(ExecutorError::Overflow(_))
    ));
    assert_eq!(
        lanes
            .each_ref()
            .map(|lane| lane.borrow().peak_accounted_bytes()),
        [0; 2]
    );
    Ok(())
}
