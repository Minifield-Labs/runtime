//! Exercise the same v2 turn over a single CPU lane and a paired placement.

use super::{Client, GENERATE, PREFILL, Result, Stream, logits, model};
use serde_json::{Value, json};

fn block(position: u64) -> Value {
    json!({"mel_block":{
        "frames":vec![[0.25, -0.75]; 11], "trim_left":1, "trim_right":0,
        "position":position, "reset":position == 0
    }})
}

fn unit(max: u32, min: u32, finish: bool) -> Value {
    json!({
        "output":"conditioned_pcm", "priority":"Live", "credits":1,
        "max_steps":max, "min_steps":min, "finish":finish, "seed":817
    })
}

fn current(client: &mut Client, session: u64) -> Result<Vec<f32>> {
    let read = json!({"output":"logits","priority":"Live","credits":1});
    let [chunk]: [Value; 1] = client
        .generate(session, &read)?
        .try_into()
        .map_err(|_| "expected current logits")?;
    logits(chunk)
}

fn wave(client: &mut Client, session: u64, request: &Value, count: usize) -> Result<Vec<i16>> {
    let [mut chunk]: [Value; 1] = client
        .generate(session, request)?
        .try_into()
        .map_err(|_| "expected one PCM chunk")?;
    assert_eq!(chunk["sample_rate"], 7200);
    let samples: Vec<i16> = serde_json::from_value(chunk["pcm"].take())?;
    assert_eq!(samples.len(), count);
    assert!(samples.iter().any(|&sample| sample != 0));
    Ok(samples)
}

type Turn = [Vec<i16>; 2];

fn complete(client: &mut Client, session: u64) -> Result<Turn> {
    // Four codes at 36 samples each, then two retained codes plus the delayed tail.
    let head = wave(client, session, &unit(5, 5, false), 144)?;
    let drain = unit(0, 0, true);
    let tail = wave(client, session, &drain, 120)?;
    client.reject(GENERATE, session, &drain, "invalid_request")?;
    Ok([head, tail])
}

pub(super) fn exercise(client: &mut Client, name: &str) -> Result<(Vec<f32>, Turn)> {
    let report = client.inspect()?;
    let entry = model(&report, name)?;
    assert_eq!(entry["sample_rate"], 7200);
    for (key, modes) in [
        (
            "inputs",
            &["tokens", "embeddings", "mel_block", "conditioned_tokens"][..],
        ),
        ("outputs", &["tokens", "logits", "conditioned_pcm"][..]),
    ] {
        let published = entry[key].as_array().ok_or("missing capabilities")?;
        for &mode in modes {
            assert!(published.iter().any(|v| v == mode), "missing {mode}");
        }
    }
    let session = client.open_with(name, &json!({"max_tokens":16}))?;
    client.prefill(session, &json!({"tokens":[5]}))?;
    client.prefill(session, &block(0))?;
    client.prefill(
        session,
        &json!({"conditioned_tokens":{"tokens":[2,1,0,1,2],"indices":[1,2,4]}}),
    )?;
    let first = current(client, session)?;
    assert!(client.generate(session, &unit(1, 0, false))?.is_empty());
    client.reject(PREFILL, session, &block(4), "invalid_request")?;
    assert_eq!(current(client, session)?, first);
    client.prefill(session, &block(5))?;
    client.prefill(
        session,
        &json!({"conditioned_tokens":{"tokens":[1,2,0],"indices":[0,2]}}),
    )?;
    let saved = client.snapshot(session)?;
    let sibling = client.fork(session, Some(saved))?;
    let scores = current(client, session)?;
    let mut request = unit(5, 5, false);
    request["seed"] = json!(818);
    client.reject(GENERATE, session, &request, "invalid_request")?;
    request["seed"] = json!(817);
    request["credits"] = json!(0);
    let parked = Stream {
        id: client.send(GENERATE, session, &request)?,
        session,
        steps: 1,
    };
    client.inspect()?;
    client.cancel(parked)?;
    let samples = complete(client, session)?;
    assert_eq!(current(client, session)?, scores);

    // Feed a non-greedy choice on both sides. The sibling has neither read
    // scores nor advanced synthesis, and its queued selections must survive.
    let alternate = usize::from(scores[0] >= scores[1]);
    let input = json!({"tokens":[alternate]});
    client.prefill(session, &input)?;
    client.prefill(sibling, &input)?;
    let next = current(client, session)?;
    assert_ne!(next, scores);
    assert_eq!(next, current(client, sibling)?);
    assert_eq!(complete(client, sibling)?, samples);
    client.close(sibling)?;
    client.restore(session, saved)?;
    assert_eq!(complete(client, session)?, samples);
    client.prefill(
        session,
        &json!({"conditioned_tokens":{"tokens":[1],"indices":[0]}}),
    )?;
    let mut finish = unit(1, 0, true);
    finish["seed"] = json!(818);
    wave(client, session, &finish, 72)?;
    client.close(session)?;
    Ok((scores, samples))
}
