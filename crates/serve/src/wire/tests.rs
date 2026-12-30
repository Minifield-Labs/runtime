use super::{
    Adapter, AdapterType, Device, DeviceSummary, Fault, Frame, Header, Inspection, MAX_PAYLOAD,
    ModelPlacement, ModelSummary, Op, Priority, Rejection, Request, StageSummary, Version, chunk,
    encoded_len, error, read, success,
};
use minifield_executor_core::{
    PointerAnswer, PointerOutput,
    session::{GenerateParams, InputChunk, OutputChunk, OutputKind, Sampling},
};
use serde_json::{Value, json};
use std::{
    io::{self, Read, Write},
    path::Path,
};

const HEADER: Header = Header {
    version: Version::V1,
    op: 6,
    flags: 0,
    request_id: 0x0807_0605_0403_0201,
    session_id: 0x9080_7060_5040_3020,
    payload_len: 0,
};

fn request(op: u8, body: &[u8]) -> Vec<u8> {
    let mut bytes = b"MFRT\x01".to_vec();
    bytes.push(op);
    bytes.extend(0_u16.to_le_bytes());
    bytes.extend(7_u64.to_le_bytes());
    bytes.extend(u64::from(matches!(op, 5..=8 | 10 | 12)).to_le_bytes());
    let Ok(len) = u32::try_from(body.len()) else {
        panic!("test input exceeds u32")
    };
    bytes.extend(len.to_le_bytes());
    bytes.extend(body);
    bytes
}

fn decode(op: u8, body: &[u8]) -> Result<Op, Fault> {
    decode_version(Version::V1, op, body)
}

fn decode_version(version: Version, op: u8, body: &[u8]) -> Result<Op, Fault> {
    let mut bytes = request(op, body);
    bytes[4] = version as u8;
    match read(&mut bytes.as_slice(), &mut None) {
        Ok(Some(Ok(request))) => Ok(request.body),
        Ok(Some(Err(rejection))) if !rejection.fatal => Err(rejection.code),
        other => panic!("expected recoverable request: {other:?}"),
    }
}

struct Short<T>(T);

impl<T: Read> Read for Short<T> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        self.0.by_ref().take(1).read(bytes)
    }
}

impl Write for Short<Vec<u8>> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if let Some(&byte) = bytes.first() {
            self.0.push(byte);
            Ok(1)
        } else {
            Ok(0)
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn bytes(frame: &Frame) -> io::Result<Vec<u8>> {
    let mut writer = Short(Vec::new());
    frame.write_to(&mut writer)?;
    Ok(writer.0)
}

#[test]
fn hand_encoded_requests_survive_short_reads_and_preserve_boundaries() -> io::Result<()> {
    let mut input = Short(concat!(
        "MFRT\x01\x07\0\0\x01\x02\x03\x04\x05\x06\x07\x08\x10\x20\x30\x40\x50\x60\x70\x7f\x02\0\0\0{}",
        "MFRT\x01\x03\0\0\x01\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\x04\x01\0\0{}"
    ).as_bytes().chain(io::repeat(b' ').take(258)));
    let mut bound = None;
    let Some(Ok(Request {
        header,
        body: Op::Snapshot,
    })) = read(&mut input, &mut bound)?
    else {
        panic!("missing Snapshot")
    };
    assert_eq!(
        header,
        Header {
            op: 7,
            session_id: 0x7f70_6050_4030_2010,
            payload_len: 2,
            ..HEADER
        }
    );
    assert!(matches!(
        read(&mut input, &mut bound)?,
        Some(Ok(Request {
            header: Header {
                request_id: 1,
                payload_len: 260,
                ..
            },
            body: Op::Inspect
        }))
    ));
    assert!(read(&mut input, &mut bound)?.is_none());
    Ok(())
}

#[test]
fn golden_chunk_error_and_terminal_survive_short_writes() -> io::Result<()> {
    let Ok(token) = chunk(HEADER, OutputChunk::Token(99)) else {
        panic!("token")
    };
    assert_eq!(token.terminal_id(), None);
    assert_eq!(bytes(&token)?, b"MFRT\x01\x06\x02\0\x01\x02\x03\x04\x05\x06\x07\x08\x20\x30\x40\x50\x60\x70\x80\x90\x0c\0\0\0{\"token\":99}");
    let busy = error(HEADER, Fault::Busy);
    assert_eq!(busy.terminal_id(), Some(HEADER.request_id));
    assert_eq!(bytes(&busy)?, b"MFRT\x01\x06\x05\0\x01\x02\x03\x04\x05\x06\x07\x08\x20\x30\x40\x50\x60\x70\x80\x90\x0f\0\0\0{\"code\":\"busy\"}");
    let Ok(terminal) = success(HEADER, &json!({})) else {
        panic!("terminal")
    };
    assert_eq!(terminal.terminal_id(), Some(HEADER.request_id));
    assert_eq!(bytes(&terminal)?, b"MFRT\x01\x06\x01\0\x01\x02\x03\x04\x05\x06\x07\x08\x20\x30\x40\x50\x60\x70\x80\x90\x02\0\0\0{}");
    Ok(())
}

#[test]
fn only_eof_before_the_first_byte_is_clean() -> io::Result<()> {
    assert!(read(&mut io::empty(), &mut None)?.is_none());
    let full = request(3, b"{}");
    for end in 1..full.len() {
        assert!(
            matches!(read(&mut &full[..end], &mut None), Err(e) if e.kind() == io::ErrorKind::UnexpectedEof)
        );
    }
    Ok(())
}

#[test]
fn fatal_header_errors_do_not_require_a_body() -> io::Result<()> {
    for (index, replacement, code) in [
        (0, b'?', Fault::InvalidRequest),
        (4, 3, Fault::UnsupportedVersion),
        (24, 0, Fault::InvalidRequest),
        (27, 1, Fault::ResourceLimit),
    ] {
        let mut bad = request(3, b"{}");
        bad[index] = replacement;
        let mut input = bad.as_slice();
        let Some(Err(rejection)) = read(&mut input, &mut None)? else {
            panic!("bad header")
        };
        assert!(rejection.fatal);
        assert_eq!(rejection.header.request_id, 7);
        assert_eq!(rejection.code, code);
        assert_eq!(input, b"{}");
    }
    Ok(())
}

#[test]
fn largest_payload_is_read_exactly() -> io::Result<()> {
    let mut header = request(3, b"");
    header[27] = 1;
    let mut input = header
        .as_slice()
        .chain(io::repeat(b' ').take(16_777_214))
        .chain(&b"{}"[..]);
    assert!(matches!(
        read(&mut input, &mut None)?,
        Some(Ok(Request {
            body: Op::Inspect,
            ..
        }))
    ));
    Ok(())
}

#[test]
fn recovery_consumes_one_bounded_payload() -> io::Result<()> {
    for (index, replacement, code) in [
        (5, 88, Fault::Unsupported),
        (7, 1, Fault::InvalidRequest),
        (8, 0, Fault::InvalidRequest),
        (16, 2, Fault::InvalidRequest),
        (28, 0xff, Fault::InvalidRequest),
        (29, b']', Fault::InvalidRequest),
    ] {
        let mut bad = request(3, b"{}");
        bad[index] = replacement;
        let mut next = request(3, b"{}");
        next[8] = 42;
        bad.extend(next);
        let mut input = bad.as_slice();
        let mut bound = None;
        assert!(
            matches!(read(&mut input, &mut bound)?, Some(Err(Rejection {code:c,fatal:false,..})) if c==code)
        );
        assert!(matches!(
            read(&mut input, &mut bound)?,
            Some(Ok(Request {
                header: Header { request_id: 42, .. },
                body: Op::Inspect
            }))
        ));
    }
    Ok(())
}

#[test]
fn fork_accepts_only_an_optional_nonzero_snapshot_id() {
    for (body, expected) in [
        ("{}", None),
        (r#"{"snapshot_id":1}"#, Some(1)),
        (r#"{"snapshot_id":18446744073709551615}"#, Some(u64::MAX)),
    ] {
        let Ok(Op::Fork { snapshot_id }) = decode(12, body.as_bytes()) else {
            panic!("rejected {body}")
        };
        assert_eq!(snapshot_id, expected);
    }
    for body in [
        "[]",
        "[1]",
        "null",
        "1",
        r#"{"snapshot_id":null}"#,
        r#"{"snapshot_id":0}"#,
        r#"{"snapshot_id":-1}"#,
        r#"{"snapshot_id":true}"#,
        r#"{"snapshot_id":1.0}"#,
        r#"{"snapshot_id":18446744073709551616}"#,
        r#"{"snapshot_id":"1"}"#,
        r#"{"snapshot_id":1,"snapshot_id":2}"#,
        r#"{"limits":{}}"#,
    ] {
        assert!(
            matches!(decode(12, body.as_bytes()), Err(Fault::InvalidRequest)),
            "{body}"
        );
    }
    assert!(matches!(decode(8, b"{}"), Err(Fault::InvalidRequest)));
}

#[test]
fn fork_rejections_consume_exactly_one_frame() -> io::Result<()> {
    for (offset, value) in [(6, 1), (8, 0), (16, 0), (29, b']')] {
        let mut bad = request(12, b"{}");
        bad[offset] = value;
        bad.extend(request(12, b"{}"));
        let mut input = bad.as_slice();
        let mut bound = None;
        assert!(matches!(
            read(&mut input, &mut bound)?,
            Some(Err(Rejection {
                code: Fault::InvalidRequest,
                fatal: false,
                ..
            }))
        ));
        assert!(matches!(
            read(&mut input, &mut bound)?,
            Some(Ok(Request {
                body: Op::Fork { snapshot_id: None },
                ..
            }))
        ));
    }
    Ok(())
}

#[test]
fn invalid_shapes_unknown_fields_and_overflow_do_not_coerce() {
    for (op, body) in [
        (
            1,
            r#"{"model_id":"m","path":".","device":"cuda:4294967296"}"#,
        ),
        (1, r#"{"model_id":"m","path":"","device":"cpu"}"#),
        (2, r#"{"model_id":""}"#),
        (3, "[]"),
        (3, r#"{"extra":0}"#),
        (4, r#"{"model_id":"m","limits":[3]}"#),
        (4, r#"{"model_id":"m","limits":{"max_tokens":null}}"#),
        (4, r#"{"model_id":"m","limits":{"max_tokens":0}}"#),
        (5, "{}"),
        (5, r#"{"tokens":[]}"#),
        (5, r#"{"tokens":[-1]}"#),
        (5, r#"{"tokens":[4294967296]}"#),
        (5, r#"{"tokens":[1],"tokens":[2]}"#),
        (5, r#"{"tokens":[1],"codes":[[2]]}"#),
        (5, r#"{"embeddings":[[]]}"#),
        (5, r#"{"mel":[[1],[2,3]]}"#),
        (5, r#"{"embeddings":[[1e39]]}"#),
        (5, r#"{"codes":[[1,2],[1]]}"#),
        (5, r#"{"codes":[[1.5]]}"#),
        (7, r#"{"id":5}"#),
        (8, r#"{"snapshot_id":18446744073709551616}"#),
        (9, r#"{"request_id":0}"#),
        (10, "null"),
        (11, r#"{"grants":[]}"#),
        (11, r#"{"grants":[[1,2]]}"#),
        (11, r#"{"grants":[{"request_id":1,"credits":0}]}"#),
        (
            11,
            r#"{"grants":[{"request_id":1,"credits":1},{"request_id":1,"credits":2}]}"#,
        ),
    ] {
        assert!(
            matches!(decode(op, body.as_bytes()), Err(Fault::InvalidRequest)),
            "{body}"
        );
    }
}

#[test]
fn load_preserves_explicit_gguf_options_and_omissions() {
    for (options, companion, config, repack) in [
        ("", None, None, None),
        (r#","repack_int8":false"#, None, None, Some(false)),
        (r#","repack_int8":true"#, None, None, Some(true)),
        (r#","companion":"part""#, Some("part"), None, None),
        (
            r#","companion":"part","companion_config":"extra.json","repack_int8":true"#,
            Some("part"),
            Some("extra.json"),
            Some(true),
        ),
    ] {
        let body = format!(r#"{{"model_id":"m","path":"base","device":"cpu"{options}}}"#);
        let Ok(Op::Load { source, .. }) = decode(1, body.as_bytes()) else {
            panic!("rejected {body}")
        };
        assert_eq!(source.path, Path::new("base"));
        assert_eq!(source.companion.as_deref(), companion.map(Path::new));
        assert_eq!(source.companion_config.as_deref(), config.map(Path::new));
        assert_eq!(source.repack_int8, repack);
    }
}

#[test]
fn placement_normalizes_both_ordinals_without_losing_limits() -> io::Result<()> {
    let body = br#"{"model_id":"p","path":"dir","device":"cuda:04","continuation_device":"cuda:02","max_tokens":131072,"free_vram_reserve_bytes":0}"#;
    assert!(matches!(decode(1, body), Err(Fault::InvalidRequest)));
    let mut bytes = request(1, body);
    bytes[4] = 2;
    let Some(Ok(Request {
        body: Op::Load { device, source, .. },
        ..
    })) = read(&mut bytes.as_slice(), &mut None)?
    else {
        panic!("expected paired Load")
    };
    assert_eq!(device, Device::Cuda(4));
    assert_eq!(
        source.placement,
        Some(super::Placement {
            continuation_device: Device::Cuda(2),
            max_tokens: 131_072,
        })
    );
    assert_eq!(source.free_vram_reserve_bytes, Some(0));
    Ok(())
}

#[test]
fn kv_options_preserve_omissions_and_exact_unsigned_values() {
    use minifield_executor_core::KvPrecision::{F32, Int8G64};
    for (fields, precision, reserve) in [
        ("", None, None),
        (r#","kv_precision":"f32""#, Some(F32), None),
        (r#","kv_precision":"int8_g64""#, Some(Int8G64), None),
        (
            r#","kv_precision":"int8_g64","free_vram_reserve_bytes":0"#,
            Some(Int8G64),
            Some(0),
        ),
        (
            r#","kv_precision":"int8_g64","free_vram_reserve_bytes":18446744073709551615"#,
            Some(Int8G64),
            Some(u64::MAX),
        ),
    ] {
        let body = format!(r#"{{"model_id":"m","path":"base","device":"cuda:1"{fields}}}"#);
        let Ok(Op::Load { source, .. }) = decode(1, body.as_bytes()) else {
            panic!("rejected {body}")
        };
        assert_eq!(source.kv_precision, precision);
        assert_eq!(source.free_vram_reserve_bytes, reserve);
    }
}

#[test]
fn invalid_kv_policy_is_rejected_before_dispatch() {
    for fields in [
        r#""kv_precision":null"#,
        r#""kv_precision":"int8""#,
        r#""kv_precision":{"f32":null}"#,
        r#""kv_precision":"f32","kv_precision":"int8_g64""#,
        r#""kv_precision":"int8_g64","free_vram_reserve_bytes":null"#,
        r#""kv_precision":"int8_g64","free_vram_reserve_bytes":-1"#,
        r#""kv_precision":"int8_g64","free_vram_reserve_bytes":1.5"#,
        r#""kv_precision":"int8_g64","free_vram_reserve_bytes":18446744073709551616"#,
        r#""kv_precision":"int8_g64","free_vram_reserve_bytes":0,"free_vram_reserve_bytes":1"#,
        r#""free_vram_reserve_bytes":1"#,
        r#""kv_precision":"f32","free_vram_reserve_bytes":1"#,
    ] {
        let body = format!(r#"{{"model_id":"m","path":"base","device":"cuda:0",{fields}}}"#);
        assert!(
            matches!(decode(1, body.as_bytes()), Err(Fault::InvalidRequest)),
            "{body}"
        );
    }
    for device in ["cpu", "metal", "wgpu"] {
        let body = json!({"model_id":"m","path":"base","device":device,
            "kv_precision":"int8_g64","free_vram_reserve_bytes":0});
        assert!(matches!(
            decode(1, body.to_string().as_bytes()),
            Err(Fault::InvalidRequest)
        ));
    }
}

#[test]
fn malformed_load_options_are_recoverable() {
    for fields in [
        r#""companion_config":"extra.json""#,
        r#""companion":null"#,
        r#""companion":"""#,
        r#""companion":"bad\u0000path""#,
        r#""companion":"part","companion_config":null"#,
        r#""companion":"part","companion_config":"""#,
        r#""companion":"part","companion_config":"bad\u0000path""#,
        r#""repack_int8":null"#,
        r#""repack_int8":"true""#,
        r#""repack_int8":1"#,
        r#""repack_int8":false,"repack_int8":true"#,
        r#""companion":"a","companion":"b""#,
        r#""repack":true"#,
    ] {
        let body = format!(r#"{{"model_id":"m","path":"base","device":"cpu",{fields}}}"#);
        assert!(
            matches!(decode(1, body.as_bytes()), Err(Fault::InvalidRequest)),
            "{body}"
        );
    }
}

#[test]
fn generation_validates_output_specific_parameters_before_dispatch() {
    for body in [
        r#"{"output":"tokens","priority":"Live","credits":1}"#,
        r#"{"output":"logits","priority":"Live","credits":1,"max_steps":0}"#,
        r#"{"output":"classes","priority":"Live","credits":1,"max_steps":1}"#,
        r#"{"output":"pointers","priority":"Warmup","credits":0,"sampling":{}}"#,
        r#"{"output":"pcm","priority":"Live","credits":0,"sampling":{"seed":2}}"#,
        r#"{"output":"pcm","priority":"live","credits":0}"#,
        r#"{"output":"pcm","priority":"Live","credits":4294967296}"#,
        r#"{"output":"pcm","priority":"Live","credits":0,"finish":null}"#,
        r#"{"output":"codes","priority":"Live","credits":1,"max_steps":1,"finish":false}"#,
        r#"{"output":"tokens","priority":"Live","credits":1,"max_steps":1,"sampling":{"temperature":1e50}}"#,
        r#"{"output":"logits","priority":"Live","credits":1,"max_steps":1,"sampling":{"rep_penalty":0}}"#,
        r#"{"output":"codes","priority":"Live","credits":1,"max_steps":1,"sampling":{"extra":4}}"#,
    ] {
        assert!(
            matches!(decode(6, body.as_bytes()), Err(Fault::InvalidRequest)),
            "{body}"
        );
    }
    for (output, name, steps, advance, finish) in [
        (OutputKind::Tokens, "tokens", Some(2), true, false),
        (OutputKind::Logits, "logits", Some(2), true, false),
        (OutputKind::Classes, "classes", None, false, false),
        (OutputKind::Pointers, "pointers", None, false, false),
        (OutputKind::Codes, "codes", Some(2), true, false),
        (OutputKind::Pcm, "pcm", Some(2), true, false),
        (OutputKind::Pcm, "pcm", None, false, false),
    ] {
        let mut body = json!({"priority":"Live","credits":0,"output":name});
        if let Some(steps) = steps {
            body["max_steps"] = json!(steps);
        }
        let Ok(Op::Generate {
            params,
            priority: Priority::Live,
            credits: 0,
        }) = decode(6, body.to_string().as_bytes())
        else {
            panic!("{body}")
        };
        assert_eq!(
            params,
            GenerateParams {
                output,
                max_steps: steps,
                sampling: Sampling::default(),
                advance,
                finish
            }
        );
    }
}

#[test]
fn v2_prefill_bounds_feature_blocks_and_relative_selections() {
    let block = r#"{"mel_block":{"frames":[[-0.5],[1]],"trim_left":2,"trim_right":1,"position":3,"reset":false}}"#;
    let marked = r#"{"conditioned_tokens":{"tokens":[8,1,4],"indices":[0,2]}}"#;
    let prefill = |body: &str| decode_version(Version::V2, 5, body.as_bytes());
    for body in [block, marked] {
        assert!(matches!(
            decode(5, body.as_bytes()),
            Err(Fault::InvalidRequest)
        ));
    }
    assert!(matches!(
        prefill(block),
        Ok(Op::Prefill(InputChunk::MelBlock {
            frames, trim_left: 2, trim_right: 1, position: 3, reset: false,
        })) if frames == [vec![-0.5], vec![1.0]]
    ));
    for indices in [vec![0, 2], vec![]] {
        let body = marked.replace("[0,2]", &json!(indices).to_string());
        assert!(matches!(
            prefill(&body),
            Ok(Op::Prefill(InputChunk::ConditionedTokens {tokens, indices: selected}))
                if tokens == [8, 1, 4] && selected == indices
        ));
    }
    for body in [
        block.replace("false", "true"),
        block.replace("[-0.5]", "[1,2]"),
        block.replace("-0.5", "1e39"),
        block.replace(":2,", ":18446744073709551615,"),
        block.replace(r#","reset":false"#, ""),
        r#"{"mel_block":[[[1]],0,0,0,true]}"#.into(),
        r#"{"conditioned_tokens":[[1],[0]]}"#.into(),
        marked.replace("[8,1,4]", "[4294967296,1,4]"),
        marked.replace("[0,2]", "[2,1]"),
        marked.replace("[0,2]", "[1,1]"),
        marked.replace("[0,2]", "[3]"),
        marked.replace("[0,2]", "null"),
        marked.replace("[0,2]", r#"[],"indices":[]"#),
        marked.replace("[0,2]", r#"[],"extra":0"#),
    ] {
        assert!(
            matches!(prefill(&body), Err(Fault::InvalidRequest)),
            "{body}"
        );
    }
    let oversized = marked.replace("[8,1,4]", &format!("[{}1]", "1,".repeat(131_072)));
    assert!(matches!(prefill(&oversized), Err(Fault::ResourceLimit)));
}

#[test]
fn v2_conditioned_pcm_distinguishes_draws_drain_and_current_scores() {
    let generate = |body: &str| decode_version(Version::V2, 6, body.as_bytes());
    let scores = r#"{"output":"logits","credits":1,"priority":"Live"}"#;
    assert!(matches!(
        decode(6, scores.as_bytes()),
        Err(Fault::InvalidRequest)
    ));
    assert!(matches!(
        generate(scores),
        Ok(Op::Generate {
            params: GenerateParams {
                output: OutputKind::Logits,
                advance: false,
                max_steps: Some(1),
                ..
            },
            ..
        })
    ));
    let pcm = r#"{"output":"conditioned_pcm","priority":"Live","credits":8,"max_steps":5,"min_steps":0,"seed":18446744073709551615,"finish":false}"#;
    assert!(matches!(
        decode(6, pcm.as_bytes()),
        Err(Fault::InvalidRequest)
    ));
    for (max, min_steps, finish) in [(5, 0, false), (5, 5, false), (5, 0, true), (0, 0, true)] {
        let body = pcm
            .replace(":5,", &format!(":{max},"))
            .replace(":0,", &format!(":{min_steps},"))
            .replace("false", &finish.to_string());
        let Ok(Op::Generate {
            params,
            priority: Priority::Live,
            credits: 8,
        }) = generate(&body)
        else {
            panic!("rejected {body}")
        };
        assert_eq!(
            params,
            GenerateParams {
                output: OutputKind::ConditionedPcm { min_steps },
                max_steps: Some(max),
                sampling: Sampling {
                    seed: Some(u64::MAX),
                    ..Sampling::default()
                },
                advance: true,
                finish,
            }
        );
    }
    for body in [
        pcm.replace(":5,", ":0,"),
        pcm.replace(":5,", ":4294967296,"),
        pcm.replace(":0,", ":1,"),
        pcm.replace(":0,", ":5,").replace("false", "true"),
        pcm.replace(r#""min_steps":0,"#, ""),
        pcm.replace("18446744073709551615", "null"),
        pcm.replace("false", r#"false,"sampling":{}"#),
        pcm.replace("false", r#"false,"seed":0"#),
        pcm.replace("conditioned_pcm", "pcm"),
        scores.replace('}', r#","max_steps":0}"#),
    ] {
        assert!(
            matches!(generate(&body), Err(Fault::InvalidRequest)),
            "{body}"
        );
    }
}

#[test]
fn draining_queued_codes_is_distinct_from_finalizing_the_decoder() {
    let pcm = |body: &[u8]| {
        let Ok(Op::Generate { params, .. }) = decode(6, body) else {
            panic!("expected a PCM drain")
        };
        params
    };
    let drain = pcm(br#"{"output":"pcm","priority":"Live","credits":16}"#);
    let partial = pcm(br#"{"output":"pcm","priority":"Live","credits":16,"finish":false}"#);
    let flush = pcm(br#"{"output":"pcm","priority":"Live","credits":16,"finish":true}"#);
    assert_eq!(drain, partial);
    assert!(!drain.finish);
    assert_eq!(
        flush,
        GenerateParams {
            finish: true,
            ..drain
        }
    );
}

#[test]
fn oversized_prefill_is_rejected_rather_than_truncated() {
    let mut body = String::from("{\"tokens\":[1");
    body.push_str(&",2".repeat(131_071));
    body.push_str("]}");
    assert!(
        matches!(decode(5,body.as_bytes()), Ok(Op::Prefill(InputChunk::Tokens(v))) if v.len()==131_072 && v.first()==Some(&1) && v.last()==Some(&2))
    );
    body.insert_str(body.len() - 2, ",3");
    assert!(matches!(
        decode(5, body.as_bytes()),
        Err(Fault::ResourceLimit)
    ));
}

#[test]
fn score_size_preflight_is_specific_to_the_requested_output() {
    let Ok(config) = minifield_executor_core::parse_sequence_config(
        br#"{
        "hidden_size":8,"intermediate_size":16,"block_auto_adjust_ff_dim":false,
        "num_hidden_layers":1,"layer_types":["conv"],"conv_width":2,
        "norm_eps":0.00001,"tie_word_embeddings":true,"vocab_size":2000000,"dtype":"float32"
    }"#,
    ) else {
        panic!("large vocabulary geometry")
    };
    assert_eq!(
        super::check_scores(OutputKind::Logits, &config),
        Err(Fault::ResourceLimit)
    );
    assert_eq!(super::check_scores(OutputKind::Tokens, &config), Ok(()));
}

#[test]
fn seeded_predictive_pcm_and_control_ids_are_preserved() {
    let body = br#"{"output":"pcm","priority":"Speculative","credits":3,"finish":false,"max_steps":7,"sampling":{"temperature":0.5,"seed":18446744073709551615,"top_k":2,"rep_penalty":1.25,"rep_window":9}}"#;
    let Ok(Op::Generate {
        params,
        priority: Priority::Speculative,
        credits: 3,
    }) = decode(6, body)
    else {
        panic!("predictive PCM")
    };
    assert_eq!(
        params,
        GenerateParams {
            output: OutputKind::Pcm,
            max_steps: Some(7),
            advance: true,
            finish: false,
            sampling: Sampling {
                temperature: 0.5,
                seed: Some(u64::MAX),
                top_k: 2,
                rep_penalty: 1.25,
                rep_window: 9
            },
        }
    );
    let grants = br#"{"grants":[{"request_id":18446744073709551615,"credits":4294967295},{"request_id":2,"credits":1}]}"#;
    assert!(
        matches!(decode(11,grants),Ok(Op::Credit {grants:g}) if g==[(u64::MAX,u32::MAX),(2,1)])
    );
}

#[test]
fn pointer_shape_and_answer_budget_are_checked_before_prefill() {
    let question = json!({"query_index":0,"option_indices":[0,1],"kind":{"type":"choice"}});
    let mut body = json!({"pointers":{"token_ids":[7,2],"questions":[question]}});
    assert!(
        matches!(decode(5,body.to_string().as_bytes()),Ok(Op::Prefill(InputChunk::Pointer(input))) if input.segments.ids()==[1,1])
    );
    for segments in [json!([1]), json!([1, 2]), json!([0, 1])] {
        body["pointers"]["segments"] = segments;
        assert!(matches!(
            decode(5, body.to_string().as_bytes()),
            Err(Fault::InvalidRequest)
        ));
    }
    body["pointers"]["segments"] = json!([2, 2]);
    for kind in [
        json!({"type":"binary","positive_option":2}),
        json!({"type":"choice","positive_option":1}),
        json!({"type":"extract","source_start":1,"absent_index":0,"selectable":[true,true],"presence_threshold":0.5}),
    ] {
        body["pointers"]["questions"][0]["kind"] = kind;
        assert!(matches!(
            decode(5, body.to_string().as_bytes()),
            Err(Fault::InvalidRequest)
        ));
    }
    let large = json!({"pointers":{"token_ids":vec![1;8192],"questions":vec![question;1024]}});
    assert!(matches!(
        decode(5, large.to_string().as_bytes()),
        Err(Fault::ResourceLimit)
    ));
}

#[test]
fn pointer_chunks_preserve_typed_answers_and_reject_nonfinite_values() -> io::Result<()> {
    let mut output = PointerOutput {
        tokens: 2,
        start: vec![0.5; 8],
        end: vec![1.0; 8],
        answers: vec![
            PointerAnswer::Choice {
                index: 1,
                probabilities: vec![0.25, 0.75],
            },
            PointerAnswer::Ordinal {
                value: 0.5,
                probabilities: vec![0.5, 0.5],
            },
            PointerAnswer::Binary {
                probability: 0.75,
                probabilities: vec![0.25, 0.75],
            },
            PointerAnswer::Span {
                span: Some([0, 1]),
                presence: 0.5,
            },
        ],
    };
    let Ok(frame) = chunk(HEADER, OutputChunk::Pointers(output.clone())) else {
        panic!("pointer chunk")
    };
    let value: Value = serde_json::from_slice(&bytes(&frame)?[28..])?;
    assert_eq!(
        value,
        json!({"pointers":{"start":output.start,"end":output.end,"answers":[
            {"type":"choice","index":1,"probabilities":[0.25,0.75]},
            {"type":"ordinal","value":0.5,"probabilities":[0.5,0.5]},
            {"type":"binary","probability":0.75,"probabilities":[0.25,0.75]},
            {"type":"extract","span":[0,1],"presence":0.5}
        ]}})
    );
    output.answers[0] = PointerAnswer::Ordinal {
        value: f64::NAN,
        probabilities: vec![1.0],
    };
    for bad in [
        OutputChunk::Pointers(output),
        OutputChunk::Logits(vec![f32::INFINITY]),
        OutputChunk::Classes(vec![f32::NAN]),
    ] {
        assert!(matches!(chunk(HEADER, bad), Err(Fault::BackendFailure)));
    }
    Ok(())
}

#[test]
fn inspection_count_includes_escaping_metadata_and_maximal_counters() -> serde_json::Result<()> {
    let first = ModelSummary {
        model_id: "\"\\\u{0000}\n中",
        device: Device::Cpu,
        inputs: &["tokens", "embeddings"],
        outputs: &["logits"],
        resident_bytes: u64::MAX,
        active_sessions: usize::MAX,
        max_tokens: u64::MAX,
        sample_rate: None,
        placement: None,
    };
    let models = [
        ModelSummary {
            model_id: "λ\t",
            device: Device::Cuda(u32::MAX),
            sample_rate: Some(u32::MAX),
            placement: Some(ModelPlacement {
                continuation_device: Device::Cuda(0),
                stages: [
                    StageSummary {
                        device: Device::Cuda(u32::MAX),
                        start: 0,
                        end: 1,
                        weight_bytes: 1,
                    },
                    StageSummary {
                        device: Device::Cuda(0),
                        start: 1,
                        end: usize::MAX,
                        weight_bytes: u64::MAX - 1,
                    },
                ],
                config_sha256: [0x0b; 32],
                asset_sha256: [0xaf; 32],
            }),
            ..first
        },
        first,
    ];
    let devices = [
        Device::Cpu,
        Device::Cuda(u32::MAX),
        Device::Metal,
        Device::Wgpu,
    ]
    .map(DeviceSummary::maximum);
    for models in [&models[..0], &models[..1], &models[..]] {
        let inspection = Inspection {
            models,
            devices: &devices,
        };
        let encoded = serde_json::to_vec(&inspection)?;
        assert_eq!(encoded_len(&inspection), Ok(encoded.len()));
        let actual: Value = serde_json::from_slice(&encoded)?;
        assert_eq!(actual["devices"][1]["device"], "cuda:4294967295");
        if models.len() == 2 {
            assert_eq!(actual["models"][0]["sample_rate"], u32::MAX);
            assert_eq!(actual["models"][0]["config_sha256"], "0b".repeat(32));
            assert_eq!(actual["models"][0]["asset_sha256"], "af".repeat(32));
            assert!(actual["models"][1].get("stages").is_none());
            assert!(actual["models"][1].get("sample_rate").is_none());
        }
    }
    Ok(())
}

#[test]
fn inspection_reserves_selected_adapter_before_initialization() -> serde_json::Result<()> {
    let device = Device::Wgpu;
    let idle = DeviceSummary {
        device,
        resident_bytes: 0,
        peak_bytes: 0,
        adapter: None,
        telemetry: None,
    };
    assert_eq!(
        serde_json::to_value(idle)?,
        json!({"device":"wgpu","resident_bytes":0,"peak_bytes":0})
    );
    let reserved = encoded_len(&DeviceSummary::maximum(device));
    for (device_type, label) in [
        (AdapterType::DiscreteGpu, "discrete_gpu"),
        (AdapterType::IntegratedGpu, "integrated_gpu"),
    ] {
        let selected = DeviceSummary {
            device,
            resident_bytes: u64::MAX,
            peak_bytes: u64::MAX,
            telemetry: DeviceSummary::maximum(device).telemetry,
            adapter: Some(Adapter {
                device_type,
                vendor: u32::MAX,
                device: u32::MAX,
            }),
        };
        let encoded = serde_json::to_vec(&selected)?;
        assert!(reserved.is_ok_and(|size| size >= encoded.len()));
        let actual: Value = serde_json::from_slice(&encoded)?;
        assert_eq!(
            actual["adapter"],
            json!({"device_type":label,"vendor":u32::MAX,"device":u32::MAX})
        );
    }
    Ok(())
}

#[test]
fn exact_limit_and_one_byte_overflow_use_identical_accounting() {
    let mut id = "x".repeat(MAX_PAYLOAD - br#"{"model_id":""}"#.len());
    let payload = std::collections::BTreeMap::from([("model_id", &id)]);
    assert_eq!(encoded_len(&payload), Ok(MAX_PAYLOAD));
    let Ok(frame) = success(HEADER, &payload) else {
        panic!("exact limit")
    };
    let mut buffer = Vec::new();
    assert!(frame.write_to(&mut buffer).is_ok());
    assert_eq!(&buffer[24..28], b"\0\0\0\x01");
    assert_eq!(buffer.len(), MAX_PAYLOAD + 28);
    id.push('x');
    let payload = std::collections::BTreeMap::from([("model_id", &id)]);
    assert_eq!(encoded_len(&payload), Err(Fault::ResourceLimit));
    assert!(matches!(
        success(HEADER, &payload),
        Err(Fault::ResourceLimit)
    ));
}
