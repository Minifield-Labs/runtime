#![cfg(unix)]

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const SCHEMA: &[u8] = include_bytes!("../../../docs/serve-v1.schema.json");
const V1_SHA256: &str = "1167bc71d35dc8e7b7aec9ad7adc0ae59e9e57a5e25158c4cbb990dcf78d3e99";
const V2_SCHEMA: &[u8] = include_bytes!("../../../docs/serve-v2.schema.json");
const V2_SHA256: &str = "5b5486c5925a272c26d3c06123952af5817d7d2583fc3e52808e2f005280a325";

#[test]
fn v1_is_immutable() {
    assert_eq!(format!("{:x}", Sha256::digest(SCHEMA)), V1_SHA256);
}

#[test]
fn placement_v2_is_immutable() {
    assert_eq!(format!("{:x}", Sha256::digest(V2_SCHEMA)), V2_SHA256);
}

#[test]
fn framing_matches_golden_headers() -> serde_json::Result<()> {
    let v1 = b"MFRT\x01\x06\x02\x00\x78\x56\x34\x12\x00\x00\x00\x80\xff\x00\x00\x00\x00\x00\x00\x01\x02\x01\x00\x00";
    let v2 = b"MFRT\x02\x06\x02\x00\x78\x56\x34\x12\x00\x00\x00\x80\xff\x00\x00\x00\x00\x00\x00\x01\x02\x01\x00\x00";
    golden_header(SCHEMA, 1, v1)?;
    golden_header(V2_SCHEMA, 2, v2)
}

fn golden_header(bytes: &[u8], version: u8, golden: &[u8; 28]) -> serde_json::Result<()> {
    let schema: Value = serde_json::from_slice(bytes)?;
    assert_eq!(schema["properties"]["version"]["const"], version);
    let framing = &schema["x-framing"];
    assert_eq!(framing["byte_order"], "little");
    assert_eq!(framing["magic"], "MFRT");
    assert_eq!(framing["version"], version);
    assert_eq!(framing["header_bytes"], 28);
    assert_eq!(framing["max_payload_bytes"], 16_777_216);
    assert_eq!(
        framing["flags"],
        json!({"request": 0, "success": 1, "chunk": 2, "error": 5})
    );
    for (name, offset, width, field) in [
        ("magic", 0, 4, b"MFRT".as_slice()),
        ("version", 4, 1, &[version]),
        ("op", 5, 1, &[6]),
        ("flags", 6, 2, &2_u16.to_le_bytes()),
        ("request_id", 8, 8, &0x8000_0000_1234_5678_u64.to_le_bytes()),
        (
            "session_id",
            16,
            8,
            &0x0100_0000_0000_00ff_u64.to_le_bytes(),
        ),
        ("payload_len", 24, 4, &258_u32.to_le_bytes()),
    ] {
        assert_eq!(
            framing["fields"][name],
            json!({"offset":offset,"width":width})
        );
        assert_eq!(golden.get(offset..offset + width), Some(field));
    }
    Ok(())
}
