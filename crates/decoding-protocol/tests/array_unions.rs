use minifield_decoding_protocol::{
    PublicEvent, RawJson, RawJsonLimits, SchemaLimits, SegmentTokenizer, TeacherTraceBuilder,
    TeacherTraceInput, TokenId, TokenPolicy, TraceOwnership, normalize_schema, parse_json_document,
};
use serde_json::Value;
use std::error::Error;

fn raw(value: &Value) -> Result<RawJson, Box<dyn Error>> {
    Ok(parse_json_document(
        &serde_json::to_vec(value)?,
        RawJsonLimits::default(),
    )?)
}

struct ByteTokenizer;
impl SegmentTokenizer for ByteTokenizer {
    type Error = std::convert::Infallible;

    fn encode_without_special_tokens(&self, segment: &str) -> Result<Vec<TokenId>, Self::Error> {
        Ok(segment.bytes().map(|byte| u32::from(byte) + 1000).collect())
    }
}

#[test]
fn wholly_dynamic_array_is_one_learned_value_not_structural_array() -> Result<(), Box<dyn Error>> {
    let schema = raw(&serde_json::json!({
        "type": "object",
        "properties": {"value": {"allOf": [{}, {"title": "dynamic"}]}},
        "required": ["value"],
        "additionalProperties": false,
    }))?;
    let target = raw(&serde_json::json!({"value": [1, 2]}))?;
    let plan = normalize_schema("dynamic_array", schema, SchemaLimits::default())?;
    let policy = TokenPolicy::draft5()?;
    let trace = TeacherTraceBuilder::new(&ByteTokenizer, &policy).build(
        &TeacherTraceInput {
            public_events: &[PublicEvent::User {
                content: "x".to_owned(),
            }],
            selected_route: "dynamic_array",
            schema_plan: &plan,
        },
        &target,
    )?;
    assert!(trace.probes.is_empty());
    let append = trace
        .main
        .appends
        .iter()
        .find(|append| append.source.as_deref() == Some(b"[1,2]".as_slice()))
        .ok_or("dynamic array append missing")?;
    assert_eq!(append.ownership, TraceOwnership::Learned);
    Ok(())
}
