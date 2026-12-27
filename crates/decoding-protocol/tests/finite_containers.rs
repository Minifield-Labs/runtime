use minifield_decoding_protocol::{
    RawJson, RawJsonLimits, SchemaLimits, SegmentTokenizer, TeacherTraceBuilder, TeacherTraceInput,
    TokenId, TokenPolicy, normalize_schema, parse_json_document, plan_teacher,
};
use serde_json::Value;
use std::error::Error;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

struct ByteTokenizer;

impl SegmentTokenizer for ByteTokenizer {
    type Error = std::convert::Infallible;

    fn encode_without_special_tokens(&self, source: &str) -> Result<Vec<TokenId>, Self::Error> {
        Ok(source.bytes().map(|byte| u32::from(byte) + 1000).collect())
    }
}

fn raw(value: &Value) -> TestResult<RawJson> {
    Ok(parse_json_document(
        &serde_json::to_vec(value)?,
        RawJsonLimits::default(),
    )?)
}

#[test]
fn finite_containers_do_not_bypass_original_instance_validation() -> TestResult {
    let cases = [
        (
            "constant_does_not_bypass_original_item_constraint",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "value": {
                        "type": "array",
                        "const": ["x", 2],
                        "items": {"type": "integer"}
                    }
                },
                "required": ["value"],
                "additionalProperties": false
            }),
            serde_json::json!({"value": ["x", 2]}),
        ),
        (
            "enum_does_not_bypass_original_object_assertion",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "value": {
                        "type": "object",
                        "properties": {
                            "x": {"oneOf": [{"type": "string"}, {"type": "integer"}]}
                        },
                        "required": ["x"],
                        "additionalProperties": false,
                        "enum": [{"x": "a"}, {"x": 2}],
                        "allOf": [{"properties": {"x": {"type": "integer"}}}]
                    }
                },
                "required": ["value"],
                "additionalProperties": false
            }),
            serde_json::json!({"value": {"x": "a"}}),
        ),
    ];
    for (name, schema, arguments) in cases {
        let plan = normalize_schema(name, raw(&schema)?, SchemaLimits::default())?;
        assert!(plan_teacher(&plan, &raw(&arguments)?).is_err(), "{name}");
    }
    Ok(())
}

#[test]
fn selected_same_node_finite_branch_keeps_its_union_before_fixed_value() -> TestResult {
    let schema = raw(&serde_json::json!({
        "type": "object",
        "properties": {
            "value": {
                "oneOf": [
                    {"type": "array", "const": ["x", 2], "items": {"oneOf": [{"type": "string"}, {"type": "integer"}]}},
                    {"type": "null"}
                ]
            }
        },
        "required": ["value"],
        "additionalProperties": false,
    }))?;
    let arguments = raw(&serde_json::json!({"value": ["x", 2]}))?;
    let plan = normalize_schema("selected_finite", schema, SchemaLimits::default())?;
    let teacher = plan_teacher(&plan, &arguments)?;
    assert_eq!(teacher.unions.len(), 1);
    assert_eq!(teacher.unions[0].argument_path, "/value");
    let policy = TokenPolicy::draft5()?;
    let trace = TeacherTraceBuilder::new(&ByteTokenizer, &policy).build(
        &TeacherTraceInput {
            public_events: &[],
            selected_route: "selected_finite",
            schema_plan: &plan,
        },
        &arguments,
    )?;
    assert_eq!(trace.probes.len(), 1);
    assert_eq!(trace.probes[0].operation.wire(), "union");
    assert!(trace.finite_choices.is_empty());
    let main_learned = trace
        .main
        .appends
        .iter()
        .map(|append| append.prediction_positions.len())
        .sum::<usize>();
    let selected_probe_learned = trace.probes[0].candidates[0].prediction_positions.len();
    assert_eq!(main_learned, 0);
    assert_eq!(trace.learned_token_count, selected_probe_learned);
    Ok(())
}
