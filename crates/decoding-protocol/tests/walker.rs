use minifield_decoding_protocol::{
    ProtocolError, PublicEvent, RawJsonLimits, SchemaLimits, SegmentTokenizer, TeacherLexicalValue,
    TeacherTraceBuilder, TeacherTraceInput, TokenByteMap, TokenId, TokenPolicy, TraceOwnership,
    parse_json_document,
};
use std::{convert::Infallible, error::Error};

struct ByteTokenizer;
impl SegmentTokenizer for ByteTokenizer {
    type Error = Infallible;

    fn encode_without_special_tokens(&self, segment: &str) -> Result<Vec<TokenId>, Self::Error> {
        Ok(segment
            .as_bytes()
            .iter()
            .map(|byte| u32::from(*byte) + 1000)
            .collect())
    }
}

#[test]
fn wholly_open_objects_are_one_learned_span_even_when_explicitly_typed_or_empty()
-> Result<(), Box<dyn Error>> {
    let policy = TokenPolicy::draft5()?;
    let events = [PublicEvent::User {
        content: "dynamic object".to_owned(),
    }];
    for (name, schema, argument) in [
        (
            "typed",
            br#"{"type":"object"}"#.as_slice(),
            br#"{"x":1}"#.as_slice(),
        ),
        (
            "explicit-empty-nonempty",
            br#"{"type":"object","properties":{},"additionalProperties":true}"#.as_slice(),
            br#"{"x":1}"#.as_slice(),
        ),
        (
            "explicit-empty-empty",
            br#"{"type":"object","properties":{},"additionalProperties":true}"#.as_slice(),
            b"{}".as_slice(),
        ),
    ] {
        let plan = minifield_decoding_protocol::normalize_schema_document(
            name,
            schema,
            SchemaLimits::default(),
        )?;
        let arguments = parse_json_document(argument, RawJsonLimits::default())?;
        let trace = TeacherTraceBuilder::new(&ByteTokenizer, &policy).build(
            &TeacherTraceInput {
                public_events: &events,
                selected_route: "dynamic",
                schema_plan: &plan,
            },
            &arguments,
        )?;
        let envelope_close = trace.main.appends.last().ok_or("missing envelope close")?;
        assert_eq!(envelope_close.source.as_deref(), Some(b"}".as_slice()));
        let tail = &trace.main.appends[trace.main.appends.len() - 2];
        assert_eq!(tail.special_id, Some(policy.framing_ids().value_end));
        assert_eq!(tail.ownership, TraceOwnership::Learned);
        let dynamic = &trace.main.appends[trace.main.appends.len() - 3];
        assert_eq!(dynamic.ownership, TraceOwnership::Learned, "{name}");
        assert_eq!(dynamic.source.as_deref(), Some(argument), "{name}");
        assert!(trace.probes.is_empty(), "{name}");
        assert_eq!(trace.finite_choices.len(), 0, "{name}");
    }

    Ok(())
}

#[test]
fn resolved_unconstrained_additional_properties_reference_is_a_dynamic_object()
-> Result<(), Box<dyn Error>> {
    let policy = TokenPolicy::draft5()?;
    let schema = br##"{
        "$defs":{
            "JsonValue":{},
            "JsonObject":{"type":"object","additionalProperties":{"$ref":"#/$defs/JsonValue"}}
        },
        "$ref":"#/$defs/JsonObject"
    }"##;
    let events = [PublicEvent::User {
        content: "dynamic ref".to_owned(),
    }];
    for argument in [b"{}".as_slice(), br#"{"a":[1,null],"z":"v"}"#.as_slice()] {
        let plan = minifield_decoding_protocol::normalize_schema_document(
            "json-object-ref",
            schema,
            SchemaLimits::default(),
        )?;
        let arguments = parse_json_document(argument, RawJsonLimits::default())?;
        let trace = TeacherTraceBuilder::new(&ByteTokenizer, &policy).build(
            &TeacherTraceInput {
                public_events: &events,
                selected_route: "dynamic-ref",
                schema_plan: &plan,
            },
            &arguments,
        )?;
        let envelope_close = trace.main.appends.last().ok_or("missing envelope close")?;
        assert_eq!(envelope_close.source.as_deref(), Some(b"}".as_slice()));
        let dynamic = &trace.main.appends[trace.main.appends.len() - 3];
        assert_eq!(dynamic.ownership, TraceOwnership::Learned);
        assert_eq!(dynamic.source.as_deref(), Some(argument));
        assert_eq!(trace.probes.len(), 0);
    }
    Ok(())
}

#[test]
fn committed_lexical_ids_must_decode_to_source_and_retain_alternate_valid_segmentation()
-> Result<(), Box<dyn Error>> {
    let policy = TokenPolicy::draft5()?;
    let tokenizer = ByteTokenizer;
    let token_bytes = TokenByteMap::new(
        vec![
            (1001, "1.".to_owned()),
            (1002, "0e+0".to_owned()),
            (1101, "1.0e".to_owned()),
            (1102, "+0".to_owned()),
            (1300, "wrong".to_owned()),
        ],
        Vec::<(TokenId, String)>::new(),
    )?;
    let plan = minifield_decoding_protocol::normalize_schema_document(
        "lexical",
        br#"{"type":"object","properties":{"x":{"type":"number"}},"required":["x"],"additionalProperties":false}"#,
        SchemaLimits::default(),
    )?;
    let arguments = parse_json_document(br#"{"x":1}"#, RawJsonLimits::default())?;
    let events = [PublicEvent::User {
        content: "lexical".to_owned(),
    }];
    let input = TeacherTraceInput {
        public_events: &events,
        selected_route: "lexical",
        schema_plan: &plan,
    };
    let alternate = TeacherLexicalValue {
        path: "/x".to_owned(),
        source: b"1.0e+0".to_vec(),
        token_ids: vec![1101, 1102],
    };
    let missing_map = TeacherTraceBuilder::new(&tokenizer, &policy).build_with_lexical(
        &input,
        &arguments,
        std::slice::from_ref(&alternate),
    );
    assert!(
        matches!(missing_map, Err(ProtocolError::Schema(_))),
        "lexical IDs without an inverse byte map must reject"
    );
    let trace = TeacherTraceBuilder::with_token_bytes(&tokenizer, &policy, &token_bytes)
        .build_with_lexical(&input, &arguments, &[alternate])?;
    let append = trace
        .main
        .appends
        .iter()
        .find(|append| append.label == "value")
        .ok_or("missing committed lexical append")?;
    assert_eq!(append.source.as_deref(), Some(b"1.0e+0".as_slice()));
    assert_eq!(append.token_ids, vec![1101, 1102]);
    assert_eq!(token_bytes.token_stream_bytes(&[1001, 1002])?, b"1.0e+0");
    assert_eq!(token_bytes.token_stream_bytes(&[1101, 1102])?, b"1.0e+0");

    let bad = |token_ids| {
        TeacherTraceBuilder::with_token_bytes(&tokenizer, &policy, &token_bytes).build_with_lexical(
            &input,
            &arguments,
            &[TeacherLexicalValue {
                path: "/x".to_owned(),
                source: b"1.0e+0".to_vec(),
                token_ids,
            }],
        )
    };
    assert!(matches!(
        bad(vec![1001, 1300]),
        Err(ProtocolError::Schema(_))
    ));
    assert!(matches!(bad(Vec::new()), Err(ProtocolError::Schema(_))));
    assert!(matches!(
        bad(vec![1999]),
        Err(ProtocolError::UnknownToken(1999))
    ));
    Ok(())
}

#[test]
fn committed_lexical_byte_checks_reject_oversized_sources_and_pieces_before_parsing()
-> Result<(), Box<dyn Error>> {
    let policy = TokenPolicy::draft5()?;
    let tokenizer = ByteTokenizer;
    let plan = minifield_decoding_protocol::normalize_schema_document(
        "lexical-bounds",
        br#"{"type":"object","properties":{"x":{"type":"number"}},"required":["x"],"additionalProperties":false}"#,
        SchemaLimits::default(),
    )?;
    let arguments = parse_json_document(br#"{"x":1}"#, RawJsonLimits::default())?;
    let events = [PublicEvent::User {
        content: "lexical bounds".to_owned(),
    }];
    let input = TeacherTraceInput {
        public_events: &events,
        selected_route: "lexical-bounds",
        schema_plan: &plan,
    };
    let runtime_limit = RawJsonLimits::draft5_value().max_bytes;
    let empty_map = TokenByteMap::default();
    let oversized_source = TeacherLexicalValue {
        path: "/x".to_owned(),
        source: vec![b'0'; runtime_limit + 1],
        token_ids: vec![2001],
    };
    let source = TeacherTraceBuilder::with_token_bytes(&tokenizer, &policy, &empty_map)
        .build_with_lexical(&input, &arguments, &[oversized_source]);
    assert!(
        matches!(source, Err(ProtocolError::InputLimit(_))),
        "over-limit lexical source must reject before unknown token lookup"
    );

    let oversized_piece_map = TokenByteMap::new(
        Vec::<(TokenId, String)>::new(),
        vec![(2001, "0".repeat(runtime_limit + 1))],
    )?;
    let oversized_piece = TeacherLexicalValue {
        path: "/x".to_owned(),
        source: vec![b'0'; runtime_limit],
        token_ids: vec![2001],
    };
    let piece = TeacherTraceBuilder::with_token_bytes(&tokenizer, &policy, &oversized_piece_map)
        .build_with_lexical(&input, &arguments, &[oversized_piece]);
    assert!(
        matches!(piece, Err(ProtocolError::Schema(_))),
        "oversized token piece must reject before source slicing or parsing"
    );
    Ok(())
}
