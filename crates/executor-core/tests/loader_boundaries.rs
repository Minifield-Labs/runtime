use std::{cell::Cell, fmt::Debug};

use minifield_backend_cpu::{CpuBackend, CpuBuffer, CpuCompletion};
use minifield_engine_api::{
    AssetProvider, ByteRange, CallbackAssetProvider, ExecutorError, MemoryAssetProvider,
    MemoryAssetRead, ResourceLimits,
};
use minifield_executor_core::{
    LoadRequest, LoaderLimits, LoaderPoll, LoaderStage, ParsedAsset, StorageDType, TypedWeights,
    WeightFormat, WeightLayout, WeightLoadTask, WeightPlan, WeightRequirement,
    detect_weight_format, loaders::safetensors::RangedWeightLoadTask, parse_safetensors_header,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn required<T, E: Debug>(result: Result<T, E>) -> T {
    result.unwrap_or_else(|error| panic!("synthetic test setup failed: {error:?}"))
}

fn limits(host_bytes: u64) -> LoaderLimits {
    LoaderLimits {
        max_asset_bytes: 4096,
        max_header_bytes: 1024,
        max_source_tensor_bytes: 4096,
        max_retained_host_bytes: host_bytes,
        max_tensor_name_bytes: 64,
        max_tensors: 8,
        max_rank: 4,
    }
}

fn asset(header: &str, payload: &[u8]) -> Vec<u8> {
    let mut bytes = required(u64::try_from(header.len())).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(payload);
    bytes
}

fn parse(header: &str, payload: &[u8]) -> minifield_engine_api::Result<ParsedAsset> {
    let asset_bytes = required(u64::try_from(8 + header.len() + payload.len()));
    parse_safetensors_header(
        header.as_bytes(),
        required(u64::try_from(header.len())),
        asset_bytes,
        limits(4096),
    )
}

struct TrackingProvider {
    inner: MemoryAssetProvider,
    calls: usize,
}

impl AssetProvider for TrackingProvider {
    type Read = MemoryAssetRead;

    fn read_range(&mut self, range: ByteRange) -> minifield_engine_api::Result<Self::Read> {
        self.calls += 1;
        self.inner.read_range(range)
    }
}

fn drive(
    task: &mut WeightLoadTask<MemoryAssetRead, CpuCompletion<()>, CpuBuffer>,
    provider: &mut TrackingProvider,
    backend: &mut CpuBackend,
) -> Result<TypedWeights<CpuBuffer>, minifield_executor_core::LoaderError> {
    for _ in 0..64 {
        if let LoaderPoll::Ready(result) = task.poll_step(provider, backend) {
            return result;
        }
    }
    panic!("synthetic loader exceeded its bounded step count")
}

#[test]
fn tensor_host_preflight_uses_uploaded_dtype_width_at_exact_boundaries() {
    let config = b"{}";
    for (dtype, shape, layout, uploaded_bytes) in [
        ("U8", "[1024]", WeightLayout::Identity, 1024_u64),
        ("U8", "[16,64]", WeightLayout::Nf4Codes, 1024),
        ("F32", "[256]", WeightLayout::Identity, 1024),
        ("BF16", "[512]", WeightLayout::Identity, 2048),
        ("F16", "[512]", WeightLayout::Identity, 2048),
    ] {
        let payload = if dtype == "U8" {
            (0_u8..=u8::MAX).cycle().take(1024).collect::<Vec<_>>()
        } else {
            vec![0; 1024]
        };
        let header = format!(
            "{{\"weight\":{{\"dtype\":\"{dtype}\",\"shape\":{shape},\"data_offsets\":[0,1024]}}}}"
        );
        let parsed = required(parse(&header, &payload));
        let bytes = asset(&header, &payload);
        let exact_host_bytes = required(u64::try_from(config.len())) + 1024 + uploaded_bytes;
        for host_bytes in [exact_host_bytes - 1, exact_host_bytes] {
            let mut provider = TrackingProvider {
                inner: MemoryAssetProvider::new(bytes.clone(), 4096),
                calls: 0,
            };
            let mut backend = CpuBackend::new(
                0x10ad,
                ResourceLimits {
                    max_allocation_bytes: 4096,
                    max_total_bytes: 4096,
                    max_pending_operations: 4,
                },
            );
            let tensor = &parsed.tensors[0];
            let mut task = required(WeightLoadTask::begin(LoadRequest {
                config_name: "format".to_owned(),
                config_bytes: config.to_vec(),
                expected_config_sha256: Sha256::digest(config).into(),
                declared_asset_bytes: required(u64::try_from(bytes.len())),
                expected_asset_sha256: Sha256::digest(&bytes).into(),
                plan: WeightPlan {
                    config_name: "format".to_owned(),
                    requirements: vec![WeightRequirement {
                        role: "weight".to_owned(),
                        tensor_name: "weight".to_owned(),
                        storage_dtype: tensor.storage_dtype,
                        source_shape: tensor.source_shape,
                        layout,
                        tied_to_role: None,
                    }],
                },
                limits: limits(host_bytes),
            }));
            let result = drive(&mut task, &mut provider, &mut backend);
            if host_bytes == exact_host_bytes {
                let weights = required(result);
                assert_eq!(provider.calls, 3, "{dtype}: prefix, header, and tensor");
                assert_eq!(weights.owned_uploaded_bytes(), uploaded_bytes);
                if dtype == "U8" {
                    assert_eq!(
                        required(weights.buffer_for_role("weight")).as_bytes(),
                        payload
                    );
                }
            } else {
                let Err(error) = result else {
                    panic!("one byte below the staging boundary must fail");
                };
                assert_eq!(error.stage, LoaderStage::TensorDecode, "{dtype}");
                assert!(matches!(error.cause, ExecutorError::ResourceLimit(_)));
                assert_eq!(provider.calls, 2, "{dtype}: reject before the tensor read");
                assert_eq!(backend.resource_report().total_owned_bytes(), Ok(0));
            }
            assert_eq!(task.resource_report().total_loader_bytes(), Ok(0));
        }
    }
}

#[test]
fn ranged_weight_promotes_native_eligible_matrix_across_short_windows() {
    let header = r#"{"matrix":{"dtype":"F16","shape":[1,5],"data_offsets":[0,10]}}"#;
    let payload: Vec<_> = [0x3c00_u16, 0xc000, 0x0001, 0x8000, 0x3800]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    let parsed = required(parse(header, &payload));
    let bytes = asset(header, &payload);
    let digest = Sha256::digest(&bytes).into();
    let tensor = &parsed.tensors[0];
    let request = LoadRequest {
        config_name: "format".into(),
        config_bytes: vec![],
        expected_config_sha256: Sha256::digest([]).into(),
        declared_asset_bytes: parsed.asset_bytes,
        expected_asset_sha256: digest,
        plan: WeightPlan {
            config_name: "format".into(),
            requirements: vec![WeightRequirement {
                role: "matrix".into(),
                tensor_name: tensor.name.clone(),
                storage_dtype: StorageDType::F16,
                source_shape: tensor.source_shape,
                layout: WeightLayout::Dense16,
                tied_to_role: None,
            }],
        },
        limits: limits(4096),
    };
    let mut provider = MemoryAssetProvider::new(bytes, 5);
    let mut backend = CpuBackend::new(
        7,
        ResourceLimits {
            max_allocation_bytes: 64,
            max_total_bytes: 64,
            max_pending_operations: 1,
        },
    );
    let mut task = required(RangedWeightLoadTask::begin(request, 5));
    let result = (0..64).find_map(|_| match task.poll_step(&mut provider, &mut backend) {
        LoaderPoll::Pending => None,
        LoaderPoll::Ready(result) => Some(result),
    });
    let Some(result) = result else {
        panic!("ranged load did not finish");
    };
    let weights = required(result);
    assert_eq!(weights.asset_sha256(), digest);
    assert_eq!(weights.tensors()[0].source_dtype, StorageDType::F16);
    assert_eq!(weights.tensors()[0].upload_dtype(), StorageDType::F32);
    assert_eq!(weights.owned_uploaded_bytes(), 20);
    assert_eq!(backend.resource_report().resident_weight_bytes, 20);
    let values = required(weights.buffer_for_role("matrix")).as_slice();
    let expected = [1.0_f32, -2.0, 2_f32.powi(-24), -0.0, 0.5];
    assert_eq!(values.len(), expected.len());
    for (actual, expected) in values.iter().zip(expected) {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
}

#[test]
fn ranged_weight_partial_load_never_publishes_after_interruption_or_changed_tail() {
    let header = r#"{
        "first":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},
        "second":{"dtype":"BF16","shape":[257],"data_offsets":[4,518]}
    }"#;
    let payload = [0; 518];
    let parsed = required(parse(header, &payload));
    let bytes = asset(header, &payload);
    let request = LoadRequest {
        config_name: "format".to_owned(),
        config_bytes: vec![],
        expected_config_sha256: Sha256::digest([]).into(),
        declared_asset_bytes: parsed.asset_bytes,
        expected_asset_sha256: Sha256::digest(&bytes).into(),
        plan: WeightPlan {
            config_name: "format".to_owned(),
            requirements: parsed
                .tensors
                .iter()
                .map(|tensor| WeightRequirement {
                    role: tensor.name.clone(),
                    tensor_name: tensor.name.clone(),
                    storage_dtype: tensor.storage_dtype,
                    source_shape: tensor.source_shape,
                    layout: WeightLayout::Identity,
                    tied_to_role: None,
                })
                .collect(),
        },
        limits: limits(4096),
    };
    let budget = ResourceLimits {
        max_allocation_bytes: 4096,
        max_total_bytes: 4096,
        max_pending_operations: 4,
    };
    let mut owner = CpuBackend::new(7, budget);
    let mut other = CpuBackend::new(7, budget);
    for failure in [
        LoaderStage::Cancelled,
        LoaderStage::Backend,
        LoaderStage::Identity,
    ] {
        let consumed = Cell::new(0);
        let mut provider = CallbackAssetProvider::new(parsed.asset_bytes, 256, |range, out| {
            let end = range.end()?;
            assert_eq!(range.offset, consumed.replace(end));
            let start = required(usize::try_from(range.offset));
            out.copy_from_slice(&bytes[start..required(usize::try_from(end))]);
            if end == parsed.asset_bytes && failure == LoaderStage::Identity {
                // Change the last BF16 to another finite value, so only the digest detects it.
                out[out.len() - 1] = 0x3f;
            }
            Ok(())
        });
        let mut task = required(RangedWeightLoadTask::begin(request.clone(), 256));
        for _ in 0..64 {
            assert!(matches!(
                task.poll_step(&mut provider, &mut owner),
                LoaderPoll::Pending
            ));
            if consumed.get() > parsed.payload_start + 4
                && owner.resource_report().resident_weight_bytes > 4
            {
                break;
            }
        }
        assert!(consumed.get() > parsed.payload_start + 4 && consumed.get() < parsed.asset_bytes);
        assert!(owner.resource_report().resident_weight_bytes > 4);
        if failure == LoaderStage::Cancelled {
            required(task.cancel());
        } else {
            let backend = if failure == LoaderStage::Backend {
                &mut other
            } else {
                &mut owner
            };
            let result = (0..64).find_map(|_| match task.poll_step(&mut provider, backend) {
                LoaderPoll::Pending => None,
                LoaderPoll::Ready(result) => Some(result),
            });
            let Some(Err(error)) = result else {
                panic!("interrupted load must terminate without publishing");
            };
            assert_eq!(error.stage, failure);
            if failure == LoaderStage::Backend {
                assert_eq!(error.cause, ExecutorError::WrongBackend);
            } else {
                assert_eq!(consumed.get(), parsed.asset_bytes);
            }
        }
        assert_eq!(owner.resource_report().total_owned_bytes(), Ok(0));
        assert_eq!(other.resource_report().total_owned_bytes(), Ok(0));
    }
}

#[test]
fn empty_tensor_at_shared_range_start_is_independent_of_header_order() {
    let empty = r#""empty":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}"#;
    let nonempty = r#""weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}"#;
    for header in [
        format!("{{{empty},{nonempty}}}"),
        format!("{{{nonempty},{empty}}}"),
    ] {
        let parsed = required(parse(&header, &[0; 4]));
        assert_eq!(parsed.tensors.len(), 2);
        assert_eq!(parsed.asset_bytes - parsed.payload_start, 4);
    }
}

#[test]
fn nonempty_overlapping_ranges_still_reject_in_both_header_orders() {
    let first = r#""first":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}"#;
    let second = r#""second":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}"#;
    for header in [
        format!("{{{first},{second}}}"),
        format!("{{{second},{first}}}"),
    ] {
        assert!(matches!(
            parse(&header, &[0; 4]),
            Err(ExecutorError::InvalidLayout(_))
        ));
    }
}

fn format_asset(format: &Value) -> Vec<u8> {
    asset(
        &required(serde_json::to_string(
            &json!({"__metadata__": {"format": format}}),
        )),
        &[],
    )
}

#[test]
fn known_weight_formats_and_absent_dense_marker_remain_supported() {
    for header in ["{}", r#"{"__metadata__":{}}"#] {
        assert_eq!(
            detect_weight_format(&asset(header, &[])),
            Ok(WeightFormat::Dense)
        );
    }
    for (marker, format) in [
        ("pt", WeightFormat::Dense),
        ("minifield.ternary.v1", WeightFormat::TernaryV1),
        ("minifield.nf4.v1", WeightFormat::Nf4V1),
        ("minifield.int8.v1", WeightFormat::Int8V1),
        ("minifield.mixed.v1", WeightFormat::MixedV1),
    ] {
        assert_eq!(
            detect_weight_format(&format_asset(&json!(marker))),
            Ok(format)
        );
    }
}

#[test]
fn explicit_unknown_weight_encodings_and_versions_reject() {
    for marker in [
        "unknown",
        "minifield.ternary.v2",
        "minifield.nf4.v2",
        "minifield.mixed.v2",
    ] {
        assert!(matches!(
            detect_weight_format(&format_asset(&json!(marker))),
            Err(ExecutorError::Unsupported(_))
        ));
    }
    for marker in [
        Value::Null,
        json!(false),
        json!(1),
        json!([]),
        json!({"encoding":"ternary","version":2}),
    ] {
        assert!(matches!(
            detect_weight_format(&format_asset(&marker)),
            Err(ExecutorError::InvalidArgument(_))
        ));
    }
    for metadata in [Value::Null, json!("minifield.ternary.v2"), json!([])] {
        let header = required(serde_json::to_string(&json!({"__metadata__": metadata})));
        assert!(matches!(
            detect_weight_format(&asset(&header, &[])),
            Err(ExecutorError::InvalidArgument(_))
        ));
    }
}

#[test]
fn mixed_storage_requires_unique_known_string_declarations() {
    for malformed in [
        json!({"weight":"nf4-v1"}),
        json!(r#"{"weight":"nf4-v1","weight":"ternary-v1"}"#),
        json!(r#"{"weight":1}"#),
        json!(r#"{"weight":"unknown"}"#),
        json!("not an object"),
    ] {
        let metadata =
            json!({"__metadata__":{"format":"minifield.mixed.v1","tensor_quantization":malformed}});
        assert!(
            minifield_executor_core::parse_tensor_quantization(&asset(&metadata.to_string(), &[]))
                .is_err()
        );
    }
}

#[test]
fn reserved_ternary_lanes_are_not_reserved_nf4_values() {
    for (layout, width, value) in [
        (WeightLayout::TernaryCodes, 32_usize, 3_u8),
        (WeightLayout::TernaryCodes, 32, 12),
        (WeightLayout::TernaryCodes, 32, 48),
        (WeightLayout::TernaryCodes, 32, 192),
        (WeightLayout::Nf4Codes, 64, 255),
        (WeightLayout::Nf4Codes, 64, 128),
    ] {
        let header =
            json!({"codes":{"dtype":"U8","shape":[1,width],"data_offsets":[0,width]}}).to_string();
        let bytes = asset(&header, &vec![value; width]);
        let parsed = required(parse(&header, &vec![value; width]));
        let tensor = &parsed.tensors[0];
        let mut task = required(WeightLoadTask::begin(LoadRequest {
            config_name: "format".to_owned(),
            config_bytes: vec![],
            expected_config_sha256: Sha256::digest([]).into(),
            declared_asset_bytes: parsed.asset_bytes,
            expected_asset_sha256: Sha256::digest(&bytes).into(),
            plan: WeightPlan {
                config_name: "format".to_owned(),
                requirements: vec![WeightRequirement {
                    role: "codes".to_owned(),
                    tensor_name: "codes".to_owned(),
                    storage_dtype: tensor.storage_dtype,
                    source_shape: tensor.source_shape,
                    layout,
                    tied_to_role: None,
                }],
            },
            limits: limits(4096),
        }));
        let mut provider = TrackingProvider {
            inner: MemoryAssetProvider::new(bytes, 4096),
            calls: 0,
        };
        let mut backend = CpuBackend::new(
            7,
            ResourceLimits {
                max_allocation_bytes: 4096,
                max_total_bytes: 4096,
                max_pending_operations: 4,
            },
        );
        let result = drive(&mut task, &mut provider, &mut backend);
        if layout == WeightLayout::Nf4Codes {
            assert_eq!(
                required(required(result).buffer_for_role("codes")).as_bytes(),
                vec![value; width]
            );
        } else {
            assert!(matches!(result, Err(error) if error.stage == LoaderStage::TensorDecode));
        }
        assert_eq!(backend.resource_report().resident_weight_bytes, 0);
    }
}
