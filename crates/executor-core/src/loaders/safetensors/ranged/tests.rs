use minifield_backend_cpu::{CpuBackend, CpuBuffer};
use minifield_engine_api::{MemoryAssetProvider, ResourceLimits};
use sha2::{Digest, Sha256};

use super::RangedWeightLoadTask;
use crate::loaders::{
    LoadRequest, LoaderError, LoaderLimits, LoaderPoll, LoaderStage, TypedWeights, WeightLayout,
    WeightPlan, WeightRequirement, parse_safetensors_header,
};

fn fixture() -> minifield_engine_api::Result<(LoadRequest, Vec<u8>, Vec<u8>)> {
    let header = br#"{"__metadata__":{"format":"minifield.ternary.v1"},
        "conv":{"dtype":"BF16","shape":[2,1,3],"data_offsets":[170,182]},
        "w.scales":{"dtype":"F16","shape":[5,1],"data_offsets":[0,10]},
        "w.codes":{"dtype":"U8","shape":[5,32],"data_offsets":[10,170]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    for bits in [0x3c00_u16, 0x4000, 0x4200, 0x4400, 0x4500] {
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    let codes: Vec<_> = [0x24, 0x49, 0x92].into_iter().cycle().take(160).collect();
    bytes.extend_from_slice(&codes);
    for bits in [0x3f80_u16, 0xc000, 0x4040, 0xc080, 0x40a0, 0xc0c0] {
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    let limits = LoaderLimits {
        max_asset_bytes: bytes.len() as u64,
        max_source_tensor_bytes: 160,
        max_header_bytes: header.len() as u64,
        max_retained_host_bytes: header.len() as u64 + 48,
        max_tensor_name_bytes: 32,
        max_tensors: 3,
        max_rank: 3,
    };
    let parsed = parse_safetensors_header(header, header.len() as u64, bytes.len() as u64, limits)?;
    let requirements = parsed
        .tensors
        .into_iter()
        .map(|tensor| WeightRequirement {
            layout: match tensor.name.as_str() {
                "conv" => WeightLayout::ConvHiddenSingletonWidth,
                "w.codes" => WeightLayout::TernaryCodes,
                _ => WeightLayout::Identity,
            },
            role: tensor.name.clone(),
            tensor_name: tensor.name,
            storage_dtype: tensor.storage_dtype,
            source_shape: tensor.source_shape,
            tied_to_role: None,
        })
        .collect();
    let request = LoadRequest {
        config_name: "config".into(),
        config_bytes: b"{}".to_vec(),
        expected_config_sha256: Sha256::digest(b"{}").into(),
        declared_asset_bytes: bytes.len() as u64,
        expected_asset_sha256: Sha256::digest(&bytes).into(),
        plan: WeightPlan {
            config_name: "config".into(),
            requirements,
        },
        limits,
    };
    Ok((request, bytes, codes))
}

fn backend() -> CpuBackend {
    CpuBackend::new(
        1,
        ResourceLimits {
            max_allocation_bytes: 160,
            // CPU bounds every tensor by the number of F32 elements that fit.
            max_total_bytes: 160 * 4,
            max_pending_operations: 1,
        },
    )
}

fn load(
    backend: &mut CpuBackend,
    request: LoadRequest,
    bytes: Vec<u8>,
) -> Result<TypedWeights<CpuBuffer>, LoaderError> {
    let mut provider = MemoryAssetProvider::new(bytes, 9);
    let mut task = RangedWeightLoadTask::begin(request, 9)?;
    for _ in 0..256 {
        if let LoaderPoll::Ready(result) = task.poll_step(&mut provider, backend) {
            return result;
        }
    }
    panic!("ranged upload did not finish");
}

#[test]
fn ranged_weight_split_header_codes_scales_and_singleton() -> Result<(), Box<dyn std::error::Error>>
{
    let (request, bytes, codes) = fixture()?;
    let mut backend = backend();
    let weights = load(&mut backend, request, bytes)?;
    assert_eq!(weights.owned_uploaded_bytes(), 204);
    assert_eq!(weights.buffer_for_role("w.codes")?.as_bytes(), codes);
    assert_eq!(
        weights.buffer_for_role("w.scales")?.as_slice(),
        &[1., 2., 3., 4., 5.]
    );
    assert_eq!(
        weights.buffer_for_role("conv")?.as_slice(),
        &[1., -2., 3., -4., 5., -6.]
    );
    drop(weights);
    assert_eq!(backend.resource_report().total_owned_bytes()?, 0);
    Ok(())
}

#[test]
fn ranged_weight_rejects_invalid_final_scale_and_code_lane() -> minifield_engine_api::Result<()> {
    let mut backend = backend();
    for (index, value) in [(9, 0x7c), (169, 0xc0)] {
        let (mut request, mut bytes, _) = fixture()?;
        let payload = bytes.len() - 182;
        bytes[payload + index] = value;
        request.expected_asset_sha256 = Sha256::digest(&bytes).into();
        let Err(error) = load(&mut backend, request, bytes) else {
            panic!("invalid packed payload was published");
        };
        assert_eq!(error.stage, LoaderStage::TensorDecode);
        assert_eq!(backend.resource_report().total_owned_bytes()?, 0);
    }
    Ok(())
}
