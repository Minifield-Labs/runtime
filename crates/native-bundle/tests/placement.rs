#![cfg(unix)]

#[path = "placement/gguf.rs"]
mod gguf;

use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{
    CompletionPoll, ExecutorError, InferenceCompletion, InferenceOps, ResourceLimits,
};
use minifield_executor_core::session::{PlacementPolicy, ResidentModel, StageBudget};
use minifield_native_bundle::{OpenError, PairAssets};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{cell::RefCell, error::Error, fs, path::PathBuf, rc::Rc};

const CONFIG: &[u8] = br#"{
    "hidden_size":2,"intermediate_size":2,"block_auto_adjust_ff_dim":false,
    "num_hidden_layers":2,"layer_types":["conv","conv"],"conv_width":2,
    "vocab_size":2,"tie_word_embeddings":false,"dtype":"float32","norm_eps":0.00001
}"#;

fn asset(tied: bool) -> Vec<u8> {
    let mut header = json!({});
    let mut size = 0;
    roles(tied, |role, shape| {
        let start = size;
        size += 4 * shape.iter().product::<usize>();
        header[format!("{role}.weight")] = json!({
            "dtype":"F32", "shape":shape, "data_offsets":[start,size]
        });
    });
    let header = header.to_string();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.as_bytes());
    bytes.resize(bytes.len() + size, 0);
    bytes
}

fn roles(tied: bool, mut add: impl FnMut(&str, &[usize])) {
    add("model.embed_tokens", &[2, 2]);
    if !tied {
        add("lm_head", &[2, 2]);
    }
    add("model.embedding_norm", &[2]);
    for layer in 0..2 {
        let mut put = |role, shape: &[usize]| add(&format!("model.layers.{layer}.{role}"), shape);
        put("operator_norm", &[2]);
        put("ffn_norm", &[2]);
        put("conv.in_proj", &[6, 2]);
        put("conv.conv", &[2, 1, 2]);
        put("conv.out_proj", &[2, 2]);
        for matrix in 1..=3 {
            add(
                &format!("model.layers.{layer}.feed_forward.w{matrix}"),
                &[2, 2],
            );
        }
    }
}

struct Bundle {
    dir: PathBuf,
    lanes: [Rc<RefCell<CpuBackend>>; 2],
}

const LIMITS: ResourceLimits = ResourceLimits {
    max_allocation_bytes: 32 << 20,
    max_total_bytes: 64 << 20,
    max_pending_operations: 4096,
};

const POLICY: PlacementPolicy = PlacementPolicy {
    budgets: [StageBudget::new(LIMITS); 2],
    max_context_tokens: 8,
    max_step_rows: 2,
    cut: None,
};

impl Bundle {
    fn empty(case: &str) -> std::io::Result<Self> {
        let dir = std::env::temp_dir().join(format!("pair-{case}-{}", std::process::id()));
        fs::create_dir(&dir)?;
        Ok(Self {
            dir,
            lanes: [1, 2].map(|id| Rc::new(RefCell::new(CpuBackend::new(id, LIMITS)))),
        })
    }

    fn new(case: &str, bytes: &[u8]) -> std::io::Result<Self> {
        let bundle = Self::empty(case)?;
        fs::write(bundle.dir.join("config.json"), CONFIG)?;
        fs::write(bundle.dir.join("model.safetensors"), bytes)?;
        Ok(bundle)
    }

    fn load(&self, cap: u64) -> Result<PairAssets<CpuBackend>, OpenError> {
        PairAssets::new(self.lanes.clone(), &self.dir, POLICY, Some(cap))
    }

    fn resident(&self) -> [u64; 2] {
        self.lanes
            .each_ref()
            .map(|lane| lane.borrow().resource_report().resident_weight_bytes)
    }
}

impl Drop for Bundle {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn finish(task: &mut PairAssets<CpuBackend>) -> Result<ResidentModel<CpuBackend>, ExecutorError> {
    for _ in 0..1024 {
        if let CompletionPoll::Ready(result) = task.poll_step() {
            return result;
        }
    }
    panic!("paired load stalled")
}

#[test]
fn bounded_prehash_rejects_bad_extent_before_upload() -> Result<(), Box<dyn Error>> {
    let window = 4_u64 << 20;
    let bundle = Bundle::new("extent", &window.to_le_bytes())?;
    let file = fs::File::options()
        .write(true)
        .open(bundle.dir.join("model.safetensors"))?;
    file.set_len(window + 7)?;
    assert!(matches!(
        bundle.load(window + 6),
        Err(OpenError::Invalid(ExecutorError::ResourceLimit(_)))
    ));
    let mut config = CONFIG.to_vec();
    config.resize(usize::try_from(window)? + 1, b' ');
    fs::write(bundle.dir.join("config.json"), config)?;
    let mut task = bundle.load(window + 7)?;
    assert_eq!(task.source_progress(), 0);
    for progress in [window, window + 1] {
        assert!(matches!(task.poll_step(), CompletionPoll::Pending));
        assert!(task.host_ready());
        assert_eq!(task.source_progress(), progress);
        assert_eq!(task.source_peak_bytes(), 0);
    }
    for _ in 0..2 {
        assert!(matches!(task.poll_step(), CompletionPoll::Pending));
        assert!(task.host_ready());
        if task.source_peak_bytes() != 0 {
            break;
        }
    }
    assert_eq!(task.source_peak_bytes(), window);
    assert_eq!(task.source_progress(), 2 * window + 1);
    assert!(matches!(
        finish(&mut task),
        Err(ExecutorError::OutOfBounds(_))
    ));
    assert_eq!(bundle.resident(), [0, 0]);
    Ok(())
}

#[test]
fn tied_table_uses_one_physical_source_and_charges_both_devices() -> Result<(), Box<dyn Error>> {
    let bytes = asset(true);
    let bundle = Bundle::new("tied", &bytes)?;
    let mut config: serde_json::Value = serde_json::from_slice(CONFIG)?;
    config["tie_word_embeddings"] = true.into();
    let config = serde_json::to_vec(&config)?;
    fs::write(bundle.dir.join("config.json"), &config)?;
    let cap = bytes.len() as u64;
    let mut task = bundle.load(cap)?;
    let model = finish(&mut task)?;
    // One identity pass and one payload pass, independent of the number of destinations.
    assert_eq!(task.source_progress(), config.len() as u64 + 2 * cap);
    assert_eq!(
        model.weights_hash(),
        <[u8; 32]>::from(Sha256::digest(&bytes))
    );
    // 36 scalars per layer, a 4-scalar table per device, plus 2 terminal norm values.
    assert_eq!(bundle.resident(), [40 * 4, 42 * 4]);
    drop(model);
    assert_eq!(bundle.resident(), [0, 0]);
    Ok(())
}

#[test]
fn late_replacement_rolls_back_both_stages_before_retry() -> Result<(), Box<dyn Error>> {
    let bytes = asset(false);
    let bundle = Bundle::new("replace", &bytes)?;
    let cap = bytes.len() as u64;
    let mut task = bundle.load(cap)?;
    for _ in 0..1024 {
        assert!(matches!(task.poll_step(), CompletionPoll::Pending));
        if bundle.resident().iter().all(|&size| size > 0) {
            break;
        }
    }
    assert!(bundle.resident().iter().all(|&size| size > 0));
    assert!(!task.waiting_for_stage());
    let mut waiter = bundle.load(cap)?;
    for _ in 0..32 {
        assert!(matches!(waiter.poll_step(), CompletionPoll::Pending));
        if waiter.waiting_for_stage() {
            break;
        }
    }
    assert!(waiter.waiting_for_stage());
    assert!(!waiter.host_ready());
    let stalled = waiter.source_progress();
    assert!(stalled > CONFIG.len() as u64 + cap);
    assert!(matches!(waiter.poll_step(), CompletionPoll::Pending));
    assert!(waiter.waiting_for_stage());
    assert_eq!(waiter.source_progress(), stalled);
    waiter.cancel()?;
    assert_eq!(waiter.source_progress(), stalled);
    assert!(!waiter.waiting_for_stage());
    assert!(matches!(
        waiter.poll_step(),
        CompletionPoll::Ready(Err(ExecutorError::Cancelled))
    ));
    let replacement = bundle.dir.join("replacement");
    fs::write(&replacement, &bytes)?;
    fs::rename(replacement, bundle.dir.join("model.safetensors"))?;
    assert!(matches!(
        finish(&mut task),
        Err(ExecutorError::InvalidArgument(_))
    ));
    for lane in &bundle.lanes {
        lane.borrow().poll_retired_fences()?;
    }
    assert_eq!(bundle.resident(), [0, 0]);
    let mut retry = bundle.load(cap)?;
    let model = finish(&mut retry)?;
    assert_eq!(retry.source_progress(), CONFIG.len() as u64 + 2 * cap);
    assert_eq!(model.placement().map(|plan| plan.cut), Some(1));
    assert_eq!(
        model.weights_hash(),
        <[u8; 32]>::from(Sha256::digest(&bytes))
    );
    assert_eq!(
        model.config_hash(),
        <[u8; 32]>::from(Sha256::digest(CONFIG))
    );
    Ok(())
}
