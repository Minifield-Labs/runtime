use super::{
    Bundle, CompletionPoll, CpuBackend, Digest, Error, ExecutorError, InferenceCompletion,
    InferenceOps, LIMITS, OpenError, POLICY, PairAssets, PathBuf, Sha256, finish, fs, roles,
};
use minifield_engine_api::ResourceReport;
use minifield_native_bundle::GgufFiles;

const CONFIG: &[u8] = br#"{"audio":{"mel_bins":2,"projector":{"norm_eps":0.00001}}}"#;
const WINDOW: u64 = 4 << 20;
type Task = PairAssets<CpuBackend>;

fn string(out: &mut Vec<u8>, value: &str) {
    out.extend((value.len() as u64).to_le_bytes());
    out.extend(value.as_bytes());
}

// Canonical role names, GGML dimension order and independently aligned directories.
fn container(media: bool) -> (Vec<u8>, usize) {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3_u32.to_le_bytes());
    bytes.extend(0_u64.to_le_bytes());
    bytes.extend(u64::from(!media).to_le_bytes());
    if !media {
        string(&mut bytes, "norm_eps");
        bytes.extend(6_u32.to_le_bytes());
        bytes.extend(1e-5_f32.to_le_bytes());
    }
    let mut count = 0_u64;
    let mut size = 0_usize;
    let mut tensor = |name: &str, shape: &[usize]| {
        count += 1;
        string(&mut bytes, name);
        let rank = u32::try_from(shape.len()).unwrap_or_else(|_| unreachable!());
        bytes.extend(rank.to_le_bytes());
        for &dim in shape.iter().rev() {
            bytes.extend((dim as u64).to_le_bytes());
        }
        bytes.extend(0_u32.to_le_bytes());
        size = size.next_multiple_of(32);
        bytes.extend((size as u64).to_le_bytes());
        size += 4 * shape.iter().product::<usize>();
    };
    if media {
        for layer in ["norm", "linear1", "linear2"] {
            let shape: &[usize] = if layer == "norm" { &[2] } else { &[2, 2] };
            tensor(&format!("audio.projector.{layer}.weight"), shape);
            tensor(&format!("audio.projector.{layer}.bias"), &[2]);
        }
    } else {
        roles(true, |name, shape| tensor(&format!("{name}.weight"), shape));
    }
    bytes[8..16].copy_from_slice(&count.to_le_bytes());
    let base = bytes.len().next_multiple_of(32);
    bytes.resize(base + size, 0);
    (bytes, base)
}

fn framed(parts: &[&[u8]]) -> [u8; 32] {
    let mut hash = Sha256::new();
    for &part in parts {
        hash.update((part.len() as u64).to_le_bytes());
        hash.update(part);
    }
    hash.finalize().into()
}

struct Split {
    bundle: Bundle,
    paths: [PathBuf; 3],
}

impl Split {
    fn new(case: &str) -> std::io::Result<Self> {
        let bundle = Bundle::empty(case)?;
        let paths = ["root.gguf", "media.gguf", "media.json"].map(|name| bundle.dir.join(name));
        fs::write(&paths[0], container(false).0)?;
        fs::write(&paths[1], container(true).0)?;
        fs::write(&paths[2], CONFIG)?;
        Ok(Self { bundle, paths })
    }

    fn files(&self) -> GgufFiles<'_> {
        GgufFiles {
            primary: &self.paths[0],
            companion: Some(&self.paths[1]),
            config: Some(&self.paths[2]),
            repack_int8: false,
        }
    }

    fn load(&self, cap: Option<u64>) -> Result<Task, OpenError> {
        PairAssets::new_gguf(self.bundle.lanes.clone(), self.files(), POLICY, cap)
    }

    fn staged(&self) -> Result<Task, OpenError> {
        let mut task = self.load(None)?;
        for _ in 0..1024 {
            assert!(matches!(task.poll_step(), CompletionPoll::Pending));
            if self.bundle.resident().iter().all(|&n| n > 0) {
                return Ok(task);
            }
        }
        panic!("both stages failed to reach private residency")
    }

    fn released(&self) -> Result<(), ExecutorError> {
        for lane in &self.bundle.lanes {
            let backend = lane.borrow();
            backend.poll_retired_fences()?;
            assert!(!backend.lease().is_reserved());
            assert_eq!(backend.resource_report(), ResourceReport::default());
        }
        Ok(())
    }
}

#[test]
fn single_reads_one_window_per_poll_and_hashes_trailing_bytes() -> Result<(), Box<dyn Error>> {
    let bundle = Bundle::empty("gguf-single")?;
    let path = bundle.dir.join("root.gguf");
    let (mut bytes, header) = container(false);
    bytes.resize(usize::try_from(WINDOW)? + 9, 0xab);
    fs::write(&path, &bytes)?;
    let files = GgufFiles {
        primary: &path,
        companion: None,
        config: None,
        repack_int8: false,
    };
    let size = bytes.len() as u64;
    let mut task = PairAssets::new_gguf(bundle.lanes.clone(), files, POLICY, Some(size))?;
    for before in [0, WINDOW] {
        assert_eq!(task.source_progress(), before);
        assert!(task.host_ready());
        assert!(matches!(task.poll_step(), CompletionPoll::Pending));
    }
    assert_eq!(task.source_progress(), size);
    let model = finish(&mut task)?;
    assert_eq!(task.source_peak_bytes(), WINDOW);
    assert_eq!(task.source_progress(), size);
    assert_eq!(
        model.config_hash(),
        <[u8; 32]>::from(Sha256::digest(&bytes[..header]))
    );
    assert_eq!(
        model.weights_hash(),
        <[u8; 32]>::from(Sha256::digest(&bytes))
    );
    assert_eq!(bundle.resident(), [40 * 4, 42 * 4]);
    assert!(matches!(
        task.poll_step(),
        CompletionPoll::Ready(Err(ExecutorError::CompletionConsumed))
    ));
    assert!(matches!(
        task.cancel(),
        Err(ExecutorError::CompletionConsumed)
    ));
    Ok(())
}

#[test]
fn split_hashes_exact_inputs_and_enforces_both_stage_budgets() -> Result<(), Box<dyn Error>> {
    let split = Split::new("gguf-split")?;
    let (root, first) = container(false);
    let (media, second) = container(true);
    let mut config = CONFIG.to_vec();
    config.resize(1 << 20, b' ');
    fs::write(&split.paths[2], &config)?;
    let size = (root.len() + media.len() + config.len()) as u64;
    assert!(matches!(
        split.load(Some(size - 1)),
        Err(OpenError::Invalid(ExecutorError::ResourceLimit(_)))
    ));
    let mut task = split.load(Some(size))?;
    let model = finish(&mut task)?;
    assert_eq!(task.source_progress(), size);
    assert_eq!(task.source_peak_bytes(), config.len() as u64);
    assert_eq!(
        model.config_hash(),
        framed(&[&root[..first], &media[..second], &config])
    );
    assert_eq!(model.weights_hash(), framed(&[&root, &media]));
    assert_eq!(split.bundle.resident(), [(40 + 16) * 4, 42 * 4]);
    let plan = model.placement().ok_or("missing placement")?;
    let mut exact = POLICY;
    for (budget, stage) in exact.budgets.iter_mut().zip(plan.stages) {
        budget.limits.max_total_bytes = stage.accounted_peak_bytes;
    }
    drop(model);
    split.released()?;
    let place = |policy| {
        let mut task =
            PairAssets::new_gguf(split.bundle.lanes.clone(), split.files(), policy, None)?;
        finish(&mut task)
    };
    for lane in 0..2 {
        let mut short = exact;
        short.budgets[lane].limits.max_total_bytes -= 1;
        assert!(matches!(place(short), Err(ExecutorError::ResourceLimit(_))));
        split.released()?;
    }
    drop(place(exact)?);
    split.released()?;
    Ok(())
}

#[test]
fn invalid_members_and_oversized_sources_never_stage() -> Result<(), Box<dyn Error>> {
    let split = Split::new("gguf-invalid")?;
    let files = GgufFiles {
        companion: None,
        ..split.files()
    };
    assert!(PairAssets::new_gguf(split.bundle.lanes.clone(), files, POLICY, None).is_err());
    for path in &split.paths {
        let bytes = fs::read(path)?;
        let mut task = split.load(None)?;
        fs::write(path, [])?;
        assert!(matches!(
            finish(&mut task),
            Err(ExecutorError::InvalidArgument(_))
        ));
        fs::remove_file(path)?;
        fs::create_dir(path)?;
        assert!(matches!(split.load(None), Err(OpenError::Invalid(_))));
        fs::remove_dir(path)?;
        for bad in [&[][..], &[0xff; 32], &bytes[..bytes.len() - 1]] {
            fs::write(path, bad)?;
            let result = split
                .load(None)
                .map_err(ExecutorError::from)
                .and_then(|mut task| finish(&mut task));
            assert!(result.is_err());
        }
        fs::write(path, bytes)?;
    }
    let ceiling = 4 * LIMITS.max_total_bytes + (16 << 20);
    for (path, size) in [(&split.paths[2], (1 << 20) + 1), (&split.paths[1], ceiling)] {
        let file = fs::File::options().write(true).open(path)?;
        let len = file.metadata()?.len();
        file.set_len(size)?;
        for cap in [None, Some(u64::MAX)] {
            assert!(matches!(
                split.load(cap),
                Err(OpenError::Invalid(ExecutorError::ResourceLimit(_)))
            ));
        }
        file.set_len(len)?;
    }
    for lane in &split.bundle.lanes {
        assert_eq!(lane.borrow().peak_accounted_bytes(), 0);
    }
    Ok(())
}

#[test]
fn late_size_or_identity_change_of_any_member_aborts_publication() -> Result<(), Box<dyn Error>> {
    let split = Split::new("gguf-changed")?;
    for path in &split.paths {
        let original = fs::read(path)?;
        for replace in [false, true] {
            let mut task = split.staged()?;
            let progress = task.source_progress();
            if replace {
                let other = split.bundle.dir.join("replacement");
                fs::write(&other, &original)?;
                fs::rename(other, path)?;
            } else {
                fs::write(path, &original[..original.len() - 1])?;
            }
            assert!(matches!(
                finish(&mut task),
                Err(ExecutorError::InvalidArgument(_))
            ));
            assert_eq!(task.source_progress(), progress);
            split.released()?;
            fs::write(path, &original)?;
        }
    }
    drop(finish(&mut split.load(None)?)?);
    split.released()?;
    Ok(())
}

#[test]
fn cancelled_waiter_and_dropped_owner_release_the_pair() -> Result<(), Box<dyn Error>> {
    let split = Split::new("gguf-cancel")?;
    let cancel = |mut task: Task| -> Result<(), ExecutorError> {
        let progress = task.source_progress();
        task.cancel()?;
        assert!(matches!(
            task.cancel(),
            Err(ExecutorError::CompletionConsumed)
        ));
        for _ in 0..2 {
            assert!(matches!(
                task.poll_step(),
                CompletionPoll::Ready(Err(ExecutorError::Cancelled))
            ));
            assert_eq!(task.source_progress(), progress);
            assert!(!task.host_ready() && !task.waiting_for_stage());
        }
        Ok(())
    };
    let mut reader = split.load(None)?;
    assert!(matches!(reader.poll_step(), CompletionPoll::Pending));
    cancel(reader)?;
    split.released()?;
    let owner = split.staged()?;
    let mut waiter = split.load(None)?;
    for _ in 0..1024 {
        assert!(matches!(waiter.poll_step(), CompletionPoll::Pending));
        if waiter.waiting_for_stage() {
            break;
        }
    }
    assert!(waiter.waiting_for_stage() && !waiter.host_ready());
    let progress = waiter.source_progress();
    assert!(matches!(waiter.poll_step(), CompletionPoll::Pending));
    assert_eq!(waiter.source_progress(), progress);
    cancel(waiter)?;
    drop(owner);
    split.released()?;
    cancel(split.staged()?)?;
    split.released()?;
    drop(finish(&mut split.load(None)?)?);
    split.released()?;
    Ok(())
}
