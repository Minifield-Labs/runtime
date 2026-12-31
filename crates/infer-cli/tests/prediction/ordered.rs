use minifield_infer::{CliError, CliOptions, parse_args};
use serde_json::{Value, json};
use std::{ffi::OsString, path::Path};

pub(super) fn chunks() -> Value {
    json!([
        {"tokens":[5]},
        {"mel_block":{
            "frames":vec![[0.25, -0.75]; 11], "trim_left":1, "trim_right":0,
            "position":0, "reset":true
        }},
        {"conditioned_tokens":{"tokens":[2,1,0,1,2], "indices":[1,2,4]}}
    ])
}

pub(super) fn options(dir: &Path, flags: &str) -> Result<CliOptions, CliError> {
    parse_args(
        [OsString::from("--model-dir"), dir.as_os_str().to_owned()]
            .into_iter()
            .chain(["--input", "chunks"].map(OsString::from))
            .chain(flags.split_whitespace().map(OsString::from)),
    )
}

#[test]
fn ordered_wav_byte_rate_is_checked_before_prefill() -> Result<(), Box<dyn std::error::Error>> {
    use minifield_infer::{Prediction, run_with_io, run_with_reporter};
    use std::{fs, path::PathBuf};

    struct Scratch(PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    let root = std::env::temp_dir().join(format!("ordered-wav-{}", std::process::id()));
    fs::create_dir(&root)?;
    let scratch = Scratch(root);
    let dir = scratch.0.join("bundle");
    let mut fixture = super::conditioned::fixture();
    // A whole number of 36-sample codes per second, but twice the rate exceeds u32.
    let rate = 2_160_000_000_u32;
    fixture.config["harmonic"]["sample_rate"] = json!(rate);
    fixture.save(&dir)?;
    let input = serde_json::to_vec(&chunks())?;
    let flags = |format| {
        let args = format!("--output {format} --seed 817 --max-output-tokens 1");
        options(&dir, &args)
    };
    let mut output = Vec::new();
    let mut report = Value::Null;
    let result = run_with_reporter(&flags("wav")?, &input[..], &mut output, |r| report = r);
    assert!(matches!(result, Err(CliError::Limit(_))));
    assert!(output.is_empty());
    assert_eq!(report["status"], "failed");
    assert_eq!(report["execution"]["prefill"]["forward_passes"], 0);
    let pcm = run_with_io(&flags("pcm")?, &input[..], &mut output)?;
    assert!(matches!(pcm, Prediction::Pcm { sample_rate, .. } if sample_rate == rate));
    assert_eq!(output.len(), 2 * 36 * 2);
    Ok(())
}
