#[allow(dead_code)]
#[path = "../../text-generation/examples/suffix_decode/fixture.rs"]
mod fixture;

mod measure {
    pub type Result<T, E = Box<dyn std::error::Error>> = std::result::Result<T, E>;
}

use std::{cell::RefCell, rc::Rc, time::Instant};

use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{CompletionPoll, InferenceCompletion, ResourceLimits};
use minifield_executor_core::{
    InferenceWork, LoaderLimits, SequenceExecutionOptions, SequenceExecutor, SequenceLut2Mode,
    session::{BundleLoadTask, BundleOptions, ResidentModel, Sampling, SessionLimits},
};
use minifield_json_grammar::SchemaGrammar;
use minifield_json_grammar::spec::generate_schema_verified;
use minifield_text_generation::{
    NeverCancel, StopReason, SuffixDraftConfig, VerifiedEvent, VerifiedRequest,
};
use serde_json::{Value, json};

type Result<T, E = Box<dyn std::error::Error>> = std::result::Result<T, E>;

const EOS: u32 = 36;
const SCHEMA: &[u8] = br#"{
    "type":"object",
    "properties":{
        "id":{"type":"integer","minimum":0,"maximum":1},
        "name":{"type":"string","enum":["alpha","beta"]},
        "ok":{"type":"boolean"},
        "tags":{"type":"array","items":{"type":"integer","enum":[2,3,4,7,8]},"minItems":1,"maxItems":3}
    },
    "required":["id","name","ok","tags"],
    "additionalProperties":false
}"#;

fn limits() -> ResourceLimits {
    ResourceLimits {
        max_allocation_bytes: 1 << 30,
        max_total_bytes: 4 << 30,
        max_pending_operations: 4096,
    }
}

fn finish<T: InferenceCompletion>(mut task: T) -> Result<T::Output> {
    loop {
        if let CompletionPoll::Ready(value) = task.poll_step() {
            return Ok(value?);
        }
    }
}

fn load_model() -> Result<ResidentModel<CpuBackend>> {
    let backend = Rc::new(RefCell::new(CpuBackend::new(37, limits())));
    let options = BundleOptions {
        loader: LoaderLimits {
            max_asset_bytes: 384 << 20,
            max_header_bytes: 1 << 20,
            max_source_tensor_bytes: 192 << 20,
            max_retained_host_bytes: 384 << 20,
            max_tensor_name_bytes: 256,
            max_tensors: 256,
            max_rank: 4,
        },
        max_tokens: 512,
        tokenizer_hash: [0; 32],
        execution: SequenceExecutionOptions {
            lut2_mode: SequenceLut2Mode::Off,
            max_lut2_bytes: 0,
        },
    };
    finish(BundleLoadTask::new(
        backend,
        fixture::Model::default().source()?,
        options,
    )?)
}

fn run_arm(
    ex: &mut SequenceExecutor<CpuBackend>,
    template: &SchemaGrammar,
    prompt: &[u32],
    draft: Option<SuffixDraftConfig>,
) -> Result<Value> {
    let mut grammar = template.clone();
    let before = ex.inference_work();
    let start = Instant::now();
    let mut prefill: Option<(f64, InferenceWork)> = None;
    let result = generate_schema_verified(
        ex,
        &VerifiedRequest {
            prompt_ids: prompt,
            stop_token_ids: &[],
            max_context_tokens: 512,
            max_output_tokens: 32,
            sampling: Sampling::default(),
            draft,
        },
        &mut grammar,
        &mut NeverCancel,
        &mut |event, executor| {
            if event == VerifiedEvent::Prefilled {
                prefill = Some((start.elapsed().as_secs_f64(), executor.inference_work()));
            }
        },
    )?;
    let seconds = start.elapsed().as_secs_f64();
    let after = ex.inference_work();
    let (prefill_seconds, prefill_work) = prefill.ok_or("missing prefill boundary")?;
    let pre_work = prefill_work.since(before);
    let decode_work = after.since(prefill_work);
    let total_work = after.since(before);
    if !grammar.complete() || result.stop_reason != StopReason::ConstraintComplete {
        return Err("schema generation did not complete".into());
    }
    let mut validated = result.generated_ids.clone();
    validated.push(17);
    fixture::validate(&validated)?;
    let stats = result.stats;
    if draft.is_some() {
        let rows: usize = stats
            .widths
            .iter()
            .enumerate()
            .map(|(index, count)| (index + 1) * count)
            .sum();
        if stats.proposals != stats.widths.iter().sum::<usize>()
            || rows != stats.proposals + stats.accepted + stats.rejected
            || stats.accepted_by_width.iter().sum::<usize>() != stats.accepted
        {
            return Err("inconsistent schema verification statistics".into());
        }
    } else if stats.proposals != 0 || stats.accepted != 0 || stats.rejected != 0 {
        return Err("serial masked arm reported proposals".into());
    }
    Ok(json!({
        "seconds": seconds,
        "prefill_seconds": prefill_seconds,
        "decode_seconds": seconds - prefill_seconds,
        "forward_passes": total_work.forward_passes,
        "prefill_passes": pre_work.forward_passes,
        "decode_passes": decode_work.forward_passes,
        "ids": result.generated_ids,
        "stop": format!("{:?}", result.stop_reason),
        "proposals": stats.proposals,
        "accepted": stats.accepted,
        "rejected": stats.rejected,
        "widths": stats.widths,
        "schema_validated": true,
    }))
}

fn run(warmups: usize, cycles: usize) -> Result<Value> {
    let start = Instant::now();
    let model = load_model()?;
    let initialization_seconds = start.elapsed().as_secs_f64();
    let mut session = model.open(SessionLimits { max_tokens: 512 })?;
    let ex = session.executor_mut()?;
    let vocab: Vec<Vec<u8>> = (0..37_usize)
        .map(|id| match id {
            0..=17 => fixture::PIECES[id].as_bytes().to_vec(),
            18 => b"7".to_vec(),
            19 => b"8".to_vec(),
            20 => b"beta".to_vec(),
            _ => Vec::new(),
        })
        .collect();
    let template = SchemaGrammar::compile(SCHEMA, vocab, EOS)?;
    let prompt = [17_u32];
    let draft = SuffixDraftConfig {
        proposal_limit: 15,
        history_capacity: 512,
        consensus_min_single: None,
        digit_token_base: None,
    };
    let mut warmup_pairs = Vec::new();
    let mut pairs = Vec::new();
    for iteration in 0..warmups + cycles {
        let mut pair = json!({"first": if iteration % 2 == 0 { "serial" } else { "drafted" }});
        for index in [iteration % 2, 1 - iteration % 2] {
            let evidence = run_arm(ex, &template, &prompt, (index == 1).then_some(draft))?;
            pair[if index == 0 { "serial" } else { "drafted" }] = evidence;
        }
        if pair["serial"]["ids"] != pair["drafted"]["ids"]
            || pair["serial"]["stop"] != pair["drafted"]["stop"]
        {
            return Err("serial and drafted schema arms diverged".into());
        }
        if iteration < warmups {
            warmup_pairs.push(pair);
        } else {
            pairs.push(pair);
        }
    }
    let first = pairs.first().ok_or("no measured pairs")?;
    Ok(json!({
        "initialization_seconds": initialization_seconds,
        "requested": "cpu",
        "actual": {
            "api": "cpu",
            "device": std::env::consts::ARCH,
            "driver": "rust-cpu-reference",
        },
        "build": env!("CARGO_PKG_VERSION"),
        "debug": cfg!(debug_assertions),
        "revision": option_env!("MINIFIELD_REVISION"),
        "schema_validated": true,
        "passes": {
            "serial": first["serial"]["forward_passes"],
            "drafted": first["drafted"]["forward_passes"],
        },
        "warmups": warmup_pairs,
        "pairs": pairs,
    }))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (warmups, cycles) = match args.as_slice() {
        [w, warmups, c, cycles] if w == "--warmups" && c == "--cycles" => {
            (warmups.parse::<usize>()?, cycles.parse::<usize>()?)
        }
        _ => return Err("expected --warmups W --cycles C".into()),
    };
    if warmups < 2 || cycles == 0 {
        return Err("need at least 2 warmups and 1 measured cycle".into());
    }
    println!("{}", run(warmups, cycles)?);
    Ok(())
}
