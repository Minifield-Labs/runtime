use minifield_backend_cpu::CpuBackend;
use minifield_engine_api::{CompletionPoll, Result, TokenChunk, TokenExecutor};
use minifield_executor_core::session::{
    GenerateParams, InputChunk, OutputChunk, OutputKind, ResidentModel, Session, SessionStep,
};
use minifield_text_generation::{StopReason, VerifiedRequest};

mod model;
use model::finish;
pub use model::{Target, load, open, target};

pub fn cycle() -> ResidentModel<CpuBackend> {
    let mut embedding = [0.; 16];
    let mut head = [-0.2; 16];
    for i in 0..4 {
        embedding[5 * i] = 1.;
        head[4 * ((i + 1) % 4) + i] = 0.6;
    }
    load(4, &embedding, &head)
}

pub fn serial(
    ex: &mut Target,
    r: &VerifiedRequest<'_>,
    rng: &mut u64,
    ids: &mut Vec<u32>,
) -> Result<StopReason> {
    let mut p = finish(ex.prefill(TokenChunk::all(r.prompt_ids))?)?;
    let mut stream = r.sampling.seed.unwrap_or(*rng);
    let greedy = r.sampling == minifield_executor_core::session::Sampling::default();
    while ids.len() < r.max_output_tokens {
        let id = if greedy {
            ex.sampled_token(&p)?.expect("sample")
        } else {
            let scores = finish(ex.next_logits(&p)?)?;
            r.sampling
                .sample(&scores, p.token_history().iter().copied(), &mut stream)?
        };
        *rng = stream;
        if r.stop_token_ids.contains(&id) {
            return Ok(StopReason::StopToken(id));
        }
        ids.push(id);
        if ids.len() < r.max_output_tokens {
            p = if greedy {
                finish(ex.append_argmax(p)?)?
            } else {
                finish(ex.append_known(&p, TokenChunk::all(&[id]))?)?
            };
        }
    }
    Ok(StopReason::MaxOutputTokens)
}

pub fn stepped(model: &ResidentModel<CpuBackend>, r: &VerifiedRequest<'_>) -> Vec<u32> {
    fn poll(s: &mut Session<CpuBackend>) -> SessionStep {
        for _ in 0..100_000 {
            if let CompletionPoll::Ready(out) = s.poll() {
                return out.expect("step");
            }
        }
        panic!("session stalled")
    }
    let mut s = open(model);
    s.prefill(InputChunk::Tokens(r.prompt_ids.to_vec()))
        .expect("prefill");
    assert_eq!(poll(&mut s), SessionStep::Prefilled);
    s.generate(GenerateParams {
        sampling: r.sampling,
        max_steps: Some(r.max_output_tokens as u64),
        output: OutputKind::Tokens,
        advance: true,
        finish: false,
    })
    .expect("generate");
    let mut ids = Vec::new();
    loop {
        let SessionStep::Generated {
            chunk: Some(OutputChunk::Token(id)),
            done,
        } = poll(&mut s)
        else {
            panic!("token required")
        };
        ids.push(id);
        if done {
            return ids;
        }
    }
}
