//! One explicit evaluation request produces one complete JSON record.
mod backend;
mod cache_args;
mod completion;
mod loading;
mod measurement;
mod prediction;
mod preparation;
mod request;
mod run;
#[cfg(test)]
mod tests;

use request::Request;
use std::{env, fs, path::Path, time::Instant};
type HostResult<T> = Result<T, Box<dyn std::error::Error>>;

fn tokenize(tokenizer_path: &Path, texts_path: &Path) -> HostResult<()> {
    let bytes = fs::read(tokenizer_path)?;
    let tokenizer = minifield_text_tokenizer::Tokenizer::from_json_bytes(
        &bytes,
        minifield_text_tokenizer::TokenizerLimits::default(),
    )?;
    let texts: Vec<String> = serde_json::from_slice(&fs::read(texts_path)?)?;
    let ids = texts
        .iter()
        .map(|text| {
            tokenizer.encode(
                text,
                minifield_text_tokenizer::EncodeOptions {
                    add_special_tokens: false,
                },
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    println!("{}", serde_json::to_string(&ids)?);
    Ok(())
}

fn main() -> HostResult<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    match args.as_slice() {
        [flag, path] if flag == "--clear-kernel-cache" && cache_args::valid_path(path) => {
            return Ok(minifield_kernel_cache::clear(path.as_ref())?);
        }
        [flag, tokenizer, texts] if flag == "--tokenize" => {
            return tokenize(tokenizer.as_ref(), texts.as_ref());
        }
        _ => {}
    }
    let (args, cache) = cache_args::parse(args)?;
    if args.len() != 2 || args[0] != "--request" || !cache_args::valid_path(&args[1]) {
        return Err("usage: minifield-eval --request PATH [--kernel-cache DIR [--kernel-cache-max-mb N]] | --tokenize TOKENIZER TEXTS_JSON | --clear-kernel-cache DIR".into());
    }
    let request: Request = serde_json::from_slice(&fs::read(&args[1])?)?;
    request.validate()?;
    let result = backend::evaluate(&request, Instant::now(), &cache)?;
    println!("{}", serde_json::to_string(&result)?);
    Ok(())
}
