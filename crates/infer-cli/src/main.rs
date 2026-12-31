#![forbid(unsafe_code)]

use std::io::{self, Write};

use minifield_infer::{CliError, parse_args, run_with_diagnostics};

mod cache_args;

#[cfg(not(target_arch = "wasm32"))]
mod telemetry;

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            let _ = writeln!(io::stderr(), "minifield-infer: {error}");
            std::process::ExitCode::from(2)
        }
    }
}

fn run() -> Result<(), CliError> {
    let mut args = std::env::args_os().skip(1).peekable();
    if args
        .peek()
        .is_some_and(|flag| flag == "--clear-kernel-cache")
    {
        let path = args
            .nth(1)
            .filter(|path| cache_args::valid_path(path) && args.next().is_none())
            .ok_or_else(|| CliError::Usage("--clear-kernel-cache DIR must be used alone".into()))?;
        return minifield_kernel_cache::clear(path.as_ref()).map_err(|source| CliError::Io {
            context: "clear kernel cache".into(),
            source,
        });
    }
    let (args, cache) =
        cache_args::parse(args).map_err(|message| CliError::Usage(message.into()))?;
    let options = parse_args(args)?;
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut output = stdout.lock();
    let mut record = None;
    let result = run_with_diagnostics(
        &options,
        &cache,
        stdin.lock(),
        &mut output,
        &mut io::stderr(),
        |value| record = Some(value),
    );
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(record) = record {
        telemetry::report(record);
    }
    result.map(|_| ())
}
