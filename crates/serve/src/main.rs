#![forbid(unsafe_code)]

#[cfg(unix)]
mod api;
#[cfg(unix)]
mod config;
#[cfg(unix)]
mod coordinator;
#[cfg(unix)]
mod lane;
#[cfg(unix)]
mod transport;
#[cfg(unix)]
mod wire;

use std::{
    io::{self, Write},
    process::ExitCode,
};

fn main() -> ExitCode {
    #[cfg(unix)]
    let result = transport::run();
    #[cfg(not(unix))]
    let result: io::Result<()> = Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "this server requires Unix domain sockets",
    ));
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            let _ = writeln!(io::stderr(), "minifield-serve: {error}");
            ExitCode::from(2)
        }
    }
}
