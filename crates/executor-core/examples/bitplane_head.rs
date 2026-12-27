//! Standalone release host. Run in both orders on the same idle device.
#![cfg_attr(not(any(target_os = "macos", target_os = "linux")), allow(dead_code))]

use std::error::Error;

#[cfg(any(test, target_os = "macos", target_os = "linux"))]
#[path = "bitplane_head/measure.rs"]
mod measure;

#[cfg(target_os = "linux")]
use minifield_backend_cuda::CudaBackend as Device;
#[cfg(target_os = "macos")]
use minifield_backend_metal::MetalBackend as Device;

use minifield_engine_api::BitplaneSpec;
#[cfg(any(target_os = "macos", target_os = "linux"))]
use minifield_engine_api::ResourceLimits;

#[derive(Debug)]
struct Options {
    backend: String,
    v: u64,
    k: u64,
    t: u64,
    warmups: usize,
    cycles: usize,
    order: String,
}

type Result<T, E = Box<dyn Error>> = std::result::Result<T, E>;

impl Options {
    fn parse() -> Result<Self> {
        let mut args = std::env::args().skip(1);
        let mut pairs = std::collections::BTreeMap::new();
        while let Some(key) = args.next() {
            if pairs
                .insert(key, args.next().ok_or("missing flag value")?)
                .is_some()
            {
                return Err("duplicate flag".into());
            }
        }
        let options = Self {
            backend: pairs
                .remove("--backend")
                .ok_or("missing --backend metal|cuda:0")?,
            v: pairs.remove("--vocab").ok_or("missing --vocab")?.parse()?,
            k: pairs.remove("--width").ok_or("missing --width")?.parse()?,
            t: pairs
                .remove("--tokens")
                .ok_or("missing --tokens")?
                .parse()?,
            warmups: pairs
                .remove("--warmups")
                .ok_or("missing --warmups")?
                .parse()?,
            cycles: pairs
                .remove("--cycles")
                .ok_or("missing --cycles")?
                .parse()?,
            order: pairs.remove("--order").ok_or("missing --order ab|ba")?,
        };
        if !pairs.is_empty()
            || !matches!(options.order.as_str(), "ab" | "ba")
            || options.cycles < 5
            || options.warmups == 0
            || !(1..=16).contains(&options.t)
            || !BitplaneSpec::eligible(options.v, options.k)
            || options.v.saturating_mul(options.k) > 1 << 30
        {
            return Err("expected eligible INT8 dimensions, T=1..16, warmups >= 1, cycles >= 5, order ab|ba".into());
        }
        Ok(options)
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    fn open(&self) -> Result<Device> {
        let limits = ResourceLimits {
            max_allocation_bytes: 1 << 30,
            max_total_bytes: 2 << 30,
            max_pending_operations: 32,
        };
        match self.backend.as_str() {
            #[cfg(target_os = "macos")]
            "metal" => Ok(Device::new(1, limits)?),
            #[cfg(target_os = "linux")]
            "cuda:0" => Ok(Device::new_on_device(1, 0, limits)?),
            _ => Err(
                "backend unavailable on this host; expected metal on macOS or cuda:0 on Linux"
                    .into(),
            ),
        }
    }
}

fn main() -> Result<()> {
    let options = Options::parse()?;
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        measure::run(&options)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    Err(format!("{} backend unavailable on this host", options.backend).into())
}
