#[path = "../examples/suffix_decode/fixture.rs"]
mod fixture;
#[path = "../examples/suffix_decode/measure.rs"]
mod measure;
#[path = "../examples/suffix_decode/operations.rs"]
mod operations;

use measure::{Options, Result, run};

#[test]
fn cpu_verified_rows() -> Result<()> {
    run("cpu", Options::check())?;
    Ok(())
}

#[test]
fn cpu_operations() -> Result<()> {
    assert!(Options::timed("2", "7", 16, None).is_err());
    for case in ["cpu_dense", "cpu_packed", "cpu_split", "cpu_conv"] {
        run(
            "cpu",
            Options {
                operation: Some(case),
                ..Options::check()
            },
        )?;
    }
    Ok(())
}

macro_rules! hardware {
    ($device:literal, $full:ident, $($case:ident),+) => {
        #[test] #[ignore = "requires a physical accelerator"]
        fn $full() -> Result<()> {
            run($device, Options::check())?;
            Ok(())
        }
        $(#[test] #[ignore = "requires a physical accelerator"]
        fn $case() -> Result<()> {
            run($device, Options { operation: Some(stringify!($case)), ..Options::check() })?;
            Ok(())
        })+
    };
}

hardware!("metal", metal_verified_rows, metal_dense, metal_packed);
hardware!(
    "cuda:0",
    cuda_verified_rows,
    cuda_dense,
    cuda_packed,
    cuda_split
);
hardware!("wgpu", wgpu_verified_rows, wgpu_dense, wgpu_nf4, wgpu_conv);
