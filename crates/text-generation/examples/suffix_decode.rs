#[path = "suffix_decode/fixture.rs"]
mod fixture;
#[path = "suffix_decode/measure.rs"]
mod measure;
#[path = "suffix_decode/operations.rs"]
mod operations;

use measure::{Options, Result, run};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (device, options) = match args.as_slice() {
        [b, device, c] if b == "--backend" && c == "--check" => (device, Options::check()),
        [b, device, w, warmups, c, cycles, m, limit] if b == "--backend" && w == "--warmups" && c == "--cycles" && m == "--max-draft" => (device, Options::timed(warmups, cycles, limit.parse()?, None)?),
        [b, device, op, name, w, warmups, c, cycles] if b == "--backend" && op == "--operation" && w == "--warmups" && c == "--cycles" => (device, Options::timed(warmups, cycles, 15, Some(name))?),
        _ => return Err("expected --backend DEVICE then --check, --warmups W --cycles C --max-draft K, or --operation NAME --warmups W --cycles C".into()),
    };
    println!("{}", run(device, options)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_records() -> Result<()> {
        let mut ids = fixture::cycle(2);
        fixture::validate(&ids)?;
        ids.pop();
        assert!(fixture::validate(&ids).is_err());
        ids.push(0);
        assert!(fixture::validate(&ids).is_err());
        Ok(())
    }

    #[test]
    fn real_paired_requests() -> Result<()> {
        let evidence = run(
            "cpu",
            Options {
                cycles: 1,
                warmups: 0,
                ..Options::check()
            },
        )?;
        assert!(
            evidence["runs"][0]["pairs"][0]["verified"]["accepted"]
                .as_u64()
                .is_some_and(|n| n > 0)
        );
        Ok(())
    }

    #[test]
    fn reject_invalid_measurements() {
        assert!(Options::timed("2", "6", 15, None).is_err());
        assert!(Options::timed("1", "7", 15, None).is_err());
        assert!(
            run(
                "cpu",
                Options {
                    operation: Some("metal_dense"),
                    ..Options::check()
                }
            )
            .is_err()
        );
        assert!(run("unknown", Options::check()).is_err());
    }
}
