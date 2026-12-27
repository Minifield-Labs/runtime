use sha2::{Digest, Sha256};

// Bump the domain on incompatible kernel ABI or key schema changes.
const ABI: &str = "minifield-kernel/1";

/// Compatible build and target shared by independently compiled kernels.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Build {
    digest: [u8; 32],
    compatibility: String,
}

fn framed(hash: &mut Sha256, data: &[u8]) {
    hash.update((data.len() as u64).to_le_bytes());
    hash.update(data);
}

impl Build {
    /// Bind the caller ABI in addition to the runtime's own package and kernel ABI.
    #[must_use]
    pub fn new(runtime_abi: &str, architecture: &str, driver: &str) -> Self {
        Self::finish(Self::prefix(runtime_abi, architecture, driver))
    }

    fn prefix(runtime_abi: &str, architecture: &str, driver: &str) -> Sha256 {
        let mut hash = Sha256::new();
        for field in [
            "compatibility",
            ABI,
            env!("CARGO_PKG_VERSION"),
            runtime_abi,
            "ptx",
            architecture,
            driver,
        ] {
            framed(&mut hash, field.as_bytes());
        }
        hash
    }

    fn finish(hash: Sha256) -> Self {
        let digest = hash.finalize();
        Self {
            compatibility: format!("{digest:x}"),
            digest: digest.into(),
        }
    }

    /// Hash the assembled source and exact ordered options for one artifact.
    /// Other artifacts in this build remain compatible during maintenance.
    #[must_use]
    pub fn key(&self, source: &[u8], flags: &[&str]) -> Key {
        self.clone().into_key(&Sha256::digest(source), flags)
    }

    fn into_key(self, source_digest: &[u8], flags: &[&str]) -> Key {
        let mut hash = Sha256::new();
        framed(&mut hash, b"key");
        framed(&mut hash, &self.digest);
        kernel_inputs(&mut hash, source_digest, flags);
        Key {
            build: self,
            identity: format!("{:x}", hash.finalize()),
        }
    }
}

fn kernel_inputs(hash: &mut Sha256, source_digest: &[u8], flags: &[&str]) {
    framed(hash, source_digest);
    for flag in flags {
        framed(hash, flag.as_bytes());
    }
}

/// Opaque, path-independent native artifact identity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Key {
    pub(crate) build: Build,
    pub(crate) identity: String,
}

/// Lowercase SHA-256 for binary compiler inputs.
#[must_use]
pub(crate) fn digest_hex(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

impl Key {
    /// Identify a monolithic native library. Unlike [`Build::key`], the source
    /// and ordered compiler options also define the build compatibility prefix.
    #[must_use]
    pub fn new(architecture: &str, driver: &str, source: &[u8], flags: &[&str]) -> Self {
        let source_digest = Sha256::digest(source);
        let mut build = Build::prefix("1", architecture, driver);
        kernel_inputs(&mut build, &source_digest, flags);
        Build::finish(build).into_key(&source_digest, flags)
    }

    /// Canonical native filename, with no sidecar or payload wrapper.
    #[must_use]
    pub fn filename(&self, payload: &[u8]) -> String {
        self.named(&digest_hex(payload))
    }

    pub(crate) fn named(&self, digest: &str) -> String {
        format!(
            "minifield-v1-{}-{}-{digest}.ptx",
            self.build.compatibility, self.identity
        )
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(crate) struct Name<'a> {
    pub digest: &'a str,
    version: &'a str,
    compatibility: &'a str,
    identity: &'a str,
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
impl<'a> Name<'a> {
    pub fn temporary(raw: &str) -> bool {
        raw.split_once(".tmp.")
            .is_some_and(|(key, pid)| hex_digest(key) && decimal(pid))
    }

    pub fn parse(raw: &'a str) -> Option<Self> {
        let stem = raw.strip_suffix(".ptx")?;
        let mut parts = stem.strip_prefix("minifield-v")?.split('-');
        let version = parts.next()?;
        let compatibility = parts.next()?;
        let identity = parts.next()?;
        let digest = parts.next()?;
        if !decimal(version)
            || parts.next().is_some()
            || ![compatibility, identity, digest]
                .into_iter()
                .all(hex_digest)
        {
            return None;
        }
        Some(Self {
            digest,
            version,
            compatibility,
            identity,
        })
    }

    pub fn compatible(&self, build: &Build) -> bool {
        self.version == "1" && self.compatibility == build.compatibility
    }

    pub fn matches(&self, build: &Build, identity: &str) -> bool {
        self.compatible(build) && self.identity == identity
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn hex_digest(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn decimal(s: &str) -> bool {
    !s.starts_with('0') && s.bytes().all(|b| b.is_ascii_digit()) && s.parse::<u32>().is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_cache_stable_framed_identity() {
        let make = |arch: &str, driver: &str, src: &str, flags: &[&str]| {
            Key::new(arch, driver, src.as_bytes(), flags)
        };
        let flags = &["-a", "-b"];
        let key = make("sm_86", "12000", "aβ", flags);
        let build = Build::new("1", "sm_86", "12000");
        assert_eq!(
            build.key("aβ".as_bytes(), flags).filename(b"abc"),
            concat!(
                "minifield-v1-1f6c92ccf95157a82fdc98cc64b862c0a9e3c9b19462f8f7b78e76c97fbb17fd-",
                "8ea5898ffff913665819d4a0572ab2288940decfd096ab9ab62c3864b04a8e91-",
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad.ptx"
            )
        );
        for other in [
            make("sm_87", "12000", "aβ", flags),
            make("sm_86", "12001", "aβ", flags),
            make("sm_861", "2000", "aβ", flags),
            make("sm_86", "12000", "βa", flags),
            make("sm_86", "12000", "aγ", flags),
            make("sm_86", "12000", "aβ", &["-b", "-a"]),
            make("sm_86", "12000", "aβ", &["-a-b"]),
        ] {
            assert_ne!(key.build, other.build);
            assert_ne!(key.identity, other.identity);
        }
        let old = Build::new("old", "sm_86", "12000");
        assert_ne!(build, old);
        assert_ne!(
            build.key(b"src", flags).identity,
            old.key(b"src", flags).identity
        );
    }
}
