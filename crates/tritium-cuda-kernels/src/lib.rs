//! Build-time support for Tritium's CUDA Oxide kernels.
//! Device code lives under device/ and uses a separate, pinned compiler.
//! Host builds never import compiler internals or require a GPU.
use std::path::Path;

/// Pinned module names and comparison environment variables used by the build.
#[doc(hidden)]
pub const MODULES: &str = include_str!("../modules.txt");

/// Digests for the opt-in Turing distribution with split MMA fragments.
#[doc(hidden)]
pub const SM75_PINS: &str = include_str!("../sm_75.b3");

/// Digests for the opt-in, forward-compatible Ampere PTX distribution.
#[doc(hidden)]
pub const SM80_PINS: &str = include_str!("../sm_80.b3");

/// Embed a selected image only after validating its complete byte identity.
///
/// # Panics
/// Fails the build if a requested image is unreadable, unexpected or unwritable.
pub fn oxide_image(out: &Path, name: &str, key: &str, digest: &str) -> bool {
    println!("cargo:rerun-if-env-changed={key}");
    let Some(path) = std::env::var_os(key) else {
        return false;
    };
    embed_image(out, name, Path::new(&path), digest);
    true
}

/// Verify a concrete file using the same pins as an explicit override.
///
/// # Panics
/// Fails the build on an unreadable, unexpected or unwritable image.
pub fn embed_image(out: &Path, name: &str, path: &Path, digest: &str) {
    println!("cargo:rerun-if-changed={}", path.display());
    let bytes = std::fs::read(path).expect("read Oxide image");
    let actual = blake3::hash(&bytes).to_hex();
    assert!(
        digest.split('|').any(|pin| pin == actual.as_str()),
        "unrecognized {name} ABI"
    );
    std::fs::write(out.join(format!("{name}.ptx")), bytes).expect("embed Oxide image");
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    #[test]
    fn unique_bundle_paths_and_keys() {
        let mut keys = BTreeSet::new();
        let mut modules = BTreeSet::new();
        for line in super::MODULES.lines() {
            let (name, key) = line.split_once(' ').unwrap();
            assert!(name.starts_with(|c: char| c.is_ascii_lowercase()));
            assert!(
                name.bytes()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_')
            );
            assert!(key.starts_with("TRITIUM_") && key.ends_with("_PTX"));
            assert!(
                key.bytes()
                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_')
            );
            assert!(keys.insert(key) && modules.insert(name));
        }
        assert_eq!(keys.len(), 17);
        for pins in [super::SM75_PINS, super::SM80_PINS] {
            let mut modules = modules.clone();
            for line in pins.lines() {
                let (name, digest) = line.split_once(' ').unwrap();
                assert!(modules.remove(name), "duplicate or unknown module {name}");
                assert!(blake3::Hash::from_hex(digest).is_ok());
            }
            assert!(modules.is_empty());
        }
    }

    #[test]
    fn production_entry_inventories() {
        for (name, source, count) in [
            (
                "qualification",
                include_str!("../device/qualification.rs"),
                1,
            ),
            ("qwen4", include_str!("../device/qwen4.rs"), 40),
            ("qwen4_screen", include_str!("../device/qwen4_screen.rs"), 4),
            ("decode", include_str!("../device/decode.rs"), 19),
            ("compact", include_str!("../device/compact.rs"), 2),
            ("prefill", include_str!("../device/prefill.rs"), 7),
            ("gemv", include_str!("../device/gemv.rs"), 1),
            ("residual", include_str!("../device/residual.rs"), 1),
            ("general", include_str!("../device/general.rs"), 110),
            ("eat", include_str!("../device/eat.rs"), 2),
            ("train", include_str!("../device/train.rs"), 89),
            ("qtea", include_str!("../device/qtea.rs"), 3),
            ("semantic", include_str!("../device/semantic.rs"), 23),
            ("tq", include_str!("../device/tq.rs"), 13),
            ("imma", include_str!("../device/imma.rs"), 9),
            ("deltanet", include_str!("../device/deltanet.rs"), 2),
            ("qwen4_moe", include_str!("../device/qwen4_moe.rs"), 3),
            (
                "qwen35_decode",
                include_str!("../device/qwen35_decode.rs"),
                17,
            ),
            (
                "qwen4_resident",
                include_str!("../device/qwen4_resident.rs"),
                33,
            ),
            ("dflash", include_str!("../device/dflash.rs"), 13),
            ("salt", include_str!("../device/salt.rs"), 13),
            ("salt_mma", include_str!("../device/salt_mma.rs"), 8),
        ] {
            let entries: BTreeSet<_> = source
                .lines()
                .filter_map(|line| line.strip_prefix("pub unsafe fn "))
                .map(|s| s.split('(').next().unwrap())
                .collect();
            assert_eq!(entries.len(), count, "{name}");
            assert_eq!(source.matches("#[kernel]").count(), count, "{name}");
        }
    }
}
