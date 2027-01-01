//! Build-time support for Tritium's CUDA Oxide kernels.
//! Device code lives under device/ and uses a separate, pinned compiler.
//! Host builds never import compiler internals or require a GPU.
use std::path::Path;

// Cargo can reuse older include_str! inputs when two worktrees share a build
// directory. Track the checkout root and, for builds mounted at a fixed path,
// the release source identity. Neither value selects a digest or enters PTX.
const _: Option<&str> = option_env!("TRITIUM_KERNEL_WORKSPACE");
const _: Option<&str> = option_env!("TRITIUM_SOURCE_ID");

/// Pinned module names and retired override names rejected by the consumer.
#[doc(hidden)]
pub const MODULES: &str = include_str!("../modules.txt");

/// Device source for offline geometry and entry-point conformance tests.
#[doc(hidden)]
pub const GENERAL_SOURCE: &str = include_str!("../device/general.rs");

/// Digests for the Turing distribution with split MMA fragments.
#[doc(hidden)]
pub const SM75_PINS: &str = include_str!("../sm_75.b3");

/// Digests for the forward-compatible Ampere PTX distribution.
#[doc(hidden)]
pub const SM80_PINS: &str = include_str!("../sm_80.b3");

/// Ada images with the same ordered module inventory as the portable targets.
#[doc(hidden)]
pub const SM89_PINS: &str = include_str!("../sm_89.b3");

/// Verify one module against the pin for the selected target.
///
/// # Panics
/// Fails the build on an unreadable, unexpected or unwritable image.
pub fn embed_image(out: &Path, name: &str, path: &Path, digest: &str) {
    println!("cargo:rerun-if-changed={}", path.display());
    let bytes = std::fs::read(path).expect("read Oxide image");
    let actual = blake3::hash(&bytes).to_hex();
    assert!(digest == actual.as_str(), "unrecognized {name} ABI");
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
        for pins in [super::SM75_PINS, super::SM80_PINS, super::SM89_PINS] {
            assert_eq!(pins.lines().count(), modules.len());
            let mut modules = modules.clone();
            for (line, decl) in pins.lines().zip(super::MODULES.lines()) {
                assert_eq!(
                    line.split_once(' ').unwrap().0,
                    decl.split_once(' ').unwrap().0
                );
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
            ("decode", include_str!("../device/decode.rs"), 22),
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
            ("qsa_half", include_str!("../device/qsa_half.rs"), 14),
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
