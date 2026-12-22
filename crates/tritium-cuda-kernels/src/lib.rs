//! Build-time support for Tritium's CUDA Oxide kernels.
//! Device code lives under device/ and uses a separate, pinned compiler.
//! Host builds never import compiler internals or require a GPU.
use std::path::Path;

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
    fn production_entry_inventories() {
        for (name, source, count) in [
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
