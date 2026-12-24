//! Private storage for verified IMMA tiles and packed decode schedules.
//! The checksum detects accidental edits only.

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    fs,
    io::{self, Read, Write},
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

const MAX_RECORD: usize = 4096;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry<T> {
    key: String,
    config: T,
    checksum: String,
}

// Keep the existing bitnet-joint-v5 serialization and checksum.
fn checksum<T: Serialize>(key: &str, config: &T) -> serde_json::Result<String> {
    let mut hasher = blake3::Hasher::new();
    hasher.update(key.as_bytes());
    hasher.update(&serde_json::to_vec(config)?);
    Ok(hasher.finalize().to_hex().to_string())
}

/// Parse only an exact, bounded record. The caller also validates the
/// candidate against its current device functions and launch limits.
pub(crate) fn load<T: Serialize + DeserializeOwned>(path: &Path, key: &str) -> Option<T> {
    let metadata = fs::symlink_metadata(path).ok()?;
    if !metadata.is_file() || metadata.len() > MAX_RECORD as u64 {
        return None;
    }
    let mut bytes = Vec::new();
    fs::File::open(path)
        .ok()?
        .take(MAX_RECORD as u64 + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() > MAX_RECORD {
        return None;
    }
    let entry: Entry<T> = serde_json::from_slice(&bytes).ok()?;
    (entry.key == key && entry.checksum == checksum(key, &entry.config).ok()?)
        .then_some(entry.config)
}

/// Publish only a complete record. Multiple model builders can independently
/// finish tuning the same shape, including in different threads of one process.
pub(crate) fn store<T: Serialize>(path: &Path, key: &str, config: T) -> io::Result<()> {
    let entry = Entry {
        key: key.to_owned(),
        checksum: checksum(key, &config)?,
        config,
    };
    let bytes = serde_json::to_vec(&entry)?;
    if bytes.len() > MAX_RECORD {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "oversized tuning record",
        ));
    }
    let dir = path.parent().ok_or(io::ErrorKind::InvalidInput)?;
    fs::create_dir_all(dir)?;
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let tmp = dir.join(format!(
        ".tune-{}-{}.tmp",
        std::process::id(),
        SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = fs::File::create_new(&tmp)?;
    let result = file.write_all(&bytes);
    drop(file);
    let result = result.and_then(|()| fs::rename(&tmp, path));
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stale_corrupt_and_oversized_records_leave_a_usable_cache() {
        let dir = std::env::temp_dir().join(format!("tuning-cache-{}", std::process::id()));
        let path = dir.join("a.json");
        store(&path, "a", [3u32, 4]).unwrap();
        assert_eq!(load::<[u32; 2]>(&path, "b"), None);
        assert_eq!(load::<[u32; 2]>(&path, "a"), Some([3, 4]));
        let error = store(&path, "a", "q".repeat(MAX_RECORD)).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert_eq!(load::<[u32; 2]>(&path, "a"), Some([3, 4]));
        assert_eq!(load::<u32>(&dir, "a"), None);
        #[cfg(unix)]
        {
            let link = dir.join("link");
            std::os::unix::fs::symlink(&path, &link).unwrap();
            assert_eq!(load::<[u32; 2]>(&link, "a"), None);
        }
        fs::write(&path, b"{}").unwrap();
        assert_eq!(load::<[u32; 2]>(&path, "a"), None);
        store(&path, "a", [5, 4]).unwrap();
        assert_eq!(load::<[u32; 2]>(&path, "a"), Some([5, 4]));
        fs::remove_dir_all(dir).unwrap();
    }
}
