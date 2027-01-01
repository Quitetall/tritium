//! Optional single-slot encrypted disk cache. The complete token prefix is
//! authenticated together with its model identity and conversation scope.
use super::*;
use ring::aead::{Aad, CHACHA20_POLY1305, LessSafeKey, Nonce, UnboundKey};
use std::{
    fs,
    io::{self, Read, Write},
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    path::PathBuf,
};

pub(super) struct Cache {
    file: PathBuf,
    key: LessSafeKey,
    binding: [u8; 32],
}

impl Cache {
    pub(super) fn open(ckpt: &Qwen4TernaryCheckpoint, context: usize) -> io::Result<Option<Self>> {
        let Some(root) = std::env::var_os("TRITIUM_QWEN4_SNAPSHOT_DIR") else {
            return Ok(None);
        };
        let available = fs::read_to_string("/proc/meminfo")?
            .lines()
            .find_map(|line| {
                line.strip_prefix("MemAvailable:")?
                    .split_whitespace()
                    .next()?
                    .parse::<u64>()
                    .ok()
            })
            .unwrap_or(0);
        if available < 8 * 1024 * 1024 {
            return Err(io::Error::other("insufficient host memory for snapshots"));
        }
        let root = PathBuf::from(root);
        let meta = fs::symlink_metadata(&root)?;
        if !root.is_absolute()
            || !meta.is_dir()
            || meta.mode() & 0o077 != 0
            || context > 32768
            || crate::identify::kv_mode().is_some()
            || std::env::var("TRITIUM_QWEN4_ELASTIC").as_deref() == Ok("1")
            || std::env::var_os("TRITIUM_QWEN4_MTP_PROFILE").is_some()
            || !ckpt.dir().join("ple-t2.safetensors").is_file()
        {
            return Err(io::Error::other(
                "snapshots require private directory, T2, <=32K and no draft",
            ));
        }
        let raw = std::env::var("TRITIUM_QWEN4_SNAPSHOT_KEY")
            .ok()
            .and_then(|s| blake3::Hash::from_hex(s).ok())
            .ok_or_else(|| io::Error::other("snapshot key requires 32 random bytes as hex"))?;
        let key = LessSafeKey::new(
            UnboundKey::new(&CHACHA20_POLY1305, raw.as_bytes())
                .map_err(|_| io::Error::other("snapshot key"))?,
        );
        let mut hash = blake3::Hasher::new();
        hash.update(b"q4-sequence-v1")
            .update(&context.to_le_bytes());
        let mut paths = fs::read_dir(ckpt.dir())?
            .map(|e| e.map(|e| e.path()))
            .collect::<io::Result<Vec<_>>>()?;
        paths.sort();
        paths.extend(
            [
                "config.json",
                "generation_config.json",
                "tokenizer-compat/tokenizer.json",
                "tokenizer-compat/tokenizer_config.json",
                "tokenizer-compat/chat_template.jinja",
            ]
            .map(|p| ckpt.source().join(p)),
        );
        paths.push(std::env::current_exe()?);
        for p in paths {
            let meta = p.metadata()?;
            if !meta.is_file() {
                return Err(io::Error::other("expected flat checkpoint directory"));
            }
            hash.update(p.as_os_str().as_encoded_bytes())
                .update(&meta.len().to_le_bytes());
            io::copy(&mut fs::File::open(p)?, &mut hash)?;
        }
        Ok(Some(Self {
            file: root.join("qwen4.slot"),
            key,
            binding: *hash.finalize().as_bytes(),
        }))
    }

    fn aad(&self, owner: &[u8; 32]) -> Aad<[u8; 32]> {
        Aad::from(*blake3::keyed_hash(&self.binding, owner).as_bytes())
    }

    pub(super) fn save(
        &self,
        owner: &[u8; 32],
        tokens: &[u32],
        mut state: Vec<u8>,
    ) -> io::Result<()> {
        for t in tokens {
            state.extend(t.to_le_bytes());
        }
        state.extend((tokens.len() as u64).to_le_bytes());
        let nonce = ring::rand::generate::<[u8; 12]>(&ring::rand::SystemRandom::new())
            .map_err(|_| io::Error::other("snapshot nonce"))?
            .expose();
        self.key
            .seal_in_place_append_tag(
                Nonce::assume_unique_for_key(nonce),
                self.aad(owner),
                &mut state,
            )
            .map_err(|_| io::Error::other("snapshot encryption"))?;
        let tmp = self
            .file
            .with_extension(format!("{}.tmp", std::process::id()));
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp)?;
        let result = (|| {
            f.write_all(&nonce)?;
            f.write_all(&state)?;
            f.sync_all()?;
            fs::rename(&tmp, &self.file)
        })();
        if result.is_err() {
            let _ = fs::remove_file(tmp);
        }
        result
    }

    pub(super) fn read(&self, owner: &[u8; 32], prompt: &[u32]) -> Option<(usize, Vec<u8>)> {
        let meta = fs::symlink_metadata(&self.file).ok()?;
        if !meta.is_file() || meta.len() > 2 << 30 || meta.len() < 36 {
            return None;
        }
        let mut f = fs::File::open(&self.file).ok()?;
        let mut nonce = [0; 12];
        f.read_exact(&mut nonce).ok()?;
        let mut data = vec![0; meta.len() as usize - 12];
        f.read_exact(&mut data).ok()?;
        let plain = self
            .key
            .open_in_place(
                Nonce::assume_unique_for_key(nonce),
                self.aad(owner),
                &mut data,
            )
            .ok()?;
        let n = u64::from_le_bytes(plain.last_chunk::<8>().copied()?) as usize;
        if n == 0 || n >= prompt.len() {
            return None;
        }
        let size = plain.len().checked_sub(n.checked_mul(4)?.checked_add(8)?)?;
        if !plain[size..size + n * 4]
            .iter()
            .copied()
            .eq(prompt[..n].iter().flat_map(|x| x.to_le_bytes()))
        {
            return None;
        }
        data.truncate(size);
        Some((n, data))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_modified_or_misbound_sequence() {
        let file = std::env::temp_dir().join(format!("tritium-snap-{}", std::process::id()));
        assert!(!file.exists());
        let mut cache = Cache {
            file,
            key: LessSafeKey::new(UnboundKey::new(&CHACHA20_POLY1305, &[1; 32]).unwrap()),
            binding: [2; 32],
        };
        let owner = [3; 32];
        cache.save(&owner, &[1, 2], vec![5, 6, 7]).unwrap();
        assert_eq!(cache.read(&owner, &[1, 2, 3]), Some((2, vec![5, 6, 7])));
        assert!(cache.read(&owner, &[1, 2]).is_none());
        assert!(cache.read(&owner, &[1, 4, 3]).is_none());
        assert!(cache.read(&[4; 32], &[1, 2, 3]).is_none());
        cache.binding[0] ^= 1;
        assert!(cache.read(&owner, &[1, 2, 3]).is_none());
        cache.binding[0] ^= 1;
        let mut data = fs::read(&cache.file).unwrap();
        data[13] ^= 1;
        fs::write(&cache.file, data).unwrap();
        assert!(cache.read(&owner, &[1, 2, 3]).is_none());
        fs::remove_file(cache.file).unwrap();
    }
}
