//! Local, disposable cache of the two uniform routed stacks (ADR 0197).
//! No device code or pointers. The user pins a directory named by the BLAKE3
//! of its index; the checkpoint itself cannot request an external cache.
use super::{EXPERT_STEMS, MultiplaneD2Shape, NnError, Qwen4TernaryCheckpoint, Qwen4TernaryTensor};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use tritium_format::multiplane_d2::pack_d2_planes_b3_into;

type Result<T> = std::result::Result<T, NnError>;
const ABI: &str = "qwen4-p2-g128-b3-52x2-le-v1";
const MAX_BYTES: u64 = 16 << 30;

fn bad(error: impl std::fmt::Display) -> NnError {
    NnError::Backend(format!("Qwen4 expert prepack: {error}"))
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Stamp {
    bytes: u64,
    #[cfg(target_os = "linux")]
    local: (u64, u64, i64, i64, i64, i64),
}

pub(super) fn stamp(f: &File) -> Result<Stamp> {
    let m = f.metadata().map_err(bad)?;
    if !m.is_file() {
        return Err(bad("not a regular file"));
    }
    Ok(Stamp {
        bytes: m.len(),
        #[cfg(target_os = "linux")]
        local: {
            use std::os::unix::fs::MetadataExt;
            (
                m.dev(),
                m.ino(),
                m.ctime(),
                m.ctime_nsec(),
                m.mtime(),
                m.mtime_nsec(),
            )
        },
    })
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Source {
    manifest: String,
    config: String,
    layers: Vec<Stamp>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    source_hash: String,
    packed_hash: String,
    offset: u64,
    len: u64,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Index {
    abi: String,
    source: Source,
    records: Vec<Record>,
}

fn source(c: &Qwen4TernaryCheckpoint) -> Result<Source> {
    if !cfg!(target_os = "linux") {
        return Err(bad("requires Linux file identities"));
    }
    let text = c.text();
    if text.layer_types.len() != 40
        || text.moe.num_experts != 256
        || text.hidden_size != 2048
        || text.moe.moe_intermediate_size != 512
        || c.has_rotations()
        || c.extra_planes.is_some()
        || c.lowrank
        || (0..40).any(|i| {
            c.layer_planes(i) != 2
                || !["gate", "up", "down"]
                    .iter()
                    .all(|p| c.is_q8(i, &format!("mlp.shared_expert.{p}_proj.weight")))
        })
    {
        return Err(bad("expected 40 uniform P2 layers with Q8 shared experts"));
    }
    let digest = |p: PathBuf| -> Result<String> {
        let f = File::open(p).map_err(bad)?;
        if stamp(&f)?.bytes > 4 << 20 {
            return Err(bad("oversized metadata"));
        }
        let mut hasher = blake3::Hasher::new();
        hasher.update_reader(f).map_err(bad)?;
        Ok(hasher.finalize().to_string())
    };
    Ok(Source {
        manifest: digest(c.dir.join("tritium-ternary.json"))?,
        config: digest(c.source.join("config.json"))?,
        layers: c
            .layers
            .iter()
            .map(|f| stamp(&f.file))
            .collect::<Result<_>>()?,
    })
}

pub(super) fn shape(slot: usize) -> MultiplaneD2Shape {
    if slot == 0 {
        MultiplaneD2Shape {
            planes: 2,
            rows: 256 * 1024,
            cols: 2048,
        }
    } else {
        MultiplaneD2Shape {
            planes: 2,
            rows: 256 * 2048,
            cols: 512,
        }
    }
}

fn size(s: MultiplaneD2Shape) -> u64 {
    (s.b3_payload_len(s.rows) + s.b3_scales_len(s.rows) * 2) as u64
}

pub(super) fn pack(
    part: &Qwen4TernaryTensor,
    payload: &mut [u8],
    scales: &mut [u16],
) -> Result<()> {
    let s = part.shape;
    let chunk = 256;
    payload
        .par_chunks_mut(s.b3_payload_len(chunk))
        .zip(scales.par_chunks_mut(s.b3_scales_len(chunk)))
        .enumerate()
        .try_for_each(|(i, (p, d))| {
            let first = i * chunk;
            pack_d2_planes_b3_into(
                s,
                &part.trits_d2,
                &part.scales,
                first,
                chunk.min(s.rows - first),
                p,
                d,
            )
            .map_err(bad)
        })
}

pub(super) struct Cache {
    index: Index,
    data: File,
}

fn validate(idx: &Index, current: &Source, file_len: u64) -> Result<()> {
    if idx.abi != ABI || &idx.source != current || idx.records.len() != 80 {
        return Err(bad("stale source, wrong layout or incomplete index"));
    }
    let mut pos = 0;
    for (i, r) in idx.records.iter().enumerate() {
        if r.offset != pos
            || r.len != size(shape(i % 2))
            || blake3::Hash::from_hex(&r.packed_hash).is_err()
            || blake3::Hash::from_hex(&r.source_hash).is_err()
        {
            return Err(bad("invalid cache record"));
        }
        pos += r.len;
    }
    if pos > MAX_BYTES || pos != file_len {
        return Err(bad("incorrect payload length"));
    }
    Ok(())
}
impl Cache {
    fn open(c: &Qwen4TernaryCheckpoint, dir: &Path) -> Result<Self> {
        let mut bytes = Vec::new();
        File::open(dir.join("index.json"))
            .map_err(bad)?
            .take(1_048_577)
            .read_to_end(&mut bytes)
            .map_err(bad)?;
        let pin = blake3::hash(&bytes).to_string();
        if bytes.len() > 1 << 20 || dir.file_name().and_then(|s| s.to_str()) != Some(pin.as_str()) {
            return Err(bad("untrusted or oversized index"));
        }
        let index: Index = serde_json::from_slice(&bytes).map_err(bad)?;
        let data = File::open(dir.join("experts.b3")).map_err(bad)?;
        validate(&index, &source(c)?, stamp(&data)?.bytes)?;
        Ok(Self { index, data })
    }

    #[cfg(feature = "cuda")]
    pub(super) fn selected(c: &Qwen4TernaryCheckpoint) -> Result<Option<Self>> {
        let Some(dir) = std::env::var_os("TRITIUM_QWEN4_PREPACK") else {
            return Ok(None);
        };
        let dir = Path::new(&dir);
        if !dir.is_absolute() {
            return Err(bad("expected an absolute prepack directory"));
        }
        Self::open(c, dir).map(Some)
    }

    pub(super) fn tensor(&self, layer: usize, slot: usize) -> Result<(Vec<u8>, Vec<u16>)> {
        let s = shape(slot);
        let record = &self.index.records[2 * layer + slot];
        let mut payload = vec![0; s.b3_payload_len(s.rows)];
        let mut bytes = vec![0; 2 * s.b3_scales_len(s.rows)];
        read_verified(&self.data, record, &mut payload, &mut bytes)?;
        let scales = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect();
        Ok((payload, scales))
    }
}

// The producer owns only the verified file reader. A rendezvous lets it
// stage one tensor while the consumer uploads the preceding one on the
// CUDA owner thread. Never queue the whole image, even with partial loads.
#[cfg(any(feature = "cuda", test))]
mod staging {
    use super::*;
    use std::sync::mpsc::{Receiver, sync_channel};
    use std::thread::{self, JoinHandle};

    type Tensor = (Vec<u8>, Vec<u16>);

    pub(in super::super) enum Reader {
        #[cfg(feature = "cuda")]
        Serial(Box<Cache>),
        Overlap(Worker),
    }

    pub(in super::super) struct Worker {
        rx: Option<Receiver<(usize, Result<Tensor>)>>,
        handle: Option<JoinHandle<()>>,
    }

    impl Drop for Worker {
        fn drop(&mut self) {
            // Unblock a producer waiting on a failed or cancelled upload.
            self.rx.take();
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    impl Reader {
        #[cfg(feature = "cuda")]
        pub(in super::super) fn selected(
            c: &Qwen4TernaryCheckpoint,
            layers: usize,
        ) -> Result<Option<Self>> {
            let Some(cache) = Cache::selected(c)? else {
                return Ok(None);
            };
            if std::env::var_os("TRITIUM_QWEN4_PREPACK_OVERLAP").as_deref()
                != Some(std::ffi::OsStr::new("1"))
            {
                return Ok(Some(Self::Serial(Box::new(cache))));
            }
            if layers > cache.index.records.len() / 2 {
                return Err(bad("layer count outside prepack"));
            }
            Self::spawn(layers * 2, move |i| cache.tensor(i / 2, i % 2)).map(Some)
        }

        fn spawn(
            count: usize,
            read: impl Fn(usize) -> Result<Tensor> + Send + 'static,
        ) -> Result<Self> {
            let (tx, rx) = sync_channel(0);
            let handle = thread::Builder::new()
                .name("qwen4-prepack".into())
                .spawn(move || {
                    for i in 0..count {
                        let result = read(i);
                        let failed = result.is_err();
                        if tx.send((i, result)).is_err() || failed {
                            break;
                        }
                    }
                })
                .map_err(bad)?;
            Ok(Self::Overlap(Worker {
                rx: Some(rx),
                handle: Some(handle),
            }))
        }

        pub(in super::super) fn tensor(&self, layer: usize, slot: usize) -> Result<Tensor> {
            match self {
                #[cfg(feature = "cuda")]
                Self::Serial(cache) => cache.tensor(layer, slot),
                Self::Overlap(worker) => {
                    let (i, result) = worker
                        .rx
                        .as_ref()
                        .ok_or_else(|| bad("closed prefetch"))?
                        .recv()
                        .map_err(|_| bad("prefetch worker exited early"))?;
                    if (i / 2, i % 2) != (layer, slot) {
                        return Err(bad("out-of-order expert upload"));
                    }
                    result
                }
            }
        }
    }
    #[test]
    fn preserves_order_and_forwards_the_first_failure() {
        let reader = Reader::spawn(4, |i| {
            if i == 2 {
                return Err(bad("checksum failed"));
            }
            Ok((vec![i as u8], vec![]))
        })
        .unwrap();
        assert_eq!(reader.tensor(0, 0).unwrap().0, vec![0]);
        assert_eq!(reader.tensor(0, 1).unwrap().0, vec![1]);
        assert!(
            reader
                .tensor(1, 0)
                .unwrap_err()
                .to_string()
                .contains("checksum failed")
        );
        assert!(reader.tensor(1, 1).is_err());
    }

    #[test]
    fn early_drop_joins_a_blocked_producer_without_reading_ahead() {
        let count = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let reads = count.clone();
        let reader = Reader::spawn(80, move |_| {
            reads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok((vec![], vec![]))
        })
        .unwrap();
        assert!(reader.tensor(0, 1).is_err());
        drop(reader);
        assert_eq!(count.load(std::sync::atomic::Ordering::SeqCst), 2);
    }
}
#[cfg(feature = "cuda")]
pub(super) use staging::Reader;

fn read_verified(data: &File, record: &Record, payload: &mut [u8], bytes: &mut [u8]) -> Result<()> {
    // Hash the previous chunk while the next positioned read is in flight.
    // Reuse the final output buffer; no whole-image mapping or extra copy.
    const CHUNK: usize = 4 << 20;
    let read = |buf: &mut [u8], offset: usize| {
        super::read_exact_at(data, buf, record.offset + offset as u64).map_err(bad)
    };
    let mut hash = blake3::Hasher::new();
    let mut chunks = payload.chunks_mut(CHUNK);
    let mut previous = chunks.next().ok_or_else(|| bad("empty expert payload"))?;
    read(previous, 0)?;
    let mut offset = previous.len();
    for next in chunks.chain(std::iter::once(bytes)) {
        let (status, ()) = rayon::join(
            || read(next, offset),
            || {
                hash.update(previous);
            },
        );
        status?;
        previous = next;
        offset += previous.len();
    }
    hash.update(previous);
    if hash.finalize().to_string() != record.packed_hash {
        return Err(bad("packed tensor checksum mismatch"));
    }
    Ok(())
}

fn hash_pair(a: &[u8], b: &[u8]) -> String {
    let mut h = blake3::Hasher::new();
    h.update(a);
    h.update(b);
    h.finalize().to_string()
}

fn le_bytes(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn write_image(c: &Qwen4TernaryCheckpoint, dir: &Path) -> Result<Index> {
    let mut index = Index {
        abi: ABI.to_string(),
        source: source(c)?,
        records: Vec::new(),
    };
    let mut f = File::create_new(dir.join("experts.b3")).map_err(bad)?;
    let mut offset = 0;
    for layer in 0..40 {
        for (slot, stem) in EXPERT_STEMS.iter().enumerate() {
            let s = shape(slot);
            let part = c.ternary(layer, stem, s.rows, s.cols)?;
            let mut payload = vec![0; s.b3_payload_len(s.rows)];
            let mut scales = vec![0; s.b3_scales_len(s.rows)];
            pack(&part, &mut payload, &mut scales)?;
            let bytes = le_bytes(&scales);
            let len = size(s);
            if offset + len > MAX_BYTES {
                return Err(bad("cache limit exceeded"));
            }
            f.write_all(&payload).map_err(bad)?;
            f.write_all(&bytes).map_err(bad)?;
            index.records.push(Record {
                source_hash: hash_pair(&part.trits_d2, &le_bytes(&part.scales)),
                packed_hash: hash_pair(&payload, &bytes),
                offset,
                len,
            });
            offset += len;
        }
        eprintln!("packed layer {}/40, {offset} bytes", layer + 1);
    }
    f.sync_all().map_err(bad)?;
    validate(&index, &source(c)?, stamp(&f)?.bytes)?;
    Ok(index)
}

impl Qwen4TernaryCheckpoint {
    /// Compare every cached payload and scale against a fresh pack of the source.
    /// Returns (source read + pack, verified cache read) seconds, excluding comparison.
    /// This measures host preparation only, not CUDA context creation or upload.
    ///
    /// # Errors
    /// Any source, packed-data, metadata, or byte-for-byte mismatch.
    pub fn compare_prepacked_experts(&self, path: &Path) -> Result<(f64, f64)> {
        use std::time::Instant;
        let started = Instant::now();
        let cache = Cache::open(self, path)?;
        let mut cached = started.elapsed().as_secs_f64();
        let mut plain = 0.0;
        for layer in 0..40 {
            for (slot, stem) in EXPERT_STEMS.iter().enumerate() {
                let s = shape(slot);
                let t = Instant::now();
                let part = self.ternary(layer, stem, s.rows, s.cols)?;
                let mut payload = vec![0; s.b3_payload_len(s.rows)];
                let mut scales = vec![0; s.b3_scales_len(s.rows)];
                pack(&part, &mut payload, &mut scales)?;
                plain += t.elapsed().as_secs_f64();
                let t = Instant::now();
                let (other, other_scales) = cache.tensor(layer, slot)?;
                cached += t.elapsed().as_secs_f64();
                if other != payload
                    || other_scales != scales
                    || cache.index.records[2 * layer + slot].source_hash
                        != hash_pair(&part.trits_d2, &le_bytes(&part.scales))
                {
                    return Err(bad(format!("mismatch at layer {layer} {stem}")));
                }
            }
        }
        Ok((plain, cached))
    }

    /// Build the disposable B3 image for a local uniform P2/Q8 model (ADR 0197).
    /// Returns the pinned directory to use for subsequent loads.
    ///
    /// # Errors
    /// Unsupported geometry, changed inputs, corrupt tensors or storage failure.
    pub fn prepack_experts(&self, root: &Path) -> Result<PathBuf> {
        use std::time::SystemTime;
        // Only the Unix block below mutates the builder (owner-only mode).
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        let nonce = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_err(bad)?
            .as_nanos();
        let staging = root.join(format!(".partial-{}-{nonce}", std::process::id()));
        builder.create(&staging).map_err(bad)?;
        let result = (|| {
            let index = write_image(self, &staging)?;
            let bytes = serde_json::to_vec(&index).map_err(bad)?;
            let pin = blake3::hash(&bytes).to_string();
            let mut f = File::create_new(staging.join("index.json")).map_err(bad)?;
            f.write_all(&bytes).map_err(bad)?;
            f.sync_all().map_err(bad)?;
            drop(f);
            let checked = staging.join(&pin);
            builder.create(&checked).map_err(bad)?;
            for file in ["index.json", "experts.b3"] {
                fs::rename(staging.join(file), checked.join(file)).map_err(bad)?;
            }
            self.verify_prepacked_experts(&checked)?;
            let dest = root.join(pin);
            if dest.try_exists().map_err(bad)? {
                return Err(bad("image already exists"));
            }
            fs::rename(&checked, &dest).map_err(bad)?;
            Ok(dest)
        })();
        let _ = fs::remove_dir_all(staging);
        result
    }

    /// Read and verify every packed expert tensor without creating a GPU context.
    ///
    /// # Errors
    /// Stale source, mismatched identity, corrupt index or payload.
    pub fn verify_prepacked_experts(&self, path: &Path) -> Result<()> {
        let cache = Cache::open(self, path)?;
        for i in 0..80 {
            cache.tensor(i / 2, i % 2)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_wrong_layout_stale_and_incomplete_images() {
        let source = || Source {
            manifest: "m".into(),
            config: "c".into(),
            layers: vec![],
        };
        let mut index = Index {
            abi: ABI.into(),
            source: source(),
            records: vec![],
        };
        let mut end = 0;
        for i in 0..80 {
            let len = size(shape(i % 2));
            index.records.push(Record {
                source_hash: "a".repeat(64),
                packed_hash: "b".repeat(64),
                offset: end,
                len,
            });
            end += len;
        }
        assert_eq!(end, 14_092_861_440);
        validate(&index, &source(), end).unwrap();
        for n in [0, end - 1, end + 1] {
            assert!(validate(&index, &source(), n).is_err());
        }
        let mut stale = source();
        stale.config.push('x');
        assert!(validate(&index, &stale, end).is_err());
        index.records.swap(0, 1);
        assert!(validate(&index, &source(), end).is_err());
        index.records.swap(0, 1);
        index.records[79].offset = u64::MAX;
        assert!(validate(&index, &source(), end).is_err());
        index.records.pop();
        assert!(validate(&index, &source(), end).is_err());
    }

    #[test]
    fn parallel_chunks_are_identical_to_scalar_d2_for_tail_rows() {
        let s = MultiplaneD2Shape::new(2, 259, 512).unwrap();
        let tensor = Qwen4TernaryTensor {
            shape: s,
            trits_d2: [0x24, 0x92, 0x49, 0x55]
                .into_iter()
                .cycle()
                .take(s.d2_len())
                .collect(),
            scales: [0x3c00, 0xb800, 0, 0x4000]
                .into_iter()
                .cycle()
                .take(s.scales_len())
                .collect(),
        };
        let mut a = vec![0; s.b3_payload_len(s.rows)];
        let mut b = vec![0; s.b3_scales_len(s.rows)];
        let mut expected_a = a.clone();
        let mut expected_b = b.clone();
        pack_d2_planes_b3_into(
            s,
            &tensor.trits_d2,
            &tensor.scales,
            0,
            s.rows,
            &mut expected_a,
            &mut expected_b,
        )
        .unwrap();
        pack(&tensor, &mut a, &mut b).unwrap();
        assert_eq!(a, expected_a);
        assert_eq!(b, expected_b);
    }

    #[test]
    fn multi_chunk_read_checks_payload_scales_and_short_reads() {
        let path = std::env::temp_dir().join(format!("tritium-b3-{}", std::process::id()));
        let mut bytes = vec![7u8; (4 << 20) + 19];
        let record = Record {
            source_hash: String::new(),
            packed_hash: hash_pair(&bytes[3..], &[]),
            offset: 3,
            len: bytes.len() as u64 - 3,
        };
        let mut payload = vec![0; bytes.len() - 7];
        let mut scales = [0; 4];
        let mut f = File::options()
            .write(true)
            .read(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        f.write_all(&bytes).unwrap();
        read_verified(&f, &record, &mut payload, &mut scales).unwrap();
        assert_eq!(scales, [7; 4]);
        for index in [4, bytes.len() - 1] {
            use std::io::Seek;
            bytes[index] ^= 1;
            f.rewind().unwrap();
            f.write_all(&bytes).unwrap();
            assert!(read_verified(&f, &record, &mut payload, &mut scales).is_err());
            bytes[index] ^= 1;
        }
        f.set_len(100).unwrap();
        assert!(read_verified(&f, &record, &mut payload, &mut scales).is_err());
        drop(f);
        fs::remove_file(path).unwrap();
    }
}
