//! Precompiled IMMA tile selection and cache validation (ADR 0201).
//!
//! Every candidate must match the host integer contraction and ordered
//! scale fold bit for bit. The driver, tile inventory, architecture,
//! image digest and shape bucket invalidate stale measurements.
//! The portable reference has only its anchor, so it needs no sweep.
#![allow(dead_code)]

#[cfg(feature = "cuda")]
use std::path::Path;
use std::path::PathBuf;

use tritium_core::GemmShape;

/// Tuned tile parameters for one IMMA launch configuration.
///
/// Serialised into the on-disk cache (`serde`) under the `cuda` feature, so the
/// field names are part of the cache file format — renaming one invalidates older
/// cache files (which is fine: a parse miss falls back to a re-tune). The serde
/// derives are `cuda`-gated because `serde` is a `cuda`-feature dep (the on-disk
/// cache is only wired up when the GPU backend is compiled); the pure tile/key logic
/// stays buildable + testable on cpu-only lanes without it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "cuda", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct TileConfig {
    /// Output rows per block tile (multiple of the `mma` M = 16).
    pub(crate) tile_m: u16,
    /// Output cols per block tile (multiple of the `mma` N = 8).
    pub(crate) tile_n: u16,
    /// Contraction depth per main-loop step (multiple of the `mma` K = 32).
    pub(crate) tile_k: u16,
    /// Warps per block.
    pub(crate) warps: u8,
    /// Reserved layout field. All current precompiled entries use 2.
    pub(crate) stages: u8,
}

impl TileConfig {
    /// One 16 by 8 warp, also available in the reference image.
    pub(crate) const AOT_EQUIVALENT: TileConfig = TileConfig {
        tile_m: 16,
        tile_n: 8,
        tile_k: 32,
        warps: 1,
        stages: 2,
    };

    /// Reject any geometry with no corresponding device function.
    pub(crate) fn is_valid(&self) -> bool {
        native_tiles().any(|(tile, _)| tile == *self)
    }

    /// Threads per block this config launches (`warps · 32`).
    pub(crate) const fn block_threads(&self) -> u32 {
        self.warps as u32 * 32
    }
}

/// Each warp owns one 16 x 8 tile. There is no runtime compiler on
/// this dispatch route. The first entry is the deterministic fallback.
pub(crate) fn native_tiles() -> impl Iterator<Item = (TileConfig, &'static str)> {
    [
        (1, 1, "tq2_0_imma_mpgemm"),
        (1, 2, "imma_m16_n16"),
        (2, 1, "imma_m32_n8"),
        (2, 2, "imma_m32_n16"),
        (4, 2, "imma_m64_n16"),
        (2, 4, "imma_m32_n32"),
        (1, 4, "imma_m16_n32"),
        (4, 1, "imma_m64_n8"),
    ]
    .into_iter()
    .map(|(wm, wn, name)| {
        (
            TileConfig {
                tile_m: wm * 16,
                tile_n: wn * 8,
                tile_k: 32,
                warps: (wm * wn) as u8,
                stages: 2,
            },
            name,
        )
    })
}

/// Ordered inventory. The reference route dispatches only its anchor.
pub(crate) fn candidate_tiles() -> Vec<TileConfig> {
    native_tiles().map(|(tile, _)| tile).collect()
}

/// Coarse shape bucket for cache keying. `N`/`K` are fixed per weight tensor so
/// they key exactly; `M` (token count) varies per call, so it is bucketed by
/// `floor(log2)` — this is also where the decode-vs-prefill crossover (~M=32)
/// lives, so adjacent `M` reuse the same tuned config.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ShapeBucket {
    /// `floor(log2(max(1, M)))` — 0 for M∈{0,1}, 5 at M=32, etc.
    pub(crate) m_log2: u8,
    /// Output channels.
    pub(crate) n: u32,
    /// Input features.
    pub(crate) k: u32,
}

impl ShapeBucket {
    pub(crate) fn from_shape(shape: GemmShape) -> Self {
        let m = shape.m.max(1);
        // floor(log2): bit width minus one. usize::BITS - leading_zeros - 1.
        let m_log2 = (usize::BITS - 1 - m.leading_zeros()) as u8;
        // N/K key the cache as u32; real weight dims are <<4B, but make the
        // assumption explicit rather than silently truncating.
        debug_assert!(
            shape.n <= u32::MAX as usize && shape.k <= u32::MAX as usize,
            "weight dims {}x{} exceed the u32 cache-key range",
            shape.n,
            shape.k
        );
        ShapeBucket {
            m_log2,
            n: shape.n as u32,
            k: shape.k as u32,
        }
    }
}

/// The full cache key: GPU arch (`sm_89`), weight dtype tag (`i2sint8` /
/// `tq2_0`), the shape bucket, and the CUDA/driver version. The version is
/// load-bearing for invalidation — a toolkit/driver bump can change the JIT'd SASS,
/// so a stale tuned cubin must not be reused across it. It is part of the on-disk
/// **filename** (not just a field), so a version change resolves to a different file
/// and the old one is simply ignored.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct CacheKey {
    pub(crate) arch: String,
    pub(crate) dtype: &'static str,
    pub(crate) bucket: ShapeBucket,
    /// The CUDA driver version (`cuDriverGetVersion`, e.g. `13030` for 13.3), the
    /// invalidation axis. Captured by the launcher in `cuda.rs`.
    pub(crate) cuda_version: u32,
}

/// Revision 6 retires runtime-compiled tiles. Never reuse a legacy winner.
pub(crate) const CODEGEN_REV: u32 = 6;

impl CacheKey {
    /// Stable filesystem-safe string form, e.g.
    /// `sm_89-i2sint8-m5-n2560-k2560-cuda13030-r6`. The CUDA version and codegen
    /// revision suffixes mean a driver bump or a codegen change keys a *different*
    /// file, transparently invalidating stale entries.
    pub(crate) fn to_key_string(&self) -> String {
        format!(
            "{}-{}-m{}-n{}-k{}-cuda{}-r{}",
            self.arch,
            self.dtype,
            self.bucket.m_log2,
            self.bucket.n,
            self.bucket.k,
            self.cuda_version,
            CODEGEN_REV
        )
    }
}

/// The on-disk tuned-config record. Carries the winning [`TileConfig`] plus the key
/// fields it was tuned for, so a loaded entry can be cross-checked against the key
/// it is being looked up under (a defence against a corrupt or mis-named file
/// silently feeding a wrong-shape config to the launcher). Only built under the
/// `cuda` feature (it is the serde shape of the cache file).
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct TunedEntry {
    /// Cache-format version. Bumped if the record schema changes; a mismatch is
    /// treated as a cache miss (re-tune) rather than a hard error.
    pub(crate) schema: u32,
    pub(crate) arch: String,
    pub(crate) dtype: String,
    pub(crate) m_log2: u8,
    pub(crate) n: u32,
    pub(crate) k: u32,
    pub(crate) cuda_version: u32,
    /// The winning tile.
    pub(crate) tile: TileConfig,
}

#[cfg(feature = "cuda")]
impl TunedEntry {
    /// Current on-disk schema version. Bump on any breaking record-shape change.
    pub(crate) const SCHEMA: u32 = 1;

    /// Build a record for `key`'s winning `tile`.
    pub(crate) fn new(key: &CacheKey, tile: TileConfig) -> Self {
        TunedEntry {
            schema: Self::SCHEMA,
            arch: key.arch.clone(),
            dtype: key.dtype.to_owned(),
            m_log2: key.bucket.m_log2,
            n: key.bucket.n,
            k: key.bucket.k,
            cuda_version: key.cuda_version,
            tile,
        }
    }

    /// Whether this record was tuned for exactly `key` (schema + every key field).
    /// A loaded record that fails this is ignored (treated as a miss).
    pub(crate) fn matches(&self, key: &CacheKey) -> bool {
        self.schema == Self::SCHEMA
            && self.arch == key.arch
            && self.dtype == key.dtype
            && self.m_log2 == key.bucket.m_log2
            && self.n == key.bucket.n
            && self.k == key.bucket.k
            && self.cuda_version == key.cuda_version
    }
}

/// Path of the on-disk cache file for `key` under `dir`: `<key_string>.json`.
#[cfg(feature = "cuda")]
pub(crate) fn cache_file(dir: &Path, key: &CacheKey) -> PathBuf {
    dir.join(format!("{}.json", key.to_key_string()))
}

/// Load the cached winning tile for `key`, if a valid matching record exists.
///
/// Returns `None` on any miss — file absent, unreadable, malformed JSON, schema
/// mismatch, or a record whose embedded key fields disagree with `key`. A miss is
/// never an error here: the caller re-tunes (or falls back to the AOT-equivalent),
/// so a corrupt cache file degrades to a re-tune, not a launch failure.
#[cfg(feature = "cuda")]
pub(crate) fn load_cached(dir: &Path, key: &CacheKey) -> Option<TileConfig> {
    let path = cache_file(dir, key);
    let bytes = std::fs::read(&path).ok()?;
    let entry: TunedEntry = serde_json::from_slice(&bytes).ok()?;
    if entry.matches(key)
        && entry.tile.is_valid()
        && (key.dtype != "reference-anchor" || entry.tile == TileConfig::AOT_EQUIVALENT)
    {
        Some(entry.tile)
    } else {
        None
    }
}

/// Persist the winning `tile` for `key` under `dir`, creating `dir` if needed.
///
/// The write is atomic-ish: serialise to a temp file in the same directory, then
/// `rename` over the target, so a concurrent reader never observes a half-written
/// file (rename is atomic on the same filesystem). A persistence failure is returned
/// to the caller, which logs-and-continues (an un-cached but correct launch is fine).
///
/// # Errors
/// [`std::io::Error`] if the directory cannot be created or the file cannot be
/// written/renamed.
#[cfg(feature = "cuda")]
pub(crate) fn store_cached(dir: &Path, key: &CacheKey, tile: TileConfig) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let entry = TunedEntry::new(key, tile);
    let json = serde_json::to_vec_pretty(&entry)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    // A process may tune the same shape on multiple worker threads.
    // Never share a writer between concurrent attempts or follow a stale link.
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let tmp = dir.join(format!(
        ".{}.{}.{}.tmp",
        key.to_key_string(),
        std::process::id(),
        SEQUENCE.fetch_add(1, Ordering::Relaxed),
    ));
    let mut file = std::fs::File::create_new(&tmp)?;
    let result = file.write_all(&json);
    drop(file);
    let result = result.and_then(|()| std::fs::rename(&tmp, cache_file(dir, key)));
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// On-disk autotune cache directory: `$XDG_CACHE_HOME/tritium` if set, else
/// `$HOME/.cache/tritium`, else a relative `.cache/tritium` fallback. WF-B
/// persists tuned [`TileConfig`]s here keyed by [`CacheKey::to_key_string`].
pub(crate) fn cache_dir() -> PathBuf {
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
        return PathBuf::from(xdg).join("tritium");
    }
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home).join(".cache").join("tritium");
    }
    PathBuf::from(".cache").join("tritium")
}

/// Outcome of evaluating one candidate tile on the device.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy)]
pub(crate) struct CandidateResult {
    /// Whether the candidate produced a result within the vs-reference tolerance.
    /// A `false` here means the launch geometry is mis-shaped (a correctness bug in
    /// the candidate), so the tile is rejected outright regardless of speed.
    pub(crate) correct: bool,
    /// Median wall-clock seconds over the timing repetitions (lower is better). Only
    /// meaningful when `correct`.
    pub(crate) seconds: f64,
}

/// Run the autotune policy for `key`: consult the on-disk cache, and on a miss run
/// `evaluate` over every [`candidate_tiles`] entry, keep the fastest **correct**
/// one, persist it, and return it.
///
/// `evaluate` is the device-specific half (supplied by `cuda.rs`): given a candidate
/// tile it resolves and launches it on the tuning shape and reports correctness +
/// timing. Keeping it a callback lets all the *policy* (cache I/O, candidate set,
/// winner selection, determinism guarantees) live here and stay unit-testable
/// without a GPU.
///
/// Selection is deterministic: candidates are evaluated in [`candidate_tiles`]
/// order, and ties (equal median time) keep the **earlier** candidate, so the same
/// hardware + shape always yields the same winner. If no candidate is correct (which
/// would indicate a codegen/launch bug, not a tuning outcome), returns
/// [`TileConfig::AOT_EQUIVALENT`] — the guaranteed-correct anchor — without caching
/// it, so the next run re-attempts the search.
///
/// `dir` is the cache directory ([`cache_dir`]). A cache write failure is reported
/// through `on_store_err` (so the caller can log it) but never aborts the launch.
#[cfg(feature = "cuda")]
pub(crate) fn tune_or_load(
    dir: &Path,
    key: &CacheKey,
    mut evaluate: impl FnMut(TileConfig) -> CandidateResult,
    mut on_store_err: impl FnMut(std::io::Error),
) -> TileConfig {
    if let Some(cached) = load_cached(dir, key) {
        return cached;
    }

    let mut best: Option<(TileConfig, f64)> = None;
    for cand in candidate_tiles() {
        let r = evaluate(cand);
        if !r.correct || !r.seconds.is_finite() || r.seconds < 0.0 {
            continue;
        }
        // Strictly-less keeps the earlier candidate on ties (deterministic).
        match best {
            Some((_, t)) if t <= r.seconds => {}
            _ => best = Some((cand, r.seconds)),
        }
    }

    match best {
        Some((winner, _)) => {
            if let Err(e) = store_cached(dir, key, winner) {
                on_store_err(e);
            }
            winner
        }
        // No candidate validated: fall back to the AOT-equivalent anchor without
        // caching, so a transient failure does not poison the cache.
        None => TileConfig::AOT_EQUIVALENT,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m_buckets_by_floor_log2() {
        assert_eq!(
            ShapeBucket::from_shape(GemmShape { m: 0, n: 1, k: 1 }).m_log2,
            0
        );
        assert_eq!(
            ShapeBucket::from_shape(GemmShape { m: 1, n: 1, k: 1 }).m_log2,
            0
        );
        assert_eq!(
            ShapeBucket::from_shape(GemmShape { m: 2, n: 1, k: 1 }).m_log2,
            1
        );
        assert_eq!(
            ShapeBucket::from_shape(GemmShape { m: 31, n: 1, k: 1 }).m_log2,
            4
        );
        assert_eq!(
            ShapeBucket::from_shape(GemmShape { m: 32, n: 1, k: 1 }).m_log2,
            5
        );
        assert_eq!(
            ShapeBucket::from_shape(GemmShape {
                m: 4096,
                n: 1,
                k: 1
            })
            .m_log2,
            12
        );
    }

    /// A representative key for the cache tests.
    fn sample_key() -> CacheKey {
        CacheKey {
            arch: "sm_89".to_owned(),
            dtype: "i2sint8",
            bucket: ShapeBucket::from_shape(GemmShape {
                m: 40,
                n: 2560,
                k: 2560,
            }),
            cuda_version: 13030,
        }
    }

    #[test]
    fn key_string_is_stable() {
        // M=40 → floor(log2)=5; the CUDA version is part of the key string so a
        // driver bump invalidates the on-disk entry.
        assert_eq!(
            sample_key().to_key_string(),
            "sm_89-i2sint8-m5-n2560-k2560-cuda13030-r6"
        );
    }

    #[test]
    fn cuda_version_separates_keys() {
        let mut a = sample_key();
        let mut b = sample_key();
        a.cuda_version = 13030;
        b.cuda_version = 14000;
        assert_ne!(a.to_key_string(), b.to_key_string());
    }

    #[test]
    fn cache_dir_ends_in_tritium() {
        // Process env is global + shared across the test binary, so we don't mutate
        // XDG_CACHE_HOME/HOME here (that would race other tests); just assert the
        // resolved path ends in `tritium` for whichever branch the env selects.
        let dir = cache_dir();
        assert_eq!(dir.file_name().unwrap(), "tritium");
    }

    #[test]
    fn baseline_tile_is_mma_aligned() {
        let t = TileConfig::AOT_EQUIVALENT;
        assert_eq!(t.tile_m % 16, 0);
        assert_eq!(t.tile_n % 8, 0);
        assert_eq!(t.tile_k % 32, 0);
    }

    #[test]
    fn aot_equivalent_is_single_warp_single_subtile() {
        let t = TileConfig::AOT_EQUIVALENT;
        assert!(t.is_valid());
        assert_eq!(t.tile_m, 16);
        assert_eq!(t.tile_n, 8);
        assert_eq!(t.tile_k, 32);
        assert_eq!(t.warps, 1);
        assert_eq!(t.block_threads(), 32);
    }

    #[test]
    fn is_valid_rejects_misaligned_or_empty() {
        let ok = TileConfig::AOT_EQUIVALENT;
        assert!(ok.is_valid());
        // Non-mma-multiple tile dims.
        assert!(!TileConfig { tile_m: 24, ..ok }.is_valid());
        assert!(!TileConfig { tile_n: 12, ..ok }.is_valid());
        assert!(!TileConfig { tile_k: 48, ..ok }.is_valid());
        // The former pipeline settings have no matching device entry.
        assert!(!TileConfig { tile_m: 0, ..ok }.is_valid());
        assert!(!TileConfig { warps: 0, ..ok }.is_valid());
        assert!(!TileConfig { stages: 0, ..ok }.is_valid());
        assert!(!TileConfig { stages: 1, ..ok }.is_valid());
    }

    #[test]
    fn candidate_set_is_unique_and_matches_warp_geometry() {
        let cands = candidate_tiles();
        assert!(!cands.is_empty(), "candidate set must not be empty");
        assert_eq!(
            cands[0],
            TileConfig::AOT_EQUIVALENT,
            "the AOT-equivalent anchor must be first (deterministic tie-break floor)"
        );
        for c in &cands {
            assert!(c.is_valid(), "candidate {c:?} is not a valid tile");
            assert_eq!(u16::from(c.warps), (c.tile_m / 16) * (c.tile_n / 8));
            assert_eq!(cands.iter().filter(|t| *t == c).count(), 1);
            assert!(c.block_threads() <= 256);
            assert_eq!(c.tile_k, 32);
            assert_eq!(c.stages, 2);
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cache_roundtrips_and_versions_invalidate() {
        // Use a unique temp dir so the test never touches the user's real cache and
        // does not race other tests.
        let dir = std::env::temp_dir().join(format!(
            "tritium-autotune-test-{}-{}",
            std::process::id(),
            // Distinct per call within the process.
            line!()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let key = sample_key();
        // Cold: nothing cached yet.
        assert!(load_cached(&dir, &key).is_none());

        let tile = candidate_tiles()[3];
        store_cached(&dir, &key, tile).expect("store cached tile");

        // Wrong K step or warp count must never reach a precompiled entry.
        let mut native = key.clone();
        native.dtype = "oxide-test";
        for invalid in [
            TileConfig { tile_k: 64, ..tile },
            TileConfig { warps: 8, ..tile },
            TileConfig { stages: 3, ..tile },
        ] {
            store_cached(&dir, &native, invalid).unwrap();
            assert_eq!(load_cached(&dir, &native), None);
        }
        native.dtype = "reference-anchor";
        store_cached(&dir, &native, tile).unwrap();
        assert_eq!(load_cached(&dir, &native), None);

        // Warm: the same key reads back the exact tile.
        assert_eq!(load_cached(&dir, &key), Some(tile));

        // A different CUDA version is a different key string → a miss (invalidation).
        let mut bumped = key.clone();
        bumped.cuda_version += 10;
        assert!(
            load_cached(&dir, &bumped).is_none(),
            "a driver-version bump must invalidate the cached entry"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn concurrent_writers_publish_complete_entries() {
        let dir = std::env::temp_dir().join(format!("imma-writers-{}", std::process::id()));
        let key = sample_key();
        let tiles = candidate_tiles();
        let barrier = std::sync::Barrier::new(tiles.len());
        std::thread::scope(|scope| {
            for tile in &tiles {
                scope.spawn(|| {
                    barrier.wait();
                    store_cached(&dir, &key, *tile).unwrap();
                    assert!(tiles.contains(&load_cached(&dir, &key).unwrap()));
                });
            }
        });
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn corrupt_cache_file_is_a_miss_not_an_error() {
        let dir = std::env::temp_dir().join(format!(
            "tritium-autotune-corrupt-{}-{}",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let key = sample_key();
        std::fs::write(cache_file(&dir, &key), b"not valid json {{{").unwrap();
        // A garbage file degrades to a re-tune, never a panic / error.
        assert!(load_cached(&dir, &key).is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn tune_or_load_picks_fastest_correct_and_caches() {
        let dir = std::env::temp_dir().join(format!(
            "tritium-autotune-tune-{}-{}",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let key = sample_key();

        let cands = candidate_tiles();
        assert!(cands.len() >= 3, "need a few candidates for this test");
        // Make the *third* candidate the fastest, the first incorrect (rejected).
        let fast = cands[2];
        let bad = cands[0];
        let winner = tune_or_load(
            &dir,
            &key,
            |c| {
                if c == bad {
                    CandidateResult {
                        correct: false,
                        seconds: 0.0,
                    }
                } else if c == cands[1] {
                    CandidateResult {
                        correct: true,
                        seconds: f64::NAN,
                    }
                } else if c == fast {
                    CandidateResult {
                        correct: true,
                        seconds: 0.1,
                    }
                } else {
                    CandidateResult {
                        correct: true,
                        seconds: 1.0,
                    }
                }
            },
            |e| panic!("unexpected store error: {e}"),
        );
        assert_eq!(
            winner, fast,
            "tuner must pick the fastest correct candidate"
        );
        // It must have been persisted, so a second call reads it back without
        // evaluating anything (the closure would panic if called).
        let again = tune_or_load(
            &dir,
            &key,
            |_| panic!("warm cache must not re-evaluate candidates"),
            |e| panic!("unexpected store error: {e}"),
        );
        assert_eq!(again, fast);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn tune_breaks_ties_toward_earlier_candidate() {
        let dir = std::env::temp_dir().join(format!(
            "tritium-autotune-tie-{}-{}",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let key = sample_key();
        // Every candidate equally fast and correct: the FIRST one wins (the
        // AOT-equivalent anchor), making the search deterministic.
        let winner = tune_or_load(
            &dir,
            &key,
            |_| CandidateResult {
                correct: true,
                seconds: 0.5,
            },
            |_| {},
        );
        assert_eq!(winner, candidate_tiles()[0]);
        assert_eq!(winner, TileConfig::AOT_EQUIVALENT);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn tune_falls_back_when_nothing_correct() {
        let dir = std::env::temp_dir().join(format!(
            "tritium-autotune-nofit-{}-{}",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let key = sample_key();
        let winner = tune_or_load(
            &dir,
            &key,
            |_| CandidateResult {
                correct: false,
                seconds: 0.0,
            },
            |_| {},
        );
        // No candidate validated → the guaranteed-correct anchor, and nothing cached.
        assert_eq!(winner, TileConfig::AOT_EQUIVALENT);
        assert!(
            load_cached(&dir, &key).is_none(),
            "a no-correct-candidate run must not poison the cache"
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}
