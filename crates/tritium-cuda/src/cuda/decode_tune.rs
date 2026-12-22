//! Opt-in tuning for the packed BitNet target. All probes run before the
//! first prefill on an empty cache. No request tokens enter the cache file.
use super::*;
use serde::{Deserialize, Serialize};
use std::{fs, path::Path};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Config {
    // QKV, gate/up, output, down. One warp owns one row.
    pub warps: [u32; 4],
    pub qkv: usize,
    pub down: usize,
    pub proj: u32,
    // 32 KiB gate/up chunks deferred to the immediately preceding norm.
    pub late: usize,
    pub kv: u32,
    pub(super) stripes: [i32; 4],
}

impl Default for Config {
    fn default() -> Self {
        Self {
            warps: [8, 4, 8, 8],
            qkv: 60,
            down: 96,
            proj: 64,
            late: 0,
            kv: 21,
            stripes: [0; 4],
        }
    }
}

fn bucket(len: usize) -> usize {
    match len {
        0..=64 => 0,
        65..=127 => 1,
        128..=255 => 2,
        _ => 3,
    }
}

impl Config {
    pub(super) fn columns(self, len: usize) -> i32 {
        self.stripes[bucket(len)]
    }

    // The first ten 128 KiB CTAs service the output projection.
    pub(super) fn early_gate(self) -> usize {
        self.proj.saturating_sub(10) as usize * 4
    }

    fn split(proj: u32) -> Self {
        let mut plan = Self {
            proj,
            ..Self::default()
        };
        plan.late = 216 - plan.early_gate();
        plan
    }

    fn valid(self) -> bool {
        self.warps.into_iter().all(|w| matches!(w, 2 | 4 | 8 | 16))
            && self
                .stripes
                .into_iter()
                .all(|s| matches!(s, 0 | 32 | 64 | 128))
            && self.qkv <= 60
            && self.down <= 110
            && self.proj <= 64
            && self.late <= 216
            && self.early_gate() + self.late <= 216
            && self.kv <= 32
    }
}

#[derive(Serialize, Deserialize)]
struct Entry {
    key: String,
    config: Config,
}

fn cached(path: &Path, key: &str) -> Option<Config> {
    let e: Entry = serde_json::from_slice(&fs::read(path).ok()?).ok()?;
    (e.key == key && e.config.valid()).then_some(e.config)
}
fn save(path: &Path, key: String, config: Config) -> std::io::Result<()> {
    use std::io::Write;
    fs::create_dir_all(path.parent().expect("cache directory"))?;
    let tmp = path.with_extension(format!(
        "{}-{:?}.tmp",
        std::process::id(),
        std::thread::current().id()
    ));
    let mut file = fs::File::create_new(&tmp)?;
    let result = (|| {
        file.write_all(&serde_json::to_vec(&Entry { key, config })?)?;
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

// Keep graph-wide choices together. A stripe selected for one projection
// plan cannot be combined with the measured time of a different plan.
fn select(mut c: Config, trials: &[(i32, [f32; 4])]) -> Option<(Config, f32)> {
    if trials.is_empty() {
        return None;
    }
    let mut total = 0.0;
    for i in 0..4 {
        let (width, times) = trials.iter().min_by(|a, b| a.1[i].total_cmp(&b.1[i]))?;
        c.stripes[i] = if times[i] == 0.0 { 0 } else { *width };
        total += times[i];
    }
    Some((c, total))
}

fn schedules(anchor: Config, stage: usize) -> Vec<Config> {
    let anchor = Config {
        stripes: [0; 4],
        ..anchor
    };
    let mut plans = vec![anchor];
    let mut add = |c: Config| {
        if c.valid() && !plans.contains(&c) {
            plans.push(c);
        }
    };
    match stage {
        0 => {
            // Seed with complete schedules, including the previous Ada winner.
            for warps in [
                [4; 4],
                [16, 4, 4, 8],
                [4, 8, 4, 8],
                [4, 4, 8, 4],
                [8, 8, 4, 4],
            ] {
                for (qkv, down, proj, kv) in [(48, 64, 56, 16), (0, 64, 64, 24), (60, 96, 64, 21)] {
                    add(Config {
                        warps,
                        qkv,
                        down,
                        proj,
                        kv,
                        ..anchor
                    });
                }
            }
        }
        1 => {
            // Attention CTAs compete with projection prefetch for SMs and L2.
            for proj in [10, 32, 40, 48, 56] {
                let late = Config::split(proj).late;
                add(Config {
                    proj,
                    late,
                    ..anchor
                });
            }
            for proj in [0, 32, 48, 56, 64] {
                for kv in [0, 12, 16, 21, 24, 32] {
                    add(Config {
                        proj,
                        kv,
                        late: 0,
                        ..anchor
                    });
                }
            }
        }
        _ => {
            for site in 0..4 {
                for w in [2, 4, 8, 16] {
                    let mut c = anchor;
                    c.warps[site] = w;
                    add(c);
                }
            }
            for qkv in [0, 32, 48, 60] {
                for down in [0, 32, 64, 80, 96, 110] {
                    add(Config {
                        qkv,
                        down,
                        ..anchor
                    });
                }
            }
        }
    }
    plans
}

impl CudaDecodeModel {
    pub(super) fn configure_decode(&mut self) -> Result<(), BackendError> {
        let mode = std::env::var("TRITIUM_DECODE_TUNE").unwrap_or_default();
        let refresh = match mode.as_str() {
            "split" => {
                self.decode_config = Config::split(48);
                return Ok(());
            }
            "" | "off" => return Ok(()),
            "load" | "on" => false,
            "refresh" => true,
            _ => {
                return Err(BackendError::InvalidInput(
                    "TRITIUM_DECODE_TUNE expects off, split, load, on or refresh".into(),
                ));
            }
        };
        let uuid = self
            .cap_stream
            .context()
            .uuid()
            .map_err(|e| driver_err("decode GPU UUID", &e))?;
        let id = u128::from_ne_bytes(uuid.bytes.map(|b| b as u8));
        let key = format!(
            "bitnet-joint-v3-{id:032x}-{}-{}-{}-{}-{}",
            backend::query_driver_version(),
            env!("TRITIUM_DECODE_IMAGE"),
            self.max_ctx,
            self.raw().norm_qkv.is_some(),
            self.head_filter.is_some()
        );
        let key = if self.experiments == Experiments::default() {
            key
        } else {
            format!("{key}-{}", self.experiments.bits())
        };
        let path = cache_dir().join(format!("{key}.json"));
        if !refresh && let Some(c) = cached(&path, &key) {
            self.decode_config = c;
            eprintln!("decode cache hit {c:?}");
            return Ok(());
        }
        // In particular, never overwrite a prefix from an interleaved eager call.
        if mode == "load" || self.cache_len != 0 || self.max_ctx < 256 {
            return Ok(());
        }
        self.decode_config = Config::default();
        let result = self.sweep();
        self.decode_config = Config::default();
        let best = result?;
        eprintln!("decode winner {best:?}");
        self.decode_config = best;
        if let Err(e) = save(&path, key, best) {
            eprintln!("decode cache write failed: {e}");
        }
        Ok(())
    }

    fn sweep(&mut self) -> Result<Config, BackendError> {
        // Probe the real weights with a synthetic token. KV arenas are zero
        // initialized and every probe overwrites only uncommitted rows.
        let mut best = Config::default();
        let mut positions = vec![31, 95, 159, 223];
        if self.max_ctx > 383 {
            positions.push(383);
        }
        let graph = self.record_forward(false, true)?;
        // Establish the same committed-looking prefix before every comparison.
        for &pos in &positions {
            self.probe(&graph, pos)?;
        }
        let reference: Vec<_> = positions
            .iter()
            .map(|&pos| self.probe(&graph, pos))
            .collect::<Result<_, _>>()?;
        drop(graph);
        // Each candidate captures the projection geometry and budgets
        // once. Replay it with all stripe widths and rank the resulting
        // *joint* schedule, including interactions across the layers.
        let mut finalists = vec![
            Config {
                warps: [4; 4],
                qkv: 48,
                down: 64,
                proj: 56,
                late: 0,
                kv: 16,
                stripes: [32, 0, 64, 64],
            },
            best,
        ];
        for stage in 0..3 {
            let mut fastest = f32::INFINITY;
            let anchor = best;
            for c in schedules(anchor, stage) {
                self.decode_config = c;
                let graph = self.record_forward(false, true)?;
                let mut trials = Vec::new();
                for width in [0, 32, 64, 128] {
                    self.decode_config.stripes = [width; 4];
                    let mut scores = [0.0; 4];
                    let mut correct = true;
                    for (&pos, expected) in positions.iter().zip(&reference) {
                        if self.probe(&graph, pos)? != *expected {
                            correct = false;
                            break;
                        }
                        let ms = self.time_graph(&graph)?;
                        if !ms.is_finite() || ms <= 0.0 {
                            correct = false;
                            break;
                        }
                        scores[bucket(pos + 1)] += ms;
                    }
                    eprintln!(
                        "joint stage={stage} {c:?} width={width} correct={correct} ms={scores:?}"
                    );
                    if correct {
                        trials.push((width, scores));
                    }
                }
                if let Some((candidate, score)) = select(c, &trials)
                    && score < fastest
                {
                    best = candidate;
                    fastest = score;
                }
            }
            if !fastest.is_finite() {
                return Err(BackendError::Backend("no valid decode schedule".into()));
            }
            if !finalists.contains(&best) {
                finalists.push(best);
            }
        }
        // Short independent measurements can overfit noise. Retest complete
        // plans in both orders, including the original and prior Ada plans.
        let mut scores = vec![0.0f32; finalists.len()];
        for index in (0..finalists.len()).chain((0..finalists.len()).rev()) {
            self.decode_config = finalists[index];
            let graph = self.record_forward(false, true)?;
            for (&pos, expected) in positions.iter().zip(&reference) {
                if self.probe(&graph, pos)? != *expected {
                    scores[index] = f32::INFINITY;
                    break;
                }
                let ms = self.time_graph(&graph)?;
                if !ms.is_finite() || ms <= 0.0 {
                    scores[index] = f32::INFINITY;
                    break;
                }
                scores[index] += ms;
            }
        }
        let mut fastest = f32::INFINITY;
        for (candidate, score) in finalists.into_iter().zip(scores) {
            eprintln!("decode finalist {candidate:?} total_ms={score}");
            if score < fastest {
                best = candidate;
                fastest = score;
            }
        }
        if !fastest.is_finite() {
            return Err(BackendError::Backend(
                "combined decode plan failed parity".into(),
            ));
        }
        Ok(best)
    }

    fn probe(&mut self, graph: &CudaGraph, pos: usize) -> Result<Vec<u32>, BackendError> {
        let ctrl = [
            1,
            pos as i32,
            pos as i32,
            self.decode_config.columns(pos + 1),
        ];
        self.cap_stream
            .memcpy_htod(&ctrl, &mut self.d_ctrl)
            .map_err(|e| driver_err("decode probe ctrl", &e))?;
        graph.launch().map_err(|e| driver_err("decode probe", &e))?;
        let hidden = self
            .cap_stream
            .clone_dtoh(&self.d_x)
            .map_err(|e| driver_err("decode probe read", &e))?;
        self.cap_stream
            .synchronize()
            .map_err(|e| driver_err("decode probe sync", &e))?;
        Ok(hidden.into_iter().map(f32::to_bits).collect())
    }

    fn time_graph(&self, graph: &CudaGraph) -> Result<f32, BackendError> {
        let event = || {
            self.cap_stream
                .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
                .map_err(|e| driver_err("decode event", &e))
        };
        let mut samples = [0.0; 3];
        for s in &mut samples {
            let start = event()?;
            for _ in 0..3 {
                graph
                    .launch()
                    .map_err(|e| driver_err("decode timing", &e))?;
            }
            *s = start
                .elapsed_ms(&event()?)
                .map_err(|e| driver_err("decode elapsed", &e))?
                / 3.0;
        }
        samples.sort_by(f32::total_cmp);
        Ok(samples[1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn joint_search_keeps_projection_and_stripe_scores_together() {
        let base = Config::default();
        let plans = schedules(base, 0);
        assert!(
            plans
                .iter()
                .any(|c| c.warps != base.warps && c.proj != base.proj && c.kv != base.kv)
        );
        for stage in 0..3 {
            let all = schedules(base, stage);
            for (i, plan) in all.iter().enumerate() {
                assert!(plan.valid());
                assert!(!all[..i].contains(plan));
            }
        }
        let (selected, score) = select(
            plans[1],
            &[
                (32, [1., 3., 4., 0.]),
                (64, [2., 2., 5., 0.]),
                (128, [4., 5., 1., 0.]),
            ],
        )
        .unwrap();
        assert_eq!(
            selected,
            Config {
                stripes: [32, 64, 128, 0],
                ..plans[1]
            }
        );
        assert_eq!(score, 4.);
        assert_eq!(select(base, &[]), None);
    }

    #[test]
    fn split_covers_gate_once() {
        for proj in 10..=64 {
            let c = Config::split(proj);
            assert!(c.valid());
            assert_eq!(c.early_gate() + c.late, 13824 * 512 / 32768);
        }
    }

    #[test]
    fn stripe_boundaries() {
        let c = Config {
            stripes: [32, 64, 128, 0],
            ..Config::default()
        };
        for (n, w) in [
            (1, 32),
            (64, 32),
            (65, 64),
            (127, 64),
            (128, 128),
            (255, 128),
            (256, 0),
            (4096, 0),
        ] {
            assert_eq!(c.columns(n), w);
        }
    }
    #[test]
    fn decode_cache_rejects_stale_or_unsafe_entries() {
        let dir = std::env::temp_dir().join(format!("decode-tune-{}", std::process::id()));
        let path = dir.join("entry.json");
        let c = Config::default();
        save(&path, "gpu".into(), c).unwrap();
        assert_eq!(cached(&path, "gpu"), Some(c));
        assert_eq!(cached(&path, "other"), None);
        for bad in [
            Config {
                warps: [8, 0, 8, 8],
                ..c
            },
            Config { proj: 65, ..c },
            Config { late: 1, ..c },
            Config {
                late: usize::MAX,
                ..c
            },
            Config {
                stripes: [96; 4],
                ..c
            },
            Config { down: 111, ..c },
            Config { kv: 33, ..c },
            Config { qkv: 61, ..c },
        ] {
            save(&path, "gpu".into(), bad).unwrap();
            assert_eq!(cached(&path, "gpu"), None);
        }
        fs::write(&path, "truncated").unwrap();
        assert_eq!(cached(&path, "gpu"), None);
        fs::remove_file(path).unwrap();
        fs::remove_dir(dir).unwrap();
    }
}
