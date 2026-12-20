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
    pub kv: u32,
    stripes: [i32; 4],
}

impl Default for Config {
    fn default() -> Self {
        Self {
            warps: [8, 4, 8, 8],
            qkv: 60,
            down: 96,
            proj: 64,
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

    fn valid(self) -> bool {
        self.warps.into_iter().all(|w| matches!(w, 2 | 4 | 8 | 16))
            && self
                .stripes
                .into_iter()
                .all(|s| matches!(s, 0 | 32 | 64 | 128))
            && self.qkv <= 60
            && self.down <= 110
            && self.proj <= 64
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

impl CudaDecodeModel {
    pub(super) fn configure_decode(&mut self) -> Result<(), BackendError> {
        let mode = std::env::var("TRITIUM_DECODE_TUNE").unwrap_or_default();
        let refresh = match mode.as_str() {
            "" | "off" => return Ok(()),
            "load" | "on" => false,
            "refresh" => true,
            _ => {
                return Err(BackendError::InvalidInput(
                    "TRITIUM_DECODE_TUNE expects off, load, on or refresh".into(),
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
            "bitnet-v2-{id:032x}-{}-{}-{}-{}-{}",
            backend::query_driver_version(),
            env!("TRITIUM_DECODE_IMAGE"),
            self.max_ctx,
            self.raw().norm_qkv.is_some(),
            self.head_filter.is_some()
        );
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
        for axis in 0..9 {
            let choices: &[u32] = match axis {
                0..=3 => &[2, 4, 8, 16],
                4 => &[0, 32, 48, 60],
                5 => &[0, 32, 64, 80, 96, 110],
                6 => &[0, 32, 48, 56, 64],
                7 => &[0, 12, 16, 21, 24, 32],
                _ => &[32, 64, 128],
            };
            let anchor = best;
            let mut times = [f32::INFINITY; 4];
            for choice in std::iter::once(None).chain(choices.iter().copied().map(Some)) {
                let mut c = anchor;
                if let Some(v) = choice {
                    match axis {
                        0..=3 => c.warps[axis] = v,
                        4 => c.qkv = v as usize,
                        5 => c.down = v as usize,
                        6 => c.proj = v,
                        7 => c.kv = v,
                        _ => c.stripes = [v as i32; 4],
                    }
                    if c == anchor {
                        continue;
                    }
                }
                self.decode_config = c;
                let graph = self.record_forward(false, true)?;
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
                eprintln!("decode axis={axis} {c:?} correct={correct} ms={scores:?}");
                if !correct {
                    if choice.is_none() {
                        return Err(BackendError::Backend("decode anchor failed replay".into()));
                    }
                    continue;
                }
                if axis == 8 {
                    for i in 0..4 {
                        if scores[i] > 0.0 && scores[i] < times[i] {
                            best.stripes[i] = c.stripes[i];
                            times[i] = scores[i];
                        }
                    }
                } else if scores.iter().sum::<f32>() < times.iter().sum::<f32>() {
                    best = c;
                    times = scores;
                }
            }
        }
        // Recheck the final combination, including per-bucket stripe choices.
        self.decode_config = best;
        let graph = self.record_forward(false, true)?;
        for (&pos, expected) in positions.iter().zip(&reference) {
            if self.probe(&graph, pos)? != *expected {
                return Err(BackendError::Backend(
                    "combined decode plan failed parity".into(),
                ));
            }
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
        let mut samples = [0.0; 5];
        for s in &mut samples {
            let start = event()?;
            for _ in 0..4 {
                graph
                    .launch()
                    .map_err(|e| driver_err("decode timing", &e))?;
            }
            *s = start
                .elapsed_ms(&event()?)
                .map_err(|e| driver_err("decode elapsed", &e))?
                / 4.0;
        }
        samples.sort_by(f32::total_cmp);
        Ok(samples[2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
