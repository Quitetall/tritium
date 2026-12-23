//! Cached tuning for the packed BitNet target. All probes run before the
//! first prefill on an empty cache. No request tokens enter the cache file.
use super::*;
use serde::{Deserialize, Serialize};
use std::{fs, io::Read, path::Path};

const CACHE: &str = "bitnet-joint-v5";

/// No large hashing pass on a cold default or disabled run.
pub(super) fn needs_identity() -> bool {
    match std::env::var("TRITIUM_DECODE_TUNE")
        .as_deref()
        .unwrap_or("")
    {
        "on" | "refresh" => true,
        "" | "load" => cache_dir().join(CACHE).is_dir(),
        _ => false,
    }
}

/// Hash model inputs on the host. Projection payloads are folded in while
/// packing five-trit rows, without any additional device transfers.
pub(super) fn weights(spec: &DecodeModelSpec<'_>) -> Box<blake3::Hasher> {
    let mut h = Box::new(blake3::Hasher::new());
    let mut feed = |v: &[f32]| {
        h.update(&(v.len() as u64).to_le_bytes());
        h.update(bytemuck::cast_slice(v));
    };
    feed(&[spec.rms_eps, spec.rope_theta]);
    feed(spec.token_embd);
    feed(spec.output_norm);
    for l in &spec.layers {
        for v in [
            l.attn_norm,
            l.attn_sub_norm,
            l.ffn_norm,
            l.ffn_sub_norm,
            l.q.scales,
            l.k.scales,
            l.v.scales,
            l.o.scales,
            l.gate.scales,
            l.up.scales,
            l.down.scales,
        ] {
            feed(v);
        }
    }
    h
}

/// A missing bucket never inherits a short-context geometry. Limit the
/// longest cases to the finalists to bound cold-start calibration cost.
fn probes(capacity: usize, finals: bool) -> Vec<usize> {
    let mut positions = vec![31, 95, 159, 223, 383];
    if finals {
        positions.extend([63, 126, 127, 254, 255, 1023, 2047, 4095]);
        if capacity > 256 {
            positions.push(capacity - 1);
        }
    }
    positions.retain(|&p| p < capacity);
    positions.sort_unstable();
    positions.dedup();
    positions
}

fn ctrl_at(pos: usize, columns: i32) -> [i32; CHAIN_START] {
    let mut ctrl = [0; CHAIN_START];
    ctrl[..5].copy_from_slice(&[1, pos as i32, pos as i32, columns, -1]);
    ctrl
}

// A single fixed activation does not predict refinement work on generated
// histories. Start each replay from position zero, and never read a user
// prompt or an expected continuation from a benchmark. Keep control words
// identical to launch_first with no early stop.
const CHAIN_PROBES: [i32; 3] = [32, 1024, 65536];
const STEPS: usize = 24;
const _: () = assert!(STEPS > 0 && STEPS <= DRAFT_CHAIN_MAX);

fn chain_header(token: i32, config: Config) -> [i32; CHAIN_START] {
    let mut header = ctrl_at(0, config.columns(1));
    header[0] = token;
    header[4] = 0;
    header[5] = -1;
    header[7..].copy_from_slice(&config.stripes);
    header
}

fn matches_chain(ctrl: &[i32], expected: &[i32]) -> bool {
    expected.len() == STEPS
        && ctrl.len() >= CHAIN_START + STEPS
        && ctrl[0] == expected[STEPS - 1]
        && ctrl[1] == STEPS as i32
        && ctrl[2] == STEPS as i32
        && ctrl[4] == STEPS as i32
        && ctrl[6] == 0
        && &ctrl[CHAIN_START..CHAIN_START + STEPS] == expected
}

fn exact_winner(logits: &[f32]) -> Option<i32> {
    let mut winner = None;
    let mut best = f32::NEG_INFINITY;
    for (i, &score) in logits.iter().enumerate() {
        if !score.is_finite() {
            return None;
        }
        if score >= best {
            winner = i32::try_from(i).ok();
            best = score;
        }
    }
    winner
}

// v4 could select exhaustive FP16 from an unrepresentative distribution.
// An exhaustive head must also improve on the best verified screened
// trajectory. The fixed-position score remains part of the objective.
fn choose_finalist(candidates: &[Config], static_ms: &[f32], chain_ms: &[f32]) -> Option<Config> {
    if candidates.is_empty()
        || candidates.len() != static_ms.len()
        || (!chain_ms.is_empty() && candidates.len() != chain_ms.len())
    {
        return None;
    }
    let valid = |v: f32| v.is_finite() && v > 0.;
    let mut best = [None; 2];
    let mut costs = [f32::INFINITY; 2];
    for (i, &config) in candidates.iter().enumerate() {
        if !valid(static_ms[i]) {
            continue;
        }
        let chain = if chain_ms.is_empty() {
            0.
        } else {
            if !valid(chain_ms[i]) {
                continue;
            }
            chain_ms[i]
        };
        let total = static_ms[i] + chain;
        let h = usize::from(config.exhaustive);
        if valid(total) && total < costs[h] {
            best[h] = Some((config, chain));
            costs[h] = total;
        }
    }
    let (screened, screened_ms) = best[0]?;
    if let Some((exhaustive, exhaustive_ms)) = best[1]
        && !chain_ms.is_empty()
        && costs[1] < costs[0]
        && exhaustive_ms < screened_ms
    {
        return Some(exhaustive);
    }
    Some(screened)
}

/// A retained logit must have exactly the exhaustive FP16 dot bits.
/// Drop no ties at the maximum. Nonfinite references cannot calibrate.
fn matches_head(reference: &[f32], logits: &[f32], winner: Option<i32>, screened: bool) -> bool {
    if reference.is_empty() || reference.len() != logits.len() {
        return false;
    }
    let mut best = f32::NEG_INFINITY;
    let mut id = -1i32;
    let mut dropped = f32::NEG_INFINITY;
    for (i, (&expected, &got)) in reference.iter().zip(logits).enumerate() {
        if !expected.is_finite() {
            return false;
        }
        if expected >= best {
            best = expected;
            id = i as i32;
        }
        if screened && got == f32::NEG_INFINITY {
            dropped = dropped.max(expected);
        } else if expected.to_bits() != got.to_bits() {
            return false;
        }
    }
    dropped < best && winner.is_none_or(|v| v == id)
}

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
    pub(super) exhaustive: bool,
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
            exhaustive: false,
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
#[serde(deny_unknown_fields)]
struct Entry {
    key: String,
    config: Config,
    checksum: String,
}

fn checksum(key: &str, config: Config) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(key.as_bytes());
    hasher.update(&serde_json::to_vec(&config).expect("numeric config"));
    hasher.finalize().to_hex().to_string()
}

fn cached(path: &Path, key: &str) -> Option<Config> {
    let file = fs::File::open(path).ok()?;
    let mut bytes = Vec::new();
    file.take(4097).read_to_end(&mut bytes).ok()?;
    if bytes.len() > 4096 {
        return None;
    }
    let e: Entry = serde_json::from_slice(&bytes).ok()?;
    (e.key == key && e.config.valid() && e.checksum == checksum(key, e.config)).then_some(e.config)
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
        file.write_all(&serde_json::to_vec(&Entry {
            checksum: checksum(&key, config),
            key,
            config,
        })?)?;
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
    if trials.is_empty()
        || trials.iter().any(|(width, times)| {
            !matches!(*width, 0 | 32 | 64 | 128)
                || times.iter().any(|t| !t.is_finite() || *t < 0.0)
                || times.iter().all(|t| *t == 0.0)
                || times
                    .iter()
                    .zip(trials[0].1)
                    .any(|(&a, b)| (a == 0.) != (b == 0.))
        })
    {
        return None;
    }
    let mut total = 0.0;
    for i in 0..4 {
        let (width, times) = trials.iter().min_by(|a, b| a.1[i].total_cmp(&b.1[i]))?;
        c.stripes[i] = if times[i] == 0.0 { 0 } else { *width };
        total += times[i];
    }
    (total.is_finite() && c.valid()).then_some((c, total))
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
            "off" => return Ok(()),
            "" | "load" | "on" => false,
            "refresh" => true,
            _ => {
                return Err(BackendError::InvalidInput(
                    "TRITIUM_DECODE_TUNE expects off, split, load, on or refresh".into(),
                ));
            }
        };
        let Some(weights) = self.decode_weights.as_ref() else {
            return Ok(());
        };
        let ctx = self.cap_stream.context();
        let driver = backend::query_driver_version();
        let (Ok(uuid), Ok((major, minor))) = (ctx.uuid(), ctx.compute_capability()) else {
            // Tuning is optional. Never share a cache across unidentified devices.
            return Ok(());
        };
        if driver == 0 {
            return Ok(());
        }
        let id = u128::from_ne_bytes(uuid.bytes.map(|b| b as u8));
        let geometry = [
            self.layers.len(),
            self.n_embd,
            self.n_ff,
            self.vocab,
            self.n_head,
            self.n_head_kv,
            self.head_dim,
            self.q_width,
            self.kv_width,
            self.max_ctx,
        ];
        let identity = format!(
            "joint-v5-{id:032x}-{major}.{minor}-{driver}-{}-{}-{}-{geometry:?}-{:?}-{}-{}-{}",
            env!("TRITIUM_SOURCE_ID"),
            env!("TRITIUM_DECODE_IMAGE"),
            weights.finalize(),
            self.kernel_tier,
            self.raw().norm_qkv.is_some(),
            self.head_filter.is_some(),
            self.experiments.bits()
        );
        let key = blake3::hash(identity.as_bytes()).to_hex().to_string();
        let path = cache_dir().join(CACHE).join(format!("{key}.json"));
        if !refresh && let Some(c) = cached(&path, &key) {
            self.decode_config = c;
            eprintln!("decode cache hit {c:?}");
            return Ok(());
        }
        // In particular, never overwrite a prefix from an interleaved eager call.
        if matches!(mode.as_str(), "" | "load") || self.cache_len != 0 || self.max_ctx < 256 {
            return Ok(());
        }
        self.decode_config = Config::default();
        let result = self.sweep();
        self.decode_config = Config::default();
        let Some(best) = result? else {
            eprintln!("no verified decode winner, retaining the fixed schedule");
            return Ok(());
        };
        eprintln!("decode winner {best:?}");
        self.decode_config = best;
        if let Err(e) = save(&path, key, best) {
            eprintln!("decode cache write failed: {e}");
        }
        Ok(())
    }

    fn sweep(&mut self) -> Result<Option<Config>, BackendError> {
        // Probe the real weights with a synthetic token. KV arenas are zero
        // initialized and every probe overwrites only uncommitted rows.
        let mut best = Config::default();
        let positions = probes(self.max_ctx, false);
        let graph = self.record_forward(false, true)?;
        // Establish the same committed-looking prefix before every comparison.
        for &pos in &positions {
            self.probe(&graph, pos)?;
        }
        let reference: Vec<_> = positions
            .iter()
            .map(|&pos| self.probe(&graph, pos))
            .collect::<Result<_, _>>()?;
        let baseline = graph;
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
                exhaustive: false,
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
                            // A bad launch could have left a wrong KV row.
                            let prior = self.decode_config;
                            self.decode_config = Config::default();
                            for &at in &positions {
                                self.probe(&baseline, at)?;
                            }
                            self.decode_config = prior;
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
                return Ok(None);
            }
            if !finalists.contains(&best) {
                finalists.push(best);
            }
        }
        self.finals(finalists)
    }

    fn finals(&mut self, mut finalists: Vec<Config>) -> Result<Option<Config>, BackendError> {
        // Include every launch through argmax in the production screened path.
        // The exhaustive alternative shares its partial/combine launches.
        let greedy = self.head_filter.is_some();
        if greedy {
            self.ensure_am_scratch()?;
            for i in 0..finalists.len() {
                finalists.push(Config {
                    exhaustive: true,
                    ..finalists[i]
                });
            }
        }
        self.decode_config = Config::default();
        let positions = probes(self.max_ctx, true);
        let baseline = self.record_graph(false)?;
        // Warm all sampled KV positions before collecting comparisons.
        for &pos in &positions {
            self.probe(&baseline, pos)?;
        }
        let mut reference = Vec::with_capacity(positions.len());
        for &pos in &positions {
            let hidden = self.probe(&baseline, pos)?;
            let logits = self.probe_logits()?;
            if logits.iter().any(|v| !v.is_finite()) {
                return Ok(None);
            }
            reference.push((hidden, logits));
        }
        let mut scores = vec![0.0f32; finalists.len()];
        for index in (0..finalists.len()).chain((0..finalists.len()).rev()) {
            if !scores[index].is_finite() {
                continue;
            }
            self.decode_config = finalists[index];
            let graph = self.record_graph(greedy)?;
            let mut retained = 0usize;
            for (&pos, (hidden, expected)) in positions.iter().zip(&reference) {
                let observed = self.probe(&graph, pos)?;
                let logits = self.probe_logits()?;
                let winner = if greedy {
                    let (_, _, out) = self.am_scratch.as_ref().expect("allocated above");
                    let mut id = [-1];
                    self.cap_stream
                        .memcpy_dtoh(out, &mut id)
                        .map_err(|e| driver_err("decode winner read", &e))?;
                    self.cap_stream
                        .synchronize()
                        .map_err(|e| driver_err("decode winner sync", &e))?;
                    Some(id[0])
                } else {
                    None
                };
                if observed != *hidden
                    || !matches_head(
                        expected,
                        &logits,
                        winner,
                        greedy && !self.decode_config.exhaustive,
                    )
                {
                    eprintln!("decode finalist rejected for parity at {pos}");
                    scores[index] = f32::INFINITY;
                    // Restore the prefix after any incorrect KV writes.
                    self.decode_config = Config::default();
                    for &p in &positions {
                        self.probe(&baseline, p)?;
                    }
                    break;
                }
                retained += logits.iter().filter(|&&v| v != f32::NEG_INFINITY).count();
                let ms = self.time_graph(&graph)?;
                if !ms.is_finite() || ms <= 0.0 {
                    scores[index] = f32::INFINITY;
                    break;
                }
                scores[index] += ms;
            }
            eprintln!(
                "decode probe index={index} retained={retained} of {}",
                positions.len() * self.vocab
            );
        }

        let mut chain_scores: Vec<f32> = Vec::new();
        if greedy && FEEDBACK {
            // Run only after the fixed KV comparisons. Each chain initializes
            // row zero, never references the sparse probe prefix, and stops
            // well before the end of the uncommitted arena.
            self.decode_config = Config::default();
            let Some(oracle) = self.chain_reference(&baseline)? else {
                return Ok(None);
            };
            chain_scores = vec![0.; finalists.len()];
            for index in (0..finalists.len()).chain((0..finalists.len()).rev()) {
                if !scores[index].is_finite() || !chain_scores[index].is_finite() {
                    continue;
                }
                self.decode_config = finalists[index];
                let graph = self.record_graph(true)?;
                for (&seed, wanted) in CHAIN_PROBES.iter().zip(&oracle) {
                    let Some(elapsed) = self.chain_time(&graph, seed, wanted)? else {
                        eprintln!("decode chain rejected at finalist {index} seed {seed}");
                        chain_scores[index] = f32::INFINITY;
                        break;
                    };
                    chain_scores[index] += elapsed;
                }
            }
        }
        for (i, c) in finalists.iter().enumerate() {
            eprintln!(
                "decode finalist {c:?} static_ms={} chain_ms={}",
                scores[i],
                chain_scores.get(i).copied().unwrap_or(0.)
            );
        }
        Ok(choose_finalist(&finalists, &scores, &chain_scores))
    }

    fn chain_reference(
        &mut self,
        graph: &CudaGraph,
    ) -> Result<Option<Vec<Vec<i32>>>, BackendError> {
        if self.max_ctx < STEPS
            || self.d_ctrl.len() < CHAIN_START + STEPS
            || CHAIN_PROBES
                .iter()
                .any(|&v| v < 0 || v as usize >= self.vocab)
        {
            return Ok(None);
        }
        let mut reference = Vec::new();
        for seed in CHAIN_PROBES {
            let mut token = seed;
            let mut ids = Vec::with_capacity(STEPS);
            for pos in 0..STEPS {
                let mut header = ctrl_at(pos, self.decode_config.columns(pos + 1));
                header[0] = token;
                self.cap_stream
                    .memcpy_htod(&header, &mut self.d_ctrl)
                    .map_err(|e| driver_err("decode oracle control", &e))?;
                graph
                    .launch()
                    .map_err(|e| driver_err("decode oracle graph", &e))?;
                let Some(next) = exact_winner(&self.probe_logits()?) else {
                    return Ok(None);
                };
                token = next;
                ids.push(token);
            }
            reference.push(ids);
        }
        Ok(Some(reference))
    }

    fn chain_time(
        &mut self,
        graph: &CudaGraph,
        seed: i32,
        expected: &[i32],
    ) -> Result<Option<f32>, BackendError> {
        let header = chain_header(seed, self.decode_config);
        let event = || {
            self.cap_stream
                .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
                .map_err(|e| driver_err("decode feedback event", &e))
        };
        let mut samples = [0f32; 3];
        for sample in &mut samples {
            self.cap_stream
                .memcpy_htod(&header, &mut self.d_ctrl)
                .map_err(|e| driver_err("decode feedback control", &e))?;
            let start = event()?;
            for _ in 0..STEPS {
                graph
                    .launch()
                    .map_err(|e| driver_err("decode feedback timing", &e))?;
            }
            *sample = start
                .elapsed_ms(&event()?)
                .map_err(|e| driver_err("decode feedback elapsed", &e))?;
            let ctrl = self
                .cap_stream
                .clone_dtoh(&self.d_ctrl)
                .map_err(|e| driver_err("decode feedback verification", &e))?;
            self.cap_stream
                .synchronize()
                .map_err(|e| driver_err("decode feedback sync", &e))?;
            if !sample.is_finite() || *sample <= 0. || !matches_chain(&ctrl, expected) {
                return Ok(None);
            }
        }
        samples.sort_by(f32::total_cmp);
        Ok(Some(samples[1]))
    }

    fn probe_logits(&self) -> Result<Vec<f32>, BackendError> {
        let logits = self
            .cap_stream
            .clone_dtoh(&self.d_logits)
            .map_err(|e| driver_err("decode probe logits", &e))?;
        self.cap_stream
            .synchronize()
            .map_err(|e| driver_err("decode logits sync", &e))?;
        Ok(logits)
    }

    fn probe(&mut self, graph: &CudaGraph, pos: usize) -> Result<Vec<u32>, BackendError> {
        // The feedback kernel must NOT advance KV while timing repeated launches.
        let raw = ctrl_at(pos, self.decode_config.columns(pos + 1));
        let ctrl = &raw[..CHAIN_START.min(self.d_ctrl.len())];
        self.cap_stream
            .memcpy_htod(ctrl, &mut self.d_ctrl)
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
        if samples.iter().any(|s| !s.is_finite() || *s <= 0.0) {
            return Ok(f32::INFINITY);
        }
        samples.sort_by(f32::total_cmp);
        Ok(samples[1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn real_trajectory_must_confirm_an_exhaustive_head_win() {
        let screened = Config::default();
        let other = Config { qkv: 0, ..screened };
        let full = Config {
            exhaustive: true,
            ..other
        };
        let plans = [screened, other, full];
        let fixed = [57.9, 57.6, 56.9];
        assert_eq!(
            choose_finalist(&plans, &fixed, &[174., 172., 238.]),
            Some(other)
        );
        assert_eq!(
            choose_finalist(&plans, &fixed, &[174., 172., 171.]),
            Some(full)
        );
        assert_eq!(
            choose_finalist(&plans, &fixed, &[174., 172., 172.]),
            Some(other)
        );
        assert_eq!(choose_finalist(&plans, &fixed, &[]), Some(other));
        assert_eq!(choose_finalist(&plans, &fixed, &[2.]), None);
        for bad in [0., -1., f32::NAN, f32::INFINITY] {
            assert_eq!(choose_finalist(&plans, &fixed, &[bad, bad, 1.]), None);
            assert_eq!(
                choose_finalist(&plans, &[bad, 2., 1.], &[1., 2., bad]),
                Some(other)
            );
        }
    }

    #[test]
    fn chain_replay_proves_progress_and_every_decision() {
        let ids = (1..=STEPS as i32).collect::<Vec<_>>();
        let mut ctrl = chain_header(
            32,
            Config {
                stripes: [64, 0, 32, 128],
                ..Config::default()
            },
        )
        .to_vec();
        assert_eq!(ctrl, [32, 0, 0, 64, 0, -1, 0, 64, 0, 32, 128]);
        assert!(!matches_chain(&ctrl, &ids));
        ctrl.extend_from_slice(&ids);
        for i in [0, 1, 2, 4] {
            ctrl[i] = STEPS as i32;
        }
        assert!(matches_chain(&ctrl, &ids));
        for i in [0, 1, 2, 4, 6]
            .into_iter()
            .chain(CHAIN_START..CHAIN_START + STEPS)
        {
            ctrl[i] ^= 1;
            assert!(!matches_chain(&ctrl, &ids));
            ctrl[i] ^= 1;
        }
        assert_eq!(exact_winner(&[1., 3., -2., 3.]), Some(3));
        assert_eq!(exact_winner(&[1., f32::NAN]), None);
        assert_eq!(exact_winner(&[]), None);
    }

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
    fn trials_reject_bad_or_incomplete_timings() {
        let base = Config::default();
        for bad in [f32::NAN, f32::INFINITY, -0.1, 0.] {
            let trials = [(32, [1.; 4]), (64, [bad, 2., 3., 4.])];
            assert_eq!(select(base, &trials), None);
        }
        assert_eq!(select(base, &[(32, [0.; 4])]), None);
        assert_eq!(select(base, &[(32, [f32::MAX; 4])]), None);
        assert_eq!(select(base, &[(96, [1.; 4])]), None);
    }

    #[test]
    fn finals_cover_boundaries_without_permitting_feedback() {
        for capacity in [256, 257, 383, 384, 512, 1024, 2048, 4096] {
            let positions = probes(capacity, true);
            assert!(positions.windows(2).all(|p| p[0] < p[1]));
            assert_eq!(positions.last(), Some(&(capacity - 1)));
            for boundary in [63, 126, 127, 254, 255] {
                assert!(positions.contains(&boundary));
            }
            let mut seen = [false; 4];
            for pos in positions {
                seen[bucket(pos + 1)] = true;
                let header = ctrl_at(pos, 64);
                assert_eq!(&header[..5], &[1, pos as i32, pos as i32, 64, -1]);
                assert!(header[5..].iter().all(|&v| v == 0));
            }
            assert!(seen.into_iter().all(|ok| ok));
        }
    }

    #[test]
    fn screening_requires_exact_scores_and_greatest_tied_id() {
        let gold = [-3., 1., 0., 1.];
        let drop = f32::NEG_INFINITY;
        let kept = [drop, 1., drop, 1.];
        assert!(matches_head(&gold, &kept, Some(3), true));
        assert!(matches_head(&gold, &gold, None, false));
        assert!(!matches_head(&gold, &kept, Some(1), true));
        assert!(!matches_head(&gold, &kept, Some(3), false));
        assert!(!matches_head(&gold, &[drop, drop, 0., 1.], Some(3), true));
        assert!(!matches_head(&gold, &[-3., 1., -0., 1.], Some(3), true));
        assert!(!matches_head(
            &gold,
            &[drop, 1., 0., 1.0000001],
            Some(3),
            true
        ));
        assert!(!matches_head(&[f32::NAN], &[drop], Some(0), true));
        assert!(!matches_head(&gold, &[], None, false));
    }

    #[test]
    fn fingerprint_changes_with_model_and_normalization() {
        let mk = |embedding, eps| DecodeModelSpec {
            token_embd: embedding,
            output_norm: &[1.],
            layers: Vec::new(),
            n_embd: 1,
            n_head: 1,
            n_head_kv: 1,
            head_dim: 1,
            n_ff: 1,
            vocab: 2,
            max_ctx: 512,
            rope_theta: 10000.,
            rms_eps: eps,
        };
        let mut a = weights(&mk(&[1., 2.], 1e-5));
        let mut b = weights(&mk(&[1., 2.], 1e-5));
        assert_eq!(a.finalize(), b.finalize());
        assert_ne!(a.finalize(), weights(&mk(&[1., 2.], 1e-6)).finalize());
        assert_ne!(a.finalize(), weights(&mk(&[2., 1.], 1e-5)).finalize());
        a.update(&[1, 2, 3]);
        b.update(&[1, 2, 4]);
        assert_ne!(a.finalize(), b.finalize());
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
        let mut changed: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        changed["config"]["exhaustive"] = true.into();
        fs::write(&path, serde_json::to_vec(&changed).unwrap()).unwrap();
        assert_eq!(cached(&path, "gpu"), None);
        fs::write(&path, vec![b' '; 4097]).unwrap();
        assert_eq!(cached(&path, "gpu"), None);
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
