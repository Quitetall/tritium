//! The resident Qwen4 generator: one CUDA worker thread owns the device
//! model, its graphs and its decode state (moved from `tritium-ai`, so the
//! `tritium-serve` binary and `tritium-ai` share it).

use crate::generator::PrefillProgress;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::time::Duration;
use tritium_nn::Qwen4MtpPolicy;
use tritium_nn::{
    Qwen4PleEmbeddingTable, Qwen4ResidentLoadOptions, Qwen4TernaryCheckpoint, Qwen4TernaryResident,
};

use super::Qwen4Error;
use crate::{FinishReason, GenError, GenRequest, Generator, Sampling, Step};

// Private, operator-pinned benchmark profile. Never discover arbitrary
// sidecar paths from an untrusted model directory.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    version: u32,
    #[serde(default)]
    context: Option<usize>,
    #[serde(default)]
    window: Option<usize>,
    #[serde(default)]
    ring: bool,
    device: String,
    prepack: String,
    draft: std::path::PathBuf,
    compact: Option<std::path::PathBuf>,
    draft_hash: String,
    compact_hash: Option<String>,
    costs: [f64; 4],
    mixed: [[f64; 2]; 5],
    chat: [[f64; 2]; 5],
    long: [[f64; 2]; 5],
}

struct Dispatch {
    short: Option<Qwen4MtpPolicy>,
    long: Option<Qwen4MtpPolicy>,
}

impl Dispatch {
    fn retime(&mut self, costs: [f64; 4]) {
        let local = Qwen4MtpPolicy::calibrated(costs);
        let usable = (local.depth(4) != 0).then_some(local);
        self.short = self.short.and(usable);
        self.long = self.long.and(usable);
    }
}

// Profile eligibility is an admission decision, not a cross-compiler clock.
// Time both sides of the comparison on the loaded graphs. Keep calibration
// out of the caller's token stream and clear both KV positions before use.
fn measure_costs(model: &mut Qwen4TernaryResident) -> Result<[f64; 4], tritium_nn::NnError> {
    use std::time::Instant;
    // A short, fixed numeric sequence disjoint from the benchmark requests.
    let mut times: [[f64; 9]; 4] = [[0.0; 9]; 4];
    for (depth, samples) in times.iter_mut().enumerate() {
        model.reset()?;
        let mut pending = vec![model.prefill_mtp(&[16, 11, 220, 17, 11, 220, 18, 11])?];
        for round in 0..=samples.len() {
            let current = *pending
                .last()
                .ok_or_else(|| tritium_nn::NnError::Backend("missing calibration token".into()))?;
            let start = Instant::now();
            if depth == 0 {
                pending[0] = model.step(current)?;
            } else {
                let guesses = model
                    .executor_mut()
                    .mtp_propose(&pending, depth)
                    .map_err(|e| tritium_nn::NnError::Backend(e.to_string()))?;
                let mut input = [current; 4];
                input[1..1 + guesses.len()].copy_from_slice(&guesses);
                pending = model.verify_mtp(&input[..1 + guesses.len()])?;
            }
            if round != 0 {
                samples[round - 1] = start.elapsed().as_secs_f64();
            }
        }
    }
    model.reset()?;
    Ok(times.map(|mut row| {
        row.sort_by(f64::total_cmp);
        row[row.len() / 2]
    }))
}

impl Profile {
    fn dispatch(&self) -> Option<Dispatch> {
        Qwen4MtpPolicy::admit(self.costs, self.mixed)?;
        let short = Qwen4MtpPolicy::admit(self.costs, self.chat);
        let long = Qwen4MtpPolicy::admit(self.costs, self.long);
        (short.is_some() || long.is_some()).then_some(Dispatch { short, long })
    }
}

fn dispatch(
    cuda: &tritium_cuda::CudaBackend,
    model: &mut Qwen4TernaryResident,
    free: u64,
    context: usize,
) -> Option<Dispatch> {
    use std::path::PathBuf;
    use tritium_spec::TernaryBackend;
    let path = PathBuf::from(std::env::var_os("TRITIUM_QWEN4_MTP_PROFILE")?);
    if !path.is_absolute()
        || !(2048..=32768).contains(&context)
        // Match the benchmark's 22,000 MiB floor, not 22 GiB. This sample
        // is after CUDA context creation; also check current headroom below.
        || free < 22_000 << 20
        || std::env::var_os("TRITIUM_QWEN4_VERIFY")?.as_os_str() != "1"
    {
        return None;
    }
    let bytes = super::read(&path, 64 * 1024).ok()?;
    if path.file_name()?.to_str()? != blake3::hash(&bytes).to_hex().as_str() {
        return None;
    }
    let p: Profile = serde_json::from_slice(&bytes).ok()?;
    let pin = PathBuf::from(std::env::var_os("TRITIUM_QWEN4_PREPACK")?);
    let window = std::env::var_os("TRITIUM_QWEN4_MTP_WINDOW");
    let ring = std::env::var("TRITIUM_QWEN4_MTP_RING").as_deref() == Ok("1");
    if ring != p.ring || (ring && (p.version != 2 || window.is_none())) {
        return None;
    }
    let qualified = match p.version {
        1 => context == 2048 && p.context.is_none() && p.window.is_none() && window.is_none(),
        2 => {
            context > 2048
                && match window {
                    None => p.window.is_none() && context <= 8192,
                    Some(w) => p.window.is_some_and(|n| {
                        (256..=8192.min(context)).contains(&n)
                            && w == std::ffi::OsStr::new(&n.to_string())
                    }),
                }
                && p.context == Some(context)
                && crate::identify::kv_mode().is_none()
                && std::env::var("TRITIUM_QWEN4_VERIFY_QSA").as_deref() == Ok("1")
        }
        _ => false,
    };
    if !qualified
        || p.device != cuda.capabilities().device_name
        || pin.file_name()?.to_str()? != p.prepack
    {
        return None;
    }
    let selected = p.dispatch()?;
    let (_, telemetry) = cuda.start_memory_telemetry().ok()?;
    let headroom = telemetry.sample_synchronized().ok()?.device_free_bytes;
    // Includes the shared embedding upload and room for transient buffers.
    let required = if p.compact.is_some() { 3 } else { 4 };
    if headroom < required << 30 {
        return None;
    }
    let matches = |path: &std::path::Path, expected: &str| -> Option<()> {
        let file = std::fs::File::open(path).ok()?;
        let meta = file.metadata().ok()?;
        if !path.is_absolute() || !meta.is_file() || meta.len() > 2 << 30 {
            return None;
        }
        let mut hash = blake3::Hasher::new();
        hash.update_reader(file).ok()?;
        (hash.finalize().to_hex().as_str() == expected).then_some(())
    };
    matches(&p.draft, &p.draft_hash)?;
    if p.compact.is_some() != p.compact_hash.is_some() {
        return None;
    }
    if let Some(child) = &p.compact {
        matches(child, p.compact_hash.as_deref()?)?;
    }
    model
        .attach_mtp(cuda, &p.draft, p.compact.as_deref())
        .ok()?;
    Some(selected)
}

// One resident state: KV, DeltaNet/conv, PLE history and position move
// together. Never splice, truncate or transfer any subset to another model.
struct Prefix {
    owner: Arc<()>,
    consumed: Vec<u32>,
}

impl Prefix {
    fn reusable(&self, session: &Arc<()>, position: usize, prompt: &[u32]) -> bool {
        Arc::ptr_eq(&self.owner, session)
            && position == self.consumed.len()
            && position < prompt.len()
            && prompt.starts_with(&self.consumed)
    }
}

#[cfg(all(feature = "qwen4-long", unix))]
mod snapshot;
struct Decoder {
    #[cfg(all(feature = "qwen4-long", unix))]
    cache: Option<snapshot::Cache>,
    #[cfg(all(feature = "qwen4-long", unix))]
    scope: Option<[u8; 32]>,
    prefix: Option<Prefix>,
    mtp: Option<Dispatch>,
    trace_mtp: bool,
    model: Qwen4TernaryResident,
    context: usize,
    vocab: usize,
    end: Vec<u32>,
    eos: u32,
}

impl Decoder {
    fn run(
        &mut self,
        req: &GenRequest,
        session: Option<Arc<()>>,
        progress: &PrefillProgress,
        emit: &mut dyn FnMut(Reply) -> bool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(), GenError> {
        let previous = self.prefix.take();
        if !matches!(req.sampling, Sampling::Greedy) || req.logprobs.is_some() {
            return Err(GenError::Backend(
                "Qwen4 requires greedy decoding without logprobs".into(),
            ));
        }
        if req.prompt_tokens.is_empty()
            || req.prompt_tokens.len().saturating_add(req.max_new) > self.context
        {
            return Err(GenError::ContextOverflow);
        }
        if req
            .prompt_tokens
            .iter()
            .any(|&id| id as usize >= self.vocab)
        {
            return Err(GenError::Backend("prompt outside Qwen4 vocabulary".into()));
        }
        if req.max_new == 0 || cancelled() {
            return Ok(());
        }
        let err = |e: tritium_nn::NnError| GenError::Backend(e.to_string());
        let position = self.model.position();
        let reuse = previous
            .as_ref()
            .zip(session.as_ref())
            .is_some_and(|(prefix, owner)| prefix.reusable(owner, position, &req.prompt_tokens));
        let start = if reuse {
            position
        } else {
            self.model.reset().map_err(err)?;
            #[cfg(all(feature = "qwen4-long", unix))]
            if let Some((n, state)) = self
                .cache
                .as_ref()
                .zip(self.scope.as_ref())
                .and_then(|(cache, key)| cache.read(key, &req.prompt_tokens))
            {
                self.model
                    .restore_sequence(&req.prompt_tokens[..n], &state)
                    .map_err(err)?;
            }
            self.model.position()
        };
        self.model
            .executor_mut()
            .admit_kv(req.prompt_tokens.len() + req.max_new, 1024 << 20)
            .map_err(|e| GenError::Backend(e.to_string()))?;
        progress
            .prompt
            .store(req.prompt_tokens.len() as u64, Ordering::Relaxed);
        progress.submitted.store(start as u64, Ordering::Relaxed);
        progress.reused.fetch_add(start as u64, Ordering::Relaxed);
        let mut policy = self
            .mtp
            .as_ref()
            .and_then(|d| if req.max_new > 256 { d.long } else { d.short })
            .filter(|p| p.eligible(reuse, req.max_new, req.stop_eos, &self.end));
        // Opt-in benchmark diagnostics: count actual rounds, including
        // serial fallbacks. No request content or per-token I/O.
        let mut rounds = [0usize; 4];
        let mut proposed = 0;
        let mut accepted = 0;
        let mut token_hash = self.trace_mtp.then(blake3::Hasher::new);
        let token = if policy.is_some() {
            self.model.prefill_mtp(&req.prompt_tokens)
        } else {
            let mut remaining = &req.prompt_tokens[start..];
            while remaining.len() > 1024 {
                if cancelled() {
                    return Ok(());
                }
                self.model.feed_batch(&remaining[..1024]).map_err(err)?;
                remaining = &remaining[1024..];
                progress
                    .submitted
                    .store(self.model.position() as u64, Ordering::Relaxed);
            }
            if cancelled() {
                return Ok(());
            }
            self.model.prefill(remaining)
        }
        .map_err(err)?;
        progress
            .submitted
            .store(req.prompt_tokens.len() as u64, Ordering::Relaxed);
        let mut batch = vec![token];
        let mut next = session.map(|owner| Prefix {
            owner,
            consumed: req.prompt_tokens.clone(),
        });
        let mut emitted = 0;
        while !cancelled() {
            let Some(&last) = batch.last() else {
                return Err(GenError::Backend("empty Qwen4 batch".into()));
            };
            emitted += batch.len();
            if emitted > req.max_new
                || (req.stop_eos
                    && batch[..batch.len() - 1]
                        .iter()
                        .any(|t| self.end.contains(t)))
            {
                return Err(GenError::Backend("invalid Qwen4 verified prefix".into()));
            }
            let finish = if req.stop_eos && self.end.contains(&last) {
                *batch.last_mut().unwrap() = self.eos;
                Some(FinishReason::Stop)
            } else if emitted == req.max_new {
                Some(FinishReason::Length)
            } else {
                None
            };
            if let Some(hash) = &mut token_hash {
                for token in &batch {
                    hash.update(&token.to_le_bytes());
                }
            }
            if !emit(Reply::new(&batch, finish)?) || cancelled() {
                break;
            }
            if let Some(prefix) = &mut next {
                // The current final sample has not been fed to the target yet.
                let fed = batch.len() - usize::from(finish.is_some());
                prefix.consumed.extend_from_slice(&batch[..fed]);
            }
            if finish.is_some() {
                #[cfg(all(feature = "qwen4-long", unix))]
                if let (Some(cache), Some(scope), Some(prefix)) = (&self.cache, &self.scope, &next)
                    && prefix.consumed.len() >= 2048
                    && prefix.consumed.len() == self.model.position()
                {
                    let bytes = self
                        .model
                        .executor_mut()
                        .export_sequence()
                        .map_err(|e| GenError::Backend(e.to_string()))?;
                    if cache.save(scope, &prefix.consumed, bytes).is_err() {
                        eprintln!("Qwen4 optional snapshot write failed");
                    }
                }
                self.prefix = next;
                break;
            }
            if let Some(policy) = &mut policy {
                let step = policy
                    .advance(&mut self.model, &batch, req.max_new - emitted)
                    .map_err(err)?;
                rounds[step.depth] += 1;
                proposed += step.proposed;
                accepted += step.tokens.len() - 1;
                batch = step.tokens;
            } else {
                rounds[0] += 1;
                batch[0] = self.model.step(last).map_err(err)?;
            }
        }
        if let Some(hash) = token_hash {
            eprintln!(
                "Qwen4 rounds={rounds:?} proposed={proposed} accepted={accepted} tokens={}",
                hash.finalize().to_hex()
            );
        }
        Ok(())
    }
}

// One channel transfer per verified round. Do not wait for another round
// to fill the packet: first token, serial fallback, and EOS are immediate.
struct Reply {
    tokens: [u32; 4],
    len: usize,
    finish: Option<FinishReason>,
}
impl Reply {
    fn new(ids: &[u32], finish: Option<FinishReason>) -> Result<Self, GenError> {
        let mut tokens = [0; 4];
        if ids.is_empty() || ids.len() > tokens.len() {
            return Err(GenError::Backend("invalid Qwen4 batch size".into()));
        }
        tokens[..ids.len()].copy_from_slice(ids);
        Ok(Self {
            tokens,
            len: ids.len(),
            finish,
        })
    }
    fn deliver(&self, emit: &mut dyn FnMut(Step) -> bool, cancelled: &dyn Fn() -> bool) -> bool {
        for (i, &token) in self.tokens[..self.len].iter().enumerate() {
            let finish_reason = if i + 1 == self.len { self.finish } else { None };
            if cancelled()
                || !emit(Step {
                    token,
                    finished: finish_reason.is_some(),
                    finish_reason,
                    logprobs: None,
                })
            {
                return false;
            }
        }
        self.finish.is_none()
    }
}

// CUDA graph handles are thread-affine. Construct, run and destroy them on
// one owning thread. Only token requests and bounded replies cross threads.
struct Job {
    req: GenRequest,
    session: Option<Arc<()>>,
    reply: SyncSender<Result<Reply, GenError>>,
    scope: Option<[u8; 32]>,
    progress: Arc<PrefillProgress>,
    abort: Arc<AtomicBool>,
}
/// Qwen4-35B-A3B resident on one CUDA device, decoding greedily.
///
/// A dedicated worker thread creates the CUDA backend, loads the checkpoint,
/// captures the serving graphs and owns them until the generator is dropped;
/// only token requests and bounded replies cross threads. Requests must be
/// [`Sampling::Greedy`] without logprobs; anything else is a
/// [`GenError::Backend`], so the HTTP route refuses it first.
pub struct Qwen4Resident {
    scope: Option<[u8; 32]>,
    owner: Option<Arc<()>>,
    progress: Arc<PrefillProgress>,
    jobs: Option<SyncSender<Job>>,
    thread: Option<std::thread::JoinHandle<()>>,
    context: usize,
    vocab: usize,
}

impl std::fmt::Debug for Qwen4Resident {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4Resident")
            .field("context", &self.context)
            .field("vocab", &self.vocab)
            .field("worker", &self.jobs.is_some())
            .finish()
    }
}

impl Qwen4Resident {
    /// Load `ckpt` with its PLE `table` onto `cuda:<ordinal>` for prompts plus
    /// completions of at most `context` tokens. `end` are the stop ids;
    /// `eos` is the id a stop is reported as.
    ///
    /// Blocks until the model is resident and its graphs are captured.
    ///
    /// # Errors
    /// [`Qwen4Error::BackendInit`] if the device cannot be opened,
    /// [`Qwen4Error::InsufficientMemory`] below the loader's free-memory floor
    /// ([`QWEN4_MIN_FREE_VRAM_BYTES`](crate::identify::QWEN4_MIN_FREE_VRAM_BYTES)),
    /// and [`Qwen4Error::Model`] or [`Qwen4Error::Invalid`] when the load fails.
    pub fn load(
        ckpt: Box<Qwen4TernaryCheckpoint>,
        table: Box<dyn Qwen4PleEmbeddingTable>,
        ordinal: usize,
        context: usize,
        end: Vec<u32>,
        eos: u32,
    ) -> Result<Self, Qwen4Error> {
        Self::load_policy(ckpt, table, ordinal, context, end, eos, false)
    }
    /// Load the device tier with optional dynamic admission and reset reclamation.
    /// # Errors
    /// As load. Elastic policy cannot be combined with host offload or snapshots.
    pub fn load_policy(
        ckpt: Box<Qwen4TernaryCheckpoint>,
        table: Box<dyn Qwen4PleEmbeddingTable>,
        ordinal: usize,
        context: usize,
        end: Vec<u32>,
        eos: u32,
        elastic: bool,
    ) -> Result<Self, Qwen4Error> {
        if elastic && (context > 131072 || std::env::var_os("TRITIUM_QWEN4_SNAPSHOT_DIR").is_some())
        {
            return Err(Qwen4Error::invalid(
                "elastic device tier cannot offload or snapshot",
            ));
        }
        if context == 0 || context > crate::identify::qwen4_limit(&ckpt) {
            return Err(Qwen4Error::Invalid(
                "context outside checkpoint tiers".into(),
            ));
        }
        if context > 131072 {
            let available = std::fs::read_to_string("/proc/meminfo")
                .ok()
                .and_then(|m| {
                    m.lines().find_map(|l| {
                        l.strip_prefix("MemAvailable:")?
                            .split_whitespace()
                            .next()?
                            .parse::<u64>()
                            .ok()
                    })
                })
                .unwrap_or(0)
                * 1024;
            let required = context as u64
                * crate::identify::kv_bytes(40960, crate::identify::kv_mode())
                + (4u64 << 30);
            if available < required {
                return Err(Qwen4Error::InsufficientMemory(format!(
                    "offloaded QSA requires {} MiB available host memory",
                    required >> 20
                )));
            }
        }
        #[cfg(all(feature = "qwen4-long", unix))]
        let cache = snapshot::Cache::open(&ckpt, context)?;
        let vocab = ckpt.text().vocab_size as usize;
        let chunk = std::env::var("TRITIUM_QWEN4_PREFILL_CHUNK")
            .ok()
            .map(|s| {
                s.parse::<usize>()
                    .ok()
                    .filter(|n| (1..=256).contains(n))
                    .ok_or_else(|| Qwen4Error::invalid("expected a prefill chunk from 1 to 256"))
            })
            .transpose()?;
        let (jobs, rx) = mpsc::sync_channel::<Job>(1);
        let (ready, wait) = mpsc::sync_channel(1);
        let thread = std::thread::Builder::new()
            .name("qwen4-resident".into())
            .spawn(move || {
                let setup = (|| -> Result<_, Qwen4Error> {
                    let cuda = tritium_cuda::CudaBackend::new(ordinal)
                        .map_err(|e| Qwen4Error::BackendInit(e.to_string()))?;
                    // The two supported 40-layer profiles allocate up to 16.51 GiB
                    // at 2048 tokens (scripts/qwen4-resident-budget.py). Allow for
                    // transient uploads and other users of the display device.
                    let free = cuda
                        .start_memory_telemetry()
                        .and_then(|(_, telemetry)| telemetry.sample_synchronized())
                        .map_err(|e| Qwen4Error::BackendInit(e.to_string()))?
                        .device_free_bytes;
                    let floor = crate::identify::qwen4_floor(if elastic {
                        context.min(32768)
                    } else {
                        context
                    });
                    if free < floor {
                        return Err(Qwen4Error::InsufficientMemory(format!(
                            "Qwen4 needs {} MiB free VRAM; {} MiB available on cuda:{ordinal}",
                            floor >> 20,
                            free >> 20
                        )));
                    }
                    let options = Qwen4ResidentLoadOptions {
                        max_context: context,
                        capture_layers: false,
                        layers: None,
                    };
                    let mut model = if elastic && context > 2048 {
                        Qwen4TernaryResident::load_elastic(&ckpt, &cuda, Some(table), &options)?
                    } else if context > crate::identify::QWEN4_SERVED_CONTEXT {
                        Qwen4TernaryResident::load_qsa(&ckpt, &cuda, Some(table), &options)?
                    } else {
                        Qwen4TernaryResident::load(&ckpt, &cuda, Some(table), &options)?
                    };
                    if let Some(chunk) = chunk {
                        model.executor_mut().set_prefill_chunk(chunk);
                    }
                    let mut mtp = dispatch(&cuda, &mut model, free, context);
                    model
                        .executor_mut()
                        .prepare_serving_graphs()
                        .map_err(|e| Qwen4Error::Invalid(e.to_string()))?;
                    let trace_mtp = std::env::var_os("TRITIUM_QWEN4_TRACE_MTP").as_deref()
                        == Some(std::ffi::OsStr::new("1"));
                    if let Some(policy) = &mut mtp {
                        let costs = measure_costs(&mut model)
                            .map_err(|e| Qwen4Error::Invalid(e.to_string()))?;
                        policy.retime(costs);
                        if trace_mtp {
                            eprintln!("Qwen4 local MTP seconds={costs:?}");
                        }
                    }
                    Ok((
                        cuda,
                        Decoder {
                            model,
                            mtp,
                            trace_mtp,
                            prefix: None,
                            #[cfg(all(feature = "qwen4-long", unix))]
                            cache,
                            #[cfg(all(feature = "qwen4-long", unix))]
                            scope: None,
                            context,
                            vocab,
                            end,
                            eos,
                        },
                    ))
                })();
                let (_cuda, mut decoder) = match setup {
                    Ok(pair) => pair,
                    Err(e) => {
                        let _ = ready.send(Err(e));
                        return;
                    }
                };
                if ready.send(Ok(())).is_err() {
                    return;
                }
                for Job {
                    req,
                    reply,
                    scope,
                    session,
                    progress,
                    abort,
                } in rx
                {
                    #[cfg(all(feature = "qwen4-long", unix))]
                    {
                        decoder.scope = scope;
                    }
                    #[cfg(not(all(feature = "qwen4-long", unix)))]
                    let _ = scope;
                    if let Err(e) = decoder.run(
                        &req,
                        session,
                        &progress,
                        &mut |step| reply.send(Ok(step)).is_ok(),
                        &|| abort.load(Ordering::Acquire),
                    ) {
                        let _ = reply.send(Err(e));
                    }
                }
            })?;
        wait.recv()
            .map_err(|_| Qwen4Error::invalid("Qwen4 worker exited during load"))??;
        Ok(Self {
            jobs: Some(jobs),
            scope: None,
            owner: None,
            progress: Arc::default(),
            thread: Some(thread),
            context,
            vocab,
        })
    }
}
impl Drop for Qwen4Resident {
    fn drop(&mut self) {
        self.jobs.take();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
impl Generator for Qwen4Resident {
    fn prepare_turn(
        &mut self,
        owner: Option<Arc<()>>,
        scope: Option<[u8; 32]>,
        progress: Arc<PrefillProgress>,
    ) {
        self.owner = owner;
        self.scope = scope;
        self.progress = progress;
    }
    fn n_ctx(&self) -> usize {
        self.context
    }
    fn vocab(&self) -> usize {
        self.vocab
    }
    fn generate(
        &mut self,
        req: &GenRequest,
        emit: &mut dyn FnMut(Step) -> bool,
    ) -> Result<(), GenError> {
        self.generate_cancellable(req, emit, &|| false)
    }
    fn generate_cancellable(
        &mut self,
        req: &GenRequest,
        emit: &mut dyn FnMut(Step) -> bool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(), GenError> {
        let owner = self.owner.take();
        self.generate_in_session(req, emit, cancelled, owner)
    }
}

impl Qwen4Resident {
    /// [`Generator::generate_cancellable`] within a conversation.
    ///
    /// `session` is an opaque conversation identity. When the same `Arc` is
    /// passed again and the new prompt extends exactly what the previous
    /// request consumed, the resident state (KV, DeltaNet, PLE history and
    /// position, which move together) is reused instead of prefilled again.
    /// `None` never reuses state. Only a request that finished keeps it.
    ///
    /// # Errors
    /// As [`Generator::generate`].
    pub fn generate_in_session(
        &mut self,
        req: &GenRequest,
        emit: &mut dyn FnMut(Step) -> bool,
        cancelled: &dyn Fn() -> bool,
        session: Option<Arc<()>>,
    ) -> Result<(), GenError> {
        if cancelled() || req.max_new == 0 {
            return Ok(());
        }
        let abort = Arc::new(AtomicBool::new(false));
        let offline = || GenError::Backend("Qwen4 worker exited".into());
        let (tx, rx) = mpsc::sync_channel(1);
        self.jobs
            .as_ref()
            .ok_or_else(offline)?
            .send(Job {
                req: req.clone(),
                reply: tx,
                scope: self.scope.take(),
                abort: abort.clone(),
                progress: self.progress.clone(),
                session,
            })
            .map_err(|_| offline())?;
        while !cancelled() {
            match rx.recv_timeout(Duration::from_millis(25)) {
                Ok(result) => {
                    let reply = result?;
                    if !reply.deliver(emit, cancelled) {
                        if reply.finish.is_none() || cancelled() {
                            abort.store(true, Ordering::Release);
                        }
                        return Ok(());
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(_) => return Err(offline()),
            }
        }
        abort.store(true, Ordering::Release);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_timing_only_retunes_previously_admitted_buckets() {
        let pinned = Qwen4MtpPolicy::calibrated([0.009, 0.0116, 0.0149, 0.0188]);
        let mut dispatch = Dispatch {
            short: None,
            long: Some(pinned),
        };
        dispatch.retime([0.014, 0.021, 0.027, 0.032]);
        assert!(dispatch.short.is_none());
        let mut p = dispatch.long.unwrap();
        for _ in 0..6 {
            let k = p.depth(128);
            assert!(k > 0);
            p.observe(k, k, [0.014, 0.021, 0.027, 0.032][k]);
        }
        dispatch.retime([0.009, 0.022, 0.027, 0.032]);
        assert!(dispatch.long.is_none());
    }

    #[test]
    fn verified_tokens_stream_individually_and_cancel_inside_a_round() {
        for reason in [FinishReason::Stop, FinishReason::Length] {
            let packet = Reply::new(&[3, 5, 7, 11], Some(reason)).unwrap();
            let mut received = Vec::new();
            assert!(!packet.deliver(
                &mut |s| {
                    received.push((s.token, s.finished, s.finish_reason));
                    true
                },
                &|| false
            ));
            assert_eq!(
                received,
                vec![
                    (3, false, None),
                    (5, false, None),
                    (7, false, None),
                    (11, true, Some(reason))
                ]
            );
            let mut seen = Vec::new();
            assert!(!packet.deliver(
                &mut |s| {
                    seen.push(s.token);
                    seen.len() < 2
                },
                &|| false
            ));
            assert_eq!(seen, [3, 5]);
            assert!(!packet.deliver(&mut |_| panic!("delivery after cancellation"), &|| true));
        }
        assert!(Reply::new(&[], None).is_err());
        assert!(Reply::new(&[0; 5], None).is_err());
    }

    #[test]
    fn only_the_owner_can_extend_the_exact_consumed_prefix() {
        let owner = Arc::new(());
        let prefix = Prefix {
            owner: owner.clone(),
            consumed: vec![7, 3, 1],
        };
        let prompt = [7, 3, 1, 4];
        assert!(prefix.reusable(&owner, 3, &prompt));
        assert!(!prefix.reusable(&Arc::new(()), 3, &prompt));
        assert!(!prefix.reusable(&owner, 2, &prompt));
        assert!(!prefix.reusable(&owner, 3, &prompt[..3]));
        assert!(!prefix.reusable(&owner, 3, &prompt[..2]));
        assert!(!prefix.reusable(&owner, 3, &[7, 3, 2, 4]));
    }
}
