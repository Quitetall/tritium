//! The axum router: OpenAI `/v1/chat/completions` (non-stream + SSE), `/v1/models`,
//! `/healthz` liveness and `/readyz` traffic readiness, with backpressure and a
//! drain flag for graceful shutdown.

use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::task::{Context as TaskContext, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::{Body, Bytes, HttpBody};
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::{HeaderValue, Method, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use opentelemetry::Context;
use opentelemetry::trace::{SpanContext, SpanId, TraceContextExt, TraceFlags, TraceId, TraceState};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};
use tracing_futures::Instrument;
use tracing_opentelemetry::OpenTelemetrySpanExt;
use tritium_nn::{ChatRenderOptions, Tokenizer};

use crate::admission::{Admission, AdmissionDecision, AdmissionPolicy};
use crate::dto::{
    ApiError, ChatChunk, ChatCompletion, ChatMessage, ChatRequest, Choice, ModelEntry, ModelList,
    StopField, Usage,
};
use crate::generator::TreeOpError;
use crate::generator::{CancellationCapabilitiesV1, FinishReason, GenRequest, Generator, Sampling};
use crate::sse::{
    IncrementalDetok, StopMatcher, content_chunk, error_chunk, role_chunk, terminal_chunk,
};
use crate::startup::{
    AdmittedGeneratorV1, ProductionReadiness, prepare_production_generator,
    prepare_provisional_generator,
};
use crate::worker::{
    GenEvent, Job, PHASE_DECODE, PHASE_IDLE, PHASE_PREFILL, WorkerSignals, WorkerTelemetry,
    spawn_worker,
};

use crate::ChatTemplate;

/// Server configuration.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ServeConfig {
    /// The single served model id (matched against the request `model`).
    pub model_id: String,
    /// Bounded job-queue capacity (backpressure threshold).
    pub queue_cap: usize,
    /// `max_tokens` used when the request omits it.
    pub max_new_default: usize,
    /// Per-request lifetime budget. For non-streaming requests the service
    /// timeout bounds body handling, queue wait and generation. Streaming
    /// responses additionally enforce the same budget independently of lazy SSE
    /// body polling, starting at queue admission; expiry emits a typed error event and
    /// cancels generation. `0` disables both deadlines.
    pub request_timeout_secs: u64,
    /// Router-wide ordinary-request cap, held through response-body completion
    /// or drop. Authenticated GET health/readiness/metrics share one additional
    /// reserved slot so generation saturation cannot starve probes (ADR 0050).
    /// This is not an accepted-socket limit. `0` disables both budgets.
    pub max_concurrent_requests: usize,
    /// When set, every request must carry `Authorization: Bearer <token>`.
    /// Required by `main` when binding beyond loopback.
    pub auth_token: Option<String>,
    /// Paged-KV pool size in TOKENS for the batched worker (ADR 0025,
    /// `--kv-pool-tokens`). `None` = dense per-slot arenas. KV VRAM scales
    /// with the pool instead of `slots × n_ctx`; admissions reserve
    /// `prompt + max_tokens` and queue when the pool is exhausted.
    pub kv_pool_tokens: Option<usize>,
    /// How chat messages render into the prompt (see [`ChatTemplate`]).
    pub chat_template: ChatTemplate,
    /// Require greedy text requests and default source thinking off for Qwen4.
    pub qwen4_greedy: bool,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            model_id: "tritium".to_owned(),
            queue_cap: 32,
            max_new_default: 256,
            request_timeout_secs: 600,
            max_concurrent_requests: 64,
            auth_token: None,
            kv_pool_tokens: None,
            chat_template: ChatTemplate::default(),
            qwen4_greedy: false,
        }
    }
}

/// Pre-admission resource ceilings for one chat-completion request.
///
/// This is passed separately from [`ServeConfig`] so adding v1.1 governance did
/// not break downstream exhaustive literals of the existing public config.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RequestLimits {
    /// Maximum number of chat messages accepted before prompt rendering.
    pub max_messages: usize,
    /// Maximum aggregate UTF-8 bytes across message roles and contents.
    pub max_prompt_bytes: usize,
    /// Maximum tokenized prompt length accepted before queue admission.
    pub max_prompt_tokens: usize,
    /// Maximum requested completion length. Larger explicit values are
    /// rejected rather than silently clamped.
    pub max_new_tokens: usize,
    /// Maximum combined prompt and requested completion token budget.
    pub max_total_tokens: usize,
}

impl Default for RequestLimits {
    fn default() -> Self {
        Self {
            max_messages: 128,
            max_prompt_bytes: 1024 * 1024,
            max_prompt_tokens: 128 * 1024,
            max_new_tokens: 4096,
            max_total_tokens: 128 * 1024,
        }
    }
}

/// Serve-level counters for `/metrics` (Prometheus text format, no deps).
/// Counters are monotone; gauges are computed at scrape time.
const REQUEST_DURATION_BUCKET_US: [u64; 8] = [
    1_000, 5_000, 10_000, 50_000, 100_000, 500_000, 1_000_000, 5_000_000,
];
const GENERATION_DURATION_BUCKET_US: [u64; 8] = [
    1_000, 5_000, 10_000, 50_000, 100_000, 500_000, 1_000_000, 5_000_000,
];
const TTFT_BUCKET_US: [u64; 8] = [
    1_000, 5_000, 10_000, 50_000, 100_000, 500_000, 1_000_000, 5_000_000,
];
const ADMISSION_OUTCOME_LABELS: [&str; 6] = [
    "accepted",
    "unauthenticated",
    "rate_limited",
    "invalid_request",
    "unavailable",
    "server_error",
];

#[derive(Debug, Default)]
pub(crate) struct Metrics {
    /// Fixed-cardinality request admission outcomes. Labels never contain
    /// request, model, principal, or error text.
    pub(crate) admission_outcomes: [AtomicU64; ADMISSION_OUTCOME_LABELS.len()],
    /// Chat completions accepted into the queue (streaming + non-streaming).
    pub(crate) chat_requests: AtomicU64,
    /// 429s returned because the job queue was full.
    pub(crate) queue_rejections: AtomicU64,
    /// 429s returned by per-principal admission control.
    pub(crate) rate_rejections: AtomicU64,
    /// Completion tokens emitted to clients across all requests.
    pub(crate) tokens_out: AtomicU64,
    /// Prompt tokens accepted into the generation queue.
    pub(crate) tokens_in: AtomicU64,
    /// Streaming generations cancelled after exceeding their lifetime budget.
    pub(crate) stream_timeouts: AtomicU64,
    /// SSE bodies dropped before a terminal event, causing cooperative cancellation.
    pub(crate) stream_disconnects: AtomicU64,
    /// HTTP requests currently inside authenticated router middleware.
    pub(crate) requests_inflight: AtomicU64,
    /// Accepted chat generations awaiting or receiving model events.
    pub(crate) generations_active: AtomicU64,
    /// Fixed-cardinality request-duration histogram buckets.
    pub(crate) request_duration_buckets: [AtomicU64; REQUEST_DURATION_BUCKET_US.len()],
    /// Sum of observed request durations in microseconds.
    pub(crate) request_duration_sum_us: AtomicU64,
    /// Count of observed request durations.
    pub(crate) request_duration_count: AtomicU64,
    /// Fixed-cardinality end-to-end generation-duration histogram buckets.
    pub(crate) generation_duration_buckets: [AtomicU64; GENERATION_DURATION_BUCKET_US.len()],
    /// Sum of observed generation durations in microseconds.
    pub(crate) generation_duration_sum_us: AtomicU64,
    /// Count of observed generation durations.
    pub(crate) generation_duration_count: AtomicU64,
    /// Fixed-cardinality time-to-first-token histogram buckets.
    pub(crate) ttft_buckets: [AtomicU64; TTFT_BUCKET_US.len()],
    /// Sum of observed time-to-first-token durations in microseconds.
    pub(crate) ttft_sum_us: AtomicU64,
    /// Count of observed time-to-first-token observations.
    pub(crate) ttft_count: AtomicU64,
}

impl Metrics {
    fn observe_admission(&self, status: StatusCode) {
        let index = match status {
            status if status.is_success() => 0,
            StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => 1,
            StatusCode::TOO_MANY_REQUESTS => 2,
            StatusCode::BAD_REQUEST | StatusCode::PAYLOAD_TOO_LARGE => 3,
            StatusCode::REQUEST_TIMEOUT | StatusCode::SERVICE_UNAVAILABLE => 4,
            _ => 5,
        };
        self.admission_outcomes[index].fetch_add(1, Ordering::Relaxed);
    }

    fn observe_request(&self, elapsed: Duration) {
        observe_histogram(
            elapsed,
            &self.request_duration_buckets,
            &self.request_duration_sum_us,
            &self.request_duration_count,
            REQUEST_DURATION_BUCKET_US,
        );
    }

    fn observe_generation(&self, elapsed: Duration) {
        observe_histogram(
            elapsed,
            &self.generation_duration_buckets,
            &self.generation_duration_sum_us,
            &self.generation_duration_count,
            GENERATION_DURATION_BUCKET_US,
        );
    }

    fn observe_ttft(&self, elapsed: Duration) {
        observe_histogram(
            elapsed,
            &self.ttft_buckets,
            &self.ttft_sum_us,
            &self.ttft_count,
            TTFT_BUCKET_US,
        );
    }
}

fn observe_histogram(
    elapsed: Duration,
    buckets: &[AtomicU64; 8],
    sum_us: &AtomicU64,
    count: &AtomicU64,
    ceilings_us: [u64; 8],
) {
    let micros = elapsed.as_micros().min(u128::from(u64::MAX)) as u64;
    sum_us.fetch_add(micros, Ordering::Relaxed);
    count.fetch_add(1, Ordering::Relaxed);
    for (bucket, ceiling) in buckets.iter().zip(ceilings_us) {
        if micros <= ceiling {
            bucket.fetch_add(1, Ordering::Relaxed);
        }
    }
}

const HISTOGRAM_BUCKET_LABELS: [&str; 8] =
    ["0.001", "0.005", "0.01", "0.05", "0.1", "0.5", "1", "5"];
const METRICS_SCHEMA_VERSION: &str = "1";

fn render_histogram(
    name: &str,
    help: &str,
    buckets: &[AtomicU64; 8],
    sum_us: &AtomicU64,
    count: &AtomicU64,
) -> String {
    let mut text = format!("# HELP {name} {help}\n# TYPE {name} histogram\n");
    for (label, bucket) in HISTOGRAM_BUCKET_LABELS.iter().zip(buckets) {
        text.push_str(&format!(
            "{name}_bucket{{le=\"{label}\"}} {}\n",
            bucket.load(Ordering::Relaxed)
        ));
    }
    let total = count.load(Ordering::Relaxed);
    text.push_str(&format!(
        "{name}_bucket{{le=\"+Inf\"}} {total}\n{name}_sum {}\n{name}_count {total}\n",
        sum_us.load(Ordering::Relaxed) as f64 / 1_000_000.0
    ));
    text
}

struct RequestMetricsGuard {
    metrics: Arc<Metrics>,
    started: Instant,
}

impl RequestMetricsGuard {
    fn new(metrics: Arc<Metrics>) -> Self {
        metrics.requests_inflight.fetch_add(1, Ordering::Relaxed);
        Self {
            metrics,
            started: Instant::now(),
        }
    }
}

impl Drop for RequestMetricsGuard {
    fn drop(&mut self) {
        self.metrics
            .requests_inflight
            .fetch_sub(1, Ordering::Relaxed);
        self.metrics.observe_request(self.started.elapsed());
    }
}

struct GenerationMetricsGuard {
    metrics: Arc<Metrics>,
    started: Instant,
    first_token_seen: bool,
}

impl GenerationMetricsGuard {
    fn with_start(metrics: Arc<Metrics>, started: Instant) -> Self {
        metrics.generations_active.fetch_add(1, Ordering::Relaxed);
        Self {
            metrics,
            started,
            first_token_seen: false,
        }
    }

    fn observe_first_token(&mut self) {
        if !self.first_token_seen {
            self.first_token_seen = true;
            self.metrics.observe_ttft(self.started.elapsed());
        }
    }
}

impl Drop for GenerationMetricsGuard {
    fn drop(&mut self) {
        self.metrics
            .generations_active
            .fetch_sub(1, Ordering::Relaxed);
        self.metrics.observe_generation(self.started.elapsed());
    }
}

struct StreamDisconnectGuard {
    metrics: Arc<Metrics>,
    completed: bool,
    deadline_state: Arc<AtomicU8>,
}

impl Drop for StreamDisconnectGuard {
    fn drop(&mut self) {
        if !self.completed {
            // Claim retirement before accounting. A read followed by an
            // increment lets the watchdog claim timeout between the two.
            let previous = self
                .deadline_state
                .compare_exchange(
                    STREAM_RUNNING,
                    STREAM_FINISHED,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .unwrap_or_else(|state| state);
            if previous == STREAM_EXPIRED {
                return;
            }
            self.metrics
                .stream_disconnects
                .fetch_add(1, Ordering::Relaxed);
        }
    }
}

const STREAM_RUNNING: u8 = 0;
const STREAM_EXPIRED: u8 = 1;
const STREAM_FINISHED: u8 = 2;

/// Keep the existing bounded event channel, but allow its deadline watchdog to
/// close it even when the HTTP body is not being polled. No relay buffer or
/// model-side timer is added. The receiver lock is never retained across yields.
struct StreamEventReceiver {
    receiver: Arc<tokio::sync::Mutex<mpsc::Receiver<GenEvent>>>,
    deadline: Option<tokio::time::Instant>,
    state: Arc<AtomicU8>,
    metrics: Arc<Metrics>,
    watchdog: Option<tokio::task::JoinHandle<()>>,
}

impl StreamEventReceiver {
    fn new(
        receiver: mpsc::Receiver<GenEvent>,
        started: Instant,
        timeout: Option<Duration>,
        metrics: Arc<Metrics>,
    ) -> Self {
        let started = tokio::time::Instant::from_std(started);
        let deadline = timeout.map(|budget| started.checked_add(budget).unwrap_or(started));
        let receiver = Arc::new(tokio::sync::Mutex::new(receiver));
        let state = Arc::new(AtomicU8::new(STREAM_RUNNING));
        let watchdog = deadline.map(|deadline| {
            let receiver = Arc::downgrade(&receiver);
            let state = state.clone();
            let metrics = metrics.clone();
            tokio::spawn(async move {
                tokio::time::sleep_until(deadline).await;
                if let Some(receiver) = receiver.upgrade() {
                    let mut receiver = receiver.lock().await;
                    if Self::expire(&state, &metrics) {
                        receiver.close();
                    }
                }
            })
        });
        Self {
            receiver,
            deadline,
            state,
            metrics,
            watchdog,
        }
    }

    fn expire(state: &AtomicU8, metrics: &Metrics) -> bool {
        if state
            .compare_exchange(
                STREAM_RUNNING,
                STREAM_EXPIRED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            metrics.stream_timeouts.fetch_add(1, Ordering::Relaxed);
        }
        state.load(Ordering::Acquire) == STREAM_EXPIRED
    }

    async fn recv(&mut self) -> Result<Option<GenEvent>, ()> {
        let mut receiver = self.receiver.lock().await;
        if let Some(deadline) = self.deadline {
            // Check before reading: timeout_at can otherwise accept an already
            // buffered event even when its deadline has elapsed.
            if tokio::time::Instant::now() >= deadline {
                Self::expire(&self.state, &self.metrics);
                receiver.close();
                return Err(());
            }
            match tokio::time::timeout_at(deadline, receiver.recv()).await {
                Ok(event) => Ok(event),
                Err(_) => {
                    Self::expire(&self.state, &self.metrics);
                    receiver.close();
                    Err(())
                }
            }
        } else {
            Ok(receiver.recv().await)
        }
    }

    fn stop_watchdog(&mut self) {
        let _ = self.state.compare_exchange(
            STREAM_RUNNING,
            STREAM_FINISHED,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        if let Some(watchdog) = self.watchdog.take() {
            watchdog.abort();
        }
    }

    async fn finish(&mut self) {
        self.stop_watchdog();
        self.receiver.lock().await.close();
    }
}

impl Drop for StreamEventReceiver {
    fn drop(&mut self) {
        self.stop_watchdog();
    }
}

#[derive(Clone)]
struct AppState {
    jobs: mpsc::Sender<Job>,
    tok: Arc<dyn Tokenizer + Send + Sync>,
    model_id: Arc<str>,
    runtime: RuntimeState,
    max_new_default: usize,
    max_messages: usize,
    max_prompt_bytes: usize,
    max_prompt_tokens: usize,
    max_new_tokens: usize,
    max_total_tokens: usize,
    request_timeout: Option<Duration>,
    chat_template: ChatTemplate,
    metrics: Arc<Metrics>,
}

#[derive(Clone)]
struct RuntimeState {
    runner_runtime_info: Option<crate::generator::RunnerRuntimeInfo>,
    cancellation: CancellationCapabilitiesV1,
    draining: Arc<AtomicBool>,
    worker_alive: Arc<AtomicBool>,
    worker_ready: Arc<AtomicBool>,
    phase: Arc<AtomicU8>,
    backend_faulted: Arc<AtomicBool>,
    backend_faults: Arc<AtomicU64>,
    telemetry: Arc<WorkerTelemetry>,
    production: Option<ProductionReadiness>,
}

/// Build the router. Returns it plus the drain flag — set the flag (then run
/// axum's graceful shutdown) to stop accepting new work and close in-flight
/// streams cleanly.
pub fn build_router(
    generator: Box<dyn Generator>,
    tok: Arc<dyn Tokenizer + Send + Sync>,
    cfg: ServeConfig,
) -> (Router, Arc<AtomicBool>) {
    build_router_with_limits(generator, tok, cfg, RequestLimits::default())
}

/// Build the loopback-only administrative drain router. This surface contains
/// no model or metrics routes: callers can only start graceful drain by
/// setting the same one-way flag used by SIGTERM handling.
pub fn build_admin_router(draining: Arc<AtomicBool>) -> Router {
    Router::new()
        .route("/drain", get(admin_drain).post(admin_drain))
        .with_state(draining)
}

async fn admin_drain(State(draining): State<Arc<AtomicBool>>) -> Response {
    draining.store(true, Ordering::Release);
    (
        StatusCode::ACCEPTED,
        Json(serde_json::json!({"status": "draining"})),
    )
        .into_response()
}

/// Build the router with explicit pre-admission request ceilings.
pub fn build_router_with_limits(
    generator: Box<dyn Generator>,
    tok: Arc<dyn Tokenizer + Send + Sync>,
    cfg: ServeConfig,
    limits: RequestLimits,
) -> (Router, Arc<AtomicBool>) {
    let draining = Arc::new(AtomicBool::new(false));
    let worker_alive = Arc::new(AtomicBool::new(true));
    let phase = Arc::new(AtomicU8::new(PHASE_IDLE));
    let backend_faulted = Arc::new(AtomicBool::new(false));
    let backend_faults = Arc::new(AtomicU64::new(0));
    let telemetry = Arc::new(WorkerTelemetry::default());
    let cancellation = generator.cancellation_capabilities();
    let runner_runtime_info = generator.runner_runtime_info();
    let jobs = spawn_worker(
        generator,
        WorkerSignals {
            draining: draining.clone(),
            worker_alive: worker_alive.clone(),
            phase: phase.clone(),
            backend_faulted: backend_faulted.clone(),
            backend_faults: backend_faults.clone(),
            telemetry: telemetry.clone(),
            latch_backend_faults: false,
        },
        cfg.queue_cap,
    );
    let admission = Arc::new(Admission::legacy(cfg.auth_token.as_deref()));
    build_router_inner(
        jobs,
        tok,
        cfg,
        limits,
        admission,
        RuntimeState {
            draining,
            worker_alive,
            worker_ready: Arc::new(AtomicBool::new(true)),
            phase,
            backend_faulted,
            backend_faults,
            telemetry,
            cancellation,
            runner_runtime_info,
            production: None,
        },
    )
}

/// Build the router with explicit request ceilings, rotating bearer keys and
/// fixed-cardinality per-principal admission control.
///
/// Policy errors are returned before the worker is spawned or a listener can
/// be bound.
pub fn build_router_governed(
    generator: Box<dyn Generator>,
    tok: Arc<dyn Tokenizer + Send + Sync>,
    cfg: ServeConfig,
    limits: RequestLimits,
    policy: AdmissionPolicy,
) -> std::io::Result<(Router, Arc<AtomicBool>)> {
    let admission = Arc::new(Admission::new(cfg.auth_token.as_deref(), policy)?);
    let draining = Arc::new(AtomicBool::new(false));
    let worker_alive = Arc::new(AtomicBool::new(true));
    let phase = Arc::new(AtomicU8::new(PHASE_IDLE));
    let backend_faulted = Arc::new(AtomicBool::new(false));
    let backend_faults = Arc::new(AtomicU64::new(0));
    let telemetry = Arc::new(WorkerTelemetry::default());
    let cancellation = generator.cancellation_capabilities();
    let runner_runtime_info = generator.runner_runtime_info();
    let jobs = spawn_worker(
        generator,
        WorkerSignals {
            draining: draining.clone(),
            worker_alive: worker_alive.clone(),
            phase: phase.clone(),
            backend_faulted: backend_faulted.clone(),
            backend_faults: backend_faults.clone(),
            telemetry: telemetry.clone(),
            latch_backend_faults: false,
        },
        cfg.queue_cap,
    );
    Ok(build_router_inner(
        jobs,
        tok,
        cfg,
        limits,
        admission,
        RuntimeState {
            draining,
            worker_alive,
            worker_ready: Arc::new(AtomicBool::new(true)),
            phase,
            backend_faulted,
            backend_faults,
            telemetry,
            cancellation,
            runner_runtime_info,
            production: None,
        },
    ))
}

/// Build a production router only after strict schema-v3 load admission and a
/// synchronous deterministic one-token self-test. No worker or listener-facing
/// router exists when policy validation or self-test fails.
pub fn build_router_production(
    admitted: AdmittedGeneratorV1,
    tok: Arc<dyn Tokenizer + Send + Sync>,
    cfg: ServeConfig,
    limits: RequestLimits,
    policy: AdmissionPolicy,
) -> std::io::Result<(Router, Arc<AtomicBool>, ProductionReadiness)> {
    build_router_production_mode(admitted, tok, cfg, limits, policy, false)
}

/// Build a loopback-only provisional router without blocking on full-model
/// startup self-test. Structural admission still runs; first request probes
/// execution. Never release-qualified.
pub fn build_router_provisional(
    admitted: AdmittedGeneratorV1,
    tok: Arc<dyn Tokenizer + Send + Sync>,
    cfg: ServeConfig,
    limits: RequestLimits,
    policy: AdmissionPolicy,
) -> std::io::Result<(Router, Arc<AtomicBool>, ProductionReadiness)> {
    build_router_production_mode(admitted, tok, cfg, limits, policy, true)
}

fn build_router_production_mode(
    admitted: AdmittedGeneratorV1,
    tok: Arc<dyn Tokenizer + Send + Sync>,
    cfg: ServeConfig,
    limits: RequestLimits,
    policy: AdmissionPolicy,
    provisional: bool,
) -> std::io::Result<(Router, Arc<AtomicBool>, ProductionReadiness)> {
    let admission = Arc::new(Admission::new(cfg.auth_token.as_deref(), policy)?);
    let prepare = if provisional {
        prepare_provisional_generator
    } else {
        prepare_production_generator
    };
    let (generator, production) = prepare(admitted)
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))?;
    let draining = Arc::new(AtomicBool::new(false));
    let worker_alive = Arc::new(AtomicBool::new(true));
    let phase = Arc::new(AtomicU8::new(PHASE_IDLE));
    let backend_faulted = Arc::new(AtomicBool::new(false));
    let backend_faults = Arc::new(AtomicU64::new(0));
    let telemetry = Arc::new(WorkerTelemetry::default());
    let cancellation = generator.cancellation_capabilities();
    let runner_runtime_info = generator.runner_runtime_info();
    let jobs = spawn_worker(
        generator,
        WorkerSignals {
            draining: draining.clone(),
            worker_alive: worker_alive.clone(),
            phase: phase.clone(),
            backend_faulted: backend_faulted.clone(),
            backend_faults: backend_faults.clone(),
            telemetry: telemetry.clone(),
            latch_backend_faults: true,
        },
        cfg.queue_cap,
    );
    let (router, _) = build_router_inner(
        jobs,
        tok,
        cfg,
        limits,
        admission,
        RuntimeState {
            draining: draining.clone(),
            worker_alive,
            worker_ready: Arc::new(AtomicBool::new(true)),
            phase,
            backend_faulted,
            backend_faults,
            telemetry,
            cancellation,
            runner_runtime_info,
            production: Some(production.clone()),
        },
    );
    Ok((router, draining, production))
}

/// Continuous-batching router (`--batch-slots > 1`): spawns the batched
/// worker (`batch::run_batched`) on its own thread — a fixed slot pool over
/// the M=N decode graph — and routes the same job queue + SSE plumbing at it.
/// Tree/spec endpoints answer 501 in this mode (the pool owns the model).
#[cfg(feature = "cuda")]
pub fn build_router_batched(
    runner: tritium_nn::ModelRunner,
    eos: u32,
    slots: usize,
    tok: Arc<dyn Tokenizer + Send + Sync>,
    cfg: ServeConfig,
) -> std::io::Result<(Router, Arc<AtomicBool>)> {
    build_router_batched_with_limits(runner, eos, slots, tok, cfg, RequestLimits::default())
}

/// Build the continuous-batching router with explicit request ceilings.
#[cfg(feature = "cuda")]
pub fn build_router_batched_with_limits(
    runner: tritium_nn::ModelRunner,
    eos: u32,
    slots: usize,
    tok: Arc<dyn Tokenizer + Send + Sync>,
    cfg: ServeConfig,
    limits: RequestLimits,
) -> std::io::Result<(Router, Arc<AtomicBool>)> {
    let admission = Arc::new(Admission::legacy(cfg.auth_token.as_deref()));
    build_router_batched_inner(runner, None, eos, slots, tok, cfg, limits, admission)
        .map(|(router, draining, _worker_alive)| (router, draining))
}

/// Build the continuous-batching router with an attached ADR 0021 draft
/// model: solo greedy requests decode speculatively and migrate into a batch
/// slot on the next admission ("spec-when-solo, migrate-on-admission",
/// ADR 0032 L3 I0 — see `batch.rs`).
#[cfg(feature = "cuda")]
pub fn build_router_batched_with_draft(
    runner: tritium_nn::ModelRunner,
    draft: tritium_nn::ModelRunner,
    eos: u32,
    slots: usize,
    tok: Arc<dyn Tokenizer + Send + Sync>,
    cfg: ServeConfig,
) -> std::io::Result<(Router, Arc<AtomicBool>)> {
    let admission = Arc::new(Admission::legacy(cfg.auth_token.as_deref()));
    build_router_batched_inner(
        runner,
        Some(draft),
        eos,
        slots,
        tok,
        cfg,
        RequestLimits::default(),
        admission,
    )
    .map(|(router, draining, _worker_alive)| (router, draining))
}

/// Build the continuous-batching router with rotating bearer keys and
/// fixed-cardinality per-principal admission control. `draft` optionally
/// attaches the ADR 0021 drafter for the I0 solo-spec path.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)] // the governed worker's full wiring
pub fn build_router_batched_governed(
    runner: tritium_nn::ModelRunner,
    draft: Option<tritium_nn::ModelRunner>,
    eos: u32,
    slots: usize,
    tok: Arc<dyn Tokenizer + Send + Sync>,
    cfg: ServeConfig,
    limits: RequestLimits,
    policy: AdmissionPolicy,
) -> std::io::Result<(Router, Arc<AtomicBool>)> {
    let admission = Arc::new(Admission::new(cfg.auth_token.as_deref(), policy)?);
    build_router_batched_inner(runner, draft, eos, slots, tok, cfg, limits, admission)
        .map(|(router, draining, _worker_alive)| (router, draining))
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)] // the batched worker's full wiring
fn build_router_batched_inner(
    runner: tritium_nn::ModelRunner,
    draft: Option<tritium_nn::ModelRunner>,
    eos: u32,
    slots: usize,
    tok: Arc<dyn Tokenizer + Send + Sync>,
    cfg: ServeConfig,
    limits: RequestLimits,
    admission: Arc<Admission>,
) -> std::io::Result<(Router, Arc<AtomicBool>, Arc<AtomicBool>)> {
    use std::sync::atomic::Ordering;
    if slots == 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "--batch-slots must be >= 1",
        ));
    }
    let cancellation = CancellationCapabilitiesV1::batched(draft.is_some());
    let (jobs_tx, jobs_rx) = tokio::sync::mpsc::channel(cfg.queue_cap);
    let worker_alive = Arc::new(AtomicBool::new(true));
    let worker_lifecycle = worker_alive.clone();
    let worker_ready = Arc::new(AtomicBool::new(false));
    let draining = Arc::new(AtomicBool::new(false));
    let phase = Arc::new(AtomicU8::new(PHASE_IDLE));
    let backend_faulted = Arc::new(AtomicBool::new(false));
    let backend_faults = Arc::new(AtomicU64::new(0));
    let telemetry = Arc::new(WorkerTelemetry::default());
    let alive = worker_alive.clone();
    let ready = worker_ready.clone();
    let drain_flag = draining.clone();
    let worker_phase = phase.clone();
    let worker_telemetry = telemetry.clone();
    let pool_tokens = cfg.kv_pool_tokens;
    std::thread::Builder::new()
        .name("tritium-serve-batch".into())
        .spawn(move || {
            // Drop guard: liveness flips false even if the loop panics
            // (mirrors the single worker's AliveGuard).
            struct Guard(Arc<AtomicBool>);
            impl Drop for Guard {
                fn drop(&mut self) {
                    self.0.store(false, Ordering::SeqCst);
                }
            }
            let _guard = Guard(alive);
            crate::batch::run_batched(
                runner,
                draft,
                eos,
                slots,
                pool_tokens,
                jobs_rx,
                drain_flag,
                ready,
                worker_phase,
                worker_telemetry,
            );
        })?;
    let (router, draining) = build_router_inner(
        jobs_tx,
        tok,
        cfg,
        limits,
        admission,
        RuntimeState {
            draining,
            worker_alive,
            worker_ready,
            phase,
            backend_faulted,
            backend_faults,
            telemetry,
            cancellation,
            runner_runtime_info: None,
            production: None,
        },
    );
    Ok((router, draining, worker_lifecycle))
}

/// Shared across routes and router clones, unlike a per-route service layer.
struct RequestBudget {
    ordinary: Arc<Semaphore>,
    probes: Arc<Semaphore>,
}

impl RequestBudget {
    fn new(cap: usize) -> Self {
        Self {
            ordinary: Arc::new(Semaphore::new(cap)),
            probes: Arc::new(Semaphore::new(1)),
        }
    }

    fn try_acquire(
        &self,
        method: &Method,
        path: &str,
    ) -> Result<OwnedSemaphorePermit, tokio::sync::TryAcquireError> {
        let probe = method == Method::GET
            && matches!(path, "/health" | "/healthz" | "/readyz" | "/metrics");
        // Normal scrape concurrency uses the shared budget. Only exhausted
        // ordinary capacity invokes the one-slot reserve; otherwise routine
        // concurrent collectors would be unnecessarily serialized.
        self.ordinary.clone().try_acquire_owned().or_else(|error| {
            if probe {
                self.probes.clone().try_acquire_owned()
            } else {
                Err(error)
            }
        })
    }
}

/// Retain admission ownership without a relay, body copy or trailer loss.
struct AdmissionBody {
    inner: Body,
    permit: Option<OwnedSemaphorePermit>,
}

impl HttpBody for AdmissionBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
    ) -> Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
        let frame = Pin::new(&mut self.inner).poll_frame(cx);
        let finished = match &frame {
            Poll::Ready(None | Some(Err(_))) => true,
            Poll::Ready(Some(Ok(_))) => self.inner.is_end_stream(),
            Poll::Pending => false,
        };
        if finished {
            self.permit.take();
        }
        frame
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> http_body::SizeHint {
        self.inner.size_hint()
    }
}

fn hold_request_permit(response: Response, permit: OwnedSemaphorePermit) -> Response {
    if response.body().is_end_stream() {
        return response; // `permit` is dropped for an already-empty body.
    }
    let (parts, inner) = response.into_parts();
    Response::from_parts(
        parts,
        Body::new(AdmissionBody {
            inner,
            permit: Some(permit),
        }),
    )
}

fn build_router_inner(
    jobs: tokio::sync::mpsc::Sender<crate::worker::Job>,
    tok: Arc<dyn Tokenizer + Send + Sync>,
    cfg: ServeConfig,
    limits: RequestLimits,
    admission: Arc<Admission>,
    runtime: RuntimeState,
) -> (Router, Arc<AtomicBool>) {
    let metrics_state = Arc::new(Metrics::default());
    let state = AppState {
        jobs,
        tok,
        model_id: Arc::from(cfg.model_id.as_str()),
        runtime: runtime.clone(),
        max_new_default: cfg.max_new_default,
        max_messages: limits.max_messages,
        max_prompt_bytes: limits.max_prompt_bytes,
        max_prompt_tokens: limits.max_prompt_tokens,
        max_new_tokens: limits.max_new_tokens,
        max_total_tokens: limits.max_total_tokens,
        request_timeout: (cfg.request_timeout_secs > 0)
            .then(|| Duration::from_secs(cfg.request_timeout_secs)),
        chat_template: cfg.chat_template,
        metrics: metrics_state.clone(),
    };
    let mut router = Router::new()
        .route(
            "/v1/chat/completions",
            if cfg.qwen4_greedy {
                post(qwen4_chat)
            } else {
                post(chat_completions)
            },
        )
        .route("/v1/models", get(models))
        .route("/healthz", get(health))
        // Engine contract v1 alias (ADR 0200 §4): same handler, same semantics.
        .route("/health", get(health))
        .route("/readyz", get(readiness))
        .route("/metrics", get(metrics))
        .route("/v1/tree/session", post(tree_session))
        .route("/v1/tree/verify", post(tree_verify))
        .with_state(state.clone())
        // Explicit request-body cap (axum's default, stated rather than
        // implied — threat-model DoS bound).
        .layer(axum::extract::DefaultBodyLimit::max(
            if cfg.qwen4_greedy && limits.max_prompt_bytes > 1 << 20 {
                10 << 20
            } else {
                2 << 20
            },
        ));
    if cfg.request_timeout_secs > 0 {
        // Bound body extraction, handler work, queue wait and buffered
        // generation. Streaming has a second deadline inside its lazy body.
        // A local middleware is used so timeout failures retain the OpenAI
        // error envelope instead of tower-http's empty 408 response.
        let timeout = Duration::from_secs(cfg.request_timeout_secs);
        router = router.layer(axum::middleware::from_fn(
            move |req: axum::extract::Request, next: axum::middleware::Next| async move {
                match tokio::time::timeout(timeout, next.run(req)).await {
                    Ok(response) => response,
                    Err(_) => {
                        (StatusCode::REQUEST_TIMEOUT, Json(request_timeout_error())).into_response()
                    }
                }
            },
        ));
    }
    if cfg.max_concurrent_requests > 0 {
        let budget = Arc::new(RequestBudget::new(cfg.max_concurrent_requests));
        let request_state = Arc::new(state);
        router = router.layer(axum::middleware::from_fn(
            move |req: axum::extract::Request, next: axum::middleware::Next| {
                let budget = budget.clone();
                let request_state = request_state.clone();
                async move {
                    // Preserve fail-closed readiness/drain classification even
                    // when retained responses exhaust ordinary capacity.
                    if is_model_work(req.method(), req.uri().path()) {
                        if request_state.runtime.draining.load(Ordering::Acquire) {
                            let kind = if req.uri().path() == "/v1/chat/completions" {
                                "server_error"
                            } else {
                                "draining"
                            };
                            return api_error(
                                StatusCode::SERVICE_UNAVAILABLE,
                                kind,
                                "server is draining",
                                None,
                            );
                        }
                        if !request_ready(&request_state) {
                            return api_error(
                                StatusCode::SERVICE_UNAVAILABLE,
                                "server_error",
                                "server is not ready",
                                None,
                            );
                        }
                    }
                    let permit = match budget.try_acquire(req.method(), req.uri().path()) {
                        Ok(permit) => permit,
                        Err(_) => {
                            let mut error = ApiError::new(
                                "rate_limit_exceeded",
                                "in-flight request capacity exceeded; retry later",
                                None,
                            );
                            error.error.code = Some("rate_limit_exceeded".to_owned());
                            let mut response =
                                (StatusCode::TOO_MANY_REQUESTS, Json(error)).into_response();
                            response
                                .headers_mut()
                                .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
                            return response;
                        }
                    };
                    hold_request_permit(next.run(req).await, permit)
                }
            },
        ));
    }
    // Authentication and admission share one bounded principal resolution.
    // The middleware covers every endpoint for uniform auth, but charges only
    // routes that can enqueue model work; health and metrics remain probeable
    // by an authenticated operator even when the generation bucket is empty.
    router = router.layer(axum::middleware::from_fn(
        move |req: axum::extract::Request, next: axum::middleware::Next| {
            let admission = admission.clone();
            let metrics = metrics_state.clone();
            async move {
                let started = Instant::now();
                let _request_metrics = RequestMetricsGuard::new(metrics.clone());
                let identity = match RequestIdentity::from_headers(req.headers()) {
                    Some(identity) => identity,
                    None => {
                        metrics.observe_admission(StatusCode::SERVICE_UNAVAILABLE);
                        return api_error(
                            StatusCode::SERVICE_UNAVAILABLE,
                            "service_unavailable",
                            "secure request identity generation unavailable",
                            None,
                        );
                    }
                };
                let method = method_class(req.method());
                let route = route_class(req.method(), req.uri().path());
                let request_metrics = metrics.clone();
                let span = tracing::info_span!(
                    "http.server.request",
                    request_id = %identity.request_id,
                    trace_id = %identity.trace_id,
                    http_route = route,
                    http_method = method,
                    http_status = tracing::field::Empty,
                );
                if let Some(parent) = identity.parent_context() {
                    let _ = span.set_parent(parent);
                }
                async move {
                    let presented = req
                        .headers()
                        .get(axum::http::header::AUTHORIZATION)
                        .and_then(|value| value.to_str().ok())
                        .and_then(|value| value.strip_prefix("Bearer "));
                    let response = match admission.authenticate(presented) {
                        None => {
                            let mut response = api_error(
                                StatusCode::UNAUTHORIZED,
                                "invalid_request_error",
                                "missing or invalid bearer token",
                                None,
                            );
                            response.headers_mut().insert(
                                axum::http::header::WWW_AUTHENTICATE,
                                axum::http::HeaderValue::from_static("Bearer"),
                            );
                            response
                        }
                        Some(principal) => {
                            let governed = is_model_work(req.method(), req.uri().path());
                            if governed
                                && let AdmissionDecision::Reject { retry_after_secs } =
                                    admission.admit(principal)
                            {
                                request_metrics
                                    .rate_rejections
                                    .fetch_add(1, Ordering::Relaxed);
                                let mut response = api_error(
                                    StatusCode::TOO_MANY_REQUESTS,
                                    "rate_limit_exceeded",
                                    "principal request rate exceeded; retry later",
                                    None,
                                );
                                if let Ok(value) =
                                    HeaderValue::from_str(&retry_after_secs.to_string())
                                {
                                    response.headers_mut().insert(header::RETRY_AFTER, value);
                                }
                                response
                            } else {
                                next.run(req).await
                            }
                        }
                    };
                    tracing::Span::current().record("http_status", response.status().as_u16());
                    finish_request(
                        response,
                        &identity,
                        method,
                        route,
                        started,
                        &request_metrics,
                    )
                }
                .instrument(span)
                .await
            }
        },
    ));
    (router, runtime.draining)
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

static ID_COUNTER: AtomicU64 = AtomicU64::new(0);
fn make_id() -> String {
    format!(
        "chatcmpl-{:016x}",
        ID_COUNTER.fetch_add(1, Ordering::Relaxed)
    )
}

struct RequestIdentity {
    request_id: String,
    trace_id: String,
    span_id: String,
    trace_flags: String,
    parent_span_id: Option<String>,
}

const REQUEST_ID_ENTROPY_BYTES: usize = 16;
const TRACE_ID_ENTROPY_BYTES: usize = 16;
const SPAN_ID_ENTROPY_BYTES: usize = 8;
const MAX_IDENTITY_ENTROPY_ATTEMPTS: usize = 4;

impl RequestIdentity {
    fn from_headers(headers: &axum::http::HeaderMap) -> Option<Self> {
        Self::from_headers_with_fill(headers, |bytes| getrandom::fill(bytes).is_ok())
    }

    fn from_headers_with_fill(
        headers: &axum::http::HeaderMap,
        mut fill: impl FnMut(&mut [u8]) -> bool,
    ) -> Option<Self> {
        let mut entropy =
            [0_u8; REQUEST_ID_ENTROPY_BYTES + TRACE_ID_ENTROPY_BYTES + SPAN_ID_ENTROPY_BYTES];
        let parent = headers
            .get("traceparent")
            .and_then(parse_traceparent_parent);
        for _ in 0..MAX_IDENTITY_ENTROPY_ATTEMPTS {
            if !fill(&mut entropy) {
                return None;
            }
            let generated_trace_id = &entropy
                [REQUEST_ID_ENTROPY_BYTES..REQUEST_ID_ENTROPY_BYTES + TRACE_ID_ENTROPY_BYTES];
            let generated_span_id = &entropy[REQUEST_ID_ENTROPY_BYTES + TRACE_ID_ENTROPY_BYTES..];
            if entropy[..REQUEST_ID_ENTROPY_BYTES]
                .iter()
                .all(|byte| *byte == 0)
                || generated_span_id.iter().all(|byte| *byte == 0)
                || (parent.is_none() && generated_trace_id.iter().all(|byte| *byte == 0))
            {
                continue;
            }

            let request_id = format!("tritium-req-{}", hex(&entropy[..REQUEST_ID_ENTROPY_BYTES]));
            let (trace_id, parent_span_id, trace_flags) = parent
                .clone()
                .map(|(trace_id, parent_id, flags)| (trace_id, Some(parent_id), flags))
                .unwrap_or_else(|| (hex(generated_trace_id), None, "01".to_owned()));
            return Some(Self {
                request_id,
                trace_id,
                span_id: hex(generated_span_id),
                trace_flags,
                parent_span_id,
            });
        }
        None
    }

    fn parent_context(&self) -> Option<Context> {
        let span_id = SpanId::from_hex(self.parent_span_id.as_deref()?).ok()?;
        let trace_id = TraceId::from_hex(&self.trace_id).ok()?;
        let flags = u8::from_str_radix(&self.trace_flags, 16).ok()?;
        let remote = SpanContext::new(
            trace_id,
            span_id,
            TraceFlags::new(flags),
            true,
            TraceState::NONE,
        );
        Some(Context::new().with_remote_span_context(remote))
    }
}

fn hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        output.push(HEX[(byte >> 4) as usize] as char);
        output.push(HEX[(byte & 0x0f) as usize] as char);
    }
    output
}

fn parse_traceparent_parent(value: &HeaderValue) -> Option<(String, String, String)> {
    let value = value.to_str().ok()?;
    if !value.is_ascii() || value.len() != 55 {
        return None;
    }
    let bytes = value.as_bytes();
    if bytes[2] != b'-' || bytes[35] != b'-' || bytes[52] != b'-' {
        return None;
    }
    if bytes[0] == b'f' || bytes[0] == b'F' {
        return None;
    }
    let trace_id = &value[3..35];
    let parent_id = &value[36..52];
    let flags = &value[53..55];
    if !is_hex(trace_id) || !is_hex(parent_id) || !is_hex(flags) {
        return None;
    }
    if trace_id.bytes().all(|byte| byte == b'0') || parent_id.bytes().all(|byte| byte == b'0') {
        return None;
    }
    let trace_flags = u8::from_str_radix(flags, 16).ok()? & 0x01;
    Some((
        trace_id.to_ascii_lowercase(),
        parent_id.to_ascii_lowercase(),
        format!("{trace_flags:02x}"),
    ))
}

fn is_hex(value: &str) -> bool {
    value.bytes().all(|byte| {
        byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte) || (b'A'..=b'F').contains(&byte)
    })
}

fn method_class(method: &Method) -> &'static str {
    match *method {
        Method::GET => "GET",
        Method::POST => "POST",
        _ => "OTHER",
    }
}

fn is_model_work(method: &Method, path: &str) -> bool {
    method == Method::POST
        && matches!(
            path,
            "/v1/chat/completions" | "/v1/tree/session" | "/v1/tree/verify"
        )
}

fn route_class(method: &Method, path: &str) -> &'static str {
    match (method, path) {
        (&Method::POST, "/v1/chat/completions") => "chat_completions",
        (&Method::GET, "/v1/models") => "models",
        (&Method::GET, "/healthz" | "/health") => "healthz",
        (&Method::GET, "/readyz") => "readyz",
        (&Method::GET, "/metrics") => "metrics",
        (&Method::POST, "/v1/tree/session") => "tree_session",
        (&Method::POST, "/v1/tree/verify") => "tree_verify",
        _ => "other",
    }
}

fn status_class(status: StatusCode) -> &'static str {
    if status.is_success() {
        "ok"
    } else if status.is_client_error() {
        "client_error"
    } else {
        "server_error"
    }
}

fn error_code(status: StatusCode) -> &'static str {
    match status {
        StatusCode::UNAUTHORIZED => "invalid_authentication",
        StatusCode::BAD_REQUEST => "invalid_request",
        StatusCode::REQUEST_TIMEOUT => "request_timeout",
        StatusCode::TOO_MANY_REQUESTS => "rate_limit_exceeded",
        StatusCode::SERVICE_UNAVAILABLE => "service_unavailable",
        status if status.is_success() => "none",
        status if status.is_client_error() => "client_error",
        _ => "server_error",
    }
}

fn finish_request(
    mut response: Response,
    identity: &RequestIdentity,
    method: &'static str,
    route: &'static str,
    started: Instant,
    metrics: &Metrics,
) -> Response {
    let status = response.status();
    metrics.observe_admission(status);
    let current = tracing::Span::current().context();
    let current_span = current.span();
    let span_context = current_span.span_context();
    let (trace_id, span_id, trace_flags) = if span_context.is_valid() {
        (
            span_context.trace_id().to_string(),
            span_context.span_id().to_string(),
            format!("{:02x}", span_context.trace_flags().to_u8()),
        )
    } else {
        (
            identity.trace_id.clone(),
            identity.span_id.clone(),
            identity.trace_flags.clone(),
        )
    };
    response.headers_mut().insert(
        "x-request-id",
        HeaderValue::from_str(&identity.request_id).expect("request id is valid header value"),
    );
    response.headers_mut().insert(
        "traceparent",
        HeaderValue::from_str(&format!("00-{trace_id}-{span_id}-{trace_flags}"))
            .expect("traceparent is valid header value"),
    );
    eprintln!(
        "{{\"event\":\"http_request\",\"request_id\":\"{}\",\"trace_id\":\"{}\",\"span_id\":\"{}\",\"route\":\"{}\",\"method\":\"{}\",\"status\":{},\"duration_us\":{},\"status_class\":\"{}\",\"error_code\":\"{}\"}}",
        identity.request_id,
        trace_id,
        span_id,
        route,
        method,
        status.as_u16(),
        started.elapsed().as_micros(),
        status_class(status),
        error_code(status),
    );
    response
}

fn api_error(
    status: StatusCode,
    kind: &str,
    msg: impl Into<String>,
    param: Option<&str>,
) -> Response {
    (status, Json(ApiError::new(kind, msg, param))).into_response()
}

fn request_timeout_error() -> ApiError {
    let mut error = ApiError::new(
        "request_timeout_error",
        "request exceeded the configured lifetime",
        None,
    );
    error.error.code = Some("request_timeout".to_owned());
    error
}

fn request_ready(state: &AppState) -> bool {
    state.runtime.worker_alive.load(Ordering::Relaxed)
        && state.runtime.worker_ready.load(Ordering::Acquire)
        && !state.runtime.backend_faulted.load(Ordering::Acquire)
        && state
            .runtime
            .telemetry
            .kv_pool_release_failures_total
            .load(Ordering::Acquire)
            == 0
        && !state.runtime.draining.load(Ordering::Relaxed)
        && state
            .runtime
            .production
            .as_ref()
            .is_none_or(ProductionReadiness::is_serving)
}

fn json_rejection(rejection: JsonRejection) -> Response {
    let (status, message) = match rejection.status() {
        StatusCode::PAYLOAD_TOO_LARGE => (
            StatusCode::PAYLOAD_TOO_LARGE,
            "request body exceeds configured byte limit",
        ),
        StatusCode::UNSUPPORTED_MEDIA_TYPE => (
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "content-type must be application/json",
        ),
        _ => (
            StatusCode::BAD_REQUEST,
            "request body must be valid application/json",
        ),
    };
    api_error(status, "invalid_request_error", message, None)
}

/// Lower the OpenAI sampling fields to the internal [`Sampling`].
///
/// `temperature <= 0` is deterministic greedy, whatever else is set. Any
/// `temperature > 0` samples through [`Sampling::Chain`]: `top_k` (`<= 0` or
/// absent disables), then `top_p` (absent is 1, no cut), then `min_p` (absent
/// is 0), then temperature. An absent `seed` uses a fixed default, so an
/// unseeded request is reproducible too.
fn lower_sampling(req: &ChatRequest) -> Sampling {
    if req.temperature <= 0.0 {
        return Sampling::Greedy;
    }
    Sampling::Chain {
        temp: req.temperature,
        top_k: req
            .top_k
            .filter(|&k| k > 0)
            .map_or(0, |k| usize::try_from(k).unwrap_or(usize::MAX)),
        top_p: req.top_p.unwrap_or(1.0),
        min_p: req.min_p.unwrap_or(0.0),
        seed: req.seed.unwrap_or(0x7A1C_0DE5),
    }
}

mod functions;

/// The Qwen4 route (engine contract v1, ADR 0200 §4): the shared request
/// table, with the sampling fields reclassified by
/// [`GREEDY_ONLY_FIELDS`](crate::dto::GREEDY_ONLY_FIELDS). Accepts the full
/// OpenAI request shape; refuses `temperature > 0`, `logprobs` and the shared
/// table's refused fields with a 400 naming the field; ignores the controls
/// that only shape sampling; and defaults source thinking off.
async fn qwen4_chat(
    state: State<AppState>,
    headers: axum::http::HeaderMap,
    body: Result<Json<functions::Wire>, JsonRejection>,
) -> Response {
    if !headers
        .get(header::CONTENT_TYPE)
        .and_then(|h| h.to_str().ok())
        .is_some_and(|v| {
            v.split(';')
                .next()
                .unwrap_or("")
                .trim()
                .eq_ignore_ascii_case("application/json")
        })
    {
        return api_error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "invalid_request_error",
            "content-type must be application/json",
            None,
        );
    }
    let wire = match body {
        Ok(Json(wire)) => wire,
        Err(e) if e.status() == StatusCode::PAYLOAD_TOO_LARGE => {
            return api_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "invalid_request_error",
                "request body exceeds configured byte limit",
                None,
            );
        }
        Err(_) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid chat request",
                None,
            );
        }
    };
    let session = match wire.tritium_session.as_deref() {
        None => None,
        Some(key) if key.len() == 64 && key.bytes().all(|b| b.is_ascii_hexdigit()) => {
            Some(*blake3::hash(key.as_bytes()).as_bytes())
        }
        _ => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "expected 64 hex digits",
                Some("tritium_session"),
            );
        }
    };
    let explicit = wire.temperature;
    let (mut req, functions) = match wire.prepare() {
        Ok(x) => x,
        Err((field, msg)) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                msg,
                Some(field),
            );
        }
    };
    req.temperature = explicit.unwrap_or(0.0);
    if let Some((field, message)) = req.refused_field_greedy_only() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            message,
            Some(field),
        );
    }
    // Ignored here: they only shape sampling, and this route never samples.
    req.top_p = None;
    req.top_k = None;
    req.min_p = None;
    req.seed = None;
    let mut controls = req.chat_template_kwargs.unwrap_or_default();
    controls.enable_thinking.get_or_insert(false);
    req.chat_template_kwargs = Some(controls);
    complete(state.0, req, functions, session).await
}

async fn chat_completions(
    State(st): State<AppState>,
    request: Result<Json<ChatRequest>, JsonRejection>,
) -> Response {
    let req = match request {
        Ok(Json(req)) => req,
        Err(rejection) => return json_rejection(rejection),
    };
    complete(st, req, None, None).await
}

async fn complete(
    st: AppState,
    req: ChatRequest,
    functions: Option<functions::Functions>,
    session: Option<[u8; 32]>,
) -> Response {
    if st.runtime.draining.load(Ordering::Relaxed) {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "server is draining",
            None,
        );
    }
    if !request_ready(&st) {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "server is not ready",
            None,
        );
    }
    if let Some((field, message)) = req.refused_field() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            message,
            Some(field),
        );
    }
    if req.top_logprobs.is_some() && !req.logprobs {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "top_logprobs requires logprobs: true",
            Some("top_logprobs"),
        );
    }
    if req.top_logprobs.is_some_and(|k| k > 20) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "top_logprobs must be in [0, 20]",
            Some("top_logprobs"),
        );
    }
    if !req.stream && req.stream_options.is_some() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "stream_options is only allowed when stream is true",
            Some("stream_options"),
        );
    }
    if req.messages.is_empty() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages must not be empty",
            Some("messages"),
        );
    }
    if req.messages.len() > st.max_messages {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("messages supports at most {} entries", st.max_messages),
            Some("messages"),
        );
    }
    let contents = match req
        .messages
        .iter()
        .map(|message| message.content.text())
        .collect::<Result<Vec<_>, _>>()
    {
        Ok(contents) => contents,
        Err(message) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                message,
                Some("messages"),
            );
        }
    };
    let prompt_bytes =
        req.messages
            .iter()
            .zip(&contents)
            .try_fold(0_usize, |total, (message, content)| {
                total
                    .checked_add(message.role.len())?
                    .checked_add(content.len())
            });
    if prompt_bytes.is_none_or(|bytes| bytes > st.max_prompt_bytes) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "message roles and contents exceed the {} byte prompt limit",
                st.max_prompt_bytes
            ),
            Some("messages"),
        );
    }
    if !(0.0..=2.0).contains(&req.temperature) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "temperature must be in [0, 2]",
            Some("temperature"),
        );
    }
    // LAMU's standalone REPL uses OpenAI's conventional `default` model
    // selector when talking to a single-model endpoint. Treat it as an alias
    // for configured model_id; responses still report the authenticated ID.
    if req.model.as_str() != "default" && req.model.as_str() != &*st.model_id {
        return api_error(
            StatusCode::NOT_FOUND,
            "model_not_found",
            format!("model {:?} not found", req.model),
            Some("model"),
        );
    }
    let stops = req
        .stop
        .clone()
        .map(StopField::into_vec)
        .unwrap_or_default();
    if stops.len() > 4 {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "stop supports at most 4 sequences",
            Some("stop"),
        );
    }
    if stops.iter().any(String::is_empty) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "stop sequences must be non-empty",
            Some("stop"),
        );
    }
    if let Some(p) = req.top_p
        && !(p.is_finite() && p > 0.0 && p <= 1.0)
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "top_p must be in (0, 1]",
            Some("top_p"),
        );
    }
    if let Some(p) = req.min_p
        && !(p.is_finite() && (0.0..=1.0).contains(&p))
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "min_p must be in [0, 1]",
            Some("min_p"),
        );
    }
    if req.max_tokens == Some(0) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "max_tokens must be >= 1",
            Some("max_tokens"),
        );
    }
    if req.max_completion_tokens == Some(0) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "max_completion_tokens must be >= 1",
            Some("max_completion_tokens"),
        );
    }
    if let (Some(a), Some(b)) = (req.max_tokens, req.max_completion_tokens)
        && a != b
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "max_tokens and max_completion_tokens disagree; send one",
            Some("max_completion_tokens"),
        );
    }
    let max_tokens = req.max_tokens.or(req.max_completion_tokens);

    let messages: Vec<_> = req
        .messages
        .iter()
        .zip(&contents)
        .map(|(m, content)| (m.role.as_str(), content.as_ref()))
        .collect();
    let thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|args| args.enable_thinking);
    let render_options = thinking.map_or_else(ChatRenderOptions::default, |enabled| {
        ChatRenderOptions::default().with_thinking(enabled)
    });
    let render_param = if thinking.is_some() {
        "chat_template_kwargs"
    } else {
        "messages"
    };
    let rendered = if let Some(f) = &functions {
        f.render(
            st.tok.as_ref(),
            thinking.unwrap_or(false),
            st.max_prompt_bytes,
        )
    } else {
        st.tok
            .render_chat_prompt_with_options(&messages, render_options, st.max_prompt_bytes)
            .map_err(|e| e.to_string())
    };
    let prompt_text = match rendered {
        Ok(Some(prompt)) => prompt,
        Ok(None) if thinking.is_none() => st.chat_template.render(messages.iter().copied()),
        Ok(None) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "explicit chat_template_kwargs require a source-rendered prompt",
                Some("chat_template_kwargs"),
            );
        }
        Err(error) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                error.to_string(),
                Some(render_param),
            );
        }
    };
    let tokenization_span = tracing::info_span!("model.tokenize");
    let tokenized = {
        let _entered = tokenization_span.enter();
        st.tok.encode(&prompt_text)
    };
    let prompt_tokens = match tokenized {
        Ok(t) => t,
        Err(e) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                e.to_string(),
                Some("messages"),
            );
        }
    };
    if prompt_tokens.is_empty() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "prompt is empty after tokenization",
            Some("messages"),
        );
    }
    let prompt_len = prompt_tokens.len();
    let max_new = max_tokens.map_or(st.max_new_default, |m| m as usize);
    if let Some(info) = st.runtime.runner_runtime_info
        && prompt_len > info.max_context
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "tokenized prompt exceeds admitted model context {}",
                info.max_context
            ),
            Some("messages"),
        );
    }
    if prompt_len > st.max_prompt_tokens {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "tokenized prompt exceeds the {} token limit",
                st.max_prompt_tokens
            ),
            Some("messages"),
        );
    }
    if max_new > st.max_new_tokens {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "max_tokens exceeds the {} token completion limit",
                st.max_new_tokens
            ),
            Some("max_tokens"),
        );
    }
    if prompt_len
        .checked_add(max_new)
        .is_none_or(|tokens| tokens > st.max_total_tokens)
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "prompt plus max_tokens exceeds the {} token request limit",
                st.max_total_tokens
            ),
            Some("max_tokens"),
        );
    }
    let logprobs_k = req.logprobs.then(|| req.top_logprobs.unwrap_or(0) as usize);
    let gen_req = GenRequest {
        prompt_tokens,
        max_new,
        logprobs: logprobs_k,
        sampling: lower_sampling(&req),
        stop_eos: true,
    };

    let (tx, rx) = mpsc::channel::<GenEvent>(64);
    // Start latency accounting before queue admission so generation duration
    // includes bounded queue wait, not only response-body consumption.
    let generation_started = Instant::now();
    let request_span = tracing::Span::current();
    let queue_span = tracing::info_span!(
        parent: &request_span,
        "model.queue",
        queue_wait_us = tracing::field::Empty,
    );
    match st.jobs.try_send(Job::Generate {
        req: gen_req,
        session,
        request_span,
        queue_span,
        accepted_at: Some(generation_started),
        tx,
    }) {
        Ok(()) => {
            st.metrics.chat_requests.fetch_add(1, Ordering::Relaxed);
            st.metrics
                .tokens_in
                .fetch_add(prompt_len as u64, Ordering::Relaxed);
        }
        Err(mpsc::error::TrySendError::Full(_)) => {
            st.metrics.queue_rejections.fetch_add(1, Ordering::Relaxed);
            let mut r = api_error(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_exceeded",
                "server is at capacity; retry shortly",
                None,
            );
            r.headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
            return r;
        }
        Err(mpsc::error::TrySendError::Closed(_)) => {
            return api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "server is shutting down",
                None,
            );
        }
    }

    if let Some(f) = functions {
        return f
            .response(&st, rx, req, prompt_len, generation_started)
            .await;
    }
    if req.stream {
        let include_usage = req.stream_options.is_some_and(|o| o.include_usage);
        stream_response(
            rx,
            st.tok.clone(),
            req.model,
            stops,
            st.metrics.clone(),
            generation_started,
            include_usage.then_some(prompt_len),
            st.request_timeout,
        )
    } else {
        nonstream_response(
            rx,
            st.tok.clone(),
            req.model,
            prompt_len,
            stops,
            st.metrics.clone(),
            generation_started,
        )
        .await
    }
}

async fn nonstream_response(
    mut rx: mpsc::Receiver<GenEvent>,
    tok: Arc<dyn Tokenizer + Send + Sync>,
    model: String,
    prompt_len: usize,
    stops: Vec<String>,
    metrics: Arc<Metrics>,
    generation_started: Instant,
) -> Response {
    let mut generation_metrics =
        GenerationMetricsGuard::with_start(metrics.clone(), generation_started);
    let eos = tok.eos();
    let detok_ref = tok.clone();
    // Mirror the streaming loop: incremental detok + stop-matcher, BREAK on a
    // stop hit (dropping `rx` cancels the worker's generation) — so stop
    // strings no longer burn decode budget past the match, and
    // usage.completion_tokens agrees with the streamed accounting.
    let mut detok = IncrementalDetok::new(tok);
    let mut matcher = StopMatcher::new(stops);
    let mut text = String::new();
    let mut completion_tokens = 0usize;
    let mut logprob_rows: Vec<Vec<(u32, f32)>> = Vec::new();
    let mut fr = FinishReason::Stop;
    while let Some(ev) = rx.recv().await {
        match ev {
            GenEvent::Token(t, lp) => {
                if t != eos {
                    generation_metrics.observe_first_token();
                    completion_tokens += 1;
                    metrics.tokens_out.fetch_add(1, Ordering::Relaxed);
                    if let Some(lp) = lp {
                        logprob_rows.push(lp);
                    }
                }
                let Ok(piece) = detok.push(t, false) else {
                    return api_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        "token decoding failed",
                        None,
                    );
                };
                if !piece.is_empty() {
                    let (emit, hit) = matcher.feed(&piece);
                    text.push_str(&emit);
                    if hit {
                        fr = FinishReason::Stop;
                        break;
                    }
                }
            }
            GenEvent::Done(reason) => {
                let Ok(tail) = detok.push(eos, true) else {
                    return api_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        "token decoding failed",
                        None,
                    );
                };
                let (emit, hit) = matcher.feed(&tail);
                text.push_str(&emit);
                fr = if hit { FinishReason::Stop } else { reason };
                text.push_str(&matcher.flush());
                break;
            }
            GenEvent::Error(e) => {
                return api_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e, None);
            }
        }
    }
    let completion = ChatCompletion {
        id: make_id(),
        object: "chat.completion",
        created: now_secs(),
        model,
        choices: vec![Choice {
            index: 0,
            message: ChatMessage {
                role: "assistant".to_owned(),
                content: text,
            },
            finish_reason: fr.as_str().to_owned(),
            logprobs: (!logprob_rows.is_empty())
                .then(|| render_logprobs(&logprob_rows, detok_ref.as_ref())),
        }],
        usage: Usage {
            prompt_tokens: prompt_len,
            completion_tokens,
            total_tokens: prompt_len + completion_tokens,
        },
    };
    Json(completion).into_response()
}

/// Lower `(token, logprob)` rows into the OpenAI logprobs shape. Row layout:
/// sampled token first, then the top-k alternatives.
fn render_logprobs(
    rows: &[Vec<(u32, f32)>],
    tok: &(dyn Tokenizer + Send + Sync),
) -> crate::dto::ChoiceLogprobs {
    let piece = |id: u32| tok.decode(&[id]).unwrap_or_default();
    crate::dto::ChoiceLogprobs {
        content: rows
            .iter()
            .filter_map(|row| {
                let (t, lp) = *row.first()?;
                let text = piece(t);
                Some(crate::dto::TokenLogprob {
                    bytes: text.as_bytes().to_vec(),
                    token: text,
                    logprob: lp,
                    top_logprobs: row[1..]
                        .iter()
                        .map(|&(alt, alp)| {
                            let atext = piece(alt);
                            crate::dto::TopLogprob {
                                bytes: atext.as_bytes().to_vec(),
                                token: atext,
                                logprob: alp,
                            }
                        })
                        .collect(),
                })
            })
            .collect(),
    }
}

fn sse_data(chunk: &ChatChunk) -> Event {
    Event::default().data(serde_json::to_string(chunk).unwrap_or_default())
}

#[allow(clippy::too_many_arguments)] // wire contract keeps stream controls explicit
fn stream_response(
    rx: mpsc::Receiver<GenEvent>,
    tok: Arc<dyn Tokenizer + Send + Sync>,
    model: String,
    stops: Vec<String>,
    metrics: Arc<Metrics>,
    generation_started: Instant,
    // `Some(prompt_tokens)` when the client asked for
    // `stream_options.include_usage`: emit the final usage chunk.
    usage_prompt_len: Option<usize>,
    // Absolute lifetime measured from queue admission. Unlike tower's
    // service-future timeout, this remains active after SSE headers resolve.
    timeout: Option<Duration>,
) -> Response {
    let id = make_id();
    let created = now_secs();
    let detok_eos = tok.eos();
    let stream_tok = tok.clone();
    let mut rx = StreamEventReceiver::new(rx, generation_started, timeout, metrics.clone());
    let disconnect = StreamDisconnectGuard {
        metrics: metrics.clone(),
        completed: false,
        deadline_state: rx.state.clone(),
    };
    let generation_metrics =
        GenerationMetricsGuard::with_start(metrics.clone(), generation_started);
    let request_span = tracing::Span::current();
    let stream_span = tracing::info_span!(
        parent: &request_span,
        "http.server.stream",
        emitted_tokens = tracing::field::Empty,
        finish_reason = tracing::field::Empty,
    );
    let stream = async_stream::stream! {
        // Retain the request span until lazy SSE consumption finishes, rather
        // than closing the root when only response headers have been sent.
        let _request_span_lifetime = request_span;
        let mut generation_metrics = generation_metrics;
        let mut disconnect = disconnect;
        // 1. role-first chunk
        yield Ok::<Event, std::convert::Infallible>(sse_data(&role_chunk(&id, created, &model)));

        let mut detok = IncrementalDetok::new(tok);
        let mut matcher = StopMatcher::new(stops);
        let mut completion_tokens = 0usize;
        let mut pending_rows: Vec<Vec<(u32, f32)>> = Vec::new();
        let mut finish = FinishReason::Stop;
        let mut stopped_by_string = false;
        let mut errored = false;
        let mut timed_out = false;

        loop {
            let next = match rx.recv().await {
                Ok(event) => event,
                Err(()) => {
                    timed_out = true;
                    break;
                }
            };
            let Some(ev) = next else { break };
            match ev {
                GenEvent::Token(t, lp) => {
                    // Count like the non-stream path: eos terminates, it is
                    // not an emitted completion token.
                    if t != detok_eos {
                        generation_metrics.observe_first_token();
                        metrics.tokens_out.fetch_add(1, Ordering::Relaxed);
                        completion_tokens += 1;
                        // Buffer the row: text may be held back (StopMatcher
                        // partial match, mid-codepoint byte-level token), so
                        // records ride the NEXT chunk that actually emits —
                        // no row is ever dropped (review finding).
                        if let Some(lp) = lp {
                            pending_rows.push(lp);
                        }
                    }
                    let Ok(text) = detok.push(t, false) else {
                        errored = true;
                        break;
                    };
                    if !text.is_empty() {
                        let (emit, hit) = matcher.feed(&text);
                        if !emit.is_empty() {
                            let mut chunk = content_chunk(&id, created, &model, &emit);
                            if !pending_rows.is_empty() {
                                chunk.choices[0].logprobs = Some(render_logprobs(
                                    &pending_rows,
                                    stream_tok.as_ref(),
                                ));
                                pending_rows.clear();
                            }
                            yield Ok(sse_data(&chunk));
                        }
                        if hit {
                            stopped_by_string = true;
                            finish = FinishReason::Stop;
                            break;
                        }
                    }
                }
                GenEvent::Done(fr) => {
                    let Ok(tail) = detok.push(detok_eos, true) else {
                        errored = true;
                        break;
                    };
                    let (emit, hit) = matcher.feed(&tail);
                    if !emit.is_empty() {
                        yield Ok(sse_data(&content_chunk(&id, created, &model, &emit)));
                    }
                    stopped_by_string = hit;
                    finish = if hit { FinishReason::Stop } else { fr };
                    break;
                }
                // Surface a backend error distinctly (finish_reason "error"), not a
                // clean "stop" — a streaming client must be able to detect failure.
                GenEvent::Error(_) => { errored = true; break; }
            }
        }

        // Retire cancellation and close model delivery before terminal yields;
        // a client retaining a completed body must not leave a timer alive.
        rx.finish().await;
        if timed_out {
            let error = request_timeout_error();
            yield Ok(Event::default().data(serde_json::to_string(&error).unwrap_or_default()));
        } else if errored {
            yield Ok(sse_data(&error_chunk(&id, created, &model)));
        } else {
            if !stopped_by_string {
                let tail = matcher.flush();
                if !tail.is_empty() {
                    let mut chunk = content_chunk(&id, created, &model, &tail);
                    if !pending_rows.is_empty() {
                        chunk.choices[0].logprobs =
                            Some(render_logprobs(&pending_rows, stream_tok.as_ref()));
                        pending_rows.clear();
                    }
                    yield Ok(sse_data(&chunk));
                }
            }
            // Rows still pending (empty flush tail, or a stop-string hit
            // whose matched token never emitted): carry them on an
            // empty-content chunk so streamed rows == non-streamed rows.
            if !pending_rows.is_empty() {
                let mut chunk = content_chunk(&id, created, &model, "");
                chunk.choices[0].logprobs =
                    Some(render_logprobs(&pending_rows, stream_tok.as_ref()));
                yield Ok(sse_data(&chunk));
            }
            yield Ok(sse_data(&terminal_chunk(&id, created, &model, finish)));
            // OpenAI stream_options.include_usage: one final chunk with
            // empty choices carrying the token accounting.
            if let Some(prompt_tokens) = usage_prompt_len {
                yield Ok(sse_data(&crate::sse::usage_chunk(
                    &id,
                    created,
                    &model,
                    prompt_tokens,
                    completion_tokens,
                )));
            }
        }
        disconnect.completed = true;
        tracing::Span::current().record("emitted_tokens", completion_tokens);
        tracing::Span::current().record("finish_reason", finish.as_str());
        yield Ok(Event::default().data("[DONE]"));
    }
    .instrument(stream_span);
    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn models(State(st): State<AppState>) -> Response {
    Json(ModelList {
        object: "list",
        data: vec![ModelEntry {
            id: st.model_id.to_string(),
            object: "model",
            created: now_secs(),
            owned_by: "tritium",
        }],
    })
    .into_response()
}

fn effective_queue_depth(channel_depth: usize, parked_jobs: u64) -> usize {
    channel_depth.saturating_add(usize::try_from(parked_jobs).unwrap_or(usize::MAX))
}

fn queue_depth(st: &AppState) -> usize {
    effective_queue_depth(
        st.jobs.max_capacity() - st.jobs.capacity(),
        st.runtime
            .telemetry
            .parked_queue_jobs
            .load(Ordering::Acquire),
    )
}

async fn health(State(st): State<AppState>) -> Response {
    let queue_depth = queue_depth(&st);
    let cancellation = serde_json::json!({
        "schema": CancellationCapabilitiesV1::SCHEMA,
        "checkpoints": st.runtime.cancellation,
        "kernel_preemption": false,
        "qualification": "not_assessed",
    });
    if !st.runtime.worker_alive.load(Ordering::Relaxed) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "status": "unhealthy",
                "detail": "decode worker stopped",
                "cancellation": cancellation,
                "model": &*st.model_id,
            })),
        )
            .into_response();
    }
    if st.runtime.backend_faulted.load(Ordering::Acquire) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "status": "unhealthy",
                "detail": "backend fault latched",
                "cancellation": cancellation,
                "model": &*st.model_id,
                "worker_alive": true,
            })),
        )
            .into_response();
    }
    if st
        .runtime
        .telemetry
        .kv_pool_release_failures_total
        .load(Ordering::Acquire)
        > 0
    {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "status": "unhealthy",
                "detail": "paged KV reclamation fault latched",
                "cancellation": cancellation,
                "model": &*st.model_id,
                "worker_alive": true,
            })),
        )
            .into_response();
    }
    Json(serde_json::json!({
        "status": "ok",
        "cancellation": cancellation,
        "model": &*st.model_id,
        "worker_alive": true,
        "draining": st.runtime.draining.load(Ordering::Relaxed),
        "queue_depth": queue_depth,
        // RFC 0001: disclose the numerics domain this process serves. The
        // tier/rungs are parsed once at model build from these env vars
        // (loud-reject on typos — a process with an invalid value never gets
        // this far). `kernel_tier` is the RESOLVED tier, mirroring
        // `kernel_tier_from_env` (unset and "" both parse to exact), not a
        // raw env echo. NOTE: `fast` is a per-route claim — verifies outside
        // the fused contract (head_dim > 128, paged/slots arenas, eager
        // fallback) still run exact numerics in a fast-tier process.
        "kernel_tier": match std::env::var("TRITIUM_KERNEL_TIER").as_deref() {
            Ok("fast") => "fast",
            _ => "exact",
        },
        "kv_dtype": std::env::var("TRITIUM_KV")
            .ok()
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| {
                // Legacy alias honored by kv_dtype_from_env.
                if std::env::var("TRITIUM_KV_F16").is_ok_and(|v| v == "1") {
                    "f16".into()
                } else {
                    "f32".into()
                }
            }),
        "lm_head": std::env::var("TRITIUM_LM_HEAD").unwrap_or_else(|_| "f16".into()),
    }))
    .into_response()
}

async fn readiness(State(st): State<AppState>) -> Response {
    let worker_alive = st.runtime.worker_alive.load(Ordering::Relaxed);
    let worker_ready = st.runtime.worker_ready.load(Ordering::Acquire);
    let draining = st.runtime.draining.load(Ordering::Relaxed);
    let backend_faulted = st.runtime.backend_faulted.load(Ordering::Acquire);
    let kv_pool_reclamation_faulted = st
        .runtime
        .telemetry
        .kv_pool_release_failures_total
        .load(Ordering::Acquire)
        > 0;
    let queue_depth = queue_depth(&st);
    let artifact_ready = st
        .runtime
        .production
        .as_ref()
        .is_none_or(|state| state.is_serving());
    let ready = worker_alive
        && worker_ready
        && !draining
        && !backend_faulted
        && !kv_pool_reclamation_faulted
        && artifact_ready;
    let status = if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        status,
        Json(serde_json::json!({
            "status": if ready { "ready" } else { "not_ready" },
            "model": &*st.model_id,
            "worker_alive": worker_alive,
            "draining": draining,
            "backend_faulted": backend_faulted,
            "kv_pool_reclamation_faulted": kv_pool_reclamation_faulted,
            "queue_depth": queue_depth,
            "production_artifact": st.runtime.production.is_some(),
            "artifact_ready": artifact_ready,
            "release_gate": if st.runtime.production.is_some() {
                "production_artifact_admitted"
            } else {
                "legacy_compatibility"
            },
            "startup_receipt": st.runtime.production.as_ref().map(ProductionReadiness::receipt),
            "runtime_info": st.runtime.runner_runtime_info.map(|info| serde_json::json!({
                "execution": match info.execution {
                    tritium_spec::DecoderExecution::Host => "host",
                    tritium_spec::DecoderExecution::ResidentDeviceF32 => "resident_device_f32",
                    _ => "unknown",
                },
                "max_context": info.max_context,
                "max_segment_tokens": info.max_segment_tokens,
                "resident_payload_bytes": info.resident_payload_bytes,
                "resource_admission": info.resource_admission,
            })),
        })),
    )
        .into_response()
}

/// Prometheus text exposition (behind the same auth as everything else).
/// Gauges are scrape-time reads; counters live in [`Metrics`].
async fn metrics(State(st): State<AppState>) -> Response {
    let queue_depth = queue_depth(&st);
    let phase = st.runtime.phase.load(Ordering::Acquire);
    let request_buckets = st
        .metrics
        .request_duration_buckets
        .iter()
        .map(|bucket| bucket.load(Ordering::Relaxed));
    let request_buckets: Vec<u64> = request_buckets.collect();
    let generation_buckets: Vec<u64> = st
        .metrics
        .generation_duration_buckets
        .iter()
        .map(|bucket| bucket.load(Ordering::Relaxed))
        .collect();
    let ttft_buckets: Vec<u64> = st
        .metrics
        .ttft_buckets
        .iter()
        .map(|bucket| bucket.load(Ordering::Relaxed))
        .collect();
    let worker = &st.runtime.telemetry;
    let queue_wait_histogram = render_histogram(
        "tritium_queue_wait_seconds",
        "Time from accepted request to decode-worker admission.",
        &worker.queue_wait_buckets,
        &worker.queue_wait_sum_us,
        &worker.queue_wait_count,
    );
    let prefill_histogram = render_histogram(
        "tritium_prefill_duration_seconds",
        "Decode-worker model prefill duration.",
        &worker.prefill_buckets,
        &worker.prefill_sum_us,
        &worker.prefill_count,
    );
    let decode_histogram = render_histogram(
        "tritium_decode_duration_seconds",
        "Decode-worker token-generation duration after first token callback.",
        &worker.decode_buckets,
        &worker.decode_sum_us,
        &worker.decode_count,
    );
    let (artifact_loaded_bytes, artifact_resident_bytes) = st
        .runtime
        .production
        .as_ref()
        .map(|readiness| {
            let receipt = readiness.receipt();
            (receipt.loaded_bundle_bytes, receipt.resident_bytes)
        })
        .unwrap_or((0, 0));
    let body = format!(
        "# HELP tritium_metrics_schema_info Exposition schema version (fixed).\n\
         # TYPE tritium_metrics_schema_info gauge\n\
         tritium_metrics_schema_info{{version=\"{METRICS_SCHEMA_VERSION}\"}} 1\n\
         # HELP tritium_admission_outcomes_total Request admission outcomes by fixed result class.\n\
         # TYPE tritium_admission_outcomes_total counter\n\
         tritium_admission_outcomes_total{{outcome=\"accepted\"}} {}\n\
         tritium_admission_outcomes_total{{outcome=\"unauthenticated\"}} {}\n\
         tritium_admission_outcomes_total{{outcome=\"rate_limited\"}} {}\n\
         tritium_admission_outcomes_total{{outcome=\"invalid_request\"}} {}\n\
         tritium_admission_outcomes_total{{outcome=\"unavailable\"}} {}\n\
         tritium_admission_outcomes_total{{outcome=\"server_error\"}} {}\n\
         # HELP tritium_chat_requests_total Chat completions accepted into the queue.\n\
         # TYPE tritium_chat_requests_total counter\n\
         tritium_chat_requests_total {}\n\
         # HELP tritium_queue_rejections_total Requests 429'd because the job queue was full.\n\
         # TYPE tritium_queue_rejections_total counter\n\
         tritium_queue_rejections_total {}\n\
         # HELP tritium_rate_rejections_total Requests 429'd by per-principal admission control.\n\
         # TYPE tritium_rate_rejections_total counter\n\
         tritium_rate_rejections_total {}\n\
         # HELP tritium_tokens_out_total Completion tokens emitted to clients.\n\
         # TYPE tritium_tokens_out_total counter\n\
         tritium_tokens_out_total {}\n\
         # HELP tritium_tokens_in_total Prompt tokens accepted into the generation queue.\n\
         # TYPE tritium_tokens_in_total counter\n\
         tritium_tokens_reused_total {}\n\
         tritium_prefill_submitted_tokens {}\n\
         tritium_prefill_prompt_tokens {}\n\
         tritium_tokens_in_total {}\n\
         # HELP tritium_decode_tokens_total Decode-token intervals observed by the worker.\n\
         # TYPE tritium_decode_tokens_total counter\n\
         tritium_decode_tokens_total {}\n\
         # HELP tritium_decode_token_duration_seconds_sum Sum of wall-clock intervals between decode tokens.\n\
         # TYPE tritium_decode_token_duration_seconds_sum counter\n\
         tritium_decode_token_duration_seconds_sum {}\n\
         # HELP tritium_decode_token_duration_seconds_count Decode-token intervals observed.\n\
         # TYPE tritium_decode_token_duration_seconds_count counter\n\
         tritium_decode_token_duration_seconds_count {}\n\
         # HELP tritium_stream_timeouts_total Streaming generations cancelled at their lifetime deadline.\n\
         # TYPE tritium_stream_timeouts_total counter\n\
         tritium_stream_timeouts_total {}\n\
         # HELP tritium_stream_disconnects_total SSE bodies dropped before terminal completion.\n\
         # TYPE tritium_stream_disconnects_total counter\n\
         tritium_stream_disconnects_total {}\n\
         # HELP tritium_requests_inflight HTTP requests inside router middleware.\n\
         # TYPE tritium_requests_inflight gauge\n\
         tritium_requests_inflight {}\n\
         # HELP tritium_generations_active Accepted chat generations awaiting or receiving model events.\n\
         # TYPE tritium_generations_active gauge\n\
         tritium_generations_active {}\n\
         # HELP tritium_request_duration_seconds HTTP request duration, fixed buckets.\n\
         # TYPE tritium_request_duration_seconds histogram\n\
         tritium_request_duration_seconds_bucket{{le=\"0.001\"}} {}\n\
         tritium_request_duration_seconds_bucket{{le=\"0.005\"}} {}\n\
         tritium_request_duration_seconds_bucket{{le=\"0.01\"}} {}\n\
         tritium_request_duration_seconds_bucket{{le=\"0.05\"}} {}\n\
         tritium_request_duration_seconds_bucket{{le=\"0.1\"}} {}\n\
         tritium_request_duration_seconds_bucket{{le=\"0.5\"}} {}\n\
         tritium_request_duration_seconds_bucket{{le=\"1\"}} {}\n\
         tritium_request_duration_seconds_bucket{{le=\"5\"}} {}\n\
         tritium_request_duration_seconds_bucket{{le=\"+Inf\"}} {}\n\
         tritium_request_duration_seconds_sum {}\n\
         tritium_request_duration_seconds_count {}\n\
         # HELP tritium_generation_duration_seconds End-to-end accepted generation duration, including queue wait.\n\
         # TYPE tritium_generation_duration_seconds histogram\n\
         tritium_generation_duration_seconds_bucket{{le=\"0.001\"}} {}\n\
         tritium_generation_duration_seconds_bucket{{le=\"0.005\"}} {}\n\
         tritium_generation_duration_seconds_bucket{{le=\"0.01\"}} {}\n\
         tritium_generation_duration_seconds_bucket{{le=\"0.05\"}} {}\n\
         tritium_generation_duration_seconds_bucket{{le=\"0.1\"}} {}\n\
         tritium_generation_duration_seconds_bucket{{le=\"0.5\"}} {}\n\
         tritium_generation_duration_seconds_bucket{{le=\"1\"}} {}\n\
         tritium_generation_duration_seconds_bucket{{le=\"5\"}} {}\n\
         tritium_generation_duration_seconds_bucket{{le=\"+Inf\"}} {}\n\
         tritium_generation_duration_seconds_sum {}\n\
         tritium_generation_duration_seconds_count {}\n\
         # HELP tritium_time_to_first_token_seconds Time from generation admission to first emitted token.\n\
         # TYPE tritium_time_to_first_token_seconds histogram\n\
         tritium_time_to_first_token_seconds_bucket{{le=\"0.001\"}} {}\n\
         tritium_time_to_first_token_seconds_bucket{{le=\"0.005\"}} {}\n\
         tritium_time_to_first_token_seconds_bucket{{le=\"0.01\"}} {}\n\
         tritium_time_to_first_token_seconds_bucket{{le=\"0.05\"}} {}\n\
         tritium_time_to_first_token_seconds_bucket{{le=\"0.1\"}} {}\n\
         tritium_time_to_first_token_seconds_bucket{{le=\"0.5\"}} {}\n\
         tritium_time_to_first_token_seconds_bucket{{le=\"1\"}} {}\n\
         tritium_time_to_first_token_seconds_bucket{{le=\"5\"}} {}\n\
         tritium_time_to_first_token_seconds_bucket{{le=\"+Inf\"}} {}\n\
         tritium_time_to_first_token_seconds_sum {}\n\
         tritium_time_to_first_token_seconds_count {}\n\
         {}{}{}\n\
         # HELP tritium_queue_depth Jobs waiting in the channel or worker parked slot.\n\
         # TYPE tritium_queue_depth gauge\n\
         tritium_queue_depth {}\n\
         # HELP tritium_worker_alive Decode worker liveness (1 = alive).\n\
         # TYPE tritium_worker_alive gauge\n\
         tritium_worker_alive {}\n\
         # HELP tritium_backend_faults_total Backend faults observed by the decode worker.\n\
         # TYPE tritium_backend_faults_total counter\n\
         tritium_backend_faults_total {}\n\
         # HELP tritium_backend_faulted Latched production backend fault state.\n\
         # TYPE tritium_backend_faulted gauge\n\
         tritium_backend_faulted {}\n\
         # HELP tritium_artifact_loaded_bytes Bytes read from the admitted model bundle.\n\
         # TYPE tritium_artifact_loaded_bytes gauge\n\
         tritium_artifact_loaded_bytes {}\n\
         # HELP tritium_artifact_resident_bytes Steady-state bytes resident for the admitted model.\n\
         # TYPE tritium_artifact_resident_bytes gauge\n\
         tritium_artifact_resident_bytes {}\n\
         # HELP tritium_kv_pool_capacity_tokens Logical token capacity of the shared paged-KV pool (zero for dense batches).\n\
         # TYPE tritium_kv_pool_capacity_tokens gauge\n\
         tritium_kv_pool_capacity_tokens {}\n\
         # HELP tritium_kv_pool_free_tokens Logical tokens currently free in the shared paged-KV pool (zero for dense batches).\n\
         # TYPE tritium_kv_pool_free_tokens gauge\n\
         tritium_kv_pool_free_tokens {}\n\
         # HELP tritium_kv_pool_reservations_total Successful paged-KV page reservation operations.\n\
         # TYPE tritium_kv_pool_reservations_total counter\n\
         tritium_kv_pool_reservations_total {}\n\
         # HELP tritium_kv_pool_releases_total Successful paged-KV page release operations.\n\
         # TYPE tritium_kv_pool_releases_total counter\n\
         tritium_kv_pool_releases_total {}\n\
         # HELP tritium_kv_pool_release_failures_total Failed paged-KV page release attempts.\n\
         # TYPE tritium_kv_pool_release_failures_total counter\n\
         tritium_kv_pool_release_failures_total {}\n\
         # HELP tritium_worker_phase Current decode-worker phase as one-hot fixed-cardinality gauges.\n\
         # TYPE tritium_worker_phase gauge\n\
         tritium_worker_phase{{phase=\"idle\"}} {}\n\
         tritium_worker_phase{{phase=\"prefill\"}} {}\n\
         tritium_worker_phase{{phase=\"decode\"}} {}\n\
         # HELP tritium_spec_verifies_total Spec-decode tree verifies.\n\
         # TYPE tritium_spec_verifies_total counter\n\
         tritium_spec_verifies_total {}\n\
         # HELP tritium_spec_committed_total Tokens committed by spec verifies.\n\
         # TYPE tritium_spec_committed_total counter\n\
         tritium_spec_committed_total {}\n\
         # HELP tritium_spec_suppressed_plain_total Plain-decode tokens committed while adaptive spec suppression was engaged (TRITIUM_SPEC_ADAPTIVE).\n\
         # TYPE tritium_spec_suppressed_plain_total counter\n\
         tritium_spec_suppressed_plain_total {}\n\
         # HELP tritium_spec_floor Adaptive-spec breakeven floor last applied by the governor (the fixed fallback until the cost model warms).\n\
         # TYPE tritium_spec_floor gauge\n\
         tritium_spec_floor{{path=\"solo\"}} {}\n\
         tritium_spec_floor{{path=\"batched\"}} {}\n\
         # HELP tritium_spec_cost_us Measured spec-decode phase wall-cost EWMA in microseconds (0 until the first sample).\n\
         # TYPE tritium_spec_cost_us gauge\n\
         tritium_spec_cost_us{{phase=\"verify\"}} {}\n\
         tritium_spec_cost_us{{phase=\"plain\"}} {}\n\
         tritium_spec_cost_us{{phase=\"draft_token\"}} {}\n\
         tritium_spec_cost_us{{phase=\"draft_resync\"}} {}\n\
         tritium_spec_cost_us{{phase=\"verify_round\"}} {}\n\
         tritium_spec_cost_us{{phase=\"lockstep\"}} {}\n",
        st.metrics.admission_outcomes[0].load(Ordering::Relaxed),
        st.metrics.admission_outcomes[1].load(Ordering::Relaxed),
        st.metrics.admission_outcomes[2].load(Ordering::Relaxed),
        st.metrics.admission_outcomes[3].load(Ordering::Relaxed),
        st.metrics.admission_outcomes[4].load(Ordering::Relaxed),
        st.metrics.admission_outcomes[5].load(Ordering::Relaxed),
        st.metrics.chat_requests.load(Ordering::Relaxed),
        st.metrics.queue_rejections.load(Ordering::Relaxed),
        st.metrics.rate_rejections.load(Ordering::Relaxed),
        st.metrics.tokens_out.load(Ordering::Relaxed),
        worker.progress.reused.load(Ordering::Relaxed),
        worker.progress.submitted.load(Ordering::Relaxed),
        worker.progress.prompt.load(Ordering::Relaxed),
        st.metrics.tokens_in.load(Ordering::Relaxed),
        worker.decode_token_count.load(Ordering::Relaxed),
        worker.decode_token_sum_us.load(Ordering::Relaxed) as f64 / 1_000_000.0,
        worker.decode_token_count.load(Ordering::Relaxed),
        st.metrics.stream_timeouts.load(Ordering::Relaxed),
        st.metrics.stream_disconnects.load(Ordering::Relaxed),
        st.metrics.requests_inflight.load(Ordering::Relaxed),
        st.metrics.generations_active.load(Ordering::Relaxed),
        request_buckets[0],
        request_buckets[1],
        request_buckets[2],
        request_buckets[3],
        request_buckets[4],
        request_buckets[5],
        request_buckets[6],
        request_buckets[7],
        st.metrics.request_duration_count.load(Ordering::Relaxed),
        st.metrics.request_duration_sum_us.load(Ordering::Relaxed) as f64 / 1_000_000.0,
        st.metrics.request_duration_count.load(Ordering::Relaxed),
        generation_buckets[0],
        generation_buckets[1],
        generation_buckets[2],
        generation_buckets[3],
        generation_buckets[4],
        generation_buckets[5],
        generation_buckets[6],
        generation_buckets[7],
        st.metrics.generation_duration_count.load(Ordering::Relaxed),
        st.metrics
            .generation_duration_sum_us
            .load(Ordering::Relaxed) as f64
            / 1_000_000.0,
        st.metrics.generation_duration_count.load(Ordering::Relaxed),
        ttft_buckets[0],
        ttft_buckets[1],
        ttft_buckets[2],
        ttft_buckets[3],
        ttft_buckets[4],
        ttft_buckets[5],
        ttft_buckets[6],
        ttft_buckets[7],
        st.metrics.ttft_count.load(Ordering::Relaxed),
        st.metrics.ttft_sum_us.load(Ordering::Relaxed) as f64 / 1_000_000.0,
        st.metrics.ttft_count.load(Ordering::Relaxed),
        queue_wait_histogram,
        prefill_histogram,
        decode_histogram,
        queue_depth,
        u8::from(st.runtime.worker_alive.load(Ordering::Relaxed)),
        st.runtime.backend_faults.load(Ordering::Relaxed),
        u8::from(st.runtime.backend_faulted.load(Ordering::Acquire)),
        artifact_loaded_bytes,
        artifact_resident_bytes,
        worker.kv_pool_capacity_tokens.load(Ordering::Acquire),
        worker.kv_pool_free_tokens.load(Ordering::Acquire),
        worker.kv_pool_reservations_total.load(Ordering::Relaxed),
        worker.kv_pool_releases_total.load(Ordering::Relaxed),
        worker
            .kv_pool_release_failures_total
            .load(Ordering::Relaxed),
        u8::from(phase == PHASE_IDLE),
        u8::from(phase == PHASE_PREFILL),
        u8::from(phase == PHASE_DECODE),
        crate::generator::SPEC_VERIFIES.load(Ordering::Relaxed),
        crate::generator::SPEC_COMMITTED.load(Ordering::Relaxed),
        crate::generator::SPEC_SUPPRESSED_PLAIN.load(Ordering::Relaxed),
        f64::from_bits(crate::generator::SPEC_FLOOR_SOLO.load(Ordering::Relaxed)),
        f64::from_bits(crate::generator::SPEC_FLOOR_BATCHED.load(Ordering::Relaxed)),
        crate::generator::SPEC_COST.verify.mean_us().unwrap_or(0.0),
        crate::generator::SPEC_COST.plain.mean_us().unwrap_or(0.0),
        crate::generator::SPEC_COST
            .draft_tok
            .mean_us()
            .unwrap_or(0.0),
        // Probe-time drafter re-sync (telemetry only — never in the floors;
        // see SpecCostModel::draft_resync).
        crate::generator::SPEC_COST
            .draft_resync
            .mean_us()
            .unwrap_or(0.0),
        crate::generator::SPEC_COST
            .verify_round
            .mean_us()
            .unwrap_or(0.0),
        crate::generator::SPEC_COST
            .lockstep
            .mean_us()
            .unwrap_or(0.0),
    );
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4")], body).into_response()
}

// ───────────────────── BASTION tree-verify surface (ADR 0014) ─────────────────────
//
// The stateful spec-decode boundary an external orchestrator (e.g. LAMU driving a
// block-diffusion drafter) uses:
//
//   POST /v1/tree/session  {"prompt_tokens":[...]}      → {"pending_token":t1}
//   POST /v1/tree/verify   {"tokens":[t1,d..],"parents":[-1,..]}
//                                                        → {"committed":[...]}
//
// One session at a time (the worker owns one model); a chat completion invalidates
// it — in batched mode (`--batch-slots > 1`, C4) the same contract reads: a chat
// ADMISSION closes the session while already-running chat streams coexist with
// it. Node 0 of every verify tree must be the current pending token; the new
// pending token is the last committed element. Backends without the CUDA
// device-resident decoder answer 501.

#[derive(serde::Deserialize)]
struct TreeSessionRequest {
    prompt_tokens: Vec<u32>,
}

#[derive(serde::Deserialize)]
struct TreeVerifyRequest {
    tokens: Vec<u32>,
    parents: Vec<i32>,
}

async fn tree_session(
    State(st): State<AppState>,
    request: Result<Json<TreeSessionRequest>, JsonRejection>,
) -> Response {
    let req = match request {
        Ok(Json(req)) => req,
        Err(rejection) => return json_rejection(rejection),
    };
    if st.runtime.draining.load(Ordering::Relaxed) {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "draining",
            "server is draining",
            None,
        );
    }
    if !request_ready(&st) {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "server is not ready",
            None,
        );
    }
    let (resp_tx, resp_rx) = tokio::sync::oneshot::channel();
    if let Err(e) = st.jobs.try_send(Job::OpenTreeSession {
        prompt: req.prompt_tokens,
        resp: resp_tx,
    }) {
        return tree_queue_error(e);
    }
    match resp_rx.await {
        Ok(Ok(pending)) => Json(serde_json::json!({ "pending_token": pending })).into_response(),
        Ok(Err(e)) => tree_error(&e),
        Err(_) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            "worker dropped the request",
            None,
        ),
    }
}

async fn tree_verify(
    State(st): State<AppState>,
    request: Result<Json<TreeVerifyRequest>, JsonRejection>,
) -> Response {
    let req = match request {
        Ok(Json(req)) => req,
        Err(rejection) => return json_rejection(rejection),
    };
    if st.runtime.draining.load(Ordering::Relaxed) {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "draining",
            "server is draining",
            None,
        );
    }
    if !request_ready(&st) {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "server is not ready",
            None,
        );
    }
    let (resp_tx, resp_rx) = tokio::sync::oneshot::channel();
    if let Err(e) = st.jobs.try_send(Job::TreeVerify {
        tokens: req.tokens,
        parents: req.parents,
        resp: resp_tx,
    }) {
        return tree_queue_error(e);
    }
    match resp_rx.await {
        Ok(Ok(committed)) => Json(serde_json::json!({ "committed": committed })).into_response(),
        Ok(Err(e)) => tree_error(&e),
        Err(_) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            "worker dropped the request",
            None,
        ),
    }
}

/// Queue submission failures, matching the chat path's semantics: Full → 429
/// with Retry-After; Closed (dead/shutting-down worker) → 503, so tree
/// clients don't spin forever on a dead server.
fn tree_queue_error(e: mpsc::error::TrySendError<Job>) -> Response {
    match e {
        mpsc::error::TrySendError::Full(_) => {
            let mut r = api_error(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_exceeded",
                "decode queue full; retry shortly",
                None,
            );
            r.headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
            r
        }
        mpsc::error::TrySendError::Closed(_) => api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "shutting_down",
            "server is shutting down",
            None,
        ),
    }
}

/// Map worker-side tree errors to HTTP by VARIANT (no string sniffing —
/// a CUDA driver message containing "not supported" stays a 500).
fn tree_error(e: &TreeOpError) -> Response {
    let (code, kind) = match e {
        TreeOpError::Draining(_) => (StatusCode::SERVICE_UNAVAILABLE, "draining"),
        TreeOpError::Unsupported(_) => (StatusCode::NOT_IMPLEMENTED, "tree_unsupported"),
        TreeOpError::Conflict(_) => (StatusCode::CONFLICT, "tree_session_closed"),
        TreeOpError::BadRequest(_) => (StatusCode::BAD_REQUEST, "tree_bad_request"),
        TreeOpError::Internal(_) => (StatusCode::INTERNAL_SERVER_ERROR, "internal_error"),
    };
    api_error(code, kind, e.to_string(), None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    #[tokio::test]
    async fn cancellation_capabilities_survive_every_unhealthy_diagnostic() {
        for fault in 0..3 {
            let (jobs, _receiver) = mpsc::channel(1);
            let telemetry = Arc::new(WorkerTelemetry::default());
            if fault == 2 {
                telemetry
                    .kv_pool_release_failures_total
                    .store(1, Ordering::Release);
            }
            let (router, _) = build_router_inner(
                jobs,
                Arc::new(crate::IdPassthroughTokenizer::default()),
                ServeConfig::default(),
                RequestLimits::default(),
                Arc::new(Admission::legacy(None)),
                RuntimeState {
                    cancellation: CancellationCapabilitiesV1::default(),
                    runner_runtime_info: None,
                    draining: Arc::new(AtomicBool::new(false)),
                    worker_alive: Arc::new(AtomicBool::new(fault != 0)),
                    worker_ready: Arc::new(AtomicBool::new(true)),
                    phase: Arc::new(AtomicU8::new(PHASE_IDLE)),
                    backend_faulted: Arc::new(AtomicBool::new(fault == 1)),
                    backend_faults: Arc::new(AtomicU64::new(u64::from(fault == 1))),
                    telemetry,
                    production: None,
                },
            );
            let response = router
                .oneshot(Request::get("/healthz").body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            let body: serde_json::Value =
                serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes())
                    .unwrap();
            assert_eq!(
                body["cancellation"]["schema"],
                CancellationCapabilitiesV1::SCHEMA
            );
            assert_eq!(
                body["cancellation"]["checkpoints"],
                serde_json::to_value(CancellationCapabilitiesV1::default()).unwrap()
            );
            assert_eq!(body["cancellation"]["qualification"], "not_assessed");
            assert_eq!(body["cancellation"]["kernel_preemption"], false);
        }
    }

    #[cfg(feature = "cuda")]
    #[tokio::test]
    async fn cancellation_capabilities_batched_router_declares_cooperative_lockstep() {
        for has_draft in [false, true] {
            let Some(runner) = crate::test_support::tiny_cuda_runner(16) else {
                return;
            };
            let tok = Arc::new(crate::IdPassthroughTokenizer::default());
            let draft = has_draft.then(|| crate::test_support::tiny_cuda_runner(16).unwrap());
            // Cross the actual worker constructor seam and retain its existing
            // liveness signal. Public router builders still return the old pair.
            let (router, draining, alive) = build_router_batched_inner(
                runner,
                draft,
                7,
                2,
                tok,
                ServeConfig::default(),
                RequestLimits::default(),
                Arc::new(Admission::legacy(None)),
            )
            .unwrap();
            tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    let ready = router
                        .clone()
                        .oneshot(Request::get("/readyz").body(Body::empty()).unwrap())
                        .await
                        .unwrap();
                    if ready.status() == StatusCode::OK {
                        break;
                    }
                    assert!(alive.load(Ordering::Acquire), "batch initialization failed");
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .expect("bounded batch startup");
            let response = router
                .clone()
                .oneshot(Request::get("/healthz").body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let body: serde_json::Value =
                serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes())
                    .unwrap();
            assert_eq!(
                body["cancellation"]["checkpoints"],
                serde_json::to_value(CancellationCapabilitiesV1::batched(has_draft)).unwrap()
            );
            assert_eq!(
                body["cancellation"]["checkpoints"]["generation"],
                "cooperative_boundaries"
            );
            assert_eq!(
                body["cancellation"]["checkpoints"]["batch_decode"],
                "cooperative_boundaries"
            );
            assert_eq!(body["cancellation"]["qualification"], "not_assessed");
            draining.store(true, Ordering::Release);
            drop(router);
            tokio::time::timeout(Duration::from_secs(5), async {
                while alive.load(Ordering::Acquire) {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .expect("worker must retire its models before CUDA process teardown");
        }
    }

    #[test]
    fn request_budget_reserves_only_exact_get_probe_routes() {
        let budget = RequestBudget::new(1);
        let ordinary = budget.try_acquire(&Method::GET, "/v1/models").unwrap();
        assert!(budget.try_acquire(&Method::POST, "/healthz").is_err());
        assert!(budget.try_acquire(&Method::GET, "/metrics/extra").is_err());
        let probe = budget.try_acquire(&Method::GET, "/readyz").unwrap();
        assert!(budget.try_acquire(&Method::GET, "/healthz").is_err());
        assert!(
            budget
                .try_acquire(&Method::POST, "/v1/tree/verify")
                .is_err()
        );
        drop(probe);
        assert!(budget.try_acquire(&Method::GET, "/metrics").is_ok());
        drop(ordinary);
        assert!(
            budget
                .try_acquire(&Method::POST, "/v1/tree/session")
                .is_ok()
        );
    }

    #[test]
    fn request_budget_probes_use_idle_capacity_before_the_reserve() {
        let budget = RequestBudget::new(8);
        let mut held = Vec::new();
        for _ in 0..8 {
            held.push(budget.try_acquire(&Method::GET, "/metrics").unwrap());
        }
        assert_eq!(budget.ordinary.available_permits(), 0);
        assert_eq!(budget.probes.available_permits(), 1);
        held.push(budget.try_acquire(&Method::GET, "/healthz").unwrap());
        assert_eq!(budget.probes.available_permits(), 0);
        assert!(budget.try_acquire(&Method::GET, "/readyz").is_err());
        assert!(budget.try_acquire(&Method::GET, "/v1/models").is_err());
        drop(held);
        assert_eq!(budget.ordinary.available_permits(), 8);
        assert_eq!(budget.probes.available_permits(), 1);
    }

    #[tokio::test]
    async fn admission_body_preserves_trailers_and_releases_at_eof() {
        let budget = RequestBudget::new(1);
        let permit = budget.try_acquire(&Method::GET, "/v1/models").unwrap();
        let frames = async_stream::stream! {
            yield Ok::<_, std::io::Error>(http_body::Frame::data(Bytes::from_static(b"fixture")));
            let mut trailers = axum::http::HeaderMap::new();
            trailers.insert("x-fixture-trailer", HeaderValue::from_static("preserved"));
            yield Ok(http_body::Frame::trailers(trailers));
        };
        let inner = Body::new(http_body_util::StreamBody::new(frames));
        let mut body = hold_request_permit(Response::new(inner), permit).into_body();
        assert_eq!(budget.ordinary.available_permits(), 0);
        let data = body.frame().await.unwrap().unwrap().into_data().unwrap();
        assert_eq!(data, Bytes::from_static(b"fixture"));
        assert_eq!(budget.ordinary.available_permits(), 0);
        let trailers = body
            .frame()
            .await
            .unwrap()
            .unwrap()
            .into_trailers()
            .unwrap();
        assert_eq!(trailers["x-fixture-trailer"], "preserved");
        assert!(body.frame().await.is_none());
        assert_eq!(budget.ordinary.available_permits(), 1);
        drop(body);
        assert_eq!(budget.ordinary.available_permits(), 1);
    }

    #[tokio::test]
    async fn admission_body_releases_on_error_without_waiting_for_drop() {
        let budget = RequestBudget::new(1);
        let permit = budget.try_acquire(&Method::GET, "/v1/models").unwrap();
        let inner = Body::from_stream(async_stream::stream! {
            yield Err::<Bytes, _>(std::io::Error::other("fixture body failure"));
        });
        let mut body = hold_request_permit(Response::new(inner), permit).into_body();
        assert_eq!(budget.ordinary.available_permits(), 0);
        assert!(body.frame().await.unwrap().is_err());
        assert_eq!(budget.ordinary.available_permits(), 1);
        drop(body);
        assert_eq!(budget.ordinary.available_permits(), 1);
    }

    #[test]
    fn admission_body_empty_and_unpolled_drop_release_exactly_once() {
        let budget = RequestBudget::new(1);
        let permit = budget.try_acquire(&Method::GET, "/v1/models").unwrap();
        let empty = hold_request_permit(Response::new(Body::empty()), permit);
        assert_eq!(budget.ordinary.available_permits(), 1);
        drop(empty);
        let permit = budget.try_acquire(&Method::GET, "/v1/models").unwrap();
        let unpolled = hold_request_permit(Response::new(Body::from("fixture")), permit);
        assert_eq!(budget.ordinary.available_permits(), 0);
        drop(unpolled);
        assert_eq!(budget.ordinary.available_permits(), 1);
    }

    #[test]
    fn queue_depth_includes_the_worker_owned_parked_job() {
        assert_eq!(effective_queue_depth(0, 0), 0);
        assert_eq!(effective_queue_depth(0, 1), 1);
        assert_eq!(effective_queue_depth(3, 1), 4);
        assert_eq!(effective_queue_depth(usize::MAX, 1), usize::MAX);
    }

    #[test]
    fn request_identity_rejects_an_exhausted_zero_entropy_source() {
        let headers = axum::http::HeaderMap::new();
        let mut attempts = 0;
        let identity = RequestIdentity::from_headers_with_fill(&headers, |bytes| {
            attempts += 1;
            bytes.fill(0);
            true
        });

        assert!(identity.is_none());
        assert_eq!(attempts, MAX_IDENTITY_ENTROPY_ATTEMPTS);
    }

    #[test]
    fn request_identity_stops_when_secure_entropy_is_unavailable() {
        let headers = axum::http::HeaderMap::new();
        let identity = RequestIdentity::from_headers_with_fill(&headers, |_| false);

        assert!(identity.is_none());
    }

    struct BackendFail;

    impl Generator for BackendFail {
        fn generate(
            &mut self,
            _req: &GenRequest,
            _on_step: &mut dyn FnMut(crate::generator::Step) -> bool,
        ) -> Result<(), crate::generator::GenError> {
            Err(crate::generator::GenError::Backend(
                "device lost".to_owned(),
            ))
        }

        fn n_ctx(&self) -> usize {
            4096
        }

        fn vocab(&self) -> usize {
            128_256
        }
    }

    fn latching_router() -> (Router, Arc<WorkerTelemetry>) {
        let cfg = ServeConfig::default();
        let draining = Arc::new(AtomicBool::new(false));
        let worker_alive = Arc::new(AtomicBool::new(true));
        let phase = Arc::new(AtomicU8::new(PHASE_IDLE));
        let backend_faulted = Arc::new(AtomicBool::new(false));
        let backend_faults = Arc::new(AtomicU64::new(0));
        let telemetry = Arc::new(WorkerTelemetry::default());
        let jobs = spawn_worker(
            Box::new(BackendFail),
            WorkerSignals {
                draining: draining.clone(),
                worker_alive: worker_alive.clone(),
                phase: phase.clone(),
                backend_faulted: backend_faulted.clone(),
                backend_faults: backend_faults.clone(),
                telemetry: telemetry.clone(),
                latch_backend_faults: true,
            },
            cfg.queue_cap,
        );
        let router = build_router_inner(
            jobs,
            Arc::new(crate::IdPassthroughTokenizer::default()),
            cfg,
            RequestLimits::default(),
            Arc::new(Admission::legacy(None)),
            RuntimeState {
                draining,
                worker_alive,
                worker_ready: Arc::new(AtomicBool::new(true)),
                phase,
                backend_faulted,
                backend_faults,
                telemetry: telemetry.clone(),
                cancellation: CancellationCapabilitiesV1::default(),
                runner_runtime_info: None,
                production: None,
            },
        )
        .0;
        (router, telemetry)
    }

    fn chat_request() -> Request<Body> {
        Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"tritium","messages":[{"role":"user","content":"1"}]}"#,
            ))
            .unwrap()
    }

    #[test]
    fn qwen_template_preserves_roles_and_adds_generation_prefix() {
        let rendered =
            ChatTemplate::QwenIm.render([("system", " be safe "), ("user", " hello ")].into_iter());
        assert_eq!(
            rendered,
            "<|im_start|>system\nbe safe<|im_end|>\n\
             <|im_start|>user\nhello<|im_end|>\n\
             <|im_start|>assistant\n"
        );
    }

    #[tokio::test]
    async fn qwen4_refuses_sampling_and_unsupported_fields_before_generation() {
        let cfg = ServeConfig {
            qwen4_greedy: true,
            ..Default::default()
        };
        let (router, _) = build_router(
            Box::new(BackendFail),
            Arc::new(crate::IdPassthroughTokenizer::default()),
            cfg,
        );
        for (option, param) in [
            (r#""temperature":0.5"#, Some("temperature")),
            (r#""temperature":1"#, Some("temperature")),
            (r#""logprobs":true"#, Some("logprobs")),
            (r#""top_logprobs":2"#, Some("top_logprobs")),
            (r#""frequency_penalty":1"#, Some("frequency_penalty")),
            (r#""tools":[{"type":"function"}]"#, Some("tools")),
            (r#""temperature":0,"temperature":1"#, None),
            (r#""messages":"not a list""#, None),
        ] {
            let request = Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(format!(
                    r#"{{"model":"tritium","messages":[{{"role":"user","content":"1"}}],{option}}}"#
                )))
                .unwrap();
            let response = router.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{option}");
            let body = response.into_body().collect().await.unwrap().to_bytes();
            let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(value["error"]["type"], "invalid_request_error", "{option}");
            match param {
                Some(param) => {
                    assert_eq!(value["error"]["param"], param, "{option}");
                    let message = value["error"]["message"].as_str().unwrap();
                    assert!(message.contains(param), "{message}");
                }
                None => assert_eq!(value["error"]["message"], "invalid chat request"),
            }
        }
    }

    #[test]
    fn admission_outcomes_use_fixed_status_classes() {
        let metrics = Metrics::default();
        for status in [
            StatusCode::OK,
            StatusCode::UNAUTHORIZED,
            StatusCode::TOO_MANY_REQUESTS,
            StatusCode::BAD_REQUEST,
            StatusCode::SERVICE_UNAVAILABLE,
            StatusCode::INTERNAL_SERVER_ERROR,
        ] {
            metrics.observe_admission(status);
        }
        let observed: Vec<u64> = metrics
            .admission_outcomes
            .iter()
            .map(|value| value.load(Ordering::Relaxed))
            .collect();
        assert_eq!(observed, vec![1; ADMISSION_OUTCOME_LABELS.len()]);
    }

    #[tokio::test]
    async fn stream_event_receiver_finish_stops_watchdog() {
        let metrics = Arc::new(Metrics::default());
        let (tx, rx) = mpsc::channel(64);
        let mut receiver = StreamEventReceiver::new(
            rx,
            Instant::now(),
            Some(Duration::from_millis(10)),
            metrics.clone(),
        );
        receiver.finish().await;
        assert!(receiver.watchdog.is_none());
        assert!(tx.is_closed());
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert_eq!(receiver.state.load(Ordering::Acquire), STREAM_FINISHED);
        assert_eq!(metrics.stream_timeouts.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn stream_disconnect_and_timeout_claim_one_outcome() {
        for timeout_first in [false, true] {
            let metrics = Arc::new(Metrics::default());
            let state = Arc::new(AtomicU8::new(STREAM_RUNNING));
            let disconnect = StreamDisconnectGuard {
                metrics: metrics.clone(),
                completed: false,
                deadline_state: state.clone(),
            };
            if timeout_first {
                assert!(StreamEventReceiver::expire(&state, &metrics));
            }
            drop(disconnect);
            if !timeout_first {
                assert!(
                    !StreamEventReceiver::expire(&state, &metrics),
                    "disconnect must retire the deadline before it can claim a second outcome"
                );
            }
            assert_eq!(
                metrics.stream_timeouts.load(Ordering::Relaxed)
                    + metrics.stream_disconnects.load(Ordering::Relaxed),
                1
            );
        }
    }

    #[tokio::test]
    async fn stream_event_receiver_drop_closes_without_late_timeout() {
        let metrics = Arc::new(Metrics::default());
        let (tx, rx) = mpsc::channel(64);
        let receiver = StreamEventReceiver::new(
            rx,
            Instant::now(),
            Some(Duration::from_millis(10)),
            metrics.clone(),
        );
        let weak_receiver = Arc::downgrade(&receiver.receiver);
        let state = receiver.state.clone();
        drop(receiver);
        assert!(weak_receiver.upgrade().is_none());
        assert!(tx.is_closed());
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert_eq!(state.load(Ordering::Acquire), STREAM_FINISHED);
        assert_eq!(metrics.stream_timeouts.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn stream_event_receiver_expiry_is_counted_once() {
        let metrics = Arc::new(Metrics::default());
        let (tx, rx) = mpsc::channel(64);
        let mut receiver = StreamEventReceiver::new(
            rx,
            Instant::now(),
            Some(Duration::from_millis(10)),
            metrics.clone(),
        );
        tokio::time::timeout(Duration::from_secs(2), tx.closed())
            .await
            .expect("watchdog must close an unpolled receiver");
        assert_eq!(metrics.stream_timeouts.load(Ordering::Relaxed), 1);
        assert!(receiver.recv().await.is_err());
        receiver.finish().await;
        assert_eq!(receiver.state.load(Ordering::Acquire), STREAM_EXPIRED);
        assert_eq!(metrics.stream_timeouts.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn stream_event_receiver_disabled_deadline_preserves_events() {
        let metrics = Arc::new(Metrics::default());
        let (tx, rx) = mpsc::channel(64);
        let mut receiver = StreamEventReceiver::new(rx, Instant::now(), None, metrics.clone());
        assert!(receiver.watchdog.is_none());
        tx.try_send(GenEvent::Done(FinishReason::Length)).unwrap();
        assert!(matches!(
            receiver.recv().await,
            Ok(Some(GenEvent::Done(FinishReason::Length)))
        ));
        receiver.finish().await;
        assert_eq!(metrics.stream_timeouts.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn production_backend_latch_fails_health_readiness_and_new_work() {
        let (router, _) = latching_router();
        assert_eq!(
            router
                .clone()
                .oneshot(chat_request())
                .await
                .unwrap()
                .status(),
            StatusCode::INTERNAL_SERVER_ERROR,
        );
        for path in ["/healthz", "/readyz", "/v1/chat/completions"] {
            let request = if path == "/v1/chat/completions" {
                chat_request()
            } else {
                Request::get(path).body(Body::empty()).unwrap()
            };
            assert_eq!(
                router.clone().oneshot(request).await.unwrap().status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "{path} must fail closed after a production backend fault",
            );
        }
    }

    #[tokio::test]
    async fn kv_reclamation_failure_fails_health_readiness_and_new_work() {
        let (router, telemetry) = latching_router();
        telemetry
            .kv_pool_release_failures_total
            .fetch_add(1, Ordering::Release);
        for path in ["/healthz", "/readyz", "/v1/chat/completions"] {
            let request = if path == "/v1/chat/completions" {
                chat_request()
            } else {
                Request::get(path).body(Body::empty()).unwrap()
            };
            assert_eq!(
                router.clone().oneshot(request).await.unwrap().status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "{path} must fail closed after a KV reclamation failure",
            );
        }
    }

    #[tokio::test]
    async fn admin_drain_is_single_purpose_and_one_way() {
        let draining = Arc::new(AtomicBool::new(false));
        let router = build_admin_router(draining.clone());
        let response = router
            .clone()
            .oneshot(Request::post("/drain").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        assert!(draining.load(Ordering::Acquire));
        assert_eq!(
            router
                .oneshot(Request::get("/drain").body(Body::empty()).unwrap())
                .await
                .unwrap()
                .status(),
            StatusCode::ACCEPTED
        );
    }
}
