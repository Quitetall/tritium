//! The decode worker: a dedicated OS thread owning the [`Generator`] by value
//! (the runner is `Send` but `&mut`-exclusive — one owning consumer needs no
//! lock and never moves the runner across threads after handoff). HTTP handlers
//! submit [`Job`]s over a bounded channel (backpressure); the worker serializes
//! generation and streams [`GenEvent`]s back per job.
//!
//! ## Robustness
//!
//! - **Non-blocking sends.** Tokens go out with `try_send`, so a slow or stalled
//!   SSE client (full per-job channel) cancels *its own* request and frees the
//!   worker — one slow reader can never park the single decode thread (a DoS the
//!   queue-level 429 cannot prevent).
//! - **Panic isolation.** Each job's generation runs under `catch_unwind`, so a
//!   panic in the runner/sampler ends that one request (as an error) instead of
//!   killing the worker and zombifying the server.
//! - **Liveness.** An [`AliveGuard`] clears a shared flag if the thread ever exits
//!   (panic or shutdown), so `/healthz` can report a dead worker.
//!
//! Cancellation is cooperative: generation and tree jobs receive a runtime-free
//! disconnect/drain query. Native adapters poll between operations and before
//! commit; compatibility defaults cannot interrupt arbitrary legacy work. A
//! running kernel/graph is not preempted. Physical cancellation latency remains
//! a candidate-bound qualification gate, not an inference from checkpoints.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use tokio::sync::mpsc;

use crate::generator::{FinishReason, GenError, GenRequest, Generator, TreeOpError};

pub(crate) const PHASE_IDLE: u8 = 0;
pub(crate) const PHASE_PREFILL: u8 = 1;
pub(crate) const PHASE_DECODE: u8 = 2;

const PHASE_DURATION_BUCKET_US: [u64; 8] = [
    1_000, 5_000, 10_000, 50_000, 100_000, 500_000, 1_000_000, 5_000_000,
];

/// Worker-owned phase timing. Each router gets one instance, so parallel
/// servers do not contaminate each other's receipts or `/metrics` output.
#[derive(Debug, Default)]
pub(crate) struct WorkerTelemetry {
    pub(crate) progress: Arc<crate::generator::PrefillProgress>,
    pub(crate) queue_wait_buckets: [AtomicU64; PHASE_DURATION_BUCKET_US.len()],
    pub(crate) queue_wait_sum_us: AtomicU64,
    pub(crate) queue_wait_count: AtomicU64,
    pub(crate) prefill_buckets: [AtomicU64; PHASE_DURATION_BUCKET_US.len()],
    pub(crate) prefill_sum_us: AtomicU64,
    pub(crate) prefill_count: AtomicU64,
    pub(crate) decode_buckets: [AtomicU64; PHASE_DURATION_BUCKET_US.len()],
    pub(crate) decode_sum_us: AtomicU64,
    pub(crate) decode_count: AtomicU64,
    /// Sum of wall-clock intervals between emitted decode tokens.
    pub(crate) decode_token_sum_us: AtomicU64,
    /// Number of emitted decode-token intervals observed.
    pub(crate) decode_token_count: AtomicU64,
    /// Paged-KV pool capacity in logical tokens; zero for dense batches.
    pub(crate) kv_pool_capacity_tokens: AtomicU64,
    /// Paged-KV tokens currently free; zero for dense batches.
    pub(crate) kv_pool_free_tokens: AtomicU64,
    /// Successful upward page reservations observed by the batched worker.
    pub(crate) kv_pool_reservations_total: AtomicU64,
    /// Successful page releases observed by the batched worker.
    pub(crate) kv_pool_releases_total: AtomicU64,
    /// Failed page-release attempts; nonzero means reclamation needs review.
    pub(crate) kv_pool_release_failures_total: AtomicU64,
    /// Jobs removed from the bounded channel but still waiting in the batch
    /// worker's single FIFO parked slot.
    pub(crate) parked_queue_jobs: AtomicU64,
}

impl WorkerTelemetry {
    /// Publish whether the batch worker currently owns one waiting job outside
    /// the channel (seat- or page-starved admission).
    #[cfg(feature = "cuda")]
    pub(crate) fn set_parked_queue_job(&self, parked: bool) {
        self.parked_queue_jobs
            .store(u64::from(parked), Ordering::Release);
    }

    /// Publish current paged-KV capacity/free gauges. Dense batches publish
    /// zero for both values instead of pretending their per-slot arenas are a
    /// shared pool.
    #[cfg(feature = "cuda")]
    pub(crate) fn set_kv_pool(&self, capacity_tokens: usize, free_tokens: usize) {
        let capacity = capacity_tokens.min(u64::MAX as usize) as u64;
        let free = free_tokens.min(capacity as usize).min(u64::MAX as usize) as u64;
        self.kv_pool_capacity_tokens
            .store(capacity, Ordering::Release);
        self.kv_pool_free_tokens.store(free, Ordering::Release);
    }

    /// Record one successful reservation and publish the post-operation free
    /// gauge. Counters advance only when the pool actually lost pages.
    #[cfg(feature = "cuda")]
    pub(crate) fn observe_kv_reservation(&self, before_free: usize, after_free: usize) {
        if after_free < before_free {
            self.kv_pool_reservations_total
                .fetch_add(1, Ordering::Relaxed);
        }
        self.kv_pool_free_tokens
            .store(after_free.min(u64::MAX as usize) as u64, Ordering::Release);
    }

    /// Record one successful release and publish the post-operation free
    /// gauge. Counters advance only when the pool actually gained pages.
    #[cfg(feature = "cuda")]
    pub(crate) fn observe_kv_release(&self, before_free: usize, after_free: usize) {
        if after_free > before_free {
            self.kv_pool_releases_total.fetch_add(1, Ordering::Relaxed);
        }
        self.kv_pool_free_tokens
            .store(after_free.min(u64::MAX as usize) as u64, Ordering::Release);
    }

    /// Record a failed release without fabricating a successful pool delta.
    #[cfg(feature = "cuda")]
    pub(crate) fn observe_kv_release_failure(&self) {
        self.kv_pool_release_failures_total
            .fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn observe_queue_wait(&self, elapsed: Duration) {
        observe_histogram(
            elapsed,
            &self.queue_wait_buckets,
            &self.queue_wait_sum_us,
            &self.queue_wait_count,
        );
    }

    pub(crate) fn observe_prefill(&self, elapsed: Duration) {
        observe_histogram(
            elapsed,
            &self.prefill_buckets,
            &self.prefill_sum_us,
            &self.prefill_count,
        );
    }

    pub(crate) fn observe_decode(&self, elapsed: Duration) {
        observe_histogram(
            elapsed,
            &self.decode_buckets,
            &self.decode_sum_us,
            &self.decode_count,
        );
    }

    pub(crate) fn observe_decode_token(&self, elapsed: Duration) {
        let micros = elapsed.as_micros().min(u128::from(u64::MAX)) as u64;
        self.decode_token_sum_us
            .fetch_add(micros, Ordering::Relaxed);
        self.decode_token_count.fetch_add(1, Ordering::Relaxed);
    }
}

fn observe_histogram(
    elapsed: Duration,
    buckets: &[AtomicU64; PHASE_DURATION_BUCKET_US.len()],
    sum_us: &AtomicU64,
    count: &AtomicU64,
) {
    let micros = elapsed.as_micros().min(u128::from(u64::MAX)) as u64;
    sum_us.fetch_add(micros, Ordering::Relaxed);
    count.fetch_add(1, Ordering::Relaxed);
    for (bucket, ceiling) in buckets.iter().zip(PHASE_DURATION_BUCKET_US) {
        if micros <= ceiling {
            bucket.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn record_backend_fault(faulted: &AtomicBool, faults: &AtomicU64, latch: bool) {
    faults.fetch_add(1, Ordering::Relaxed);
    if latch {
        faulted.store(true, Ordering::Release);
    }
}

pub(crate) struct WorkerSignals {
    pub(crate) draining: Arc<AtomicBool>,
    pub(crate) worker_alive: Arc<AtomicBool>,
    pub(crate) phase: Arc<AtomicU8>,
    pub(crate) backend_faulted: Arc<AtomicBool>,
    pub(crate) backend_faults: Arc<AtomicU64>,
    pub(crate) telemetry: Arc<WorkerTelemetry>,
    pub(crate) latch_backend_faults: bool,
}

/// An event streamed from the worker to a request's response task.
#[derive(Debug, Clone)]
pub(crate) enum GenEvent {
    /// One decoded token (special tokens are dropped by the detok layer),
    /// plus its logprob top-k when the request asked (sampled token first).
    Token(u32, Option<Vec<(u32, f32)>>),
    /// Generation finished cleanly with this reason.
    Done(FinishReason),
    /// Generation failed (stringified [`crate::generator::GenError`] or a panic).
    Error(String),
}

/// A unit of work for the decode thread.
#[derive(Debug)]
pub(crate) enum Job {
    /// A chat generation: request plus the channel its events stream back on.
    Generate {
        /// The generation request.
        req: GenRequest,
        session: Option<[u8; 32]>,
        /// Request span retained across the worker-thread handoff.
        request_span: tracing::Span,
        /// Admission-to-worker queue span, closed when the worker dequeues.
        queue_span: tracing::Span,
        /// Monotonic admission timestamp used for queue-wait accounting.
        accepted_at: Option<Instant>,
        /// Per-request event channel (dropped by the handler on client
        /// disconnect, which the worker observes as a send failure and treats
        /// as cancellation).
        tx: mpsc::Sender<GenEvent>,
    },
    /// BASTION tree-verify session ops (ADR 0014): serialized on the same
    /// queue as generations (the worker owns the one model), answered over a
    /// oneshot. A `Generate` job invalidates any open session (documented in
    /// the endpoint contract).
    OpenTreeSession {
        prompt: Vec<u32>,
        resp: tokio::sync::oneshot::Sender<Result<u32, TreeOpError>>,
    },
    TreeVerify {
        tokens: Vec<u32>,
        parents: Vec<i32>,
        resp: tokio::sync::oneshot::Sender<Result<Vec<u32>, TreeOpError>>,
    },
}

/// Clears the liveness flag when the decode thread exits (normal or panic).
struct AliveGuard(Arc<AtomicBool>);
impl Drop for AliveGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Relaxed);
    }
}

/// Spawn the decode thread, returning the bounded job-queue sender. A full queue
/// makes the handler's `try_send` return `Full` (mapped to HTTP 429). `worker_alive`
/// is set `true` here and cleared if the thread ever exits.
pub(crate) fn spawn_worker(
    mut generator: Box<dyn Generator>,
    signals: WorkerSignals,
    queue_cap: usize,
) -> mpsc::Sender<Job> {
    let WorkerSignals {
        draining,
        worker_alive,
        phase,
        backend_faulted,
        backend_faults,
        telemetry,
        latch_backend_faults,
    } = signals;
    let (job_tx, mut job_rx) = mpsc::channel::<Job>(queue_cap.max(1));
    worker_alive.store(true, Ordering::Relaxed);
    std::thread::Builder::new()
        .name("tritium-serve-decode".to_owned())
        .spawn(move || {
            let _alive = AliveGuard(worker_alive);
            struct PhaseGuard(Arc<AtomicU8>);
            impl Drop for PhaseGuard {
                fn drop(&mut self) {
                    self.0.store(PHASE_IDLE, Ordering::Release);
                }
            }
            let mut last_owner: Option<([u8; 32], Arc<()>)> = None;
            while let Some(job) = job_rx.blocking_recv() {
                if latch_backend_faults && backend_faulted.load(Ordering::Acquire) {
                    match job {
                        Job::Generate { tx, .. } => {
                            let _ =
                                tx.try_send(GenEvent::Error("backend fault latched".to_owned()));
                        }
                        Job::OpenTreeSession { resp, .. } => {
                            let _ = resp.send(Err(TreeOpError::Internal(
                                "backend fault latched".to_owned(),
                            )));
                        }
                        Job::TreeVerify { resp, .. } => {
                            let _ = resp.send(Err(TreeOpError::Internal(
                                "backend fault latched".to_owned(),
                            )));
                        }
                    }
                    continue;
                }
                match job {
                    Job::Generate {
                        req,
                        session,
                        request_span,
                        queue_span,
                        accepted_at,
                        tx,
                    } => {
                        // A client can disconnect while its job is queued. Do not
                        // enter model prefill just to discover that at the first
                        // token send.
                        if tx.is_closed() {
                            continue;
                        }
                        if draining.load(Ordering::Acquire) {
                            let _ = tx.try_send(GenEvent::Error("server draining".to_owned()));
                            continue;
                        }
                        if let Some(accepted_at) = accepted_at {
                            let elapsed = accepted_at.elapsed();
                            telemetry.observe_queue_wait(elapsed);
                            queue_span.record("queue_wait_us", elapsed.as_micros() as u64);
                        }
                        drop(queue_span);
                        phase.store(PHASE_PREFILL, Ordering::Release);
                        let _phase = PhaseGuard(phase.clone());
                        let generation_started = Instant::now();
                        let prefill_span = tracing::info_span!(
                            parent: &request_span,
                            "model.prefill",
                            duration_us = tracing::field::Empty,
                        );
                        let mut decode_span = None;
                        let mut prefill_entered = Some(prefill_span.enter());
                        let mut first_decode_at = None;
                        let mut previous_token_at: Option<Instant> = None;
                        let mut emitted_tokens = 0u64;
                        // Run the (panic-prone) generation under catch_unwind so one
                        // bad job can't kill the worker. `final_reason` lives inside
                        // the closure so its &mut borrow can't cross the unwind
                        // boundary.
                        let outcome = catch_unwind(AssertUnwindSafe(|| {
                            let mut final_reason = FinishReason::Stop;
                            let previous = last_owner.take();
                            last_owner = session.map(|key| {
                                let owner = previous
                                    .filter(|(k, _)| *k == key)
                                    .map(|(_, v)| v)
                                    .unwrap_or_default();
                                (key, owner)
                            });
                            generator.prepare_turn(
                                last_owner.as_ref().map(|(_, v)| v.clone()),
                                session,
                                telemetry.progress.clone(),
                            );
                            let res = generator.generate_cancellable(
                                &req,
                                &mut |step| {
                                    if first_decode_at.is_none() {
                                        telemetry.observe_prefill(generation_started.elapsed());
                                        drop(prefill_entered.take());
                                        prefill_span.record(
                                            "duration_us",
                                            generation_started.elapsed().as_micros() as u64,
                                        );
                                        decode_span = Some(tracing::info_span!(
                                            parent: &request_span,
                                            "model.decode",
                                            duration_us = tracing::field::Empty,
                                            emitted_tokens = tracing::field::Empty,
                                        ));
                                        first_decode_at = Some(Instant::now());
                                    } else if let Some(previous) = previous_token_at {
                                        telemetry.observe_decode_token(previous.elapsed());
                                    }
                                    previous_token_at = Some(Instant::now());
                                    phase.store(PHASE_DECODE, Ordering::Release);
                                    if let Some(fr) = step.finish_reason {
                                        final_reason = fr;
                                    }
                                    // try_send (never blocks): Full (slow client) or
                                    // Closed (gone) cancels this request and frees the
                                    // worker. Tokens delivered so far are an in-order
                                    // prefix — no gaps.
                                    let sent = decode_span.as_ref().is_some_and(|span| {
                                        span.in_scope(|| {
                                            tx.try_send(GenEvent::Token(step.token, step.logprobs))
                                                .is_ok()
                                        })
                                    }) && !draining.load(Ordering::Relaxed);
                                    emitted_tokens += u64::from(sent);
                                    sent
                                },
                                &|| tx.is_closed() || draining.load(Ordering::Acquire),
                            );
                            (res, final_reason)
                        }));
                        drop(prefill_entered.take());
                        if let Some(first_decode_at) = first_decode_at {
                            let elapsed = first_decode_at.elapsed();
                            telemetry.observe_decode(elapsed);
                            if let Some(span) = decode_span.as_ref() {
                                span.record("duration_us", elapsed.as_micros() as u64);
                                span.record("emitted_tokens", emitted_tokens);
                            }
                        } else {
                            let elapsed = generation_started.elapsed();
                            telemetry.observe_prefill(elapsed);
                            prefill_span.record("duration_us", elapsed.as_micros() as u64);
                        }
                        match outcome {
                            Ok((Ok(()), _))
                                if session.is_some()
                                    && draining.load(Ordering::Acquire)
                                    && emitted_tokens == 0 =>
                            {
                                let _ = tx.try_send(GenEvent::Error("server draining".to_owned()));
                            }
                            Ok((Ok(()), final_reason)) => {
                                let _ = tx.try_send(GenEvent::Done(final_reason));
                            }
                            Ok((Err(e), _)) => {
                                if matches!(&e, GenError::Backend(_)) {
                                    if latch_backend_faults {
                                        eprintln!("tritium-serve: backend fault latched: {e}");
                                    }
                                    record_backend_fault(
                                        &backend_faulted,
                                        &backend_faults,
                                        latch_backend_faults,
                                    );
                                }
                                let _ = tx.try_send(GenEvent::Error(e.to_string()));
                            }
                            Err(_panic) => {
                                record_backend_fault(
                                    &backend_faulted,
                                    &backend_faults,
                                    latch_backend_faults,
                                );
                                let _ = tx.try_send(GenEvent::Error(
                                    "internal generation error".to_owned(),
                                ));
                            }
                        }
                    }
                    Job::OpenTreeSession { prompt, resp } => {
                        if draining.load(Ordering::Acquire) {
                            let _ =
                                resp.send(Err(TreeOpError::Draining("server draining".to_owned())));
                            continue;
                        }
                        if resp.is_closed() {
                            continue;
                        }
                        phase.store(PHASE_PREFILL, Ordering::Release);
                        let _phase = PhaseGuard(phase.clone());
                        let outcome = catch_unwind(AssertUnwindSafe(|| {
                            generator.open_tree_session_cancellable(&prompt, &|| {
                                resp.is_closed() || draining.load(Ordering::Acquire)
                            })
                        }));
                        let result = match outcome {
                            Ok(Ok(Some(token))) => Ok(token),
                            Ok(Ok(None)) => {
                                if draining.load(Ordering::Acquire) {
                                    let _ = resp.send(Err(TreeOpError::Draining(
                                        "server draining".to_owned(),
                                    )));
                                }
                                continue;
                            }
                            Ok(Err(error)) => Err(error),
                            Err(_panic) => Err(TreeOpError::Internal(
                                "internal tree-session error".to_owned(),
                            )),
                        };
                        if matches!(&result, Err(TreeOpError::Internal(_))) {
                            record_backend_fault(
                                &backend_faulted,
                                &backend_faults,
                                latch_backend_faults,
                            );
                        }
                        let _ = resp.send(result);
                    }
                    Job::TreeVerify {
                        tokens,
                        parents,
                        resp,
                    } => {
                        if draining.load(Ordering::Acquire) {
                            let _ =
                                resp.send(Err(TreeOpError::Draining("server draining".to_owned())));
                            continue;
                        }
                        if resp.is_closed() {
                            continue;
                        }
                        phase.store(PHASE_DECODE, Ordering::Release);
                        let _phase = PhaseGuard(phase.clone());
                        let outcome = catch_unwind(AssertUnwindSafe(|| {
                            generator.tree_verify_cancellable(&tokens, &parents, &|| {
                                resp.is_closed() || draining.load(Ordering::Acquire)
                            })
                        }));
                        let result = match outcome {
                            Ok(Ok(Some(tokens))) => Ok(tokens),
                            Ok(Ok(None)) => {
                                if draining.load(Ordering::Acquire) {
                                    let _ = resp.send(Err(TreeOpError::Draining(
                                        "server draining".to_owned(),
                                    )));
                                }
                                continue;
                            }
                            Ok(Err(error)) => Err(error),
                            Err(_panic) => Err(TreeOpError::Internal(
                                "internal tree-verify error".to_owned(),
                            )),
                        };
                        if matches!(&result, Err(TreeOpError::Internal(_))) {
                            record_backend_fault(
                                &backend_faulted,
                                &backend_faults,
                                latch_backend_faults,
                            );
                        }
                        let _ = resp.send(result);
                    }
                }
            }
        })
        .expect("spawn tritium-serve decode thread");
    job_tx
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generator::{Sampling, Step};

    struct BackendFail;
    struct PanicFail;
    struct CountThenFail(Arc<AtomicU64>);

    impl Generator for BackendFail {
        fn generate(
            &mut self,
            _req: &GenRequest,
            _on_step: &mut dyn FnMut(Step) -> bool,
        ) -> Result<(), GenError> {
            Err(GenError::Backend("device lost".to_owned()))
        }

        fn n_ctx(&self) -> usize {
            4096
        }

        fn vocab(&self) -> usize {
            128_256
        }
    }

    impl Generator for PanicFail {
        fn generate(
            &mut self,
            _req: &GenRequest,
            _on_step: &mut dyn FnMut(Step) -> bool,
        ) -> Result<(), GenError> {
            panic!("worker fault injection")
        }

        fn n_ctx(&self) -> usize {
            4096
        }

        fn vocab(&self) -> usize {
            128_256
        }
    }

    impl Generator for CountThenFail {
        fn generate(
            &mut self,
            _req: &GenRequest,
            _on_step: &mut dyn FnMut(Step) -> bool,
        ) -> Result<(), GenError> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Err(GenError::Backend("device lost".to_owned()))
        }

        fn n_ctx(&self) -> usize {
            4096
        }

        fn vocab(&self) -> usize {
            128_256
        }
    }

    fn fault(generator: Box<dyn Generator>, latch: bool) -> (bool, u64) {
        let draining = Arc::new(AtomicBool::new(false));
        let alive = Arc::new(AtomicBool::new(true));
        let phase = Arc::new(AtomicU8::new(PHASE_IDLE));
        let faulted = Arc::new(AtomicBool::new(false));
        let faults = Arc::new(AtomicU64::new(0));
        let telemetry = Arc::new(WorkerTelemetry::default());
        let jobs = spawn_worker(
            generator,
            WorkerSignals {
                draining,
                worker_alive: alive,
                phase,
                backend_faulted: faulted.clone(),
                backend_faults: faults.clone(),
                telemetry: telemetry.clone(),
                latch_backend_faults: latch,
            },
            1,
        );
        let (events, mut receiver) = mpsc::channel(2);
        jobs.try_send(Job::Generate {
            session: None,
            req: GenRequest {
                prompt_tokens: vec![1],
                max_new: 1,
                logprobs: None,
                sampling: Sampling::Greedy,
                stop_eos: true,
            },
            request_span: tracing::Span::none(),
            queue_span: tracing::Span::none(),
            accepted_at: Some(Instant::now()),
            tx: events,
        })
        .unwrap();
        assert!(matches!(receiver.blocking_recv(), Some(GenEvent::Error(_))));
        (
            faulted.load(Ordering::Acquire),
            faults.load(Ordering::Relaxed),
        )
    }

    #[test]
    fn production_backend_fault_latches_and_legacy_fault_only_counts() {
        assert_eq!(fault(Box::new(BackendFail), true), (true, 1));
        assert_eq!(fault(Box::new(PanicFail), true), (true, 1));
        assert_eq!(fault(Box::new(BackendFail), false), (false, 1));
    }

    async fn exercise_active_prefill_cancellation(drain: bool) {
        struct CooperativePrefill {
            entered: Arc<AtomicBool>,
            release: std::sync::mpsc::Receiver<()>,
            cancelled: Arc<AtomicBool>,
            subsequent_work: Arc<AtomicU64>,
        }

        impl Generator for CooperativePrefill {
            fn generate(
                &mut self,
                req: &GenRequest,
                on_step: &mut dyn FnMut(Step) -> bool,
            ) -> Result<(), GenError> {
                self.generate_cancellable(req, on_step, &|| false)
            }

            fn generate_cancellable(
                &mut self,
                req: &GenRequest,
                on_step: &mut dyn FnMut(Step) -> bool,
                is_cancelled: &dyn Fn() -> bool,
            ) -> Result<(), GenError> {
                let token = req.prompt_tokens[0];
                if token == 1 {
                    self.entered.store(true, Ordering::Release);
                    // One already-running operation is non-interruptible.
                    // The next checkpoint must prevent subsequent prefill.
                    let _ = self.release.recv_timeout(Duration::from_secs(2));
                    if is_cancelled() {
                        self.cancelled.store(true, Ordering::Release);
                        return Ok(());
                    }
                    self.subsequent_work.fetch_add(1, Ordering::Relaxed);
                }
                let _ = on_step(Step {
                    token,
                    finished: true,
                    logprobs: None,
                    finish_reason: Some(FinishReason::Stop),
                });
                Ok(())
            }

            fn n_ctx(&self) -> usize {
                4096
            }

            fn vocab(&self) -> usize {
                128_256
            }
        }

        let entered = Arc::new(AtomicBool::new(false));
        let cancelled = Arc::new(AtomicBool::new(false));
        let subsequent_work = Arc::new(AtomicU64::new(0));
        let draining = Arc::new(AtomicBool::new(false));
        let faulted = Arc::new(AtomicBool::new(false));
        let faults = Arc::new(AtomicU64::new(0));
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let jobs = spawn_worker(
            Box::new(CooperativePrefill {
                entered: entered.clone(),
                release: release_rx,
                cancelled: cancelled.clone(),
                subsequent_work: subsequent_work.clone(),
            }),
            WorkerSignals {
                draining: draining.clone(),
                worker_alive: Arc::new(AtomicBool::new(true)),
                phase: Arc::new(AtomicU8::new(PHASE_IDLE)),
                backend_faulted: faulted.clone(),
                backend_faults: faults.clone(),
                telemetry: Arc::new(WorkerTelemetry::default()),
                latch_backend_faults: true,
            },
            2,
        );
        let job = |token, tx| Job::Generate {
            session: None,
            req: GenRequest {
                prompt_tokens: vec![token],
                max_new: 1,
                logprobs: None,
                sampling: Sampling::Greedy,
                stop_eos: true,
            },
            request_span: tracing::Span::none(),
            queue_span: tracing::Span::none(),
            accepted_at: Some(Instant::now()),
            tx,
        };
        let (first_tx, mut first_rx) = mpsc::channel(2);
        jobs.try_send(job(1, first_tx)).unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            while !entered.load(Ordering::Acquire) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("prefill must enter before cancellation");
        if drain {
            draining.store(true, Ordering::Release);
        } else {
            first_rx.close();
        }
        release_tx.send(()).unwrap();
        if drain {
            let result = tokio::time::timeout(Duration::from_secs(2), first_rx.recv())
                .await
                .expect("drained prefill must settle");
            draining.store(false, Ordering::Release);
            assert!(matches!(result, Some(GenEvent::Done(FinishReason::Stop))));
        }
        let (live_tx, mut live_rx) = mpsc::channel(2);
        jobs.try_send(job(2, live_tx)).unwrap();
        let events = tokio::time::timeout(Duration::from_secs(2), async {
            (live_rx.recv().await, live_rx.recv().await)
        })
        .await
        .expect("following request must recover");
        assert!(matches!(events.0, Some(GenEvent::Token(2, _))));
        assert!(matches!(events.1, Some(GenEvent::Done(FinishReason::Stop))));
        assert_eq!(
            subsequent_work.load(Ordering::Relaxed),
            0,
            "prefill cancellation must skip the next native-operation checkpoint"
        );
        assert!(cancelled.load(Ordering::Acquire));
        assert!(!faulted.load(Ordering::Acquire));
        assert_eq!(faults.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn active_prefill_disconnect_uses_cooperative_query_and_recovers() {
        exercise_active_prefill_cancellation(false).await;
    }

    #[tokio::test]
    async fn active_prefill_drain_uses_cooperative_query_and_recovers() {
        exercise_active_prefill_cancellation(true).await;
    }

    async fn exercise_active_tree_cancellation(open: bool, drain: bool) {
        struct CooperativeTree {
            entered: Arc<AtomicBool>,
            release: std::sync::mpsc::Receiver<()>,
            cancelled: Arc<AtomicBool>,
            subsequent_work: Arc<AtomicU64>,
        }

        impl CooperativeTree {
            fn operation(&mut self, token: u32, query: &dyn Fn() -> bool) -> Option<u32> {
                if token == 1 {
                    self.entered.store(true, Ordering::Release);
                    self.release.recv_timeout(Duration::from_secs(2)).unwrap();
                    if query() {
                        self.cancelled.store(true, Ordering::Release);
                        return None;
                    }
                    self.subsequent_work.fetch_add(1, Ordering::Relaxed);
                }
                Some(token)
            }
        }

        impl Generator for CooperativeTree {
            fn generate(
                &mut self,
                _: &GenRequest,
                _: &mut dyn FnMut(Step) -> bool,
            ) -> Result<(), GenError> {
                Ok(())
            }
            fn n_ctx(&self) -> usize {
                16
            }
            fn vocab(&self) -> usize {
                8
            }
            fn open_tree_session(&mut self, prompt: &[u32]) -> Result<u32, TreeOpError> {
                self.open_tree_session_cancellable(prompt, &|| false)
                    .map(|output| output.unwrap())
            }
            fn open_tree_session_cancellable(
                &mut self,
                prompt: &[u32],
                query: &dyn Fn() -> bool,
            ) -> Result<Option<u32>, TreeOpError> {
                Ok(self.operation(prompt[0], query))
            }
            fn tree_verify(
                &mut self,
                tokens: &[u32],
                parents: &[i32],
            ) -> Result<Vec<u32>, TreeOpError> {
                self.tree_verify_cancellable(tokens, parents, &|| false)
                    .map(|output| output.unwrap())
            }
            fn tree_verify_cancellable(
                &mut self,
                tokens: &[u32],
                _: &[i32],
                query: &dyn Fn() -> bool,
            ) -> Result<Option<Vec<u32>>, TreeOpError> {
                Ok(self.operation(tokens[0], query).map(|token| vec![token]))
            }
        }

        let entered = Arc::new(AtomicBool::new(false));
        let cancelled = Arc::new(AtomicBool::new(false));
        let subsequent_work = Arc::new(AtomicU64::new(0));
        let draining = Arc::new(AtomicBool::new(false));
        let faulted = Arc::new(AtomicBool::new(false));
        let faults = Arc::new(AtomicU64::new(0));
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let jobs = spawn_worker(
            Box::new(CooperativeTree {
                entered: entered.clone(),
                release: release_rx,
                cancelled: cancelled.clone(),
                subsequent_work: subsequent_work.clone(),
            }),
            WorkerSignals {
                draining: draining.clone(),
                worker_alive: Arc::new(AtomicBool::new(true)),
                phase: Arc::new(AtomicU8::new(PHASE_IDLE)),
                backend_faulted: faulted.clone(),
                backend_faults: faults.clone(),
                telemetry: Arc::new(WorkerTelemetry::default()),
                latch_backend_faults: true,
            },
            2,
        );
        // Keep the actual response type; no relay or dummy channel.
        let (job, open_rx, verify_rx) = if open {
            let (resp, rx) = tokio::sync::oneshot::channel();
            (
                Job::OpenTreeSession {
                    prompt: vec![1],
                    resp,
                },
                Some(rx),
                None,
            )
        } else {
            let (resp, rx) = tokio::sync::oneshot::channel();
            (
                Job::TreeVerify {
                    tokens: vec![1],
                    parents: vec![-1],
                    resp,
                },
                None,
                Some(rx),
            )
        };
        jobs.try_send(job).unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            while !entered.load(Ordering::Acquire) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("tree operation must enter before cancellation");
        if drain {
            draining.store(true, Ordering::Release);
        }
        if !drain {
            drop(open_rx);
            drop(verify_rx);
            release_tx.send(()).unwrap();
        } else {
            release_tx.send(()).unwrap();
            let result = if let Some(response) = open_rx {
                tokio::time::timeout(Duration::from_secs(2), response)
                    .await
                    .unwrap()
                    .unwrap()
                    .map(|token| vec![token])
            } else {
                tokio::time::timeout(Duration::from_secs(2), verify_rx.unwrap())
                    .await
                    .unwrap()
                    .unwrap()
            };
            assert!(
                matches!(result, Err(TreeOpError::Draining(_))),
                "drain must not publish a tree result"
            );
            draining.store(false, Ordering::Release);
        }
        let (recovery_tx, recovery_rx) = tokio::sync::oneshot::channel();
        jobs.try_send(Job::TreeVerify {
            tokens: vec![2],
            parents: vec![-1],
            resp: recovery_tx,
        })
        .unwrap();
        let result = tokio::time::timeout(Duration::from_secs(2), recovery_rx)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(result, Ok(vec![2]));
        assert_eq!(
            subsequent_work.load(Ordering::Relaxed),
            0,
            "tree cancellation must stop entered work"
        );
        assert!(cancelled.load(Ordering::Acquire));
        assert!(!faulted.load(Ordering::Acquire));
        assert_eq!(faults.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn active_tree_disconnect_uses_cooperative_query_and_recovers() {
        exercise_active_tree_cancellation(true, false).await;
        exercise_active_tree_cancellation(false, false).await;
    }

    #[tokio::test]
    async fn active_tree_drain_uses_cooperative_query_and_recovers() {
        exercise_active_tree_cancellation(true, true).await;
        exercise_active_tree_cancellation(false, true).await;
    }

    #[test]
    fn queued_disconnect_skips_generator_and_next_request_recovers() {
        struct RecordRequests(Arc<std::sync::Mutex<Vec<u32>>>);

        impl Generator for RecordRequests {
            fn generate(
                &mut self,
                req: &GenRequest,
                on_step: &mut dyn FnMut(Step) -> bool,
            ) -> Result<(), GenError> {
                self.0.lock().unwrap().push(req.prompt_tokens[0]);
                let _ = on_step(Step {
                    token: 10,
                    finished: true,
                    logprobs: None,
                    finish_reason: Some(FinishReason::Stop),
                });
                Ok(())
            }

            fn n_ctx(&self) -> usize {
                4096
            }

            fn vocab(&self) -> usize {
                128_256
            }
        }

        let calls = Arc::new(std::sync::Mutex::new(Vec::new()));
        let jobs = spawn_worker(
            Box::new(RecordRequests(calls.clone())),
            WorkerSignals {
                draining: Arc::new(AtomicBool::new(false)),
                worker_alive: Arc::new(AtomicBool::new(true)),
                phase: Arc::new(AtomicU8::new(PHASE_IDLE)),
                backend_faulted: Arc::new(AtomicBool::new(false)),
                backend_faults: Arc::new(AtomicU64::new(0)),
                telemetry: Arc::new(WorkerTelemetry::default()),
                latch_backend_faults: true,
            },
            2,
        );
        let (cancelled_tx, cancelled_rx) = mpsc::channel(2);
        let (live_tx, mut live_rx) = mpsc::channel(2);
        // Close before enqueue so cancellation is causally before dispatch,
        // independent of worker scheduling or token-delivery timing.
        drop(cancelled_rx);
        assert!(
            cancelled_tx.is_closed(),
            "queued sender must observe closure"
        );
        for (token, tx) in [(1, cancelled_tx), (2, live_tx)] {
            jobs.try_send(Job::Generate {
                session: None,
                req: GenRequest {
                    prompt_tokens: vec![token],
                    max_new: 1,
                    logprobs: None,
                    sampling: Sampling::Greedy,
                    stop_eos: true,
                },
                request_span: tracing::Span::none(),
                queue_span: tracing::Span::none(),
                accepted_at: Some(Instant::now()),
                tx,
            })
            .unwrap();
        }

        assert!(matches!(
            live_rx.blocking_recv(),
            Some(GenEvent::Token(10, _))
        ));
        assert!(matches!(
            live_rx.blocking_recv(),
            Some(GenEvent::Done(FinishReason::Stop))
        ));
        assert_eq!(
            *calls.lock().unwrap(),
            vec![2],
            "a queued disconnect must not enter the generator or prefill"
        );
    }

    #[test]
    fn production_latch_rejects_already_queued_work_without_backend_reentry() {
        let calls = Arc::new(AtomicU64::new(0));
        let faulted = Arc::new(AtomicBool::new(false));
        let telemetry = Arc::new(WorkerTelemetry::default());
        let jobs = spawn_worker(
            Box::new(CountThenFail(calls.clone())),
            WorkerSignals {
                draining: Arc::new(AtomicBool::new(false)),
                worker_alive: Arc::new(AtomicBool::new(true)),
                phase: Arc::new(AtomicU8::new(PHASE_IDLE)),
                backend_faulted: faulted.clone(),
                backend_faults: Arc::new(AtomicU64::new(0)),
                telemetry: telemetry.clone(),
                latch_backend_faults: true,
            },
            2,
        );
        let (first_tx, mut first_rx) = mpsc::channel(1);
        let (second_tx, mut second_rx) = mpsc::channel(1);
        let request = GenRequest {
            prompt_tokens: vec![1],
            max_new: 1,
            logprobs: None,
            sampling: Sampling::Greedy,
            stop_eos: true,
        };
        jobs.try_send(Job::Generate {
            session: None,
            req: request.clone(),
            request_span: tracing::Span::none(),
            queue_span: tracing::Span::none(),
            accepted_at: Some(Instant::now()),
            tx: first_tx,
        })
        .unwrap();
        jobs.try_send(Job::Generate {
            session: None,
            req: request,
            request_span: tracing::Span::none(),
            queue_span: tracing::Span::none(),
            accepted_at: Some(Instant::now()),
            tx: second_tx,
        })
        .unwrap();

        assert!(matches!(first_rx.blocking_recv(), Some(GenEvent::Error(_))));
        assert!(
            matches!(second_rx.blocking_recv(), Some(GenEvent::Error(message)) if message == "backend fault latched")
        );
        assert!(faulted.load(Ordering::Acquire));
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn paged_kv_telemetry_counts_only_real_pool_deltas() {
        let telemetry = WorkerTelemetry::default();
        telemetry.set_kv_pool(4096, 4096);
        telemetry.observe_kv_reservation(4096, 2048);
        telemetry.observe_kv_reservation(2048, 2048);
        telemetry.observe_kv_release(2048, 4096);
        telemetry.observe_kv_release(4096, 4096);

        assert_eq!(
            telemetry.kv_pool_capacity_tokens.load(Ordering::Acquire),
            4096
        );
        assert_eq!(telemetry.kv_pool_free_tokens.load(Ordering::Acquire), 4096);
        assert_eq!(
            telemetry.kv_pool_reservations_total.load(Ordering::Relaxed),
            1
        );
        assert_eq!(telemetry.kv_pool_releases_total.load(Ordering::Relaxed), 1);
        assert_eq!(
            telemetry
                .kv_pool_release_failures_total
                .load(Ordering::Relaxed),
            0
        );
    }
}
