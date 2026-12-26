//! OpenAI-wire contract tests (model-free, via `MockGenerator` + `tower::oneshot`).
//! These are the ADR 0010 / v0.80 serve gate: schema, SSE framing, stream==buffered,
//! finish_reason, stop strings, concurrency, backpressure, graceful shutdown.
//!
//! Run with `cargo test -p tritium-serve --features serve`.
#![cfg(feature = "serve")]

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;
use tritium_nn::Tokenizer;
use tritium_serve::dto::{FieldClass, GREEDY_ONLY_FIELDS, REQUEST_FIELDS};
use tritium_serve::{
    AdmissionPolicy, FinishReason, GenError, GenRequest, Generator, IdPassthroughTokenizer,
    MockGenerator, PrincipalRateLimit, RequestLimits, Sampling, ServeConfig, Step, build_router,
    build_router_governed, build_router_with_limits, truncated_chain,
};

/// A generator that always fails (for the backend-error / panic-resilience tests).
struct ErrGen;

#[tokio::test]
async fn source_chat_prompt_precedes_legacy_and_errors_never_dispatch() {
    struct ObservedGenerator {
        calls: Arc<AtomicUsize>,
        inner: MockGenerator,
    }
    impl Generator for ObservedGenerator {
        fn generate(
            &mut self,
            req: &GenRequest,
            on_step: &mut dyn FnMut(Step) -> bool,
        ) -> Result<(), GenError> {
            assert_eq!(req.prompt_tokens, vec![42]);
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.inner.generate(req, on_step)
        }
        fn n_ctx(&self) -> usize {
            self.inner.n_ctx()
        }
        fn vocab(&self) -> usize {
            self.inner.vocab()
        }
    }
    struct SourceTokenizer {
        refuse: bool,
        encoded: Arc<AtomicUsize>,
    }
    impl Tokenizer for SourceTokenizer {
        fn render_chat_prompt(
            &self,
            messages: &[(&str, &str)],
            max_output_bytes: usize,
        ) -> Result<Option<String>, tritium_nn::NnError> {
            assert_eq!(messages, &[("user", "Hi")]);
            assert!(max_output_bytes > 0);
            if self.refuse {
                return Err(tritium_nn::NnError::Tokenizer("source refused".into()));
            }
            Ok(Some("42".into()))
        }
        fn encode(&self, text: &str) -> Result<Vec<u32>, tritium_nn::NnError> {
            assert_eq!(
                text, "42",
                "legacy formatting must not replace a source prompt"
            );
            self.encoded.fetch_add(1, Ordering::SeqCst);
            Ok(vec![42])
        }
        fn decode(&self, _: &[u32]) -> Result<String, tritium_nn::NnError> {
            Ok("ok".into())
        }
        fn bos(&self) -> u32 {
            0
        }
        fn eos(&self) -> u32 {
            0
        }
    }
    for refuse in [false, true] {
        let encoded = Arc::new(AtomicUsize::new(0));
        let dispatched = Arc::new(AtomicUsize::new(0));
        let mut cfg = ServeConfig::default();
        cfg.chat_template = tritium_serve::ChatTemplate::QwenIm;
        let (router, _) = build_router(
            Box::new(ObservedGenerator {
                calls: dispatched.clone(),
                inner: MockGenerator::new(vec![10]),
            }),
            Arc::new(SourceTokenizer {
                refuse,
                encoded: encoded.clone(),
            }),
            cfg,
        );
        let (status, body) = send(&router, chat(json!({"model":"default","messages":[{"role":"user","content":"Hi"}],"max_tokens":1}))).await;
        assert_eq!(
            status,
            if refuse {
                StatusCode::BAD_REQUEST
            } else {
                StatusCode::OK
            }
        );
        assert_eq!(encoded.load(Ordering::SeqCst), usize::from(!refuse));
        assert_eq!(dispatched.load(Ordering::SeqCst), usize::from(!refuse));
        if refuse {
            assert!(String::from_utf8(body).unwrap().contains("source refused"));
        }
    }
}

#[tokio::test]
async fn cancellation_capabilities_health_discloses_legacy_limits() {
    let (router, draining) = build_router(
        Box::new(ErrGen),
        Arc::new(IdPassthroughTokenizer::default()),
        ServeConfig::default(),
    );
    for drain in [false, true] {
        draining.store(drain, Ordering::Release);
        let response = router
            .clone()
            .oneshot(Request::get("/healthz").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body: Value =
            serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(
            body["cancellation"],
            json!({
                "schema": "tritium.cancellation-capabilities.v1",
                "kernel_preemption": false,
                "qualification": "not_assessed",
                "checkpoints": {
                    "generation": "entry_and_token_delivery",
                    "tree_session_open": "entry_only",
                    "tree_verify": "entry_only",
                    "model_draft": "unknown",
                    "batch_prompt": "not_enabled",
                    "batch_speculation": "not_enabled",
                    "batch_decode": "not_enabled",
                },
            })
        );
    }
}

#[tokio::test]
async fn cancellation_capabilities_snapshot_once_cannot_grant_readiness() {
    struct Declared(Arc<AtomicUsize>);
    impl Generator for Declared {
        fn cancellation_capabilities(&self) -> tritium_serve::CancellationCapabilitiesV1 {
            self.0.fetch_add(1, Ordering::SeqCst); // test-only snapshot observation
            let mut caps = tritium_serve::CancellationCapabilitiesV1::default();
            caps.generation = tritium_serve::CancellationCheckpoint::CooperativeBoundaries;
            caps
        }
        fn generate(
            &mut self,
            _: &GenRequest,
            _: &mut dyn FnMut(Step) -> bool,
        ) -> Result<(), GenError> {
            panic!("reporting must not run inference")
        }
        fn n_ctx(&self) -> usize {
            16
        }
        fn vocab(&self) -> usize {
            8
        }
    }
    for governed in [false, true] {
        let calls = Arc::new(AtomicUsize::new(0));
        let generator = Box::new(Declared(calls.clone()));
        let tok = Arc::new(IdPassthroughTokenizer::default());
        let (router, draining) = if governed {
            build_router_governed(
                generator,
                tok,
                ServeConfig::default(),
                RequestLimits::default(),
                AdmissionPolicy::default(),
            )
            .unwrap()
        } else {
            build_router(generator, tok, ServeConfig::default())
        };
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        draining.store(true, Ordering::Release);
        for _ in 0..3 {
            let response = router
                .clone()
                .oneshot(Request::get("/healthz").body(Body::empty()).unwrap())
                .await
                .unwrap();
            let body: Value =
                serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes())
                    .unwrap();
            assert_eq!(
                body["cancellation"]["checkpoints"]["generation"],
                "cooperative_boundaries"
            );
            assert_eq!(body["cancellation"]["qualification"], "not_assessed");
            assert_eq!(body["cancellation"]["kernel_preemption"], false);
        }
        let ready = router
            .oneshot(Request::get("/readyz").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(ready.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }
}

impl Generator for ErrGen {
    fn generate(
        &mut self,
        _req: &GenRequest,
        _on_step: &mut dyn FnMut(Step) -> bool,
    ) -> Result<(), GenError> {
        Err(GenError::Backend("boom".to_owned()))
    }
    fn n_ctx(&self) -> usize {
        4096
    }
    fn vocab(&self) -> usize {
        128_256
    }
}

/// A generator that panics (proves the worker isolates panics + stays alive).
struct PanicGen;
impl Generator for PanicGen {
    fn generate(
        &mut self,
        _req: &GenRequest,
        _on_step: &mut dyn FnMut(Step) -> bool,
    ) -> Result<(), GenError> {
        panic!("kaboom in generate");
    }
    fn n_ctx(&self) -> usize {
        4096
    }
    fn vocab(&self) -> usize {
        128_256
    }
}

struct PhaseGateGen {
    calls: Arc<AtomicUsize>,
    prefill_entered: Arc<AtomicBool>,
    release_prefill: Arc<AtomicBool>,
    decode_entered: Arc<AtomicBool>,
    release_decode: Arc<AtomicBool>,
}

struct CancelGateGen {
    calls: Arc<AtomicUsize>,
    prefill_entered: Arc<AtomicBool>,
    release_prefill: Arc<AtomicBool>,
    cancellation_observed: Arc<AtomicBool>,
}

impl Generator for CancelGateGen {
    fn generate(
        &mut self,
        _req: &GenRequest,
        on_step: &mut dyn FnMut(Step) -> bool,
    ) -> Result<(), GenError> {
        if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
            self.prefill_entered.store(true, Ordering::SeqCst);
            while !self.release_prefill.load(Ordering::SeqCst) {
                std::thread::yield_now();
            }
            let continued = on_step(Step {
                token: 10,
                finished: true,
                logprobs: None,
                finish_reason: Some(FinishReason::Stop),
            });
            self.cancellation_observed
                .store(!continued, Ordering::SeqCst);
        } else {
            let _ = on_step(Step {
                token: 10,
                finished: true,
                logprobs: None,
                finish_reason: Some(FinishReason::Stop),
            });
        }
        Ok(())
    }

    fn n_ctx(&self) -> usize {
        4096
    }

    fn vocab(&self) -> usize {
        128_256
    }
}

impl Generator for PhaseGateGen {
    fn generate(
        &mut self,
        _req: &GenRequest,
        on_step: &mut dyn FnMut(Step) -> bool,
    ) -> Result<(), GenError> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst);
        if call == 0 {
            self.prefill_entered.store(true, Ordering::SeqCst);
            while !self.release_prefill.load(Ordering::SeqCst) {
                std::thread::yield_now();
            }
            let _ = on_step(Step {
                token: 10,
                finished: false,
                logprobs: None,
                finish_reason: None,
            });
            self.decode_entered.store(true, Ordering::SeqCst);
            while !self.release_decode.load(Ordering::SeqCst) {
                std::thread::yield_now();
            }
        }
        Ok(())
    }

    fn n_ctx(&self) -> usize {
        4096
    }

    fn vocab(&self) -> usize {
        128_256
    }
}

async fn wait_flag(flag: &AtomicBool) {
    tokio::time::timeout(Duration::from_secs(2), async {
        while !flag.load(Ordering::SeqCst) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("worker phase transition timed out");
}

struct TreeGateGen {
    open_entered: Arc<AtomicBool>,
    release_open: Arc<AtomicBool>,
    verify_entered: Arc<AtomicBool>,
    release_verify: Arc<AtomicBool>,
}

impl Generator for TreeGateGen {
    fn generate(
        &mut self,
        _req: &GenRequest,
        _on_step: &mut dyn FnMut(Step) -> bool,
    ) -> Result<(), GenError> {
        Ok(())
    }

    fn n_ctx(&self) -> usize {
        4096
    }

    fn vocab(&self) -> usize {
        128_256
    }

    fn open_tree_session(&mut self, _prompt: &[u32]) -> Result<u32, tritium_serve::TreeOpError> {
        self.open_entered.store(true, Ordering::SeqCst);
        while !self.release_open.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        Ok(10)
    }

    fn tree_verify(
        &mut self,
        _tokens: &[u32],
        _parents: &[i32],
    ) -> Result<Vec<u32>, tritium_serve::TreeOpError> {
        self.verify_entered.store(true, Ordering::SeqCst);
        while !self.release_verify.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        Ok(vec![10])
    }
}

fn shared_tok() -> Arc<dyn Tokenizer + Send + Sync> {
    Arc::new(IdPassthroughTokenizer::default())
}

fn router_with(mock: MockGenerator, cfg: ServeConfig) -> (Router, Arc<AtomicBool>) {
    build_router(Box::new(mock), shared_tok(), cfg)
}

fn mock_router(script: Vec<u32>, end_reason: FinishReason) -> (Router, Arc<AtomicBool>) {
    router_with(
        MockGenerator {
            end_reason,
            ..MockGenerator::new(script)
        },
        ServeConfig::default(),
    )
}

fn chat(body: Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

async fn send(router: &Router, req: Request<Body>) -> (StatusCode, Vec<u8>) {
    let resp = router.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let body = resp
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec();
    (status, body)
}

fn assert_bounded_metric_exposition(text: &str) {
    const MAX_SERIES: usize = 128;
    let mut series = 0usize;
    for line in text
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
    {
        series += 1;
        assert!(
            !line.contains("model=")
                && !line.contains("request_id=")
                && !line.contains("trace_id=")
        );
        let Some(open) = line.find('{') else {
            continue;
        };
        let close = line.rfind('}').expect("metric label set must close");
        for label in line[open + 1..close].split(',') {
            let (name, value) = label
                .split_once('=')
                .expect("metric label must be key=value");
            assert!(
                matches!(name, "le" | "outcome" | "phase" | "path" | "version"),
                "unexpected metric label {name:?} in {line:?}"
            );
            assert!(!value.is_empty(), "metric label value must not be empty");
            match name {
                "le" => assert!(matches!(
                    value,
                    "\"0.001\""
                        | "\"0.005\""
                        | "\"0.01\""
                        | "\"0.05\""
                        | "\"0.1\""
                        | "\"0.5\""
                        | "\"1\""
                        | "\"5\""
                        | "\"+Inf\""
                )),
                "outcome" => assert!(matches!(
                    value,
                    "\"accepted\""
                        | "\"unauthenticated\""
                        | "\"rate_limited\""
                        | "\"invalid_request\""
                        | "\"unavailable\""
                        | "\"server_error\""
                )),
                "phase" => assert!(matches!(
                    value,
                    "\"idle\""
                        | "\"prefill\""
                        | "\"decode\""
                        | "\"verify\""
                        | "\"plain\""
                        | "\"draft_token\""
                        | "\"draft_resync\""
                        | "\"verify_round\""
                        | "\"lockstep\""
                )),
                "path" => {
                    assert!(matches!(value, "\"solo\"" | "\"batched\""));
                    assert!(line.starts_with("tritium_spec_floor{"));
                }
                "version" => assert_eq!(value, "\"1\""),
                _ => unreachable!("label allowlist checked above"),
            }
        }
    }
    assert!(
        series <= MAX_SERIES,
        "metric series cardinality exceeded: {series}"
    );
    assert!(
        text.contains("tritium_metrics_schema_info{version=\"1\"} 1\n"),
        "metrics schema marker missing"
    );
}

#[tokio::test]
async fn request_identity_headers_propagate_without_unbounded_cardinality() {
    let (router, _) = mock_router(vec![1], FinishReason::Stop);
    let req = Request::get("/healthz")
        .header(
            "traceparent",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        )
        .body(Body::empty())
        .unwrap();
    let response = router.clone().oneshot(req).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let request_id = response
        .headers()
        .get("x-request-id")
        .and_then(|value| value.to_str().ok())
        .unwrap();
    assert!(request_id.starts_with("tritium-req-"));
    let request_id = request_id.to_owned();
    let traceparent = response
        .headers()
        .get("traceparent")
        .and_then(|value| value.to_str().ok())
        .unwrap();
    assert_eq!(traceparent.len(), 55);
    assert_eq!(&traceparent[3..35], "4bf92f3577b34da6a3ce929d0e0e4736");
    assert_ne!(&traceparent[36..52], "00f067aa0ba902b7");
    let child_span_id = traceparent[36..52].to_owned();

    let unsampled = Request::get("/healthz")
        .header(
            "traceparent",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-00",
        )
        .body(Body::empty())
        .unwrap();
    let response = router.clone().oneshot(unsampled).await.unwrap();
    let traceparent = response
        .headers()
        .get("traceparent")
        .and_then(|value| value.to_str().ok())
        .unwrap();
    assert_eq!(&traceparent[53..55], "00");
    assert_eq!(&traceparent[3..35], "4bf92f3577b34da6a3ce929d0e0e4736");
    assert_ne!(&traceparent[36..52], child_span_id);
    assert!(traceparent[36..52].bytes().any(|byte| byte != b'0'));
    assert_ne!(
        response
            .headers()
            .get("x-request-id")
            .and_then(|value| value.to_str().ok()),
        Some(request_id.as_str())
    );

    let invalid = Request::get("/healthz")
        .header("traceparent", "not-a-trace-context")
        .body(Body::empty())
        .unwrap();
    let response = router.clone().oneshot(invalid).await.unwrap();
    let traceparent = response
        .headers()
        .get("traceparent")
        .and_then(|value| value.to_str().ok())
        .unwrap();
    assert_eq!(traceparent.len(), 55);
    assert_ne!(&traceparent[3..35], "00000000000000000000000000000000");
    assert!(traceparent[36..52].bytes().any(|byte| byte != b'0'));
    assert_eq!(&traceparent[53..55], "01");
    assert!(
        [&traceparent[3..35], &traceparent[36..52]]
            .into_iter()
            .flat_map(str::bytes)
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    );
    let generated_trace_id = traceparent[3..35].to_owned();

    let response = router
        .oneshot(Request::get("/healthz").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let traceparent = response
        .headers()
        .get("traceparent")
        .and_then(|value| value.to_str().ok())
        .unwrap();
    assert_ne!(&traceparent[3..35], generated_trace_id);
}

/// Split an SSE body into its `data:` payloads (keep-alive comment lines skipped).
fn parse_sse(bytes: &[u8]) -> Vec<String> {
    let text = String::from_utf8_lossy(bytes);
    text.split("\n\n")
        .filter_map(|block| block.strip_prefix("data: ").map(str::to_owned))
        .collect()
}

/// The chunks before the terminal `[DONE]`, parsed as JSON.
fn sse_chunks(events: &[String]) -> Vec<Value> {
    events[..events.len() - 1]
        .iter()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect()
}

#[tokio::test]
async fn nonstream_schema_roundtrip() {
    let (router, _) = mock_router(vec![10, 11, 12], FinishReason::Stop);
    let (status, body) = send(
        &router,
        chat(json!({"model":"tritium","messages":[{"role":"user","content":"1 2"}]})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(v["choices"][0]["message"]["role"], "assistant");
    assert_eq!(v["choices"][0]["message"]["content"], "10 11 12");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    assert_eq!(v["usage"]["prompt_tokens"], 2);
    assert_eq!(v["usage"]["completion_tokens"], 3);
    assert_eq!(v["usage"]["total_tokens"], 5);
}

#[tokio::test]
async fn sse_framing_and_done() {
    let (router, _) = mock_router(vec![10, 11, 12], FinishReason::Stop);
    let (status, body) = send(
        &router,
        chat(json!({"model":"tritium","stream":true,"messages":[{"role":"user","content":"1"}]})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let events = parse_sse(&body);
    assert_eq!(
        events.last().unwrap(),
        "[DONE]",
        "stream must end with [DONE]"
    );
    let chunks = sse_chunks(&events);
    assert_eq!(chunks[0]["object"], "chat.completion.chunk");
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    assert!(chunks[0]["choices"][0]["finish_reason"].is_null());
    let terminals: Vec<_> = chunks
        .iter()
        .filter(|c| !c["choices"][0]["finish_reason"].is_null())
        .collect();
    assert_eq!(terminals.len(), 1, "exactly one terminal chunk");
    assert_eq!(terminals[0]["choices"][0]["finish_reason"], "stop");
    // ids stable across chunks
    let id0 = chunks[0]["id"].as_str().unwrap();
    assert!(chunks.iter().all(|c| c["id"] == id0));
}

#[tokio::test]
async fn stream_concat_equals_nonstream() {
    let script = vec![10, 11, 12, 13];
    let (r1, _) = mock_router(script.clone(), FinishReason::Stop);
    let (_, nbody) = send(
        &r1,
        chat(json!({"model":"tritium","messages":[{"role":"user","content":"1"}]})),
    )
    .await;
    let nv: Value = serde_json::from_slice(&nbody).unwrap();
    let nonstream = nv["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_owned();

    let (r2, _) = mock_router(script, FinishReason::Stop);
    let (_, sbody) = send(
        &r2,
        chat(json!({"model":"tritium","stream":true,"messages":[{"role":"user","content":"1"}]})),
    )
    .await;
    let mut concat = String::new();
    for c in sse_chunks(&parse_sse(&sbody)) {
        if let Some(s) = c["choices"][0]["delta"]["content"].as_str() {
            concat.push_str(s);
        }
    }
    assert_eq!(concat, nonstream);
}

#[tokio::test]
async fn finish_reason_length_when_truncated() {
    let (router, _) = mock_router(vec![1, 2, 3, 4, 5], FinishReason::Stop);
    let (_, body) = send(
        &router,
        chat(json!({"model":"tritium","max_tokens":2,"messages":[{"role":"user","content":"1"}]})),
    )
    .await;
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["usage"]["completion_tokens"], 2);
}

#[tokio::test]
async fn stop_string_truncates_nonstream() {
    // decode([10,11,12]) = "10 11 12"; stop "11" truncates to "10 ".
    let (router, _) = mock_router(vec![10, 11, 12], FinishReason::Length);
    let (_, body) = send(
        &router,
        chat(json!({"model":"tritium","stop":"11","messages":[{"role":"user","content":"1"}]})),
    )
    .await;
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "10 ");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    // Stop-string hits CANCEL generation (review parity fix): usage counts
    // tokens up to the match (2: "10", "11"), not the whole scripted budget,
    // and agrees with what the streamed path reports for the same request.
    assert_eq!(v["usage"]["completion_tokens"], 2);
}

/// OpenAI parity: stream_options without stream:true is a 400.
#[tokio::test]
async fn stream_options_requires_stream() {
    let (router, _) = mock_router(vec![1], FinishReason::Stop);
    let (status, _) = send(
        &router,
        chat(
            json!({"model":"tritium","stream_options":{"include_usage":true},
                    "messages":[{"role":"user","content":"1"}]}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn stop_string_truncates_stream() {
    let (router, _) = mock_router(vec![10, 11, 12], FinishReason::Length);
    let (_, body) = send(
        &router,
        chat(json!({"model":"tritium","stream":true,"stop":"11","messages":[{"role":"user","content":"1"}]})),
    )
    .await;
    let events = parse_sse(&body);
    let chunks = sse_chunks(&events);
    let mut concat = String::new();
    for c in &chunks {
        if let Some(s) = c["choices"][0]["delta"]["content"].as_str() {
            concat.push_str(s);
        }
    }
    assert_eq!(concat, "10 ", "stop string truncates streamed content");
    let terminal = chunks
        .iter()
        .find(|c| !c["choices"][0]["finish_reason"].is_null())
        .unwrap();
    assert_eq!(terminal["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
async fn models_liveness_and_readiness_split_during_drain() {
    let (router, draining) = mock_router(vec![1], FinishReason::Stop);
    let (s, body) = send(
        &router,
        Request::builder()
            .uri("/v1/models")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["object"], "list");
    assert_eq!(v["data"][0]["id"], "tritium");

    let (ok, body) = send(
        &router,
        Request::builder()
            .uri("/healthz")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(ok, StatusCode::OK);
    let health: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(health["worker_alive"], true);
    assert_eq!(health["draining"], false);
    let (ready, body) = send(
        &router,
        Request::builder()
            .uri("/readyz")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(ready, StatusCode::OK);
    let readiness: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(readiness["status"], "ready");
    assert_eq!(readiness["production_artifact"], false);
    assert_eq!(readiness["artifact_ready"], true);
    assert_eq!(readiness["release_gate"], "legacy_compatibility");
    assert!(readiness["startup_receipt"].is_null());

    draining.store(true, Ordering::Relaxed);
    let (alive, body) = send(
        &router,
        Request::builder()
            .uri("/healthz")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(alive, StatusCode::OK);
    let health: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(health["worker_alive"], true);
    assert_eq!(health["draining"], true);
    let (drained, body) = send(
        &router,
        Request::builder()
            .uri("/readyz")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(drained, StatusCode::SERVICE_UNAVAILABLE);
    let readiness: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(readiness["status"], "not_ready");
    assert_eq!(readiness["draining"], true);
}

#[tokio::test]
async fn invalid_requests_rejected() {
    let (router, _) = mock_router(vec![1], FinishReason::Stop);
    for uri in [
        "/v1/chat/completions",
        "/v1/tree/session",
        "/v1/tree/verify",
    ] {
        let request = Request::post(uri)
            .header("content-type", "application/json")
            .body(Body::from("{"))
            .unwrap();
        let (status, body) = send(&router, request).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let error: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(error["error"]["type"], "invalid_request_error");
        assert_eq!(
            error["error"]["message"],
            "request body must be valid application/json"
        );
    }
    let missing_content_type = Request::post("/v1/chat/completions")
        .body(Body::from("{}"))
        .unwrap();
    let (status, body) = send(&router, missing_content_type).await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    let error: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert_eq!(
        error["error"]["message"],
        "content-type must be application/json"
    );

    let (s, b) = send(&router, chat(json!({"model":"tritium","messages":[]}))).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let v: Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(v["error"]["param"], "messages");

    let (s2, _) = send(
        &router,
        chat(
            json!({"model":"tritium","temperature":9.0,"messages":[{"role":"user","content":"1"}]}),
        ),
    )
    .await;
    assert_eq!(s2, StatusCode::BAD_REQUEST);

    let (s3, _) = send(
        &router,
        chat(json!({"model":"does-not-exist","messages":[{"role":"user","content":"1"}]})),
    )
    .await;
    assert_eq!(s3, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn request_resource_limits_reject_before_queue_admission() {
    let (router, _) = build_router_with_limits(
        Box::new(MockGenerator::new(vec![1])),
        shared_tok(),
        ServeConfig::default(),
        RequestLimits {
            max_messages: 1,
            max_prompt_bytes: 8,
            max_prompt_tokens: 2,
            max_new_tokens: 2,
            max_total_tokens: 3,
        },
    );

    let cases = [
        (
            json!({"model":"tritium","messages":[
                {"role":"user","content":"1"},
                {"role":"user","content":"2"}
            ]}),
            "messages",
        ),
        (
            json!({"model":"tritium","messages":[
                {"role":"user","content":"12345"}
            ]}),
            "messages",
        ),
        (
            json!({"model":"tritium","messages":[
                {"role":"u","content":"1 2 3"}
            ]}),
            "messages",
        ),
        (
            json!({"model":"tritium","max_tokens":3,"messages":[
                {"role":"u","content":"1"}
            ]}),
            "max_tokens",
        ),
        (
            json!({"model":"tritium","max_tokens":2,"messages":[
                {"role":"u","content":"1 2"}
            ]}),
            "max_tokens",
        ),
    ];

    for (body, expected_param) in cases {
        let (status, response) = send(&router, chat(body)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let value: Value = serde_json::from_slice(&response).unwrap();
        assert_eq!(value["error"]["type"], "invalid_request_error");
        assert_eq!(value["error"]["param"], expected_param);
    }
}

#[tokio::test]
async fn concurrent_requests_complete_and_unique() {
    let (router, _) = mock_router(vec![10, 11, 12], FinishReason::Stop);
    let mut handles = Vec::new();
    for _ in 0..8 {
        let r = router.clone();
        handles.push(tokio::spawn(async move {
            send(
                &r,
                chat(json!({"model":"tritium","messages":[{"role":"user","content":"1"}]})),
            )
            .await
        }));
    }
    let mut ids = HashSet::new();
    for h in handles {
        let (status, body) = h.await.unwrap();
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["choices"][0]["message"]["content"], "10 11 12");
        ids.insert(v["id"].as_str().unwrap().to_owned());
    }
    assert_eq!(ids.len(), 8, "each concurrent response has a unique id");
}

#[tokio::test]
async fn backpressure_429_when_full() {
    // A slow mock holds the single worker; with queue_cap=1, a burst overflows -> 429.
    let mock = MockGenerator {
        step_delay_ms: 300,
        ..MockGenerator::new(vec![1, 2, 3, 4])
    };
    let (router, _) = router_with(mock, {
        let mut c = ServeConfig::default();
        c.queue_cap = 1;
        c
    });
    let mut handles = Vec::new();
    for _ in 0..6 {
        let r = router.clone();
        handles.push(tokio::spawn(async move {
            send(
                &r,
                chat(json!({"model":"tritium","messages":[{"role":"user","content":"1"}]})),
            )
            .await
            .0
        }));
    }
    let mut statuses = Vec::new();
    for h in handles {
        statuses.push(h.await.unwrap());
    }
    let rejected = statuses
        .iter()
        .filter(|s| **s == StatusCode::TOO_MANY_REQUESTS)
        .count();
    assert!(
        rejected >= 1,
        "expected at least one 429 under backpressure, got {statuses:?}"
    );
}

#[tokio::test]
async fn rejects_bad_params() {
    let (router, _) = mock_router(vec![1], FinishReason::Stop);
    // top_p out of range
    let (s1, _) = send(
        &router,
        chat(json!({"model":"tritium","top_p":1.5,"temperature":0.7,"messages":[{"role":"user","content":"1"}]})),
    )
    .await;
    assert_eq!(s1, StatusCode::BAD_REQUEST, "top_p > 1 -> 400");
    // empty stop string
    let (s2, _) = send(
        &router,
        chat(json!({"model":"tritium","stop":"","messages":[{"role":"user","content":"1"}]})),
    )
    .await;
    assert_eq!(s2, StatusCode::BAD_REQUEST, "empty stop -> 400");
    // max_tokens 0
    let (s3, _) = send(
        &router,
        chat(json!({"model":"tritium","max_tokens":0,"messages":[{"role":"user","content":"1"}]})),
    )
    .await;
    assert_eq!(s3, StatusCode::BAD_REQUEST, "max_tokens 0 -> 400");
    // empty content -> empty prompt after tokenization
    let (s4, _) = send(
        &router,
        chat(json!({"model":"tritium","messages":[{"role":"user","content":"  "}]})),
    )
    .await;
    assert_eq!(s4, StatusCode::BAD_REQUEST, "empty prompt -> 400");
}

#[tokio::test]
async fn stream_backend_error_signals_error_not_clean_stop() {
    let tok: Arc<dyn Tokenizer + Send + Sync> = Arc::new(IdPassthroughTokenizer::default());
    let (router, _) = build_router(Box::new(ErrGen), tok, ServeConfig::default());
    let (status, body) = send(
        &router,
        chat(json!({"model":"tritium","stream":true,"messages":[{"role":"user","content":"1"}]})),
    )
    .await;
    assert_eq!(status, StatusCode::OK); // stream headers already committed
    let events = parse_sse(&body);
    assert_eq!(events.last().unwrap(), "[DONE]");
    let chunks = sse_chunks(&events);
    let terminal = chunks
        .iter()
        .find(|c| !c["choices"][0]["finish_reason"].is_null())
        .expect("a terminal chunk");
    assert_eq!(
        terminal["choices"][0]["finish_reason"], "error",
        "a backend error must surface a distinct finish_reason, not a clean stop"
    );
}

#[tokio::test]
async fn worker_survives_panic_and_stays_healthy() {
    let tok: Arc<dyn Tokenizer + Send + Sync> = Arc::new(IdPassthroughTokenizer::default());
    let (router, _) = build_router(Box::new(PanicGen), tok, ServeConfig::default());
    // First request: the generator panics; the worker catches it -> 500, not a hang.
    let (s1, _) = send(
        &router,
        chat(json!({"model":"tritium","messages":[{"role":"user","content":"1"}]})),
    )
    .await;
    assert_eq!(s1, StatusCode::INTERNAL_SERVER_ERROR);
    // /healthz still ok — the panic did not zombify the worker.
    let (h, _) = send(
        &router,
        Request::builder()
            .uri("/healthz")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(h, StatusCode::OK, "worker survived the panic; /healthz ok");
    // A second request is still served (worker alive), not wedged.
    let (s2, _) = send(
        &router,
        chat(json!({"model":"tritium","messages":[{"role":"user","content":"1"}]})),
    )
    .await;
    assert_eq!(s2, StatusCode::INTERNAL_SERVER_ERROR);
}

#[tokio::test]
async fn graceful_shutdown_midstream_is_wellformed() {
    let mock = MockGenerator {
        step_delay_ms: 100,
        ..MockGenerator::new(vec![10, 11, 12, 13, 14, 15, 16, 17])
    };
    let (router, draining) = router_with(mock, ServeConfig::default());
    let r = router.clone();
    let handle = tokio::spawn(async move {
        send(
            &r,
            chat(
                json!({"model":"tritium","stream":true,"messages":[{"role":"user","content":"1"}]}),
            ),
        )
        .await
    });
    // Let a couple tokens flow, then drain mid-stream.
    tokio::time::sleep(Duration::from_millis(250)).await;
    draining.store(true, Ordering::Relaxed);

    let (status, body) = handle.await.unwrap();
    assert_eq!(status, StatusCode::OK);
    let events = parse_sse(&body);
    assert_eq!(
        events.last().unwrap(),
        "[DONE]",
        "interrupted stream still terminates with [DONE]"
    );
    let chunks = sse_chunks(&events);
    let terminals = chunks
        .iter()
        .filter(|c| !c["choices"][0]["finish_reason"].is_null())
        .count();
    assert_eq!(
        terminals, 1,
        "interrupted stream still has exactly one terminal chunk"
    );
}

#[tokio::test]
async fn worker_phase_is_causal_and_drain_skips_queued_prefill() {
    let calls = Arc::new(AtomicUsize::new(0));
    let prefill_entered = Arc::new(AtomicBool::new(false));
    let release_prefill = Arc::new(AtomicBool::new(false));
    let decode_entered = Arc::new(AtomicBool::new(false));
    let release_decode = Arc::new(AtomicBool::new(false));
    let generator = PhaseGateGen {
        calls: calls.clone(),
        prefill_entered: prefill_entered.clone(),
        release_prefill: release_prefill.clone(),
        decode_entered: decode_entered.clone(),
        release_decode: release_decode.clone(),
    };
    let cfg = {
        let mut c = ServeConfig::default();
        c.queue_cap = 1;
        c
    };
    let (router, draining) = build_router(Box::new(generator), shared_tok(), cfg);

    let first = router
        .clone()
        .oneshot(chat(json!({
            "model": "tritium",
            "messages": [{"role": "user", "content": "1"}],
            "stream": true
        })))
        .await
        .unwrap();
    let mut first_body = first.into_body();
    assert!(first_body.frame().await.transpose().unwrap().is_some());
    wait_flag(&prefill_entered).await;

    let (_, metrics) = send(
        &router,
        Request::get("/metrics").body(Body::empty()).unwrap(),
    )
    .await;
    let metrics = String::from_utf8(metrics).unwrap();
    assert!(
        metrics.contains("tritium_worker_phase{phase=\"prefill\"} 1\n"),
        "{metrics}"
    );

    let second = router
        .clone()
        .oneshot(chat(json!({
            "model": "tritium",
            "messages": [{"role": "user", "content": "2"}],
            "stream": true
        })))
        .await
        .unwrap();
    let mut second_body = second.into_body();
    assert!(second_body.frame().await.transpose().unwrap().is_some());
    let (_, metrics) = send(
        &router,
        Request::get("/metrics").body(Body::empty()).unwrap(),
    )
    .await;
    assert!(
        String::from_utf8(metrics)
            .unwrap()
            .contains("tritium_queue_depth 1\n")
    );

    release_prefill.store(true, Ordering::SeqCst);
    wait_flag(&decode_entered).await;
    let (_, metrics) = send(
        &router,
        Request::get("/metrics").body(Body::empty()).unwrap(),
    )
    .await;
    let metrics = String::from_utf8(metrics).unwrap();
    assert!(
        metrics.contains("tritium_worker_phase{phase=\"decode\"} 1\n"),
        "{metrics}"
    );

    draining.store(true, Ordering::SeqCst);
    release_decode.store(true, Ordering::SeqCst);
    let first_tail = tokio::time::timeout(Duration::from_secs(2), first_body.collect())
        .await
        .unwrap()
        .unwrap()
        .to_bytes();
    let second_tail = tokio::time::timeout(Duration::from_secs(2), second_body.collect())
        .await
        .unwrap()
        .unwrap()
        .to_bytes();
    assert!(!first_tail.is_empty());
    assert!(
        String::from_utf8_lossy(&second_tail).contains("\"finish_reason\":\"error\""),
        "{}",
        String::from_utf8_lossy(&second_tail)
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "queued request must not enter prefill after drain"
    );
}

// ───────────────────── BASTION tree-verify surface (ADR 0014) ─────────────────────

/// A session-capable test generator: scripted pending token + committed
/// streams, plus the same open/invalidate semantics `RunnerGenerator` has —
/// lets the contract suite pin every tree status code without a model.
#[derive(Debug)]
struct TreeMock {
    session_open: bool,
    pending: u32,
    committed: Vec<u32>,
    /// When set, `tree_verify` returns this instead of `committed`.
    verify_error: Option<tritium_serve::TreeOpError>,
}

impl Generator for TreeMock {
    fn generate(
        &mut self,
        _req: &GenRequest,
        on_step: &mut dyn FnMut(Step) -> bool,
    ) -> Result<(), GenError> {
        // A generation invalidates the session (mirrors RunnerGenerator).
        self.session_open = false;
        let _ = on_step(Step {
            token: 7,
            finished: true,
            finish_reason: Some(FinishReason::Stop),
            logprobs: None,
        });
        Ok(())
    }
    fn n_ctx(&self) -> usize {
        4096
    }
    fn vocab(&self) -> usize {
        128_256
    }
    fn open_tree_session(&mut self, _prompt: &[u32]) -> Result<u32, tritium_serve::TreeOpError> {
        self.session_open = true;
        Ok(self.pending)
    }
    fn tree_verify(
        &mut self,
        _tokens: &[u32],
        _parents: &[i32],
    ) -> Result<Vec<u32>, tritium_serve::TreeOpError> {
        if !self.session_open {
            return Err(tritium_serve::TreeOpError::Conflict(
                "no open tree session".to_owned(),
            ));
        }
        match &self.verify_error {
            Some(e) => Err(e.clone()),
            None => Ok(self.committed.clone()),
        }
    }
}

async fn post_json(
    router: &mut Router,
    path: &str,
    body: serde_json::Value,
) -> (u16, serde_json::Value) {
    let req = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .expect("request");
    let resp = tower::ServiceExt::oneshot(router.clone(), req)
        .await
        .expect("oneshot");
    let status = resp.status().as_u16();
    let bytes = http_body_util::BodyExt::collect(resp.into_body())
        .await
        .expect("body")
        .to_bytes();
    let v = serde_json::from_slice(&bytes).unwrap_or(serde_json::json!(null));
    (status, v)
}

#[tokio::test]
async fn tree_work_reports_phases_and_queued_drain_is_503() {
    let open_entered = Arc::new(AtomicBool::new(false));
    let release_open = Arc::new(AtomicBool::new(false));
    let verify_entered = Arc::new(AtomicBool::new(false));
    let release_verify = Arc::new(AtomicBool::new(false));
    let tree = TreeGateGen {
        open_entered: open_entered.clone(),
        release_open: release_open.clone(),
        verify_entered: verify_entered.clone(),
        release_verify: release_verify.clone(),
    };
    let (router, _) = build_router(Box::new(tree), shared_tok(), ServeConfig::default());

    let mut request_router = router.clone();
    let open = tokio::spawn(async move {
        post_json(
            &mut request_router,
            "/v1/tree/session",
            json!({"prompt_tokens": [1]}),
        )
        .await
    });
    wait_flag(&open_entered).await;
    let (_, metrics) = send(
        &router,
        Request::get("/metrics").body(Body::empty()).unwrap(),
    )
    .await;
    assert!(
        String::from_utf8(metrics)
            .unwrap()
            .contains("tritium_worker_phase{phase=\"prefill\"} 1\n")
    );
    release_open.store(true, Ordering::SeqCst);
    assert_eq!(open.await.unwrap().0, 200);

    let mut request_router = router.clone();
    let verify = tokio::spawn(async move {
        post_json(
            &mut request_router,
            "/v1/tree/verify",
            json!({"tokens": [10], "parents": [-1]}),
        )
        .await
    });
    wait_flag(&verify_entered).await;
    let (_, metrics) = send(
        &router,
        Request::get("/metrics").body(Body::empty()).unwrap(),
    )
    .await;
    assert!(
        String::from_utf8(metrics)
            .unwrap()
            .contains("tritium_worker_phase{phase=\"decode\"} 1\n")
    );
    release_verify.store(true, Ordering::SeqCst);
    assert_eq!(verify.await.unwrap().0, 200);

    let calls = Arc::new(AtomicUsize::new(0));
    let prefill_entered = Arc::new(AtomicBool::new(false));
    let release_prefill = Arc::new(AtomicBool::new(false));
    let decode_entered = Arc::new(AtomicBool::new(false));
    let release_decode = Arc::new(AtomicBool::new(false));
    let generator = PhaseGateGen {
        calls: calls.clone(),
        prefill_entered: prefill_entered.clone(),
        release_prefill: release_prefill.clone(),
        decode_entered,
        release_decode: release_decode.clone(),
    };
    let (router, draining) =
        build_router(Box::new(generator), shared_tok(), ServeConfig::default());
    let first = router
        .clone()
        .oneshot(chat(json!({
            "model": "tritium",
            "messages": [{"role": "user", "content": "1"}],
            "stream": true
        })))
        .await
        .unwrap();
    let mut first_body = first.into_body();
    assert!(first_body.frame().await.transpose().unwrap().is_some());
    wait_flag(&prefill_entered).await;

    let mut request_router = router.clone();
    let queued = tokio::spawn(async move {
        post_json(
            &mut request_router,
            "/v1/tree/session",
            json!({"prompt_tokens": [1]}),
        )
        .await
    });
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let (_, metrics) = send(
                &router,
                Request::get("/metrics").body(Body::empty()).unwrap(),
            )
            .await;
            if String::from_utf8(metrics)
                .unwrap()
                .contains("tritium_queue_depth 1\n")
            {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("tree request did not enter queue");
    draining.store(true, Ordering::SeqCst);
    release_prefill.store(true, Ordering::SeqCst);
    release_decode.store(true, Ordering::SeqCst);
    let (status, body) = tokio::time::timeout(Duration::from_secs(2), queued)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(status, 503);
    assert_eq!(body["error"]["type"], "draining");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    drop(first_body);
}

#[tokio::test]
async fn tree_endpoints_map_statuses_by_variant() {
    // Default MockGenerator refuses tree ops → 501 at session-open.
    let (mut router, _) = mock_router(vec![1], FinishReason::Stop);
    let (st, _v) = post_json(
        &mut router,
        "/v1/tree/session",
        serde_json::json!({"prompt_tokens": [1, 2]}),
    )
    .await;
    assert_eq!(st, 501, "default generator must refuse with 501");

    // Session-capable mock: 200 open, 200 verify, 409 after a chat completion.
    let tree = TreeMock {
        session_open: false,
        pending: 42,
        committed: vec![43, 44],
        verify_error: None,
    };
    let (mut router, _) = build_router(Box::new(tree), shared_tok(), ServeConfig::default());
    let (st, v) = post_json(
        &mut router,
        "/v1/tree/session",
        serde_json::json!({"prompt_tokens": [1, 2]}),
    )
    .await;
    assert_eq!((st, v["pending_token"].as_u64()), (200, Some(42)));
    let (st, v) = post_json(
        &mut router,
        "/v1/tree/verify",
        serde_json::json!({"tokens": [42, 43], "parents": [-1, 0]}),
    )
    .await;
    assert_eq!(st, 200);
    assert_eq!(v["committed"], serde_json::json!([43, 44]));

    // 409 without a session (fresh router → session never opened).
    let tree = TreeMock {
        session_open: false,
        pending: 42,
        committed: vec![],
        verify_error: None,
    };
    let (mut router, _) = build_router(Box::new(tree), shared_tok(), ServeConfig::default());
    let (st, _v) = post_json(
        &mut router,
        "/v1/tree/verify",
        serde_json::json!({"tokens": [1], "parents": [-1]}),
    )
    .await;
    assert_eq!(st, 409);

    // 400 (BadRequest) and 500 (Internal) map by variant, never by string.
    for (err, want) in [
        (
            tritium_serve::TreeOpError::BadRequest("parents[1]=5 is not topological".into()),
            400u16,
        ),
        // The trap the string-sniffing version fell into: an INTERNAL error
        // whose message contains "not supported" must stay a 500, not 501.
        (
            tritium_serve::TreeOpError::Internal("driver: operation not supported".into()),
            500,
        ),
    ] {
        let tree = TreeMock {
            session_open: false,
            pending: 42,
            committed: vec![],
            verify_error: Some(err),
        };
        let (mut router, _) = build_router(Box::new(tree), shared_tok(), ServeConfig::default());
        let (st, _v) = post_json(
            &mut router,
            "/v1/tree/session",
            serde_json::json!({"prompt_tokens": [1]}),
        )
        .await;
        assert_eq!(st, 200);
        let (st, _v) = post_json(
            &mut router,
            "/v1/tree/verify",
            serde_json::json!({"tokens": [1], "parents": [-1]}),
        )
        .await;
        assert_eq!(st, want);
    }
}

/// Bearer auth: with `auth_token` set, requests without (or with a wrong)
/// token are 401; the right token passes. (P1 network-exposure hardening.)
#[tokio::test]
async fn bearer_auth_enforced_when_configured() {
    let (router, _d) = router_with(MockGenerator::new(vec![10, 11]), {
        let mut c = ServeConfig::default();
        c.auth_token = Some("sekrit".into());
        c
    });
    // No token → 401.
    let req = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::json!({"model":"tritium","messages":[{"role":"user","content":"1"}]})
                .to_string(),
        ))
        .unwrap();
    let (status, _) = send(&router, req).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    // Wrong token → 401.
    let req = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .header("authorization", "Bearer nope")
        .body(Body::from(
            serde_json::json!({"model":"tritium","messages":[{"role":"user","content":"1"}]})
                .to_string(),
        ))
        .unwrap();
    let (status, _) = send(&router, req).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    // Right token → 200.
    let req = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .header("authorization", "Bearer sekrit")
        .body(Body::from(
            serde_json::json!({"model":"tritium","messages":[{"role":"user","content":"1"}]})
                .to_string(),
        ))
        .unwrap();
    let (status, _) = send(&router, req).await;
    assert_eq!(status, StatusCode::OK);
    // Health is also behind auth when configured (uniform surface).
    let req = Request::get("/healthz").body(Body::empty()).unwrap();
    let (status, _) = send(&router, req).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let req = Request::get("/readyz").body(Body::empty()).unwrap();
    let (status, _) = send(&router, req).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

/// Rotating keys are separate bounded principals: exhausting one bucket does
/// not affect another, probe routes do not consume generation credit, and a
/// rejection carries stable OpenAI/Retry-After/metric semantics.
#[tokio::test]
async fn rotating_auth_has_per_principal_rate_buckets() {
    let (router, _d) = build_router_governed(
        Box::new(MockGenerator::new(vec![10])),
        shared_tok(),
        ServeConfig::default(),
        RequestLimits::default(),
        {
            let mut a = AdmissionPolicy::default();
            a.bearer_tokens = vec!["old-key".into(), "new-key".into()];
            a.rate_limit = Some(PrincipalRateLimit {
                requests_per_minute: 1,
                burst: 1,
            });
            a
        },
    )
    .expect("valid governed router");

    let request = |token: &'static str| {
        Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .header("authorization", format!("Bearer {token}"))
            .body(Body::from(
                json!({"model":"tritium","messages":[{"role":"user","content":"1"}]}).to_string(),
            ))
            .unwrap()
    };
    assert_eq!(send(&router, request("old-key")).await.0, StatusCode::OK);

    let response = router.clone().oneshot(request("old-key")).await.unwrap();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(response.headers()["retry-after"], "60");
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let body: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(body["error"]["type"], "rate_limit_exceeded");

    // Probe access is authenticated but never charged against generation.
    let health = Request::get("/healthz")
        .header("authorization", "Bearer old-key")
        .body(Body::empty())
        .unwrap();
    assert_eq!(send(&router, health).await.0, StatusCode::OK);

    // The rotating replacement key has its own fixed bucket.
    assert_eq!(send(&router, request("new-key")).await.0, StatusCode::OK);
    let metrics = Request::get("/metrics")
        .header("authorization", "Bearer new-key")
        .body(Body::empty())
        .unwrap();
    let (status, body) = send(&router, metrics).await;
    assert_eq!(status, StatusCode::OK);
    let text = String::from_utf8(body).unwrap();
    assert!(text.contains("tritium_rate_rejections_total 1\n"), "{text}");
}

/// Body limit: an over-2MiB request body is rejected, not buffered.
#[tokio::test]
async fn oversized_body_rejected() {
    let (router, _d) = router_with(MockGenerator::new(vec![10]), ServeConfig::default());
    let big = "9 ".repeat(2 * 1024 * 1024); // > 2 MiB of token text
    let req = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(format!(
            r#"{{"model":"tritium","messages":[{{"role":"user","content":"{big}"}}]}}"#
        )))
        .unwrap();
    let (status, body) = send(&router, req).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    let error: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert_eq!(
        error["error"]["message"],
        "request body exceeds configured byte limit"
    );
}

#[tokio::test]
async fn dropped_sse_body_records_client_disconnect() {
    let emitted = Arc::new(AtomicUsize::new(0));
    const STEP_MS: u64 = 100;
    let mock = MockGenerator {
        step_delay_ms: STEP_MS,
        emitted: Some(emitted.clone()),
        ..MockGenerator::new(vec![1, 2, 3, 4, 5, 6, 7, 8])
    };
    let (router, _) = router_with(mock, ServeConfig::default());
    let response = router
        .clone()
        .oneshot(chat(json!({
            "model": "tritium",
            "messages": [{"role": "user", "content": "1"}],
            "stream": true,
            "max_tokens": 8
        })))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body();
    // Wait for a content token, not merely the role-first SSE frame, before
    // simulating a disconnect. This proves generation actually started.
    tokio::time::timeout(Duration::from_secs(2), async {
        let mut bytes = Vec::new();
        loop {
            let frame = body
                .frame()
                .await
                .transpose()
                .expect("SSE body frame")
                .expect("stream should emit a token before disconnect");
            if let Ok(data) = frame.into_data() {
                bytes.extend_from_slice(&data);
                if String::from_utf8_lossy(&bytes).contains("\"content\"") {
                    break;
                }
            }
        }
    })
    .await
    .expect("first content token should arrive");
    drop(body);

    async fn metrics(router: &Router) -> String {
        let request = Request::get("/metrics").body(Body::empty()).unwrap();
        let (status, body) = send(router, request).await;
        assert_eq!(status, StatusCode::OK);
        String::from_utf8(body).unwrap()
    }

    // The stream-side active gauge drops before the synchronous worker sees
    // the closed receiver, so one in-flight token may still be counted. Wait
    // for the producer counter itself to stabilize after the disconnect. The
    // quiet window is several steps long: on a loaded runner one 100 ms step
    // can take well over 150 ms, and a shorter window then mistakes that
    // in-flight token for generation continuing.
    let text = metrics(&router).await;
    assert!(
        text.contains("tritium_stream_disconnects_total 1\n"),
        "disconnect was not recorded: {text}"
    );
    let quiet = Duration::from_millis(5 * STEP_MS);
    let settled = tokio::time::timeout(Duration::from_secs(5), async {
        let mut previous = emitted.load(Ordering::SeqCst);
        let mut stable_for = Duration::ZERO;
        loop {
            let current = emitted.load(Ordering::SeqCst);
            if current == previous {
                stable_for += Duration::from_millis(10);
                if stable_for >= quiet {
                    break current;
                }
            } else {
                previous = current;
                stable_for = Duration::ZERO;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    let emitted_after_settle = settled.expect("worker did not settle after disconnect");
    assert!(
        emitted_after_settle < 8,
        "worker emitted all tokens after disconnect"
    );
    tokio::time::sleep(quiet).await;
    assert_eq!(
        emitted.load(Ordering::SeqCst),
        emitted_after_settle,
        "worker kept generating after disconnect was settled"
    );
}

#[tokio::test]
async fn sse_disconnect_during_prefill_cancels_worker_and_recovers() {
    let calls = Arc::new(AtomicUsize::new(0));
    let prefill_entered = Arc::new(AtomicBool::new(false));
    let release_prefill = Arc::new(AtomicBool::new(false));
    let cancellation_observed = Arc::new(AtomicBool::new(false));
    let generator = CancelGateGen {
        calls: calls.clone(),
        prefill_entered: prefill_entered.clone(),
        release_prefill: release_prefill.clone(),
        cancellation_observed: cancellation_observed.clone(),
    };
    let (router, _) = build_router(Box::new(generator), shared_tok(), ServeConfig::default());

    let response = router
        .clone()
        .oneshot(chat(json!({
            "model": "tritium",
            "messages": [{"role": "user", "content": "1"}],
            "stream": true
        })))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body();
    // The first SSE frame is the role chunk; wait until the worker is blocked
    // in prefill before simulating a client disconnect.
    assert!(body.frame().await.transpose().unwrap().is_some());
    wait_flag(&prefill_entered).await;
    drop(body);

    release_prefill.store(true, Ordering::SeqCst);
    wait_flag(&cancellation_observed).await;
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // A new request must be serviced after the cancelled generation retires.
    let (status, body) = tokio::time::timeout(
        Duration::from_secs(2),
        send(
            &router,
            chat(json!({
                "model": "tritium",
                "messages": [{"role": "user", "content": "2"}],
                "max_tokens": 1
            })),
        ),
    )
    .await
    .expect("worker should recover after a prefill disconnect");
    assert_eq!(status, StatusCode::OK);
    let response: Value = serde_json::from_slice(&body).expect("OpenAI response JSON");
    assert_eq!(response["choices"][0]["message"]["content"], "10");
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn queued_sse_disconnect_skips_prefill_and_recovers() {
    let calls = Arc::new(AtomicUsize::new(0));
    let prefill_entered = Arc::new(AtomicBool::new(false));
    let release_prefill = Arc::new(AtomicBool::new(false));
    let generator = CancelGateGen {
        calls: calls.clone(),
        prefill_entered: prefill_entered.clone(),
        release_prefill: release_prefill.clone(),
        cancellation_observed: Arc::new(AtomicBool::new(false)),
    };
    let (router, _) = build_router(Box::new(generator), shared_tok(), ServeConfig::default());

    let first = router
        .clone()
        .oneshot(chat(json!({
            "model": "tritium",
            "messages": [{"role": "user", "content": "1"}],
            "stream": true
        })))
        .await
        .unwrap();
    assert_eq!(first.status(), StatusCode::OK);
    let mut first_body = first.into_body();
    assert!(first_body.frame().await.transpose().unwrap().is_some());
    wait_flag(&prefill_entered).await;

    let queued = router
        .clone()
        .oneshot(chat(json!({
            "model": "tritium",
            "messages": [{"role": "user", "content": "2"}],
            "stream": true
        })))
        .await
        .unwrap();
    assert_eq!(queued.status(), StatusCode::OK);
    let mut queued_body = queued.into_body();
    assert!(queued_body.frame().await.transpose().unwrap().is_some());
    let (_, metrics) = send(
        &router,
        Request::get("/metrics").body(Body::empty()).unwrap(),
    )
    .await;
    assert!(
        String::from_utf8(metrics)
            .unwrap()
            .contains("tritium_queue_depth 1\n")
    );
    // The worker is still held in the first request, so receiver closure
    // necessarily precedes dispatch of the queued request.
    drop(queued_body);
    release_prefill.store(true, Ordering::SeqCst);
    tokio::time::timeout(Duration::from_secs(2), first_body.collect())
        .await
        .expect("first request should retire")
        .unwrap();

    let (status, body) = tokio::time::timeout(
        Duration::from_secs(2),
        send(
            &router,
            chat(json!({
                "model": "tritium",
                "messages": [{"role": "user", "content": "3"}],
                "max_tokens": 1
            })),
        ),
    )
    .await
    .expect("worker should recover after queued disconnect");
    assert_eq!(status, StatusCode::OK);
    let response: Value = serde_json::from_slice(&body).expect("OpenAI response JSON");
    assert_eq!(response["choices"][0]["message"]["content"], "10");
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "queued disconnect must skip model entry, not only token delivery"
    );
    let (_, metrics) = send(
        &router,
        Request::get("/metrics").body(Body::empty()).unwrap(),
    )
    .await;
    assert!(
        String::from_utf8(metrics)
            .unwrap()
            .contains("tritium_queue_depth 0\n")
    );
}

#[tokio::test]
async fn inflight_cap_retains_unpolled_sse_until_body_drop() {
    let (router, _) = router_with(MockGenerator::new(vec![10]), {
        let mut config = ServeConfig::default();
        config.max_concurrent_requests = 1;
        config.request_timeout_secs = 0;
        config
    });
    let request = || {
        chat(json!({
            "model": "tritium",
            "messages": [{"role": "user", "content": "1"}],
            "max_tokens": 1,
            "stream": true
        }))
    };
    let first = router.clone().oneshot(request()).await.unwrap();
    assert_eq!(first.status(), StatusCode::OK);
    // Keep the body alive without polling it. Returning headers is not the
    // end of this request's memory/FD ownership.
    let first_body = first.into_body();
    let second = tokio::time::timeout(Duration::from_secs(2), router.clone().oneshot(request()))
        .await
        .expect("an exhausted in-flight budget must reject without an unbounded wait")
        .unwrap();
    assert_eq!(
        second.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "SSE headers must not release the in-flight request slot"
    );
    assert_eq!(second.headers()["retry-after"], "1");
    let error: Value =
        serde_json::from_slice(&second.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(error["error"]["code"], "rate_limit_exceeded");
    drop(first_body);
    let third = tokio::time::timeout(Duration::from_secs(2), router.clone().oneshot(request()))
        .await
        .expect("dropping the body must release its slot")
        .unwrap();
    assert_eq!(third.status(), StatusCode::OK);
    let events = parse_sse(&third.into_body().collect().await.unwrap().to_bytes());
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));
}

#[tokio::test]
async fn inflight_cap_shared_by_model_listing_and_chat() {
    let (router, _) = router_with(MockGenerator::new(vec![10]), {
        let mut config = ServeConfig::default();
        config.max_concurrent_requests = 1;
        config.request_timeout_secs = 0;
        config
    });
    let listing = router
        .clone()
        .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(listing.status(), StatusCode::OK);
    // No generation has run: worker completion cannot explain this slot's
    // lifetime. Different routes must share the configured request budget.
    let response = router
        .clone()
        .oneshot(chat(json!({
            "model": "tritium",
            "messages": [{"role": "user", "content": "1"}],
            "max_tokens": 1
        })))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    drop(listing);
}

#[tokio::test]
async fn inflight_cap_releases_consumed_sse_without_body_drop() {
    let (router, _) = router_with(MockGenerator::new(vec![10]), {
        let mut config = ServeConfig::default();
        config.max_concurrent_requests = 1;
        config
    });
    let request = || {
        chat(json!({
            "model": "tritium",
            "messages": [{"role": "user", "content": "1"}],
            "max_tokens": 1,
            "stream": true
        }))
    };
    let first = router.clone().oneshot(request()).await.unwrap();
    let mut retained_body = first.into_body();
    tokio::time::timeout(Duration::from_secs(2), async {
        while let Some(frame) = retained_body.frame().await {
            frame.unwrap();
        }
    })
    .await
    .expect("one-token stream must finish");
    let next = router.clone().oneshot(request()).await.unwrap();
    assert_eq!(next.status(), StatusCode::OK);
    // EOF, not Rust body destruction, must have released the permit.
    drop(retained_body);
}

#[tokio::test]
async fn inflight_cap_keeps_authenticated_probes_bounded_and_available() {
    let (router, _) = router_with(MockGenerator::new(vec![10]), {
        let mut config = ServeConfig::default();
        config.max_concurrent_requests = 1;
        config.auth_token = Some("fixture-key".to_owned());
        config
    });
    let get = |path: &str, token: &str| {
        Request::get(path)
            .header("authorization", format!("Bearer {token}"))
            .body(Body::empty())
            .unwrap()
    };
    let ordinary = router
        .clone()
        .oneshot(get("/v1/models", "fixture-key"))
        .await
        .unwrap();
    assert_eq!(ordinary.status(), StatusCode::OK);
    for path in ["/healthz", "/readyz", "/metrics"] {
        let (status, _) = send(&router, get(path, "fixture-key")).await;
        assert_eq!(status, StatusCode::OK, "probe starved: {path}");
    }
    let probe = router
        .clone()
        .oneshot(get("/metrics", "fixture-key"))
        .await
        .unwrap();
    assert_eq!(probe.status(), StatusCode::OK);
    let (status, bytes) = send(&router, get("/healthz", "fixture-key")).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    let error: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(error["error"]["code"], "rate_limit_exceeded");
    let (status, _) = send(&router, get("/healthz", "wrong-key")).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    drop(probe);
    let (status, _) = send(&router, get("/healthz", "fixture-key")).await;
    assert_eq!(status, StatusCode::OK);
    drop(ordinary);
    let (status, _) = send(&router, get("/v1/models", "fixture-key")).await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn inflight_cap_releases_cancelled_body_extraction() {
    let (router, _) = router_with(MockGenerator::new(vec![10]), {
        let mut config = ServeConfig::default();
        config.max_concurrent_requests = 1;
        config.request_timeout_secs = 0;
        config
    });
    let entered = Arc::new(AtomicBool::new(false));
    let entered_body = entered.clone();
    let body = Body::from_stream(async_stream::stream! {
        entered_body.store(true, Ordering::SeqCst);
        std::future::pending::<()>().await;
        yield Ok::<_, std::io::Error>(axum::body::Bytes::new());
    });
    let request = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(body)
        .unwrap();
    let task = tokio::spawn(router.clone().oneshot(request));
    wait_flag(&entered).await;
    let (status, _) = send(
        &router,
        Request::get("/v1/models").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    let (status, _) = send(
        &router,
        chat(json!({
            "model": "tritium",
            "messages": [{"role": "user", "content": "1"}],
            "max_tokens": 1
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn inflight_cap_probes_use_idle_capacity_before_the_reserve() {
    let (router, _) = router_with(MockGenerator::new(vec![10]), {
        let mut config = ServeConfig::default();
        config.max_concurrent_requests = 8;
        config
    });
    let mut held = Vec::new();
    // The frozen deployment matrix uses eight concurrent metric collectors.
    // A one-slot probe reserve must not serialize ordinary idle capacity.
    for _ in 0..9 {
        let response = router
            .clone()
            .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        held.push(response);
    }
    let (status, _) = send(
        &router,
        Request::get("/healthz").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    drop(held);
    let (status, _) = send(
        &router,
        Request::get("/v1/models").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn inflight_cap_saturation_does_not_mask_drain() {
    let (router, draining) = router_with(MockGenerator::new(vec![10]), {
        let mut config = ServeConfig::default();
        config.max_concurrent_requests = 1;
        config
    });
    let held = router
        .clone()
        .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(held.status(), StatusCode::OK);
    draining.store(true, Ordering::Release);
    for path in [
        "/v1/chat/completions",
        "/v1/tree/session",
        "/v1/tree/verify",
    ] {
        let request = Request::post(path)
            .header("content-type", "application/json")
            .body(Body::from("{}"))
            .unwrap();
        let (status, bytes) = send(&router, request).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{path}");
        let error: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(error["error"]["message"], "server is draining");
    }
    drop(held);
}

#[tokio::test]
async fn inflight_cap_zero_disables_ordinary_and_probe_budgets() {
    let (router, _) = router_with(MockGenerator::new(vec![10]), {
        let mut config = ServeConfig::default();
        config.max_concurrent_requests = 0;
        config
    });
    let mut held = Vec::new();
    for path in ["/v1/models", "/v1/models", "/metrics", "/metrics"] {
        let response = router
            .clone()
            .oneshot(Request::get(path).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        held.push(response);
    }
}

/// Non-streaming requests are bounded by the request timeout: the handler
/// awaits the full aggregation, so a generation slower than the deadline
/// surfaces as 408.
#[tokio::test]
async fn nonstream_timeout_408() {
    let mock = MockGenerator {
        step_delay_ms: 400, // 4 tokens x 400ms = 1.6s > the 1s deadline
        ..MockGenerator::new(vec![1, 2, 3, 4])
    };
    let (router, _d) = router_with(mock, {
        let mut c = ServeConfig::default();
        c.request_timeout_secs = 1;
        c
    });
    let (status, body) = send(
        &router,
        chat(json!({"model":"tritium","messages":[{"role":"user","content":"1"}]})),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::REQUEST_TIMEOUT,
        "slow non-streaming -> 408"
    );
    let body: Value = serde_json::from_slice(&body).expect("OpenAI timeout envelope");
    assert_eq!(body["error"]["type"], "request_timeout_error");
    assert_eq!(body["error"]["code"], "request_timeout");
}

/// Streaming has an absolute deadline inside the lazy SSE body. Expiry emits
/// a typed OpenAI error event, terminates framing, and drops the receiver so
/// the worker observes cancellation.
#[tokio::test]
async fn sse_deadline_cancels_generation() {
    let mock = MockGenerator {
        step_delay_ms: 400, // total 1.6s of generation vs a 1s deadline
        ..MockGenerator::new(vec![1, 2, 3, 4])
    };
    let (router, _d) = router_with(mock, {
        let mut c = ServeConfig::default();
        c.request_timeout_secs = 1;
        c
    });
    let t0 = std::time::Instant::now();
    let (status, body) = send(
        &router,
        chat(json!({"model":"tritium","stream":true,"messages":[{"role":"user","content":"1"}]})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let events = parse_sse(&body);
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));
    let chunks = sse_chunks(&events);
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    let error = chunks.last().expect("timeout error event");
    assert_eq!(error["error"]["type"], "request_timeout_error");
    assert_eq!(error["error"]["code"], "request_timeout");
    assert!(
        t0.elapsed() >= Duration::from_millis(900),
        "deadline fired too early: {:?}",
        t0.elapsed()
    );
    assert!(
        t0.elapsed() < Duration::from_millis(1500),
        "stream outlived the configured deadline: {:?}",
        t0.elapsed()
    );

    let req = Request::get("/metrics").body(Body::empty()).unwrap();
    let (status, body) = send(&router, req).await;
    assert_eq!(status, StatusCode::OK);
    let text = String::from_utf8(body).unwrap();
    assert!(text.contains("tritium_stream_timeouts_total 1\n"), "{text}");
}

async fn exercise_sse_deadline_body_polling(poll_body: bool) {
    struct TimedDecode {
        entered: Arc<AtomicBool>,
        cancelled: Arc<AtomicBool>,
    }
    impl Generator for TimedDecode {
        fn generate(
            &mut self,
            req: &GenRequest,
            on_step: &mut dyn FnMut(Step) -> bool,
        ) -> Result<(), GenError> {
            self.entered.store(true, Ordering::SeqCst);
            for index in 0..req.max_new {
                std::thread::sleep(Duration::from_millis(50));
                if !on_step(Step {
                    token: 10,
                    finished: index + 1 == req.max_new,
                    logprobs: None,
                    finish_reason: (index + 1 == req.max_new).then_some(FinishReason::Length),
                }) {
                    self.cancelled.store(true, Ordering::SeqCst);
                    break;
                }
            }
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
    let mut config = ServeConfig::default();
    config.request_timeout_secs = 1;
    let (router, _) = build_router(
        Box::new(TimedDecode {
            entered: entered.clone(),
            cancelled: cancelled.clone(),
        }),
        shared_tok(),
        config,
    );
    let response = router
        .clone()
        .oneshot(chat(json!({
            "model": "tritium",
            "messages": [{"role": "user", "content": "1"}],
            "max_tokens": 60,
            "stream": true
        })))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = Some(response.into_body());
    let collected = if poll_body {
        let body = body.take().unwrap();
        Some(tokio::spawn(async move { body.collect().await }))
    } else {
        None
    };
    wait_flag(&entered).await;
    // The unpolled variant retains the body. Sixty tokens fit in the existing
    // 64-event channel, so backpressure cannot masquerade as the deadline.
    tokio::time::timeout(Duration::from_secs(2), async {
        while !cancelled.load(Ordering::SeqCst) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("stream deadline must cancel generation independently of body polling");
    let (_, metrics) = send(
        &router,
        Request::get("/metrics").body(Body::empty()).unwrap(),
    )
    .await;
    assert!(
        String::from_utf8(metrics)
            .unwrap()
            .contains("tritium_stream_timeouts_total 1\n")
    );
    let bytes = match collected {
        Some(task) => task.await.unwrap().unwrap().to_bytes(),
        None => body.unwrap().collect().await.unwrap().to_bytes(),
    };
    let events = parse_sse(&bytes);
    assert_eq!(events.last().map(String::as_str), Some("[DONE]"));
    let chunks = sse_chunks(&events);
    assert_eq!(chunks.last().unwrap()["error"]["code"], "request_timeout");
    let (status, bytes) = send(
        &router,
        chat(json!({
            "model": "tritium",
            "messages": [{"role": "user", "content": "2"}],
            "max_tokens": 1
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let response: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(response["choices"][0]["message"]["content"], "10");
}

#[tokio::test]
async fn sse_deadline_cancels_unpolled_body_and_worker_recovers() {
    exercise_sse_deadline_body_polling(false).await;
}

#[tokio::test]
async fn sse_deadline_cancels_polled_body_and_worker_recovers() {
    exercise_sse_deadline_body_polling(true).await;
}

/// Chat-template rendering: the RoleEot template must reproduce the official
/// transformers template ("{Role}: {content}<|eot_id|>" per message + the
/// "Assistant: " generation prompt); Concat stays the id-passthrough join.
#[test]
fn chat_template_render() {
    use tritium_serve::ChatTemplate;
    let msgs = [
        ("system", "Be terse."),
        ("user", " What is 2+2? "),
        ("assistant", "4"),
        ("user", "And 3+3?"),
    ];
    let rendered = ChatTemplate::RoleEot.render(msgs.iter().map(|&(r, c)| (r, c)));
    assert_eq!(
        rendered,
        "System: Be terse.<|eot_id|>User: What is 2+2?<|eot_id|>\
         Assistant: 4<|eot_id|>User: And 3+3?<|eot_id|>Assistant: "
    );
    let concat = ChatTemplate::Concat.render(msgs.iter().map(|&(r, c)| (r, c)));
    assert_eq!(concat, "Be terse.\n What is 2+2? \n4\nAnd 3+3?");
}

/// /metrics: Prometheus text exposition — counters move with traffic, the
/// queue gauge and worker liveness render, and the endpoint sits behind the
/// same auth as everything else (uniform surface).
#[tokio::test]
async fn metrics_exposition() {
    let (router, _d) = mock_router(vec![10, 11, 12], FinishReason::Stop);
    // Two requests -> 2 accepted, 6 tokens.
    for _ in 0..2 {
        let (status, _) = send(
            &router,
            chat(json!({"model":"tritium","messages":[{"role":"user","content":"1"}]})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
    }
    let req = Request::get("/metrics").body(Body::empty()).unwrap();
    let (status, body) = send(&router, req).await;
    assert_eq!(status, StatusCode::OK);
    let text = String::from_utf8(body).unwrap();
    assert_bounded_metric_exposition(&text);
    assert!(
        text.contains("# TYPE tritium_admission_outcomes_total counter"),
        "{text}"
    );
    // Metrics body is rendered before middleware records its own completion;
    // two chat requests are visible while labels stay fixed and identity-free.
    assert!(
        text.contains("tritium_admission_outcomes_total{outcome=\"accepted\"} 2\n"),
        "{text}"
    );
    for outcome in [
        "unauthenticated",
        "rate_limited",
        "invalid_request",
        "unavailable",
        "server_error",
    ] {
        assert!(
            text.contains(&format!(
                "tritium_admission_outcomes_total{{outcome=\"{outcome}\"}} 0\n"
            )),
            "{text}"
        );
    }
    assert!(text.contains("tritium_chat_requests_total 2\n"), "{text}");
    assert!(text.contains("tritium_tokens_out_total 6\n"), "{text}");
    assert!(text.contains("tritium_tokens_in_total 2\n"), "{text}");
    assert!(
        text.contains("tritium_queue_rejections_total 0\n"),
        "{text}"
    );
    assert!(text.contains("tritium_rate_rejections_total 0\n"), "{text}");
    assert!(text.contains("tritium_stream_timeouts_total 0\n"), "{text}");
    assert!(
        text.contains("tritium_stream_disconnects_total 0\n"),
        "{text}"
    );
    assert!(
        text.contains("# TYPE tritium_artifact_loaded_bytes gauge\n")
            && text.contains("tritium_artifact_loaded_bytes 0\n"),
        "{text}"
    );
    assert!(
        text.contains("# TYPE tritium_artifact_resident_bytes gauge\n")
            && text.contains("tritium_artifact_resident_bytes 0\n"),
        "{text}"
    );
    assert!(
        text.contains("# TYPE tritium_kv_pool_capacity_tokens gauge\n")
            && text.contains("tritium_kv_pool_capacity_tokens 0\n")
            && text.contains("# TYPE tritium_kv_pool_free_tokens gauge\n")
            && text.contains("tritium_kv_pool_free_tokens 0\n")
            && text.contains("# TYPE tritium_kv_pool_reservations_total counter\n")
            && text.contains("tritium_kv_pool_reservations_total 0\n")
            && text.contains("# TYPE tritium_kv_pool_releases_total counter\n")
            && text.contains("tritium_kv_pool_releases_total 0\n")
            && text.contains("# TYPE tritium_kv_pool_release_failures_total counter\n")
            && text.contains("tritium_kv_pool_release_failures_total 0\n"),
        "{text}"
    );
    assert!(
        text.contains("# TYPE tritium_request_duration_seconds histogram"),
        "{text}"
    );
    assert!(
        text.contains("tritium_request_duration_seconds_bucket{le=\"+Inf\"} "),
        "{text}"
    );
    assert!(
        text.contains("tritium_request_duration_seconds_count "),
        "{text}"
    );
    assert!(
        text.contains("# TYPE tritium_generation_duration_seconds histogram"),
        "{text}"
    );
    assert!(
        text.contains("tritium_generation_duration_seconds_count 2\n"),
        "{text}"
    );
    assert!(
        text.contains("# TYPE tritium_time_to_first_token_seconds histogram"),
        "{text}"
    );
    assert!(
        text.contains("tritium_time_to_first_token_seconds_count 2\n"),
        "{text}"
    );
    assert!(
        text.contains("# TYPE tritium_queue_wait_seconds histogram"),
        "{text}"
    );
    assert!(
        text.contains("tritium_queue_wait_seconds_count 2\n"),
        "{text}"
    );
    assert!(
        text.contains("# TYPE tritium_prefill_duration_seconds histogram"),
        "{text}"
    );
    assert!(
        text.contains("tritium_prefill_duration_seconds_count 2\n"),
        "{text}"
    );
    assert!(
        text.contains("# TYPE tritium_decode_duration_seconds histogram"),
        "{text}"
    );
    assert!(
        text.contains("tritium_decode_duration_seconds_count 2\n"),
        "{text}"
    );
    assert!(
        text.contains("# TYPE tritium_decode_tokens_total counter\n")
            && text.contains("# TYPE tritium_decode_token_duration_seconds_sum counter\n")
            && text.contains("# TYPE tritium_decode_token_duration_seconds_count counter\n"),
        "{text}"
    );
    // The scrape itself is inside middleware, so one request is in flight.
    assert!(text.contains("tritium_requests_inflight 1\n"), "{text}");
    assert!(text.contains("tritium_generations_active 0\n"), "{text}");
    assert!(text.contains("tritium_worker_alive 1\n"), "{text}");
    assert!(text.contains("tritium_backend_faults_total 0\n"), "{text}");
    assert!(text.contains("tritium_backend_faulted 0\n"), "{text}");
    assert!(
        text.contains("tritium_worker_phase{phase=\"idle\"} 1\n"),
        "{text}"
    );
    assert!(
        text.contains("tritium_worker_phase{phase=\"prefill\"} 0\n"),
        "{text}"
    );
    assert!(
        text.contains("tritium_worker_phase{phase=\"decode\"} 0\n"),
        "{text}"
    );
    assert!(text.contains("# TYPE tritium_queue_depth gauge"), "{text}");

    // Auth uniformity: with a token configured, /metrics 401s like the rest.
    let (router, _d) = router_with(MockGenerator::new(vec![1]), {
        let mut c = ServeConfig::default();
        c.auth_token = Some("sekrit".into());
        c
    });
    let req = Request::get("/metrics").body(Body::empty()).unwrap();
    let (status, _) = send(&router, req).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

/// stream_options.include_usage: a final pre-[DONE] chunk with empty choices
/// and usage matching the non-streaming accounting; absent when not asked.
#[tokio::test]
async fn stream_usage_chunk() {
    let (router, _) = mock_router(vec![10, 11, 12], FinishReason::Stop);
    let (_, body) = send(
        &router,
        chat(json!({"model":"tritium","stream":true,
                    "stream_options":{"include_usage":true},
                    "messages":[{"role":"user","content":"1 2"}]})),
    )
    .await;
    let events = parse_sse(&body);
    let chunks = sse_chunks(&events);
    let last = chunks.last().unwrap();
    assert!(last["choices"].as_array().unwrap().is_empty(), "{last}");
    assert_eq!(last["usage"]["prompt_tokens"], 2);
    assert_eq!(last["usage"]["completion_tokens"], 3);
    assert_eq!(last["usage"]["total_tokens"], 5);
    // Every earlier chunk omits usage entirely.
    assert!(
        chunks[..chunks.len() - 1]
            .iter()
            .all(|c| c["usage"].is_null())
    );

    // Without stream_options: no usage chunk, terminal chunk is last.
    let (router, _) = mock_router(vec![10, 11, 12], FinishReason::Stop);
    let (_, body) = send(
        &router,
        chat(json!({"model":"tritium","stream":true,"messages":[{"role":"user","content":"1"}]})),
    )
    .await;
    let chunks = sse_chunks(&parse_sse(&body));
    assert!(chunks.iter().all(|c| c["usage"].is_null()));
    assert!(!chunks.last().unwrap()["choices"][0]["finish_reason"].is_null());
}

/// logprobs: OpenAI shape on both paths — sampled token's record per
/// completion token with top-k alternatives; absent when not requested;
/// top_logprobs without logprobs is a 400.
#[tokio::test]
async fn logprobs_shapes() {
    // Non-stream: 3 tokens, k=2 alternatives each (mock synthesizes -0.1 /
    // -1.0 / -2.0).
    let (router, _) = mock_router(vec![10, 11, 12], FinishReason::Stop);
    let (status, body) = send(
        &router,
        chat(json!({"model":"tritium","logprobs":true,"top_logprobs":2,
                    "messages":[{"role":"user","content":"1"}]})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let v: Value = serde_json::from_slice(&body).unwrap();
    let content = v["choices"][0]["logprobs"]["content"].as_array().unwrap();
    assert_eq!(content.len(), 3);
    assert_eq!(content[0]["token"], "10");
    assert!((content[0]["logprob"].as_f64().unwrap() + 0.1).abs() < 1e-6);
    assert_eq!(content[0]["top_logprobs"].as_array().unwrap().len(), 2);
    assert_eq!(content[0]["bytes"], json!([49, 48])); // b"10"

    // Stream: each content chunk carries its token's record.
    let (router, _) = mock_router(vec![10, 11], FinishReason::Stop);
    let (_, body) = send(
        &router,
        chat(
            json!({"model":"tritium","stream":true,"logprobs":true,"top_logprobs":1,
                    "messages":[{"role":"user","content":"1"}]}),
        ),
    )
    .await;
    let chunks = sse_chunks(&parse_sse(&body));
    let with_lp: Vec<_> = chunks
        .iter()
        .filter(|c| !c["choices"][0]["logprobs"].is_null())
        .collect();
    assert_eq!(with_lp.len(), 2, "one logprobs record per content chunk");
    assert_eq!(
        with_lp[0]["choices"][0]["logprobs"]["content"][0]["token"],
        "10"
    );

    // Not requested -> absent entirely.
    let (router, _) = mock_router(vec![10], FinishReason::Stop);
    let (_, body) = send(
        &router,
        chat(json!({"model":"tritium","messages":[{"role":"user","content":"1"}]})),
    )
    .await;
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert!(v["choices"][0]["logprobs"].is_null());

    // top_logprobs without logprobs -> 400.
    let (router, _) = mock_router(vec![10], FinishReason::Stop);
    let (status, _) = send(
        &router,
        chat(
            json!({"model":"tritium","top_logprobs":3,"messages":[{"role":"user","content":"1"}]}),
        ),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

/// Review finding: streamed logprob rows must never be dropped — with a stop
/// string active (StopMatcher holds text back) the row count must still
/// equal the non-streaming path's for the same generation.
#[tokio::test]
async fn stream_logprobs_survive_stop_holdback() {
    let req = json!({"model":"tritium","logprobs":true,"top_logprobs":1,
                     "stop":"11","messages":[{"role":"user","content":"1"}]});
    // Non-stream reference: rows for tokens up to the stop hit.
    let (router, _) = mock_router(vec![10, 11, 12], FinishReason::Stop);
    let (_, body) = send(&router, chat(req.clone())).await;
    let v: Value = serde_json::from_slice(&body).unwrap();
    let want_rows = v["choices"][0]["logprobs"]["content"]
        .as_array()
        .unwrap()
        .len();

    // Stream: sum rows across all chunks (incl. any empty-content carrier).
    let mut sreq = req;
    sreq["stream"] = json!(true);
    let (router, _) = mock_router(vec![10, 11, 12], FinishReason::Stop);
    let (_, body) = send(&router, chat(sreq)).await;
    let got_rows: usize = sse_chunks(&parse_sse(&body))
        .iter()
        .filter_map(|c| c["choices"][0]["logprobs"]["content"].as_array())
        .map(Vec::len)
        .sum();
    assert_eq!(
        got_rows, want_rows,
        "streamed logprob rows must match non-streamed for the same request"
    );
    assert!(
        want_rows >= 2,
        "sanity: stop at second token yields >= 2 rows"
    );
}

// ---- Engine contract v1 (ADR 0200 §4): sampling, tolerance, content, /health ----

/// Records each dispatched request, then replays a script (or, with
/// `logits`, samples from fixed logits with the request's own sampler).
struct Capture {
    seen: Arc<std::sync::Mutex<Vec<GenRequest>>>,
    logits: Option<Vec<f32>>,
    inner: MockGenerator,
}

impl Generator for Capture {
    fn generate(
        &mut self,
        req: &GenRequest,
        on_step: &mut dyn FnMut(Step) -> bool,
    ) -> Result<(), GenError> {
        self.seen.lock().unwrap().push(req.clone());
        let Some(logits) = &self.logits else {
            return self.inner.generate(req, on_step);
        };
        for index in 0..req.max_new {
            let token = req.sampling.sample(logits, index as u64).unwrap();
            let last = index + 1 == req.max_new;
            let step = Step {
                token,
                finished: last,
                finish_reason: last.then_some(FinishReason::Length),
                logprobs: None,
            };
            if !on_step(step) {
                break;
            }
        }
        Ok(())
    }
    fn n_ctx(&self) -> usize {
        self.inner.n_ctx()
    }
    fn vocab(&self) -> usize {
        self.inner.vocab()
    }
}

type Seen = Arc<std::sync::Mutex<Vec<GenRequest>>>;

fn capture_router(logits: Option<Vec<f32>>) -> (Router, Seen) {
    let seen = Seen::default();
    let (router, _) = build_router(
        Box::new(Capture {
            seen: seen.clone(),
            logits,
            inner: MockGenerator::new(vec![10, 11]),
        }),
        shared_tok(),
        ServeConfig::default(),
    );
    (router, seen)
}

fn user(extra: Value) -> Value {
    let mut body =
        json!({"model":"tritium","messages":[{"role":"user","content":"1 2"}],"max_tokens":2});
    for (k, v) in extra.as_object().unwrap() {
        body[k] = v.clone();
    }
    body
}

async fn lowered(extra: Value) -> Sampling {
    let (router, seen) = capture_router(None);
    let (status, body) = send(&router, chat(user(extra.clone()))).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{extra}: {}",
        String::from_utf8_lossy(&body)
    );
    seen.lock().unwrap()[0].sampling
}

const DEFAULT_SEED: u64 = 0x7A1C_0DE5;

#[tokio::test]
async fn sampling_lowering_follows_contract_v1() {
    let chain = |temp, top_k, top_p, min_p, seed| Sampling::Chain {
        temp,
        top_k,
        top_p,
        min_p,
        seed,
    };
    // Temperature alone samples (it used to be greedy without top_p).
    assert_eq!(
        lowered(json!({"temperature":0.7})).await,
        chain(0.7, 0, 1.0, 0.0, DEFAULT_SEED)
    );
    // The wire default temperature is 1, so an empty request samples.
    assert_eq!(
        lowered(json!({})).await,
        chain(1.0, 0, 1.0, 0.0, DEFAULT_SEED)
    );
    assert_eq!(
        lowered(json!({"temperature":0.7,"top_p":0.9})).await,
        chain(0.7, 0, 0.9, 0.0, DEFAULT_SEED)
    );
    assert_eq!(
        lowered(json!({"temperature":0.5,"top_k":40})).await,
        chain(0.5, 40, 1.0, 0.0, DEFAULT_SEED)
    );
    // top_k <= 0 disables it, as in llama.cpp.
    assert_eq!(
        lowered(json!({"temperature":0.5,"top_k":-1})).await,
        chain(0.5, 0, 1.0, 0.0, DEFAULT_SEED)
    );
    assert_eq!(
        lowered(json!({"temperature":0.6,"min_p":0.05,"seed":7})).await,
        chain(0.6, 0, 1.0, 0.05, 7)
    );
    assert_eq!(
        lowered(json!({"temperature":0.6,"top_k":20,"top_p":0.8,"min_p":0.1,"seed":9})).await,
        chain(0.6, 20, 0.8, 0.1, 9)
    );
    // Temperature 0 is greedy whatever else is set.
    assert_eq!(
        lowered(json!({"temperature":0,"top_k":5,"top_p":0.5,"min_p":0.2,"seed":3})).await,
        Sampling::Greedy
    );
    for (field, value) in [
        ("min_p", json!(1.5)),
        ("min_p", json!(-0.1)),
        ("top_p", json!(0)),
    ] {
        let (router, seen) = capture_router(None);
        let (status, body) = send(
            &router,
            chat(user(json!({field: value, "temperature":0.7}))),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{field}={value}");
        let error: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(error["error"]["param"], field);
        assert!(seen.lock().unwrap().is_empty());
    }
}

/// Fixed logits with a clear argmax (token 3) and real mass elsewhere.
fn test_logits() -> Vec<f32> {
    vec![
        0.1,
        1.0,
        1.5,
        2.0,
        1.9,
        0.3,
        -1.0,
        1.2,
        f32::NEG_INFINITY,
        0.8,
    ]
}

async fn sampled_content(extra: Value) -> String {
    let (router, _) = capture_router(Some(test_logits()));
    let mut body = user(extra);
    body["max_tokens"] = json!(32);
    let (status, bytes) = send(&router, chat(body)).await;
    assert_eq!(status, StatusCode::OK);
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    v["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_owned()
}

#[tokio::test]
async fn greedy_output_is_unchanged_and_seeded_sampling_reproduces() {
    // Greedy: every token is tritium_nn's argmax, whatever the other samplers say.
    let argmax = tritium_nn::sample_greedy(&test_logits()).unwrap();
    let want = vec![argmax.to_string(); 32].join(" ");
    for extra in [
        json!({"temperature":0}),
        json!({"temperature":0,"top_p":0.5,"top_k":3,"min_p":0.3,"seed":11}),
    ] {
        assert_eq!(sampled_content(extra).await, want);
    }
    // top_k 1 keeps only the argmax, so sampling degenerates to greedy.
    assert_eq!(
        sampled_content(json!({"temperature":1.3,"top_k":1})).await,
        want
    );
    // A fixed seed reproduces; different seeds diverge on this distribution.
    let a = sampled_content(json!({"temperature":1.0,"seed":1})).await;
    assert_eq!(
        a,
        sampled_content(json!({"temperature":1.0,"seed":1})).await
    );
    assert_ne!(a, want, "temperature 1 must sample, not argmax");
    assert_ne!(
        a,
        sampled_content(json!({"temperature":1.0,"seed":2})).await
    );
}

#[test]
fn sampler_chain_truncates_in_llama_cpp_order() {
    let logits = test_logits();
    let ids = |v: Option<(Vec<u32>, Vec<f32>)>| v.unwrap().0;
    // Nothing set: every finite token, by descending logit.
    assert_eq!(
        ids(truncated_chain(&logits, 1.0, 0, 1.0, 0.0)),
        vec![3, 4, 2, 7, 1, 9, 5, 0, 6]
    );
    assert_eq!(
        ids(truncated_chain(&logits, 1.0, 3, 1.0, 0.0)),
        vec![3, 4, 2]
    );
    // min_p 0.5 keeps p >= p_max / 2: logit >= 2 - ln 2 ~= 1.307.
    assert_eq!(
        ids(truncated_chain(&logits, 1.0, 0, 1.0, 0.5)),
        vec![3, 4, 2]
    );
    // top_p runs on the top_k survivors, renormalized.
    let (kept, probs) = truncated_chain(&logits, 1.0, 2, 0.5, 0.0).unwrap();
    assert_eq!(kept, vec![3]);
    assert_eq!(probs, vec![1.0]);
    // Truncation ignores temperature; temperature only reshapes survivors.
    for temp in [0.2, 1.0, 1.9] {
        assert_eq!(ids(truncated_chain(&logits, temp, 4, 0.9, 0.0)).len(), {
            ids(truncated_chain(&logits, 1.0, 4, 0.9, 0.0)).len()
        });
    }
    let (_, cold) = truncated_chain(&logits, 0.2, 3, 1.0, 0.0).unwrap();
    let (_, hot) = truncated_chain(&logits, 1.9, 3, 1.0, 0.0).unwrap();
    assert!(cold[0] > hot[0]);
    assert!((cold.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    // Temperature <= 0 is the argmax; at least one token always survives.
    assert_eq!(ids(truncated_chain(&logits, 0.0, 0, 1.0, 0.0)), vec![3]);
    assert_eq!(ids(truncated_chain(&logits, 1.0, 0, 1e-9, 1.0)), vec![3]);
    assert!(truncated_chain(&[], 1.0, 0, 1.0, 0.0).is_none());
}

/// The body LAMU's `turn::upstream::payload` builds for a streamed turn to
/// a local engine with a sampling profile (lamu-api, origin/yellow), with
/// numeric text for the passthrough tokenizer. LAMU omits unset samplers,
/// never sends nulls itself, and may forward a client's empty `tools` and
/// null `response_format`.
fn lamu_request() -> Value {
    json!({
        "messages": [
            {"role": "system", "content": "7"},
            {"role": "user", "content": "1"},
            {"role": "assistant", "content": "2"},
            {"role": "user", "content": [
                {"type": "text", "text": "5 "},
                {"type": "text", "text": "1 2"}
            ]}
        ],
        "max_tokens": 4,
        "temperature": 0.7,
        "stream": true,
        "top_k": 20,
        "top_p": 0.8,
        "min_p": 0.0,
        "repeat_penalty": 1.0,
        "tools": [],
        "tool_choice": "auto",
        "response_format": null,
        "cache_prompt": true,
        "model": "tritium",
        "stream_options": {"include_usage": true}
    })
}

#[tokio::test]
async fn realistic_lamu_request_is_served() {
    let (router, seen) = capture_router(None);
    let (status, body) = send(&router, chat(lamu_request())).await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    let chunks = sse_chunks(&parse_sse(&body));
    assert!(chunks.last().unwrap()["usage"].is_object());
    let req = seen.lock().unwrap()[0].clone();
    assert_eq!(
        req.sampling,
        Sampling::Chain {
            temp: 0.7,
            top_k: 20,
            top_p: 0.8,
            min_p: 0.0,
            seed: DEFAULT_SEED
        }
    );
}

#[tokio::test]
async fn request_tolerance_ignores_neutral_and_refuses_unsupported_fields() {
    // Ignored: no effect on what is dispatched.
    let (router, seen) = capture_router(None);
    let base = user(json!({"temperature":0}));
    assert_eq!(send(&router, chat(base.clone())).await.0, StatusCode::OK);
    for extra in [
        json!({"user":"u","metadata":{"k":"v"},"store":false,"cache_prompt":true}),
        json!({"service_tier":"auto","prompt_cache_key":"p","safety_identifier":"s","prediction":{"type":"content","content":"x"}}),
        json!({"parallel_tool_calls":true,"stream":true,"stream_options":{"include_usage":false,"include_obfuscation":true}}),
        json!({"n":1,"presence_penalty":0,"frequency_penalty":0.0,"repeat_penalty":1,"logit_bias":{}}),
        json!({"response_format":{"type":"text"},"tools":[],"tool_choice":"none","functions":[],"function_call":"auto"}),
        json!({"modalities":["text"],"audio":null,"reasoning_effort":null,"verbosity":null,"web_search_options":null}),
        json!({"tools":null,"tool_choice":null,"response_format":null,"logit_bias":null,"n":null}),
        json!({"max_completion_tokens":2}),
        json!({"mirostat":2,"typical_p":0.5,"some_vendor_field":{"x":1}}),
    ] {
        let mut body = base.clone();
        for (k, v) in extra.as_object().unwrap() {
            body[k] = v.clone();
        }
        let (status, bytes) = send(&router, chat(body)).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{extra}: {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    {
        let seen = seen.lock().unwrap();
        for req in seen.iter() {
            assert_eq!(req.prompt_tokens, seen[0].prompt_tokens);
            assert_eq!(req.max_new, seen[0].max_new);
            assert_eq!(req.sampling, Sampling::Greedy);
            assert_eq!(req.logprobs, None);
        }
    }
    // Refused: 400 invalid_request_error naming the field, never dispatched.
    let before = seen.lock().unwrap().len();
    for (field, extra) in [
        ("n", json!({"n":2})),
        ("presence_penalty", json!({"presence_penalty":0.5})),
        ("frequency_penalty", json!({"frequency_penalty":-0.1})),
        ("repeat_penalty", json!({"repeat_penalty":1.1})),
        ("logit_bias", json!({"logit_bias":{"50256":-100}})),
        (
            "response_format",
            json!({"response_format":{"type":"json_object"}}),
        ),
        (
            "response_format",
            json!({"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{}}}}),
        ),
        (
            "tools",
            json!({"tools":[{"type":"function","function":{"name":"f","parameters":{}}}]}),
        ),
        ("tool_choice", json!({"tool_choice":"required"})),
        (
            "tool_choice",
            json!({"tool_choice":{"type":"function","function":{"name":"f"}}}),
        ),
        ("functions", json!({"functions":[{"name":"f"}]})),
        ("function_call", json!({"function_call":{"name":"f"}})),
        ("modalities", json!({"modalities":["text","audio"]})),
        ("audio", json!({"audio":{"voice":"alloy","format":"wav"}})),
        ("reasoning_effort", json!({"reasoning_effort":"high"})),
        ("verbosity", json!({"verbosity":"low"})),
        ("web_search_options", json!({"web_search_options":{}})),
        ("max_completion_tokens", json!({"max_completion_tokens":3})),
        (
            "max_completion_tokens",
            json!({"max_tokens":null,"max_completion_tokens":0}),
        ),
    ] {
        let mut body = base.clone();
        for (k, v) in extra.as_object().unwrap() {
            body[k] = v.clone();
        }
        let (status, bytes) = send(&router, chat(body)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{extra}");
        let error: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(error["error"]["type"], "invalid_request_error", "{extra}");
        assert_eq!(error["error"]["param"], field, "{extra}");
        assert!(
            error["error"]["message"].as_str().unwrap().contains(field),
            "{extra}: {error}"
        );
    }
    assert_eq!(seen.lock().unwrap().len(), before);
}

#[tokio::test]
async fn content_may_be_text_parts_and_other_parts_are_refused() {
    let (router, seen) = capture_router(None);
    let string = json!({"model":"tritium","temperature":0,"max_tokens":1,
        "messages":[{"role":"user","content":"1 2 3"}]});
    let parts = json!({"model":"tritium","temperature":0,"max_tokens":1,
    "messages":[{"role":"user","content":[
        {"type":"text","text":"1 "},{"type":"text","text":"2 3","cache_control":{"type":"ephemeral"}}
    ]}]});
    assert_eq!(send(&router, chat(string)).await.0, StatusCode::OK);
    assert_eq!(send(&router, chat(parts)).await.0, StatusCode::OK);
    {
        let seen = seen.lock().unwrap();
        assert_eq!(seen[0].prompt_tokens, seen[1].prompt_tokens);
    }
    for (part, needle) in [
        (
            json!({"type":"image_url","image_url":{"url":"data:image/png;base64,AA"}}),
            "\"image_url\"",
        ),
        (
            json!({"type":"input_audio","input_audio":{"data":"AA","format":"wav"}}),
            "\"input_audio\"",
        ),
        (json!({"type":"text"}), "text"),
    ] {
        let body = json!({"model":"tritium","messages":[{"role":"user","content":[
            {"type":"text","text":"1"}, part
        ]}]});
        let (status, bytes) = send(&router, chat(body)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let error: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(error["error"]["type"], "invalid_request_error");
        assert_eq!(error["error"]["param"], "messages");
        assert!(
            error["error"]["message"].as_str().unwrap().contains(needle),
            "{error}"
        );
    }
    assert_eq!(seen.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn health_is_an_alias_of_healthz() {
    let (router, draining) = mock_router(vec![1], FinishReason::Stop);
    for drain in [false, true] {
        draining.store(drain, Ordering::SeqCst);
        let get = |path| Request::get(path).body(Body::empty()).unwrap();
        let (s1, b1) = send(&router, get("/healthz")).await;
        let (s2, b2) = send(&router, get("/health")).await;
        assert_eq!(s1, s2);
        assert_eq!(
            serde_json::from_slice::<Value>(&b1).unwrap(),
            serde_json::from_slice::<Value>(&b2).unwrap()
        );
        assert_eq!(s2, StatusCode::OK);
    }
}

/// The `| `field` | class | rule |` rows of the engine contract between the
/// `start` heading and the next heading.
fn documented_fields(start: &str) -> Vec<(String, String)> {
    let doc = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/serving/engine-contract.md"),
    )
    .unwrap();
    let section = doc
        .split(&format!("\n{start}\n"))
        .nth(1)
        .unwrap_or_else(|| panic!("{start} section"));
    section
        .lines()
        .take_while(|line| !line.starts_with('#'))
        .filter_map(|line| {
            let cells: Vec<&str> = line.split('|').map(str::trim).collect();
            let field = cells.get(1)?.strip_prefix('`')?.strip_suffix('`')?;
            Some((field.to_owned(), (*cells.get(2)?).to_owned()))
        })
        .collect()
}

fn coded(table: &[(&str, FieldClass, &str)]) -> Vec<(String, String)> {
    table
        .iter()
        .map(|(f, class, _)| ((*f).to_owned(), class.as_str().to_owned()))
        .collect()
}

/// The table in `docs/serving/engine-contract.md` is `REQUEST_FIELDS`.
#[test]
fn documented_field_table_matches_code() {
    assert_eq!(
        documented_fields("## HTTP requests (v1)"),
        coded(REQUEST_FIELDS)
    );
}

/// The greedy-only table in the engine contract is `GREEDY_ONLY_FIELDS`, and
/// it only reclassifies fields the shared table knows.
#[test]
fn documented_greedy_only_table_matches_code() {
    assert_eq!(
        documented_fields("### Greedy-only route (Qwen4)"),
        coded(GREEDY_ONLY_FIELDS)
    );
    for (field, class, _) in GREEDY_ONLY_FIELDS {
        let shared = REQUEST_FIELDS.iter().find(|(f, _, _)| f == field);
        assert!(
            shared.is_some_and(|(_, c, _)| c != class),
            "{field}: not a reclassified shared field"
        );
    }
}

// ---- The Qwen4 route (ADR 0200 §4): greedy only, the shared tolerance table ----

/// A source-template tokenizer over the passthrough ids: it renders a chat as
/// its contents joined by spaces and records the `enable_thinking` input.
struct RenderingTokenizer {
    thinking: Arc<std::sync::Mutex<Vec<Option<bool>>>>,
    inner: IdPassthroughTokenizer,
}

impl Tokenizer for RenderingTokenizer {
    fn render_chat_prompt(
        &self,
        messages: &[(&str, &str)],
        _: usize,
    ) -> Result<Option<String>, tritium_nn::NnError> {
        Ok(Some(
            messages
                .iter()
                .map(|(_, content)| content.trim())
                .collect::<Vec<_>>()
                .join(" "),
        ))
    }
    fn render_chat_prompt_with_options(
        &self,
        messages: &[(&str, &str)],
        options: tritium_nn::ChatRenderOptions,
        max_output_bytes: usize,
    ) -> Result<Option<String>, tritium_nn::NnError> {
        self.thinking
            .lock()
            .unwrap()
            .push(options.enable_thinking());
        self.render_chat_prompt(messages, max_output_bytes)
    }
    fn encode(&self, text: &str) -> Result<Vec<u32>, tritium_nn::NnError> {
        self.inner.encode(text)
    }
    fn decode(&self, tokens: &[u32]) -> Result<String, tritium_nn::NnError> {
        self.inner.decode(tokens)
    }
    fn bos(&self) -> u32 {
        self.inner.bos()
    }
    fn eos(&self) -> u32 {
        self.inner.eos()
    }
}

/// The resident Qwen4 generator's request contract without a GPU: it fails
/// anything but greedy decoding without logprobs, as `Qwen4Resident` does.
struct GreedyOnly {
    seen: Seen,
    inner: MockGenerator,
}

impl Generator for GreedyOnly {
    fn generate(
        &mut self,
        req: &GenRequest,
        on_step: &mut dyn FnMut(Step) -> bool,
    ) -> Result<(), GenError> {
        self.seen.lock().unwrap().push(req.clone());
        if req.sampling != Sampling::Greedy || req.logprobs.is_some() {
            return Err(GenError::Backend(
                "Qwen4 requires greedy decoding without logprobs".into(),
            ));
        }
        self.inner.generate(req, on_step)
    }
    fn n_ctx(&self) -> usize {
        2048
    }
    fn vocab(&self) -> usize {
        self.inner.vocab()
    }
}

type Thinking = Arc<std::sync::Mutex<Vec<Option<bool>>>>;

/// The route `tritium-serve --source <qwen4>` and `tritium serve` build.
fn qwen4_router() -> (Router, Seen, Thinking) {
    let seen = Seen::default();
    let thinking = Thinking::default();
    let mut cfg = ServeConfig::default();
    cfg.qwen4_greedy = true;
    let (router, _) = build_router(
        Box::new(GreedyOnly {
            seen: seen.clone(),
            inner: MockGenerator::new(vec![10, 11, 12, 13]),
        }),
        Arc::new(RenderingTokenizer {
            thinking: thinking.clone(),
            inner: IdPassthroughTokenizer::default(),
        }),
        cfg,
    );
    (router, seen, thinking)
}

#[tokio::test]
async fn qwen4_route_rejects_an_oversized_body_before_parsing() {
    let (router, seen, _thinking) = qwen4_router();
    let big = "9 ".repeat(2 * 1024 * 1024); // > the router's 2 MiB body limit
    let req = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(format!(
            r#"{{"model":"tritium","messages":[{{"role":"user","content":"{big}"}}]}}"#
        )))
        .unwrap();
    let (status, body) = send(&router, req).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    let error: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert_eq!(
        error["error"]["message"],
        "request body exceeds configured byte limit"
    );
    assert!(
        seen.lock().unwrap().is_empty(),
        "nothing reached the generator"
    );
}

#[tokio::test]
async fn qwen4_route_serves_a_realistic_lamu_request_greedily() {
    let (router, seen, thinking) = qwen4_router();
    // LAMU omits unset samplers: a profile without `temperature`, and one
    // with an explicit 0, are both greedy here (the route's default).
    let mut omitted = lamu_request();
    omitted.as_object_mut().unwrap().remove("temperature");
    let mut zero = lamu_request();
    zero["temperature"] = json!(0);
    for body in [omitted, zero] {
        let (status, bytes) = send(&router, chat(body)).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{}",
            String::from_utf8_lossy(&bytes)
        );
        let chunks = sse_chunks(&parse_sse(&bytes));
        assert!(chunks.last().unwrap()["usage"].is_object());
        let text: String = chunks
            .iter()
            .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
            .collect();
        assert_eq!(text, "10 11 12 13");
    }
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 2);
    for req in seen.iter() {
        // Content parts concatenate; top_k/top_p/min_p shape nothing at greedy.
        assert_eq!(req.prompt_tokens, vec![7, 1, 2, 5, 1, 2]);
        assert_eq!(req.max_new, 4);
        assert_eq!(req.sampling, Sampling::Greedy);
        assert_eq!(req.logprobs, None);
    }
    // Source thinking defaults off on this route.
    assert_eq!(*thinking.lock().unwrap(), vec![Some(false), Some(false)]);
}

#[tokio::test]
async fn qwen4_route_refuses_sampling_naming_the_field() {
    let (router, seen, _) = qwen4_router();
    // LAMU's request with its sampling profile (temperature 0.7) asks for
    // sampling, which this route does not implement.
    let (status, bytes) = send(&router, chat(lamu_request())).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let error: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert_eq!(error["error"]["param"], "temperature");
    let message = error["error"]["message"].as_str().unwrap();
    assert!(message.contains("temperature 0.7"), "{message}");
    assert!(message.contains("greedily"), "{message}");
    let base = user(json!({}));
    for (field, extra) in [
        ("temperature", json!({"temperature":1})),
        ("temperature", json!({"temperature":2,"top_p":0.9,"seed":1})),
        ("logprobs", json!({"logprobs":true})),
        ("logprobs", json!({"logprobs":true,"top_logprobs":2})),
        ("top_logprobs", json!({"top_logprobs":0})),
        // The shared table's refusals hold on this route too.
        ("repeat_penalty", json!({"repeat_penalty":1.1})),
        (
            "response_format",
            json!({"response_format":{"type":"json_object"}}),
        ),
        (
            "tools",
            json!({"tools":[{"type":"function","function":{"name":"f","parameters":{}}}]}),
        ),
        ("tool_choice", json!({"tool_choice":"required"})),
        ("n", json!({"n":2})),
    ] {
        let mut body = base.clone();
        for (k, v) in extra.as_object().unwrap() {
            body[k] = v.clone();
        }
        let (status, bytes) = send(&router, chat(body)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{extra}");
        let error: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(error["error"]["type"], "invalid_request_error", "{extra}");
        assert_eq!(error["error"]["param"], field, "{extra}");
        assert!(
            error["error"]["message"].as_str().unwrap().contains(field),
            "{extra}: {error}"
        );
    }
    // Refused requests never reach the generator.
    assert!(seen.lock().unwrap().is_empty());
}

#[tokio::test]
async fn qwen4_route_tolerates_the_full_openai_shape() {
    let (router, seen, thinking) = qwen4_router();
    for extra in [
        json!({}),
        json!({"temperature":0,"top_p":0.5,"top_k":3,"min_p":0.2,"seed":11}),
        json!({"top_p":0.9}),
        json!({"user":"u","metadata":{"k":"v"},"store":false,"cache_prompt":true}),
        json!({"n":1,"presence_penalty":0,"frequency_penalty":0,"repeat_penalty":1,"logit_bias":{}}),
        json!({"response_format":{"type":"text"},"tools":[],"tool_choice":"auto","parallel_tool_calls":false}),
        json!({"tools":null,"response_format":null,"logprobs":false,"top_logprobs":null}),
        json!({"max_completion_tokens":2,"stream_options":null}),
        json!({"mirostat":2,"typical_p":0.5,"some_vendor_field":{"x":1}}),
        json!({"chat_template_kwargs":{"enable_thinking":true}}),
    ] {
        let mut body = user(json!({}));
        for (k, v) in extra.as_object().unwrap() {
            body[k] = v.clone();
        }
        let (status, bytes) = send(&router, chat(body)).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{extra}: {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 10);
    for req in seen.iter() {
        assert_eq!(req.prompt_tokens, vec![1, 2]);
        assert_eq!(req.max_new, 2);
        assert_eq!(req.sampling, Sampling::Greedy);
        assert_eq!(req.logprobs, None);
    }
    // An explicit thinking control is the client's; otherwise it is off.
    let thinking = thinking.lock().unwrap();
    assert_eq!(thinking[..9], [Some(false); 9]);
    assert_eq!(thinking[9], Some(true));
}

#[tokio::test]
async fn qwen4_route_keeps_text_parts_and_refuses_other_parts() {
    let (router, seen, _) = qwen4_router();
    let parts = json!({"model":"tritium","max_tokens":1,"messages":[{"role":"user","content":[
        {"type":"text","text":"1 "},{"type":"text","text":"2"}
    ]}]});
    assert_eq!(send(&router, chat(parts)).await.0, StatusCode::OK);
    let image = json!({"model":"tritium","messages":[{"role":"user","content":[
        {"type":"image_url","image_url":{"url":"data:image/png;base64,AA"}}
    ]}]});
    let (status, bytes) = send(&router, chat(image)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let error: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(error["error"]["param"], "messages");
    assert_eq!(seen.lock().unwrap().len(), 1);
    assert_eq!(seen.lock().unwrap()[0].prompt_tokens, vec![1, 2]);
}
