//! # tritium-serve — OpenAI-compatible HTTP/SSE inference server.
//!
//! Serves Tritium ternary models over the OpenAI `/v1/chat/completions` wire
//! protocol (non-streaming + SSE), `/v1/models`, `/healthz`, and `/readyz`. Because it is
//! OpenAI-wire-faithful, it is **LAMU-compatible for free**: point a LAMU
//! `local-llm` OpenAI backend at `http://<host>:<port>/v1` with `model` set to
//! whatever `GET /v1/models` reports.
//!
//! ## Feature gating
//!
//! The [`Generator`] seam, the OpenAI DTOs, and the passthrough tokenizer are
//! **always compiled** and runtime-free (no async deps), so embedding
//! `tritium-ai` alone needs no HTTP runtime. The CLI enables the HTTP server —
//! `build_router`, the worker, and the SSE machinery — lives behind the
//! `serve` feature (mirroring tritium-cuda/wgpu's gate); the `tritium-serve`
//! binary has `required-features = ["serve"]`.
//!
//! ## Tokenizer
//!
//! Use a source-bound [`tritium_nn::Tokenizer`] for real text input.
//! [`IdPassthroughTokenizer`] accepts whitespace-separated integer IDs for tests.
#![deny(missing_docs)]

mod chat_template;
mod text_decoder;
pub use chat_template::ChatTemplate;
pub use text_decoder::TextDecoder;
pub mod dto;
pub mod generator;
pub mod identify;
#[cfg(feature = "qwen4")]
pub mod qwen4;
mod qwen_generator;
#[cfg(all(test, feature = "cuda"))]
mod test_support;
pub mod tokenizer_passthrough;

#[cfg(feature = "serve")]
mod admission;
#[cfg(feature = "cuda")]
mod batch;
mod portable_generator;
#[cfg(feature = "serve")]
mod router;
#[cfg(feature = "serve")]
mod sse;
#[cfg(feature = "serve")]
mod startup;
#[cfg(feature = "serve")]
mod worker;

pub use generator::{
    CancellationCapabilitiesV1, CancellationCheckpoint, FinishReason, GenError, GenRequest,
    Generator, MockGenerator, RunnerResourceAdmission, RunnerRuntimeInfo, Sampling, Step,
    TreeOpError, truncated_chain,
};
pub use portable_generator::RunnerGenerator;
pub use qwen_generator::{QwenGenerator, QwenNumerics};
pub use tokenizer_passthrough::IdPassthroughTokenizer;

#[cfg(feature = "serve")]
pub use admission::{AdmissionPolicy, MAX_BEARER_TOKENS, PrincipalRateLimit};
#[cfg(feature = "serve")]
pub use router::{
    RequestLimits, ServeConfig, build_admin_router, build_router, build_router_governed,
    build_router_production, build_router_provisional, build_router_with_limits,
};
#[cfg(feature = "cuda")]
pub use router::{
    build_router_batched, build_router_batched_governed, build_router_batched_with_draft,
    build_router_batched_with_limits,
};
#[cfg(feature = "serve")]
pub use startup::{
    AdmittedArtifactV1, AdmittedGeneratorV1, ProductionReadiness, QwenAdmitOptions, StartupError,
    StartupReceiptV1, admit_qwen36_salt_v3, admit_qwen36_salt_v3_provisional,
    admit_qwen36_salt_v3_with, admit_qwen36_salt_v3_with_draft, prepare_production_generator,
    prepare_provisional_generator,
};
