//! The `tritium-serve` binary: load a strict schema-v3 Qwen bundle, a converted
//! Hugging Face SALT directory, or an explicitly legacy GGUF model and serve
//! OpenAI HTTP/SSE. Explicit typed .trit candidates use the common portable loader.
//! `--source <path>` detects the format (`--identify`) and serves it as the
//! matching flag would; it is the only way to serve a Qwen4-35B-A3B checkpoint,
//! which a cuda build loads through `tritium_serve::qwen4` (ADR 0200 §3).
//!
//! Production usage: `tritium-serve --bundle <schema-v3-dir> --profile
//! compact-v1 [--backend cpu|cuda]`. `--converted <dir>` serves local
//! `tritium convert` output; `--model <path.gguf>` retains compatibility
//! serving but neither local path satisfies production readiness.
//! `--typed <load-json>` is an explicitly bounded, loopback-only candidate source,
//! not schema-v3 production admission or public-release authority.
//! `--qtea <load-json>` selects a separate explicit residual-bearing execution
//! profile, using the same common runner and source-bound chat machinery.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::Deserialize;
mod qtea_source;
mod telemetry;
mod typed_source;

use tritium_serve::{
    AdmissionPolicy, IdPassthroughTokenizer, PrincipalRateLimit, RequestLimits, RunnerGenerator,
    ServeConfig,
};

// Force-link the backends so their `linkme` registrations populate the runtime
// registry consulted below.
use tritium_cpu as _;
#[cfg(feature = "cuda")]
use tritium_cuda as _;

const DESTRUCTIVE_CUDA_LOSS_ENV: &str = "TRITIUM_DESTRUCTIVE_CUDA_LOSS_QUALIFICATION";

/// JSON/`TRITIUM_*` launch overlay. Secrets intentionally stay environment-only.
/// `deny_unknown_fields` makes deployment typos fail before model/device init.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
struct FileConfig {
    qtea: Option<String>,
    typed: Option<String>,
    model: Option<String>,
    converted: Option<String>,
    bundle: Option<String>,
    profile: Option<String>,
    backend: Option<String>,
    spec: Option<String>,
    batch_slots: Option<usize>,
    queue_cap: Option<usize>,
    host: Option<String>,
    port: Option<u16>,
    admin_host: Option<String>,
    admin_port: Option<u16>,
    model_id: Option<String>,
    max_new: Option<usize>,
    max_messages: Option<usize>,
    max_prompt_bytes: Option<usize>,
    max_prompt_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    max_total_tokens: Option<usize>,
    rate_limit_rpm: Option<u32>,
    rate_limit_burst: Option<u32>,
    eos: Option<u32>,
    raw_tokens: Option<bool>,
    draft_model: Option<String>,
    kv_pool_tokens: Option<usize>,
    allow_incomplete_bundle: Option<bool>,
    numerics: Option<String>,
    ctx: Option<usize>,
}

#[derive(Debug)]
struct LaunchConfig {
    qtea_path: Option<String>,
    typed_path: Option<String>,
    model_path: Option<String>,
    converted_path: Option<String>,
    bundle_path: Option<String>,
    profile: String,
    backend_name: String,
    spec: Option<String>,
    batch_slots: usize,
    queue_cap: usize,
    host: String,
    port: u16,
    admin_host: String,
    admin_port: Option<u16>,
    model_id: String,
    max_new: usize,
    max_messages: usize,
    max_prompt_bytes: usize,
    max_prompt_tokens: usize,
    max_new_tokens: usize,
    max_total_tokens: usize,
    rate_limit_rpm: u32,
    rate_limit_burst: u32,
    eos: u32,
    raw_tokens: bool,
    draft_model: Option<String>,
    kv_pool_tokens: Option<usize>,
    allow_incomplete_bundle: bool,
    numerics: String,
    ctx: Option<usize>,
}

impl Default for LaunchConfig {
    fn default() -> Self {
        Self {
            qtea_path: None,
            typed_path: None,
            model_path: None,
            converted_path: None,
            bundle_path: None,
            profile: "compact-v1".to_owned(),
            backend_name: "cpu".to_owned(),
            spec: None,
            batch_slots: 1,
            queue_cap: 32,
            host: "127.0.0.1".to_owned(),
            port: 8080,
            admin_host: "127.0.0.1".to_owned(),
            admin_port: None,
            model_id: "tritium".to_owned(),
            max_new: 256,
            max_messages: 128,
            max_prompt_bytes: 1024 * 1024,
            max_prompt_tokens: 128 * 1024,
            max_new_tokens: 4096,
            max_total_tokens: 128 * 1024,
            rate_limit_rpm: 120,
            rate_limit_burst: 8,
            eos: 128_001,
            raw_tokens: false,
            draft_model: None,
            kv_pool_tokens: None,
            allow_incomplete_bundle: false,
            numerics: "exact".to_owned(),
            ctx: None,
        }
    }
}

fn config_path(args: &[String]) -> Result<Option<String>, String> {
    let mut from_args = None;
    let mut index = 0;
    while index < args.len() {
        if args[index] == "--config" {
            if from_args.is_some() {
                return Err("--config may be specified only once".into());
            }
            let value = args
                .get(index + 1)
                .ok_or_else(|| "--config requires a value".to_owned())?;
            from_args = Some(value.clone());
            index += 1;
        }
        index += 1;
    }
    Ok(from_args.or_else(|| std::env::var("TRITIUM_CONFIG").ok()))
}

fn read_config(args: &[String]) -> Result<FileConfig, Box<dyn std::error::Error>> {
    let Some(path) = config_path(args)? else {
        return Ok(FileConfig::default());
    };
    let bytes = std::fs::read(&path).map_err(|error| format!("--config {path:?}: {error}"))?;
    serde_json::from_slice(&bytes)
        .map_err(|error| format!("--config {path:?}: invalid JSON/config: {error}").into())
}

fn parse_env<T: std::str::FromStr>(name: &str) -> Result<Option<T>, Box<dyn std::error::Error>>
where
    T::Err: std::fmt::Display,
{
    let Some(value) = std::env::var_os(name) else {
        return Ok(None);
    };
    let value = value
        .into_string()
        .map_err(|_| format!("{name} is not valid UTF-8"))?;
    value
        .parse::<T>()
        .map(Some)
        .map_err(|error| format!("{name}: invalid value {value:?}: {error}").into())
}

fn parse_env_bool(name: &str) -> Result<Option<bool>, Box<dyn std::error::Error>> {
    let Some(value) = std::env::var_os(name) else {
        return Ok(None);
    };
    let value = value
        .into_string()
        .map_err(|_| format!("{name} is not valid UTF-8"))?;
    match value.as_str() {
        "1" | "true" | "TRUE" => Ok(Some(true)),
        "0" | "false" | "FALSE" => Ok(Some(false)),
        _ => Err(format!("{name}: expected one of 1/0/true/false, got {value:?}").into()),
    }
}

fn apply_file_config(config: FileConfig, launch: &mut LaunchConfig) {
    if let Some(value) = config.qtea {
        launch.qtea_path = Some(value);
    }
    if let Some(value) = config.typed {
        launch.typed_path = Some(value);
    }
    if let Some(value) = config.model {
        launch.model_path = Some(value);
    }
    if let Some(value) = config.converted {
        launch.converted_path = Some(value);
    }
    if let Some(value) = config.bundle {
        launch.bundle_path = Some(value);
    }
    if let Some(value) = config.profile {
        launch.profile = value;
    }
    if let Some(value) = config.backend {
        launch.backend_name = value;
    }
    if let Some(value) = config.spec {
        launch.spec = Some(value);
    }
    if let Some(value) = config.batch_slots {
        launch.batch_slots = value;
    }
    if let Some(value) = config.queue_cap {
        launch.queue_cap = value;
    }
    if let Some(value) = config.host {
        launch.host = value;
    }
    if let Some(value) = config.port {
        launch.port = value;
    }
    if let Some(value) = config.admin_host {
        launch.admin_host = value;
    }
    if let Some(value) = config.admin_port {
        launch.admin_port = Some(value);
    }
    if let Some(value) = config.model_id {
        launch.model_id = value;
    }
    if let Some(value) = config.max_new {
        launch.max_new = value;
    }
    if let Some(value) = config.max_messages {
        launch.max_messages = value;
    }
    if let Some(value) = config.max_prompt_bytes {
        launch.max_prompt_bytes = value;
    }
    if let Some(value) = config.max_prompt_tokens {
        launch.max_prompt_tokens = value;
    }
    if let Some(value) = config.max_completion_tokens {
        launch.max_new_tokens = value;
    }
    if let Some(value) = config.max_total_tokens {
        launch.max_total_tokens = value;
    }
    if let Some(value) = config.rate_limit_rpm {
        launch.rate_limit_rpm = value;
    }
    if let Some(value) = config.rate_limit_burst {
        launch.rate_limit_burst = value;
    }
    if let Some(value) = config.eos {
        launch.eos = value;
    }
    if let Some(value) = config.raw_tokens {
        launch.raw_tokens = value;
    }
    if let Some(value) = config.draft_model {
        launch.draft_model = Some(value);
    }
    if let Some(value) = config.kv_pool_tokens {
        launch.kv_pool_tokens = Some(value);
    }
    if let Some(value) = config.allow_incomplete_bundle {
        launch.allow_incomplete_bundle = value;
    }
    if let Some(value) = config.numerics {
        launch.numerics = value;
    }
    if let Some(value) = config.ctx {
        launch.ctx = Some(value);
    }
}

fn apply_env_config(launch: &mut LaunchConfig) -> Result<(), Box<dyn std::error::Error>> {
    macro_rules! env_string {
        ($name:literal, $target:expr) => {
            if let Some(value) = std::env::var_os($name) {
                $target = Some(
                    value
                        .into_string()
                        .map_err(|_| format!("{} is not valid UTF-8", $name))?,
                );
            }
        };
    }
    macro_rules! env_value {
        ($name:literal, $target:expr) => {
            if let Some(value) = parse_env($name)? {
                $target = value;
            }
        };
    }
    env_string!("TRITIUM_MODEL", launch.model_path);
    env_string!("TRITIUM_CONVERTED", launch.converted_path);
    env_string!("TRITIUM_BUNDLE", launch.bundle_path);
    env_string!("TRITIUM_TYPED", launch.typed_path);
    env_string!("TRITIUM_QTEA", launch.qtea_path);
    env_value!(
        "TRITIUM_ALLOW_INCOMPLETE_BUNDLE",
        launch.allow_incomplete_bundle
    );
    if let Some(value) = std::env::var_os("TRITIUM_PROFILE") {
        launch.profile = value
            .into_string()
            .map_err(|_| "TRITIUM_PROFILE is not valid UTF-8")?;
    }
    if let Some(value) = std::env::var_os("TRITIUM_BACKEND") {
        launch.backend_name = value
            .into_string()
            .map_err(|_| "TRITIUM_BACKEND is not valid UTF-8")?;
    }
    env_string!("TRITIUM_SPEC", launch.spec);
    if let Some(value) = parse_env("TRITIUM_CTX")? {
        launch.ctx = Some(value);
    }
    if let Some(value) = std::env::var_os("TRITIUM_NUMERICS") {
        launch.numerics = value
            .into_string()
            .map_err(|_| "TRITIUM_NUMERICS is not valid UTF-8")?;
    }
    env_value!("TRITIUM_BATCH_SLOTS", launch.batch_slots);
    env_value!("TRITIUM_QUEUE_CAP", launch.queue_cap);
    if let Some(value) = std::env::var_os("TRITIUM_HOST") {
        launch.host = value
            .into_string()
            .map_err(|_| "TRITIUM_HOST is not valid UTF-8")?;
    }
    env_value!("TRITIUM_PORT", launch.port);
    if let Some(value) = std::env::var_os("TRITIUM_ADMIN_HOST") {
        launch.admin_host = value
            .into_string()
            .map_err(|_| "TRITIUM_ADMIN_HOST is not valid UTF-8")?;
    }
    if let Some(value) = parse_env("TRITIUM_ADMIN_PORT")? {
        launch.admin_port = Some(value);
    }
    if let Some(value) = std::env::var_os("TRITIUM_MODEL_ID") {
        launch.model_id = value
            .into_string()
            .map_err(|_| "TRITIUM_MODEL_ID is not valid UTF-8")?;
    }
    env_value!("TRITIUM_MAX_NEW", launch.max_new);
    env_value!("TRITIUM_MAX_MESSAGES", launch.max_messages);
    env_value!("TRITIUM_MAX_PROMPT_BYTES", launch.max_prompt_bytes);
    env_value!("TRITIUM_MAX_PROMPT_TOKENS", launch.max_prompt_tokens);
    env_value!("TRITIUM_MAX_COMPLETION_TOKENS", launch.max_new_tokens);
    env_value!("TRITIUM_MAX_TOTAL_TOKENS", launch.max_total_tokens);
    env_value!("TRITIUM_RATE_LIMIT_RPM", launch.rate_limit_rpm);
    env_value!("TRITIUM_RATE_LIMIT_BURST", launch.rate_limit_burst);
    env_value!("TRITIUM_EOS", launch.eos);
    if let Some(value) = parse_env_bool("TRITIUM_RAW_TOKENS")? {
        launch.raw_tokens = value;
    }
    env_string!("TRITIUM_DRAFT_MODEL", launch.draft_model);
    if let Some(value) = parse_env("TRITIUM_KV_POOL_TOKENS")? {
        launch.kv_pool_tokens = Some(value);
    }
    Ok(())
}

fn destructive_cuda_loss_enabled(
    value: Option<&std::ffi::OsStr>,
    backend: &str,
) -> Result<bool, String> {
    match value {
        None => Ok(false),
        Some(value) if value == "1" && backend == "cuda" => Ok(true),
        Some(value) if value == "1" => Err(format!(
            "{DESTRUCTIVE_CUDA_LOSS_ENV}=1 requires --backend cuda"
        )),
        Some(_) => Err(format!(
            "{DESTRUCTIVE_CUDA_LOSS_ENV} must be unset or exactly `1`"
        )),
    }
}

fn validate_bind_addresses(
    host: &str,
    admin_host: &str,
    admin_port: Option<u16>,
) -> Result<(std::net::IpAddr, std::net::IpAddr), String> {
    let host_ip: std::net::IpAddr = host.parse().map_err(|e| format!("--host {host:?}: {e}"))?;
    let admin_ip: std::net::IpAddr = admin_host
        .parse()
        .map_err(|e| format!("--admin-host {admin_host:?}: {e}"))?;
    if admin_port.is_some_and(|port| port == 0) {
        return Err("--admin-port must be >= 1 when enabled".into());
    }
    if admin_port.is_some() && !admin_ip.is_loopback() {
        return Err(format!(
            "--admin-host {admin_host} must be loopback when --admin-port is enabled"
        ));
    }
    Ok((host_ip, admin_ip))
}

const HELP: &str = "\
tritium-serve — OpenAI-compatible HTTP/SSE server for Tritium ternary models

usage: tritium-serve (--source <path> | --bundle <schema-v3-dir> | --model <legacy.gguf> | --converted <dir> | --typed <load-json> | --qtea <load-json>) [options]

model source (exactly one):
  --source <path>           detect the format (as --identify) and serve it,
                            loopback only: a Qwen4 checkpoint directory (cuda
                            builds, --backend cuda), or what --bundle or --model
                            would serve
  --bundle <dir>            strict schema-v3 Qwen bundle (production path)
  --typed <load-json>       bounded retained .trit candidate (loopback only; TRITIUM_TYPED)
  --qtea <load-json>        explicit QTEA candidate profile (host-qtea; optional cuda; loopback only; TRITIUM_QTEA)
  --model <path.gguf>       legacy GGUF model (compatibility serving)
  --converted <dir>         directory written by `tritium convert` (local path)

serving:
  --backend <name>          compute backend: cpu (default) | cuda
  --profile <name>          bundle profile (default compact-v1)
  --spec lookup             prompt-lookup speculative decoding (greedy only)
  --draft-model <path>      model-drafter speculative decoding (needs --backend cuda):
                            a GGUF drafter for --model, or a DFlash drafter directory
                            for --bundle (also needs --numerics fast; greedy only;
                            TRITIUM_DFLASH_BLOCK overrides its verify block)
  --batch-slots <N>         continuous-batching slots (default 1 = single stream)
  --queue-cap <N>           admission queue depth (default 32)
  --kv-pool-tokens <N>      paged-KV pool size in tokens (default: dense per-slot KV)
  --allow-incomplete-bundle allow measured language/MTP bundle on loopback only (research)
  --numerics <tier>         bundle numerics: exact (default, bit-identical host
                            forward) | fast (device-resident CUDA executor, gated
                            on relative error + greedy agreement; exact fallback)
  --elastic-kv              Qwen4 device KV grows on demand and releases on reset
  --ctx <N>                 max prompt+completion tokens per request (also sizes
                            the fast tier's executor, up to its cap)
  --probe                   print this build's capabilities as JSON and exit; with
                            --bundle <dir>, also the bundle's profiles and sizes;
                            with --source <path>, also <path>'s --identify object
  --identify <path>         print what <path> is and whether this build serves it
                            as JSON (tritium-identify/1) and exit; reads headers
                            only, never weights or devices

network:
  --host <ip>               public bind address (default 127.0.0.1; non-loopback
                            requires TRITIUM_AUTH_TOKEN or TRITIUM_AUTH_TOKENS)
  --port <N>                public port (default 8080)
  --admin-host <ip>         loopback drain listener host (default 127.0.0.1)
  --admin-port <N>          enable the admin drain listener on this port

request limits:
  --model-id <s>            OpenAI `model` field (default tritium)
  --max-new <N>             default max_tokens when a request omits it (256)
  --max-messages <N>        max chat messages per request (128)
  --max-prompt-bytes <N>    max request body prompt bytes (1048576)
  --max-prompt-tokens <N>   max prompt tokens (131072)
  --max-completion-tokens <N>  hard cap on requested max_tokens (4096)
  --max-total-tokens <N>    max prompt+completion tokens (131072)
  --rate-limit-rpm <N>      per-principal requests/minute (120)
  --rate-limit-burst <N>    rate-limit burst allowance (8)

tokens:
  --eos <id>                stop token id (default 128001)
  --raw-tokens              prompts/completions are space-separated token ids
  --no-raw-tokens           override an inherited raw-tokens=true

config:
  --config <path.json>      strict JSON overlay (or TRITIUM_CONFIG=<path>)
  -h, --help                print this help
  -V, --version             print version and source identity

precedence: defaults < --config JSON < TRITIUM_* environment < CLI flags.
Every flag has a TRITIUM_* twin (e.g. --converted / TRITIUM_CONVERTED,
--batch-slots / TRITIUM_BATCH_SLOTS).
Performance knobs (TRITIUM_KERNEL_TIER, TRITIUM_KV, TRITIUM_TREE_NB,
TRITIUM_LM_HEAD, TRITIUM_WEIGHTS, TRITIUM_SPEC_ADAPTIVE, ...) are engine
env vars documented in docs/book/src/environment.md and docs/BENCHMARKS.md.";

/// A startup failure with a documented exit code and a stable class name, so an
/// engine manager can classify it from the exit status or the one stderr line
/// `tritium-serve: fatal[<class>]: <message>` (docs/serving/engine-contract.md).
#[derive(Debug)]
struct Fatal {
    code: i32,
    class: &'static str,
    message: String,
}

impl std::fmt::Display for Fatal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for Fatal {}

/// The requested backend is not linked into this binary.
const EXIT_BACKEND_UNAVAILABLE: i32 = 3;
/// The backend is linked but failed to initialize (no device, driver error).
const EXIT_BACKEND_INIT: i32 = 4;
/// The model, bundle or profile could not be loaded or admitted.
const EXIT_MODEL_INVALID: i32 = 5;
/// A device or host allocation failed while loading or preparing the model.
const EXIT_OUT_OF_MEMORY: i32 = 6;
/// The listener could not bind its address (for example, the port is in use).
const EXIT_BIND: i32 = 7;
/// The startup self-test (one deterministic decode) failed.
const EXIT_SELF_TEST: i32 = 8;

/// Wrap an error as a [`Fatal`] of `class`, promoting any out-of-memory failure
/// to [`EXIT_OUT_OF_MEMORY`] whatever phase raised it.
fn fatal<E: std::fmt::Display>(code: i32, class: &'static str) -> impl FnOnce(E) -> Fatal {
    move |error| {
        let message = error.to_string();
        let lower = message.to_ascii_lowercase();
        if lower.contains("out of memory")
            || lower.contains("out_of_memory")
            || lower.contains("outofmemory")
        {
            Fatal {
                code: EXIT_OUT_OF_MEMORY,
                class: "out_of_memory",
                message,
            }
        } else {
            Fatal {
                code,
                class,
                message,
            }
        }
    }
}

/// Run one short generation before the listener binds, so the first real
/// request does not pay for one-time device setup. The CUDA decode path builds
/// its resident model, resolves its prefill kernels and captures its graphs on
/// first use; measured on BitNet 2B4T under host load, that first request took
/// 34 s against 0.12-0.48 s for the same request afterwards. Readiness then
/// means ready. A prompt past the IMMA prefill threshold (32 tokens) exercises
/// the prefill path too.
fn warm_up(generator: &mut dyn tritium_serve::Generator) -> Result<(), Box<dyn std::error::Error>> {
    warm_up_with(generator, 40, 4)
}

/// [`warm_up`] with a `prompt`-token prompt and `max_new` new tokens, for an
/// executor sized to its context (Qwen4 allocates exactly `--ctx`).
fn warm_up_with(
    generator: &mut dyn tritium_serve::Generator,
    prompt: u32,
    max_new: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let request = tritium_serve::GenRequest {
        prompt_tokens: (0..prompt).map(|index| 100 + index).collect(),
        max_new,
        sampling: tritium_serve::Sampling::Greedy,
        stop_eos: false,
        logprobs: None,
    };
    generator
        .generate(&request, &mut |_| true)
        .map_err(|error| format!("warm-up generation: {error}"))
        .map_err(fatal(EXIT_SELF_TEST, "self_test"))?;
    Ok(())
}

/// `--probe` output, schema `tritium-serve-probe/2`: every `tritium-serve-probe/1`
/// key plus `contract_version` and, with `--source`, the `identify` object
/// (ADR 0200 §2). Stable keys: additions only.
fn probe_json(
    bundle: Option<&str>,
    source: Option<&str>,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    let backends: Vec<&str> = tritium_runtime::BACKENDS
        .iter()
        .map(|entry| entry.name)
        .collect();
    #[cfg(feature = "cuda")]
    let numerics = ["exact", "fast"].as_slice();
    #[cfg(not(feature = "cuda"))]
    let numerics = ["exact"].as_slice();
    #[cfg(feature = "cuda")]
    let fast_max_context = serde_json::json!(tritium_cuda::QWEN35_RESIDENT_MAX_CONTEXT);
    #[cfg(not(feature = "cuda"))]
    let fast_max_context = serde_json::Value::Null;
    let mut probe = serde_json::json!({
        "schema": "tritium-serve-probe/2",
        "contract_version": tritium_serve::identify::CONTRACT_VERSION,
        "version": env!("CARGO_PKG_VERSION"),
        "version_line": version_line(),
        "backends": backends,
        "numerics": numerics,
        "fast_max_context": fast_max_context,
        "endpoints": [
            "/health", "/healthz", "/readyz", "/metrics", "/v1/models", "/v1/chat/completions",
            "/v1/tree/session", "/v1/tree/verify"
        ],
    });
    if let Some(dir) = bundle {
        probe["bundle"] = tritium_serve::identify::bundle_summary(std::path::Path::new(dir))?;
    }
    if let Some(path) = source {
        let identity = tritium_serve::identify::identify(std::path::Path::new(path))
            .map_err(|error| format!("--source {path}: {error}"))?;
        probe["identify"] = identity.to_json();
    }
    Ok(probe)
}

/// A loaded model source, before it is wrapped in a generator and router.
enum LoadedModel {
    Portable(Box<tritium_nn::Runner>),
    Legacy(Box<tritium_nn::ModelRunner>),
    Production {
        model: Box<tritium_nn::Qwen35SaltV2LanguageMtpModel>,
        physical_device: String,
    },
    #[cfg(feature = "cuda")]
    Qwen4(Box<tritium_serve::qwen4::Qwen4Resident>),
}

/// A loaded source with its tokenizer and fallback chat template.
type Loaded = (
    LoadedModel,
    Arc<dyn tritium_nn::Tokenizer + Send + Sync>,
    tritium_serve::ChatTemplate,
);

/// What `--source <path>` serves, by its `--identify` format.
#[derive(Debug, PartialEq, Eq)]
enum ResolvedSource {
    /// A BitNet GGUF, served as `--model <file>`.
    Model(String),
    /// A schema-v3 bundle, served as `--bundle <dir>`.
    Bundle(String),
    /// A Qwen4-35B-A3B checkpoint directory and its served context tier.
    Qwen4 { dir: String, max_ctx: usize },
}

/// Identify `path` for this build and map it to the flag that serves it.
/// A path this build cannot serve exits with the identify `reason`:
/// `backend_unavailable` when a cuda build would serve it, else `model_invalid`.
fn resolve_source(path: &str) -> Result<ResolvedSource, Box<dyn std::error::Error>> {
    use tritium_serve::identify::{Binary, Format, identify, identify_for};
    let at = std::path::Path::new(path);
    let identity = identify(at).map_err(|error| format!("--source {path}: {error}"))?;
    if !identity.supported {
        let message = format!(
            "--source {path}: {}",
            identity.reason.as_deref().unwrap_or("not servable")
        );
        let cuda_would_serve = !Binary::current().cuda
            && identify_for(at, Binary { cuda: true }).is_ok_and(|other| other.supported);
        return Err(Box::new(if cuda_would_serve {
            fatal(EXIT_BACKEND_UNAVAILABLE, "backend_unavailable")(message)
        } else {
            fatal(EXIT_MODEL_INVALID, "model_invalid")(message)
        }));
    }
    match identity.format {
        Some(Format::Qwen4Ternary) => {
            let max_ctx = identity
                .context
                .tiers
                .iter()
                .max_by_key(|tier| tier.max_ctx)
                .and_then(|tier| usize::try_from(tier.max_ctx).ok())
                .ok_or_else(|| format!("--source {path}: Qwen4 identity has no gpu tier"))?;
            Ok(ResolvedSource::Qwen4 {
                dir: path.to_owned(),
                max_ctx,
            })
        }
        Some(Format::SaltBundleV3) => Ok(ResolvedSource::Bundle(path.to_owned())),
        // `--identify` accepts a directory holding exactly one GGUF.
        Some(Format::BitnetGguf) if at.is_dir() => {
            let mut ggufs = Vec::new();
            for entry in std::fs::read_dir(at).map_err(|e| format!("--source {path}: {e}"))? {
                let file = entry.map_err(|e| format!("--source {path}: {e}"))?.path();
                if file.extension().is_some_and(|ext| ext == "gguf") && file.is_file() {
                    ggufs.push(file);
                }
            }
            match ggufs.as_slice() {
                [file] => Ok(ResolvedSource::Model(file.display().to_string())),
                _ => Err(format!("--source {path}: expected exactly one .gguf file").into()),
            }
        }
        Some(Format::BitnetGguf) => Ok(ResolvedSource::Model(path.to_owned())),
        other => Err(Box::new(fatal(EXIT_MODEL_INVALID, "model_invalid")(
            format!("--source {path}: format {other:?} has no serve path in this build"),
        ))),
    }
}

/// Load a Qwen4-35B-A3B checkpoint with the engine's shared loader and
/// resident generator (`tritium_serve::qwen4`, also behind `tritium serve`).
#[cfg(feature = "cuda")]
fn load_qwen4(
    dir: &str,
    context: usize,
    elastic: bool,
) -> Result<Loaded, Box<dyn std::error::Error>> {
    use tritium_serve::qwen4::{Qwen4Error, Qwen4Resident};
    let path = std::path::Path::new(dir)
        .canonicalize()
        .map_err(|error| format!("--source {dir}: {error}"))?;
    eprintln!(
        "tritium-serve: loading Qwen4 checkpoint {} on `cuda` (context {context})...",
        path.display()
    );
    let assets = tritium_serve::qwen4::open(&path, None, None)
        .map_err(|error| format!("--source {dir}: {error}"))
        .map_err(fatal(EXIT_MODEL_INVALID, "model_invalid"))?;
    let eos = tritium_nn::Tokenizer::eos(&assets.tokenizer);
    let generator = Qwen4Resident::load_policy(
        assets.checkpoint,
        assets.table,
        0,
        context,
        assets.stop_ids,
        eos,
        elastic,
    )
    .map_err(|error| {
        let (code, class) = match &error {
            Qwen4Error::BackendInit(_) => (EXIT_BACKEND_INIT, "backend_init"),
            Qwen4Error::InsufficientMemory(_) => (EXIT_OUT_OF_MEMORY, "out_of_memory"),
            _ => (EXIT_MODEL_INVALID, "model_invalid"),
        };
        fatal(code, class)(format!("--source {dir}: {error}"))
    })?;
    Ok((
        LoadedModel::Qwen4(Box::new(generator)),
        Arc::new(assets.tokenizer),
        tritium_serve::ChatTemplate::Concat,
    ))
}

/// A CPU build never resolves a Qwen4 source (`--identify` refuses it first).
#[cfg(not(feature = "cuda"))]
fn load_qwen4(
    dir: &str,
    context: usize,
    _elastic: bool,
) -> Result<Loaded, Box<dyn std::error::Error>> {
    Err(Box::new(fatal(
        EXIT_BACKEND_UNAVAILABLE,
        "backend_unavailable",
    )(format!(
        "--source {dir}: Qwen4 (context {context}) needs a cuda build of tritium-serve"
    ))))
}

fn version_line() -> String {
    format!(
        "tritium-serve {}{}",
        env!("CARGO_PKG_VERSION"),
        option_env!("TRITIUM_SOURCE_ID")
            .map(|s| format!(" ({s})"))
            .unwrap_or_default()
    )
}

#[tokio::main]
async fn main() {
    if let Err(e) = run().await {
        // Display, not the Termination trait's Debug — no quoted/escaped
        // strings. Classified failures get one stable, grep-able line and their
        // documented exit code; anything else exits 1 with a pointer at help.
        if let Some(fatal) = e.downcast_ref::<Fatal>() {
            eprintln!("tritium-serve: fatal[{}]: {}", fatal.class, fatal.message);
            std::process::exit(fatal.code);
        }
        eprintln!("tritium-serve error: {e}");
        eprintln!("run `tritium-serve --help` for usage");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    // Configuration precedence is deliberately visible and deterministic:
    // built-in defaults < strict JSON file < `TRITIUM_*` environment < CLI.
    // Parse overlays before model/backend initialization so malformed deploy
    // configuration fails without allocating device or artifact state.
    // `--flag=value` is normalized to `--flag value` up front so both the
    // config pre-scan and the main loop see one shape.
    let raw_args: Vec<String> = std::env::args()
        .skip(1)
        .flat_map(|a| {
            if let Some((flag, value)) = a.split_once('=').filter(|_| a.starts_with("--")) {
                vec![flag.to_owned(), value.to_owned()]
            } else {
                vec![a]
            }
        })
        .collect();
    // Help/version must work even when the environment or config file is
    // broken — answer them before any overlay parsing.
    if raw_args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{HELP}");
        return Ok(());
    }
    if raw_args.iter().any(|a| a == "-V" || a == "--version") {
        println!("{}", version_line());
        return Ok(());
    }
    let flag_value = |flag: &str| -> Result<Option<String>, String> {
        match raw_args.iter().position(|a| a == flag) {
            None => Ok(None),
            Some(index) => raw_args
                .get(index + 1)
                .cloned()
                .map(Some)
                .ok_or_else(|| format!("{flag} needs a path")),
        }
    };
    // Model identification for engine managers (ADR 0200 §1): manifests and
    // headers only, no weights, no device. Exit 0 whenever the path is
    // readable, including when it is not a servable model.
    if let Some(path) = flag_value("--identify")? {
        let identity = tritium_serve::identify::identify(std::path::Path::new(&path))
            .map_err(|error| format!("--identify {path}: {error}"))?;
        println!("{}", serde_json::to_string_pretty(&identity.to_json())?);
        return Ok(());
    }
    // Capability probe for engine managers (LAMU): what this build links and,
    // for `--bundle <dir>`, what the bundle offers and for `--source <path>`
    // its identity -- without loading a model.
    if raw_args.iter().any(|a| a == "--probe") {
        let bundle = raw_args
            .iter()
            .position(|a| a == "--bundle")
            .and_then(|index| raw_args.get(index + 1).cloned())
            .or_else(|| std::env::var("TRITIUM_BUNDLE").ok());
        let source = flag_value("--source")?;
        let probe = probe_json(bundle.as_deref(), source.as_deref())?;
        println!("{}", serde_json::to_string_pretty(&probe)?);
        return Ok(());
    }
    let mut launch = LaunchConfig::default();
    apply_file_config(read_config(&raw_args)?, &mut launch);
    apply_env_config(&mut launch)?;
    let LaunchConfig {
        mut qtea_path,
        mut typed_path,
        mut model_path,
        mut converted_path,
        mut bundle_path,
        mut profile,
        mut backend_name,
        mut spec,
        mut batch_slots,
        mut queue_cap,
        mut host,
        mut port,
        mut admin_host,
        mut admin_port,
        mut model_id,
        mut max_new,
        mut max_messages,
        mut max_prompt_bytes,
        mut max_prompt_tokens,
        mut max_new_tokens,
        mut max_total_tokens,
        mut rate_limit_rpm,
        mut rate_limit_burst,
        mut eos,
        mut raw_tokens,
        mut draft_model,
        mut kv_pool_tokens,
        mut allow_incomplete_bundle,
        mut numerics,
        mut ctx,
    } = launch;
    // CLI only: `--source` has no `--config` or `TRITIUM_*` form.
    let mut source_path: Option<String> = None;

    // Parse a required value for `name`, erroring (not silently defaulting) on a
    // missing or malformed value.
    fn val<T: std::str::FromStr>(
        v: Option<String>,
        name: &str,
    ) -> Result<T, Box<dyn std::error::Error>> {
        let s = v.ok_or_else(|| format!("{name} requires a value"))?;
        s.parse::<T>()
            .map_err(|_| format!("{name}: invalid value {s:?}").into())
    }

    let mut elastic = false;
    let mut args = raw_args.into_iter();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--config" => {
                // Already loaded in the pre-scan. Consume its value so it is
                // not mistaken for a model/backend argument below.
                let _ = val::<String>(args.next(), "--config")?;
            }
            "--model" => model_path = Some(val::<String>(args.next(), "--model")?),
            "--converted" => converted_path = Some(val::<String>(args.next(), "--converted")?),
            "--bundle" => bundle_path = Some(val::<String>(args.next(), "--bundle")?),
            "--typed" => typed_path = Some(val::<String>(args.next(), "--typed")?),
            "--qtea" => qtea_path = Some(val::<String>(args.next(), "--qtea")?),
            "--profile" => profile = val::<String>(args.next(), "--profile")?,
            "--backend" => backend_name = val::<String>(args.next(), "--backend")?,
            "--spec" => spec = Some(val::<String>(args.next(), "--spec")?),
            "--batch-slots" => batch_slots = val::<usize>(args.next(), "--batch-slots")?,
            "--queue-cap" => queue_cap = val::<usize>(args.next(), "--queue-cap")?,
            "--host" => host = val::<String>(args.next(), "--host")?,
            "--port" => port = val(args.next(), "--port")?,
            "--admin-host" => admin_host = val::<String>(args.next(), "--admin-host")?,
            "--admin-port" => admin_port = Some(val(args.next(), "--admin-port")?),
            "--model-id" => model_id = val::<String>(args.next(), "--model-id")?,
            "--max-new" => max_new = val(args.next(), "--max-new")?,
            "--max-messages" => max_messages = val(args.next(), "--max-messages")?,
            "--max-prompt-bytes" => {
                max_prompt_bytes = val(args.next(), "--max-prompt-bytes")?;
            }
            "--max-prompt-tokens" => {
                max_prompt_tokens = val(args.next(), "--max-prompt-tokens")?;
            }
            "--max-completion-tokens" => {
                max_new_tokens = val(args.next(), "--max-completion-tokens")?;
            }
            "--max-total-tokens" => {
                max_total_tokens = val(args.next(), "--max-total-tokens")?;
            }
            "--rate-limit-rpm" => {
                rate_limit_rpm = val(args.next(), "--rate-limit-rpm")?;
            }
            "--rate-limit-burst" => {
                rate_limit_burst = val(args.next(), "--rate-limit-burst")?;
            }
            "--eos" => eos = val(args.next(), "--eos")?,
            "--raw-tokens" => raw_tokens = true,
            "--no-raw-tokens" => raw_tokens = false,
            "--draft-model" => draft_model = Some(val(args.next(), "--draft-model")?),
            "--kv-pool-tokens" => {
                let t: usize = val(args.next(), "--kv-pool-tokens")?;
                if t == 0 {
                    return Err("--kv-pool-tokens must be >= 1".into());
                }
                kv_pool_tokens = Some(t);
            }
            "--allow-incomplete-bundle" => allow_incomplete_bundle = true,
            "--numerics" => numerics = val::<String>(args.next(), "--numerics")?,
            "--elastic-kv" => elastic = true,
            "--ctx" => ctx = Some(val::<usize>(args.next(), "--ctx")?),
            // -h/--help/-V/--version answered in the pre-scan (they must
            // work even under a broken env/config).
            "--source" => source_path = Some(val::<String>(args.next(), "--source")?),
            other => {
                return Err(format!("unknown argument {other:?} (try --help)").into());
            }
        }
    }

    let source_count = [
        source_path.is_some(),
        qtea_path.is_some(),
        typed_path.is_some(),
        model_path.is_some(),
        converted_path.is_some(),
        bundle_path.is_some(),
    ]
    .into_iter()
    .filter(|present| *present)
    .count();
    if source_count != 1 {
        return Err(
            "provide exactly one of --source <path>, --bundle <schema-v3-dir>, --model <legacy.gguf>, --converted <dir>, --typed <load-json>, or --qtea <load-json>".into(),
        );
    }
    // `--source` (ADR 0200 §3): identify the path from its headers, then serve
    // it exactly as the flag for its format would. Qwen4 has no other flag.
    let source_given = source_path.is_some();
    let mut qwen4_source: Option<(String, usize)> = None;
    if let Some(path) = source_path.take() {
        match resolve_source(&path)? {
            ResolvedSource::Model(file) => model_path = Some(file),
            ResolvedSource::Bundle(dir) => bundle_path = Some(dir),
            ResolvedSource::Qwen4 { dir, max_ctx } => {
                // The resident executor allocates exactly this context.
                let context = ctx.unwrap_or(max_ctx.min(32768));
                if context == 0 || context > max_ctx {
                    return Err(format!(
                        "--ctx must be in 1..={max_ctx} for Qwen4 (the served context tier)"
                    )
                    .into());
                }
                ctx = Some(context);
                qwen4_source = Some((dir, context));
            }
        }
    }
    let serving_qwen4 = qwen4_source.is_some();
    if elastic && !serving_qwen4 {
        return Err("--elastic-kv requires Qwen4".into());
    }
    if allow_incomplete_bundle && bundle_path.is_none() {
        return Err("--allow-incomplete-bundle requires --bundle".into());
    }
    let numerics = match numerics.as_str() {
        "exact" => tritium_serve::QwenNumerics::Exact,
        "fast" => tritium_serve::QwenNumerics::Fast,
        other => return Err(format!("--numerics: unknown tier {other:?} (exact | fast)").into()),
    };
    // The fast tier is a bundle executor; for other sources it falls back to
    // exact like any other place it cannot run, so a manager can pass one tier
    // flag for every source a binary serves.
    // With --bundle, --draft-model is a DFlash directory attached at admission,
    // not a GGUF drafter runner.
    let bundle_serving = bundle_path.is_some();
    if numerics == tritium_serve::QwenNumerics::Fast && bundle_path.is_none() {
        eprintln!("tritium-serve: numerics fast applies to --bundle serving; serving exact");
    }
    // `--ctx N` bounds a request's prompt + completion tokens (and sizes the fast
    // tier's executor, up to its own cap).
    if let Some(ctx) = ctx {
        if ctx == 0 {
            return Err("--ctx must be at least 1".into());
        }
        max_total_tokens = max_total_tokens.min(ctx);
        max_prompt_tokens = max_prompt_tokens.min(ctx);
    }
    // One identifying line before any multi-gigabyte load: version + source.
    eprintln!("{}", version_line());
    if queue_cap == 0 {
        return Err("--queue-cap must be >= 1".into());
    }
    // Reject configuration before backend initialization or multi-gigabyte
    // artifact loading. Startup qualification depends on malformed limits
    // failing fast, without touching model/device state.
    if [
        max_new,
        max_messages,
        max_prompt_bytes,
        max_prompt_tokens,
        max_new_tokens,
        max_total_tokens,
    ]
    .contains(&0)
    {
        return Err("all request and prompt limits must be >= 1".into());
    }
    if max_new > max_new_tokens {
        return Err("--max-new must not exceed --max-completion-tokens".into());
    }
    if max_new > max_total_tokens {
        return Err("--max-new must not exceed --max-total-tokens".into());
    }
    let destructive_cuda_loss = destructive_cuda_loss_enabled(
        std::env::var_os(DESTRUCTIVE_CUDA_LOSS_ENV).as_deref(),
        &backend_name,
    )?;
    #[cfg(any(not(unix), not(feature = "device-loss-qualification")))]
    if destructive_cuda_loss {
        return Err(format!(
            "{DESTRUCTIVE_CUDA_LOSS_ENV}=1 requires Unix and the `device-loss-qualification` feature"
        )
        .into());
    }
    let (host_ip, admin_ip) = validate_bind_addresses(&host, &admin_host, admin_port)?;
    if allow_incomplete_bundle && !host_ip.is_loopback() {
        return Err("--allow-incomplete-bundle requires loopback --host".into());
    }
    if source_given && !host_ip.is_loopback() {
        return Err("--source requires loopback --host".into());
    }
    if serving_qwen4 {
        if backend_name != "cuda" {
            return Err(
                "Qwen4 needs --backend cuda: it runs on the resident CUDA path only".into(),
            );
        }
        if raw_tokens
            || spec.is_some()
            || draft_model.is_some()
            || batch_slots != 1
            || kv_pool_tokens.is_some()
        {
            return Err("Qwen4 forbids --raw-tokens, --spec, --draft-model, --batch-slots != 1, and --kv-pool-tokens".into());
        }
    }
    let qtea_config = if let Some(path) = qtea_path {
        if !host_ip.is_loopback() {
            return Err("--qtea candidates require loopback --host".into());
        }
        if !matches!(backend_name.as_str(), "cpu" | "cuda") {
            return Err(
                "--qtea requires --backend cpu or cuda matching its explicit profile; no fallback"
                    .into(),
            );
        }
        if raw_tokens
            || spec.is_some()
            || draft_model.is_some()
            || batch_slots != 1
            || kv_pool_tokens.is_some()
        {
            return Err("--qtea forbids --raw-tokens, --spec, --draft-model, --batch-slots != 1, and --kv-pool-tokens".into());
        }
        let config = qtea_source::QteaConfig::read(std::path::Path::new(&path))?;
        if backend_name != config.backend_name() {
            return Err(
                "--qtea --backend must match its explicit execution profile; no fallback".into(),
            );
        }
        Some(config)
    } else {
        None
    };
    let typed_config = if let Some(path) = typed_path {
        if !host_ip.is_loopback() {
            return Err("--typed candidates require loopback --host".into());
        }
        if raw_tokens
            || spec.is_some()
            || draft_model.is_some()
            || batch_slots != 1
            || kv_pool_tokens.is_some()
        {
            return Err("--typed forbids --raw-tokens, --spec, --draft-model, --batch-slots != 1, and --kv-pool-tokens".into());
        }
        Some(typed_source::TypedConfig::read(std::path::Path::new(
            &path,
        ))?)
    } else {
        None
    };
    // Resolve the named backend from the runtime registry (the same owned-init
    // pattern the acceptance tests use). `cpu` is always linked; `cuda` needs
    // the `cuda` cargo feature and a working device.
    let init = tritium_runtime::BACKENDS
        .iter()
        .find(|e| e.name == backend_name)
        .map(|e| e.init)
        .ok_or_else(|| {
            format!(
                "backend `{backend_name}` is not in the registry (linked backends: {}); \
                 for cuda, build with `--features cuda`",
                tritium_runtime::BACKENDS
                    .iter()
                    .map(|e| e.name)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
        .map_err(fatal(EXIT_BACKEND_UNAVAILABLE, "backend_unavailable"))?;
    let spec_lookup = match spec.as_deref() {
        None => false,
        Some("lookup") => true,
        Some(other) => return Err(format!("--spec: unknown mode {other:?} (try `lookup`)").into()),
    };
    let (loaded, tok, chat_template): Loaded = if let Some((dir, context)) = qwen4_source {
        load_qwen4(&dir, context, elastic)?
    } else if let Some(config) = qtea_config {
        let model = config.load()?;
        eos = tritium_nn::Tokenizer::eos(&model.tokenizer);
        (
            LoadedModel::Portable(Box::new(model.runner)),
            Arc::new(model.tokenizer),
            tritium_serve::ChatTemplate::Concat,
        )
    } else if let Some(config) = typed_config {
        let backend =
            init().map_err(|error| format!("backend `{backend_name}` failed to init: {error}"))?;
        let model = config.load(backend)?;
        eos = tritium_nn::Tokenizer::eos(&model.tokenizer);
        let template = if model.runner.architecture().name() == "qwen3_5" {
            tritium_serve::ChatTemplate::QwenIm
        } else {
            tritium_serve::ChatTemplate::Concat
        };
        (
            LoadedModel::Portable(Box::new(model.runner)),
            Arc::new(model.tokenizer),
            template,
        )
    } else if let Some(bundle) = bundle_path {
        if raw_tokens || spec_lookup || batch_slots != 1 || kv_pool_tokens.is_some() {
            return Err(
                "--bundle forbids --raw-tokens, --spec, --batch-slots != 1, and --kv-pool-tokens"
                    .into(),
            );
        }
        // With --bundle, --draft-model names a DFlash drafter directory, which
        // runs on the fast tier's resident CUDA executor.
        if draft_model.is_some()
            && (backend_name != "cuda" || numerics != tritium_serve::QwenNumerics::Fast)
        {
            return Err("--bundle --draft-model needs --backend cuda and --numerics fast".into());
        }
        // Bundle serving needs a binary built from one clean Git revision (checked
        // again at admission). Refuse here, before a multi-gigabyte load.
        let clean_revision = option_env!("TRITIUM_SOURCE_ID")
            .and_then(|identity| identity.strip_prefix("source-git:"))
            .is_some_and(|revision| {
                revision.len() == 40
                    && revision
                        .bytes()
                        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
            });
        if !clean_revision {
            return Err(
                "--bundle serving needs a binary built from one clean Git revision \
                        (this build's source identity is dirty or missing; see --version)"
                    .into(),
            );
        }
        let bundle = std::path::Path::new(&bundle);
        let backend = init()
            .map_err(|error| format!("backend `{backend_name}` failed to init: {error}"))
            .map_err(fatal(EXIT_BACKEND_INIT, "backend_init"))?;
        let physical_device = backend.physical_device_id().to_owned();
        eprintln!(
            "tritium-serve: loading strict bundle {} profile {profile} on `{backend_name}` ({physical_device})...",
            bundle.display()
        );
        let model = tritium_nn::Qwen35SaltV2LanguageMtpModel::load_bundle_profile(
            bundle, &profile, backend,
        )
        .map_err(|error| format!("bundle {} profile {profile}: {error}", bundle.display()))
        .map_err(fatal(EXIT_MODEL_INVALID, "model_invalid"))?;
        let (model, tokenizer_json, tokenizer_config_json) = model.into_serving_assets();
        let tokenizer =
            tritium_nn::HfJsonTokenizer::from_bytes(&tokenizer_json, &tokenizer_config_json)?;
        eos = tritium_nn::Tokenizer::eos(&tokenizer);
        (
            LoadedModel::Production {
                model: Box::new(model),
                physical_device,
            },
            Arc::new(tokenizer),
            tritium_serve::ChatTemplate::QwenIm,
        )
    } else if let Some(converted) = converted_path {
        if raw_tokens
            || spec_lookup
            || draft_model.is_some()
            || batch_slots != 1
            || kv_pool_tokens.is_some()
        {
            return Err("--converted forbids --raw-tokens, --spec, --draft-model, --batch-slots != 1, and --kv-pool-tokens".into());
        }
        let dir = std::path::Path::new(&converted);
        let bundle = dir.join("model.tslb");
        if !bundle.is_file() {
            return Err(format!("--converted {converted}: missing model.tslb").into());
        }
        eprintln!("tritium-serve: loading converted model {converted} on `{backend_name}`...");
        let backend = init()
            .map_err(|error| format!("backend `{backend_name}` failed to init: {error}"))
            .map_err(fatal(EXIT_BACKEND_INIT, "backend_init"))?;
        let runner = tritium_nn::ModelRunner::from_salt(dir, &bundle, backend)
            .map_err(|error| format!("--converted {converted}: {error}"))
            .map_err(fatal(EXIT_MODEL_INVALID, "model_invalid"))?;
        let tokenizer = tritium_nn::HfJsonTokenizer::from_files(
            &dir.join("tokenizer.json"),
            &dir.join("tokenizer_config.json"),
        )
        .map_err(|error| format!("--converted {converted}: tokenizer: {error}"))?;
        eos = tritium_nn::Tokenizer::eos(&tokenizer);
        (
            LoadedModel::Legacy(Box::new(runner)),
            Arc::new(tokenizer),
            tritium_serve::ChatTemplate::Concat,
        )
    } else {
        let model_path = model_path.expect("exactly-one validation established legacy path");
        eprintln!("tritium-serve: loading legacy {model_path} on `{backend_name}`...");
        let bytes = std::fs::read(&model_path).map_err(|e| format!("--model {model_path}: {e}"))?;
        let backend = init()
            .map_err(|error| format!("backend `{backend_name}` failed to init: {error}"))
            .map_err(fatal(EXIT_BACKEND_INIT, "backend_init"))?;
        let file = tritium_format::read_gguf(&bytes)
            .map_err(|e| format!("--model {model_path}: not a readable GGUF: {e}"))
            .map_err(fatal(EXIT_MODEL_INVALID, "model_invalid"))?;
        let runner = tritium_nn::ModelRunner::load(&file, &bytes, backend)
            .map_err(|e| format!("--model {model_path}: {e}"))
            .map_err(fatal(EXIT_MODEL_INVALID, "model_invalid"))?;
        let (tokenizer, template): (Arc<dyn tritium_nn::Tokenizer + Send + Sync>, _) = if raw_tokens
        {
            (
                Arc::new(IdPassthroughTokenizer::new(128_000, eos)),
                tritium_serve::ChatTemplate::Concat,
            )
        } else {
            match tritium_nn::GgufBpeTokenizer::from_gguf(&file) {
                Ok(tokenizer) => {
                    eos = tritium_nn::Tokenizer::eos(&tokenizer);
                    (Arc::new(tokenizer), tritium_serve::ChatTemplate::RoleEot)
                }
                Err(error) => {
                    eprintln!(
                        "tritium-serve: legacy tokenizer unavailable ({error}); using raw token IDs"
                    );
                    (
                        Arc::new(IdPassthroughTokenizer::new(128_000, eos)),
                        tritium_serve::ChatTemplate::Concat,
                    )
                }
            }
        };
        (LoadedModel::Legacy(Box::new(runner)), tokenizer, template)
    };
    // Binding beyond loopback requires at least one bearer key. The singular
    // variable preserves compatibility; the plural comma-separated variable
    // supports bounded rotation without a restart-time authentication gap.
    let mut auth_tokens = Vec::new();
    if let Ok(token) = std::env::var("TRITIUM_AUTH_TOKEN")
        && !token.is_empty()
    {
        auth_tokens.push(token);
    }
    if let Ok(tokens) = std::env::var("TRITIUM_AUTH_TOKENS")
        && !tokens.is_empty()
    {
        for token in tokens.split(',') {
            if token.is_empty() {
                return Err("TRITIUM_AUTH_TOKENS contains an empty comma-separated entry".into());
            }
            auth_tokens.push(token.to_owned());
        }
    }
    if !host_ip.is_loopback() {
        if auth_tokens.is_empty() {
            return Err(format!(
                "--host {host} binds beyond loopback; set TRITIUM_AUTH_TOKEN or \
                 TRITIUM_AUTH_TOKENS to require \
                 `Authorization: Bearer <token>` on every request (refusing to serve \
                 an open endpoint)"
            )
            .into());
        }
        eprintln!(
            "tritium-serve: WARNING — binding {host} (non-loopback). Bearer auth is \
             enforced. Request deadline {}s, body limit {} MiB.",
            if serving_qwen4 && max_total_tokens > 131072 {
                14400
            } else {
                600
            },
            if serving_qwen4 && max_prompt_bytes > 1 << 20 {
                10
            } else {
                2
            }
        );
    }
    if rate_limit_rpm > 0 && rate_limit_burst == 0 {
        return Err("--rate-limit-burst must be >= 1 when rate limiting is enabled".into());
    }
    if kv_pool_tokens.is_some() && batch_slots <= 1 {
        return Err(
            "--kv-pool-tokens requires --batch-slots > 1 (paged KV is the \
                    batched worker's pool)"
                .into(),
        );
    }
    // `ServeConfig`/`AdmissionPolicy` are #[non_exhaustive]: construct via
    // Default + field mutation (the same pattern downstream crates must use).
    let cfg = {
        let mut c = ServeConfig::default();
        c.model_id = model_id;
        c.queue_cap = queue_cap;
        c.max_new_default = max_new;
        // The v1.1 governed constructor owns rotating authentication. Keep the
        // legacy single-key field empty to make precedence unambiguous.
        c.auth_token = None;
        c.kv_pool_tokens = kv_pool_tokens;
        c.chat_template = chat_template;
        // The greedy-only route (ADR 0200 §4), shared with `tritium serve`.
        c.qwen4_greedy = serving_qwen4;
        if serving_qwen4 && max_total_tokens > 131072 {
            c.request_timeout_secs = 14400;
        }
        c
    };
    let request_limits = RequestLimits {
        max_messages,
        max_prompt_bytes,
        max_prompt_tokens,
        max_new_tokens,
        max_total_tokens,
    };
    let admission = {
        let mut a = AdmissionPolicy::default();
        a.bearer_tokens = auth_tokens;
        a.rate_limit = (rate_limit_rpm > 0).then_some(PrincipalRateLimit {
            requests_per_minute: rate_limit_rpm,
            burst: rate_limit_burst,
        });
        a
    };
    // ADR 0021 model drafter: a SECOND runner in-process on the same device
    // (its own KV + decode graphs). Load failures are loud — a missing or
    // unloadable draft must never silently degrade to lookup drafting. A
    // device-OOM here also fails at startup, not mid-request.
    let draft_runner = match draft_model.as_ref().filter(|_| !bundle_serving) {
        None => None,
        Some(path) => {
            // The spec path needs the CUDA resident decoder; a draft that can
            // never be consulted must not load silently (stated contract).
            if backend_name != "cuda" {
                return Err(format!(
                    "--draft-model requires --backend cuda (spec decoding runs on the \
                     resident decoder); got --backend {backend_name}"
                )
                .into());
            }
            eprintln!("tritium-serve: loading draft model {path} ...");
            let dbytes = std::fs::read(path).map_err(|e| format!("--draft-model {path}: {e}"))?;
            let dfile = tritium_format::read_gguf(&dbytes)
                .map_err(|e| format!("--draft-model {path}: {e}"))?;
            let dbackend = init().map_err(|e| format!("--draft-model backend init: {e}"))?;
            let d = tritium_nn::ModelRunner::load(&dfile, &dbytes, dbackend)
                .map_err(|e| format!("--draft-model {path}: {e}"))?;
            // A vocab mismatch degrades to silent per-call draft failures —
            // reject at startup instead.
            let target_vocab = match &loaded {
                LoadedModel::Legacy(runner) => runner.weights.vocab,
                LoadedModel::Production { .. } => unreachable!("bundle rejected draft model"),
                LoadedModel::Portable(_) => unreachable!("typed source rejected draft model"),
                #[cfg(feature = "cuda")]
                LoadedModel::Qwen4(_) => unreachable!("Qwen4 source rejected draft model"),
            };
            if d.weights.vocab != target_vocab {
                return Err(format!(
                    "--draft-model vocab {} != target vocab {} (the drafter must share \
                     the target's tokenizer, ADR 0021)",
                    d.weights.vocab, target_vocab
                )
                .into());
            }
            Some(d)
        }
    };
    let (router, draining) = match loaded {
        #[cfg(feature = "cuda")]
        LoadedModel::Qwen4(generator) => {
            let mut generator = *generator;
            let context = tritium_serve::Generator::n_ctx(&generator);
            // 40 + 4 tokens, as every other source, unless --ctx is smaller.
            let max_new = 4.min(context.saturating_sub(1));
            let prompt = u32::try_from(context.saturating_sub(max_new).clamp(1, 40)).unwrap_or(40);
            warm_up_with(&mut generator, prompt, max_new)?;
            tritium_serve::build_router_governed(
                Box::new(generator),
                tok,
                cfg,
                request_limits,
                admission,
            )?
        }
        LoadedModel::Portable(runner) => tritium_serve::build_router_governed(
            Box::new(RunnerGenerator::from_runner(*runner, eos)),
            tok,
            cfg,
            request_limits,
            admission,
        )?,
        LoadedModel::Production {
            model,
            physical_device,
        } => {
            let source_identity = option_env!("TRITIUM_SOURCE_ID")
                .ok_or("production binary lacks TRITIUM_SOURCE_ID")?;
            let source_revision = source_identity
                .strip_prefix("source-git:")
                .filter(|revision| {
                    revision.len() == 40
                        && revision.bytes().all(|byte| byte.is_ascii_hexdigit())
                        && revision.bytes().all(|byte| !byte.is_ascii_uppercase())
                })
                .ok_or("production binary source identity is not one clean Git revision")?;
            let build_id = format!(
                "tritium-serve:{}:{source_revision}",
                env!("CARGO_PKG_VERSION")
            );
            // DFlash verify block size override (default: the drafter's own).
            let draft_block = parse_env::<usize>("TRITIUM_DFLASH_BLOCK")?;
            let admitted = if allow_incomplete_bundle {
                eprintln!("WARNING: provisional bundle; language/MTP only; not release-qualified");
                tritium_serve::admit_qwen36_salt_v3_with_draft(
                    *model,
                    eos,
                    source_revision,
                    &build_id,
                    &backend_name,
                    &backend_name,
                    &physical_device,
                    tritium_serve::QwenAdmitOptions::new(true)
                        .with_numerics(numerics)
                        .with_max_context(ctx),
                    draft_model.as_deref().map(std::path::Path::new),
                    draft_block,
                )
                .map_err(fatal(EXIT_MODEL_INVALID, "model_invalid"))?
            } else {
                tritium_serve::admit_qwen36_salt_v3_with_draft(
                    *model,
                    eos,
                    source_revision,
                    &build_id,
                    &backend_name,
                    &backend_name,
                    &physical_device,
                    tritium_serve::QwenAdmitOptions::new(false)
                        .with_numerics(numerics)
                        .with_max_context(ctx),
                    draft_model.as_deref().map(std::path::Path::new),
                    draft_block,
                )
                .map_err(fatal(EXIT_MODEL_INVALID, "model_invalid"))?
            };
            let (router, draining, _) = if allow_incomplete_bundle {
                tritium_serve::build_router_provisional(
                    admitted,
                    tok,
                    cfg,
                    request_limits,
                    admission,
                )
                .map_err(fatal(EXIT_SELF_TEST, "self_test"))?
            } else {
                tritium_serve::build_router_production(
                    admitted,
                    tok,
                    cfg,
                    request_limits,
                    admission,
                )
                .map_err(fatal(EXIT_SELF_TEST, "self_test"))?
            };
            (router, draining)
        }
        LoadedModel::Legacy(runner) => {
            #[cfg(feature = "cuda")]
            let result = if batch_slots > 1 {
                // Continuous batching: a dedicated worker owns the runner + a fixed
                // slot pool; requests stream through the same job queue + SSE plumbing.
                if spec_lookup {
                    return Err(
                        "--spec lookup and --batch-slots > 1 are mutually exclusive \
                 (the IN-PROCESS lookup loop drives a single sequence; batched \
                 spec decoding is served to EXTERNAL drafters via the /v1/tree \
                 endpoints, which DO work with --batch-slots — C4)"
                            .into(),
                    );
                }
                // I0 (ADR 0032 L3): --draft-model coexists with --batch-slots
                // under the "spec-when-solo, migrate-on-admission" contract —
                // a solo greedy request decodes speculatively on the
                // single-sequence KV; any admission migrates it into a batch
                // slot and everyone proceeds under the lockstep contract.
                tritium_serve::build_router_batched_governed(
                    *runner,
                    draft_runner,
                    eos,
                    batch_slots,
                    tok,
                    cfg,
                    request_limits,
                    admission,
                )?
            } else {
                let mut generator =
                    RunnerGenerator::new(*runner, eos).with_spec_lookup(spec_lookup);
                if let Some(d) = draft_runner {
                    generator = generator.with_draft_model(d);
                }
                warm_up(&mut generator)?;
                tritium_serve::build_router_governed(
                    Box::new(generator),
                    tok,
                    cfg,
                    request_limits,
                    admission,
                )?
            };
            #[cfg(not(feature = "cuda"))]
            let result = {
                if batch_slots > 1 {
                    return Err("--batch-slots > 1 requires the cuda feature".into());
                }
                let mut generator =
                    RunnerGenerator::new(*runner, eos).with_spec_lookup(spec_lookup);
                if let Some(draft) = draft_runner {
                    generator = generator.with_draft_model(draft);
                }
                warm_up(&mut generator)?;
                tritium_serve::build_router_governed(
                    Box::new(generator),
                    tok,
                    cfg,
                    request_limits,
                    admission,
                )?
            };
            result
        }
    };

    let addr = std::net::SocketAddr::new(host_ip, port);
    // OTLP is explicitly opt-in: without a configured standard OTLP endpoint,
    // serving remains local and emits no telemetry off-box.
    let _telemetry = telemetry::initialize()?;
    #[cfg(all(feature = "device-loss-qualification", unix))]
    let destructive_signal = if destructive_cuda_loss {
        Some(
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::user_defined2()).map_err(
                |error| format!("install destructive CUDA qualification SIGUSR2 handler: {error}"),
            )?,
        )
    } else {
        None
    };
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .map_err(|e| format!("bind {addr} (--host/--port): {e}"))
        .map_err(fatal(EXIT_BIND, "bind"))?;
    #[cfg(all(feature = "device-loss-qualification", unix))]
    if let Some(mut signal) = destructive_signal {
        tokio::spawn(async move {
            if signal.recv().await.is_some() {
                let armed = tritium_cuda::request_destructive_context_loss_for_qualification();
                eprintln!(
                    "tritium-serve: destructive CUDA context-loss qualification SIGUSR2 received; armed={armed}"
                );
            }
        });
    }
    eprintln!("tritium-serve: listening on http://{addr}/v1 (Ctrl-C to drain + stop)");
    let public_server =
        axum::serve(listener, router).with_graceful_shutdown(shutdown_signal(draining.clone()));
    if let Some(admin_port) = admin_port {
        let admin_addr = std::net::SocketAddr::new(admin_ip, admin_port);
        let admin_listener = tokio::net::TcpListener::bind(admin_addr)
            .await
            .map_err(|e| format!("bind {admin_addr} (--admin-host/--admin-port): {e}"))?;
        eprintln!(
            "tritium-serve: admin drain listener on http://{admin_addr}/drain (loopback-only)"
        );
        let admin_server = axum::serve(
            admin_listener,
            tritium_serve::build_admin_router(draining.clone()),
        )
        .with_graceful_shutdown(shutdown_signal(draining));
        tokio::try_join!(public_server, admin_server)?;
    } else {
        public_server.await?;
    }
    Ok(())
}

/// Resolve when Ctrl-C (or SIGTERM on unix) arrives, flagging `draining` so
/// in-flight SSE streams close cleanly and new requests get 503.
async fn shutdown_signal(draining: Arc<AtomicBool>) {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        if let Ok(mut s) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            s.recv().await;
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {}
        () = term => {}
    }
    eprintln!("tritium-serve: draining...");
    draining.store(true, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn destructive_cuda_loss_gate_is_exact_and_cuda_only() {
        assert_eq!(destructive_cuda_loss_enabled(None, "cpu"), Ok(false));
        assert_eq!(
            destructive_cuda_loss_enabled(Some(std::ffi::OsStr::new("1")), "cuda"),
            Ok(true)
        );
        assert_eq!(
            destructive_cuda_loss_enabled(Some(std::ffi::OsStr::new("1")), "cpu"),
            Err(format!(
                "{DESTRUCTIVE_CUDA_LOSS_ENV}=1 requires --backend cuda"
            ))
        );
        assert_eq!(
            destructive_cuda_loss_enabled(Some(std::ffi::OsStr::new("true")), "cuda"),
            Err(format!(
                "{DESTRUCTIVE_CUDA_LOSS_ENV} must be unset or exactly `1`"
            ))
        );
    }

    #[test]
    fn admin_bind_validation_is_loopback_and_preinit() {
        assert!(validate_bind_addresses("0.0.0.0", "127.0.0.1", Some(9090)).is_ok());
        assert_eq!(
            validate_bind_addresses("0.0.0.0", "0.0.0.0", Some(9090)),
            Err("--admin-host 0.0.0.0 must be loopback when --admin-port is enabled".into())
        );
        assert_eq!(
            validate_bind_addresses("0.0.0.0", "127.0.0.1", Some(0)),
            Err("--admin-port must be >= 1 when enabled".into())
        );
    }

    #[test]
    fn config_path_rejects_duplicate_cli_flags() {
        let args = vec![
            "--config".to_owned(),
            "one.json".to_owned(),
            "--config".to_owned(),
            "two.json".to_owned(),
        ];
        assert_eq!(
            config_path(&args),
            Err("--config may be specified only once".to_owned())
        );
    }

    #[test]
    fn config_file_rejects_unknown_keys_before_startup() {
        let path = std::env::temp_dir().join(format!(
            "tritium-serve-config-{}-{:?}.json",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, br#"{"queue-cap":4,"unknown-key":true}"#).unwrap();
        let args = vec!["--config".to_owned(), path.to_string_lossy().into_owned()];
        let error = read_config(&args).unwrap_err().to_string();
        let _ = std::fs::remove_file(&path);
        assert!(error.contains("unknown field `unknown-key`"), "{error}");
    }
}
