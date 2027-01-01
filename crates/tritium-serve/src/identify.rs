//! Model identification for engine contract v1 (ADR 0200 §1).
//!
//! [`identify`] answers "what is at this path, and can this binary serve it?"
//! from manifests and container headers only: it never reads tensor payloads,
//! never loads weights and never touches a device. Every path gets an
//! [`Identity`]; a path that is not a servable model gets `supported: false`
//! and a one-line `reason`. Only an unreadable path is an error.
//!
//! The same module backs `tritium-serve --identify`, `--probe --source`, the
//! format dispatch of `--source`, and the Qwen4 checks of `qwen4::open` (which
//! `tritium_ai::Artifact` uses). Managers (LAMU) read the JSON; they never
//! parse Tritium formats themselves.
//!
//! Memory figures are computed from real metadata. Where the engine's real
//! allocation cannot be derived without loading the model, the field is `None`
//! (JSON `null`) and the code says why next to it.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Read};
use std::path::Path;

use serde::Serialize;
use serde_json::Value;

/// `schema` value of an [`Identity`].
pub const IDENTIFY_SCHEMA: &str = "tritium-identify/1";
/// Engine contract version (ADR 0200 §6). Additive changes keep it.
pub const CONTRACT_VERSION: u32 = 1;

/// Free device memory the Qwen4 loader requires before it starts
/// (`qwen4::Qwen4Resident`). The measured allocations of the two
/// supported 40-layer profiles are up to 16.51 GiB at 2,048 tokens
/// (`scripts/qwen4-resident-budget.py`); the floor leaves room for transient
/// uploads and other users of the display device.
pub const QWEN4_MIN_FREE_VRAM_BYTES: u64 = 18 << 30;

/// Dense Qwen4 context limit. Longer contexts require the indexer.
pub const QWEN4_SERVED_CONTEXT: usize = 2048;

/// The fast (device-resident) bundle tier's context cap. Mirrors
/// `tritium_cuda::QWEN35_RESIDENT_MAX_CONTEXT`, which CPU builds do not link;
/// a CUDA-build unit test keeps the two equal.
pub const BUNDLE_FAST_MAX_CONTEXT: u64 = 8192;

/// `--max-total-tokens` default: the longest request the exact bundle tier admits.
const DEFAULT_MAX_TOTAL_TOKENS: u64 = 128 * 1024;

/// GGUF header bytes read before giving up. Metadata only, never tensor data.
const GGUF_HEADER_LIMIT: u64 = 64 << 20;
/// Largest manifest or config JSON read.
const MANIFEST_LIMIT: u64 = 16 << 20;
/// Largest `.trit` manifest read.
const TRIT_MANIFEST_LIMIT: u64 = 16 << 20;

/// Sampling controls the shared OpenAI route honours (`router.rs`
/// `lower_sampling`, engine-contract.md "HTTP requests (v1)"): `temperature`
/// 0 is greedy, any other temperature samples, and `top_k`, `top_p`, `min_p`
/// and `seed` shape that sampling.
const SHARED_ROUTE_SAMPLING: &[&str] =
    &["greedy", "temperature", "top_k", "top_p", "min_p", "seed"];

const NOT_YET_SERVED: &str = "not yet served by this binary";

/// Format ids of ADR 0200 §1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub enum Format {
    /// Schema-v3 SALT V2 language + MTP bundle (`tritium.json`).
    #[serde(rename = "salt-bundle-v3")]
    SaltBundleV3,
    /// BitNet GGUF with I2_S, TQ1_0, TQ2_0 or Q2_0 weights.
    #[serde(rename = "bitnet-gguf")]
    BitnetGguf,
    /// SALT-exported Q2_0 GGUF of a non-BitNet architecture.
    #[serde(rename = "salt-q2_0-gguf")]
    SaltQ20Gguf,
    /// Bonsai 2 `qwen35` GGUF.
    #[serde(rename = "qwen35-gguf")]
    Qwen35Gguf,
    /// `qwen4exp` GGUF.
    #[serde(rename = "qwen4exp-gguf")]
    Qwen4expGguf,
    /// Directory written by `tritium convert` (`model.tslb`).
    #[serde(rename = "converted")]
    Converted,
    /// Typed `.trit` model package.
    #[serde(rename = "typed-trit")]
    TypedTrit,
    /// QTEA `.trit` model package.
    #[serde(rename = "qtea")]
    Qtea,
    /// Qwen4-35B-A3B ternary checkpoint (`tritium-ternary.json`).
    #[serde(rename = "qwen4-ternary")]
    Qwen4Ternary,
    /// Standalone SALT V2 package (`TSLT2PKG`).
    #[serde(rename = "salt-v2-package")]
    SaltV2Package,
}

/// Qualification level (ADR 0200 §1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum Level {
    /// Qualified production path.
    Production,
    /// Served for compatibility; not the qualified path.
    Compatibility,
    /// Research or provisional artifact.
    Experimental,
}

/// Build features and device floor a format needs.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct Requires {
    /// Cargo features of `tritium-serve` the format needs, e.g. `cuda`.
    pub features: Vec<&'static str>,
    /// Lowest CUDA compute capability, when one is recorded.
    pub min_cuda_arch: Option<String>,
}

/// What a request may use (ADR 0200 §4).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct Capabilities {
    /// Honoured sampling controls.
    pub sampling: Vec<&'static str>,
    /// `tools` / `tool_choice`.
    pub tools: bool,
    /// An opaque conversation hint permits exact resident prefix reuse.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub session_prefix: bool,
    /// `logprobs` / `top_logprobs`.
    pub logprobs: bool,
    /// `chat_template_kwargs.enable_thinking`.
    pub thinking: bool,
    /// Image content parts.
    pub vision: bool,
    /// `/v1/embeddings`.
    pub embeddings: bool,
}

/// Memory model of a loaded model.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct Memory {
    /// Weight bytes as stored.
    pub weights_bytes: Option<u64>,
    /// Fixed per-sequence state that does not grow with context.
    pub state_bytes: Option<u64>,
    /// K/V cache bytes per context token, as the executor allocates them.
    pub kv_bytes_per_token: Option<u64>,
    /// Sparse-attention index bytes per context token.
    pub index_bytes_per_token: Option<u64>,
    /// Bytes read from disk row by row while serving and never held in memory
    /// (for example Qwen4's PLE n-gram table). Not part of any tier budget.
    pub streamed_bytes: Option<u64>,
}

/// One context tier.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct Tier {
    /// `gpu`, `offload` or `cpu`.
    pub name: &'static str,
    /// Largest context this tier serves.
    pub max_ctx: u64,
    /// Device bytes the tier needs.
    pub vram_bytes: Option<u64>,
    /// Host bytes the tier needs.
    pub host_bytes: Option<u64>,
    /// Optional inclusive upper bounds for launch-specific estimates.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub windows: Vec<WindowBudget>,
}

/// The smallest matching window replaces the tier-wide memory figures.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct WindowBudget {
    /// Largest context covered by this estimate.
    pub max_ctx: u64,
    /// Device memory floor.
    pub vram_bytes: u64,
    /// Host memory floor, zero for a device cache.
    pub host_bytes: u64,
    /// Cache storage precision.
    pub kv_type: &'static str,
}

/// Context window facts.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct Context {
    /// The model's trained context window.
    pub trained_max: Option<u64>,
    /// Tiers the model can be served at.
    pub tiers: Vec<Tier>,
}

/// The `tritium-identify/1` object.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[non_exhaustive]
pub struct Identity {
    /// Always [`IDENTIFY_SCHEMA`].
    pub schema: &'static str,
    /// Always [`CONTRACT_VERSION`].
    pub contract_version: u32,
    /// The path as given.
    pub path: String,
    /// Whether this binary can serve the path.
    pub supported: bool,
    /// When unsupported: why, as one line.
    pub reason: Option<String>,
    /// Detected format, when recognised.
    pub format: Option<Format>,
    /// Model family.
    pub family: Option<String>,
    /// Architecture name.
    pub architecture: Option<String>,
    /// Weight encoding.
    pub quant: Option<String>,
    /// Parameters in billions, when countable from metadata.
    pub params_b: Option<f64>,
    /// Qualification level.
    pub level: Option<Level>,
    /// Backends that can run the format.
    pub devices: Vec<&'static str>,
    /// Build features and device floor.
    pub requires: Requires,
    /// Honoured request features.
    pub capabilities: Capabilities,
    /// Memory model.
    pub memory: Memory,
    /// Context window and tiers.
    pub context: Context,
    /// `tritium-serve` arguments per tier this binary can launch.
    pub launch: BTreeMap<String, Vec<String>>,
}

impl Identity {
    fn new(path: &Path) -> Self {
        Self {
            schema: IDENTIFY_SCHEMA,
            contract_version: CONTRACT_VERSION,
            path: path.display().to_string(),
            supported: false,
            reason: None,
            format: None,
            family: None,
            architecture: None,
            quant: None,
            params_b: None,
            level: None,
            devices: Vec::new(),
            requires: Requires::default(),
            capabilities: Capabilities::default(),
            memory: Memory::default(),
            context: Context::default(),
            launch: BTreeMap::new(),
        }
    }

    fn refuse(mut self, reason: impl Into<String>) -> Self {
        self.supported = false;
        self.reason = Some(one_line(reason.into()));
        self.launch.clear();
        self
    }

    fn recognised(mut self, format: Format, reason: impl Into<String>) -> Self {
        self.format = Some(format);
        self.refuse(reason)
    }

    /// The JSON object (`tritium-identify/1`).
    #[must_use]
    pub fn to_json(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

/// What the running binary links, which decides `supported` and `launch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binary {
    /// The CUDA backend is linked.
    pub cuda: bool,
}

impl Binary {
    /// This build of `tritium-serve`.
    #[must_use]
    pub const fn current() -> Self {
        Self {
            cuda: cfg!(feature = "cuda"),
        }
    }
}

/// Identify `path` for this build. See [`identify_for`].
///
/// # Errors
/// As [`identify_for`].
pub fn identify(path: &Path) -> io::Result<Identity> {
    identify_for(path, Binary::current())
}

/// Identify `path` as a binary linking `binary` would serve it.
///
/// Reads manifests, configs and container headers only.
///
/// # Errors
/// Only when `path` (or a manifest it names) cannot be read; anything that is
/// readable but not a servable model is an [`Identity`] with `supported: false`.
pub fn identify_for(path: &Path, binary: Binary) -> io::Result<Identity> {
    let meta = fs::metadata(path)?;
    let id = Identity::new(path);
    if meta.is_dir() {
        directory(path, id, binary)
    } else if meta.is_file() {
        file(path, meta.len(), id, binary)
    } else {
        Ok(id.refuse("not a regular file or directory"))
    }
}

fn directory(dir: &Path, id: Identity, binary: Binary) -> io::Result<Identity> {
    if dir.join("tritium-ternary.json").is_file() {
        return qwen4(dir, id, binary);
    }
    if dir.join("tritium.json").is_file() {
        return bundle(dir, id, binary);
    }
    if dir.join("model.tslb").is_file() {
        return Ok(id.recognised(
            Format::Converted,
            "converted directory: not yet described by --identify; serve it with --converted <dir>",
        ));
    }
    let mut ggufs = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().is_some_and(|ext| ext == "gguf") && path.is_file() {
            ggufs.push(path);
        }
    }
    if let [gguf] = ggufs.as_slice() {
        let len = fs::metadata(gguf)?.len();
        let mut id = file(gguf, len, Identity::new(gguf), binary)?;
        id.path = dir.display().to_string();
        return Ok(id);
    }
    Ok(id.refuse(
        "directory has no model manifest (tritium-ternary.json, tritium.json, model.tslb) \
         and not exactly one .gguf file",
    ))
}

fn file(path: &Path, len: u64, id: Identity, binary: Binary) -> io::Result<Identity> {
    let mut magic = [0u8; 8];
    let mut handle = fs::File::open(path)?;
    let mut filled = 0;
    while filled < magic.len() {
        let read = handle.read(&mut magic[filled..])?;
        if read == 0 {
            break;
        }
        filled += read;
    }
    if filled >= 4 && magic[..4] == *b"GGUF" {
        return gguf(path, len, id, binary);
    }
    if filled == 8 && magic == tritium_format::TRIT_MAGIC {
        return trit(path, len, id);
    }
    if filled == 8 && magic == tritium_format::salt_v2_package::SALT_V2_PACKAGE_MAGIC {
        return Ok(id.recognised(
            Format::SaltV2Package,
            format!("standalone SALT V2 package: {NOT_YET_SERVED}"),
        ));
    }
    Ok(id.refuse("not a recognised model file"))
}

// ---------------------------------------------------------------- GGUF

fn gguf(path: &Path, len: u64, id: Identity, binary: Binary) -> io::Result<Identity> {
    let mut prefix = Vec::new();
    fs::File::open(path)?
        .take(GGUF_HEADER_LIMIT)
        .read_to_end(&mut prefix)?;
    let file = match tritium_format::read_gguf_prefix(&prefix, len) {
        Ok(file) => file,
        Err(error) => return Ok(id.refuse(format!("unreadable GGUF header: {error}"))),
    };
    let arch = file
        .get_metadata("general.architecture")
        .and_then(tritium_format::GgufValue::as_str)
        .unwrap_or_default()
        .to_owned();
    let ternary: Vec<&'static str> = [
        (tritium_format::GGML_TYPE_I2_S, "I2_S"),
        (tritium_format::GGML_TYPE_TQ1_0, "TQ1_0"),
        (tritium_format::GGML_TYPE_TQ2_0, "TQ2_0"),
        (tritium_format::GGML_TYPE_Q2_0, "Q2_0"),
    ]
    .into_iter()
    .filter(|(ty, _)| file.tensors.iter().any(|t| t.ggml_type == *ty))
    .map(|(_, name)| name)
    .collect();
    let salt_export = file
        .get_metadata(tritium_format::salt_v2_package::COMPACT_Q2_EXPORT_PROFILE_KEY)
        .is_some()
        || file
            .get_metadata(tritium_format::SALT_GGUF_FORMAT_KEY)
            .is_some();
    match arch.as_str() {
        "bitnet" | "bitnet-b1.58" if !ternary.is_empty() => {
            Ok(bitnet(path, len, &file, &arch, &ternary, id, binary))
        }
        "bitnet" | "bitnet-b1.58" => Ok(id.recognised(
            Format::BitnetGguf,
            "BitNet GGUF without I2_S, TQ1_0, TQ2_0 or Q2_0 weights",
        )),
        "qwen35" => Ok(id.recognised(Format::Qwen35Gguf, format!("qwen35 GGUF: {NOT_YET_SERVED}"))),
        "qwen4exp" => Ok(id.recognised(
            Format::Qwen4expGguf,
            format!("qwen4exp GGUF: {NOT_YET_SERVED}"),
        )),
        _ if salt_export || ternary.contains(&"Q2_0") => Ok(id.recognised(
            Format::SaltQ20Gguf,
            format!("Q2_0 GGUF of architecture `{arch}`: {NOT_YET_SERVED}"),
        )),
        "" => Ok(id.refuse("GGUF without general.architecture")),
        _ => Ok(id.refuse(format!(
            "GGUF architecture `{arch}` is not a Tritium model format"
        ))),
    }
}

fn bitnet(
    path: &Path,
    len: u64,
    file: &tritium_format::GgufFile,
    arch: &str,
    ternary: &[&str],
    mut id: Identity,
    binary: Binary,
) -> Identity {
    id.format = Some(Format::BitnetGguf);
    id.family = Some("bitnet".into());
    id.architecture = Some(arch.into());
    id.quant = Some(ternary.join("+"));
    let cfg = match tritium_nn::ModelConfig::from_gguf(file) {
        Ok(cfg) => cfg,
        Err(error) => return id.refuse(format!("BitNet GGUF metadata: {error}")),
    };
    // `tritium-serve --help`: "--model <path.gguf> legacy GGUF model (compatibility serving)".
    id.level = Some(Level::Compatibility);
    id.devices = vec!["cpu", "cuda"];
    id.capabilities = Capabilities {
        sampling: SHARED_ROUTE_SAMPLING.to_vec(),
        logprobs: true,
        ..Capabilities::default()
    };
    id.params_b = file
        .tensors
        .iter()
        .try_fold(0u64, |sum, t| {
            t.element_count().ok().and_then(|n| sum.checked_add(n))
        })
        .map(billions);
    // The data section holds every tensor payload (plus alignment padding).
    let weights = len.saturating_sub(file.tensor_data_offset);
    // f32 K and V per layer (`tritium_nn::KvCache` on CPU; the CUDA backend's
    // default `TRITIUM_KV=f32`). Every BitNet layer is full attention.
    let kv = u64::from(cfg.n_layers) * u64::from(cfg.n_head_kv) * u64::from(cfg.head_dim) * 2 * 4;
    let ctx = u64::from(cfg.n_ctx);
    id.memory = Memory {
        weights_bytes: Some(weights),
        state_bytes: Some(0),
        kv_bytes_per_token: Some(kv),
        index_bytes_per_token: Some(0),
        streamed_bytes: Some(0),
    };
    // CPU: weights as stored + full-context KV, excluding scratch.
    let resident = weights.saturating_add(ctx.saturating_mul(kv));
    // CUDA keeps several layouts of the weights and embedding; count its own
    // allocations at the GGUF context, plus one prompt that long. The CUDA
    // context and allocator slack stay excluded.
    let vocab = file
        .tensors
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .and_then(|t| t.dims.get(1))
        .map_or(0, |&rows| u32::try_from(rows).unwrap_or(u32::MAX));
    let device = tritium_cuda::footprint::DecoderShape {
        layers: cfg.n_layers,
        n_embd: cfg.n_embd,
        n_head: cfg.n_head,
        n_head_kv: cfg.n_head_kv,
        head_dim: cfg.head_dim,
        n_ff: cfg.n_ff,
        vocab,
        max_ctx: cfg.n_ctx,
    }
    .device_bytes()
    .peak();
    id.context = Context {
        trained_max: Some(ctx),
        tiers: vec![
            Tier {
                name: "cpu",
                max_ctx: ctx,
                vram_bytes: Some(0),
                host_bytes: Some(resident),
                windows: vec![],
            },
            Tier {
                name: "gpu",
                max_ctx: ctx,
                vram_bytes: Some(device),
                // The loader reads the file into host memory, uploads and drops it;
                // steady-state host use on CUDA is not modelled.
                host_bytes: None,
                windows: vec![],
            },
        ],
    };
    let source = path.display().to_string();
    let args = |backend: &str| {
        vec![
            "--model".to_owned(),
            source.clone(),
            "--backend".to_owned(),
            backend.to_owned(),
            "--ctx".to_owned(),
            ctx.to_string(),
        ]
    };
    id.launch.insert("cpu".into(), args("cpu"));
    if binary.cuda {
        id.launch.insert("gpu".into(), args("cuda"));
    }
    id.supported = true;
    id
}

// ---------------------------------------------------------------- .trit

fn trit(path: &Path, len: u64, id: Identity) -> io::Result<Identity> {
    let mut handle = fs::File::open(path)?;
    let mut header = [0u8; tritium_format::TRIT_HEADER_BYTES];
    if handle.read_exact(&mut header).is_err() {
        return Ok(id.refuse("truncated .trit header"));
    }
    let word = |at: usize| {
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(&header[at..at + 8]);
        u64::from_le_bytes(bytes)
    };
    let (offset, length) = (word(16), word(24));
    if length == 0 || length > TRIT_MANIFEST_LIMIT || offset.saturating_add(length) > len {
        return Ok(id.refuse(".trit manifest is out of bounds"));
    }
    let mut manifest = vec![0u8; usize::try_from(length).unwrap_or(0)];
    io::Seek::seek(&mut handle, io::SeekFrom::Start(offset))?;
    handle.read_exact(&mut manifest)?;
    let Ok(value) = ciborium::de::from_reader::<ciborium::Value, _>(manifest.as_slice()) else {
        return Ok(id.refuse(".trit manifest is not CBOR"));
    };
    Ok(match &value {
        // Typed profiles are `[profile, body]` (`trit_profile`).
        ciborium::Value::Array(items) => {
            let profile = items
                .first()
                .and_then(ciborium::Value::as_text)
                .unwrap_or("");
            if profile.contains("calibration-cache") {
                id.refuse(format!("calibration cache ({profile}), not a model"))
            } else if profile.contains("cache") {
                id.refuse(format!("cache ({profile}), not a model"))
            } else if profile.is_empty() {
                id.refuse(".trit payload without a profile, not a model")
            } else {
                id.refuse(format!("{profile} payload, not a model"))
            }
        }
        ciborium::Value::Map(entries) => {
            let text = |key: &str| {
                entries
                    .iter()
                    .find_map(|(k, v)| (k.as_text() == Some(key)).then(|| v.as_text()).flatten())
            };
            let has = |key: &str| entries.iter().any(|(k, _)| k.as_text() == Some(key));
            match text("profile") {
                Some(p) if p.starts_with("tritium.qtea") => id.recognised(
                    Format::Qtea,
                    "QTEA model package: not yet described by --identify; serve it with \
                     --qtea <load-json> on a host-qtea build",
                ),
                _ if has("levels") && has("architecture") => id.recognised(
                    Format::TypedTrit,
                    "typed .trit model package: not yet described by --identify; serve it \
                     with --typed <load-json>",
                ),
                _ => id.refuse("unrecognised .trit payload, not a model"),
            }
        }
        _ => id.refuse("unrecognised .trit payload, not a model"),
    })
}

// ---------------------------------------------------------------- bundle

/// The `bundle` object of `tritium-serve --probe --bundle <dir>`, read from the
/// bundle's `tritium.json` and `config.json`. Shared with [`identify`].
///
/// # Errors
/// A missing or malformed `tritium.json` or `config.json`, as one line.
pub fn bundle_summary(dir: &Path) -> Result<Value, String> {
    let read = |name: &str| -> Result<Value, String> {
        let path = dir.join(name);
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    };
    let manifest = read("tritium.json")?;
    let config = read("config.json")?;
    let text = config.get("text_config").unwrap_or(&config);
    let number = |key: &str| text.get(key).and_then(Value::as_u64).unwrap_or(0);
    let layer_count = |kind: &str| {
        text.get("layer_types")
            .and_then(Value::as_array)
            .map_or(0, |types| {
                types.iter().filter(|t| t.as_str() == Some(kind)).count() as u64
            })
    };
    // The fast tier's per-token KV (f32 keys + values on full-attention layers)
    // and its fixed recurrent + convolution state on DeltaNet layers.
    let kv_bytes_per_token =
        layer_count("full_attention") * number("num_key_value_heads") * number("head_dim") * 2 * 4;
    let value_heads = number("linear_num_value_heads");
    let conv_channels = number("linear_num_key_heads") * number("linear_key_head_dim") * 2
        + value_heads * number("linear_value_head_dim");
    let state_bytes = layer_count("linear_attention")
        * (value_heads * number("linear_key_head_dim") * number("linear_value_head_dim")
            + conv_channels * number("linear_conv_kernel_dim"))
        * 4;
    let profiles: Vec<Value> = manifest
        .get("profiles")
        .and_then(Value::as_object)
        .map(|profiles| {
            profiles
                .iter()
                .map(|(name, entry)| {
                    let file = entry.get("file").and_then(Value::as_str);
                    serde_json::json!({
                        "name": name,
                        "file": file,
                        "present": file.is_some_and(|file| dir.join(file).is_file()),
                        "package_id": entry.get("package_id"),
                        "resident_bytes": entry.get("resident_bytes"),
                        "serialized_bytes": entry.get("serialized_bytes"),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    Ok(serde_json::json!({
        "path": dir.display().to_string(),
        "artifact_kind": manifest.get("artifact_kind"),
        "admission_id": manifest.get("admission_id"),
        "source_revision": manifest.get("source_revision"),
        "schema_version": manifest.get("schema_version"),
        "complete_model": manifest.get("complete_model"),
        "needs_allow_incomplete_bundle": manifest.get("complete_model") != Some(&Value::Bool(true)),
        "default_profile": "compact-v1",
        "profiles": profiles,
        "max_position_embeddings": text.get("max_position_embeddings"),
        "fast_kv_bytes_per_token": kv_bytes_per_token,
        "fast_state_bytes": state_bytes,
    }))
}

fn bundle(dir: &Path, mut id: Identity, binary: Binary) -> io::Result<Identity> {
    let summary = match bundle_summary(dir) {
        Ok(summary) => summary,
        Err(error) => return Ok(id.refuse(format!("unreadable bundle manifest: {error}"))),
    };
    let schema = summary["schema_version"].as_u64();
    if schema != Some(3) {
        return Ok(id.refuse(format!(
            "tritium.json schema_version {} is not a schema-v3 bundle",
            summary["schema_version"]
        )));
    }
    id.format = Some(Format::SaltBundleV3);
    let config: Value = read_json(&dir.join("config.json"))?;
    id.family = config
        .get("model_type")
        .and_then(Value::as_str)
        .map(str::to_owned);
    id.architecture = summary["artifact_kind"].as_str().map(str::to_owned);
    let manifest: Value = read_json(&dir.join("tritium.json"))?;
    id.quant = manifest["packing"]
        .as_str()
        .map(|packing| format!("SALT V2 {packing}"));
    // `--bundle` is the "production path" (`tritium-serve --help`), but a
    // bundle with `complete_model: false` is a "measured research bundle"
    // that needs `--allow-incomplete-bundle` (docs/serving/engine-contract.md).
    let incomplete = summary["needs_allow_incomplete_bundle"] == Value::Bool(true);
    id.level = Some(if incomplete {
        Level::Experimental
    } else {
        Level::Production
    });
    id.devices = vec!["cpu", "cuda"];
    id.capabilities = Capabilities {
        sampling: SHARED_ROUTE_SAMPLING.to_vec(),
        logprobs: true,
        thinking: dir.join("chat_template.jinja").is_file(),
        ..Capabilities::default()
    };
    let default = summary["profiles"]
        .as_array()
        .and_then(|profiles| profiles.iter().find(|p| p["name"] == "compact-v1"));
    let Some(default) = default else {
        return Ok(id.refuse("bundle has no compact-v1 profile"));
    };
    let resident = default["resident_bytes"].as_u64();
    let state = summary["fast_state_bytes"].as_u64();
    let kv = summary["fast_kv_bytes_per_token"].as_u64();
    id.memory = Memory {
        weights_bytes: resident,
        state_bytes: state,
        kv_bytes_per_token: kv,
        index_bytes_per_token: Some(0),
        streamed_bytes: Some(0),
    };
    let trained = summary["max_position_embeddings"].as_u64();
    id.context.trained_max = trained;
    let fast_ctx = trained.map_or(BUNDLE_FAST_MAX_CONTEXT, |t| t.min(BUNDLE_FAST_MAX_CONTEXT));
    let exact_ctx = trained.map_or(DEFAULT_MAX_TOTAL_TOKENS, |t| {
        t.min(DEFAULT_MAX_TOTAL_TOKENS)
    });
    id.context.tiers = vec![
        Tier {
            name: "cpu",
            max_ctx: exact_ctx,
            vram_bytes: Some(0),
            // The exact host forward's footprint is not modelled yet.
            host_bytes: None,
            windows: vec![],
        },
        Tier {
            name: "gpu",
            max_ctx: fast_ctx,
            // The probe/1 formula: resident + state + ctx * kv, excluding the
            // CUDA context and scratch (a few hundred MB).
            vram_bytes: match (resident, state, kv) {
                (Some(r), Some(s), Some(k)) => Some(r + s + fast_ctx * k),
                _ => None,
            },
            // The fast tier keeps the exact host model for its fallback; its
            // host footprint is not modelled yet.
            host_bytes: None,
            windows: vec![],
        },
    ];
    if default["present"] != Value::Bool(true) {
        return Ok(id.refuse(format!(
            "default profile file {} is missing",
            default["file"].as_str().unwrap_or("?")
        )));
    }
    let source = dir.display().to_string();
    let args = |backend: &str, extra: &[&str], ctx: u64| {
        let mut args = vec![
            "--bundle".to_owned(),
            source.clone(),
            "--backend".to_owned(),
            backend.to_owned(),
        ];
        args.extend(extra.iter().map(|s| (*s).to_owned()));
        args.extend(["--ctx".to_owned(), ctx.to_string()]);
        if incomplete {
            args.push("--allow-incomplete-bundle".to_owned());
        }
        args
    };
    id.launch.insert("cpu".into(), args("cpu", &[], exact_ctx));
    if binary.cuda {
        id.launch.insert(
            "gpu".into(),
            args("cuda", &["--numerics", "fast"], fast_ctx),
        );
    }
    id.supported = true;
    Ok(id)
}

// ---------------------------------------------------------------- Qwen4

/// Whether an opened checkpoint is the complete Qwen4-35B-A3B two-plane
/// geometry the resident path serves. Shared with `tritium_ai::Artifact`.
#[must_use]
pub fn qwen4_is_flagship(
    checkpoint: &tritium_nn::Qwen4TernaryCheckpoint,
    manifest: &Value,
) -> bool {
    let cfg = checkpoint.text();
    !(cfg.num_hidden_layers != 40
        || cfg.vocab_size != 248320
        || cfg.hidden_size != 2048
        || cfg.moe.num_experts != 256
        || cfg.moe.num_experts_per_tok != 8
        || cfg.moe.moe_intermediate_size != 512
        || cfg.moe.shared_expert_intermediate_size != 512
        || manifest["layers_written"].as_u64() != Some(40)
        || manifest["extensions"].as_array().is_some_and(|ext| {
            ext.iter().any(|v| {
                v != tritium_nn::QWEN4_Q8_EXTENSION
                    && v != tritium_nn::QWEN4_PLE_T2_EXTENSION
                    && v != tritium_nn::QWEN4_PLE_T2_B3_EXTENSION
            })
        })
        || (0..40).any(|i| checkpoint.layer_planes(i) != 2))
}

fn has_extension(manifest: &Value, name: &str) -> bool {
    manifest["extensions"]
        .as_array()
        .is_some_and(|ext| ext.iter().any(|v| v == name))
}

/// The weight-encoding label of a Qwen4 checkpoint manifest, as `tritium show`
/// prints it in `format` (for example `P2 + Q8 + T2/B3`).
#[must_use]
pub fn qwen4_quant_label(manifest: &Value) -> &'static str {
    let b3 = has_extension(manifest, tritium_nn::QWEN4_PLE_T2_B3_EXTENSION);
    let t2 = b3 || has_extension(manifest, tritium_nn::QWEN4_PLE_T2_EXTENSION);
    let mixed = has_extension(manifest, tritium_nn::QWEN4_Q8_EXTENSION);
    match (mixed, t2) {
        (true, true) if b3 => "P2 + Q8 + T2/B3",
        (false, true) if b3 => "P2 + T2/B3",
        (true, true) => "P2 + Q8 + T2",
        (false, true) => "P2 + T2",
        (true, false) => "P2 + Q8",
        (false, false) => "P2",
    }
}

/// The context the Qwen4 resident path serves for `cfg`.
#[must_use]
pub fn qwen4_served_context(cfg: &tritium_nn::Qwen4MoeTextConfig) -> usize {
    QWEN4_SERVED_CONTEXT
        .min(cfg.indexer.budget as usize)
        .min(cfg.max_position_embeddings as usize)
}

/// QSA tiers are only offered for complete, indexed flagship checkpoints.
#[must_use]
pub fn qwen4_limit(checkpoint: &tritium_nn::Qwen4TernaryCheckpoint) -> usize {
    if cfg!(feature = "qwen4-long") && checkpoint.has_qsa_weights() {
        (checkpoint.text().max_position_embeddings as usize).min(1 << 20)
    } else {
        qwen4_served_context(checkpoint.text())
    }
}

/// Conservative device floor including index, scores and transient workspace.
#[must_use]
pub fn qwen4_floor(context: usize) -> u64 {
    match context {
        0..=2048 => QWEN4_MIN_FREE_VRAM_BYTES,
        2049..=32768 => 19500 << 20,
        32769..=131072 => 20480 << 20,
        _ => 20224 << 20,
    }
}

pub(crate) fn reclaim_device(context: usize) -> bool {
    cfg!(feature = "qwen4-long")
        && (2049..=131072).contains(&context)
        && std::env::var("TRITIUM_QWEN4_ELASTIC").as_deref() == Ok("1")
        && std::env::var("TRITIUM_QWEN4_RECLAIM").as_deref() == Ok("1")
}

fn launch_floor(context: usize) -> u64 {
    qwen4_floor(if reclaim_device(context) {
        context.min(32768)
    } else {
        context
    })
}

pub(crate) fn kv_mode() -> Option<&'static str> {
    match std::env::var("TRITIUM_QWEN4_KV").as_deref() {
        Ok("int8") if cfg!(feature = "qwen4-long") => Some("int8"),
        Ok("k8v4r") if cfg!(feature = "qwen4-long") => Some("k8v4r"),
        Ok("k8v4") if cfg!(feature = "qwen4-long") => Some("k8v4"),
        _ => None,
    }
}
pub(crate) fn kv_bytes(f32_bytes: u64, mode: Option<&str>) -> u64 {
    match mode {
        Some("int8") => f32_bytes / 128 * 34,
        Some("k8v4" | "k8v4r") => f32_bytes / 128 * 26,
        _ => f32_bytes / 2,
    }
}

fn qwen4_windows(limit: usize, kv_f32: u64, packed: Option<&'static str>) -> Vec<WindowBudget> {
    if limit <= 2048 {
        return vec![];
    }
    [2048, 32768, 131072, 262144, 524288]
        .into_iter()
        .take_while(|&n| n < limit)
        .chain(std::iter::once(limit))
        .map(|n| WindowBudget {
            max_ctx: n as u64,
            vram_bytes: launch_floor(n),
            host_bytes: if n > 131072 {
                (n as u64) * kv_bytes(kv_f32, packed) + (4 << 30)
            } else {
                0
            },
            kv_type: if let Some(name) = packed
                && n > 2048
            {
                name
            } else if n > 32768 {
                "f16"
            } else {
                "f32"
            },
        })
        .collect()
}

fn qwen4(dir: &Path, mut id: Identity, binary: Binary) -> io::Result<Identity> {
    let manifest_path = dir.join("tritium-ternary.json");
    let manifest = read_json(&manifest_path)?;
    if manifest["format"].as_str() != Some(tritium_nn::QWEN4_TERNARY_FORMAT) {
        return Ok(id.refuse(format!(
            "tritium-ternary.json format {} is not {}",
            manifest["format"],
            tritium_nn::QWEN4_TERNARY_FORMAT
        )));
    }
    id.format = Some(Format::Qwen4Ternary);
    id.family = Some("qwen4".into());
    id.architecture = Some("Qwen4-35B-A3B".into());
    id.quant = Some(qwen4_quant_label(&manifest).into());
    // The flagship's release gates are open (README "Release status"; the
    // v1.1 ladder is "an admission inventory, not a support ... claim").
    id.level = Some(Level::Experimental);
    id.devices = vec!["cuda"];
    id.requires.features = vec!["cuda"];
    // The Qwen4 route is greedy-only (`dto::GREEDY_ONLY_FIELDS`), refuses
    // logprobs, and honours `chat_template_kwargs.enable_thinking`.
    id.capabilities = Capabilities {
        sampling: vec!["greedy"],
        thinking: true,
        ..Capabilities::default()
    };
    // Header-only: opens each safetensors header, never a payload.
    let checkpoint = match tritium_nn::Qwen4TernaryCheckpoint::open(dir, None) {
        Ok(checkpoint) => checkpoint,
        Err(error) => return Ok(id.refuse(format!("incomplete Qwen4 checkpoint: {error}"))),
    };
    if !qwen4_is_flagship(&checkpoint, &manifest) {
        return Ok(id.refuse("not a complete Qwen4-35B-A3B two-plane checkpoint (40 layers)"));
    }
    let source = checkpoint.source().to_owned();
    // The source files `qwen4::open` reads besides the checkpoint headers.
    for asset in [
        "config.json",
        "generation_config.json",
        "tokenizer-compat/tokenizer.json",
        "tokenizer-compat/tokenizer_config.json",
        "tokenizer-compat/chat_template.jinja",
    ] {
        if !source.join(asset).is_file() {
            return Ok(id.refuse(format!(
                "Qwen4 source asset {} is missing",
                source.join(asset).display()
            )));
        }
    }
    #[cfg(feature = "qwen4-long")]
    if binary.cuda
        && fs::metadata(source.join("tokenizer-compat/chat_template.jinja"))?.len() <= 32768
    {
        let mut raw = Vec::new();
        fs::File::open(source.join("tokenizer-compat/chat_template.jinja"))?
            .take(32769)
            .read_to_end(&mut raw)?;
        id.capabilities.tools = blake3::hash(&raw).to_hex().as_str()
            == "9de307c30dd92f5ab5163f76fdd278119c4a535c66c29310876d8d3deea93e5c";
        id.capabilities.session_prefix = id.capabilities.tools;
    }
    let cfg = checkpoint.text();
    let Some(ple) = cfg.ple.as_ref() else {
        return Ok(id.refuse("Qwen4 PLE configuration missing"));
    };
    let mut weights = fs::metadata(&manifest_path)?.len()
        + fs::metadata(dir.join("preserved.safetensors"))?.len();
    for index in 0..cfg.num_hidden_layers {
        weights += fs::metadata(dir.join(format!("layer-{index:02}.safetensors")))?.len();
    }
    // The PLE n-gram table (about 160M rows), priced per row as
    // `tritium_ai::Artifact` does: B3 56 bytes, T2 68 bytes, else the source's
    // bf16 rows. It is file-backed, not resident: `Qwen4PleShardTable` reads
    // each looked-up row with a positioned read (bf16 source shards, or
    // `ple-t2.safetensors` behind a small fixed row cache), so it is reported
    // as `streamed_bytes`, outside `weights_bytes` and the tier budget.
    let b3 = has_extension(&manifest, tritium_nn::QWEN4_PLE_T2_B3_EXTENSION);
    let t2 = b3 || has_extension(&manifest, tritium_nn::QWEN4_PLE_T2_EXTENSION);
    let table = tritium_nn::Qwen4PleNgramHasher::new(ple, cfg.vocab_size, 0)
        .ok()
        .map(|hasher| {
            hasher.padded_rows()
                * if b3 {
                    56
                } else if t2 {
                    68
                } else {
                    u64::from(ple.head_dim()) * 2
                }
        });
    let fa = &cfg.full_attention;
    let dn = &cfg.delta_net;
    let attention = cfg
        .layer_types
        .iter()
        .filter(|t| matches!(t, tritium_nn::Qwen4MoeLayerType::IndexedAttention))
        .count() as u64;
    let deltanet = cfg.layer_types.len() as u64 - attention;
    let kv_width = u64::from(fa.num_key_value_heads) * u64::from(fa.head_dim);
    // f32 key + value caches per attention layer (`zeros` in tritium-cuda
    // `qwen4_resident.rs` allocates f32).
    let kv = attention * kv_width * 2 * 4;
    // Fixed state, all f32 (`qwen4_resident.rs`): per DeltaNet layer a conv
    // ring of `kernel` inputs and the recurrent state; the PLE conv history;
    // and the MTP drafter's own K/V, a fixed 2,048 positions (`mtp.rs`).
    let key_width = u64::from(dn.num_key_heads) * u64::from(dn.key_head_dim);
    let value_width = u64::from(dn.num_value_heads) * u64::from(dn.value_head_dim);
    let conv_width = 2 * key_width + value_width;
    let per_deltanet = conv_width * u64::from(dn.conv_kernel_dim)
        + u64::from(dn.num_value_heads) * u64::from(dn.key_head_dim) * u64::from(dn.value_head_dim);
    let ch = u64::from(cfg.hc_hidden_size());
    let ple_history =
        u64::from(ple.conv_kernel_size.saturating_sub(1)) * u64::from(ple.conv_dilation()) * ch;
    let mtp = u64::from(cfg.mtp.num_hidden_layers) * 2 * 2048 * kv_width;
    let state = (deltanet * per_deltanet + ple_history + mtp) * 4;
    id.memory = Memory {
        // The checkpoint files the resident executor uploads (manifest,
        // preserved tensors, the 40 layer files), as stored.
        weights_bytes: Some(weights),
        state_bytes: Some(state),
        kv_bytes_per_token: Some(kv),
        // The served dense path keeps no QSA index.
        index_bytes_per_token: Some(0),
        streamed_bytes: table,
    };
    let limit = qwen4_limit(&checkpoint);
    let gpu = limit.min(131072);
    let packed = kv_mode();
    if limit > 2048 {
        id.memory.kv_bytes_per_token = Some(if packed.is_some() || gpu > 32768 {
            kv_bytes(kv, packed)
        } else {
            kv
        });
        id.memory.index_bytes_per_token = Some(attention * 128);
    }
    id.context = Context {
        trained_max: Some(u64::from(cfg.max_position_embeddings)),
        tiers: vec![Tier {
            name: "gpu",
            max_ctx: gpu as u64,
            // The loader's free-memory floor, which is what a launch needs;
            // resident B3 weights are smaller than the stored D2 files.
            vram_bytes: Some(launch_floor(gpu)),
            // Host use while loading and serving is not modelled yet.
            host_bytes: None,
            windows: qwen4_windows(gpu, kv, packed),
        }],
    };
    if limit > gpu {
        id.context.tiers.push(Tier {
            name: "offload",
            max_ctx: limit as u64,
            vram_bytes: Some(qwen4_floor(limit)),
            host_bytes: Some((limit as u64) * kv_bytes(kv, packed) + (4 << 30)),
            windows: qwen4_windows(limit, kv, packed),
        });
    }
    // The resident path runs on CUDA only; a cuda build of `tritium-serve`
    // serves it (`--source`), a CPU build cannot.
    if !binary.cuda {
        return Ok(
            id.refuse("Qwen4 needs a cuda build: this tritium-serve links the cpu backend only")
        );
    }
    id.launch.insert(
        "gpu".into(),
        vec![
            "--source".to_owned(),
            dir.display().to_string(),
            "--backend".to_owned(),
            "cuda".to_owned(),
            "--ctx".to_owned(),
            gpu.to_string(),
        ],
    );
    if limit > gpu {
        let mut args = id.launch["gpu"].clone();
        args.pop();
        args.extend([
            limit.to_string(),
            "--max-prompt-tokens".into(),
            limit.to_string(),
            "--max-total-tokens".into(),
            limit.to_string(),
            "--max-prompt-bytes".into(),
            "8388608".into(),
        ]);
        id.launch.insert("offload".into(), args);
    }
    if limit > 2048 {
        for args in id.launch.values_mut() {
            args.extend(["--max-completion-tokens".into(), "16384".into()]);
        }
    }
    id.supported = true;
    Ok(id)
}

// ---------------------------------------------------------------- helpers

fn read_json(path: &Path) -> io::Result<Value> {
    let mut bytes = Vec::new();
    fs::File::open(path)?
        .take(MANIFEST_LIMIT + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MANIFEST_LIMIT {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{}: larger than {MANIFEST_LIMIT} bytes", path.display()),
        ));
    }
    serde_json::from_slice(&bytes).map_err(|error| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{}: {error}", path.display()),
        )
    })
}

fn billions(count: u64) -> f64 {
    // Two decimals: a display figure, not an identity.
    (count as f64 / 1e7).round() / 100.0
}

fn one_line(text: String) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_ids_match_adr_0200() {
        let ids: Vec<Value> = [
            Format::SaltBundleV3,
            Format::BitnetGguf,
            Format::SaltQ20Gguf,
            Format::Qwen35Gguf,
            Format::Qwen4expGguf,
            Format::Converted,
            Format::TypedTrit,
            Format::Qtea,
            Format::Qwen4Ternary,
            Format::SaltV2Package,
        ]
        .iter()
        .map(|f| serde_json::to_value(f).unwrap())
        .collect();
        assert_eq!(
            ids,
            [
                "salt-bundle-v3",
                "bitnet-gguf",
                "salt-q2_0-gguf",
                "qwen35-gguf",
                "qwen4exp-gguf",
                "converted",
                "typed-trit",
                "qtea",
                "qwen4-ternary",
                "salt-v2-package"
            ]
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn mirrored_cuda_constants_match() {
        assert_eq!(
            BUNDLE_FAST_MAX_CONTEXT,
            tritium_cuda::QWEN35_RESIDENT_MAX_CONTEXT as u64
        );
        assert_eq!(
            QWEN4_SERVED_CONTEXT,
            tritium_cuda::QWEN4_RESIDENT_MAX_CONTEXT
        );
    }

    #[test]
    fn qsa_memory_changes_only_at_boundaries() {
        assert_eq!(kv_bytes(40960, Some("k8v4")), 8320);
        let compact = qwen4_windows(1048576, 40960, Some("int8"));
        assert_eq!(compact[0].kv_type, "f32");
        assert_eq!(compact[1].kv_type, "int8");
        assert_eq!(compact[5].host_bytes, (10880 << 20) + (4 << 30));
        let windows = qwen4_windows(1048576, 40960, None);
        assert_eq!(windows.len(), 6);
        assert_eq!(windows[1].kv_type, "f32");
        assert_eq!(windows[2].kv_type, "f16");
        assert_eq!(windows[2].host_bytes, 0);
        assert_eq!(windows[3].host_bytes, 9 << 30);
        assert_eq!(windows[5].host_bytes, 24 << 30);
        assert_eq!(qwen4_windows(32000, 40960, None)[1].max_ctx, 32000);
        assert_eq!(qwen4_floor(1024), qwen4_floor(2048));
        assert_eq!(qwen4_floor(2049), qwen4_floor(32768));
        assert!(qwen4_floor(32769) > qwen4_floor(32768));
        assert_eq!(qwen4_floor(32769), qwen4_floor(131072));
        assert!(qwen4_floor(131073) < qwen4_floor(131072));
        assert_eq!(qwen4_floor(131073), qwen4_floor(1048576));
    }

    #[test]
    fn missing_path_is_an_error() {
        assert!(identify(Path::new("/nonexistent/tritium-identify")).is_err());
    }
}
